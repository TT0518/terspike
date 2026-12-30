use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::net::TcpListener;

use snn_harness::analytics::SftRftRecord;
use snn_harness::{
    AppState, GenerationConfig, HarnessEngine, L3AnalyticsStore, MemoryStore, MockGenerator,
    ToolExecutor, build_router,
};

fn make_temp_dir(tag: &str) -> std::path::PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "snn_harness_cockpit_e2e_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct HttpResponse {
    status: u16,
    body: String,
}

/// Minimal dependency-free HTTP/1.1 client over real TCP sockets (`Connection: close`).
async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    json_body: Option<&Value>,
) -> HttpResponse {
    let method = method.to_string();
    let path = path.to_string();
    let body_opt = json_body.map(|v| v.to_string());

    tokio::task::spawn_blocking(move || {
        let mut stream =
            TcpStream::connect_timeout(&addr, Duration::from_secs(5)).expect("failed to connect to live test server");
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .unwrap();

        let req = if let Some(body_str) = body_opt {
            format!(
                "{method} {path} HTTP/1.1\r\n\
                 Host: {addr}\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n\
                 {body_str}",
                body_str.len()
            )
        } else {
            format!(
                "{method} {path} HTTP/1.1\r\n\
                 Host: {addr}\r\n\
                 Connection: close\r\n\r\n"
            )
        };

        stream.write_all(req.as_bytes()).unwrap();
        stream.flush().unwrap();

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let raw_str = String::from_utf8(raw).expect("HTTP response should be valid UTF-8");

        let (head, body_part) = raw_str
            .split_once("\r\n\r\n")
            .expect("HTTP response should contain header/body separator");
        let status_line = head.lines().next().unwrap_or("");
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .expect("HTTP status code should parse");

        // Decode chunked transfer encoding if axum used it, otherwise use raw body.
        let is_chunked = head
            .lines()
            .any(|l| l.to_ascii_lowercase().contains("transfer-encoding: chunked"));
        let body = if is_chunked {
            decode_chunked(body_part)
        } else {
            body_part.to_string()
        };

        HttpResponse { status, body }
    })
    .await
    .expect("HTTP client task panicked")
}

fn decode_chunked(input: &str) -> String {
    let mut out = String::new();
    let mut rest = input;
    while let Some((len_hex, after_len)) = rest.split_once("\r\n") {
        let len = usize::from_str_radix(len_hex.trim(), 16).unwrap_or(0);
        if len == 0 {
            break;
        }
        let chunk = &after_len[..len.min(after_len.len())];
        out.push_str(chunk);
        rest = after_len
            .get(len + 2..)
            .unwrap_or("");
    }
    out
}

#[tokio::test]
async fn cockpit_http_full_workflow_on_ephemeral_port() {
    let dir = make_temp_dir("workflow");
    let l2_db = dir.join("l2.sqlite");
    let l3_log = dir.join("l3_traces.jsonl");
    let export_path = dir.join("rft_verified.jsonl");

    let engine = HarnessEngine::new(
        Box::new(MockGenerator::interactive_demo()),
        MemoryStore::open(&l2_db).unwrap(),
        ToolExecutor::default(),
        L3AnalyticsStore::new(&l3_log).unwrap(),
        GenerationConfig::default(),
    );
    let app = build_router(AppState::new(engine, export_path.clone()));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    assert_ne!(addr.port(), 0);

    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let server_handle = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = rx.await;
            })
            .await
            .unwrap();
    });

    // 1. GET / serves embedded Cockpit UI with all required controls.
    let resp = http_request(addr, "GET", "/", None).await;
    assert_eq!(resp.status, 200);
    assert!(resp.body.contains("TerSpike SNN-Harness Cockpit"));
    assert!(resp.body.contains("viewL1("));
    assert!(resp.body.contains("openEditL1("));
    assert!(resp.body.contains("delL1("));
    assert!(resp.body.contains("promoteL1("));
    assert!(resp.body.contains("resetState()"));
    assert!(resp.body.contains("searchL2()"));
    assert!(resp.body.contains("exportRft()"));
    assert!(resp.body.contains("demo rust_fix"));

    // 2. GET /api/status reports backend & initial unverified gate.
    let resp = http_request(addr, "GET", "/api/status", None).await;
    assert_eq!(resp.status, 200);
    let status_json: Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(status_json["backend"], "mock-generator");
    assert_eq!(status_json["verified_ok"], false);
    assert_eq!(status_json["l1_count"], 0);
    assert_eq!(status_json["l2_count"], 0);

    // 3. Multi-step `demo rust_fix`: real rustc error -> self-correct OK -> verified mem_put L2 promotion!
    let resp = http_request(
        addr,
        "POST",
        "/api/chat",
        Some(&json!({ "message": "demo rust_fix" })),
    )
    .await;
    assert_eq!(resp.status, 200);
    let fix_json: Value = serde_json::from_str(&resp.body).unwrap();
    let tool_calls = fix_json["tool_calls"].as_array().unwrap();
    assert_eq!(tool_calls.len(), 3);
    assert_eq!(tool_calls[0]["command"], "rust_check");
    assert_eq!(tool_calls[0]["ok"], false);
    assert_eq!(tool_calls[1]["command"], "rust_check");
    assert_eq!(tool_calls[1]["ok"], true);
    assert_eq!(tool_calls[2]["command"], "mem_put");
    assert_eq!(tool_calls[2]["ok"], true);
    assert!(
        tool_calls[2]["observation"]
            .as_str()
            .unwrap()
            .contains("PROMOTED (L2)")
    );
    assert_eq!(fix_json["accepted_for_rft"], true);
    assert_eq!(fix_json["verified_ok"], true);

    // 4. `calc` tool call -> exact result & RFT acceptance.
    let resp = http_request(
        addr,
        "POST",
        "/api/chat",
        Some(&json!({ "message": "calc (12 + 8) * 7" })),
    )
    .await;
    assert_eq!(resp.status, 200);
    let calc_json: Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(calc_json["accepted_for_rft"], true);
    assert!(calc_json["final_answer"].as_str().unwrap().contains("140"));

    // 5. Unverified `mem_put` saves to L1 ONLY (blocked from L2 by anti-poisoning gate).
    let resp = http_request(
        addr,
        "POST",
        "/api/chat",
        Some(&json!({ "message": "remember secret_pin | ALPHA-9482-Z" })),
    )
    .await;
    assert_eq!(resp.status, 200);
    let put_json: Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(put_json["tool_calls"][0]["command"], "mem_put");
    assert_eq!(put_json["tool_calls"][0]["ok"], false);
    assert!(
        put_json["tool_calls"][0]["observation"]
            .as_str()
            .unwrap()
            .contains("L2 promotion requires verified OK")
    );

    // 6. POST /api/reset wipes recurrent state while preserving L1 scratchpad.
    let resp = http_request(addr, "POST", "/api/reset", None).await;
    assert_eq!(resp.status, 200);
    let reset_json: Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(reset_json["ok"], true);
    assert_eq!(reset_json["active_state_tokens"], 0);
    assert_eq!(reset_json["verified_ok"], false);

    // 7. After `/reset`, `recall secret_pin` restores exact L1 value via `mem_get`!
    let resp = http_request(
        addr,
        "POST",
        "/api/chat",
        Some(&json!({ "message": "recall secret_pin" })),
    )
    .await;
    assert_eq!(resp.status, 200);
    let recall_json: Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(recall_json["tool_calls"][0]["command"], "mem_get");
    assert_eq!(recall_json["tool_calls"][0]["ok"], true);
    assert!(
        recall_json["final_answer"]
            .as_str()
            .unwrap()
            .contains("ALPHA-9482-Z")
    );

    // 8. L1 View / Edit / Human Promote to L2 / Delete lifecycle.
    let resp = http_request(addr, "GET", "/api/l1", None).await;
    assert_eq!(resp.status, 200);
    let l1_list: Value = serde_json::from_str(&resp.body).unwrap();
    let pin_entry = l1_list["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["key"] == "secret_pin")
        .expect("secret_pin should exist in L1");
    let pin_id = pin_entry["id"].as_i64().unwrap();

    // View single L1 item (`GET /api/l1/:id`)
    let resp = http_request(addr, "GET", &format!("/api/l1/{pin_id}"), None).await;
    assert_eq!(resp.status, 200);
    let viewed: Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(viewed["key"], "secret_pin");
    assert_eq!(viewed["verified"], false);

    // Edit L1 item (`PUT /api/l1/:id`)
    let resp = http_request(
        addr,
        "PUT",
        &format!("/api/l1/{pin_id}"),
        Some(&json!({
            "key": "secret_pin_reviewed",
            "content": "ALPHA-9482-Z human reviewed"
        })),
    )
    .await;
    assert_eq!(resp.status, 200);
    let edited: Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(edited["key"], "secret_pin_reviewed");
    assert_eq!(edited["content"], "ALPHA-9482-Z human reviewed");

    // Human-approve promotion L1 -> L2 (`POST /api/l1/:id/promote`)
    let resp = http_request(addr, "POST", &format!("/api/l1/{pin_id}/promote"), None).await;
    assert_eq!(resp.status, 200);
    let promoted: Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(promoted["promoted"], true);
    assert_eq!(promoted["l2_entry"]["source"], "human_approved");
    assert_eq!(promoted["l2_entry"]["key"], "secret_pin_reviewed");

    // Delete L1 item (`DELETE /api/l1/:id`) and confirm 404 on subsequent view
    let resp = http_request(addr, "DELETE", &format!("/api/l1/{pin_id}"), None).await;
    assert_eq!(resp.status, 200);
    let resp = http_request(addr, "GET", &format!("/api/l1/{pin_id}"), None).await;
    assert_eq!(resp.status, 404);

    // 9. L2 FTS5 search finds BOTH verified-tool-promoted `verified_add` and human-promoted `secret_pin_reviewed`.
    let resp = http_request(addr, "GET", "/api/l2/search?q=verified_add", None).await;
    assert_eq!(resp.status, 200);
    let l2_rust: Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(l2_rust["entries"].as_array().unwrap().len(), 1);
    assert_eq!(l2_rust["entries"][0]["source"], "verified_tool");

    let resp = http_request(addr, "GET", "/api/l2/search?q=ALPHA", None).await;
    assert_eq!(resp.status, 200);
    let l2_pin: Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(l2_pin["entries"].as_array().unwrap().len(), 1);
    assert_eq!(l2_pin["entries"][0]["key"], "secret_pin_reviewed");

    // 10. L3 Stats & RFT JSONL export (preserving `<|call|>` & `<|obs|>` tags + companion `.duckdb.sql`).
    let resp = http_request(addr, "GET", "/api/l3/stats", None).await;
    assert_eq!(resp.status, 200);
    let stats: Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(stats["total_traces"], 4);
    assert_eq!(stats["accepted_rft_traces"], 2);
    assert_eq!(stats["rust_check_passes"], 1);
    assert_eq!(stats["calc_passes"], 1);
    assert!(!stats["duckdb_cli_queries"].as_array().unwrap().is_empty());

    let resp = http_request(addr, "POST", "/api/l3/export", Some(&json!({}))).await;
    assert_eq!(resp.status, 200);
    let exp: Value = serde_json::from_str(&resp.body).unwrap();
    assert_eq!(exp["total_traces_scanned"], 4);
    assert_eq!(exp["exported_records"], 2);

    let sql_path = exp["duckdb_sql_path"].as_str().unwrap();
    assert!(std::path::Path::new(sql_path).exists());

    let exported_text = fs::read_to_string(&export_path).unwrap();
    let records: Vec<SftRftRecord> = exported_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(records.len(), 2);
    assert!(records.iter().all(|r| {
        r.think
            .as_deref()
            .is_some_and(|t| t.contains("<|call|>") && t.contains("<|obs|>"))
    }));

    let _ = tx.send(());
    server_handle.await.unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn live_binary_mock_server_starts_on_ephemeral_port_and_responds() {
    let dir = make_temp_dir("live_bin");
    let l2_db = dir.join("l2.sqlite");
    let l3_log = dir.join("l3_traces.jsonl");
    let rft_out = dir.join("rft_out.jsonl");

    let mut child = Command::new(env!("CARGO_BIN_EXE_snn-harness"))
        .args([
            "--mock",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--l2-db",
            l2_db.to_str().unwrap(),
            "--l3-log",
            l3_log.to_str().unwrap(),
            "--rft-export",
            rft_out.to_str().unwrap(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn snn-harness --mock server");

    let stdout = child.stdout.take().expect("stdout should be piped");
    let (addr_tx, addr_rx) = std::sync::mpsc::channel::<SocketAddr>();
    std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            if let Some(url) = line.split("http://").nth(1)
                && let Ok(parsed) = url.trim().parse::<SocketAddr>()
            {
                let _ = addr_tx.send(parsed);
                break;
            }
        }
    });

    let bound_addr = tokio::task::spawn_blocking(move || {
        addr_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("timed out waiting for snn-harness --mock server to print bound ephemeral URL")
    })
    .await
    .unwrap();
    assert_ne!(bound_addr.port(), 0);

    // Probe live binary HTTP endpoints over TCP.
    let index_resp = http_request(bound_addr, "GET", "/", None).await;
    assert_eq!(index_resp.status, 200);
    assert!(index_resp.body.contains("TerSpike SNN-Harness Cockpit"));

    let status_resp = http_request(bound_addr, "GET", "/api/status", None).await;
    assert_eq!(status_resp.status, 200);
    let status_json: Value = serde_json::from_str(&status_resp.body).unwrap();
    assert_eq!(status_json["backend"], "mock-generator");

    let _ = child.kill();
    let _ = child.wait();
    let _ = fs::remove_dir_all(&dir);
}
