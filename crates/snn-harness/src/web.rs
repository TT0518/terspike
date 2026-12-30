//! Lightweight Web Cockpit UI & `axum` REST API for `snn-harness`.
//!
//! Endpoints:
//! - `GET /` — Embedded dark-mode single-page Cockpit UI
//! - `GET /api/status` — Live backend, `O(1)` state bytes, token count, L2 verification gate, and tier counts
//! - `POST /api/chat` — Stateful turn with `<|call|>` / `<|obs|>` execution
//! - `POST /api/reset` — Reset `PackedRwkvState` while preserving L1 scratchpad
//! - `GET /api/l1`, `POST /api/l1`, `GET /api/l1/:id`, `PUT /api/l1/:id`, `DELETE /api/l1/:id`, `POST /api/l1/:id/promote`
//! - `GET /api/l2`, `GET /api/l2/search?q=...`, `DELETE /api/l2/:id`
//! - `GET /api/l3/stats`, `POST /api/l3/export`

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::analytics::{L3Stats, RftExportSummary};
use crate::memory::{L1_SOURCE_AUTO_SALIENCE, L1_SOURCE_MODEL, L1_SOURCE_USER, MemoryEntry};
use crate::runner::{HarnessEngine, TurnResponse};

/// Shared application state for the `axum` Web Cockpit server.
#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<Mutex<HarnessEngine>>,
    pub default_export_path: PathBuf,
}

impl AppState {
    /// Creates a new [`AppState`] wrapping a [`HarnessEngine`].
    pub fn new(engine: HarnessEngine, default_export_path: PathBuf) -> Self {
        Self {
            engine: Arc::new(Mutex::new(engine)),
            default_export_path,
        }
    }
}

struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn internal(err: impl std::fmt::Display) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: err.to_string(),
        }
    }

    fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
        }
    }

    fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: msg.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "error": self.message }))).into_response()
    }
}

// =============================================================================
// Request / Response Payloads
// =============================================================================

#[derive(Debug, Serialize)]
struct StatusResponse {
    backend: String,
    state_bytes: usize,
    active_state_tokens: usize,
    verified_ok: bool,
    l1_count: usize,
    l2_count: usize,
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    message: String,
}

#[derive(Debug, Serialize)]
struct ResetResponse {
    ok: bool,
    message: String,
    state_bytes: usize,
    active_state_tokens: usize,
    verified_ok: bool,
}

#[derive(Debug, Serialize)]
struct L1ListResponse {
    entries: Vec<MemoryEntry>,
    verified_ok: bool,
}

#[derive(Debug, Deserialize)]
struct L1CreateRequest {
    key: String,
    content: String,
    #[serde(default)]
    source: Option<String>,
}

#[derive(Debug, Deserialize)]
struct L1UpdateRequest {
    key: Option<String>,
    content: String,
}

#[derive(Debug, Serialize)]
struct DeleteResponse {
    deleted: bool,
}

#[derive(Debug, Serialize)]
struct PromoteResponse {
    promoted: bool,
    l2_entry: MemoryEntry,
}

#[derive(Debug, Serialize)]
struct L2ListResponse {
    entries: Vec<MemoryEntry>,
}

#[derive(Debug, Deserialize)]
struct L2SearchParams {
    q: Option<String>,
    limit: Option<usize>,
}

#[derive(Debug, Serialize)]
struct L2SearchResponse {
    query: String,
    entries: Vec<MemoryEntry>,
}

#[derive(Debug, Default, Deserialize)]
struct L3ExportRequest {
    out_path: Option<String>,
}

// =============================================================================
// Router Construction
// =============================================================================

/// Builds the complete `axum` [`Router`] serving both the embedded Cockpit UI and REST API.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/api/status", get(status_handler))
        .route("/api/chat", post(chat_handler))
        .route("/api/reset", post(reset_handler))
        .route("/api/l1", get(l1_list_handler).post(l1_create_handler))
        .route(
            "/api/l1/:id",
            get(l1_get_handler)
                .put(l1_update_handler)
                .delete(l1_delete_handler),
        )
        .route("/api/l1/:id/promote", post(l1_promote_handler))
        .route("/api/l2", get(l2_list_handler))
        .route("/api/l2/search", get(l2_search_handler))
        .route("/api/l2/:id", delete(l2_delete_handler))
        .route("/api/l3/stats", get(l3_stats_handler))
        .route("/api/l3/export", post(l3_export_handler))
        .with_state(state)
}

async fn run_engine<F, T>(state: &AppState, f: F) -> Result<T, ApiError>
where
    F: FnOnce(&mut HarnessEngine) -> Result<T, ApiError> + Send + 'static,
    T: Send + 'static,
{
    let engine = Arc::clone(&state.engine);
    tokio::task::spawn_blocking(move || {
        let mut guard = engine
            .lock()
            .map_err(|_| ApiError::internal("engine mutex poisoned"))?;
        f(&mut guard)
    })
    .await
    .map_err(|e| ApiError::internal(format!("worker join error: {e}")))?
}

// =============================================================================
// Route Handlers
// =============================================================================

async fn index_handler() -> Html<&'static str> {
    Html(COCKPIT_HTML)
}

async fn status_handler(State(state): State<AppState>) -> Result<Json<StatusResponse>, ApiError> {
    let resp = run_engine(&state, |eng| {
        let l1_count = eng.memory().l1_list().map_err(ApiError::internal)?.len();
        let l2_count = eng.memory().l2_list().map_err(ApiError::internal)?.len();
        Ok(StatusResponse {
            backend: eng.generator().backend_label(),
            state_bytes: eng.generator().state_bytes(),
            active_state_tokens: eng.generator().active_state_tokens(),
            verified_ok: eng.memory().is_verified_ok(),
            l1_count,
            l2_count,
        })
    })
    .await?;
    Ok(Json(resp))
}

async fn chat_handler(
    State(state): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Result<Json<TurnResponse>, ApiError> {
    if req.message.trim().is_empty() {
        return Err(ApiError::bad_request("message cannot be empty"));
    }
    let msg = req.message;
    let resp = run_engine(&state, move |eng| {
        eng.handle_turn(&msg).map_err(ApiError::internal)
    })
    .await?;
    Ok(Json(resp))
}

async fn reset_handler(State(state): State<AppState>) -> Result<Json<ResetResponse>, ApiError> {
    let resp = run_engine(&state, |eng| {
        eng.reset_recurrent_state();
        Ok(ResetResponse {
            ok: true,
            message: "PackedRwkvState reset (L1 scratchpad preserved)".to_string(),
            state_bytes: eng.generator().state_bytes(),
            active_state_tokens: eng.generator().active_state_tokens(),
            verified_ok: eng.memory().is_verified_ok(),
        })
    })
    .await?;
    Ok(Json(resp))
}

async fn l1_list_handler(State(state): State<AppState>) -> Result<Json<L1ListResponse>, ApiError> {
    let resp = run_engine(&state, |eng| {
        let entries = eng.memory().l1_list().map_err(ApiError::internal)?;
        Ok(L1ListResponse {
            entries,
            verified_ok: eng.memory().is_verified_ok(),
        })
    })
    .await?;
    Ok(Json(resp))
}

async fn l1_create_handler(
    State(state): State<AppState>,
    Json(req): Json<L1CreateRequest>,
) -> Result<(StatusCode, Json<MemoryEntry>), ApiError> {
    if req.key.trim().is_empty() || req.content.trim().is_empty() {
        return Err(ApiError::bad_request("key and content are required"));
    }
    let source = match req.source.as_deref().map(str::trim) {
        None | Some("") => L1_SOURCE_USER.to_string(),
        Some(L1_SOURCE_MODEL) => L1_SOURCE_MODEL.to_string(),
        Some(L1_SOURCE_USER) => L1_SOURCE_USER.to_string(),
        Some(L1_SOURCE_AUTO_SALIENCE) => L1_SOURCE_AUTO_SALIENCE.to_string(),
        Some(other) => {
            return Err(ApiError::bad_request(format!(
                "invalid L1 source '{other}'; expected one of: {L1_SOURCE_MODEL}, {L1_SOURCE_USER}, {L1_SOURCE_AUTO_SALIENCE}"
            )));
        }
    };
    let entry = run_engine(&state, move |eng| {
        eng.memory()
            .l1_put_with_source(&req.key, &req.content, &source)
            .map_err(ApiError::internal)
    })
    .await?;
    Ok((StatusCode::CREATED, Json(entry)))
}

async fn l1_get_handler(
    State(state): State<AppState>,
    Path(id): Path<i64>,
) -> Result<Json<MemoryEntry>, ApiError> {
    let entry = run_engine(&state, move |eng| {
        eng.memory()
            .l1_get(id)
            .map_err(ApiError::internal)?
            .ok_or_else(|| ApiError::not_found(format!("L1 entry {id} not found")))
    })
    .await?;
    Ok(Json(entry))
}

async fn l1_update_handler(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    Json(req): Json<L1UpdateRequest>,
) -> Result<Json<MemoryEntry>, ApiError> {
    if req.content.trim().is_empty() {
        return Err(ApiError::bad_request("content cannot be empty"));
    }
    let entry = run_engine(&state, move |eng| {
        eng.memory()
            .l1_update(id, req.key.as_deref(), &req.content)
            .map_err(ApiError::internal)?
            .ok_or_else(|| ApiError::not_found(format!("L1 entry {id} not found")))
    })
    .await?;
    Ok(Json(entry))
}

async fn l1_delete_handler(
    State(state): State<AppState>,
    Path(id): Path<i64>,
) -> Result<Json<DeleteResponse>, ApiError> {
    let deleted = run_engine(&state, move |eng| {
        eng.memory().l1_delete(id).map_err(ApiError::internal)
    })
    .await?;
    if !deleted {
        return Err(ApiError::not_found(format!("L1 entry {id} not found")));
    }
    Ok(Json(DeleteResponse { deleted }))
}

async fn l1_promote_handler(
    State(state): State<AppState>,
    Path(id): Path<i64>,
) -> Result<Json<PromoteResponse>, ApiError> {
    let l2_entry = run_engine(&state, move |eng| {
        eng.memory()
            .promote_l1_to_l2_human(id)
            .map_err(ApiError::internal)?
            .ok_or_else(|| ApiError::not_found(format!("L1 entry {id} not found")))
    })
    .await?;
    Ok(Json(PromoteResponse {
        promoted: true,
        l2_entry,
    }))
}

async fn l2_list_handler(State(state): State<AppState>) -> Result<Json<L2ListResponse>, ApiError> {
    let entries = run_engine(&state, |eng| {
        eng.memory().l2_list().map_err(ApiError::internal)
    })
    .await?;
    Ok(Json(L2ListResponse { entries }))
}

async fn l2_search_handler(
    State(state): State<AppState>,
    Query(params): Query<L2SearchParams>,
) -> Result<Json<L2SearchResponse>, ApiError> {
    let q = params.q.unwrap_or_default();
    let limit = params.limit.unwrap_or(10).clamp(1, 50);
    let q_clone = q.clone();
    let entries = run_engine(&state, move |eng| {
        eng.memory()
            .l2_search(&q_clone, limit)
            .map_err(ApiError::internal)
    })
    .await?;
    Ok(Json(L2SearchResponse { query: q, entries }))
}

async fn l2_delete_handler(
    State(state): State<AppState>,
    Path(id): Path<i64>,
) -> Result<Json<DeleteResponse>, ApiError> {
    let deleted = run_engine(&state, move |eng| {
        eng.memory().l2_delete(id).map_err(ApiError::internal)
    })
    .await?;
    if !deleted {
        return Err(ApiError::not_found(format!("L2 entry {id} not found")));
    }
    Ok(Json(DeleteResponse { deleted }))
}

async fn l3_stats_handler(State(state): State<AppState>) -> Result<Json<L3Stats>, ApiError> {
    let stats = run_engine(&state, |eng| {
        eng.analytics().stats().map_err(ApiError::internal)
    })
    .await?;
    Ok(Json(stats))
}

async fn l3_export_handler(
    State(state): State<AppState>,
    payload: Option<Json<L3ExportRequest>>,
) -> Result<Json<RftExportSummary>, ApiError> {
    let out_path = payload
        .and_then(|Json(req)| req.out_path)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| state.default_export_path.clone());

    let summary = run_engine(&state, move |eng| {
        eng.analytics()
            .export_rft_jsonl(&out_path)
            .map_err(ApiError::internal)
    })
    .await?;
    Ok(Json(summary))
}

// =============================================================================
// Embedded Dark-Mode Single-Page Web Cockpit UI
// =============================================================================

const COCKPIT_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>TerSpike SNN-Harness Cockpit</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --ok: #3fb950;
    --warn: #d29922;
    --err: #f85149;
    --call: #1f2937;
    --obs: #13231d;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 16px; border-bottom: 1px solid var(--border); background: var(--panel);
  }
  header h1 { margin: 0; font-size: 16px; letter-spacing: 0.3px; }
  .badges { display: flex; gap: 8px; align-items: center; font-size: 12px; }
  .badge {
    padding: 3px 8px; border-radius: 999px; border: 1px solid var(--border);
    background: #0d1117; color: var(--muted);
  }
  .badge.ok { border-color: var(--ok); color: var(--ok); }
  .badge.warn { border-color: var(--warn); color: var(--warn); }
  main {
    flex: 1; display: grid; grid-template-columns: 1.35fr 1fr 1fr; gap: 10px;
    padding: 10px; overflow: hidden;
  }
  .panel {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    display: flex; flex-direction: column; overflow: hidden;
  }
  .panel-header {
    padding: 8px 12px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; font-size: 13px; font-weight: 600;
  }
  .panel-body { flex: 1; overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 8px; }
  .msg { padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); font-size: 13px; white-space: pre-wrap; }
  .msg.user { background: #1c2433; border-color: #2f4364; }
  .msg.assistant { background: #11161d; }
  .tool-card {
    margin-top: 6px; padding: 6px 8px; border-radius: 6px; font-family: ui-monospace, SFMono-Regular, monospace;
    font-size: 12px; border: 1px solid var(--border); background: var(--call);
  }
  .tool-card.ok { border-left: 3px solid var(--ok); }
  .tool-card.fail { border-left: 3px solid var(--err); }
  .obs-box { margin-top: 4px; padding: 5px 7px; border-radius: 4px; background: var(--obs); color: #a7f3d0; }
  .composer { display: flex; gap: 6px; padding: 8px; border-top: 1px solid var(--border); }
  input, textarea {
    background: #0d1117; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 9px; font-size: 13px; font-family: inherit;
  }
  .composer input { flex: 1; }
  button {
    background: #21262d; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); color: var(--accent); }
  button.primary { background: #1f6feb; border-color: #1f6feb; color: #fff; }
  button.primary:hover { background: #388bfd; color: #fff; }
  button.danger:hover { border-color: var(--err); color: var(--err); }
  button.promote { border-color: var(--ok); color: var(--ok); }
  .entry {
    border: 1px solid var(--border); border-radius: 6px; padding: 8px; background: #0d1117;
    display: flex; flex-direction: column; gap: 5px; font-size: 12px;
  }
  .entry-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; }
  .entry-key { font-weight: 600; color: var(--accent); display: inline-flex; align-items: center; gap: 5px; flex-wrap: wrap; }
  .source-badge {
    display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10px; font-weight: 600;
    letter-spacing: 0.2px; border: 1px solid var(--border); background: #161b22; color: var(--muted);
  }
  .source-badge.source-model { border-color: #388bfd; color: #79c0ff; background: #112238; }
  .source-badge.source-user { border-color: var(--ok); color: var(--ok); background: #13231d; }
  .source-badge.source-auto_salience { border-color: #a371f7; color: #d2a8ff; background: #26183d; }
  .entry-actions { display: flex; gap: 4px; flex-wrap: wrap; }
  .entry-content { white-space: pre-wrap; word-break: break-word; }
  .entry-detail {
    margin-top: 4px; padding: 6px 8px; border-radius: 5px; background: #161b22;
    border: 1px dashed var(--border); font-size: 11px; color: var(--muted);
    display: flex; flex-direction: column; gap: 4px;
  }
  .entry-edit {
    margin-top: 4px; padding: 6px; border-radius: 5px; background: #161b22;
    border: 1px solid var(--accent); display: flex; flex-direction: column; gap: 6px;
  }
  .demo-bar {
    display: flex; flex-wrap: wrap; gap: 6px; padding: 6px 8px;
    border-top: 1px solid var(--border); background: #11161d; align-items: center;
  }
  .demo-bar span { font-size: 11px; color: var(--muted); }
  .demo-bar button { padding: 3px 8px; font-size: 11px; }
  .status-banner { font-size: 11px; padding: 4px 8px; border-radius: 5px; display: none; }
  .status-banner.err { display: block; background: #2c1518; color: var(--err); border: 1px solid var(--err); }
  .status-banner.ok { display: block; background: #13231d; color: var(--ok); border: 1px solid var(--ok); }
  .stats-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .stat-card {
    background: #0d1117; border: 1px solid var(--border); border-radius: 6px; padding: 8px;
  }
  .stat-label { font-size: 11px; color: var(--muted); }
  .stat-val { font-size: 16px; font-weight: 700; margin-top: 2px; }
  pre.sql {
    margin: 0; padding: 7px; border-radius: 6px; background: #0d1117; border: 1px solid var(--border);
    font-size: 11px; overflow-x: auto; color: #c9d1d9;
  }
  @media (max-width: 1100px) { main { grid-template-columns: 1fr; overflow-y: auto; } }
</style>
</head>
<body>
<header>
  <h1>TerSpike SNN-Harness Cockpit</h1>
  <div class="badges">
    <span id="backendBadge" class="badge">backend: —</span>
    <span id="stateBadge" class="badge">O(1) state: —</span>
    <span id="gateBadge" class="badge warn">L2 gate: unverified</span>
    <button onclick="resetState()">/reset State</button>
  </div>
</header>

<main>
  <!-- Panel 1: Chat & Tool Trajectory -->
  <section class="panel">
    <div class="panel-header">
      <span>Stateful Inference &amp; Verification Loop</span>
      <span style="font-size:11px;color:var(--muted)">&lt;|call|&gt; / &lt;|obs|&gt;</span>
    </div>
    <div id="chatLog" class="panel-body"></div>
    <div class="demo-bar">
      <span>Demos:</span>
      <button onclick="runDemo('demo rust_fix')">Rust Self-Correct</button>
      <button onclick="runDemo('demo rust_test')">Rust #[test]</button>
      <button onclick="runDemo('calc (12 + 8) * 7')">Calc</button>
      <button onclick="runDemo('remember secret_pin | ALPHA-9482-Z')">mem_put (L1)</button>
      <button onclick="resetState()">/reset</button>
      <button onclick="runDemo('recall secret_pin')">mem_get</button>
    </div>
    <div class="composer">
      <input id="chatInput" placeholder="Try: demo rust_fix | calc (12+8)*7 | remember k | v | /reset | recall k" onkeydown="if(event.key==='Enter') sendChat()" />
      <button class="primary" onclick="sendChat()">Send</button>
    </div>
  </section>

  <!-- Panel 2: L1 Scratchpad (SQLite :memory:) -->
  <section class="panel">
    <div class="panel-header">
      <span>L1 Scratchpad (SQLite :memory:)</span>
      <button onclick="refreshL1()">Refresh</button>
    </div>
    <div class="composer" style="border-top:none;border-bottom:1px solid var(--border)">
      <input id="l1Key" placeholder="key" style="width:34%" />
      <input id="l1Content" placeholder="scratchpad note..." style="flex:1" onkeydown="if(event.key==='Enter') addL1()" />
      <button onclick="addL1()">Add</button>
    </div>
    <div id="l1Banner" class="status-banner" style="margin:6px 10px 0 10px"></div>
    <div id="l1List" class="panel-body"></div>
  </section>

  <!-- Panel 3: L2 Persistent RAG & L3 Analytics / RFT -->
  <section class="panel">
    <div class="panel-header">
      <span>L2 Persistent RAG (FTS5) &amp; L3 RFT Analytics</span>
      <button onclick="refreshAll()">Sync</button>
    </div>
    <div class="composer" style="border-top:none;border-bottom:1px solid var(--border)">
      <input id="l2Query" placeholder="FTS5 / LIKE search L2..." oninput="searchL2()" />
      <button onclick="searchL2()">Search</button>
    </div>
    <div class="panel-body">
      <div id="l2List" style="display:flex;flex-direction:column;gap:6px"></div>
      <hr style="border:none;border-top:1px solid var(--border);width:100%" />
      <div style="display:flex;justify-content:space-between;align-items:center">
        <strong style="font-size:12px">L3 Analytics (DuckDB NDJSON)</strong>
        <button class="primary" onclick="exportRft()">Export RFT JSONL</button>
      </div>
      <div id="l3Stats" class="stats-grid"></div>
      <div id="exportStatus" style="font-size:11px;color:var(--ok)"></div>
      <div id="duckSql" style="display:flex;flex-direction:column;gap:5px"></div>
    </div>
  </section>
</main>

<script>
const l1EntriesById = new Map();
let viewingL1Id = null;
let editingL1Id = null;

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...opts
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function esc(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function showL1Banner(msg, isErr = false) {
  const b = document.getElementById('l1Banner');
  if (!msg) {
    b.className = 'status-banner';
    b.textContent = '';
    return;
  }
  b.className = 'status-banner ' + (isErr ? 'err' : 'ok');
  b.textContent = msg;
}

function updateGate(ok) {
  const b = document.getElementById('gateBadge');
  b.textContent = ok ? 'L2 gate: VERIFIED OK' : 'L2 gate: unverified';
  b.className = ok ? 'badge ok' : 'badge warn';
}

function updateStatusBadges(s) {
  if (s.backend) {
    document.getElementById('backendBadge').textContent = 'backend: ' + s.backend;
  }
  if (typeof s.state_bytes === 'number') {
    document.getElementById('stateBadge').textContent =
      `O(1) state: ${s.state_bytes} B (${s.active_state_tokens} tok)`;
  }
  if (typeof s.verified_ok === 'boolean') {
    updateGate(s.verified_ok);
  }
}

async function refreshStatus() {
  const s = await api('/api/status');
  updateStatusBadges(s);
}

function appendChat(role, text, toolCalls = [], meta = '') {
  const log = document.getElementById('chatLog');
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  let html = `<div><strong>${role.toUpperCase()}</strong> ${meta ? `<span style="color:var(--muted);font-size:11px">${esc(meta)}</span>` : ''}</div>`;
  html += `<div style="margin-top:4px">${esc(text)}</div>`;
  for (const tc of toolCalls) {
    html += `<div class="tool-card ${tc.ok ? 'ok' : 'fail'}">
      <div><strong>&lt;|call|&gt; ${esc(tc.command)}</strong> (${tc.duration_ms}ms)</div>
      <div style="color:var(--muted)">${esc(tc.argument)}</div>
      <div class="obs-box"><strong>&lt;|obs|&gt;</strong> ${esc(tc.observation)}</div>
    </div>`;
  }
  div.innerHTML = html;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

async function runDemo(text) {
  document.getElementById('chatInput').value = text;
  await sendChat();
}

async function sendChat() {
  const input = document.getElementById('chatInput');
  const msg = input.value.trim();
  if (!msg) return;
  input.value = '';
  appendChat('user', msg);
  try {
    const res = await api('/api/chat', { method: 'POST', body: JSON.stringify({ message: msg }) });
    updateStatusBadges(res);
    const meta = res.accepted_for_rft ? '[RFT accepted]' : (res.was_reset ? '[state reset]' : '');
    appendChat('assistant', res.final_answer, res.tool_calls || [], meta);
    await refreshAll();
  } catch (e) {
    appendChat('assistant', 'Error: ' + e.message);
  }
}

async function resetState() {
  try {
    const res = await api('/api/reset', { method: 'POST' });
    updateStatusBadges(res);
    appendChat('assistant', res.message, [], '[state reset]');
    await refreshL1();
  } catch (e) {
    appendChat('assistant', 'Reset error: ' + e.message);
  }
}

function renderL1List() {
  const el = document.getElementById('l1List');
  const entries = Array.from(l1EntriesById.values());
  if (!entries.length) {
    el.innerHTML = '<div style="color:var(--muted);font-size:12px">L1 scratchpad is empty.</div>';
    return;
  }
  el.innerHTML = entries.map(e => {
    const isViewing = viewingL1Id === e.id;
    const isEditing = editingL1Id === e.id;
    const detailHtml = isViewing ? `
      <div class="entry-detail">
        <div><strong>Tier:</strong> ${esc(e.tier)} | <strong>Verified:</strong> ${e.verified ? 'yes' : 'no'} | <strong>Source:</strong> ${esc(e.source)}</div>
        <div><strong>Created:</strong> ${esc(e.created_at)} | <strong>Updated:</strong> ${esc(e.updated_at)}</div>
      </div>` : '';
    const editHtml = isEditing ? `
      <div class="entry-edit">
        <input id="editKey_${e.id}" value="${esc(e.key)}" placeholder="key" />
        <textarea id="editContent_${e.id}" rows="3">${esc(e.content)}</textarea>
        <div class="entry-actions">
          <button class="primary" onclick="saveEditL1(${e.id})">Save</button>
          <button onclick="cancelEditL1()">Cancel</button>
        </div>
      </div>` : '';
    const srcRaw = e.source || 'model';
    const srcClass = (srcRaw === 'user' || srcRaw === 'auto_salience' || srcRaw === 'model') ? srcRaw : 'model';
    return `
      <div class="entry">
        <div class="entry-top">
          <span class="entry-key">#${e.id} ${esc(e.key)} <span class="source-badge source-${srcClass}">${esc(srcRaw)}</span> ${e.verified ? '<span style="color:var(--ok)">✓</span>' : '<span style="color:var(--warn)">•</span>'}</span>
          <div class="entry-actions">
            <button onclick="viewL1(${e.id})">${isViewing ? 'Hide' : 'View'}</button>
            <button onclick="openEditL1(${e.id})">Edit</button>
            <button class="promote" onclick="promoteL1(${e.id})">Promote→L2</button>
            <button class="danger" onclick="delL1(${e.id})">Del</button>
          </div>
        </div>
        <div class="entry-content">${esc(e.content)}</div>
        ${detailHtml}
        ${editHtml}
      </div>`;
  }).join('');
}

async function refreshL1() {
  const data = await api('/api/l1');
  updateGate(data.verified_ok);
  l1EntriesById.clear();
  for (const e of data.entries) {
    l1EntriesById.set(e.id, e);
  }
  if (viewingL1Id !== null && !l1EntriesById.has(viewingL1Id)) viewingL1Id = null;
  if (editingL1Id !== null && !l1EntriesById.has(editingL1Id)) editingL1Id = null;
  renderL1List();
}

async function viewL1(id) {
  if (viewingL1Id === id) {
    viewingL1Id = null;
    renderL1List();
    return;
  }
  try {
    const fresh = await api(`/api/l1/${id}`);
    l1EntriesById.set(fresh.id, fresh);
    viewingL1Id = id;
    renderL1List();
  } catch (e) {
    showL1Banner('View failed: ' + e.message, true);
  }
}

function openEditL1(id) {
  editingL1Id = editingL1Id === id ? null : id;
  renderL1List();
}

function cancelEditL1() {
  editingL1Id = null;
  renderL1List();
}

async function saveEditL1(id) {
  const key = document.getElementById(`editKey_${id}`).value.trim();
  const content = document.getElementById(`editContent_${id}`).value.trim();
  if (!content) {
    showL1Banner('Content cannot be empty.', true);
    return;
  }
  try {
    await api(`/api/l1/${id}`, {
      method: 'PUT',
      body: JSON.stringify({ key: key || null, content })
    });
    editingL1Id = null;
    showL1Banner(`Updated L1 #${id}.`);
    await refreshL1();
  } catch (e) {
    showL1Banner('Edit failed: ' + e.message, true);
  }
}

async function addL1() {
  const key = document.getElementById('l1Key').value.trim();
  const content = document.getElementById('l1Content').value.trim();
  if (!key || !content) return;
  try {
    await api('/api/l1', { method: 'POST', body: JSON.stringify({ key, content }) });
    document.getElementById('l1Key').value = '';
    document.getElementById('l1Content').value = '';
    showL1Banner(`Added L1 entry '${key}'.`);
    await refreshL1();
  } catch (e) {
    showL1Banner('Add failed: ' + e.message, true);
  }
}

async function delL1(id) {
  try {
    await api(`/api/l1/${id}`, { method: 'DELETE' });
    showL1Banner(`Deleted L1 #${id}.`);
    await refreshL1();
  } catch (e) {
    showL1Banner('Delete failed: ' + e.message, true);
  }
}

async function promoteL1(id) {
  try {
    const res = await api(`/api/l1/${id}/promote`, { method: 'POST' });
    showL1Banner(`Human-approved L1 #${id} → L2 #${res.l2_entry.id}.`);
    await refreshAll();
  } catch (e) {
    showL1Banner('Promote failed: ' + e.message, true);
  }
}

async function delL2(id) {
  try {
    await api(`/api/l2/${id}`, { method: 'DELETE' });
    await searchL2();
  } catch (e) {
    showL1Banner('L2 delete failed: ' + e.message, true);
  }
}

async function searchL2() {
  const q = document.getElementById('l2Query').value.trim();
  const data = q
    ? await api('/api/l2/search?q=' + encodeURIComponent(q))
    : await api('/api/l2');
  const el = document.getElementById('l2List');
  if (!data.entries.length) {
    el.innerHTML = '<div style="color:var(--muted);font-size:12px">No L2 persistent entries found.</div>';
    return;
  }
  el.innerHTML = data.entries.map(e => `
    <div class="entry">
      <div class="entry-top">
        <span class="entry-key">[L2 #${e.id}] ${esc(e.key)}</span>
        <div class="entry-actions">
          <span style="color:var(--muted);font-size:11px">${esc(e.source)}</span>
          <button class="danger" onclick="delL2(${e.id})">Del</button>
        </div>
      </div>
      <div class="entry-content">${esc(e.content)}</div>
    </div>
  `).join('');
}

async function refreshL3() {
  const s = await api('/api/l3/stats');
  document.getElementById('l3Stats').innerHTML = `
    <div class="stat-card"><div class="stat-label">Total Traces</div><div class="stat-val">${s.total_traces}</div></div>
    <div class="stat-card"><div class="stat-label">RFT Accepted</div><div class="stat-val" style="color:var(--ok)">${s.accepted_rft_traces}</div></div>
    <div class="stat-card"><div class="stat-label">rust_check Pass</div><div class="stat-val">${(s.rust_check_pass_rate*100).toFixed(1)}% (${s.rust_check_passes}/${s.rust_check_attempts})</div></div>
    <div class="stat-card"><div class="stat-label">calc Pass</div><div class="stat-val">${(s.calc_pass_rate*100).toFixed(1)}% (${s.calc_passes}/${s.calc_attempts})</div></div>
  `;
  document.getElementById('duckSql').innerHTML = (s.duckdb_cli_queries || []).map(q =>
    `<div style="font-size:11px;color:var(--muted)">${esc(q.name)}: ${esc(q.description)}</div><pre class="sql">${esc(q.sql)}</pre>`
  ).join('');
}

async function exportRft() {
  const el = document.getElementById('exportStatus');
  try {
    const res = await api('/api/l3/export', { method: 'POST', body: '{}' });
    el.style.color = 'var(--ok)';
    el.textContent =
      `Exported ${res.exported_records}/${res.total_traces_scanned} RFT traces → ${res.output_path} (+ ${res.duckdb_sql_path})`;
  } catch (e) {
    el.style.color = 'var(--err)';
    el.textContent = 'Export failed: ' + e.message;
  }
}

async function refreshAll() {
  await Promise.all([refreshStatus(), refreshL1(), searchL2(), refreshL3()]);
}

refreshAll();
</script>
</body>
</html>
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Method, Request};
    use http_body_util::BodyExt;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tower::ServiceExt;

    use crate::analytics::L3AnalyticsStore;
    use crate::memory::MemoryStore;
    use crate::runner::{GenerationConfig, MockGenerator};
    use crate::tools::ToolExecutor;

    fn make_test_router() -> (Router, PathBuf) {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "snn_harness_web_test_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let l3_log = dir.join("l3_traces.jsonl");
        let export_path = dir.join("rft_export.jsonl");

        let engine = HarnessEngine::new(
            Box::new(MockGenerator::interactive_demo()),
            MemoryStore::open_in_memory().unwrap(),
            ToolExecutor::default(),
            L3AnalyticsStore::new(&l3_log).unwrap(),
            GenerationConfig::default(),
        );
        let app = build_router(AppState::new(engine, export_path));
        (app, dir)
    }

    async fn read_json(resp: Response) -> serde_json::Value {
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn web_cockpit_rest_api_end_to_end() {
        let (app, dir) = make_test_router();

        // 1. GET / serves Cockpit HTML
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let html = String::from_utf8(
            resp.into_body().collect().await.unwrap().to_bytes().to_vec(),
        )
        .unwrap();
        assert!(html.contains("TerSpike SNN-Harness Cockpit"));

        // 2. POST /api/chat with calc triggers real calc tool and RFT acceptance
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/chat")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"message":"calc (12 + 8) * 7"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = read_json(resp).await;
        assert_eq!(body["accepted_for_rft"], true);
        assert_eq!(body["verified_ok"], true);
        assert!(body["final_answer"].as_str().unwrap().contains("140"));

        // 3. L1 CRUD: POST -> GET -> PUT -> POST promote -> DELETE
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/l1")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"key":"rust_tip","content":"use ? operator"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
        let created = read_json(resp).await;
        let l1_id = created["id"].as_i64().unwrap();

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::PUT)
                    .uri(format!("/api/l1/{l1_id}"))
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"content":"use ? operator for Result<T, E> propagation"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Human promote L1 -> L2
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(format!("/api/l1/{l1_id}/promote"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let promoted = read_json(resp).await;
        assert_eq!(promoted["promoted"], true);

        // Search L2 via FTS5 + punctuation fallback
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/l2/search?q=Result")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let search_body = read_json(resp).await;
        assert_eq!(search_body["entries"].as_array().unwrap().len(), 1);

        // DELETE L1 entry
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri(format!("/api/l1/{l1_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // 4. POST /api/reset resets state & clears verified_ok
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/reset")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let reset_body = read_json(resp).await;
        assert_eq!(reset_body["active_state_tokens"], 0);
        assert_eq!(reset_body["verified_ok"], false);

        // 5. GET /api/l3/stats & POST /api/l3/export
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/l3/stats")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let stats_body = read_json(resp).await;
        assert_eq!(stats_body["total_traces"], 1);
        assert_eq!(stats_body["accepted_rft_traces"], 1);

        let resp = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/l3/export")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let exp_body = read_json(resp).await;
        assert_eq!(exp_body["exported_records"], 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn web_cockpit_displays_and_serves_l1_source_badges() {
        let (app, dir) = make_test_router();

        // Cockpit HTML includes CSS & rendering for source badges (`model`, `user`, `auto_salience`).
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let html = String::from_utf8(
            resp.into_body().collect().await.unwrap().to_bytes().to_vec(),
        )
        .unwrap();
        assert!(html.contains("source-badge"));
        assert!(html.contains("source-model"));
        assert!(html.contains("source-user"));
        assert!(html.contains("source-auto_salience"));

        // Default POST /api/l1 from Web Cockpit UI tags source as "user".
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/l1")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"key":"human_note","content":"check edge cases"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
        let user_entry = read_json(resp).await;
        assert_eq!(user_entry["source"], "user");

        // Explicit auto_salience L1 entry stays strictly in L1 with source = "auto_salience".
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/l1")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"key":"salience:micro","content":"7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a","source":"auto_salience"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
        let sal_entry = read_json(resp).await;
        assert_eq!(sal_entry["source"], "auto_salience");
        assert_eq!(sal_entry["verified"], false);
        let sal_id = sal_entry["id"].as_i64().unwrap();

        // Invalid explicit source is rejected with 400 Bad Request.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/l1")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"key":"bad","content":"bad","source":"untrusted_source"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        // GET /api/l1 lists both entries with exact `source` fields; L2 stays empty.
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/api/l1").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let l1_list = read_json(resp).await;
        let entries = l1_list["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().any(|e| e["source"] == "user"));
        assert!(entries.iter().any(|e| e["source"] == "auto_salience"));

        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/api/l2").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let l2_list = read_json(resp).await;
        assert!(l2_list["entries"].as_array().unwrap().is_empty());

        // Human approval promotes auto_salience entry to L2 cleanly.
        let resp = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(format!("/api/l1/{sal_id}/promote"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let promoted = read_json(resp).await;
        assert_eq!(promoted["promoted"], true);
        assert_eq!(promoted["l2_entry"]["source"], "human_approved");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
