use std::fs::{self, File};
use std::io::Write;
use std::process::Command;

use snn_harness::analytics::SftRftRecord;
use snn_harness::rft::RftPromptRecord;

#[test]
fn cli_mock_rft_rollout_end_to_end() {
    let dir = std::env::temp_dir().join(format!(
        "snn_harness_cli_rft_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let prompts_path = dir.join("prompts.jsonl");
    let out_path = dir.join("accepted_sft.jsonl");
    let l2_path = dir.join("l2.sqlite");
    let l3_path = dir.join("l3_traces.jsonl");

    let prompts = vec![
        RftPromptRecord {
            user: "calc (15 + 5) * 4".to_string(),
            expected_answer: Some("80".to_string()),
            require_rust_check: false,
            require_calc: true,
            min_tool_calls: 1,
        },
        RftPromptRecord {
            user: "rust pub fn triple(x: i32) -> i32 { x * 3 }".to_string(),
            expected_answer: None,
            require_rust_check: true,
            require_calc: false,
            min_tool_calls: 1,
        },
        RftPromptRecord {
            user: "calc 2 + 2".to_string(),
            expected_answer: Some("999".to_string()), // mismatch -> must be rejected
            require_rust_check: false,
            require_calc: true,
            min_tool_calls: 1,
        },
    ];
    {
        let mut f = File::create(&prompts_path).unwrap();
        for p in &prompts {
            writeln!(f, "{}", serde_json::to_string(p).unwrap()).unwrap();
        }
    }

    let output = Command::new(env!("CARGO_BIN_EXE_snn-harness"))
        .args([
            "--mock",
            "--rft-rollout",
            prompts_path.to_str().unwrap(),
            "--rft-out",
            out_path.to_str().unwrap(),
            "--rft-k",
            "2",
            "--l2-db",
            l2_path.to_str().unwrap(),
            "--l3-log",
            l3_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to execute snn-harness binary");

    assert!(
        output.status.success(),
        "snn-harness --rft-rollout failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("prompts=3 rollouts=6 passed=4 exported=4"));

    // All 6 rollouts recorded in L3
    let l3_text = fs::read_to_string(&l3_path).unwrap();
    assert_eq!(
        l3_text.lines().filter(|l| !l.trim().is_empty()).count(),
        6
    );

    // Only the 4 passing rollouts exported to snn-cli --sft JSONL
    let exported = fs::read_to_string(&out_path).unwrap();
    let recs: Vec<SftRftRecord> = exported
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(recs.len(), 4);
    assert!(recs.iter().all(|r| {
        r.think
            .as_deref()
            .is_some_and(|t| t.contains("<|call|>") && t.contains("<|obs|>"))
    }));

    let _ = fs::remove_dir_all(&dir);
}
