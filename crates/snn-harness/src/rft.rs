//! Task 7 Stage A — RFT (Rejection Sampling Fine-Tuning / STaR) Rollout Engine.
//!
//! For each prompt in a JSONL prompt suite:
//! 1. Runs `K` independent rollouts through [`HarnessEngine`], cleanly resetting both L1
//!    scratchpad memory and `PackedRwkvState` before each rollout and seeding RNG with `seed + idx`.
//! 2. Verifies each rollout against task requirements (`require_rust_check`, `require_calc`,
//!    exact numeric/text match on `expected_answer`, `min_tool_calls`, and strict `<|call|>`/`</|call|>`
//!    and `<|obs|>`/`</|obs|>` tag pairing).
//! 3. Logs **all** rollouts (both passed and rejected) into L3 (`L3AnalyticsStore`) for DuckDB
//!    analytics and downstream GRPO group scoring.
//! 4. Exports **only** verified passing trajectories into an `snn-cli --sft` compatible JSONL file
//!    (`{"user", "think", "assistant"}`), preserving `<|call|>...</|call|>` and `<|obs|>...</|obs|>`
//!    verbatim so `snn-cli` automatically masks `<|obs|>` spans from loss.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::analytics::{SessionTrace, trace_to_sft_record};
use crate::protocol::{CALL_CLOSE, CALL_OPEN, OBS_CLOSE, OBS_OPEN};
use crate::runner::{GenerationConfig, HarnessEngine};
use crate::tools::eval_math_expr;

/// Single prompt specification in an RFT rollout JSONL file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RftPromptRecord {
    /// User prompt fed into `<|user|>\n{user}\n<|assistant|>\n`.
    pub user: String,
    /// Optional ground-truth answer (checked via exact numeric match when numeric, else normalized text).
    #[serde(default)]
    pub expected_answer: Option<String>,
    /// Require at least one `rust_check` call whose final execution returned `OK`.
    #[serde(default)]
    pub require_rust_check: bool,
    /// Require at least one `calc` call whose final execution returned `OK`.
    #[serde(default)]
    pub require_calc: bool,
    /// Minimum number of tool calls expected in the trajectory.
    #[serde(default)]
    pub min_tool_calls: usize,
}

/// Configuration for [`run_rft_rollouts`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RftRolloutConfig {
    /// Number of independent rollouts per prompt (`K`, default `4`).
    pub k_samples: usize,
    /// Maximum tool-call rounds per rollout (default `4`).
    pub max_rounds: usize,
    /// Maximum tokens generated per round (default `256`).
    pub max_tokens: usize,
    /// Sampling temperature (default `0.7`).
    pub temperature: f32,
    /// Top-k sampling cap (default `40`).
    pub top_k: usize,
    /// Keskar et al. repetition penalty (default `1.15`).
    pub rep_penalty: f32,
    /// Base RNG seed (`seed + rollout_idx` is applied to each rollout).
    pub seed: u64,
}

impl Default for RftRolloutConfig {
    fn default() -> Self {
        Self {
            k_samples: 4,
            max_rounds: 4,
            max_tokens: 256,
            temperature: 0.7,
            top_k: 40,
            rep_penalty: 1.15,
            seed: 42,
        }
    }
}

/// Aggregate metrics returned by [`run_rft_rollouts`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RftSummary {
    /// Total prompt records processed.
    pub prompts_total: usize,
    /// Total rollouts executed (`prompts_total * k_samples`).
    pub rollouts_total: usize,
    /// Total rollouts that passed all verification criteria.
    pub passed_rollouts: usize,
    /// Empirical `pass@1` (`mean_i(passed_i / k)` across prompts; equals `passed_rollouts / rollouts_total`).
    pub pass_at_1: f64,
    /// Empirical `pass@k` (fraction of prompts with at least 1 verified passing rollout).
    pub pass_at_k: f64,
    /// Fraction of rollouts invoking `rust_check` whose final `rust_check` passed `OK`.
    pub rust_pass_rate: f64,
    /// Fraction of rollouts invoking `calc` whose final `calc` passed `OK`.
    pub calc_pass_rate: f64,
    /// Number of verified rows exported to the `snn-cli --sft` compatible JSONL file.
    pub exported_rows: usize,
    /// Destination path of the exported RFT JSONL file.
    pub output_path: String,
}

/// Loads [`RftPromptRecord`] entries from a JSONL file (skipping blank lines).
pub fn load_rft_prompts(path: impl AsRef<Path>) -> Result<Vec<RftPromptRecord>> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)
        .with_context(|| format!("failed to open RFT prompt JSONL '{}'", path_ref.display()))?;
    let reader = BufReader::new(file);
    let mut prompts = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: RftPromptRecord = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid RftPromptRecord on line {} of '{}'",
                idx + 1,
                path_ref.display()
            )
        })?;
        prompts.push(rec);
    }
    Ok(prompts)
}

/// Verifies that `<|call|>`/`</|call|>` and `<|obs|>`/`</|obs|>` tags are properly paired
/// and ordered in `trajectory`, and that observation count matches executed `tool_calls`.
pub fn verify_tag_pairing(trajectory: &str, executed_tool_calls: usize) -> bool {
    if !check_pair_ordering(trajectory, CALL_OPEN, CALL_CLOSE) {
        return false;
    }
    if !check_pair_ordering(trajectory, OBS_OPEN, OBS_CLOSE) {
        return false;
    }
    let call_pairs = trajectory.matches(CALL_CLOSE).count();
    let obs_pairs = trajectory.matches(OBS_CLOSE).count();
    // Every executed tool call must have produced a matching `<|obs|>...</|obs|>` block,
    // and there must be at least as many complete `<|call|>` blocks as observations.
    obs_pairs == executed_tool_calls && call_pairs >= obs_pairs
}

fn check_pair_ordering(text: &str, open: &str, close: &str) -> bool {
    let mut depth: i32 = 0;
    let mut cursor = 0;
    while cursor < text.len() {
        let next_open = text[cursor..].find(open).map(|i| cursor + i);
        let next_close = text[cursor..].find(close).map(|i| cursor + i);
        match (next_open, next_close) {
            (Some(o), Some(c)) if o < c => {
                depth += 1;
                if depth > 1 {
                    return false; // nested tags are malformed
                }
                cursor = o + open.len();
            }
            (_, Some(c)) => {
                depth -= 1;
                if depth < 0 {
                    return false; // closing tag without opening tag
                }
                cursor = c + close.len();
            }
            (Some(_), None) => {
                return false; // unclosed opening tag
            }
            (None, None) => break,
        }
    }
    depth == 0
}

/// Checks whether a rollout's final answer (or verified `calc` output) matches `expected`.
///
/// - If `expected` evaluates as a finite number (via [`eval_math_expr`]), performs exact numeric
///   matching (`|a - b| <= 1e-6 * max(1, |b|)`) against numeric tokens in `final_answer` (so `"42"`
///   matches `"The answer is 42."` and `"42.0"`, without falsely matching `"142"` or `"420"`),
///   and when `require_calc` is true also verifies the final `calc` observation agrees!
/// - Otherwise, performs case-insensitive trimmed substring matching against `final_answer`.
pub fn matches_expected_answer(
    expected: &str,
    final_answer: &str,
    trace: &SessionTrace,
    require_calc: bool,
) -> bool {
    let exp_trimmed = expected.trim();
    if exp_trimmed.is_empty() {
        return true;
    }

    if let Ok(exp_num) = eval_math_expr(exp_trimmed) {
        let tol = 1e-6 * exp_num.abs().max(1.0);
        let answer_nums = extract_numbers(final_answer);
        let answer_matches = answer_nums.iter().any(|&v| (v - exp_num).abs() <= tol);

        if require_calc {
            // Check that the last successful `calc` observation also produced the expected number.
            let last_calc_ok_num = trace
                .tool_calls
                .iter()
                .rev()
                .find(|tc| tc.command == "calc" && tc.ok)
                .and_then(|tc| tc.observation.strip_prefix("OK:"))
                .and_then(|s| s.trim().parse::<f64>().ok());
            let calc_matches = last_calc_ok_num.is_some_and(|v| (v - exp_num).abs() <= tol);
            return calc_matches && answer_matches;
        }
        return answer_matches;
    }

    final_answer
        .to_ascii_lowercase()
        .contains(&exp_trimmed.to_ascii_lowercase())
}

/// Extracts standalone numeric tokens (including negative signs and decimals) from free text.
fn extract_numbers(text: &str) -> Vec<f64> {
    let mut nums = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let prev_is_alnum = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        let starts_num = !prev_is_alnum
            && (bytes[i].is_ascii_digit()
                || (bytes[i] == b'-'
                    && i + 1 < bytes.len()
                    && bytes[i + 1].is_ascii_digit()));
        if starts_num {
            let start = i;
            if bytes[i] == b'-' {
                i += 1;
            }
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let next_is_alnum =
                i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_');
            if !next_is_alnum
                && let Ok(val) = text[start..i].parse::<f64>()
                && val.is_finite()
            {
                nums.push(val);
            }
        } else {
            i += 1;
        }
    }
    nums
}

/// Verifies a single rollout [`SessionTrace`] against an [`RftPromptRecord`].
pub fn verify_rft_rollout(prompt: &RftPromptRecord, trace: &SessionTrace) -> bool {
    if trace.final_answer.trim().is_empty() {
        return false;
    }
    if !verify_tag_pairing(&trace.full_trajectory, trace.tool_calls.len()) {
        return false;
    }
    if trace.tool_calls.len() < prompt.min_tool_calls {
        return false;
    }
    if prompt.require_rust_check && trace.rust_check_ok != Some(true) {
        return false;
    }
    if prompt.require_calc && trace.calc_ok != Some(true) {
        return false;
    }
    // Reject if a verification tool ran and ended in a failing state.
    if trace.rust_check_ok == Some(false) || trace.calc_ok == Some(false) {
        return false;
    }
    if let Some(expected) = prompt.expected_answer.as_deref()
        && !matches_expected_answer(expected, &trace.final_answer, trace, prompt.require_calc)
    {
        return false;
    }

    // If no explicit constraints were specified on the prompt, require at least a clean rollout
    // (either verified tool pass or non-empty clean answer).
    true
}

/// Runs `K` independent rejection-sampling rollouts per prompt from `prompts_jsonl`,
/// records every rollout to L3 (`engine.analytics()`), and exports verified passing trajectories
/// into `out_sft_jsonl` (`{"user", "think", "assistant"}` compatible with `snn-cli --sft`).
pub fn run_rft_rollouts(
    engine: &mut HarnessEngine,
    prompts_jsonl: impl AsRef<Path>,
    out_sft_jsonl: impl AsRef<Path>,
    config: &RftRolloutConfig,
) -> Result<RftSummary> {
    if config.k_samples == 0 {
        bail!("RftRolloutConfig::k_samples must be >= 1");
    }

    let prompts = load_rft_prompts(prompts_jsonl)?;
    let out_path = out_sft_jsonl.as_ref();
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!("failed to create RFT output directory '{}'", parent.display())
        })?;
    }

    let prev_gen_cfg = engine.gen_config().clone();
    engine.set_gen_config(GenerationConfig {
        max_tokens_per_round: config.max_tokens,
        max_tool_rounds: config.max_rounds,
        temperature: config.temperature,
        top_k: config.top_k,
        rep_penalty: config.rep_penalty,
        ..prev_gen_cfg.clone()
    });

    let out_file = File::create(out_path)
        .with_context(|| format!("failed to create RFT output JSONL '{}'", out_path.display()))?;
    let mut writer = BufWriter::new(out_file);

    let prompts_total = prompts.len();
    let mut rollouts_total = 0usize;
    let mut passed_rollouts = 0usize;
    let mut prompts_with_pass = 0usize;
    let mut rust_attempts = 0usize;
    let mut rust_passes = 0usize;
    let mut calc_attempts = 0usize;
    let mut calc_passes = 0usize;
    let mut exported_rows = 0usize;

    let run_result: Result<()> = (|| {
        for prompt in &prompts {
            let mut prompt_passed_any = false;
            for _sample in 0..config.k_samples {
                let rollout_seed = config.seed.wrapping_add(rollouts_total as u64);
                rollouts_total += 1;

                // Clean isolation per rollout: clear L1 scratchpad, wipe PackedRwkvState, reseed.
                engine.memory().l1_clear()?;
                engine.reset_recurrent_state();
                engine.reseed_generator(rollout_seed);

                let (_resp, maybe_trace) = engine.execute_turn_unlogged(&prompt.user)?;
                let Some(mut trace) = maybe_trace else {
                    continue;
                };

                if let Some(ok) = trace.rust_check_ok {
                    rust_attempts += 1;
                    if ok {
                        rust_passes += 1;
                    }
                }
                if let Some(ok) = trace.calc_ok {
                    calc_attempts += 1;
                    if ok {
                        calc_passes += 1;
                    }
                }

                let passed = verify_rft_rollout(prompt, &trace);
                trace.accepted_for_rft = passed;

                // Record EVERY rollout (passed and failed) into L3 for analytics & GRPO.
                engine.analytics().record_trace(&trace)?;

                if passed {
                    passed_rollouts += 1;
                    prompt_passed_any = true;
                    let sft_rec = trace_to_sft_record(&trace);
                    serde_json::to_writer(&mut writer, &sft_rec)?;
                    writer.write_all(b"\n")?;
                    exported_rows += 1;
                }
            }
            if prompt_passed_any {
                prompts_with_pass += 1;
            }
        }
        writer.flush()?;
        Ok(())
    })();

    // Restore caller's generation config even on error.
    engine.set_gen_config(prev_gen_cfg);
    run_result?;

    let pass_at_1 = if rollouts_total > 0 {
        passed_rollouts as f64 / rollouts_total as f64
    } else {
        0.0
    };
    let pass_at_k = if prompts_total > 0 {
        prompts_with_pass as f64 / prompts_total as f64
    } else {
        0.0
    };
    let rust_pass_rate = if rust_attempts > 0 {
        rust_passes as f64 / rust_attempts as f64
    } else {
        0.0
    };
    let calc_pass_rate = if calc_attempts > 0 {
        calc_passes as f64 / calc_attempts as f64
    } else {
        0.0
    };

    Ok(RftSummary {
        prompts_total,
        rollouts_total,
        passed_rollouts,
        pass_at_1,
        pass_at_k,
        rust_pass_rate,
        calc_pass_rate,
        exported_rows,
        output_path: out_path.display().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::analytics::{L3AnalyticsStore, SftRftRecord};
    use crate::memory::MemoryStore;
    use crate::runner::MockGenerator;
    use crate::tools::ToolExecutor;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "snn_harness_rft_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn tag_pairing_and_numeric_expected_answer_edge_cases() {
        assert!(verify_tag_pairing(
            "<|call|>\ncalc\n2+2\n</|call|><|obs|>\nOK: 4\n</|obs|>\n4",
            1
        ));
        assert!(!verify_tag_pairing("<|call|>\ncalc\n2+2", 0));
        assert!(!verify_tag_pairing("</|obs|> stray", 0));
        assert!(!verify_tag_pairing(
            "<|call|>\ncalc\n2+2\n</|call|><|obs|>\nOK: 4",
            1
        ));

        let dummy_trace = SessionTrace {
            trace_id: "t".to_string(),
            timestamp: "2026-12-24T00:00:00Z".to_string(),
            user_prompt: "q".to_string(),
            full_trajectory: String::new(),
            tool_calls: vec![],
            rust_check_ok: None,
            calc_ok: None,
            final_answer: String::new(),
            accepted_for_rft: false,
        };
        assert!(matches_expected_answer("42", "The answer is 42.", &dummy_trace, false));
        assert!(matches_expected_answer("42", "Result = 42.0", &dummy_trace, false));
        assert!(!matches_expected_answer("42", "The answer is 142.", &dummy_trace, false));
        assert!(!matches_expected_answer("42", "The answer is 420.", &dummy_trace, false));
        assert!(matches_expected_answer("-7.5", "Value: -7.5!", &dummy_trace, false));
    }

    #[test]
    fn multi_rollout_rejection_sampling_rust_self_correction_and_calc_exact_match() {
        let dir = temp_dir("multi");
        let prompts_path = dir.join("prompts.jsonl");
        let out_path = dir.join("accepted_sft.jsonl");
        let l3_path = dir.join("l3_traces.jsonl");

        // Prompt 1: requires rust_check (k=2 -> rollout 1 fails, rollout 2 self-corrects to OK)
        // Prompt 2: requires calc + expected_answer=408 (k=2 -> rollout 1 passes, rollout 2 wrong answer)
        let prompts = vec![
            RftPromptRecord {
                user: "Write pub fn double(x: i32) -> i32".to_string(),
                expected_answer: None,
                require_rust_check: true,
                require_calc: false,
                min_tool_calls: 1,
            },
            RftPromptRecord {
                user: "Compute 12 * 34".to_string(),
                expected_answer: Some("408".to_string()),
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

        // Track rollout index via empty context detection (since reset_recurrent_state wipes context!).
        let mut rollout_num = 0usize;
        let mut round_in_rollout = 0usize;
        let mock = MockGenerator::with_callback(move |ctx| {
            // A fresh rollout has only 1 ingested segment (`<|user|>...<|assistant|>`).
            if ctx.len() == 1 {
                rollout_num += 1;
                round_in_rollout = 0;
            }
            round_in_rollout += 1;

            match (rollout_num, round_in_rollout) {
                // Prompt 1, Rollout 1: broken Rust, gives up -> REJECTED
                (1, 1) => "<|call|>\nrust_check\npub fn double(x: i32) -> i32 { x + \"err\" }\n</|call|>".to_string(),
                (1, _) => "Sorry, failed to compile.".to_string(),

                // Prompt 1, Rollout 2: broken Rust -> real rustc error -> self-corrects to OK -> ACCEPTED
                (2, 1) => "<|call|>\nrust_check\npub fn double(x: i32) -> i32 { x * \"two\" }\n</|call|>".to_string(),
                (2, 2) => {
                    let obs = ctx.last().cloned().unwrap_or_default();
                    assert!(obs.contains("<|obs|>") && !obs.contains("\nOK\n"));
                    "<|call|>\nrust_check\npub fn double(x: i32) -> i32 { x * 2 }\n</|call|>".to_string()
                }
                (2, _) => {
                    let obs = ctx.last().cloned().unwrap_or_default();
                    assert!(obs.contains("OK"));
                    "Here is the verified function: `pub fn double(x: i32) -> i32 { x * 2 }`".to_string()
                }

                // Prompt 2, Rollout 1: calc 12 * 34 -> OK: 408 -> exact match -> ACCEPTED
                (3, 1) => "<|call|>\ncalc\n12 * 34\n</|call|>".to_string(),
                (3, _) => "The exact answer is 408.".to_string(),

                // Prompt 2, Rollout 2: calc 12 * 35 -> OK: 420 -> mismatch vs expected 408 -> REJECTED
                (4, 1) => "<|call|>\ncalc\n12 * 35\n</|call|>".to_string(),
                _ => "The answer is 420.".to_string(),
            }
        });

        let mut engine = HarnessEngine::new(
            Box::new(mock),
            MemoryStore::open_in_memory().unwrap(),
            ToolExecutor::default(),
            L3AnalyticsStore::new(&l3_path).unwrap(),
            GenerationConfig::default(),
        );

        let rft_cfg = RftRolloutConfig {
            k_samples: 2,
            max_rounds: 4,
            ..RftRolloutConfig::default()
        };

        let summary = run_rft_rollouts(&mut engine, &prompts_path, &out_path, &rft_cfg).unwrap();
        assert_eq!(summary.prompts_total, 2);
        assert_eq!(summary.rollouts_total, 4);
        assert_eq!(summary.passed_rollouts, 2);
        assert_eq!(summary.exported_rows, 2);
        assert!((summary.pass_at_1 - 0.5).abs() < 1e-9);
        assert!((summary.pass_at_k - 1.0).abs() < 1e-9);
        assert!((summary.rust_pass_rate - 0.5).abs() < 1e-9);
        assert!((summary.calc_pass_rate - 1.0).abs() < 1e-9);

        // Verify ALL 4 rollouts were recorded in L3 (2 accepted, 2 rejected).
        let l3_traces = engine.analytics().load_traces().unwrap();
        assert_eq!(l3_traces.len(), 4);
        assert_eq!(l3_traces.iter().filter(|t| t.accepted_for_rft).count(), 2);

        // Verify exported JSONL is strictly snn-cli --sft compatible with <|call|>/<|obs|> intact.
        let exported_text = fs::read_to_string(&out_path).unwrap();
        let lines: Vec<&str> = exported_text.lines().collect();
        assert_eq!(lines.len(), 2);

        let rec0: SftRftRecord = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(rec0.user, "Write pub fn double(x: i32) -> i32");
        let think0 = rec0.think.expect("rust self-correction must preserve think trajectory");
        assert!(think0.contains("<|call|>\nrust_check"));
        assert!(think0.contains("<|obs|>"));
        assert!(think0.contains("OK"));
        assert!(rec0.assistant.contains("x * 2"));

        let rec1: SftRftRecord = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(rec1.user, "Compute 12 * 34");
        let think1 = rec1.think.expect("calc rollout must preserve think trajectory");
        assert!(think1.contains("<|call|>\ncalc\n12 * 34"));
        assert!(think1.contains("<|obs|>\nOK: 408\n</|obs|>"));
        assert!(rec1.assistant.contains("408"));

        let _ = fs::remove_dir_all(&dir);
    }
}
