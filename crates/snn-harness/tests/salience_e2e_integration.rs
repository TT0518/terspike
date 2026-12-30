use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

use snn_harness::memory::L1_SOURCE_AUTO_SALIENCE;
use snn_harness::protocol::CallDetector;
use snn_harness::runner::PrefillSalience;
use snn_harness::{
    AppState, GenerationChunk, GenerationConfig, HarnessEngine, HarnessTokenizer, L3AnalyticsStore,
    MemoryStore, MemoryTier, PackedCpuGenerator, SalienceAxis, SalienceConfig, SalienceTracker,
    TokenGenerator, ToolExecutor, build_router,
};

fn temp_dir(tag: &str) -> std::path::PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "snn_harness_salience_e2e_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Deterministic byte-level generator that simulates realistic autoregressive prefill logits:
/// - Boilerplate tokens receive confident low-entropy predictions (`p_correct ≈ 0.993`).
/// - Tokens inside `high_entropy_substrings` (e.g. an embedded UUID) receive flat uniform logits
///   (`surprisal ≈ 8 bits/byte`), triggering Axis 1 (`Macro` / `Micro`).
/// - Tokens inside `betrayal_substrings` (e.g. a single-token condition flip like `"DENY"`)
///   receive confident *wrong* predictions (`p_wrong ≈ 0.996`, `p_actual` tiny), triggering Axis 2b
///   (`Violation`).
///
/// Recurrent `context_buffer` is completely cleared on `reset_state()`, proving post-`/reset`
/// retrieval relies exclusively on L1 SQLite memory (`mem_get`).
struct SyntheticSalienceGenerator {
    tokenizer: HarnessTokenizer,
    high_entropy_substrings: Vec<String>,
    betrayal_substrings: Vec<String>,
    context_buffer: Vec<String>,
    active_tokens: usize,
    scripted_responses: std::collections::VecDeque<String>,
}

impl SyntheticSalienceGenerator {
    fn new<I, S>(
        high_entropy_substrings: Vec<&str>,
        betrayal_substrings: Vec<&str>,
        responses: I,
    ) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            tokenizer: HarnessTokenizer::byte(),
            high_entropy_substrings: high_entropy_substrings
                .into_iter()
                .map(ToOwned::to_owned)
                .collect(),
            betrayal_substrings: betrayal_substrings
                .into_iter()
                .map(ToOwned::to_owned)
                .collect(),
            context_buffer: Vec::new(),
            active_tokens: 0,
            scripted_responses: responses.into_iter().map(Into::into).collect(),
        }
    }

    fn mark_ranges(text: &str, patterns: &[String]) -> Vec<bool> {
        let mut flags = vec![false; text.len()];
        for pat in patterns {
            if pat.is_empty() {
                continue;
            }
            let mut search_from = 0;
            while let Some(pos) = text[search_from..].find(pat.as_str()) {
                let abs = search_from + pos;
                for flag in &mut flags[abs..abs + pat.len()] {
                    *flag = true;
                }
                search_from = abs + pat.len();
            }
        }
        flags
    }

    fn build_prefill_logits(vocab: usize, actual_tok: usize, is_high_entropy: bool, is_betrayal: bool) -> Vec<f32> {
        if is_high_entropy {
            // Flat distribution across all 256 byte tokens (~8 bits surprisal per byte).
            vec![0.0_f32; vocab]
        } else if is_betrayal {
            // Confident prediction of a *different* token (entropy << 0.25 bits, huge surprisal on actual_tok).
            let expected_wrong = (actual_tok + 1) % vocab;
            let mut logits = vec![-12.0_f32; vocab];
            logits[expected_wrong] = 0.0_f32;
            logits
        } else {
            // Confident boilerplate prediction (`p(actual_tok) ≈ 0.994`, low surprisal & low entropy).
            let mut logits = vec![-10.5_f32; vocab];
            logits[actual_tok] = 0.0_f32;
            logits
        }
    }
}

impl TokenGenerator for SyntheticSalienceGenerator {
    fn reset_state(&mut self) {
        self.context_buffer.clear();
        self.active_tokens = 0;
    }

    fn ingest_text(&mut self, text: &str) -> anyhow::Result<()> {
        let ids = self.tokenizer.encode(text)?;
        self.active_tokens += ids.len();
        self.context_buffer.push(text.to_string());
        Ok(())
    }

    fn decode_tokens(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids)
    }

    fn ingest_text_with_salience(
        &mut self,
        text: &str,
        salience_cfg: Option<&SalienceConfig>,
    ) -> anyhow::Result<PrefillSalience> {
        let ids = self.tokenizer.encode(text)?;
        self.active_tokens += ids.len();
        self.context_buffer.push(text.to_string());

        let Some(cfg) = salience_cfg else {
            return Ok(PrefillSalience::default());
        };

        let high_ent = Self::mark_ranges(text, &self.high_entropy_substrings);
        let betrayal = Self::mark_ranges(text, &self.betrayal_substrings);
        let mut tracker = SalienceTracker::new(cfg.clone());
        let mut observed_tokens = Vec::with_capacity(ids.len());

        // Observe tokens 1..N predicted by preceding prefill steps 0..N-1.
        for (idx, &tok_id) in ids.iter().enumerate().skip(1) {
            let next_tok = tok_id as usize;
            let logits = Self::build_prefill_logits(
                256,
                next_tok,
                high_ent.get(idx).copied().unwrap_or(false),
                betrayal.get(idx).copied().unwrap_or(false),
            );
            tracker.observe_logits(&logits, next_tok);
            observed_tokens.push(tok_id);
        }

        Ok(PrefillSalience {
            spans: tracker.extract_spans(),
            observed_tokens,
        })
    }

    fn generate_until_call_or_stop(
        &mut self,
        _cfg: &GenerationConfig,
    ) -> anyhow::Result<GenerationChunk> {
        let raw = self
            .scripted_responses
            .pop_front()
            .unwrap_or_else(|| "Done.".to_string());
        let mut detector = CallDetector::new();
        let call = detector.push(&raw);
        let emitted = detector.take_buffer();
        let tokens = emitted.len().max(1);
        self.active_tokens += tokens;
        self.context_buffer.push(emitted.clone());
        Ok(GenerationChunk {
            emitted_text: emitted,
            tool_call: call,
            tokens_generated: tokens,
        })
    }

    fn state_bytes(&self) -> usize {
        294_912
    }

    fn backend_label(&self) -> String {
        "synthetic-salience-generator".to_string()
    }

    fn active_state_tokens(&self) -> usize {
        self.active_tokens
    }
}

#[test]
fn e2e_prefill_uuid_and_condition_flip_auto_pin_reset_and_mem_get() {
    let dir = temp_dir("uuid_flip_reset");
    let l2_path = dir.join("l2.sqlite");
    let l3_path = dir.join("l3.jsonl");

    let target_uuid = "7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a";
    let condition_flip = "DENY";

    // Long prompt with boilerplate flanking both an embedded UUID and a single-token condition flip.
    let long_prompt = format!(
        "Standard routine system telemetry log entry repeated normally for baseline context. \
         Standard routine system telemetry log entry repeated normally for baseline context. \
         deployment_token={target_uuid} \
         Standard routine system telemetry log entry repeated normally for baseline context. \
         Standard routine system telemetry log entry repeated normally for baseline context. \
         policy=allow policy=allow policy=allow policy={condition_flip} policy=allow policy=allow \
         Standard routine system telemetry log entry repeated normally for baseline context."
    );

    let generator = SyntheticSalienceGenerator::new(
        vec![target_uuid],
        vec![condition_flip],
        [
            // Turn 1 reply (no manual mem_put — pinning comes purely from Prefill salience!)
            "Acknowledged deployment context.".to_string(),
            // Turn 2 (after /reset): retrieve UUID from L1 via mem_get
            format!("<|call|>\nmem_get\n{target_uuid}\n</|call|>"),
            "Recovered UUID from L1 memory.".to_string(),
            // Turn 3 (after /reset): retrieve condition flip from L1 via mem_get
            format!("<|call|>\nmem_get\n{condition_flip}\n</|call|>"),
            "Recovered policy condition flip from L1 memory.".to_string(),
        ],
    );

    let mut engine = HarnessEngine::new(
        Box::new(generator),
        MemoryStore::open(&l2_path).unwrap(),
        ToolExecutor::default(),
        L3AnalyticsStore::new(&l3_path).unwrap(),
        GenerationConfig::default(),
    );
    assert!(engine.auto_salience_enabled());

    // 1. Turn 1: Prefill -> SalienceTracker -> pin_salience_spans -> L1 (source="auto_salience").
    let t1 = engine.handle_turn(&long_prompt).unwrap();
    assert!(
        t1.auto_salience_pinned >= 2,
        "expected both UUID and condition flip spans to be auto-pinned, got {}",
        t1.auto_salience_pinned
    );
    assert!(t1.active_state_tokens > 100);

    let l1_entries = engine.memory().l1_list().unwrap();
    assert!(l1_entries.len() >= 2);
    assert!(
        l1_entries
            .iter()
            .all(|e| e.source == L1_SOURCE_AUTO_SALIENCE && !e.verified && e.tier == MemoryTier::L1),
        "all auto-pinned entries must be unverified L1 rows with source='auto_salience': {l1_entries:#?}"
    );
    assert!(
        l1_entries.iter().any(|e| e.content.contains(target_uuid)),
        "L1 must contain the embedded UUID, got: {l1_entries:#?}"
    );
    assert!(
        l1_entries.iter().any(|e| e.content.contains(condition_flip)),
        "L1 must contain the condition flip token, got: {l1_entries:#?}"
    );
    // Anti-poisoning guardrail: L2 MUST remain completely untouched!
    assert!(
        engine.memory().l2_list().unwrap().is_empty(),
        "auto-salience entries must NEVER auto-promote to L2"
    );

    // 2. `/reset` wipes O(1) recurrent state to 0 tokens while keeping L1 auto-pinned entries intact.
    let reset = engine.handle_turn("/reset").unwrap();
    assert!(reset.was_reset);
    assert_eq!(reset.active_state_tokens, 0);
    assert_eq!(engine.memory().l1_list().unwrap().len(), l1_entries.len());
    assert!(engine.memory().l2_list().unwrap().is_empty());

    // 3. After `/reset`, `mem_get` accurately retrieves the pinned UUID from L1.
    let t2 = engine
        .handle_turn("What was the deployment_token UUID?")
        .unwrap();
    assert_eq!(t2.tool_calls.len(), 1);
    assert_eq!(t2.tool_calls[0].command, "mem_get");
    assert!(t2.tool_calls[0].ok);
    assert!(
        t2.tool_calls[0].observation.contains(target_uuid),
        "mem_get after /reset must return exact UUID, got: {}",
        t2.tool_calls[0].observation
    );

    // 4. After `/reset`, `mem_get` also retrieves the pinned condition flip from L1.
    let t3 = engine
        .handle_turn("What was the policy exception?")
        .unwrap();
    assert_eq!(t3.tool_calls.len(), 1);
    assert_eq!(t3.tool_calls[0].command, "mem_get");
    assert!(t3.tool_calls[0].ok);
    assert!(
        t3.tool_calls[0].observation.contains(condition_flip),
        "mem_get after /reset must return exact condition flip, got: {}",
        t3.tool_calls[0].observation
    );
    assert!(engine.memory().l2_list().unwrap().is_empty());

    // 5. Explicit human approval promotes an auto_salience L1 entry to L2 cleanly.
    let uuid_entry = engine
        .memory()
        .l1_list()
        .unwrap()
        .into_iter()
        .find(|e| e.content.contains(target_uuid))
        .expect("UUID entry must remain in L1");
    let promoted = engine
        .memory()
        .promote_l1_to_l2_human(uuid_entry.id)
        .unwrap()
        .expect("human promotion must succeed");
    assert_eq!(promoted.tier, MemoryTier::L2);
    assert_eq!(promoted.source, "human_approved");
    assert!(promoted.content.contains(target_uuid));
    assert_eq!(engine.memory().l2_list().unwrap().len(), 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn e2e_harness_observe_and_pin_hook_respects_toggle_and_packed_cpu_prefill() {
    use snn_model::SpikingRwkvConfig;

    let dir = temp_dir("hook_and_packed");
    let l3_path = dir.join("l3.jsonl");

    // 1. Test `HarnessEngine::observe_and_pin_prefill_logits` hook directly + toggle off/on.
    let mut engine = HarnessEngine::new(
        Box::new(SyntheticSalienceGenerator::new(vec![], vec![], ["ok"])),
        MemoryStore::open_in_memory().unwrap(),
        ToolExecutor::default(),
        L3AnalyticsStore::new(&l3_path).unwrap(),
        GenerationConfig::default(),
    )
    .with_auto_salience(false);

    let uuid = "7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a";
    let text = format!(
        "{}{}{}",
        "a".repeat(80),
        uuid,
        "a".repeat(80),
    );
    let tokens: Vec<usize> = text.as_bytes().iter().map(|&b| b as usize).collect();
    let uuid_start = 80usize;
    let uuid_end = 80 + uuid.len();

    let owned_logits: Vec<Vec<f32>> = tokens
        .iter()
        .enumerate()
        .map(|(i, &tok)| {
            let is_uuid = i >= uuid_start && i < uuid_end;
            SyntheticSalienceGenerator::build_prefill_logits(256, tok, is_uuid, false)
        })
        .collect();
    let step_refs: Vec<(&[f32], usize)> = owned_logits
        .iter()
        .zip(tokens.iter())
        .map(|(l, &t)| (l.as_slice(), t))
        .collect();

    let decode_usize = |ids: &[usize]| {
        let bs: Vec<u8> = ids.iter().filter_map(|&x| u8::try_from(x).ok()).collect();
        String::from_utf8_lossy(&bs).into_owned()
    };

    // Disabled -> no-op.
    let (spans_off, pinned_off) = engine
        .observe_and_pin_prefill_logits(&step_refs, &tokens, decode_usize)
        .unwrap();
    assert!(spans_off.is_empty());
    assert!(pinned_off.is_empty());
    assert!(engine.memory().l1_list().unwrap().is_empty());

    // Enabled -> extracts Axis 1 span & pins UUID strictly into L1 (even if verified_ok is set!).
    engine.set_auto_salience(true);
    engine.memory_mut().mark_verified_ok();
    let (spans_on, pinned_on) = engine
        .observe_and_pin_prefill_logits(&step_refs, &tokens, decode_usize)
        .unwrap();
    assert!(!spans_on.is_empty());
    assert!(
        spans_on
            .iter()
            .any(|s| matches!(s.axis, SalienceAxis::Macro | SalienceAxis::Micro))
    );
    assert!(!pinned_on.is_empty());
    assert!(pinned_on.iter().any(|e| e.content.contains(uuid)));
    assert!(
        pinned_on
            .iter()
            .all(|e| e.source == L1_SOURCE_AUTO_SALIENCE && !e.verified)
    );
    assert!(engine.memory().l2_list().unwrap().is_empty());

    // 2. Verify real `PackedCpuGenerator` prefill salience path runs cleanly end-to-end.
    let model_cfg = SpikingRwkvConfig::new(256, 32, 1);
    let device = {
        #[cfg(feature = "cuda")]
        {
            burn::prelude::Device::cuda(0)
        }
        #[cfg(all(not(feature = "cuda"), feature = "vulkan"))]
        {
            burn::prelude::Device::vulkan(Default::default())
        }
        #[cfg(all(not(feature = "cuda"), not(feature = "vulkan"), feature = "metal"))]
        {
            burn::prelude::Device::metal(Default::default())
        }
        #[cfg(all(
            not(feature = "cuda"),
            not(feature = "vulkan"),
            not(feature = "metal")
        ))]
        {
            burn::prelude::Device::flex()
        }
    };
    let packed = model_cfg.init(&device).into_packed_inference();
    let cpu_gen = PackedCpuGenerator::new(packed, HarnessTokenizer::byte(), 7);
    let mut packed_engine = HarnessEngine::new(
        Box::new(cpu_gen),
        MemoryStore::open_in_memory().unwrap(),
        ToolExecutor::default(),
        L3AnalyticsStore::new(dir.join("l3_packed.jsonl")).unwrap(),
        GenerationConfig {
            max_tokens_per_round: 4,
            max_tool_rounds: 1,
            temperature: 0.0,
            ..GenerationConfig::default()
        },
    );
    let resp = packed_engine
        .handle_turn("Check UUID 7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a in prefill")
        .unwrap();
    assert!(resp.active_state_tokens > 0);
    assert!(packed_engine.memory().l2_list().unwrap().is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn e2e_cockpit_api_exposes_auto_salience_source_and_preserves_across_reset() {
    let dir = temp_dir("cockpit_salience");
    let l3_path = dir.join("l3.jsonl");
    let export_path = dir.join("rft.jsonl");
    let target_uuid = "7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a";

    let generator = SyntheticSalienceGenerator::new(
        vec![target_uuid],
        vec![],
        ["Acknowledged.".to_string()],
    );
    let engine = HarnessEngine::new(
        Box::new(generator),
        MemoryStore::open_in_memory().unwrap(),
        ToolExecutor::default(),
        L3AnalyticsStore::new(&l3_path).unwrap(),
        GenerationConfig::default(),
    );
    let app = build_router(AppState::new(engine, export_path));

    let prompt = format!(
        "Routine telemetry baseline text repeated for calibration. \
         Routine telemetry baseline text repeated for calibration. \
         id={target_uuid} \
         Routine telemetry baseline text repeated for calibration."
    );

    // 1. POST /api/chat triggers Prefill auto-salience pinning into L1.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/chat")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({ "message": prompt }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let chat_json: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert!(chat_json["auto_salience_pinned"].as_u64().unwrap() >= 1);

    // 2. POST /api/reset clears recurrent state while preserving auto_salience L1 entries.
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

    // 3. GET /api/l1 returns the preserved entry with `source == "auto_salience"`; L2 is empty.
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/api/l1").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let l1_json: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let entries = l1_json["entries"].as_array().unwrap();
    assert!(
        entries
            .iter()
            .any(|e| e["source"] == "auto_salience"
                && e["content"].as_str().unwrap().contains(target_uuid))
    );

    let resp = app
        .oneshot(Request::builder().uri("/api/l2").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let l2_json: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert!(l2_json["entries"].as_array().unwrap().is_empty());

    let _ = fs::remove_dir_all(&dir);
}
