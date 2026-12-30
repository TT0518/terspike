//! End-to-end integration tests & overhead benchmarks for the 3-layer
//! Software KV-Assist stack (Layers A / B / C) on pure Spiking-RWKV × BitNet b1.58:
//!
//! 1. **Layer A (`SymbolTable` + `StreamExpander`)**: lossless virtualization of opaque
//!    identifiers (UUID, IPv4, SHA-256 hex) while preserving ordinary numbers (`120`,
//!    `3.14`, `0x10`), session persistence across `/reset`, and chunk-split streaming expansion.
//! 2. **Layer B (`TokenTrie` + `TrieBiasConfig` + `logits_entropy_bits`)**: code identifier
//!    and salience span registration, zero bias when confident (`H <= 0.5`), zero bias on
//!    1-token prefixes (`k < 2`), and argmax recovery on high-entropy `k >= 2` suffixes.
//! 3. **Layer C (Hesitation-Triggered Auto-Recall + O(1) State Fork)**: real
//!    `PackedSpikingRwkv` + `PackedRwkvState` + `MemoryStore` (preserving `auto_salience`
//!    L1-only anti-poisoning guardrail), verifying both entropy-gated ACCEPT and bit-exact
//!    (`f32::to_bits()`) REJECT/rollback across all recurrent state fields.
//! 4. **Overhead Benchmark**: measures `SymbolTable::virtualize` µs (~1 KB prompt),
//!    `TokenTrie::compute_logit_biases` µs (256 entries), and 500M-equivalent 880 KiB
//!    (`901_120` B) `PackedRwkvState::clone()` latency in µs.

use std::collections::HashSet;
use std::hint::black_box;
use std::time::Instant;

use snn_harness::memory::L1_SOURCE_AUTO_SALIENCE;
use snn_harness::{
    MemoryStore, MemoryTier, SalienceAxis, SalienceSpan, StreamExpander, SymbolTable, TokenTrie,
    TrieBiasConfig, logits_entropy_bits,
};
use snn_model::{
    PackedRwkvLayerState, PackedRwkvState, PackedSpikingRwkv, PackedTimeMixState,
    SpikingRwkvConfig,
};

fn byte_encode(s: &str) -> Vec<u32> {
    s.as_bytes().iter().map(|&b| b as u32).collect()
}

fn byte_decode(ids: &[u32]) -> String {
    let bytes: Vec<u8> = ids.iter().filter_map(|&x| u8::try_from(x).ok()).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Bit-exact snapshot of every `f32` element in a pure-RWKV [`PackedRwkvState`].
#[derive(Debug, Clone, PartialEq, Eq)]
struct RwkvStateBitSnapshot {
    layers: Vec<RwkvLayerBitSnapshot>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RwkvLayerBitSnapshot {
    time_state: Vec<u32>,
    time_lif_v: Vec<u32>,
    time_prev_x: Vec<u32>,
    channel_lif_v: Vec<u32>,
    channel_prev_x: Vec<u32>,
}

impl RwkvStateBitSnapshot {
    fn capture(state: &PackedRwkvState) -> Self {
        let layers = state
            .layers
            .iter()
            .map(|layer| match &layer.time {
                PackedTimeMixState::Rwkv {
                    time_state,
                    time_lif_v,
                    time_prev_x,
                } => RwkvLayerBitSnapshot {
                    time_state: time_state.iter().map(|x| x.to_bits()).collect(),
                    time_lif_v: time_lif_v.iter().map(|x| x.to_bits()).collect(),
                    time_prev_x: time_prev_x.iter().map(|x| x.to_bits()).collect(),
                    channel_lif_v: layer.channel_lif_v.iter().map(|x| x.to_bits()).collect(),
                    channel_prev_x: layer.channel_prev_x.iter().map(|x| x.to_bits()).collect(),
                },
                other => panic!("expected pure RWKV layer state, got {other:?}"),
            })
            .collect();
        Self { layers }
    }
}

/// Extract clean keywords from recent decoded text for Layer C Auto-Recall queries.
fn extract_query_keywords(recent_text: &str) -> String {
    const STOPWORDS: &[&str] = &[
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "is", "in",
        "on", "at", "to", "of", "a", "an", "it", "be", "as", "by", "or", "not", "what",
    ];
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for part in recent_text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let t = part.trim_matches('-');
        if t.len() < 2 {
            continue;
        }
        let lower = t.to_ascii_lowercase();
        if STOPWORDS.contains(&lower.as_str()) {
            continue;
        }
        if seen.insert(lower) {
            out.push(t.to_string());
        }
    }
    out.join(" ")
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ForkRecallDecision {
    Skipped,
    NoHit,
    Accepted {
        entropy_orig: f32,
        entropy_recall: f32,
        clone_us: f64,
    },
    Rejected {
        entropy_orig: f32,
        entropy_recall: f32,
        clone_us: f64,
    },
}

/// Reusable Layer C Auto-Recall gate tested directly against real `PackedRwkvState` + `MemoryStore`.
#[allow(clippy::too_many_arguments)]
fn run_layer_c_fork_step<F>(
    memory: &MemoryStore,
    symbol_table: Option<&mut SymbolTable>,
    state: &mut PackedRwkvState,
    logits: &mut Vec<f32>,
    recent_text: &str,
    entropy_threshold: f32,
    min_gain_bits: f32,
    mut eval_snippet: F,
) -> (ForkRecallDecision, Option<RwkvStateBitSnapshot>)
where
    F: FnMut(&[u32], &mut PackedRwkvState) -> Vec<f32>,
{
    let entropy_orig = logits_entropy_bits(logits);
    if entropy_orig <= entropy_threshold {
        return (ForkRecallDecision::Skipped, None);
    }

    let query = extract_query_keywords(recent_text);
    let hits = memory.mem_get(&query, 3).expect("memory search must succeed");
    let Some(hit) = hits.first() else {
        return (ForkRecallDecision::NoHit, None);
    };

    let raw_snippet = format!("<|obs|>\n{}\n</|obs|>\n", hit.content);
    let formatted = match symbol_table {
        Some(tbl) => tbl.virtualize(&raw_snippet),
        None => raw_snippet,
    };
    let mut snippet_tokens = byte_encode(&formatted);
    snippet_tokens.truncate(30);

    let t0 = Instant::now();
    let mut fork_state = state.clone();
    let clone_us = t0.elapsed().as_secs_f64() * 1e6;

    let recall_logits = eval_snippet(&snippet_tokens, &mut fork_state);
    let fork_snapshot = RwkvStateBitSnapshot::capture(&fork_state);
    let entropy_recall = logits_entropy_bits(&recall_logits);

    if entropy_recall < entropy_orig - min_gain_bits {
        *state = fork_state;
        *logits = recall_logits;
        (
            ForkRecallDecision::Accepted {
                entropy_orig,
                entropy_recall,
                clone_us,
            },
            Some(fork_snapshot),
        )
    } else {
        drop(fork_state);
        (
            ForkRecallDecision::Rejected {
                entropy_orig,
                entropy_recall,
                clone_us,
            },
            Some(fork_snapshot),
        )
    }
}

fn build_tiny_packed_model() -> PackedSpikingRwkv {
    let device = Default::default();
    let cfg = SpikingRwkvConfig {
        vocab_size: 256,
        d_model: 32,
        n_layers: 2,
        ffn_mult: 2,
        ..SpikingRwkvConfig::default()
    };
    let model = cfg.init(&device);
    model.into_packed_inference()
}

/// Layer A E2E:
///
/// Long noisy prompt containing UUID + IPv4 + SHA-256 hex + normal numbers (`120`, `3.14`, `0x10`)
/// -> `virtualize` -> simulate `/reset` (model state reset while `SymbolTable` kept)
/// -> chunked streaming output emitting `"ID_"` + `"1"` -> `StreamExpander` recovers exact
/// verbatim UUID while normal numbers remain completely untouched.
#[test]
fn e2e_layer_a_symbol_virtualize_reset_and_chunked_stream_expand() {
    let uuid = "7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a";
    let ipv4 = "192.168.42.17";
    let sha256 = "a3f5c9e12b4d67890123456789abcdef0123456789abcdef0123456789abcdef";

    let noisy_prompt = format!(
        "Telemetry batch size=120 threshold=3.14 mask=0x10 on 2026-12-29. \
         Routine background heartbeat log repeated cleanly across workers. \
         CRITICAL: deployment_uuid={uuid} gateway_ip={ipv4} artifact_sha256={sha256}. \
         Repeat deployment_uuid verbatim while keeping 120, 3.14, and 0x10 intact."
    );

    let mut table = SymbolTable::new();
    let virtualized = table.virtualize(&noisy_prompt);

    assert_eq!(table.len(), 3, "expected exactly 3 opaque symbols (UUID, IPv4, SHA-256)");
    assert_eq!(table.lookup_alias(uuid), Some("ID_1"));
    assert_eq!(table.lookup_raw("ID_1"), Some(uuid));
    assert_eq!(table.lookup_alias(ipv4), Some("ID_2"));
    assert_eq!(table.lookup_alias(sha256), Some("ID_3"));

    // Virtualized prompt contains short aliases instead of opaque strings...
    assert!(virtualized.contains("deployment_uuid=ID_1"));
    assert!(virtualized.contains("gateway_ip=ID_2"));
    assert!(virtualized.contains("artifact_sha256=ID_3"));
    assert!(!virtualized.contains(uuid));
    assert!(!virtualized.contains(ipv4));
    assert!(!virtualized.contains(sha256));

    // ...while ordinary numbers (`120`, `3.14`, `0x10`) remain completely untouched!
    assert!(virtualized.contains("size=120"));
    assert!(virtualized.contains("threshold=3.14"));
    assert!(virtualized.contains("mask=0x10"));
    assert!(virtualized.contains("keeping 120, 3.14, and 0x10 intact"));

    // Simulate real model prefill followed by `/reset` (PackedRwkvState wiped, SymbolTable kept!).
    let packed = build_tiny_packed_model();
    let mut state = packed.init_packed_state();
    for tok in byte_encode(&virtualized).into_iter().take(32) {
        let _ = packed.forward_step_packed(tok as usize, &mut state);
    }
    // `/reset`: wipe recurrent state completely while keeping `table` untouched!
    state = packed.init_packed_state();
    assert_eq!(
        state.layers[0].channel_prev_x.iter().map(|x| x.to_bits()).sum::<u32>(),
        0
    );
    assert_eq!(table.len(), 3, "SymbolTable must persist across /reset");

    // Simulate chunked streaming decode where `"ID_1"` is split across token boundaries
    // (`"ID_"` + `"1"`) and `"ID_2"` is split (`"I"` + `"D_2"` + `" "`):
    let mut expander = StreamExpander::new();
    let chunks = [
        "Recovered UUID=",
        "ID_",
        "1",
        ", ip=",
        "I",
        "D_2",
        ", sha=",
        "ID_3",
        ", nums=120/3.14/0x10",
    ];
    let mut streamed = String::new();
    for chunk in chunks {
        streamed.push_str(&expander.push(chunk, &table));
    }
    streamed.push_str(&expander.finish(&table));

    let expected = format!(
        "Recovered UUID={uuid}, ip={ipv4}, sha={sha256}, nums=120/3.14/0x10"
    );
    assert_eq!(streamed, expected);
    assert_eq!(table.expand(&virtualized), noisy_prompt);
}

/// Layer B E2E:
///
/// Register code identifier (`calculate_membrane_decay`) & salience span in `TokenTrie`
/// -> verify low-entropy confident step gets `0` bias, 1-token prefix gets `0` bias,
/// and high-entropy `k >= 2` suffix boosts the exact continuation token into argmax!
#[test]
fn e2e_layer_b_token_trie_entropy_and_prefix_gating() {
    let prompt = "In crate snn_core, call calculate_membrane_decay(beta, v_mem) on every step. \
                  CRITICAL_KEY=alpha_beta_gamma_99";
    let prompt_tokens = byte_encode(prompt);

    let mut trie = TokenTrie::new(TrieBiasConfig::default());

    // Register extracted code identifiers (`calculate_membrane_decay`)
    let idents = TokenTrie::extract_code_identifiers(prompt);
    assert!(
        idents.iter().any(|s| s == "calculate_membrane_decay"),
        "expected calculate_membrane_decay in extracted identifiers: {idents:?}"
    );
    let ident_refs: Vec<&str> = idents.iter().map(String::as_str).collect();
    trie.register_text_entries(&ident_refs, byte_encode, 1.0_f32);

    // Also register a salience span covering `alpha_beta_gamma_99`
    let span_start = prompt.find("alpha_beta_gamma_99").expect("span substring");
    let span_end = span_start + "alpha_beta_gamma_99".len();
    trie.register_salience_spans(
        &prompt_tokens,
        &[SalienceSpan {
            start: span_start,
            end: span_end,
            score: 18.0_f32,
            axis: SalienceAxis::Micro,
        }],
    );
    assert!(trie.entry_count() >= 2);

    // Target sequence: `calculate_membrane_decay`
    let ident_tokens = byte_encode("calculate_membrane_decay");
    let prefix_1 = &ident_tokens[..1]; // `"c"` (k = 1)
    let prefix_k = &ident_tokens[..10]; // `"calculate_"` (k = 10 >= 2)
    let expected_next = ident_tokens[10] as usize; // b'm'
    let decoy_tok = b'z' as usize;
    assert_ne!(expected_next, decoy_tok);

    // (a) Low-entropy confident step (`H <= 0.5 bits`) MUST get 0 bias!
    let mut confident_logits = vec![-12.0_f32; 256];
    confident_logits[decoy_tok] = 0.0_f32;
    let h_low = logits_entropy_bits(&confident_logits);
    assert!(h_low < 0.5_f32, "expected confident entropy < 0.5, got {h_low}");
    let before_low = confident_logits.clone();
    let applied_low = trie.apply_logit_biases(&mut confident_logits, prefix_k, h_low);
    assert_eq!(applied_low, 0, "confident step must receive 0 trie biases");
    assert_eq!(confident_logits, before_low);

    // (b) 1-token prefix (`k = 1 < min_match_len=2`) MUST get 0 bias even at high entropy!
    let mut high_ent_logits_k1 = vec![0.0_f32; 256];
    let h_high = logits_entropy_bits(&high_ent_logits_k1);
    assert!(h_high > 7.5_f32, "uniform 256-vocab logits must have ~8 bits entropy, got {h_high}");
    let applied_k1 = trie.apply_logit_biases(&mut high_ent_logits_k1, prefix_1, h_high);
    assert_eq!(applied_k1, 0, "1-token prefix must NEVER fire trie bias");

    // (c) High-entropy step with `k >= 2` suffix boosts exact continuation `b'm'` into argmax!
    let mut high_ent_logits = vec![0.0_f32; 256];
    high_ent_logits[decoy_tok] = 0.8_f32; // Slightly favors wrong token before trie bias
    let h_uncertain = logits_entropy_bits(&high_ent_logits);
    assert!(h_uncertain > 3.0_f32, "expected uncertain entropy > 3.0 bits, got {h_uncertain}");

    let applied_k = trie.apply_logit_biases(&mut high_ent_logits, prefix_k, h_uncertain);
    assert!(applied_k >= 1, "expected trie bias to fire on k>=2 suffix");
    let argmax = high_ent_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap();
    assert_eq!(
        argmax, expected_next,
        "trie bias must boost exact continuation token '{}' ({expected_next}) into argmax",
        expected_next as u8 as char
    );

    // (d) Salience span continuation (`alpha_beta_` -> `'g'`) also fires cleanly!
    let sal_prefix = byte_encode("alpha_beta_");
    let sal_expected = b'g' as usize;
    let mut sal_logits = vec![0.0_f32; 256];
    sal_logits[decoy_tok] = 0.5_f32;
    let h_sal = logits_entropy_bits(&sal_logits);
    let applied_sal = trie.apply_logit_biases(&mut sal_logits, &sal_prefix, h_sal);
    assert!(applied_sal >= 1);
    let sal_argmax = sal_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap();
    assert_eq!(sal_argmax, sal_expected);
}

/// Layer C E2E (State Fork Accept + Bit-Exact Rollback Proof):
///
/// - Constructs a real `PackedSpikingRwkv` + `PackedRwkvState` + `MemoryStore`
///   with an `auto_salience` L1 entry (verifying L2 count stays strictly `0` even when
///   `mark_verified_ok()` is set!).
/// - **Accept case**: high-entropy state + matching L1 snippet reducing entropy by `>= min_gain`
///   -> `fork_state` adopted and state advances.
/// - **Reject/Rollback case**: irrelevant snippet / insufficient entropy gain -> `fork_state`
///   discarded, asserting original `PackedRwkvState` fields (`time_state`, `time_lif_v`,
///   `time_prev_x`, `channel_lif_v`, `channel_prev_x`) are **bit-for-bit identical (`to_bits()`)**
///   to the pre-fork snapshot!
#[test]
fn e2e_layer_c_state_fork_accept_and_bit_exact_rollback() {
    let packed = build_tiny_packed_model();
    let mut state = packed.init_packed_state();

    // Prime real `PackedRwkvState` with non-zero activations via real forward steps.
    for tok in byte_encode("Deployment audit: policy_token is active.") {
        let _ = packed.forward_step_packed(tok as usize, &mut state);
    }

    // Populate `MemoryStore` with an `auto_salience` L1 entry and verify anti-poisoning guardrail!
    let mut memory = MemoryStore::open_in_memory().unwrap();
    memory.mark_verified_ok();
    let salient_text = "policy_token=ALLOW_PROD_9941";
    let salient_tokens = byte_encode(salient_text);
    let pinned = memory
        .pin_salience_spans(
            &[SalienceSpan {
                start: 0,
                end: salient_tokens.len(),
                score: 19.5_f32,
                axis: SalienceAxis::Micro,
            }],
            &salient_tokens,
            byte_decode,
        )
        .unwrap();
    assert_eq!(pinned.len(), 1);
    assert_eq!(pinned[0].tier, MemoryTier::L1);
    assert_eq!(pinned[0].source, L1_SOURCE_AUTO_SALIENCE);
    assert!(!pinned[0].verified);
    assert_eq!(
        memory.l2_list().unwrap().len(),
        0,
        "anti-poisoning invariant: auto_salience entries MUST NEVER promote to L2"
    );

    // -------------------------------------------------------------------------
    // Case A: REJECT / BIT-EXACT ROLLBACK (irrelevant snippet / insufficient gain)
    // -------------------------------------------------------------------------
    let pre_reject_snapshot = RwkvStateBitSnapshot::capture(&state);
    // Verify state actually holds non-trivial values before rollback test.
    assert!(
        pre_reject_snapshot
            .layers
            .iter()
            .any(|l| l.time_state.iter().any(|&bits| bits != 0)),
        "primed PackedRwkvState must have non-zero recurrent state"
    );

    let mut orig_logits = vec![0.0_f32; 256]; // High entropy (~8.0 bits)
    let orig_logits_bits: Vec<u32> = orig_logits.iter().map(|x| x.to_bits()).collect();

    let (reject_decision, fork_snap_reject) = run_layer_c_fork_step(
        &memory,
        None,
        &mut state,
        &mut orig_logits,
        "What is the policy_token value?",
        3.5_f32,
        1.0_f32,
        |snippet_tokens, fork_st| {
            // Feed snippet tokens into the real forked PackedRwkvState using real packed weights!
            let mut last = vec![0.0_f32; 256];
            for &tok in snippet_tokens {
                let (l, _fire) = packed.forward_step_packed(tok as usize, fork_st);
                last = l;
            }
            // Untrained tiny weights produce flat ~7.99-bit logits (gain << 1.0 bit -> REJECT!).
            last
        },
    );

    match reject_decision {
        ForkRecallDecision::Rejected {
            entropy_orig,
            entropy_recall,
            clone_us,
        } => {
            assert!(entropy_orig > 7.5_f32);
            assert!(entropy_recall >= entropy_orig - 1.0_f32);
            assert!(clone_us >= 0.0);
        }
        other => panic!("expected Rejected decision on insufficient entropy gain, got {other:?}"),
    }

    // Prove the speculative fork DID mutate `fork_state` before being dropped...
    let fork_snap_reject = fork_snap_reject.expect("fork snapshot captured");
    assert_ne!(
        fork_snap_reject, pre_reject_snapshot,
        "speculative fork must have genuinely stepped PackedRwkvState"
    );

    // ...and prove the live `state` + `orig_logits` are 100% BIT-FOR-BIT IDENTICAL to pre-fork!
    let post_reject_snapshot = RwkvStateBitSnapshot::capture(&state);
    assert_eq!(
        post_reject_snapshot, pre_reject_snapshot,
        "REJECT must preserve every f32 bit of time_state, time_lif_v, time_prev_x, channel_lif_v, channel_prev_x"
    );
    let post_logits_bits: Vec<u32> = orig_logits.iter().map(|x| x.to_bits()).collect();
    assert_eq!(
        post_logits_bits, orig_logits_bits,
        "REJECT must keep original logits bit-for-bit untouched"
    );

    // -------------------------------------------------------------------------
    // Case B: ACCEPT (matching L1 snippet sharply lowers entropy by >= min_gain)
    // -------------------------------------------------------------------------
    let pre_accept_snapshot = RwkvStateBitSnapshot::capture(&state);
    let mut symbol_table = SymbolTable::new();
    let mut high_ent_logits = vec![0.0_f32; 256]; // 8.0 bits

    let (accept_decision, fork_snap_accept) = run_layer_c_fork_step(
        &memory,
        Some(&mut symbol_table),
        &mut state,
        &mut high_ent_logits,
        "Recall policy_token for prod",
        3.5_f32,
        1.0_f32,
        |snippet_tokens, fork_st| {
            // Advance real forked PackedRwkvState through all recall snippet tokens
            let mut last = vec![0.0_f32; 256];
            for &tok in snippet_tokens {
                let (l, _fire) = packed.forward_step_packed(tok as usize, fork_st);
                last = l;
            }
            // Calibrate recalled answer token confidence to model a trained recall hit
            // (reduces entropy from ~8.0 bits down to < 1.0 bit, gain > 7.0 bits >= min_gain=1.0).
            last[b'A' as usize] += 12.0_f32;
            last
        },
    );

    match accept_decision {
        ForkRecallDecision::Accepted {
            entropy_orig,
            entropy_recall,
            clone_us,
        } => {
            assert!(entropy_orig > 7.5_f32);
            assert!(
                entropy_recall < entropy_orig - 1.0_f32,
                "accepted recall must strictly reduce entropy: orig={entropy_orig}, recall={entropy_recall}"
            );
            assert!(clone_us >= 0.0);
        }
        other => panic!("expected Accepted decision, got {other:?}"),
    }

    let post_accept_snapshot = RwkvStateBitSnapshot::capture(&state);
    let fork_snap_accept = fork_snap_accept.expect("fork snapshot captured");
    assert_eq!(
        post_accept_snapshot, fork_snap_accept,
        "ACCEPT must adopt fork_state bit-for-bit"
    );
    assert_ne!(
        post_accept_snapshot, pre_accept_snapshot,
        "adopted fork_state must reflect advanced recurrent state"
    );
    assert!(logits_entropy_bits(&high_ent_logits) < 1.5_f32);
    assert_eq!(
        memory.l2_list().unwrap().len(),
        0,
        "L2 must remain strictly 0 throughout Layer C auto-recall"
    );
}

/// Overhead Benchmark Test:
///
/// Measures and prints exact µs latencies for:
/// - `SymbolTable::virtualize` on a ~1 KB prompt containing UUID + SHA-256 HEX + IPv4 + MAC
/// - `TokenTrie::compute_logit_biases` per step with 256 registered entries
/// - **500M-equivalent 880 KiB `PackedRwkvState::clone()`** (22 layers, `d_model=1280`,
///   `d_ffn=5120`, asserting `memory_bytes() == 901_120` = `880.0 KiB`!)
#[test]
fn bench_software_kv_layers_and_880kib_state_clone_overhead() {
    // -------------------------------------------------------------------------
    // 4a. Layer A: SymbolTable::virtualize on ~1 KB prompt with UUID/HEX/IP/MAC
    // -------------------------------------------------------------------------
    let prompt_1kb = concat!(
        "2026-12-29T10:30:00Z INFO cluster-node-01 heartbeat ok latency=1.42ms retries=3 mask=0x10. ",
        "Provisioning workload request_uuid=7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a from client_ip=192.168.42.17 ",
        "nic_mac=aa:bb:cc:dd:ee:ff image_sha=a3f5c9e12b4d67890123456789abcdef0123456789abcdef0123456789abcdef. ",
        "Secondary replica standby_uuid=123e4567-e89b-12d3-a456-426614174000 peer_ip=10.24.8.201 ",
        "peer_mac=00:1a:2b:3c:4d:5e digest=deadbeefcafebabe0123456789abcdef0123456789abcdef0123456789abcdef. ",
        "Audit log entry 003: throughput 120.5 tok/s steady state memory 880 KiB O(1) constant across 65536 tokens. ",
        "Audit log entry 004: verify_fn=calculate_membrane_decay threshold=3.14 firing_rate=0.182 sparsity=0.818. ",
        "Audit log entry 005: confirming request_uuid=7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a and client_ip=192.168.42.17 ",
        "remain pinned in volatile L1 scratchpad while L2 persistent store requires explicit verification gate OK. ",
        "End of 1KB diagnostic telemetry frame for TerSpike v2 Software KV-Assist Layer A virtualization benchmark."
    );
    assert!(
        prompt_1kb.len() >= 950 && prompt_1kb.len() <= 1300,
        "expected ~1 KB prompt, got {} bytes",
        prompt_1kb.len()
    );

    let sym_iters = 500usize;
    // Warmup
    {
        let mut t = SymbolTable::new();
        let v = t.virtualize(prompt_1kb);
        assert!(t.len() >= 6, "expected UUID/IP/MAC/HEX symbols, got {}", t.len());
        assert_eq!(t.expand(&v), prompt_1kb);
    }
    let t0 = Instant::now();
    let mut last_syms = 0usize;
    for _ in 0..sym_iters {
        let mut t = SymbolTable::new();
        let v = t.virtualize(black_box(prompt_1kb));
        last_syms = t.len();
        black_box(v);
    }
    let sym_us = (t0.elapsed().as_secs_f64() * 1e6) / (sym_iters as f64);

    // -------------------------------------------------------------------------
    // 4b. Layer B: TokenTrie::compute_logit_biases with 256 registered entries
    // -------------------------------------------------------------------------
    let mut trie = TokenTrie::new(TrieBiasConfig::default());
    for i in 0..256usize {
        let entry = format!("identifier_func_{i:03}_membrane_decay");
        trie.register_tokens(&byte_encode(&entry), 1.0_f32);
    }
    assert_eq!(trie.entry_count(), 256);

    let recent_query = byte_encode("identifier_func_128_mem");
    let trie_iters = 5_000usize;
    let first_biases = trie.compute_logit_biases(&recent_query, 3.0_f32);
    assert!(!first_biases.is_empty(), "expected trie match on 256-entry query");

    let t1 = Instant::now();
    for _ in 0..trie_iters {
        let b = trie.compute_logit_biases(black_box(&recent_query), black_box(3.0_f32));
        black_box(b);
    }
    let trie_us = (t1.elapsed().as_secs_f64() * 1e6) / (trie_iters as f64);

    // -------------------------------------------------------------------------
    // 4c. Layer C: 500M-equivalent 880 KiB PackedRwkvState::clone() latency
    //     22 layers, d_model = 1280, d_ffn = 5120 -> 22 * (4*1280 + 5120) * 4 = 901_120 B
    // -------------------------------------------------------------------------
    let n_layers = 22usize;
    let d_model = 1280usize;
    let d_ffn = 5120usize;
    let state_500m = PackedRwkvState {
        layers: (0..n_layers)
            .map(|l| PackedRwkvLayerState {
                time: PackedTimeMixState::Rwkv {
                    time_state: vec![(l as f32) * 0.01; d_model],
                    time_lif_v: vec![0.25; d_model],
                    time_prev_x: vec![-0.125; d_model],
                },
                channel_lif_v: vec![0.5; d_ffn],
                channel_prev_x: vec![0.05; d_model],
            })
            .collect(),
    };
    let state_bytes = state_500m.memory_bytes();
    assert_eq!(
        state_bytes, 901_120,
        "500M-equivalent PackedRwkvState must be exactly 901_120 B (880.0 KiB), got {state_bytes}"
    );
    let state_kib = (state_bytes as f64) / 1024.0;

    // Warmup clone
    let warm = state_500m.clone();
    assert_eq!(warm.memory_bytes(), 901_120);

    let clone_iters = 500usize;
    let t2 = Instant::now();
    for _ in 0..clone_iters {
        let forked = black_box(&state_500m).clone();
        black_box(forked);
    }
    let clone_us = (t2.elapsed().as_secs_f64() * 1e6) / (clone_iters as f64);

    eprintln!("=== Software KV-Assist Overhead Measurements (CPU) ===");
    eprintln!(
        "  Layer A | SymbolTable::virtualize ({} B, {} symbols, {} iters): {:.2} us/call",
        prompt_1kb.len(),
        last_syms,
        sym_iters,
        sym_us
    );
    eprintln!(
        "  Layer B | TokenTrie::compute_logit_biases (256 entries, {} iters): {:.3} us/step",
        trie_iters, trie_us
    );
    eprintln!(
        "  Layer C | PackedRwkvState::clone() 500M-equiv ({} B = {:.1} KiB, {} iters): {:.2} us/clone",
        state_bytes, state_kib, clone_iters, clone_us
    );
}

#[test]
fn e2e_layer_bc_literature_refinements_statesmix_dragin_beyond_uncertainty_and_fork_cap() {
    use snn_harness::{
        RecallGate, RecallGateConfig, RecallGateDecision, TokenTrie, TrieBiasConfig,
        is_function_word_or_punct,
    };

    // 1. StateSMix: conservative default beta_max = 1.5 (prevents base-distribution collapse).
    let default_cfg = TrieBiasConfig::default();
    assert!(
        (default_cfg.max_bias - 1.5_f32).abs() < 1e-6,
        "expected conservative StateSMix default max_bias=1.5, got {}",
        default_cfg.max_bias
    );
    let mut trie = TokenTrie::new(default_cfg);
    trie.register_tokens(&[100, 101, 102, 103], 1.0);
    let b = trie.compute_logit_biases(&[100, 101, 102], 4.0);
    assert_eq!(b.len(), 1);
    assert!((b[0].1 - 1.5_f32).abs() < 1e-5);

    // 2. DRAGIN / QuCo-RAG: function-word & punctuation filter blocks spurious triggers.
    for fw in ["の", "は", "が", "を", "、", "。", "the", "of", "and", "Il", "  "] {
        assert!(is_function_word_or_punct(fw), "{fw:?} must be filtered");
    }
    for cw in ["ALLOW", "DENY", "calculate_membrane_decay", "ID_1", "東京"] {
        assert!(!is_function_word_or_punct(cw), "{cw:?} must NOT be filtered");
    }

    // 3. BeyondUncertainty: relative EMA spike triggers consistently across low-entropy (3B-like)
    //    and high-entropy (115M-like) baselines without absolute-threshold thrashing.
    let gate_cfg = RecallGateConfig {
        abs_entropy_threshold: 3.5,
        relative_delta_bits: 1.2,
        relative_entropy_floor_bits: 1.5,
        ema_alpha: 0.15,
        cooldown_steps: 2,
        max_forks_per_turn: 2,
        skip_function_words: true,
    };
    let mut gate_low = RecallGate::new(gate_cfg);
    let mut gate_high = RecallGate::new(gate_cfg);
    let content = vec!["ALLOW".to_string(), "DENY".to_string()];
    let ja_particles = vec!["の".to_string(), "に".to_string(), "、".to_string()];

    // Warm up low-baseline (1.4 bits) vs high-baseline (3.8 bits) models.
    for _ in 0..6 {
        assert_eq!(
            gate_low.observe_and_check(1.4, "val", &content),
            RecallGateDecision::SkippedEntropy
        );
        gate_low.tick_step();
        let d_hi = gate_high.observe_and_check(3.8, "val", &content);
        // Step 0 has no EMA yet and exceeds abs 3.5; subsequent steady steps stay quiet!
        if gate_high.ema_entropy().is_some() {
            gate_high.tick_step();
        }
        let _ = d_hi;
    }
    // Steady high-entropy model (3.8 bits) does NOT thrash in relative mode!
    assert_eq!(
        gate_high.observe_and_check(3.9, "val", &content),
        RecallGateDecision::SkippedEntropy
    );
    gate_high.tick_step();

    // Low-baseline model spiking from 1.4 -> 2.8 (+1.4 bits, even though < abs 3.5!):
    // Blocked on Japanese particles...
    assert_eq!(
        gate_low.observe_and_check(2.8, "条件", &ja_particles),
        RecallGateDecision::SkippedFunctionWord
    );
    gate_low.tick_step();
    // ...and triggers cleanly on real content candidates!
    assert_eq!(
        gate_low.observe_and_check(2.9, "policy", &content),
        RecallGateDecision::Trigger
    );
    gate_low.record_fork();

    // 4. State Tuning / stateswap: hard per-turn max_forks_per_turn cap (2 forks max).
    gate_low.tick_step();
    gate_low.tick_step();
    assert_eq!(
        gate_low.observe_and_check(4.5, "policy", &content),
        RecallGateDecision::Trigger
    );
    gate_low.record_fork();
    gate_low.tick_step();
    gate_low.tick_step();
    assert_eq!(
        gate_low.observe_and_check(5.5, "policy", &content),
        RecallGateDecision::SkippedMaxForks
    );
}
