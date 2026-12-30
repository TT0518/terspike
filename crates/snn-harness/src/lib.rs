//! `snn-harness`: Verification harness, 3-tier external memory (L1/L2/L3),
//! stateful `PackedRwkvState` inference loop, and lightweight Web Cockpit UI
//! for TerSpike (`Spiking-RWKV × BitNet b1.58`).

pub mod analytics;
pub mod memory;
pub mod protocol;
pub mod rft;
pub mod runner;
pub mod salience;
pub mod symbol_table;
pub mod token_trie;
pub mod tools;
pub mod web;

pub use analytics::{DuckDbQuerySpec, L3AnalyticsStore, L3Stats, RftExportSummary, SessionTrace, ToolCallTrace};
pub use memory::{MemPutOutcome, MemPutStatus, MemoryEntry, MemoryStore, MemoryTier};
pub use protocol::{
    CALL_CLOSE, CALL_OPEN, CallDetector, DEFAULT_MAX_OBS_CHARS, DEFAULT_MAX_OBS_TOKENS,
    HARNESS_SPECIAL_TOKENS, OBS_CLOSE, OBS_OPEN, ToolCall, ToolCommand, format_observation,
};
pub use rft::{
    RftPromptRecord, RftRolloutConfig, RftSummary, load_rft_prompts, matches_expected_answer,
    run_rft_rollouts, verify_rft_rollout, verify_tag_pairing,
};
pub use runner::{
    GenerationChunk, GenerationConfig, HarnessEngine, HarnessTokenizer, MockGenerator,
    PackedCpuGenerator, PackedGpuGenerator, TokenGenerator, TurnResponse,
};
pub use salience::{SalienceAxis, SalienceConfig, SalienceSpan, SalienceTracker, TokenSalience};
pub use symbol_table::{StreamExpander, SymbolTable};
pub use token_trie::{
    RecallGate, RecallGateConfig, RecallGateDecision, TokenTrie, TrieBiasConfig,
    is_function_word_or_punct, logits_entropy_bits, top_k_logit_indices,
};
pub use tools::{ToolConfig, ToolExecutionResult, ToolExecutor, eval_math_expr};
pub use web::{AppState, build_router};
