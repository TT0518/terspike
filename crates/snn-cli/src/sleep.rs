//! Autonomous Growth & Biphasic Sleep Controller (NREM <-> REM) for TerSpike v2.
//!
//! Orchestrates shadow-isolated structural growth and physical pruning cycles:
//! - **Snapshot Fork**: isolates every generation in `<ckpt_dir>/_sleep_shadow_gen<g>` so
//!   master checkpoints (`latest.safetensors`, `config.json`) and production `.snnp` artifacts
//!   are never mutated during exploration.
//! - **REM Phase**: applies identity-preserving structural growth (`grow_ffn_width` or
//!   `grow_depth`), migrates optimizer moments via [`FastAdamWOptimizer::apply_topology_ops`],
//!   applies Cold-Start LR Boost (`1.5x..2.0x`) exclusively to newly grown parameters, and
//!   optionally generates verified high-temperature dream rollouts with strict `<|obs|>...</|obs|>`
//!   loss masking mixed with `>= 50%` base corpus replay.
//! - **NREM Phase**: performs low-LR WSD cooldown, profiles FFN channel importance or residual
//!   layer contribution, executes 32-channel aligned physical pruning (`prune_ffn_channels` /
//!   `prune_layer`), and runs short readaptation fine-tuning.
//! - **Disjoint Validation Partitioning (Zero Data Leakage)**: physically splits the validation
//!   buffer into two non-overlapping halves — First Half for NREM Calibration/Pruning
//!   (`profile_ffn_importance`, `measure_layer_contribution`) with its own `cal_seed`, and
//!   Second Half exclusively for Holdout Wake Gate & Nightmare detection (`val_loss_before`,
//!   `val_loss_after`, `NightmareDetector::check_val`) with an independent `wake_seed`.
//! - **Pure-Blood Sleep Guardrails**: nighttime Sleep runs with **zero external teacher models**
//!   (deterministic verification only: `calc`, `rustc`, exact rule checks) and filters all
//!   replay/dream candidates through [`DreamReplayPurityGuard`] to drop `eval/eval_80.jsonl`
//!   contaminants and unverified L1 (`auto_salience` / `promoted == false`) entries.
//! - **Nightmare Detector & Atomic Wake Gate**: immediately aborts and deletes the shadow
//!   workspace on `NaN`/`Inf`, `>+20%` validation loss spike, or `fire_rate` / `w_zero`
//!   out-of-bounds, leaving master bit-for-bit untouched; otherwise atomically promotes healthy
//!   generations and logs every generation to `<ckpt_dir>/sleep_history.jsonl`.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use burn::module::ParamId;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{GradientsAccumulator, GradientsParams};
use burn::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use snn_model::topology::{
    FFN_CHANNEL_ALIGN, align_up_32, grow_depth, grow_ffn_width, measure_layer_contribution,
    min_ffn_width_for_model, profile_ffn_importance, prune_ffn_channels, prune_layer,
    refresh_or_invalidate_step_cache,
};
use snn_model::train_fast_ctx::StepWeightCache;
use snn_model::{FastPackedSpikingRwkv, PrecisionMode, SpikingRwkv};

use crate::data::{
    OBS_CLOSE_TAG, OBS_OPEN_TAG, SftDataset, TextTokenizer, TokenDataset, is_bin_dataset_file,
    score_verifiable_response, split_obs_masked_segments,
};
use crate::fast_optim::{FastAdamWConfig, FastAdamWOptimizer, FastOptimMode};
use crate::{
    CONFIG_FILENAME, CheckpointConfig, CliArgs, LrSchedule, TRAINER_STATE_FILENAME, TrainerState,
    TrainingDataset, WEIGHTS_FILENAME, load_checkpoint_config, load_trainer_state,
    load_weights_into_model, log_amp_policy_warning, masked_cross_entropy_loss,
    resolve_generation_tokenizer, resolve_precision_override, sample_next_token,
    save_checkpoint_atomic, save_trainer_state_atomic, scheduled_lr_with_kind,
    select_inference_device_at,
};

/// Filename for the append-only autonomous sleep history log inside `--ckpt-dir`.
pub const SLEEP_HISTORY_FILENAME: &str = "sleep_history.jsonl";

/// Default relative path to Golden Eval 80 used for automatic contamination blocking during Sleep.
pub const DEFAULT_EVAL_BLOCKLIST_PATH: &str = "eval/eval_80.jsonl";

/// Compile-time policy constant codifying Pure-Blood Sleep:
/// nighttime Sleep MUST NEVER call an external LLM teacher model or external HTTP teacher endpoint.
/// Only deterministic verification (`calc`, `rustc`, exact rule checks) is permitted.
pub const SLEEP_ALLOW_EXTERNAL_TEACHER: bool = false;

/// Domain-separation XOR constant for NREM Calibration / Pruning validation sampling RNG seed.
pub const VAL_CALIBRATION_SEED_XOR: u64 = 0x51EE_9CA1_B7A7_1001;

/// Domain-separation XOR constant for Holdout Wake Gate validation sampling RNG seed.
pub const VAL_HOLDOUT_WAKE_SEED_XOR: u64 = 0x51EE_9A4E_6A7E_2002;

/// Structural action executed by a Biphasic Sleep generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SleepAction {
    /// Expand ChannelMix FFN width across layers during REM and prune low-importance 32ch blocks during NREM.
    GrowWidth,
    /// Insert a new identity-initialized Spiking-RWKV block at ~2/3 depth during REM and validate `S_depth` during NREM.
    GrowDepth,
    /// Terminate autonomous sleep cycling (hard limit reached or width + depth saturated).
    Stop,
}

impl SleepAction {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GrowWidth => "GrowWidth",
            Self::GrowDepth => "GrowDepth",
            Self::Stop => "Stop",
        }
    }
}

impl std::fmt::Display for SleepAction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Specific safety violation triggering `ABORT_NIGHTMARE` and shadow rollback.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum NightmareReason {
    /// Training or validation loss / metric became `NaN` or `Inf`.
    NonFiniteLoss {
        phase: String,
        step: usize,
        /// Stringified non-finite value (e.g. `"NaN"`, `"inf"`, `"-inf"`) so JSONL round-trips cleanly.
        value: String,
    },
    /// Moving-average validation loss degraded by more than the allowed spike threshold (`>+20%`).
    ValLossSpike {
        baseline: f32,
        observed: f32,
        increase_ratio: f32,
        max_allowed_ratio: f32,
    },
    /// Mean LIF firing rate left healthy operational bounds (`[1.0%, 35.0%]`).
    FireRateOutOfBounds {
        phase: String,
        fire_rate: f32,
        min_fire: f32,
        max_fire: f32,
    },
    /// Ternary BitLinear weight sparsity `w_zero` left healthy operational bounds (`[10%, 80%]`).
    WZeroOutOfBounds {
        phase: String,
        w_zero: f32,
        min_w_zero: f32,
        max_w_zero: f32,
    },
}

impl std::fmt::Display for NightmareReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFiniteLoss { phase, step, value } => {
                write!(f, "NonFiniteLoss(phase={phase}, step={step}, val={value})")
            }
            Self::ValLossSpike {
                baseline,
                observed,
                increase_ratio,
                max_allowed_ratio,
            } => write!(
                f,
                "ValLossSpike(baseline={baseline:.4}, observed={observed:.4}, +{:.1}% > +{:.1}%)",
                increase_ratio * 100.0,
                max_allowed_ratio * 100.0
            ),
            Self::FireRateOutOfBounds {
                phase,
                fire_rate,
                min_fire,
                max_fire,
            } => write!(
                f,
                "FireRateOutOfBounds(phase={phase}, fire={:.2}%, allowed=[{:.1}%, {:.1}%])",
                fire_rate * 100.0,
                min_fire * 100.0,
                max_fire * 100.0
            ),
            Self::WZeroOutOfBounds {
                phase,
                w_zero,
                min_w_zero,
                max_w_zero,
            } => write!(
                f,
                "WZeroOutOfBounds(phase={phase}, w_zero={:.2}%, allowed=[{:.1}%, {:.1}%])",
                w_zero * 100.0,
                min_w_zero * 100.0,
                max_w_zero * 100.0
            ),
        }
    }
}

/// Complete configuration for the Autonomous Growth / Biphasic Sleep controller.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SleepCycleConfig {
    pub ckpt_dir: PathBuf,
    pub max_params: usize,
    pub max_layers: usize,
    pub max_generations: usize,
    pub min_survival: f32,
    pub width_grow_ratio: f32,
    pub dream_rollouts: usize,
    pub dream_temperature: f32,
    pub dream_max_tokens: usize,
    pub dream_base_mix_ratio: f32,
    pub rem_steps: usize,
    pub nrem_cooldown_steps: usize,
    pub readapt_steps: usize,
    pub cold_start_lr_boost: f32,
    pub cold_start_warmup_steps: usize,
    pub eps_val: f32,
    pub max_consecutive_width_grows: usize,
    pub theta_layer: f32,
    pub layer_min_fire_rate: f32,
    pub prune_min_importance: f32,
    pub nightmare_val_spike_ratio: f32,
    pub nightmare_fire_min: f32,
    pub nightmare_fire_max: f32,
    pub nightmare_w_zero_min: f32,
    pub nightmare_w_zero_max: f32,
    pub wake_val_tolerance: f32,
    pub wake_max_eff_ops: f32,
    pub profile_batches: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub grad_accum: usize,
    pub lr: f64,
    pub min_lr_ratio: f64,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub eval_batches: usize,
    pub seed: u64,
    pub train_fast: bool,
    pub optim_8bit: bool,
    pub ce_chunk_tokens: usize,
    pub export_packed: Option<PathBuf>,
    pub aux_jsonl: Option<PathBuf>,
    /// Optional explicit evaluation contamination blocklist JSONL (defaults to `eval/eval_80.jsonl` if present).
    #[serde(default)]
    pub eval_blocklist_path: Option<PathBuf>,
}

impl SleepCycleConfig {
    /// Constructs and validates a [`SleepCycleConfig`] from parsed CLI arguments.
    pub fn from_cli(args: &CliArgs) -> Result<Self> {
        let cfg = Self {
            ckpt_dir: args.ckpt_dir.clone(),
            max_params: args.sleep_max_params,
            max_layers: args.sleep_max_layers,
            max_generations: args.sleep_max_generations,
            min_survival: args.sleep_min_survival,
            width_grow_ratio: args.sleep_width_grow_ratio,
            dream_rollouts: args.sleep_dream_rollouts,
            dream_temperature: 1.0,
            dream_max_tokens: 48,
            dream_base_mix_ratio: 0.50,
            rem_steps: args.sleep_rem_steps,
            nrem_cooldown_steps: args.sleep_nrem_steps,
            readapt_steps: args.sleep_readapt_steps,
            cold_start_lr_boost: args.sleep_cold_start_boost,
            cold_start_warmup_steps: (args.sleep_rem_steps / 10).clamp(1, 20),
            eps_val: args.sleep_eps_val,
            max_consecutive_width_grows: 2,
            theta_layer: args.sleep_theta_layer,
            layer_min_fire_rate: 0.01,
            prune_min_importance: args.sleep_prune_min_importance,
            nightmare_val_spike_ratio: 0.20,
            nightmare_fire_min: 0.01,
            nightmare_fire_max: 0.35,
            nightmare_w_zero_min: 0.10,
            nightmare_w_zero_max: 0.80,
            wake_val_tolerance: 0.02,
            wake_max_eff_ops: args.sleep_max_eff_ops,
            profile_batches: args.eval_batches.clamp(1, 8),
            batch_size: args.resolved_batch_size(),
            seq_len: args.resolved_seq_len(),
            grad_accum: args.grad_accum,
            lr: args.lr,
            min_lr_ratio: args.min_lr_ratio,
            weight_decay: args.weight_decay,
            grad_clip: args.grad_clip,
            eval_batches: args.eval_batches.max(1),
            seed: args.seed,
            train_fast: args.train_fast,
            optim_8bit: args.optim_8bit,
            ce_chunk_tokens: args.ce_chunk_tokens,
            export_packed: args.export_packed.clone(),
            aux_jsonl: args.sleep_aux_jsonl.clone(),
            eval_blocklist_path: None,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all numeric invariants of [`SleepCycleConfig`].
    pub fn validate(&self) -> Result<()> {
        if self.max_params == 0 {
            bail!("--sleep-max-params must be > 0");
        }
        if self.max_layers == 0 {
            bail!("--sleep-max-layers must be > 0");
        }
        if self.max_generations == 0 {
            bail!("--sleep-max-generations must be > 0");
        }
        if !self.min_survival.is_finite() || !(0.0..=1.0).contains(&self.min_survival) {
            bail!(
                "--sleep-min-survival must be in [0.0, 1.0], got {}",
                self.min_survival
            );
        }
        if !self.width_grow_ratio.is_finite() || self.width_grow_ratio <= 0.0 {
            bail!(
                "--sleep-width-grow-ratio must be finite and > 0.0, got {}",
                self.width_grow_ratio
            );
        }
        if self.rem_steps == 0 {
            bail!("--sleep-rem-steps must be > 0");
        }
        if self.nrem_cooldown_steps == 0 {
            bail!("--sleep-nrem-steps must be > 0");
        }
        if !self.cold_start_lr_boost.is_finite() || self.cold_start_lr_boost < 1.0 {
            bail!(
                "--sleep-cold-start-boost must be finite and >= 1.0, got {}",
                self.cold_start_lr_boost
            );
        }
        if !self.dream_base_mix_ratio.is_finite() || self.dream_base_mix_ratio < 0.50 {
            bail!(
                "dream_base_mix_ratio must be >= 0.50 to prevent catastrophic forgetting, got {}",
                self.dream_base_mix_ratio
            );
        }
        if self.batch_size == 0 || self.seq_len == 0 || self.grad_accum == 0 {
            bail!("batch_size, seq_len, and grad_accum must all be >= 1");
        }
        if self.ce_chunk_tokens == 0 {
            bail!("--ce-chunk-tokens must be >= 1");
        }
        if !self.wake_max_eff_ops.is_finite() || self.wake_max_eff_ops <= 0.0 {
            bail!(
                "--sleep-max-eff-ops must be finite and > 0.0, got {}",
                self.wake_max_eff_ops
            );
        }
        Ok(())
    }

    /// Resolves effective readaptation FT steps (defaults to 8% of REM+cooldown, min 1).
    #[inline]
    pub fn resolved_readapt_steps(&self) -> usize {
        if self.readapt_steps > 0 {
            self.readapt_steps
        } else {
            (((self.rem_steps + self.nrem_cooldown_steps) as f32) * 0.08)
                .round()
                .max(1.0) as usize
        }
    }
}

/// One generation record persisted as a single JSON line in `<ckpt_dir>/sleep_history.jsonl`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenerationRecord {
    pub generation: usize,
    pub action: SleepAction,
    pub d_ffn_per_layer_before: Vec<usize>,
    pub d_ffn_per_layer_after: Vec<usize>,
    pub n_layers_before: usize,
    pub n_layers_after: usize,
    pub params_before: usize,
    pub params_after: usize,
    pub val_loss_before: f32,
    pub val_loss_after: f32,
    pub delta_val_loss: f32,
    pub width_survival: Option<f32>,
    pub depth_contribution: Option<f32>,
    pub fire_rate: f32,
    pub w_zero: f32,
    pub eff_ops: f32,
    pub nightmare: Option<NightmareReason>,
    pub wake_promoted: bool,
    pub next_action: SleepAction,
    #[serde(default)]
    pub dream_verified_traces: usize,
    #[serde(default)]
    pub purity_eval_contaminated_dropped: usize,
    #[serde(default)]
    pub purity_unverified_l1_dropped: usize,
    #[serde(default)]
    pub purity_external_teacher_dropped: usize,
}

/// Aggregate report returned by [`run_sleep_cycle`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SleepCycleReport {
    pub generations: Vec<GenerationRecord>,
    pub final_action: SleepAction,
    pub stop_reason: String,
    pub initial_params: usize,
    pub final_params: usize,
    pub final_n_layers: usize,
    pub final_d_ffn_per_layer: Vec<usize>,
    pub initial_val_loss: f32,
    pub final_val_loss: f32,
    pub nightmares_aborted: usize,
    pub generations_promoted: usize,
    pub history_path: PathBuf,
    pub exported_snnp_path: Option<PathBuf>,
    #[serde(default)]
    pub total_eval_contaminated_dropped: usize,
    #[serde(default)]
    pub total_unverified_l1_dropped: usize,
    #[serde(default)]
    pub total_external_teacher_dropped: usize,
}

impl SleepCycleReport {
    /// Formats a compact human-readable generation trajectory table for CLI stdout and tests.
    pub fn format_generation_table(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "=== Biphasic Sleep Cycle Summary (stop_reason={}, promoted={}/{}, nightmares={}) ===",
            self.stop_reason,
            self.generations_promoted,
            self.generations.len(),
            self.nightmares_aborted
        );
        let _ = writeln!(
            out,
            "  {:>3} | {:<9} | {:<22} -> {:<22} | {:>10} | {:>8} | {:>7} | {:>7} | {:<9} | {:<8} | {:<9}",
            "Gen",
            "Action",
            "d_ffn_before",
            "d_ffn_after",
            "Params",
            "dValLoss",
            "S_width",
            "S_depth",
            "Wake",
            "Nightm.",
            "Next"
        );
        for g in &self.generations {
            let sw = g
                .width_survival
                .map_or_else(|| "-".to_string(), |v| format!("{v:.3}"));
            let sd = g
                .depth_contribution
                .map_or_else(|| "-".to_string(), |v| format!("{v:.3}"));
            let wake_s = if g.wake_promoted { "PROMOTED" } else { "HELD" };
            let nm_s = if g.nightmare.is_some() { "ABORT" } else { "ok" };
            let _ = writeln!(
                out,
                "  {:>3} | {:<9} | {:<22} -> {:<22} | {:>10} | {:>+8.4} | {:>7} | {:>7} | {:<9} | {:<8} | {:<9}",
                g.generation,
                g.action.as_str(),
                format!("{:?}", g.d_ffn_per_layer_before),
                format!("{:?}", g.d_ffn_per_layer_after),
                g.params_after,
                g.delta_val_loss,
                sw,
                sd,
                wake_s,
                nm_s,
                g.next_action.as_str(),
            );
        }
        let _ = writeln!(
            out,
            "  Final: params {} -> {} | n_layers={} | d_ffn={:?} | val_loss {:.4} -> {:.4} | purity_dropped(eval={}, unverified_l1={}, ext_teacher={}) | history={}",
            self.initial_params,
            self.final_params,
            self.final_n_layers,
            self.final_d_ffn_per_layer,
            self.initial_val_loss,
            self.final_val_loss,
            self.total_eval_contaminated_dropped,
            self.total_unverified_l1_dropped,
            self.total_external_teacher_dropped,
            self.history_path.display()
        );
        out
    }
}

/// Persistent transition state carried across generations of a sleep cycle.
#[derive(Clone, Debug, Default)]
pub struct TransitionState {
    pub consecutive_width_grows: usize,
    pub width_saturated: bool,
}

/// Pure transition function implementing the Automatic Transition State Machine.
///
/// Rules:
/// - Hard limits (`generation >= max_generations` or `params_after >= max_params`) immediately force `Stop`.
/// - After `GrowWidth`:
///   - If `width_survival >= min_survival` AND `delta_val_loss < -eps_val` AND
///     `consecutive_width_grows < K_max (max_consecutive_width_grows)` -> `GrowWidth`.
///   - Else mark `width_saturated = true` when survival or improvement failed; transition to
///     `GrowDepth` (or `Stop` if `n_layers_after >= max_layers`).
/// - After `GrowDepth`:
///   - If `depth_survived` AND `delta_val_loss < -eps_val` -> reset `consecutive_width_grows = 0`
///     and `width_saturated = false`, transition to `GrowWidth`.
///   - Else if `width_saturated` -> `Stop`.
///   - Else -> `GrowWidth`.
#[allow(clippy::too_many_arguments)]
pub fn decide_next_action(
    action: SleepAction,
    generation: usize,
    params_after: usize,
    n_layers_after: usize,
    delta_val_loss: f32,
    width_survival: Option<f32>,
    depth_survived: bool,
    cfg: &SleepCycleConfig,
    state: &mut TransitionState,
) -> (SleepAction, String) {
    if generation >= cfg.max_generations {
        return (
            SleepAction::Stop,
            format!("reached max_generations ({})", cfg.max_generations),
        );
    }
    if params_after >= cfg.max_params {
        return (
            SleepAction::Stop,
            format!(
                "reached max_params budget ({params_after} >= {})",
                cfg.max_params
            ),
        );
    }

    match action {
        SleepAction::GrowWidth => {
            state.consecutive_width_grows += 1;
            let s_width = width_survival.unwrap_or(0.0);
            let improved = delta_val_loss < -cfg.eps_val;
            let survived = s_width >= cfg.min_survival;
            if survived && improved && state.consecutive_width_grows < cfg.max_consecutive_width_grows
            {
                (
                    SleepAction::GrowWidth,
                    format!(
                        "width survived (S_width={s_width:.3} >= {:.2}) and improved (dVal={delta_val_loss:+.4})",
                        cfg.min_survival
                    ),
                )
            } else {
                if !survived || !improved {
                    state.width_saturated = true;
                }
                if n_layers_after >= cfg.max_layers {
                    (
                        SleepAction::Stop,
                        format!(
                            "width transition to depth blocked by max_layers ({n_layers_after} >= {})",
                            cfg.max_layers
                        ),
                    )
                } else {
                    (
                        SleepAction::GrowDepth,
                        format!(
                            "transitioning to GrowDepth (S_width={s_width:.3}, dVal={delta_val_loss:+.4}, consec_w={}/{})",
                            state.consecutive_width_grows, cfg.max_consecutive_width_grows
                        ),
                    )
                }
            }
        }
        SleepAction::GrowDepth => {
            let improved = delta_val_loss < -cfg.eps_val;
            if depth_survived && improved {
                state.consecutive_width_grows = 0;
                state.width_saturated = false;
                (
                    SleepAction::GrowWidth,
                    format!(
                        "depth survived and improved (dVal={delta_val_loss:+.4}); resuming GrowWidth"
                    ),
                )
            } else if state.width_saturated {
                (
                    SleepAction::Stop,
                    format!(
                        "both width and depth saturated (depth_survived={depth_survived}, dVal={delta_val_loss:+.4})"
                    ),
                )
            } else {
                (
                    SleepAction::GrowWidth,
                    format!(
                        "depth did not improve (depth_survived={depth_survived}, dVal={delta_val_loss:+.4}); returning to GrowWidth"
                    ),
                )
            }
        }
        SleepAction::Stop => (SleepAction::Stop, "already stopped".to_string()),
    }
}

/// Real-time safety monitor for detecting training divergence or SNN/BitLinear collapse during sleep.
#[derive(Clone, Debug)]
pub struct NightmareDetector {
    val_loss_baseline: f32,
    val_loss_ema: Option<f32>,
    max_val_spike_ratio: f32,
    min_fire: f32,
    max_fire: f32,
    min_w_zero: f32,
    max_w_zero: f32,
    check_w_zero: bool,
}

impl NightmareDetector {
    pub fn new(val_loss_baseline: f32, cfg: &SleepCycleConfig, check_w_zero: bool) -> Self {
        Self {
            val_loss_baseline,
            val_loss_ema: None,
            max_val_spike_ratio: cfg.nightmare_val_spike_ratio,
            min_fire: cfg.nightmare_fire_min,
            max_fire: cfg.nightmare_fire_max,
            min_w_zero: cfg.nightmare_w_zero_min,
            max_w_zero: cfg.nightmare_w_zero_max,
            check_w_zero,
        }
    }

    /// Checks a training step's scalar loss, firing rate, and ternary zero ratio.
    pub fn check_step(
        &self,
        phase: &str,
        step: usize,
        loss: f32,
        fire_rate: f32,
        w_zero: f32,
    ) -> Option<NightmareReason> {
        if !loss.is_finite() {
            return Some(NightmareReason::NonFiniteLoss {
                phase: phase.to_string(),
                step,
                value: format!("{loss}"),
            });
        }
        if !fire_rate.is_finite() {
            return Some(NightmareReason::NonFiniteLoss {
                phase: phase.to_string(),
                step,
                value: format!("{fire_rate}"),
            });
        }
        if !w_zero.is_finite() {
            return Some(NightmareReason::NonFiniteLoss {
                phase: phase.to_string(),
                step,
                value: format!("{w_zero}"),
            });
        }
        if fire_rate < self.min_fire || fire_rate > self.max_fire {
            return Some(NightmareReason::FireRateOutOfBounds {
                phase: phase.to_string(),
                fire_rate,
                min_fire: self.min_fire,
                max_fire: self.max_fire,
            });
        }
        if self.check_w_zero && (w_zero < self.min_w_zero || w_zero > self.max_w_zero) {
            return Some(NightmareReason::WZeroOutOfBounds {
                phase: phase.to_string(),
                w_zero,
                min_w_zero: self.min_w_zero,
                max_w_zero: self.max_w_zero,
            });
        }
        None
    }

    /// Updates the validation-loss moving average and checks for `>+20%` spike or metric bounds.
    pub fn check_val(
        &mut self,
        phase: &str,
        step: usize,
        val_loss: f32,
        fire_rate: f32,
        w_zero: f32,
    ) -> Option<NightmareReason> {
        if let Some(reason) = self.check_step(phase, step, val_loss, fire_rate, w_zero) {
            return Some(reason);
        }
        let ma = match self.val_loss_ema {
            Some(prev) => 0.5 * prev + 0.5 * val_loss,
            None => val_loss,
        };
        self.val_loss_ema = Some(ma);

        if self.val_loss_baseline.is_finite() && self.val_loss_baseline > 0.0 {
            let increase_ratio = (ma - self.val_loss_baseline) / self.val_loss_baseline;
            if increase_ratio > self.max_val_spike_ratio {
                return Some(NightmareReason::ValLossSpike {
                    baseline: self.val_loss_baseline,
                    observed: ma,
                    increase_ratio,
                    max_allowed_ratio: self.max_val_spike_ratio,
                });
            }
        }
        None
    }
}

/// RAII isolated shadow workspace (`<ckpt_dir>/_sleep_shadow_gen<g>`) that guarantees automatic
/// cleanup on drop (including nightmare aborts or early errors) without ever mutating master.
struct ShadowWorkspace {
    dir: PathBuf,
    active: bool,
}

impl ShadowWorkspace {
    fn fork_from_master(master_dir: &Path, generation: usize) -> Result<Self> {
        let dir = master_dir.join(format!("_sleep_shadow_gen{generation}"));
        if dir.exists() {
            fs::remove_dir_all(&dir).with_context(|| {
                format!(
                    "failed to clean stale shadow workspace '{}'",
                    dir.display()
                )
            })?;
        }
        fs::create_dir_all(&dir).with_context(|| {
            format!("failed to create shadow workspace '{}'", dir.display())
        })?;

        for filename in [WEIGHTS_FILENAME, CONFIG_FILENAME] {
            let src = master_dir.join(filename);
            let dst = dir.join(filename);
            fs::copy(&src, &dst).with_context(|| {
                format!(
                    "failed to snapshot '{}' -> '{}'",
                    src.display(),
                    dst.display()
                )
            })?;
        }
        let src_state = master_dir.join(TRAINER_STATE_FILENAME);
        if src_state.exists() {
            let dst_state = dir.join(TRAINER_STATE_FILENAME);
            fs::copy(&src_state, &dst_state).with_context(|| {
                format!(
                    "failed to snapshot '{}' -> '{}'",
                    src_state.display(),
                    dst_state.display()
                )
            })?;
        }

        Ok(Self { dir, active: true })
    }

    fn path(&self) -> &Path {
        &self.dir
    }

    fn cleanup(mut self) -> Result<()> {
        self.active = false;
        if self.dir.exists() {
            fs::remove_dir_all(&self.dir).with_context(|| {
                format!("failed to remove shadow workspace '{}'", self.dir.display())
            })?;
        }
        Ok(())
    }
}

impl Drop for ShadowWorkspace {
    fn drop(&mut self) {
        if self.active && self.dir.exists() {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

/// Verified dream rollout trace tokenized with strict `<|obs|>...</|obs|>` `loss_mask = 0.0`.
#[derive(Clone, Debug)]
pub struct VerifiedDreamTrace {
    pub prompt: String,
    pub response: String,
    pub verifier_obs: String,
    pub tokens: Vec<u32>,
    pub token_mask: Vec<f32>,
}

/// Default arithmetic and short syntax prompts used when `--sleep-dream-rollouts > 0`.
const DEFAULT_DREAM_SEED_PROMPTS: &[&str] = &[
    "2 + 3 =",
    "7 * 6 =",
    "15 - 4 =",
    "12 + 8 =",
    "9 * 5 =",
    "18 - 7 =",
    "6 + 9 =",
    "4 * 8 =",
];

/// Evaluates simple binary integer arithmetic prompts (`"<a> <op> <b> ="`).
pub fn eval_simple_calc_prompt(prompt: &str) -> Option<i64> {
    let body = prompt.trim().strip_suffix('=')?.trim();
    let parts: Vec<&str> = body.split_whitespace().collect();
    if parts.len() != 3 {
        return None;
    }
    let a: i64 = parts[0].parse().ok()?;
    let b: i64 = parts[2].parse().ok()?;
    match parts[1] {
        "+" => a.checked_add(b),
        "-" => a.checked_sub(b),
        "*" | "x" => a.checked_mul(b),
        "/" if b != 0 => a.checked_div(b),
        _ => None,
    }
}

/// Lightweight built-in rollout verifier:
/// - Rejects empty, non-printable, or degenerate single-char-repetition outputs.
/// - For arithmetic `calc` prompts, checks exact numeric match via [`score_verifiable_response`].
/// - Returns `Some((verifier_obs, clean_answer))` on verification pass.
pub fn verify_dream_rollout(prompt: &str, generated: &str) -> Option<(String, String)> {
    let trimmed = generated.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Printable & non-degenerate syntax filter
    let printable = trimmed
        .chars()
        .filter(|c| !c.is_control() || *c == '\n' || *c == '\t')
        .count();
    if printable * 5 < trimmed.chars().count() * 4 {
        return None;
    }
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() >= 8 {
        let mut counts: HashMap<char, usize> = HashMap::new();
        for &c in &chars {
            *counts.entry(c).or_insert(0) += 1;
        }
        let max_freq = counts.values().copied().max().unwrap_or(0);
        if max_freq * 5 > chars.len() * 4 {
            return None;
        }
    }

    if let Some(expected) = eval_simple_calc_prompt(prompt) {
        let exp_str = expected.to_string();
        let score = score_verifiable_response(trimmed, Some(&exp_str), None);
        if score >= 1.0 {
            return Some((format!("calc_ok: {prompt} {exp_str}"), exp_str));
        }
        return None;
    }

    Some(("syntax_ok".to_string(), trimmed.to_string()))
}

/// Formats and tokenizes a verified dream trace with strict `<|obs|> ... </|obs|>` masking:
/// - Prompt tokens (`<|bos|><|user|>...<|assistant|>\n`) get `loss_mask = 0.0`.
/// - Verifier observation tokens (`<|obs|> ... </|obs|>`, including tags) get `loss_mask = 0.0`.
/// - Reasoning (`<|think|>...<|/think|>`) and verified answer tokens get `loss_mask = 1.0`.
pub fn format_and_tokenize_dream_trace(
    prompt: &str,
    generated: &str,
    verifier_obs: &str,
    answer: &str,
    tokenizer: &TextTokenizer,
) -> Result<VerifiedDreamTrace> {
    let prompt_prefix = format!("<|bos|><|user|>\n{prompt}\n<|assistant|>\n");
    let response_body = format!(
        "<|think|>\n{generated}\n<|/think|>\n{OBS_OPEN_TAG}\n{verifier_obs}\n{OBS_CLOSE_TAG}\n{answer}<|eos|>"
    );

    let mut tokens = tokenizer.try_encode(&prompt_prefix)?;
    let mut token_mask = vec![0.0f32; tokens.len()];

    for (seg_text, seg_mask) in split_obs_masked_segments(&response_body, 1.0f32) {
        if seg_text.is_empty() {
            continue;
        }
        let seg_ids = tokenizer.try_encode(&seg_text)?;
        token_mask.resize(token_mask.len() + seg_ids.len(), seg_mask);
        tokens.extend_from_slice(&seg_ids);
    }

    Ok(VerifiedDreamTrace {
        prompt: prompt.to_string(),
        response: response_body,
        verifier_obs: verifier_obs.to_string(),
        tokens,
        token_mask,
    })
}

/// Generates high-temperature (`T ~ 1.0`) dream rollouts using a forked `PackedRwkvState::clone()`
/// on [`FastPackedSpikingRwkv`] and retains only traces passing [`verify_dream_rollout`].
pub fn generate_verified_dream_rollouts(
    eval_model: &SpikingRwkv,
    tokenizer: &TextTokenizer,
    num_rollouts: usize,
    temperature: f32,
    max_tokens: usize,
    seed: u64,
) -> Result<Vec<VerifiedDreamTrace>> {
    if num_rollouts == 0 {
        return Ok(Vec::new());
    }
    let packed = eval_model.clone().into_packed_inference();
    let fast_cpu = FastPackedSpikingRwkv::from_packed(&packed, 1, false);
    let base_state = fast_cpu.init_packed_state();
    let eos_id = tokenizer.special_tokens().eos;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut verified = Vec::new();

    for r in 0..num_rollouts {
        let prompt = DEFAULT_DREAM_SEED_PROMPTS[r % DEFAULT_DREAM_SEED_PROMPTS.len()];
        let prompt_ids = tokenizer.encode(prompt);
        if prompt_ids.is_empty() {
            continue;
        }
        let mut forked_state = base_state.clone();
        let mut logits = Vec::new();
        for &tok in &prompt_ids {
            let (step_logits, _fire) =
                fast_cpu.forward_step_packed(tok as usize, &mut forked_state);
            logits = step_logits;
        }

        let mut gen_ids = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens.max(1) {
            let next_tok = sample_next_token(&logits, temperature, 40, &mut rng) as u32;
            if eos_id == Some(next_tok) {
                break;
            }
            gen_ids.push(next_tok);
            let (step_logits, _fire) =
                fast_cpu.forward_step_packed(next_tok as usize, &mut forked_state);
            logits = step_logits;
        }

        let gen_text = tokenizer.decode(&gen_ids);
        if let Some((obs, ans)) = verify_dream_rollout(prompt, &gen_text) {
            let trace =
                format_and_tokenize_dream_trace(prompt, &gen_text, &obs, &ans, tokenizer)?;
            if trace.tokens.len() >= 2 && trace.token_mask.iter().any(|&m| m > 0.0) {
                verified.push(trace);
            }
        }
    }

    Ok(verified)
}

/// Samples a masked training batch `[batch_size, seq_len]` from verified dream traces.
fn sample_dream_batch(
    traces: &[VerifiedDreamTrace],
    batch_size: usize,
    seq_len: usize,
    pad_id: u32,
    rng: &mut impl Rng,
    device: &Device,
) -> (Tensor<2, Int>, Tensor<2, Int>, Tensor<2>) {
    let total = batch_size * seq_len;
    let mut input_ids = Vec::with_capacity(total);
    let mut target_ids = Vec::with_capacity(total);
    let mut mask_vals = Vec::with_capacity(total);

    for _ in 0..batch_size {
        let idx = rng.random_range(0..traces.len());
        let tr = &traces[idx];
        let pairs = tr.tokens.len().saturating_sub(1).min(seq_len);
        for t in 0..pairs {
            input_ids.push(tr.tokens[t] as i64);
            target_ids.push(tr.tokens[t + 1] as i64);
            mask_vals.push(tr.token_mask[t + 1]);
        }
        for _ in pairs..seq_len {
            input_ids.push(pad_id as i64);
            target_ids.push(pad_id as i64);
            mask_vals.push(0.0f32);
        }
    }

    let inputs = Tensor::<2, Int>::from_data(TensorData::new(input_ids, [batch_size, seq_len]), device);
    let targets =
        Tensor::<2, Int>::from_data(TensorData::new(target_ids, [batch_size, seq_len]), device);
    let loss_mask = Tensor::<2>::from_data(TensorData::new(mask_vals, [batch_size, seq_len]), device);
    (inputs, targets, loss_mask)
}

/// Appends one [`GenerationRecord`] line to `<ckpt_dir>/sleep_history.jsonl`.
pub fn append_sleep_history(ckpt_dir: &Path, record: &GenerationRecord) -> Result<PathBuf> {
    fs::create_dir_all(ckpt_dir).with_context(|| {
        format!(
            "failed to create checkpoint directory '{}'",
            ckpt_dir.display()
        )
    })?;
    let path = ckpt_dir.join(SLEEP_HISTORY_FILENAME);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("failed to open sleep history '{}'", path.display()))?;
    let line = serde_json::to_string(record)
        .context("failed to serialize GenerationRecord to JSONL")?;
    writeln!(file, "{line}")
        .with_context(|| format!("failed to write sleep history '{}'", path.display()))?;
    file.flush()
        .with_context(|| format!("failed to flush sleep history '{}'", path.display()))?;
    Ok(path)
}

/// Atomically exports a packed `.snnp` checkpoint (`<out>.tmp` -> rename).
fn export_packed_atomic(eval_model: &SpikingRwkv, out_path: &Path) -> Result<()> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create packed export parent directory '{}'",
                parent.display()
            )
        })?;
    }
    let mut tmp_os = out_path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);
    if tmp_path.exists() {
        let _ = fs::remove_file(&tmp_path);
    }
    let packed = eval_model.clone().into_packed_inference();
    packed
        .save_packed(&tmp_path)
        .with_context(|| format!("failed to save temporary .snnp '{}'", tmp_path.display()))?;
    fs::rename(&tmp_path, out_path).with_context(|| {
        format!(
            "failed to atomically rename '{}' -> '{}'",
            tmp_path.display(),
            out_path.display()
        )
    })?;
    Ok(())
}

/// Deterministic fault injection hooks used exclusively by tests to verify Nightmare rollback.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(dead_code)]
pub(crate) enum NightmareFaultInjection {
    #[default]
    None,
    InjectNaNStepLoss,
    InjectValLossSpike {
        extra_loss: f32,
    },
}

// ============================================================================
// Disjoint Validation Partitioning (Calibration/Pruning vs Holdout Wake Gate)
// ============================================================================

/// Which physically isolated half of the validation split a Sleep operation may read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValidationPartition {
    /// First half `[0, mid)`: exclusively for NREM calibration, `profile_ffn_importance`,
    /// `measure_layer_contribution`, and pruning decisions.
    Calibration,
    /// Second half `[mid, total)`: exclusively for Holdout Wake Gate evaluation
    /// (`initial_val_loss`, `val_loss_before`, `REM_eval`, `val_loss_after`,
    /// `NightmareDetector::check_val`, and Atomic Wake Gate promotion).
    HoldoutWakeGate,
}

/// Strictly disjoint physical offset ranges partitioning a validation buffer into
/// Calibration/Pruning (first half) and Holdout Wake Gate (second half).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisjointValRanges {
    /// Inclusive start of the Calibration/Pruning slice (`0`).
    pub calibration_start: usize,
    /// Exclusive end of the Calibration/Pruning slice (`mid`).
    pub calibration_end: usize,
    /// Inclusive start of the Holdout Wake Gate slice (`mid`).
    pub holdout_start: usize,
    /// Exclusive end of the Holdout Wake Gate slice (`total`).
    pub holdout_end: usize,
}

impl DisjointValRanges {
    /// Returns the `[start, end)` bounds for the requested [`ValidationPartition`].
    #[inline]
    pub const fn bounds(self, partition: ValidationPartition) -> (usize, usize) {
        match partition {
            ValidationPartition::Calibration => (self.calibration_start, self.calibration_end),
            ValidationPartition::HoldoutWakeGate => (self.holdout_start, self.holdout_end),
        }
    }
}

/// Derives a domain-separated RNG seed exclusively for NREM Calibration / Pruning sampling.
#[inline]
pub const fn derive_calibration_seed(base_seed: u64, generation: usize) -> u64 {
    base_seed
        .wrapping_add((generation as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ VAL_CALIBRATION_SEED_XOR
}

/// Derives a domain-separated RNG seed exclusively for Holdout Wake Gate evaluation.
#[inline]
pub const fn derive_wake_holdout_seed(base_seed: u64) -> u64 {
    base_seed.wrapping_add(100_000) ^ VAL_HOLDOUT_WAKE_SEED_XOR
}

/// Physically partitions a validation token stream of length `total_val_tokens` into two
/// **strictly disjoint** ranges so every sampled window `[start .. start + seq_len + 1)`
/// in Calibration and every sampled window `[start .. start + seq_len + 1)` in Holdout Wake Gate
/// have **zero overlapping token indices**.
///
/// Requires `seq_len > 0` and `total_val_tokens >= 2 * (seq_len + 1)` so both halves can form
/// at least one full next-token window (`seq_len` inputs + 1 shifted target). Returns an explicit
/// error if the validation buffer is too short.
pub fn split_validation_disjoint_ranges(
    total_val_tokens: usize,
    seq_len: usize,
) -> Result<DisjointValRanges> {
    if seq_len == 0 {
        bail!("seq_len must be > 0 for disjoint validation partitioning");
    }
    let min_half = seq_len
        .checked_add(1)
        .context("seq_len + 1 overflow in disjoint validation partitioning")?;
    let min_total = min_half
        .checked_mul(2)
        .context("2 * (seq_len + 1) overflow in disjoint validation partitioning")?;
    if total_val_tokens < min_total {
        bail!(
            "validation token buffer has {total_val_tokens} token(s), which is too short to partition into two strictly disjoint calibration/holdout windows for seq_len={seq_len} (need at least {min_total} tokens)"
        );
    }
    let mid = total_val_tokens / 2;
    debug_assert!(mid >= min_half);
    debug_assert!(total_val_tokens - mid >= min_half);
    Ok(DisjointValRanges {
        calibration_start: 0,
        calibration_end: mid,
        holdout_start: mid,
        holdout_end: total_val_tokens,
    })
}

/// Physically partitions an SFT validation sample slice into two strictly disjoint halves
/// (`[0, mid)` for Calibration/Pruning and `[mid, total)` for Holdout Wake Gate).
pub fn split_sft_validation_disjoint_ranges(total_val_samples: usize) -> Result<DisjointValRanges> {
    if total_val_samples < 2 {
        bail!(
            "SFT validation split has {total_val_samples} sample(s); need at least 2 samples to form strictly disjoint calibration and holdout Wake Gate partitions"
        );
    }
    let mid = total_val_samples / 2;
    Ok(DisjointValRanges {
        calibration_start: 0,
        calibration_end: mid,
        holdout_start: mid,
        holdout_end: total_val_samples,
    })
}

/// Samples `num_samples` valid window start offsets strictly inside the requested
/// [`ValidationPartition`]. Every returned offset `s` is guaranteed to satisfy
/// `range_start <= s` and `s + seq_len + 1 <= range_end`, ensuring 0 token-index overlap
/// between [`ValidationPartition::Calibration`] and [`ValidationPartition::HoldoutWakeGate`].
pub fn sample_disjoint_validation_start_offsets(
    total_val_tokens: usize,
    seq_len: usize,
    partition: ValidationPartition,
    num_samples: usize,
    seed: u64,
) -> Result<Vec<usize>> {
    let ranges = split_validation_disjoint_ranges(total_val_tokens, seq_len)?;
    let (range_start, range_end) = ranges.bounds(partition);
    let max_start = range_end - seq_len - 1;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut offsets = Vec::with_capacity(num_samples);
    for _ in 0..num_samples {
        let start = rng.random_range(range_start..=max_start);
        offsets.push(start);
    }
    Ok(offsets)
}

/// Samples a fixed list of validation input batches EXCLUSIVELY from the **First Half
/// (Calibration / Pruning partition)** for `profile_ffn_importance` and
/// `measure_layer_contribution`, using `cal_seed`.
fn collect_calibration_token_batches(
    dataset: &TrainingDataset,
    batch_size: usize,
    seq_len: usize,
    num_batches: usize,
    cal_seed: u64,
    eval_device: &Device,
) -> Result<Vec<Tensor<2, Int>>> {
    if batch_size == 0 || seq_len == 0 {
        bail!("batch_size ({batch_size}) and seq_len ({seq_len}) must be > 0");
    }
    let count = num_batches.max(1);
    let mut batches = Vec::with_capacity(count);

    match dataset {
        TrainingDataset::Lm(lm) => {
            let val_tokens = lm.val_tokens();
            let offsets = sample_disjoint_validation_start_offsets(
                val_tokens.len(),
                seq_len,
                ValidationPartition::Calibration,
                count * batch_size,
                cal_seed,
            )?;
            for chunk in offsets.chunks_exact(batch_size) {
                let mut input_ids = Vec::with_capacity(batch_size * seq_len);
                for &start in chunk {
                    val_tokens.extend_i64_range(start, seq_len, &mut input_ids);
                }
                batches.push(Tensor::<2, Int>::from_data(
                    TensorData::new(input_ids, [batch_size, seq_len]),
                    eval_device,
                ));
            }
        }
        TrainingDataset::Sft(sft) => {
            let val_samples = sft.val_samples();
            let ranges = split_sft_validation_disjoint_ranges(val_samples.len())?;
            let (cal_start, cal_end) = ranges.bounds(ValidationPartition::Calibration);
            let pad_id = sft.pad_id() as i64;
            let mut rng = StdRng::seed_from_u64(cal_seed);
            for _ in 0..count {
                let mut input_ids = Vec::with_capacity(batch_size * seq_len);
                for _ in 0..batch_size {
                    let idx = rng.random_range(cal_start..cal_end);
                    let sample = &val_samples[idx];
                    let pairs = sample.tokens.len().saturating_sub(1).min(seq_len);
                    for t in 0..pairs {
                        input_ids.push(sample.tokens[t] as i64);
                    }
                    for _ in pairs..seq_len {
                        input_ids.push(pad_id);
                    }
                }
                batches.push(Tensor::<2, Int>::from_data(
                    TensorData::new(input_ids, [batch_size, seq_len]),
                    eval_device,
                ));
            }
        }
    }

    Ok(batches)
}

/// Evaluates average cross-entropy loss, firing rate, weight zero ratio, and effective ops
/// EXCLUSIVELY on the **Second Half (Holdout Wake Gate partition)** using `wake_seed`.
///
/// Guarantees zero token-index overlap with [`collect_calibration_token_batches`].
pub(crate) fn evaluate_holdout_wake_validation(
    eval_model: &SpikingRwkv,
    dataset: &TrainingDataset,
    batch_size: usize,
    seq_len: usize,
    eval_batches: usize,
    wake_seed: u64,
    eval_device: &Device,
) -> Result<(f32, f32, f32, f32)> {
    if batch_size == 0 || seq_len == 0 {
        bail!("batch_size ({batch_size}) and seq_len ({seq_len}) must be > 0");
    }
    let batches = eval_batches.max(1);
    let loss_fn = CrossEntropyLossConfig::new().init(eval_device);
    let vocab_size = eval_model.config().vocab_size;

    let mut total_loss = 0.0f64;
    let mut total_fire = 0.0f64;
    let mut total_w_zero = 0.0f64;
    let mut total_eff_ops = 0.0f64;

    match dataset {
        TrainingDataset::Lm(lm_ds) => {
            let val_tokens = lm_ds.val_tokens();
            let offsets = sample_disjoint_validation_start_offsets(
                val_tokens.len(),
                seq_len,
                ValidationPartition::HoldoutWakeGate,
                batches * batch_size,
                wake_seed,
            )?;
            for chunk in offsets.chunks_exact(batch_size) {
                let total_elems = batch_size * seq_len;
                let mut input_ids = Vec::with_capacity(total_elems);
                let mut target_ids = Vec::with_capacity(total_elems);
                for &start in chunk {
                    val_tokens.extend_i64_range(start, seq_len, &mut input_ids);
                    val_tokens.extend_i64_range(start + 1, seq_len, &mut target_ids);
                }
                let inputs = Tensor::<2, Int>::from_data(
                    TensorData::new(input_ids, [batch_size, seq_len]),
                    eval_device,
                );
                let targets = Tensor::<2, Int>::from_data(
                    TensorData::new(target_ids, [batch_size, seq_len]),
                    eval_device,
                );
                let out = eval_model.forward(inputs);
                let logits_2d = out.logits.clone().reshape([total_elems, vocab_size]);
                let targets_1d = targets.reshape([total_elems]);
                let loss = loss_fn.forward(logits_2d, targets_1d);

                total_loss += loss.into_scalar::<f32>() as f64;
                total_fire += out.avg_fire_rate as f64;
                total_w_zero += out.avg_w_zero as f64;
                total_eff_ops += out.eff_ops as f64;
            }
        }
        TrainingDataset::Sft(sft_ds) => {
            let val_samples = sft_ds.val_samples();
            let ranges = split_sft_validation_disjoint_ranges(val_samples.len())?;
            let (hold_start, hold_end) = ranges.bounds(ValidationPartition::HoldoutWakeGate);
            let pad_id = sft_ds.pad_id() as i64;
            let mut rng = StdRng::seed_from_u64(wake_seed);
            for _ in 0..batches {
                let total_elems = batch_size * seq_len;
                let mut input_ids = Vec::with_capacity(total_elems);
                let mut target_ids = Vec::with_capacity(total_elems);
                let mut mask_vals = Vec::with_capacity(total_elems);
                for _ in 0..batch_size {
                    let idx = rng.random_range(hold_start..hold_end);
                    let sample = &val_samples[idx];
                    let pairs = sample.tokens.len().saturating_sub(1).min(seq_len);
                    for t in 0..pairs {
                        input_ids.push(sample.tokens[t] as i64);
                        target_ids.push(sample.tokens[t + 1] as i64);
                        mask_vals.push(sample.token_mask[t + 1]);
                    }
                    for _ in pairs..seq_len {
                        input_ids.push(pad_id);
                        target_ids.push(pad_id);
                        mask_vals.push(0.0f32);
                    }
                }
                let inputs = Tensor::<2, Int>::from_data(
                    TensorData::new(input_ids, [batch_size, seq_len]),
                    eval_device,
                );
                let targets = Tensor::<2, Int>::from_data(
                    TensorData::new(target_ids, [batch_size, seq_len]),
                    eval_device,
                );
                let loss_mask = Tensor::<2>::from_data(
                    TensorData::new(mask_vals, [batch_size, seq_len]),
                    eval_device,
                );
                let out = eval_model.forward(inputs);
                let loss = masked_cross_entropy_loss(out.logits.clone(), targets, loss_mask);

                total_loss += loss.into_scalar::<f32>() as f64;
                total_fire += out.avg_fire_rate as f64;
                total_w_zero += out.avg_w_zero as f64;
                total_eff_ops += out.eff_ops as f64;
            }
        }
    }

    let denom = batches as f64;
    Ok((
        (total_loss / denom) as f32,
        (total_fire / denom) as f32,
        (total_w_zero / denom) as f32,
        (total_eff_ops / denom) as f32,
    ))
}

// ============================================================================
// Pure-Blood Sleep Guardrails (Zero Eval Contamination & Zero External Teacher)
// ============================================================================

/// Deterministic verification backends permitted inside Pure-Blood nighttime Sleep.
/// External LLM judges / teacher endpoints are strictly forbidden.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PureSleepVerifierKind {
    Calc,
    Rustc,
    ExactRule,
}

/// Reason a candidate replay/dream sample was rejected by [`DreamReplayPurityGuard`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PurityRejection {
    /// Sample matched a blocked evaluation benchmark problem ID (e.g., `eval/eval_80.jsonl`).
    EvalContaminatedId(String),
    /// Sample prompt/text matched a blocked evaluation benchmark normalized text hash or signature.
    EvalContaminatedHash(u64),
    /// Sample originated from unverified L1 memory (`source == "auto_salience"`, `tier == "L1"`,
    /// `verified == false`, `promoted == false`, or unverified status).
    UnverifiedL1Memory(String),
    /// Sample referenced a forbidden external teacher model or HTTP/LLM teacher endpoint.
    ExternalTeacherForbidden(String),
}

impl std::fmt::Display for PurityRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EvalContaminatedId(id) => write!(f, "EvalContaminatedId({id})"),
            Self::EvalContaminatedHash(h) => write!(f, "EvalContaminatedHash(0x{h:016x})"),
            Self::UnverifiedL1Memory(why) => write!(f, "UnverifiedL1Memory({why})"),
            Self::ExternalTeacherForbidden(why) => write!(f, "ExternalTeacherForbidden({why})"),
        }
    }
}

/// Filtered candidate counts recorded by [`DreamReplayPurityGuard`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepPurityStats {
    #[serde(default)]
    pub eval_contaminated_dropped: usize,
    #[serde(default)]
    pub unverified_l1_dropped: usize,
    #[serde(default)]
    pub external_teacher_dropped: usize,
    #[serde(default)]
    pub accepted: usize,
}

impl SleepPurityStats {
    /// Adds another [`SleepPurityStats`] snapshot into `self`.
    pub fn merge(&mut self, other: Self) {
        self.eval_contaminated_dropped += other.eval_contaminated_dropped;
        self.unverified_l1_dropped += other.unverified_l1_dropped;
        self.external_teacher_dropped += other.external_teacher_dropped;
        self.accepted += other.accepted;
    }

    /// Total rejected candidates across all purity guard categories.
    #[inline]
    pub const fn total_dropped(self) -> usize {
        self.eval_contaminated_dropped
            + self.unverified_l1_dropped
            + self.external_teacher_dropped
    }
}

/// Normalizes text deterministically for contamination hashing: strips all Unicode whitespace
/// and lowercases so line-wrapping, indentation changes, or inserted spaces/newlines in
/// Japanese/English/code prompts produce identical hashes.
pub fn normalize_for_contamination_hash(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if !ch.is_whitespace() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

/// Computes a deterministic 64-bit FNV-1a hash of `normalize_for_contamination_hash(text)`.
pub fn deterministic_text_hash(text: &str) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let normalized = normalize_for_contamination_hash(text);
    let mut hash = FNV_OFFSET_BASIS;
    for b in normalized.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Enforces Pure-Blood nighttime Sleep invariants:
/// - **Zero external teacher models**: no external HTTP/LLM teacher endpoint is permitted
///   inside Sleep (deterministic verification only: `calc` / `rustc` / exact rule checks).
/// - **Base corpus replay floor**: `dream_base_mix_ratio >= 0.50`.
pub fn verify_pure_sleep_invariants(
    cfg: &SleepCycleConfig,
    external_teacher_endpoint: Option<&str>,
) -> Result<()> {
    if SLEEP_ALLOW_EXTERNAL_TEACHER {
        bail!("pure-blood sleep policy error: SLEEP_ALLOW_EXTERNAL_TEACHER must always be false");
    }
    if let Some(ep) = external_teacher_endpoint.filter(|s| !s.trim().is_empty()) {
        bail!(
            "pure-blood sleep invariant violated: external teacher endpoint '{ep}' is forbidden during nighttime Sleep (deterministic verification only: rustc / calc / exact rule)"
        );
    }
    if !cfg.dream_base_mix_ratio.is_finite() || cfg.dream_base_mix_ratio < 0.50 {
        bail!(
            "pure-blood sleep invariant violated: dream_base_mix_ratio ({}) must be >= 0.50",
            cfg.dream_base_mix_ratio
        );
    }
    Ok(())
}

/// Candidate replay/dream sample inspected by [`DreamReplayPurityGuard`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepReplayCandidate {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub problem_id: Option<String>,
    #[serde(default)]
    pub eval_id: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub instruction: Option<String>,
    #[serde(default)]
    pub response: Option<String>,
    #[serde(default)]
    pub assistant: Option<String>,
    #[serde(default)]
    pub output: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub extra_texts: Vec<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub tier: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub verified: Option<bool>,
    #[serde(default)]
    pub promoted: Option<bool>,
    #[serde(default)]
    pub teacher_model: Option<String>,
    #[serde(default)]
    pub teacher_endpoint: Option<String>,
    #[serde(default)]
    pub verifier: Option<String>,
}

impl SleepReplayCandidate {
    /// Extracts a [`SleepReplayCandidate`] from an arbitrary JSON object (supports SFT JSONL,
    /// multi-turn `turns`/`messages` JSONL, and SQLite L1/L2 memory dumps where `id` may be integer).
    pub fn from_json_value(v: &serde_json::Value) -> Self {
        let get_str = |k: &str| -> Option<String> {
            v.get(k).and_then(|val| match val {
                serde_json::Value::String(s) => Some(s.clone()),
                serde_json::Value::Number(n) => Some(n.to_string()),
                _ => None,
            })
        };
        let get_bool = |k: &str| -> Option<bool> {
            v.get(k).and_then(|val| match val {
                serde_json::Value::Bool(b) => Some(*b),
                serde_json::Value::Number(n) => n.as_i64().map(|i| i != 0),
                serde_json::Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" => Some(true),
                    "false" | "0" | "no" => Some(false),
                    _ => None,
                },
                _ => None,
            })
        };

        let mut extra_texts = Vec::new();
        for arr_key in ["turns", "messages"] {
            if let Some(arr) = v.get(arr_key).and_then(|x| x.as_array()) {
                for item in arr {
                    if let Some(c) = item.get("content").and_then(|x| x.as_str()) {
                        extra_texts.push(c.to_string());
                    }
                    if let Some(th) = item.get("think").and_then(|x| x.as_str()) {
                        extra_texts.push(th.to_string());
                    }
                }
            }
        }
        if let Some(inp) = v.get("input").and_then(|x| x.as_str()) {
            extra_texts.push(inp.to_string());
        }
        if let Some(th) = v.get("think").and_then(|x| x.as_str()) {
            extra_texts.push(th.to_string());
        }

        Self {
            id: get_str("id"),
            problem_id: get_str("problem_id"),
            eval_id: get_str("eval_id"),
            prompt: get_str("prompt"),
            user: get_str("user"),
            instruction: get_str("instruction"),
            response: get_str("response"),
            assistant: get_str("assistant"),
            output: get_str("output"),
            content: get_str("content"),
            extra_texts,
            source: get_str("source"),
            tier: get_str("tier"),
            status: get_str("status"),
            verified: get_bool("verified"),
            promoted: get_bool("promoted"),
            teacher_model: get_str("teacher_model"),
            teacher_endpoint: get_str("teacher_endpoint"),
            verifier: get_str("verifier"),
        }
    }

    fn all_texts(&self) -> impl Iterator<Item = &str> {
        [
            self.prompt.as_deref(),
            self.user.as_deref(),
            self.instruction.as_deref(),
            self.response.as_deref(),
            self.assistant.as_deref(),
            self.output.as_deref(),
            self.content.as_deref(),
        ]
        .into_iter()
        .flatten()
        .chain(self.extra_texts.iter().map(String::as_str))
    }

    fn all_ids(&self) -> impl Iterator<Item = &str> {
        [
            self.id.as_deref(),
            self.problem_id.as_deref(),
            self.eval_id.as_deref(),
        ]
        .into_iter()
        .flatten()
    }
}

/// Deterministic contamination & purity guard for Pure-Blood nighttime Sleep replay / dream data.
///
/// Enforces three hard boundaries:
/// 1. **Zero Eval Contamination**: blocks any candidate matching an evaluation problem ID,
///    normalized prompt/solution hash, or embedded prompt/signature from `eval/eval_80.jsonl`
///    (or any configured blocklist).
/// 2. **Zero Unverified L1 Memory**: blocks any candidate with `source == "auto_salience"`,
///    `tier == "L1"`, `verified == false`, `promoted == false`, or unverified status.
/// 3. **Zero External Teacher**: blocks any candidate tagged with an external teacher model,
///    HTTP endpoint, or LLM judge.
#[derive(Clone, Debug, Default)]
pub struct DreamReplayPurityGuard {
    blocked_ids: HashSet<String>,
    blocked_text_hashes: HashSet<u64>,
    blocked_substrings: Vec<String>,
}

impl DreamReplayPurityGuard {
    /// Creates an empty purity guard (still enforces unverified-L1 and zero-external-teacher rules).
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads a contamination blocklist from a JSONL file (such as `eval/eval_80.jsonl`).
    pub fn from_jsonl_file(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let raw = fs::read_to_string(path_ref).with_context(|| {
            format!(
                "failed to read Sleep eval blocklist '{}'",
                path_ref.display()
            )
        })?;
        Self::from_jsonl_str(&raw).with_context(|| {
            format!(
                "failed to parse Sleep eval blocklist '{}'",
                path_ref.display()
            )
        })
    }

    /// Parses an evaluation contamination blocklist from JSONL content (e.g., `eval/eval_80.jsonl`).
    pub fn from_jsonl_str(content: &str) -> Result<Self> {
        let mut guard = Self::new();
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(trimmed).with_context(|| {
                format!("invalid JSON on blocklist line {}", idx + 1)
            })?;
            for id_key in ["id", "problem_id", "eval_id"] {
                if let Some(id_str) = val.get(id_key).and_then(|v| v.as_str()) {
                    guard.add_blocked_id(id_str);
                }
            }
            for prompt_key in ["prompt", "user", "instruction", "text"] {
                if let Some(s) = val.get(prompt_key).and_then(|v| v.as_str()) {
                    guard.add_blocked_text(s);
                }
            }
            if let Some(sig) = val.get("expected_signature").and_then(|v| v.as_str()) {
                let norm = normalize_for_contamination_hash(sig);
                if norm.chars().count() >= 16 {
                    guard.blocked_text_hashes.insert(deterministic_text_hash(sig));
                    guard.blocked_substrings.push(norm);
                }
            }
            // Only hash longer reference solutions (>= 24 chars) so single-word answers
            // like "DENY" or "40" never trigger false positives on unrelated deterministic traces.
            if let Some(sol) = val.get("reference_solution").and_then(|v| v.as_str()) {
                let norm = normalize_for_contamination_hash(sol);
                if norm.chars().count() >= 24 {
                    guard.blocked_text_hashes.insert(deterministic_text_hash(sol));
                }
            }
        }
        Ok(guard)
    }

    /// Loads the configured `eval_blocklist_path` if set, otherwise auto-loads
    /// `eval/eval_80.jsonl` (or `../../eval/eval_80.jsonl` when invoked inside `crates/snn-cli`)
    /// if present on disk.
    pub fn from_config_or_default(cfg: &SleepCycleConfig) -> Result<Self> {
        if let Some(explicit) = cfg.eval_blocklist_path.as_deref() {
            return Self::from_jsonl_file(explicit);
        }
        for candidate_path in [
            Path::new(DEFAULT_EVAL_BLOCKLIST_PATH),
            Path::new("../../eval/eval_80.jsonl"),
        ] {
            if candidate_path.exists() {
                return Self::from_jsonl_file(candidate_path);
            }
        }
        Ok(Self::new())
    }

    /// Registers an evaluation problem ID (normalized lowercase) on the contamination blocklist.
    pub fn add_blocked_id(&mut self, id: &str) {
        let norm = id.trim().to_ascii_lowercase();
        if !norm.is_empty() {
            self.blocked_ids.insert(norm);
        }
    }

    /// Registers an evaluation prompt/text string on the contamination blocklist by normalized hash
    /// (and substring containment for texts `>= 24` chars).
    pub fn add_blocked_text(&mut self, text: &str) {
        let norm = normalize_for_contamination_hash(text);
        if !norm.is_empty() {
            self.blocked_text_hashes.insert(deterministic_text_hash(&norm));
            if norm.chars().count() >= 24 {
                self.blocked_substrings.push(norm);
            }
        }
    }

    /// Number of blocked evaluation problem IDs loaded.
    #[inline]
    pub fn blocked_id_count(&self) -> usize {
        self.blocked_ids.len()
    }

    /// Number of blocked evaluation text hashes loaded.
    #[inline]
    pub fn blocked_hash_count(&self) -> usize {
        self.blocked_text_hashes.len()
    }

    /// Validates a single [`SleepReplayCandidate`] against all Pure-Blood Sleep rules.
    pub fn check_candidate(
        &self,
        candidate: &SleepReplayCandidate,
    ) -> std::result::Result<(), PurityRejection> {
        // 1. Zero external teacher / HTTP LLM teacher endpoint inside nighttime Sleep.
        if let Some(tm) = candidate.teacher_model.as_deref().map(str::trim)
            && !tm.is_empty()
        {
            return Err(PurityRejection::ExternalTeacherForbidden(format!(
                "teacher_model={tm}"
            )));
        }
        if let Some(ep) = candidate.teacher_endpoint.as_deref().map(str::trim)
            && !ep.is_empty()
        {
            return Err(PurityRejection::ExternalTeacherForbidden(format!(
                "teacher_endpoint={ep}"
            )));
        }
        if let Some(src) = candidate.source.as_deref() {
            let src_lc = src.trim().to_ascii_lowercase();
            if src_lc.contains("external_teacher")
                || src_lc.contains("llm_teacher")
                || src_lc.contains("teacher_distill")
                || src_lc.contains("openai")
                || src_lc.contains("anthropic")
                || src_lc.contains("http://")
                || src_lc.contains("https://")
            {
                return Err(PurityRejection::ExternalTeacherForbidden(format!(
                    "source={src}"
                )));
            }
        }
        if let Some(ver) = candidate.verifier.as_deref() {
            let ver_lc = ver.trim().to_ascii_lowercase();
            if matches!(
                ver_lc.as_str(),
                "llm_judge" | "external_llm" | "external_teacher" | "teacher"
            ) {
                return Err(PurityRejection::ExternalTeacherForbidden(format!(
                    "verifier={ver}"
                )));
            }
        }

        // 2. Reject unverified L1 memory entries (`auto_salience`, `tier == "L1"`,
        //    `verified == false`, `promoted == false`, or unverified status).
        if let Some(src) = candidate.source.as_deref()
            && src.trim().eq_ignore_ascii_case("auto_salience")
        {
            return Err(PurityRejection::UnverifiedL1Memory(
                "source=auto_salience".to_string(),
            ));
        }
        if let Some(tier) = candidate.tier.as_deref() {
            let tier_lc = tier.trim().to_ascii_lowercase();
            if tier_lc == "l1" || tier_lc == "l1_scratchpad" {
                return Err(PurityRejection::UnverifiedL1Memory(format!("tier={tier}")));
            }
        }
        if candidate.verified == Some(false) {
            return Err(PurityRejection::UnverifiedL1Memory(
                "verified=false".to_string(),
            ));
        }
        if candidate.promoted == Some(false) {
            return Err(PurityRejection::UnverifiedL1Memory(
                "promoted=false".to_string(),
            ));
        }
        if let Some(status) = candidate.status.as_deref() {
            let st_lc = status.trim().to_ascii_lowercase();
            if matches!(
                st_lc.as_str(),
                "unverified" | "pending" | "rejected" | "unpromoted" | "l1_only" | "draft"
            ) {
                return Err(PurityRejection::UnverifiedL1Memory(format!(
                    "status={status}"
                )));
            }
        }

        // 3. Reject eval contamination by problem ID or normalized text hash / substring.
        for id in candidate.all_ids() {
            let id_lc = id.trim().to_ascii_lowercase();
            if !id_lc.is_empty() && self.blocked_ids.contains(&id_lc) {
                return Err(PurityRejection::EvalContaminatedId(id.to_string()));
            }
        }
        for text in candidate.all_texts() {
            let norm = normalize_for_contamination_hash(text);
            if norm.is_empty() {
                continue;
            }
            let h = deterministic_text_hash(&norm);
            if self.blocked_text_hashes.contains(&h) {
                return Err(PurityRejection::EvalContaminatedHash(h));
            }
            if norm.chars().count() >= 16 {
                for sub in &self.blocked_substrings {
                    if norm.contains(sub.as_str()) {
                        return Err(PurityRejection::EvalContaminatedHash(
                            deterministic_text_hash(sub),
                        ));
                    }
                }
            }
        }

        Ok(())
    }

    /// Checks a [`VerifiedDreamTrace`] against the contamination blocklist.
    pub fn check_dream_trace(
        &self,
        trace: &VerifiedDreamTrace,
    ) -> std::result::Result<(), PurityRejection> {
        let cand = SleepReplayCandidate {
            prompt: Some(trace.prompt.clone()),
            response: Some(trace.response.clone()),
            verified: Some(true),
            promoted: Some(true),
            ..Default::default()
        };
        self.check_candidate(&cand)
    }

    /// Filters a vector of [`VerifiedDreamTrace`]s through the purity guard, returning
    /// `(pure_traces, stats)`.
    pub fn filter_dream_traces(
        &self,
        traces: Vec<VerifiedDreamTrace>,
    ) -> (Vec<VerifiedDreamTrace>, SleepPurityStats) {
        let mut kept = Vec::with_capacity(traces.len());
        let mut stats = SleepPurityStats::default();
        for tr in traces {
            match self.check_dream_trace(&tr) {
                Ok(()) => {
                    stats.accepted += 1;
                    kept.push(tr);
                }
                Err(PurityRejection::EvalContaminatedId(_) | PurityRejection::EvalContaminatedHash(_)) => {
                    stats.eval_contaminated_dropped += 1;
                }
                Err(PurityRejection::UnverifiedL1Memory(_)) => {
                    stats.unverified_l1_dropped += 1;
                }
                Err(PurityRejection::ExternalTeacherForbidden(_)) => {
                    stats.external_teacher_dropped += 1;
                }
            }
        }
        (kept, stats)
    }

    /// Filters an auxiliary replay JSONL string line-by-line, dropping any line that fails
    /// Pure-Blood Sleep checks (eval contamination, unverified L1 / `auto_salience`, or
    /// external teacher metadata) and returning `(clean_jsonl, stats)`.
    pub fn filter_jsonl_str(&self, jsonl: &str) -> Result<(String, SleepPurityStats)> {
        let mut kept_lines = Vec::new();
        let mut stats = SleepPurityStats::default();

        for (idx, line) in jsonl.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(trimmed).with_context(|| {
                format!("invalid JSON on Sleep replay JSONL line {}", idx + 1)
            })?;
            let cand = SleepReplayCandidate::from_json_value(&val);
            match self.check_candidate(&cand) {
                Ok(()) => {
                    stats.accepted += 1;
                    kept_lines.push(trimmed);
                }
                Err(PurityRejection::EvalContaminatedId(_) | PurityRejection::EvalContaminatedHash(_)) => {
                    stats.eval_contaminated_dropped += 1;
                }
                Err(PurityRejection::UnverifiedL1Memory(_)) => {
                    stats.unverified_l1_dropped += 1;
                }
                Err(PurityRejection::ExternalTeacherForbidden(_)) => {
                    stats.external_teacher_dropped += 1;
                }
            }
        }

        Ok((kept_lines.join("\n"), stats))
    }
}

/// Runs a single training optimizer step (supports both `--train-fast` and standard forward/backward,
/// as well as masked dream/aux batches mixed with base corpus replay).
#[allow(clippy::too_many_arguments)]
fn run_sleep_train_step(
    model: SpikingRwkv,
    fast_optim: &mut FastAdamWOptimizer,
    step_weight_cache: &mut StepWeightCache,
    dataset: &TrainingDataset,
    dream_traces: &[VerifiedDreamTrace],
    aux_sft: Option<&SftDataset>,
    use_aux_or_dream: bool,
    pad_id: u32,
    cfg: &SleepCycleConfig,
    lr: f64,
    rng: &mut StdRng,
    train_device: &Device,
) -> Result<(SpikingRwkv, f32, f32, f32)> {
    let loss_fn = CrossEntropyLossConfig::new().init(train_device);
    let vocab_size = model.config().vocab_size;
    let loss_scale = 1.0f32 / (cfg.grad_accum as f32);

    let mut grad_accumulator = GradientsAccumulator::<SpikingRwkv>::new();
    let mut acc_loss = 0.0f64;
    let mut acc_fire = 0.0f64;
    let mut acc_w_zero = 0.0f64;

    if cfg.train_fast {
        step_weight_cache.refresh(&model);
    }

    for _micro in 0..cfg.grad_accum {
        let (inputs, targets, mask_opt) = if use_aux_or_dream && !dream_traces.is_empty() {
            let (i, t, m) = sample_dream_batch(
                dream_traces,
                cfg.batch_size,
                cfg.seq_len,
                pad_id,
                rng,
                train_device,
            );
            (i, t, Some(m))
        } else if use_aux_or_dream && let Some(sft) = aux_sft {
            let (i, t, m) =
                sft.sample_train_batch(cfg.batch_size, cfg.seq_len, rng, train_device)?;
            (i, t, Some(m))
        } else {
            match dataset {
                TrainingDataset::Lm(lm) => {
                    let (i, t) =
                        lm.sample_train_batch(cfg.batch_size, cfg.seq_len, rng, train_device)?;
                    (i, t, None)
                }
                TrainingDataset::Sft(sft) => {
                    let (i, t, m) =
                        sft.sample_train_batch(cfg.batch_size, cfg.seq_len, rng, train_device)?;
                    (i, t, Some(m))
                }
            }
        };

        if cfg.train_fast {
            let out = model.forward_backward_train_fast(
                inputs,
                targets,
                mask_opt,
                step_weight_cache,
                cfg.ce_chunk_tokens,
                loss_scale,
            );
            acc_loss += out.loss_tensor.into_scalar::<f32>() as f64;
            acc_fire += out.fire_rate_tensor.into_scalar::<f32>() as f64;
            acc_w_zero += out.w_zero_tensor.into_scalar::<f32>() as f64;
            grad_accumulator.accumulate(&model, out.grads);
        } else {
            let out = model.forward(inputs);
            let loss = match mask_opt {
                Some(mask) => masked_cross_entropy_loss(out.logits, targets, mask),
                None => {
                    let logits_2d = out
                        .logits
                        .reshape([cfg.batch_size * cfg.seq_len, vocab_size]);
                    let targets_1d = targets.reshape([cfg.batch_size * cfg.seq_len]);
                    loss_fn.forward(logits_2d, targets_1d)
                }
            };
            acc_loss += loss.clone().into_scalar::<f32>() as f64;
            acc_fire += out.avg_fire_rate as f64;
            acc_w_zero += out.avg_w_zero as f64;
            let scaled = if cfg.grad_accum > 1 {
                loss.mul_scalar(loss_scale)
            } else {
                loss
            };
            let grads = GradientsParams::from_grads(scaled.backward(), &model);
            grad_accumulator.accumulate(&model, grads);
        }
    }

    let grads = grad_accumulator.grads();
    let updated_model = fast_optim.step(lr, model, grads);
    let denom = cfg.grad_accum as f64;
    Ok((
        updated_model,
        (acc_loss / denom) as f32,
        (acc_fire / denom) as f32,
        (acc_w_zero / denom) as f32,
    ))
}

/// Computes the Cold-Start LR Boost multiplier for newly grown parameters at REM step `step` (1-indexed).
#[inline]
fn cold_start_boost_at_step(step: usize, warmup_steps: usize, target_boost: f32) -> f32 {
    if target_boost <= 1.0 {
        return 1.0;
    }
    if warmup_steps <= 1 || step >= warmup_steps {
        return target_boost;
    }
    let progress = ((step - 1) as f32) / ((warmup_steps - 1) as f32);
    1.0 + (target_boost - 1.0) * progress.clamp(0.0, 1.0)
}

/// Main CLI entry point for `--sleep-cycle`.
pub fn run_sleep_cycle(args: &CliArgs) -> Result<SleepCycleReport> {
    let sleep_cfg = SleepCycleConfig::from_cli(args)?;

    let is_sft = args.sft || args.sft_data.is_some();
    let (data_path, use_bin_loader) = if is_sft {
        let sft_path = args
            .sft_data
            .as_deref()
            .or(args.data.as_deref())
            .context("--sleep-cycle with --sft requires --sft-data <path.jsonl>")?;
        (sft_path, false)
    } else if let Some(bin_path) = args.data_bin.as_deref() {
        (bin_path, true)
    } else if let Some(path) = args.data.as_deref() {
        (path, is_bin_dataset_file(path))
    } else {
        bail!("--sleep-cycle requires --data <path>, --data-bin <path>, or --sft-data <path>");
    };

    let (eval_device, backend_name) = select_inference_device_at(0);
    eval_device.seed(sleep_cfg.seed);

    let precision_override = resolve_precision_override(args)?;

    // Ensure master checkpoint exists in `ckpt_dir`: either load existing, copy from `--finetune`,
    // or initialize a fresh seed checkpoint atomically.
    let master_weights = sleep_cfg.ckpt_dir.join(WEIGHTS_FILENAME);
    let master_config = sleep_cfg.ckpt_dir.join(CONFIG_FILENAME);
    let tokenizer = if master_weights.exists() && master_config.exists() {
        let ckpt_cfg = load_checkpoint_config(&sleep_cfg.ckpt_dir)?;
        resolve_generation_tokenizer(args.tokenizer.as_deref(), &ckpt_cfg)?
    } else if let Some(src_dir) = args.finetune.as_deref() {
        let src_cfg = load_checkpoint_config(src_dir)?;
        let tok = resolve_generation_tokenizer(args.tokenizer.as_deref(), &src_cfg)?;
        let mut model_cfg = src_cfg.model;
        if let Some(p) = precision_override {
            model_cfg.mixed_precision_bf16 = p.is_bf16();
        }
        if let Some(gc) = args.resolve_grad_checkpoint_override()? {
            model_cfg.grad_checkpoint = gc;
        }
        let mut seed_model = model_cfg.init(&eval_device);
        load_weights_into_model(src_dir, &mut seed_model)?;
        let new_ckpt_cfg = CheckpointConfig {
            model: model_cfg,
            tokenizer: tok.metadata(),
        };
        save_checkpoint_atomic(&sleep_cfg.ckpt_dir, &seed_model, &new_ckpt_cfg)?;
        tok
    } else {
        let tok = TextTokenizer::from_optional_file(args.tokenizer.as_deref())?;
        let precision = precision_override.unwrap_or(PrecisionMode::Fp32);
        let model_cfg = args.build_model_config(tok.vocab_size(), precision)?;
        let seed_model = model_cfg.init(&eval_device);
        let new_ckpt_cfg = CheckpointConfig {
            model: model_cfg,
            tokenizer: tok.metadata(),
        };
        save_checkpoint_atomic(&sleep_cfg.ckpt_dir, &seed_model, &new_ckpt_cfg)?;
        tok
    };

    let dataset = if is_sft {
        let sft_ds = SftDataset::from_jsonl_file(data_path, &tokenizer, args.val_ratio)?;
        TrainingDataset::Sft(sft_ds)
    } else if use_bin_loader {
        let (ds, bin_vocab) = TokenDataset::from_bin_file(data_path, args.val_ratio as f32)?;
        if bin_vocab != tokenizer.vocab_size() {
            bail!(
                "binary dataset vocab_size ({bin_vocab}) != tokenizer vocab_size ({})",
                tokenizer.vocab_size()
            );
        }
        TrainingDataset::Lm(ds)
    } else {
        let ds = TokenDataset::from_file(data_path, &tokenizer, args.val_ratio)?;
        TrainingDataset::Lm(ds)
    };

    verify_pure_sleep_invariants(&sleep_cfg, None)?;
    let purity_guard = DreamReplayPurityGuard::from_config_or_default(&sleep_cfg)?;
    let mut aux_purity_stats = SleepPurityStats::default();
    let aux_sft = match sleep_cfg.aux_jsonl.as_deref() {
        Some(path) => {
            let raw = fs::read_to_string(path).with_context(|| {
                format!(
                    "failed to read auxiliary Sleep JSONL '{}'",
                    path.display()
                )
            })?;
            let (clean_jsonl, stats) = purity_guard.filter_jsonl_str(&raw).with_context(|| {
                format!(
                    "failed to filter auxiliary Sleep JSONL '{}'",
                    path.display()
                )
            })?;
            aux_purity_stats = stats;
            if stats.total_dropped() > 0 {
                eprintln!(
                    "[pure-sleep] filtered aux_jsonl '{}': accepted={} dropped(eval={}, unverified_l1={}, ext_teacher={})",
                    path.display(),
                    stats.accepted,
                    stats.eval_contaminated_dropped,
                    stats.unverified_l1_dropped,
                    stats.external_teacher_dropped,
                );
            }
            if clean_jsonl.trim().is_empty() {
                None
            } else {
                Some(SftDataset::from_jsonl_str(&clean_jsonl, &tokenizer, 0.0)?)
            }
        }
        None => None,
    };

    println!(
        "snn-cli sleep-cycle | backend={backend_name} | ckpt_dir={} | max_params={} max_layers={} max_gens={} | min_survival={:.2} width_grow={:.0}% dream_rollouts={} | pure_sleep=1(ext_teacher=OFF, eval_blocklist_ids={})",
        sleep_cfg.ckpt_dir.display(),
        sleep_cfg.max_params,
        sleep_cfg.max_layers,
        sleep_cfg.max_generations,
        sleep_cfg.min_survival,
        sleep_cfg.width_grow_ratio * 100.0,
        sleep_cfg.dream_rollouts,
        purity_guard.blocked_id_count(),
    );

    let report = run_sleep_cycle_inner_with_purity(
        &sleep_cfg,
        &dataset,
        &tokenizer,
        aux_sft.as_ref(),
        &purity_guard,
        aux_purity_stats,
        &eval_device,
        backend_name,
        NightmareFaultInjection::None,
    )?;
    print!("{}", report.format_generation_table());
    Ok(report)
}

/// Core Autonomous Growth / Biphasic Sleep execution engine (also callable directly by E2E tests).
#[allow(dead_code)]
pub(crate) fn run_sleep_cycle_inner(
    cfg: &SleepCycleConfig,
    dataset: &TrainingDataset,
    tokenizer: &TextTokenizer,
    aux_sft: Option<&SftDataset>,
    eval_device: &Device,
    backend_name: &str,
    fault_injection: NightmareFaultInjection,
) -> Result<SleepCycleReport> {
    let purity_guard = DreamReplayPurityGuard::from_config_or_default(cfg)?;
    run_sleep_cycle_inner_with_purity(
        cfg,
        dataset,
        tokenizer,
        aux_sft,
        &purity_guard,
        SleepPurityStats::default(),
        eval_device,
        backend_name,
        fault_injection,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_sleep_cycle_inner_with_purity(
    cfg: &SleepCycleConfig,
    dataset: &TrainingDataset,
    tokenizer: &TextTokenizer,
    aux_sft: Option<&SftDataset>,
    purity_guard: &DreamReplayPurityGuard,
    aux_purity_stats: SleepPurityStats,
    eval_device: &Device,
    backend_name: &str,
    fault_injection: NightmareFaultInjection,
) -> Result<SleepCycleReport> {
    cfg.validate()?;
    verify_pure_sleep_invariants(cfg, None)?;

    let wake_seed = derive_wake_holdout_seed(cfg.seed);

    let init_ckpt_cfg = load_checkpoint_config(&cfg.ckpt_dir)?;
    let init_eval_model = {
        let mut m = init_ckpt_cfg.model.init(eval_device);
        load_weights_into_model(&cfg.ckpt_dir, &mut m)?;
        m
    };
    let initial_params = init_eval_model.num_params();
    let (initial_val_loss, _, _, _) = evaluate_holdout_wake_validation(
        &init_eval_model,
        dataset,
        cfg.batch_size,
        cfg.seq_len,
        cfg.eval_batches,
        wake_seed,
        eval_device,
    )?;

    let mut current_action = SleepAction::GrowWidth; // Initial action is ALWAYS GrowWidth!
    let mut transition_state = TransitionState::default();
    let mut generations: Vec<GenerationRecord> = Vec::new();
    let mut nightmares_aborted = 0usize;
    let mut generations_promoted = 0usize;
    let mut total_purity_stats = aux_purity_stats;
    let mut stop_reason = String::new();
    let mut last_val_loss = initial_val_loss;
    let mut last_params = initial_params;
    let mut last_n_layers = init_ckpt_cfg.model.n_layers;
    let mut last_d_ffn = init_ckpt_cfg.model.resolved_d_ffn_per_layer();
    let mut exported_snnp_path: Option<PathBuf> = None;
    let history_path = cfg.ckpt_dir.join(SLEEP_HISTORY_FILENAME);
    let pad_id = tokenizer.special_tokens().eos.unwrap_or(0);

    for generation in 1..=cfg.max_generations {
        if current_action == SleepAction::Stop {
            break;
        }

        // Load latest master metadata before forking shadow
        let master_cfg = load_checkpoint_config(&cfg.ckpt_dir)?;
        let master_trainer_state = load_trainer_state(&cfg.ckpt_dir)?.unwrap_or(TrainerState {
            completed_steps: 0,
            best_val_loss: Some(last_val_loss),
            tokens_seen: 0,
        });

        // Hard limit guard before entering shadow REM/NREM
        if last_params >= cfg.max_params {
            stop_reason = format!("reached max_params budget ({last_params} >= {})", cfg.max_params);
            current_action = SleepAction::Stop;
            break;
        }
        if current_action == SleepAction::GrowDepth && master_cfg.model.n_layers >= cfg.max_layers {
            stop_reason = format!(
                "reached max_layers budget ({} >= {})",
                master_cfg.model.n_layers, cfg.max_layers
            );
            current_action = SleepAction::Stop;
            break;
        }

        // 1. Snapshot Fork -> isolated shadow workspace
        let shadow = ShadowWorkspace::fork_from_master(&cfg.ckpt_dir, generation)?;
        let shadow_cfg = load_checkpoint_config(shadow.path())?;
        let train_device = if shadow_cfg.model.grad_checkpoint {
            eval_device.clone().autodiff().gradient_checkpointing()
        } else {
            eval_device.clone().autodiff()
        };
        train_device.seed(cfg.seed.wrapping_add((generation as u64) * 1009));

        let mut model = shadow_cfg.model.init(&train_device);
        load_weights_into_model(shadow.path(), &mut model)?;
        let amp_policy = model.amp_policy(&train_device);
        log_amp_policy_warning(amp_policy, backend_name);

        let d_ffn_before = model.config().resolved_d_ffn_per_layer();
        let n_layers_before = model.config().n_layers;
        let params_before = model.num_params();
        let cal_seed = derive_calibration_seed(cfg.seed, generation);

        // Measure exact pre-wake baseline on the strictly disjoint Holdout Wake Gate half
        let (val_loss_before, _fire_before, _w_zero_before, _eff_before) =
            evaluate_holdout_wake_validation(
                &model.valid(),
                dataset,
                cfg.batch_size,
                cfg.seq_len,
                cfg.eval_batches,
                wake_seed,
                eval_device,
            )?;

        let has_bitlinear = !model.config().use_dense_baseline
            && (model.config().use_bitlinear_v_proj
                || model.config().use_bitlinear_o_proj
                || model.config().use_bitlinear_all);
        let mut nightmare_detector = NightmareDetector::new(val_loss_before, cfg, has_bitlinear);

        let optim_mode = if cfg.optim_8bit {
            FastOptimMode::Blockwise8Bit
        } else {
            FastOptimMode::FusedFp32
        };
        let mut fast_optim = FastAdamWConfig::new(optim_mode)
            .with_weight_decay(cfg.weight_decay)
            .with_grad_clip(cfg.grad_clip)
            .with_anchored_decay(model.config().anchored_decay)
            .init();
        let mut step_weight_cache = StepWeightCache::new();
        let mut rng = StdRng::seed_from_u64(cfg.seed.wrapping_add((generation as u64) * 7919));

        // 2. REM Phase: Structural Growth + Pure-Blood Dream Rollouts + Cold-Start Boosted Training
        let (dream_traces, dream_purity_stats) = if cfg.dream_rollouts > 0 {
            let raw_traces = generate_verified_dream_rollouts(
                &model.valid(),
                tokenizer,
                cfg.dream_rollouts,
                cfg.dream_temperature,
                cfg.dream_max_tokens,
                cfg.seed.wrapping_add((generation as u64) * 313),
            )?;
            purity_guard.filter_dream_traces(raw_traces)
        } else {
            (Vec::new(), SleepPurityStats::default())
        };
        total_purity_stats.merge(dream_purity_stats);
        let mut gen_purity_stats = dream_purity_stats;
        if generation == 1 {
            gen_purity_stats.merge(aux_purity_stats);
        }
        let dream_verified_count = dream_traces.len();

        let mut boosted_param_ids: Vec<ParamId> = Vec::new();
        let mut total_added_delta: usize = 0;
        let mut inserted_layer_idx: Option<usize> = None;

        match current_action {
            SleepAction::GrowWidth => {
                let n_layers = model.config().n_layers;
                for layer_idx in 0..n_layers {
                    let cur_d_ffn = model.config().d_ffn_for_layer(layer_idx);
                    let raw_delta = ((cur_d_ffn as f32) * cfg.width_grow_ratio).round() as usize;
                    let delta_ch = align_up_32(raw_delta.max(FFN_CHANNEL_ALIGN));
                    let grow_seed = cfg
                        .seed
                        .wrapping_add((generation as u64) * 10_000 + (layer_idx as u64));
                    let (grown, rep) = grow_ffn_width(model, layer_idx, delta_ch, grow_seed)
                        .map_err(|e| anyhow::anyhow!("grow_ffn_width(layer={layer_idx}) failed: {e}"))?;
                    model = grown;
                    fast_optim
                        .apply_topology_ops(&rep.optimizer_ops)
                        .map_err(|e| anyhow::anyhow!("optimizer resize after grow_ffn_width failed: {e}"))?;
                    refresh_or_invalidate_step_cache(&mut step_weight_cache, None);
                    total_added_delta += rep.delta_ch;
                    boosted_param_ids.extend(rep.boosted_param_ids);
                }
            }
            SleepAction::GrowDepth => {
                let n_layers = model.config().n_layers;
                let insert_idx = ((n_layers * 2) / 3).clamp(1, n_layers);
                let min_floor = min_ffn_width_for_model(model.config().d_model);
                let new_d_ffn = align_up_32(model.config().d_ffn().max(min_floor));
                let grow_seed = cfg.seed.wrapping_add((generation as u64) * 20_000);
                let (grown, rep) = grow_depth(model, insert_idx, Some(new_d_ffn), grow_seed)
                    .map_err(|e| anyhow::anyhow!("grow_depth(insert_idx={insert_idx}) failed: {e}"))?;
                model = grown;
                fast_optim
                    .apply_topology_ops(&rep.optimizer_ops)
                    .map_err(|e| anyhow::anyhow!("optimizer resize after grow_depth failed: {e}"))?;
                refresh_or_invalidate_step_cache(&mut step_weight_cache, None);
                inserted_layer_idx = Some(rep.insert_idx);
                boosted_param_ids.extend(rep.boosted_param_ids);
            }
            SleepAction::Stop => unreachable!("Stop handled at loop top"),
        }

        let mut aborted_nightmare: Option<NightmareReason> = None;
        let mut last_fire_rate = 0.0f32;
        let mut last_w_zero = 0.0f32;
        let mut steps_executed_in_gen = 0usize;

        // REM training steps with Cold-Start LR Boost (1.5x..2.0x) on newly grown params
        let rem_eval_interval = (cfg.rem_steps / 2).max(1);
        for rem_step in 1..=cfg.rem_steps {
            let boost_mult = cold_start_boost_at_step(
                rem_step,
                cfg.cold_start_warmup_steps,
                cfg.cold_start_lr_boost,
            );
            let boost_map: HashMap<ParamId, f32> = boosted_param_ids
                .iter()
                .map(|&pid| (pid, boost_mult))
                .collect();
            fast_optim.set_param_lr_boosts(boost_map);

            // Mix verified dream traces / aux JSONL while strictly preserving >= 50% base corpus
            let has_aux = !dream_traces.is_empty() || aux_sft.is_some();
            let use_aux = has_aux && (rng.random::<f32>() >= cfg.dream_base_mix_ratio.max(0.50));

            let (next_model, mut step_loss, step_fire, step_w_zero) = run_sleep_train_step(
                model,
                &mut fast_optim,
                &mut step_weight_cache,
                dataset,
                &dream_traces,
                aux_sft,
                use_aux,
                pad_id,
                cfg,
                cfg.lr,
                &mut rng,
                &train_device,
            )?;
            model = next_model;
            steps_executed_in_gen += 1;
            last_fire_rate = step_fire;
            last_w_zero = step_w_zero;

            if fault_injection == NightmareFaultInjection::InjectNaNStepLoss && rem_step == 1 {
                step_loss = f32::NAN;
            }
            if let Some(reason) =
                nightmare_detector.check_step("REM", rem_step, step_loss, step_fire, step_w_zero)
            {
                aborted_nightmare = Some(reason);
                break;
            }

            if rem_step % rem_eval_interval == 0 {
                let (mut probe_val, probe_fire, probe_w_zero, _) = evaluate_holdout_wake_validation(
                    &model.valid(),
                    dataset,
                    cfg.batch_size,
                    cfg.seq_len,
                    cfg.eval_batches,
                    wake_seed,
                    eval_device,
                )?;
                if let NightmareFaultInjection::InjectValLossSpike { extra_loss } = fault_injection {
                    probe_val += extra_loss;
                }
                if let Some(reason) = nightmare_detector.check_val(
                    "REM_eval",
                    rem_step,
                    probe_val,
                    probe_fire,
                    probe_w_zero,
                ) {
                    aborted_nightmare = Some(reason);
                    break;
                }
            }
        }

        // 3. NREM Phase: Clear boost -> Cooldown -> Profile & Prune -> Readaptation FT
        fast_optim.clear_param_lr_boosts();
        let mut width_survival: Option<f32> = None;
        let mut depth_contribution: Option<f32> = None;
        let mut depth_survived = false;

        if aborted_nightmare.is_none() {
            // 3a. Low-LR WSD cooldown
            for cool_step in 1..=cfg.nrem_cooldown_steps {
                let cool_lr = scheduled_lr_with_kind(
                    cool_step,
                    cfg.nrem_cooldown_steps,
                    cfg.lr * 0.5,
                    0,
                    cfg.min_lr_ratio,
                    LrSchedule::Wsd,
                    1.0,
                );
                let (next_model, step_loss, step_fire, step_w_zero) = run_sleep_train_step(
                    model,
                    &mut fast_optim,
                    &mut step_weight_cache,
                    dataset,
                    &[],
                    None,
                    false,
                    pad_id,
                    cfg,
                    cool_lr,
                    &mut rng,
                    &train_device,
                )?;
                model = next_model;
                steps_executed_in_gen += 1;
                last_fire_rate = step_fire;
                last_w_zero = step_w_zero;
                if let Some(reason) = nightmare_detector.check_step(
                    "NREM_cooldown",
                    cool_step,
                    step_loss,
                    step_fire,
                    step_w_zero,
                ) {
                    aborted_nightmare = Some(reason);
                    break;
                }
            }
        }

        if aborted_nightmare.is_none() {
            // 3b. Importance Profiling & Physical Pruning (strictly on First Half / Calibration slice)
            let profile_batches = collect_calibration_token_batches(
                dataset,
                cfg.batch_size,
                cfg.seq_len,
                cfg.profile_batches,
                cal_seed,
                eval_device,
            )?;
            let eval_snapshot = model.valid();

            match current_action {
                SleepAction::GrowWidth => {
                    let profile = profile_ffn_importance(&eval_snapshot, &profile_batches)
                        .map_err(|e| anyhow::anyhow!("profile_ffn_importance failed: {e}"))?;
                    for layer_prof in &profile.layers {
                        let (pruned, rep) = prune_ffn_channels(
                            model,
                            layer_prof.layer_idx,
                            layer_prof,
                            cfg.prune_min_importance,
                            None,
                        )
                        .map_err(|e| {
                            anyhow::anyhow!(
                                "prune_ffn_channels(layer={}) failed: {e}",
                                layer_prof.layer_idx
                            )
                        })?;
                        model = pruned;
                        fast_optim
                            .apply_topology_ops(&rep.optimizer_ops)
                            .map_err(|e| {
                                anyhow::anyhow!("optimizer resize after prune_ffn_channels failed: {e}")
                            })?;
                        refresh_or_invalidate_step_cache(&mut step_weight_cache, None);
                    }
                    let sum_before: usize = d_ffn_before.iter().sum();
                    let sum_after: usize = model.config().resolved_d_ffn_per_layer().iter().sum();
                    let net_kept_delta = sum_after.saturating_sub(sum_before);
                    let s_width = if total_added_delta > 0 {
                        (net_kept_delta as f32 / total_added_delta as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    width_survival = Some(s_width);
                }
                SleepAction::GrowDepth => {
                    let target_idx = inserted_layer_idx.expect("inserted_layer_idx set for GrowDepth");
                    let contrib =
                        measure_layer_contribution(&eval_snapshot, target_idx, &profile_batches)
                            .map_err(|e| {
                                anyhow::anyhow!("measure_layer_contribution failed: {e}")
                            })?;
                    depth_contribution = Some(contrib.residual_contribution);
                    if contrib.residual_contribution < cfg.theta_layer
                        && contrib.mean_fire_rate < cfg.layer_min_fire_rate
                    {
                        let (pruned, rep) = prune_layer(model, target_idx).map_err(|e| {
                            anyhow::anyhow!("prune_layer(layer={target_idx}) failed: {e}")
                        })?;
                        model = pruned;
                        fast_optim
                            .apply_topology_ops(&rep.optimizer_ops)
                            .map_err(|e| {
                                anyhow::anyhow!("optimizer resize after prune_layer failed: {e}")
                            })?;
                        refresh_or_invalidate_step_cache(&mut step_weight_cache, None);
                        depth_survived = false;
                    } else {
                        depth_survived = contrib.residual_contribution >= cfg.theta_layer;
                    }
                }
                SleepAction::Stop => unreachable!(),
            }

            // 3c. Short Readaptation FT (5-10% of REM+cooldown, low LR)
            let readapt_steps = cfg.resolved_readapt_steps();
            let readapt_lr = cfg.lr * cfg.min_lr_ratio.max(0.05);
            for r_step in 1..=readapt_steps {
                let (next_model, step_loss, step_fire, step_w_zero) = run_sleep_train_step(
                    model,
                    &mut fast_optim,
                    &mut step_weight_cache,
                    dataset,
                    &[],
                    None,
                    false,
                    pad_id,
                    cfg,
                    readapt_lr,
                    &mut rng,
                    &train_device,
                )?;
                model = next_model;
                steps_executed_in_gen += 1;
                last_fire_rate = step_fire;
                last_w_zero = step_w_zero;
                if let Some(reason) = nightmare_detector.check_step(
                    "NREM_readapt",
                    r_step,
                    step_loss,
                    step_fire,
                    step_w_zero,
                ) {
                    aborted_nightmare = Some(reason);
                    break;
                }
            }
        }

        // 4. Final Evaluation & Atomic Wake Gate vs ABORT_NIGHTMARE
        if let Some(reason) = aborted_nightmare {
            nightmares_aborted += 1;
            shadow.cleanup()?;
            let rec = GenerationRecord {
                generation,
                action: current_action,
                d_ffn_per_layer_before: d_ffn_before.clone(),
                d_ffn_per_layer_after: d_ffn_before,
                n_layers_before,
                n_layers_after: n_layers_before,
                params_before,
                params_after: params_before,
                val_loss_before,
                val_loss_after: val_loss_before,
                delta_val_loss: 0.0,
                width_survival,
                depth_contribution,
                fire_rate: if last_fire_rate.is_finite() {
                    last_fire_rate
                } else {
                    0.0
                },
                w_zero: if last_w_zero.is_finite() {
                    last_w_zero
                } else {
                    0.0
                },
                eff_ops: 0.0,
                nightmare: Some(reason.clone()),
                wake_promoted: false,
                next_action: SleepAction::Stop,
                dream_verified_traces: dream_verified_count,
                purity_eval_contaminated_dropped: gen_purity_stats.eval_contaminated_dropped,
                purity_unverified_l1_dropped: gen_purity_stats.unverified_l1_dropped,
                purity_external_teacher_dropped: gen_purity_stats.external_teacher_dropped,
            };
            append_sleep_history(&cfg.ckpt_dir, &rec)?;
            generations.push(rec);
            stop_reason = format!("ABORT_NIGHTMARE: {reason}");
            current_action = SleepAction::Stop;
            eprintln!("[ABORT_NIGHTMARE] gen={generation} reason={reason} — shadow deleted, master untouched");
            break;
        }

        let eval_after_model = model.valid();
        let (mut val_loss_after, fire_after, w_zero_after, eff_ops_after) =
            evaluate_holdout_wake_validation(
                &eval_after_model,
                dataset,
                cfg.batch_size,
                cfg.seq_len,
                cfg.eval_batches,
                wake_seed,
                eval_device,
            )?;
        if let NightmareFaultInjection::InjectValLossSpike { extra_loss } = fault_injection {
            val_loss_after += extra_loss;
        }

        if let Some(reason) = nightmare_detector.check_val(
            "NREM_final",
            steps_executed_in_gen,
            val_loss_after,
            fire_after,
            w_zero_after,
        ) {
            nightmares_aborted += 1;
            shadow.cleanup()?;
            let rec = GenerationRecord {
                generation,
                action: current_action,
                d_ffn_per_layer_before: d_ffn_before.clone(),
                d_ffn_per_layer_after: d_ffn_before,
                n_layers_before,
                n_layers_after: n_layers_before,
                params_before,
                params_after: params_before,
                val_loss_before,
                val_loss_after,
                delta_val_loss: val_loss_after - val_loss_before,
                width_survival,
                depth_contribution,
                fire_rate: fire_after,
                w_zero: w_zero_after,
                eff_ops: eff_ops_after,
                nightmare: Some(reason.clone()),
                wake_promoted: false,
                next_action: SleepAction::Stop,
                dream_verified_traces: dream_verified_count,
                purity_eval_contaminated_dropped: gen_purity_stats.eval_contaminated_dropped,
                purity_unverified_l1_dropped: gen_purity_stats.unverified_l1_dropped,
                purity_external_teacher_dropped: gen_purity_stats.external_teacher_dropped,
            };
            append_sleep_history(&cfg.ckpt_dir, &rec)?;
            generations.push(rec);
            stop_reason = format!("ABORT_NIGHTMARE: {reason}");
            current_action = SleepAction::Stop;
            eprintln!("[ABORT_NIGHTMARE] gen={generation} reason={reason} — shadow deleted, master untouched");
            break;
        }

        let d_ffn_after = eval_after_model.config().resolved_d_ffn_per_layer();
        let n_layers_after = eval_after_model.config().n_layers;
        let params_after = eval_after_model.num_params();
        let delta_val_loss = val_loss_after - val_loss_before;

        // Atomic Wake Gate: val_loss non-degrading within tolerance AND eff_ops <= wake_max_eff_ops
        let val_gate_ok = val_loss_after.is_finite()
            && val_loss_after <= val_loss_before * (1.0 + cfg.wake_val_tolerance);
        let eff_gate_ok = eff_ops_after.is_finite() && eff_ops_after <= cfg.wake_max_eff_ops;
        let wake_promoted = val_gate_ok && eff_gate_ok;

        let (next_action, reason_str) = decide_next_action(
            current_action,
            generation,
            if wake_promoted { params_after } else { params_before },
            if wake_promoted { n_layers_after } else { n_layers_before },
            delta_val_loss,
            width_survival,
            depth_survived,
            cfg,
            &mut transition_state,
        );

        if wake_promoted {
            let updated_ckpt_cfg = CheckpointConfig {
                model: eval_after_model.config().clone(),
                tokenizer: master_cfg.tokenizer.clone(),
            };
            save_checkpoint_atomic(&cfg.ckpt_dir, &eval_after_model, &updated_ckpt_cfg)?;
            let tokens_delta = (steps_executed_in_gen as u64)
                .saturating_mul((cfg.batch_size * cfg.grad_accum * cfg.seq_len) as u64);
            let next_best = match master_trainer_state.best_val_loss {
                Some(prev) => Some(prev.min(val_loss_after)),
                None => Some(val_loss_after),
            };
            save_trainer_state_atomic(
                &cfg.ckpt_dir,
                &TrainerState {
                    completed_steps: master_trainer_state.completed_steps + steps_executed_in_gen,
                    best_val_loss: next_best,
                    tokens_seen: master_trainer_state.tokens_seen.saturating_add(tokens_delta),
                },
            )?;
            if let Some(snnp_out) = cfg.export_packed.as_deref() {
                export_packed_atomic(&eval_after_model, snnp_out)?;
                exported_snnp_path = Some(snnp_out.to_path_buf());
            }
            generations_promoted += 1;
            last_val_loss = val_loss_after;
            last_params = params_after;
            last_n_layers = n_layers_after;
            last_d_ffn = d_ffn_after.clone();
        }

        // Remove isolated shadow workspace now that generation finished
        shadow.cleanup()?;

        let rec = GenerationRecord {
            generation,
            action: current_action,
            d_ffn_per_layer_before: d_ffn_before,
            d_ffn_per_layer_after: if wake_promoted {
                d_ffn_after
            } else {
                last_d_ffn.clone()
            },
            n_layers_before,
            n_layers_after: if wake_promoted {
                n_layers_after
            } else {
                last_n_layers
            },
            params_before,
            params_after: if wake_promoted {
                params_after
            } else {
                last_params
            },
            val_loss_before,
            val_loss_after,
            delta_val_loss,
            width_survival,
            depth_contribution,
            fire_rate: fire_after,
            w_zero: w_zero_after,
            eff_ops: eff_ops_after,
            nightmare: None,
            wake_promoted,
            next_action,
            dream_verified_traces: dream_verified_count,
            purity_eval_contaminated_dropped: gen_purity_stats.eval_contaminated_dropped,
            purity_unverified_l1_dropped: gen_purity_stats.unverified_l1_dropped,
            purity_external_teacher_dropped: gen_purity_stats.external_teacher_dropped,
        };
        append_sleep_history(&cfg.ckpt_dir, &rec)?;
        generations.push(rec);

        if next_action == SleepAction::Stop {
            stop_reason = reason_str;
            current_action = SleepAction::Stop;
            break;
        }
        current_action = next_action;
    }

    if stop_reason.is_empty() {
        stop_reason = format!("completed max_generations ({})", cfg.max_generations);
    }

    Ok(SleepCycleReport {
        generations,
        final_action: current_action,
        stop_reason,
        initial_params,
        final_params: last_params,
        final_n_layers: last_n_layers,
        final_d_ffn_per_layer: last_d_ffn,
        initial_val_loss,
        final_val_loss: last_val_loss,
        nightmares_aborted,
        generations_promoted,
        history_path,
        exported_snnp_path,
        total_eval_contaminated_dropped: total_purity_stats.eval_contaminated_dropped,
        total_unverified_l1_dropped: total_purity_stats.unverified_l1_dropped,
        total_external_teacher_dropped: total_purity_stats.external_teacher_dropped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    use snn_core::LifConfig;
    use snn_model::{PackedSpikingRwkv, SpikingRwkvConfig};

    static SLEEP_TEST_COUNTER: AtomicU64 = AtomicU64::new(0);
    // Burn's NdArray CPU backend uses a process-global RNG seed; serialize E2E sleep tests
    // so concurrent test threads cannot race on `device.seed(...)`.
    static SLEEP_E2E_SEED_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn temp_sleep_dir(prefix: &str) -> PathBuf {
        let id = SLEEP_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "snn_sleep_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp sleep dir");
        dir
    }

    fn base_test_sleep_cfg(ckpt_dir: PathBuf) -> SleepCycleConfig {
        SleepCycleConfig {
            ckpt_dir,
            max_params: 2_000_000,
            max_layers: 4,
            max_generations: 3,
            min_survival: 0.60,
            width_grow_ratio: 0.25,
            dream_rollouts: 0,
            dream_temperature: 1.0,
            dream_max_tokens: 12,
            dream_base_mix_ratio: 0.50,
            rem_steps: 4,
            nrem_cooldown_steps: 2,
            readapt_steps: 1,
            cold_start_lr_boost: 1.75,
            cold_start_warmup_steps: 2,
            eps_val: 1e-4,
            max_consecutive_width_grows: 1,
            theta_layer: 0.05,
            layer_min_fire_rate: 0.01,
            prune_min_importance: 1e-3,
            nightmare_val_spike_ratio: 0.20,
            nightmare_fire_min: 0.005,
            nightmare_fire_max: 0.60,
            nightmare_w_zero_min: 0.05,
            nightmare_w_zero_max: 0.90,
            wake_val_tolerance: 0.15,
            wake_max_eff_ops: 0.50,
            profile_batches: 2,
            batch_size: 2,
            seq_len: 16,
            grad_accum: 1,
            lr: 5e-3,
            min_lr_ratio: 0.1,
            weight_decay: 0.01,
            grad_clip: 1.0,
            eval_batches: 2,
            seed: 42,
            train_fast: false,
            optim_8bit: false,
            ce_chunk_tokens: 64,
            export_packed: None,
            aux_jsonl: None,
            eval_blocklist_path: None,
        }
    }

    fn build_repeating_corpus() -> String {
        let mut s = String::new();
        for i in 0..120 {
            let _ = writeln!(
                s,
                "The spiking rwkv ternary neuron fires cleanly at step {} with 2 + 3 = 5.",
                i % 7
            );
        }
        s
    }

    #[test]
    fn cli_sleep_flags_parse_with_defaults_and_overrides() {
        use clap::Parser;

        let default_args = CliArgs::try_parse_from(["snn-cli", "--sleep-cycle"])
            .expect("parse default --sleep-cycle");
        assert!(default_args.sleep_cycle);
        assert_eq!(default_args.sleep_max_params, 80_000_000);
        assert_eq!(default_args.sleep_max_layers, 24);
        assert_eq!(default_args.sleep_max_generations, 5);
        assert!((default_args.sleep_min_survival - 0.60).abs() < 1e-6);
        assert!((default_args.sleep_width_grow_ratio - 0.20).abs() < 1e-6);
        assert_eq!(default_args.sleep_dream_rollouts, 0);

        let custom_args = CliArgs::try_parse_from([
            "snn-cli",
            "--sleep-cycle",
            "--sleep-max-params",
            "50000000",
            "--sleep-max-layers",
            "12",
            "--sleep-max-generations",
            "3",
            "--sleep-min-survival",
            "0.55",
            "--sleep-width-grow-ratio",
            "0.25",
            "--sleep-dream-rollouts",
            "8",
            "--sleep-rem-steps",
            "100",
            "--sleep-nrem-steps",
            "25",
        ])
        .expect("parse custom --sleep-* flags");
        let cfg = SleepCycleConfig::from_cli(&custom_args).expect("build SleepCycleConfig");
        assert_eq!(cfg.max_params, 50_000_000);
        assert_eq!(cfg.max_layers, 12);
        assert_eq!(cfg.max_generations, 3);
        assert!((cfg.min_survival - 0.55).abs() < 1e-6);
        assert!((cfg.width_grow_ratio - 0.25).abs() < 1e-6);
        assert_eq!(cfg.dream_rollouts, 8);
        assert_eq!(cfg.rem_steps, 100);
        assert_eq!(cfg.nrem_cooldown_steps, 25);
        assert_eq!(cfg.resolved_readapt_steps(), 10);
    }

    #[test]
    fn transition_state_machine_covers_width_depth_and_stop() {
        let mut cfg = base_test_sleep_cfg(PathBuf::from("unused"));
        cfg.max_generations = 10;
        cfg.max_consecutive_width_grows = 2;
        cfg.max_layers = 4;
        cfg.max_params = 10_000_000;
        let mut st = TransitionState::default();

        // Gen 1: GrowWidth succeeds & improves -> continue GrowWidth (consec 1 < 2)
        let (a1, _) = decide_next_action(
            SleepAction::GrowWidth,
            1,
            100_000,
            2,
            -0.05,
            Some(0.75),
            false,
            &cfg,
            &mut st,
        );
        assert_eq!(a1, SleepAction::GrowWidth);
        assert_eq!(st.consecutive_width_grows, 1);
        assert!(!st.width_saturated);

        // Gen 2: GrowWidth hits K_max (2) -> transition to GrowDepth
        let (a2, _) = decide_next_action(
            SleepAction::GrowWidth,
            2,
            120_000,
            2,
            -0.03,
            Some(0.80),
            false,
            &cfg,
            &mut st,
        );
        assert_eq!(a2, SleepAction::GrowDepth);

        // Gen 3: GrowDepth succeeds & improves -> resets counters & resumes GrowWidth
        let (a3, _) = decide_next_action(
            SleepAction::GrowDepth,
            3,
            180_000,
            3,
            -0.02,
            None,
            true,
            &cfg,
            &mut st,
        );
        assert_eq!(a3, SleepAction::GrowWidth);
        assert_eq!(st.consecutive_width_grows, 0);
        assert!(!st.width_saturated);

        // Gen 4: GrowWidth low survival -> marks width_saturated and tries GrowDepth
        let (a4, _) = decide_next_action(
            SleepAction::GrowWidth,
            4,
            200_000,
            3,
            -0.01,
            Some(0.25),
            false,
            &cfg,
            &mut st,
        );
        assert_eq!(a4, SleepAction::GrowDepth);
        assert!(st.width_saturated);

        // Gen 5: GrowDepth fails while width_saturated -> Auto Stop!
        let (a5, _) = decide_next_action(
            SleepAction::GrowDepth,
            5,
            250_000,
            4,
            0.005,
            None,
            false,
            &cfg,
            &mut st,
        );
        assert_eq!(a5, SleepAction::Stop);

        // Hard limit: max_params immediately forces Stop
        let (a_lim, _) = decide_next_action(
            SleepAction::GrowWidth,
            1,
            cfg.max_params,
            2,
            -0.5,
            Some(1.0),
            false,
            &cfg,
            &mut TransitionState::default(),
        );
        assert_eq!(a_lim, SleepAction::Stop);
    }

    #[test]
    fn nightmare_detector_flags_nan_val_spike_fire_and_w_zero() {
        let mut cfg = base_test_sleep_cfg(PathBuf::from("unused"));
        cfg.nightmare_val_spike_ratio = 0.20;
        cfg.nightmare_fire_min = 0.01;
        cfg.nightmare_fire_max = 0.35;
        cfg.nightmare_w_zero_min = 0.10;
        cfg.nightmare_w_zero_max = 0.80;

        let mut det = NightmareDetector::new(2.0, &cfg, true);
        assert!(det.check_step("REM", 1, 1.9, 0.12, 0.35).is_none());
        assert!(matches!(
            det.check_step("REM", 2, f32::NAN, 0.12, 0.35),
            Some(NightmareReason::NonFiniteLoss { .. })
        ));
        assert!(matches!(
            det.check_step("REM", 3, 1.9, 0.002, 0.35),
            Some(NightmareReason::FireRateOutOfBounds { .. })
        ));
        assert!(matches!(
            det.check_step("REM", 4, 1.9, 0.45, 0.35),
            Some(NightmareReason::FireRateOutOfBounds { .. })
        ));
        assert!(matches!(
            det.check_step("REM", 5, 1.9, 0.12, 0.05),
            Some(NightmareReason::WZeroOutOfBounds { .. })
        ));
        assert!(matches!(
            det.check_step("REM", 6, 1.9, 0.12, 0.90),
            Some(NightmareReason::WZeroOutOfBounds { .. })
        ));
        assert!(matches!(
            det.check_val("NREM", 10, 2.50, 0.12, 0.35),
            Some(NightmareReason::ValLossSpike { .. })
        ));
    }

    #[test]
    fn dream_verifier_and_obs_loss_masking_are_strict() {
        assert_eq!(eval_simple_calc_prompt("7 * 6 ="), Some(42));
        assert!(verify_dream_rollout("2 + 3 =", "5").is_some());
        assert!(verify_dream_rollout("2 + 3 =", "99").is_none());
        assert!(verify_dream_rollout("hello", "aaaaaaaaaaaa").is_none());

        let tok = TextTokenizer::byte();
        let trace =
            format_and_tokenize_dream_trace("2 + 3 =", "2+3 is 5", "calc_ok: 2 + 3 = 5", "5", &tok)
                .expect("format dream trace");
        assert_eq!(trace.tokens.len(), trace.token_mask.len());

        // Verify every byte inside `<|obs|>...</|obs|>` has strictly `loss_mask == 0.0`
        let full_text = tok.decode(&trace.tokens);
        let obs_start = full_text.find(OBS_OPEN_TAG).expect("obs open tag");
        let obs_end = full_text.find(OBS_CLOSE_TAG).expect("obs close tag") + OBS_CLOSE_TAG.len();
        for (idx, &m) in trace.token_mask[obs_start..obs_end].iter().enumerate() {
            assert_eq!(
                m, 0.0,
                "byte offset {idx} inside <|obs|>...</|obs|> must have loss_mask == 0.0"
            );
        }
        // Verify reasoning & answer tokens outside <|obs|> have `loss_mask == 1.0`
        assert!(trace.token_mask.contains(&1.0));
    }

    #[test]
    fn sleep_e2e_three_generation_autonomous_cycle_grow_prune_depth_stop_and_snnp() {
        let _seed_guard = SLEEP_E2E_SEED_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = temp_sleep_dir("e2e_3gen");
        let snnp_path = dir.join("grown_final.snnp");
        let (eval_dev, backend) = crate::select_inference_device();
        eval_dev.seed(1234);

        let tokenizer = TextTokenizer::byte();
        let corpus = build_repeating_corpus();
        let lm_ds = TokenDataset::from_text(&corpus, &tokenizer, 0.2).expect("dataset");
        let dataset = TrainingDataset::Lm(lm_ds);

        // Tiny seed model: d_model=64, n_layers=2, d_ffn=128 (ffn_mult=2), byte vocab=256
        let seed_cfg = SpikingRwkvConfig::new(256, 64, 2)
            .with_ffn_mult(2)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true)
            .with_anchored_decay(true);
        let seed_model = seed_cfg.init(&eval_dev);
        let ckpt_cfg = CheckpointConfig {
            model: seed_cfg,
            tokenizer: tokenizer.metadata(),
        };
        save_checkpoint_atomic(&dir, &seed_model, &ckpt_cfg).expect("save seed");

        let mut cfg = base_test_sleep_cfg(dir.clone());
        cfg.max_generations = 3;
        cfg.max_layers = 4;
        cfg.max_consecutive_width_grows = 1; // Gen 1 GrowWidth -> Gen 2 GrowDepth -> Gen 3 GrowWidth/Stop
        cfg.width_grow_ratio = 0.50; // 128 -> +64 = 192 before NREM 32ch physical pruning
        cfg.prune_min_importance = 0.05; // Physically prunes dead/low-importance 32ch blocks while active channels survive
        cfg.cold_start_lr_boost = 2.0; // Full 2.0x cold-start boost so active new channels cross ternary threshold
        cfg.cold_start_warmup_steps = 2;
        cfg.lr = 1.5e-2;
        cfg.dream_rollouts = 2; // Exercise O(1) PackedRwkvState fork dream rollout path
        cfg.rem_steps = 10;
        cfg.nrem_cooldown_steps = 3;
        cfg.readapt_steps = 2;
        cfg.export_packed = Some(snnp_path.clone());

        let report = run_sleep_cycle_inner(
            &cfg,
            &dataset,
            &tokenizer,
            None,
            &eval_dev,
            backend,
            NightmareFaultInjection::None,
        )
        .expect("3-generation autonomous sleep cycle should succeed");

        println!("{}", report.format_generation_table());

        assert_eq!(report.nightmares_aborted, 0, "no nightmares expected");
        assert!(
            !report.generations.is_empty() && report.generations.len() <= 3,
            "expected 1..=3 generations, got {}",
            report.generations.len()
        );
        assert_eq!(report.generations[0].action, SleepAction::GrowWidth);
        assert!(
            report
                .generations
                .iter()
                .any(|g| g.action == SleepAction::GrowDepth),
            "autonomous cycle must transition from GrowWidth to GrowDepth: {:?}",
            report.generations
        );
        assert_eq!(report.final_action, SleepAction::Stop);

        // Verify sleep_history.jsonl is valid JSONL with matching records
        let history_raw = fs::read_to_string(&report.history_path).expect("read sleep_history.jsonl");
        let parsed_lines: Vec<GenerationRecord> = history_raw
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("valid GenerationRecord JSON"))
            .collect();
        assert_eq!(parsed_lines.len(), report.generations.len());
        assert_eq!(parsed_lines[0].action, SleepAction::GrowWidth);

        // Verify no leftover shadow directories exist
        for g in 1..=3 {
            assert!(
                !dir.join(format!("_sleep_shadow_gen{g}")).exists(),
                "shadow dir gen {g} must be cleaned up"
            );
        }

        // Verify final exported .snnp loads cleanly and executes forward_step_packed
        assert!(
            snnp_path.exists(),
            "final .snnp checkpoint must be exported when generations are promoted"
        );
        let packed = PackedSpikingRwkv::load_packed(&snnp_path).expect("load exported .snnp");
        let mut st = packed.init_packed_state();
        let (logits, fire) = packed.forward_step_packed(b'T' as usize, &mut st);
        assert_eq!(logits.len(), 256);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert!(fire.is_finite());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sleep_e2e_nightmare_rollback_preserves_master_checkpoint_bit_for_bit() {
        let _seed_guard = SLEEP_E2E_SEED_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (label, fault) in [
            ("nan_loss", NightmareFaultInjection::InjectNaNStepLoss),
            (
                "val_spike_gt_20pct",
                NightmareFaultInjection::InjectValLossSpike { extra_loss: 3.0 },
            ),
        ] {
            let dir = temp_sleep_dir(&format!("nightmare_{label}"));
            let (eval_dev, backend) = crate::select_inference_device();
            eval_dev.seed(777);

            let tokenizer = TextTokenizer::byte();
            let corpus = build_repeating_corpus();
            let lm_ds = TokenDataset::from_text(&corpus, &tokenizer, 0.2).expect("dataset");
            let dataset = TrainingDataset::Lm(lm_ds);

            let seed_cfg = SpikingRwkvConfig::new(256, 64, 2)
                .with_ffn_mult(2)
                .with_lif(LifConfig::default().with_max_spike_level(2))
                .with_bitlinear_all(true)
                .with_tie_embeddings(true)
                .with_anchored_decay(true);
            let seed_model = seed_cfg.init(&eval_dev);
            let ckpt_cfg = CheckpointConfig {
                model: seed_cfg,
                tokenizer: tokenizer.metadata(),
            };
            save_checkpoint_atomic(&dir, &seed_model, &ckpt_cfg).expect("save seed");

            // Snapshot exact master checkpoint bytes BEFORE running sleep cycle
            let weights_before =
                fs::read(dir.join(WEIGHTS_FILENAME)).expect("read master latest.safetensors");
            let config_before =
                fs::read(dir.join(CONFIG_FILENAME)).expect("read master config.json");

            let mut cfg = base_test_sleep_cfg(dir.clone());
            cfg.max_generations = 3;
            cfg.rem_steps = 3;
            cfg.nrem_cooldown_steps = 1;

            let report = run_sleep_cycle_inner(
                &cfg,
                &dataset,
                &tokenizer,
                None,
                &eval_dev,
                backend,
                fault,
            )
            .expect("nightmare rollback should return clean SleepCycleReport");

            assert_eq!(
                report.nightmares_aborted, 1,
                "[{label}] expected 1 aborted nightmare"
            );
            assert_eq!(
                report.generations_promoted, 0,
                "[{label}] nightmare must NEVER promote to master"
            );
            assert_eq!(report.final_action, SleepAction::Stop);
            assert!(
                report.stop_reason.contains("ABORT_NIGHTMARE"),
                "[{label}] stop_reason must mention ABORT_NIGHTMARE, got {}",
                report.stop_reason
            );
            assert!(!report.generations[0].wake_promoted);
            assert!(report.generations[0].nightmare.is_some());

            // Verify shadow workspace was deleted
            assert!(
                !dir.join("_sleep_shadow_gen1").exists(),
                "[{label}] shadow directory must be removed on ABORT_NIGHTMARE"
            );

            // Verify sleep_history.jsonl logged the nightmare
            let history_raw =
                fs::read_to_string(&report.history_path).expect("read sleep_history.jsonl");
            let records: Vec<GenerationRecord> = history_raw
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| serde_json::from_str(l).expect("valid JSONL record"))
                .collect();
            assert_eq!(records.len(), 1);
            assert!(records[0].nightmare.is_some());
            assert!(!records[0].wake_promoted);

            // CRITICAL: Master `latest.safetensors` & `config.json` MUST be 100% bit-for-bit identical!
            let weights_after =
                fs::read(dir.join(WEIGHTS_FILENAME)).expect("read master latest.safetensors after");
            let config_after =
                fs::read(dir.join(CONFIG_FILENAME)).expect("read master config.json after");
            assert_eq!(
                weights_before, weights_after,
                "[{label}] master latest.safetensors MUST be 100% bit-for-bit identical after ABORT_NIGHTMARE"
            );
            assert_eq!(
                config_before, config_after,
                "[{label}] master config.json MUST be 100% bit-for-bit identical after ABORT_NIGHTMARE"
            );

            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn disjoint_validation_partitions_have_zero_overlapping_token_indices() {
        // 1. Undersized buffers MUST return explicit errors rather than silently overlapping.
        assert!(
            split_validation_disjoint_ranges(0, 16).is_err(),
            "empty val buffer must fail"
        );
        assert!(
            split_validation_disjoint_ranges(33, 16).is_err(),
            "33 tokens < 2 * (16 + 1) = 34 must fail"
        );
        assert!(
            split_validation_disjoint_ranges(64, 0).is_err(),
            "seq_len == 0 must fail"
        );
        assert!(
            split_sft_validation_disjoint_ranges(0).is_err()
                && split_sft_validation_disjoint_ranges(1).is_err(),
            "SFT val split with < 2 samples must fail"
        );
        let sft_min = split_sft_validation_disjoint_ranges(2).expect("2 SFT val samples ok");
        assert_eq!(
            (sft_min.calibration_start, sft_min.calibration_end),
            (0, 1)
        );
        assert_eq!((sft_min.holdout_start, sft_min.holdout_end), (1, 2));

        // 2. Across minimal, odd, medium, and large buffer sizes + multiple generations & seeds,
        //    the union of touched token indices `[start .. start + seq_len + 1)` for Calibration
        //    and Holdout Wake Gate MUST have an empty intersection (0 overlapping indices).
        let cases = [
            (10usize, 4usize),    // exact minimum: 2 * (4 + 1) = 10
            (34, 16),             // exact minimum: 2 * (16 + 1) = 34
            (35, 16),             // odd minimum + 1
            (128, 16),            // small test dataset
            (513, 32),            // odd medium dataset
            (1728, 16),           // E2E repeating corpus val size
            (10_000, 64),         // large dataset
        ];

        for (total_val_tokens, seq_len) in cases {
            let ranges = split_validation_disjoint_ranges(total_val_tokens, seq_len)
                .expect("disjoint validation ranges");
            assert_eq!(ranges.calibration_start, 0);
            assert_eq!(ranges.calibration_end, ranges.holdout_start);
            assert_eq!(ranges.holdout_end, total_val_tokens);

            for base_seed in [42u64, 1337, 99_999] {
                let wake_seed = derive_wake_holdout_seed(base_seed);
                let wake_offsets = sample_disjoint_validation_start_offsets(
                    total_val_tokens,
                    seq_len,
                    ValidationPartition::HoldoutWakeGate,
                    64,
                    wake_seed,
                )
                .expect("sample holdout offsets");
                let mut wake_indices: HashSet<usize> = HashSet::new();
                for &s in &wake_offsets {
                    assert!(s >= ranges.holdout_start);
                    assert!(s + seq_len < ranges.holdout_end);
                    for idx in s..(s + seq_len + 1) {
                        wake_indices.insert(idx);
                    }
                }
                assert!(!wake_indices.is_empty());

                for generation in 1..=8 {
                    let cal_seed = derive_calibration_seed(base_seed, generation);
                    assert_ne!(
                        cal_seed, wake_seed,
                        "cal_seed and wake_seed must be domain-separated"
                    );
                    let cal_offsets = sample_disjoint_validation_start_offsets(
                        total_val_tokens,
                        seq_len,
                        ValidationPartition::Calibration,
                        64,
                        cal_seed,
                    )
                    .expect("sample calibration offsets");
                    let mut cal_indices: HashSet<usize> = HashSet::new();
                    for &s in &cal_offsets {
                        assert!(s >= ranges.calibration_start);
                        assert!(s + seq_len < ranges.calibration_end);
                        for idx in s..(s + seq_len + 1) {
                            cal_indices.insert(idx);
                        }
                    }
                    assert!(!cal_indices.is_empty());
                    let overlap = cal_indices.intersection(&wake_indices).count();
                    assert_eq!(
                        overlap, 0,
                        "token-index overlap must be strictly 0 (total={total_val_tokens}, seq_len={seq_len}, seed={base_seed}, gen={generation})"
                    );
                }
            }
        }

        // 3. End-to-end tensor check: tag val first half with token IDs in [10..50)
        //    and val second half with token IDs in [150..190), proving `collect_calibration_token_batches`
        //    NEVER reads any token from the Holdout Wake Gate half.
        let mut all_tokens: Vec<u32> = vec![1; 400]; // 80% train
        for i in 0..50u32 {
            all_tokens.push(10 + (i % 40)); // val first half [0..50): values in [10..50)
        }
        for i in 0..50u32 {
            all_tokens.push(150 + (i % 40)); // val second half [50..100): values in [150..190)
        }
        let lm_ds = TokenDataset::from_tokens(all_tokens, 256, 0.2).expect("synthetic dataset");
        assert_eq!(lm_ds.val_len(), 100);
        let ds = TrainingDataset::Lm(lm_ds);
        let (eval_dev, _) = crate::select_inference_device();

        let cal_batches = collect_calibration_token_batches(
            &ds,
            4,
            16,
            8,
            derive_calibration_seed(42, 1),
            &eval_dev,
        )
        .expect("collect calibration batches");
        assert_eq!(cal_batches.len(), 8);
        for batch in &cal_batches {
            let vals: Vec<i64> = batch
                .to_data()
                .convert::<i64>()
                .try_to_vec::<i64>()
                .expect("calibration batch i64");
            assert!(
                vals.iter().all(|&tok| (10..50).contains(&tok)),
                "calibration batch leaked token outside first half: {vals:?}"
            );
        }
    }

    #[test]
    fn pure_blood_sleep_guard_blocks_eval80_unverified_l1_and_external_teacher_while_passing_verified_traces()
    {
        // 1. Verify Pure-Blood Sleep invariant rejects any external HTTP / LLM teacher endpoint.
        let cfg = base_test_sleep_cfg(PathBuf::from("unused"));
        const { assert!(!SLEEP_ALLOW_EXTERNAL_TEACHER); }
        assert!(verify_pure_sleep_invariants(&cfg, None).is_ok());
        assert!(
            verify_pure_sleep_invariants(&cfg, Some("https://api.openai.com/v1/chat/completions"))
                .is_err(),
            "external HTTP teacher endpoint MUST be forbidden in nighttime Sleep"
        );
        assert!(
            verify_pure_sleep_invariants(&cfg, Some("claude-sonnet-teacher")).is_err(),
            "external LLM teacher MUST be forbidden in nighttime Sleep"
        );

        // 2. Build guard from representative eval_80 entries (and also verify real eval/eval_80.jsonl if present).
        let eval80_sample_jsonl = concat!(
            r#"{"id":"rust_01","expected_signature":"pub fn sum_even(nums: &[i64]) -> i64","prompt":"次のRust関数を実装してください。\nシグネチャ: `pub fn sum_even(nums: &[i64]) -> i64`\n仕様: スライス `nums` に含まれる偶数の合計を返します。","reference_solution":"pub fn sum_even(nums: &[i64]) -> i64 {\n    nums.iter().copied().filter(|x| x % 2 == 0).sum()\n}"}"#,
            "\n",
            r#"{"id":"math_01","prompt":"りんご1個120円を4個、みかん1個80円を6個買い、1000円札を1枚出しました。おつりは何円ですか？","reference_solution":"最終回答: 40"}"#,
            "\n"
        );
        let guard = DreamReplayPurityGuard::from_jsonl_str(eval80_sample_jsonl)
            .expect("parse eval_80 sample blocklist");
        assert_eq!(guard.blocked_id_count(), 2);
        assert!(guard.blocked_hash_count() >= 3);

        // Also confirm auto-discovery loads the real `eval/eval_80.jsonl` (80 benchmark problems) when available.
        let real_eval80_candidates = [
            PathBuf::from(DEFAULT_EVAL_BLOCKLIST_PATH),
            PathBuf::from("../../eval/eval_80.jsonl"),
        ];
        if let Some(real_path) = real_eval80_candidates.iter().find(|p| p.exists()) {
            let real_guard =
                DreamReplayPurityGuard::from_jsonl_file(real_path).expect("load real eval_80.jsonl");
            assert_eq!(
                real_guard.blocked_id_count(),
                80,
                "real eval_80.jsonl must register all 80 problem IDs"
            );
            let rust01_id_cand = SleepReplayCandidate {
                id: Some("rust_01".to_string()),
                user: Some("unrelated text".to_string()),
                assistant: Some("ok".to_string()),
                ..Default::default()
            };
            assert!(matches!(
                real_guard.check_candidate(&rust01_id_cand),
                Err(PurityRejection::EvalContaminatedId(_))
            ));
        }

        // 3. Batch filter a mixed JSONL stream containing:
        //    - 3 eval_80 contaminated items (by ID, by normalized text hash with different whitespace, and by embedded signature)
        //    - 4 unverified L1 memory entries (`auto_salience`, `tier: "L1"`, `promoted: false`, `status: "unverified"`)
        //    - 1 forbidden external teacher item (`teacher_model`)
        //    - 3 pure verified deterministic traces (`calc`, `rustc` / L2 verified, clean verified SFT)
        let mixed_replay_jsonl = [
            // Eval contaminated #1: matches eval_80 by problem ID (`rust_01`)
            r#"{"id":"rust_01","user":"Write a helper function","assistant":"fn helper() {}"}"#,
            // Eval contaminated #2: NO id, matches `math_01` prompt by normalized text hash (extra spaces + newlines)
            r#"{"user":"  りんご1個120円を4個、みかん1個80円を6個買い、1000円札を1枚出しました。\n\t おつりは何円ですか？  ","assistant":"40"}"#,
            // Eval contaminated #3: embeds `expected_signature` of `rust_01` inside a wrapper prompt
            r#"{"user":"Please implement pub fn sum_even(nums: &[i64]) -> i64 in Rust","assistant":"done"}"#,
            // Unverified L1 #1: `source == "auto_salience"`
            r#"{"user":"remember key","assistant":"val","source":"auto_salience","tier":"L1","verified":false}"#,
            // Unverified L1 #2: `tier == "L1"`
            r#"{"user":"scratchpad note","assistant":"temp","tier":"L1"}"#,
            // Unverified L1 #3: `promoted == false`
            r#"{"user":"candidate fact","assistant":"unpromoted","promoted":false}"#,
            // Unverified L1 #4: `status == "unverified"`
            r#"{"user":"draft note","assistant":"pending check","status":"unverified"}"#,
            // External teacher #1: forbidden LLM teacher tag
            r#"{"user":"explain lifetimes","assistant":"lifetimes track borrows","teacher_model":"external-frontier-llm"}"#,
            // PURE #1: verified deterministic calc trace (L2 promoted)
            r#"{"user":"19 + 23 =","assistant":"42","source":"verified_tool","tier":"L2","verified":true,"promoted":true,"verifier":"calc"}"#,
            // PURE #2: verified deterministic rustc trace
            r#"{"user":"Write a Rust helper fn add_one(x: i32) -> i32","assistant":"pub fn add_one(x: i32) -> i32 { x + 1 }","source":"rust_check","tier":"L2","verified":true,"promoted":true,"verifier":"rustc"}"#,
            // PURE #3: clean verified trace without contamination
            r#"{"user":"Compute 8 * 9 =","assistant":"72","verifier":"exact_rule"}"#,
        ]
        .join("\n");

        let (clean_jsonl, stats) = guard
            .filter_jsonl_str(&mixed_replay_jsonl)
            .expect("filter mixed Sleep replay JSONL");

        assert_eq!(
            stats.eval_contaminated_dropped, 3,
            "must drop all 3 eval_80 contaminated entries (by ID, normalized hash, and signature)"
        );
        assert_eq!(
            stats.unverified_l1_dropped, 4,
            "must drop all 4 unverified L1 / auto_salience / unpromoted entries"
        );
        assert_eq!(
            stats.external_teacher_dropped, 1,
            "must drop external teacher entry"
        );
        assert_eq!(
            stats.accepted, 3,
            "must pass all 3 pure verified deterministic traces"
        );
        let kept_lines: Vec<&str> = clean_jsonl.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(kept_lines.len(), 3);
        assert!(clean_jsonl.contains("19 + 23 ="));
        assert!(clean_jsonl.contains("fn add_one"));
        assert!(clean_jsonl.contains("Compute 8 * 9 ="));
        assert!(!clean_jsonl.contains("auto_salience"));
        assert!(!clean_jsonl.contains("rust_01"));
        assert!(!clean_jsonl.contains("りんご1個120円"));

        // 4. Verify `GenerationRecord` serde backward compatibility (legacy JSON without `purity_*` fields).
        let legacy_json = r#"{
            "generation": 1,
            "action": "GrowWidth",
            "d_ffn_per_layer_before": [128, 128],
            "d_ffn_per_layer_after": [160, 160],
            "n_layers_before": 2,
            "n_layers_after": 2,
            "params_before": 100000,
            "params_after": 110000,
            "val_loss_before": 2.5,
            "val_loss_after": 2.4,
            "delta_val_loss": -0.1,
            "width_survival": 0.75,
            "depth_contribution": null,
            "fire_rate": 0.12,
            "w_zero": 0.35,
            "eff_ops": 0.15,
            "nightmare": null,
            "wake_promoted": true,
            "next_action": "GrowDepth"
        }"#;
        let parsed: GenerationRecord =
            serde_json::from_str(legacy_json).expect("legacy GenerationRecord must deserialize");
        assert_eq!(parsed.dream_verified_traces, 0);
        assert_eq!(parsed.purity_eval_contaminated_dropped, 0);
        assert_eq!(parsed.purity_unverified_l1_dropped, 0);
        assert_eq!(parsed.purity_external_teacher_dropped, 0);
    }
}
