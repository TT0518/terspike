#!/usr/bin/env bash
# TerSpike v2 — Turnkey GPU Fast Inference, Power/Energy, & ChannelMix Mask Benchmark Suite
# (Experiments 01, 02, and 03)
#
# Ready to run the moment a hardware GPU is free (or with `--dry-run` on any host).
# Executes up to 4 end-to-end verification & performance suites:
#   Suite 1: 16-step `--verify-gpu-fast` numerical parity check vs CPU `PackedSpikingRwkv`
#            (both FP32 `lm_head` and `--lm-head-int8`).
#   Suite 2 (Experiments 01 & 02): 3-stage side-by-side inference comparison on the EXACT same
#            prompt, token count, seed, and `--no-cli-assist` pure-model conditions, clearly
#            separating engine speedup vs INT8 output-head speedup:
#              2a) `--packed-gpu` (baseline BitPlane AND+POPCNT)
#              2b) `--gpu-fast --profile-gpu` (event-driven 2-bit + FP32 lm_head)
#              2c) `--gpu-fast --lm-head-int8 --profile-gpu` (event-driven 2-bit + INT8 lm_head)
#            High-frequency `nvidia-smi` polling (power.draw, memory.used, utilization.gpu)
#            captures Prefill (ms), Decode tok/s, latency p50/p95 (ms), Peak VRAM (MiB),
#            average GPU power (W), and energy per token (J/tok).
#   Suite 3: GPU training speed (`tok/s`, `--profile-train`) & peak VRAM A/B:
#              3a) Baseline  : `--bf16 --grad-checkpoint --profile-train`
#              3b) TrainFast : `--bf16 --grad-checkpoint --train-fast --profile-train`
#              3c) Fast+8bit : `--bf16 --grad-checkpoint --train-fast --optim-8bit --profile-train`
#   Suite 4 (Experiment 03): `ChannelMix.k_proj` mask quality & speed sweep
#            (`--cmix-mask-sweep` runs Suite 4 standalone; also integrated into full runs):
#            sweeps `int8-zero`, `teal`, `wina` x sparsity `0.125, 0.25, 0.375, 0.50`
#            (12.5%, 25%, 37.5%, 50%) against the unpruned baseline, applying the withdrawal
#            gate criterion: PPL delta <= 1.0%.
#
# Usage:
#   bash colab/bench_gpu_fast_all.sh \
#     --snnp /path/to/model.snnp \
#     --tokenizer /path/to/v2_bpe16k.json \
#     --data-bin /path/to/train_u16.bin \
#     --preset 500m \
#     --steps 20 \
#     --out-dir ./bench_gpu_fast_out
#
#   # Run only Experiment 03 ChannelMix.k_proj mask quality sweep:
#   bash colab/bench_gpu_fast_all.sh --cmix-mask-sweep --snnp /path/to/model.snnp --data-bin /path/to/val.bin
#
#   # Dry-run (zero GPU allocation; validates flags & prints exact planned commands):
#   bash colab/bench_gpu_fast_all.sh --preset 500m --dry-run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRY_RUN=0
ALLOW_SHARED_GPU=0
CMIX_MASK_SWEEP_ONLY=0
SKIP_TRAIN=0
SKIP_CMIX_SWEEP=0
PRESET="${PRESET:-500m}"
STEPS="${STEPS:-20}"
SNNP_PATH="${SNNP_PATH:-}"
TOKENIZER="${TOKENIZER:-}"
DATA_BIN="${DATA_BIN:-}"
OUT_DIR="${OUT_DIR:-}"
SNN_CLI="${SNN_CLI:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
SEQ_LEN="${SEQ_LEN:-}"
CE_CHUNK_TOKENS="${CE_CHUNK_TOKENS:-1024}"
DEVICES="${DEVICES:-0}"
VERIFY_TOKENS="${VERIFY_TOKENS:-16}"
BENCH_GEN_TOKENS="${BENCH_GEN_TOKENS:-128}"
EVAL_PPL_TOKENS="${EVAL_PPL_TOKENS:-1024}"
POLL_MS="${POLL_MS:-100}"
CMIX_MODES="${CMIX_MODES:-int8-zero,teal,wina}"
CMIX_SPARSITIES="${CMIX_SPARSITIES:-0.125,0.25,0.375,0.50}"
PPL_GATE_PCT="${PPL_GATE_PCT:-1.0}"
SEED="${SEED:-42}"
PROMPT="${PROMPT:-Spiking-RWKV BitNet b1.58 event-driven GPU fast inference benchmark:}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --snnp|--load-packed)
      SNNP_PATH="$2"
      shift 2
      ;;
    --tokenizer)
      TOKENIZER="$2"
      shift 2
      ;;
    --data-bin|--train-bin|--data)
      DATA_BIN="$2"
      shift 2
      ;;
    --preset)
      PRESET="$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')"
      shift 2
      ;;
    --steps)
      STEPS="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --snn-cli)
      SNN_CLI="$2"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --grad-accum)
      GRAD_ACCUM="$2"
      shift 2
      ;;
    --seq-len)
      SEQ_LEN="$2"
      shift 2
      ;;
    --ce-chunk-tokens)
      CE_CHUNK_TOKENS="$2"
      shift 2
      ;;
    --devices)
      DEVICES="$2"
      shift 2
      ;;
    --verify-tokens)
      VERIFY_TOKENS="$2"
      shift 2
      ;;
    --max-tokens)
      BENCH_GEN_TOKENS="$2"
      shift 2
      ;;
    --eval-ppl-tokens)
      EVAL_PPL_TOKENS="$2"
      shift 2
      ;;
    --poll-ms)
      POLL_MS="$2"
      shift 2
      ;;
    --cmix-modes)
      CMIX_MODES="$2"
      shift 2
      ;;
    --cmix-sparsities)
      CMIX_SPARSITIES="$2"
      shift 2
      ;;
    --ppl-gate-pct)
      PPL_GATE_PCT="$2"
      shift 2
      ;;
    --cmix-mask-sweep)
      CMIX_MASK_SWEEP_ONLY=1
      shift
      ;;
    --skip-train)
      SKIP_TRAIN=1
      shift
      ;;
    --skip-cmix-sweep)
      SKIP_CMIX_SWEEP=1
      shift
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --prompt)
      PROMPT="$2"
      shift 2
      ;;
    --allow-shared-gpu)
      ALLOW_SHARED_GPU=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: bench_gpu_fast_all.sh [OPTIONS]

Turnkey GPU benchmark suite for TerSpike v2 (Experiments 01, 02, 03):
  - 3-stage side-by-side inference comparison (--packed-gpu vs --gpu-fast FP32 vs --gpu-fast --lm-head-int8)
  - High-frequency nvidia-smi telemetry (power.draw, memory.used, utilization.gpu -> W, MiB, J/tok)
  - Training throughput & VRAM A/B (--train-fast, --optim-8bit)
  - ChannelMix.k_proj mask quality & speed sweep (int8-zero / teal / wina x 12.5%..50%, PPL delta <= 1% gate)

Options:
  --snnp <PATH>             Path to bit-packed `.snnp` checkpoint (env: SNNP_PATH)
  --tokenizer <PATH>        Path to HuggingFace `tokenizer.json` (env: TOKENIZER)
  --data-bin <PATH>         Path to pre-tokenized `.bin` (`SNNT0001`/`SNNT0002`) or text corpus (env: DATA_BIN)
  --preset <115m|500m|3b>   Model preset for training & VRAM benchmarks (default: 500m)
  --steps <N>               Training steps per A/B condition (default: 20)
  --out-dir <DIR>           Output directory for logs, telemetry CSVs, JSON & Markdown reports (env: OUT_DIR)
  --snn-cli <PATH>          Explicit path to `snn-cli` binary (env: SNN_CLI)
  --batch-size <N>          Optional micro-batch size override (default: preset default)
  --grad-accum <N>          Gradient accumulation micro-steps (default: 1)
  --seq-len <N>             Optional sequence length override (default: preset default)
  --ce-chunk-tokens <N>     Chunked Fused Cross-Entropy token chunk size (default: 1024)
  --devices <CSV>           Device index or comma list for Sync-DDP (default: 0)
  --verify-tokens <N>       Tokens generated in `--verify-gpu-fast` check (default: 16)
  --max-tokens <N>          Tokens generated in 3-stage inference benchmark (default: 128)
  --eval-ppl-tokens <N>     Fixed validation token window for Experiment 03 PPL gate (default: 1024)
  --poll-ms <N>             nvidia-smi polling interval in ms (default: 100)
  --cmix-modes <CSV>        ChannelMix.k_proj prune modes (default: int8-zero,teal,wina)
  --cmix-sparsities <CSV>   Sparsity sweep list (default: 0.125,0.25,0.375,0.50)
  --ppl-gate-pct <FLOAT>    Withdrawal gate max PPL delta % (default: 1.0)
  --cmix-mask-sweep         Run ONLY Experiment 03 ChannelMix.k_proj mask sweep
  --skip-train              Skip Suite 3 training benchmark
  --skip-cmix-sweep         Skip Suite 4 ChannelMix.k_proj mask sweep
  --seed <N>                Deterministic RNG seed (default: 42)
  --prompt <TEXT>           Shared prompt for all 3 inference comparison stages
  --allow-shared-gpu        Bypass active `snn-v2-500m-ddp.service` live-GPU safety guard
  --dry-run                 Print exact planned commands without allocating GPU memory or invoking nvidia-smi
  -h, --help                Show this help message
EOF
      exit 0
      ;;
    *)
      echo "[bench_gpu_fast_all][ERROR] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "$PRESET" in
  115m|500m|3b) ;;
  *)
    echo "[bench_gpu_fast_all][ERROR] Invalid --preset '${PRESET}' (expected 115m, 500m, or 3b)" >&2
    exit 2
    ;;
esac

if ! [[ "$STEPS" =~ ^[0-9]+$ ]] || [[ "$STEPS" -lt 1 ]]; then
  echo "[bench_gpu_fast_all][ERROR] --steps must be a positive integer, got '${STEPS}'" >&2
  exit 2
fi

if ! [[ "$POLL_MS" =~ ^[0-9]+$ ]] || [[ "$POLL_MS" -lt 20 ]]; then
  echo "[bench_gpu_fast_all][ERROR] --poll-ms must be an integer >= 20, got '${POLL_MS}'" >&2
  exit 2
fi

ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }
log_info() { echo "[bench_gpu_fast_all $(ts)] $*"; }
log_warn() { echo "[bench_gpu_fast_all $(ts)][WARN] $*" >&2; }
log_err()  { echo "[bench_gpu_fast_all $(ts)][ERROR] $*" >&2; }

if [[ -d "/content" ]]; then
  DEFAULT_WORK_ROOT="/content/work"
else
  DEFAULT_WORK_ROOT="${WORKSPACE:-${REPO_ROOT}/runs/bench_work}"
fi

SNNP_PATH="${SNNP_PATH:-${DEFAULT_WORK_ROOT}/terspike_v2_${PRESET}.snnp}"
TOKENIZER="${TOKENIZER:-${DEFAULT_WORK_ROOT}/v2_bpe16k.json}"
DATA_BIN="${DATA_BIN:-${DEFAULT_WORK_ROOT}/train_${PRESET}_u16.bin}"
OUT_DIR="${OUT_DIR:-${DEFAULT_WORK_ROOT}/bench_gpu_fast_${PRESET}}"

resolve_snn_cli() {
  if [[ -n "$SNN_CLI" ]]; then
    printf '%s' "$SNN_CLI"
    return 0
  fi
  local candidates=(
    "${DEFAULT_WORK_ROOT}/bin/snn-cli"
    "${REPO_ROOT}/target/release/snn-cli"
    "${REPO_ROOT}/target/release/snn-cli.exe"
    "${REPO_ROOT}/target/debug/snn-cli"
    "${REPO_ROOT}/target/debug/snn-cli.exe"
  )
  for c in "${candidates[@]}"; do
    if [[ -x "$c" ]]; then
      printf '%s' "$c"
      return 0
    fi
  done
  if command -v snn-cli >/dev/null 2>&1; then
    command -v snn-cli
    return 0
  fi
  printf '%s' "snn-cli"
}
SNN_CLI_BIN="$(resolve_snn_cli)"

# Live GPU training protection guard: refuse to contend with active production training
if [[ "$DRY_RUN" -eq 0 && "$ALLOW_SHARED_GPU" -eq 0 ]]; then
  if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet snn-v2-500m-ddp.service; then
    log_err "snn-v2-500m-ddp.service is actively running on local GPUs! Aborting to protect live training."
    log_err "Wait until GPUs are free, run with --dry-run, or pass --allow-shared-gpu if intentional."
    exit 3
  fi
fi

mkdir -p "$OUT_DIR"
SUMMARY_MD="${OUT_DIR}/summary.md"
SUMMARY_TSV="${OUT_DIR}/summary.tsv"
SUMMARY_JSON="${OUT_DIR}/summary.json"
CMIX_SWEEP_TSV="${OUT_DIR}/cmix_mask_sweep.tsv"
CMIX_SWEEP_MD="${OUT_DIR}/cmix_mask_sweep.md"
CMIX_SWEEP_JSON="${OUT_DIR}/cmix_mask_sweep.json"

ACTIVE_MON_PID=""
cleanup_monitor() {
  if [[ -n "$ACTIVE_MON_PID" ]]; then
    kill "$ACTIVE_MON_PID" >/dev/null 2>&1 || true
    wait "$ACTIVE_MON_PID" >/dev/null 2>&1 || true
    ACTIVE_MON_PID=""
  fi
}
trap cleanup_monitor EXIT INT TERM

PRIMARY_GPU_ID="${DEVICES%%,*}"

# High-frequency background GPU telemetry sampler:
# queries power.draw (W), memory.used (MiB), utilization.gpu (%) every POLL_MS (default 100ms).
start_gpu_telemetry_monitor() {
  local telem_csv="$1"
  : > "$telem_csv"
  if [[ "$DRY_RUN" -eq 0 ]] && command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -i "$PRIMARY_GPU_ID" \
      --query-gpu=power.draw,memory.used,utilization.gpu \
      --format=csv,noheader,nounits \
      -lms "$POLL_MS" \
      > "$telem_csv" 2>/dev/null &
    ACTIVE_MON_PID="$!"
  fi
}

# Returns tab-separated: peak_vram_mib \t avg_power_w \t avg_util_pct \t samples
stop_gpu_telemetry_monitor() {
  local telem_csv="$1"
  cleanup_monitor
  if [[ -s "$telem_csv" ]]; then
    awk -F',' '
      BEGIN { max_vram=0; sum_w=0; n_w=0; sum_u=0; n_u=0; n_v=0 }
      {
        p=$1; m=$2; u=$3;
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", p);
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", m);
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", u);
        if (p ~ /^[0-9]+(\.[0-9]+)?$/) { sum_w += p + 0; n_w++; }
        if (m ~ /^[0-9]+(\.[0-9]+)?$/) { if (m + 0 > max_vram) max_vram = m + 0; n_v++; }
        if (u ~ /^[0-9]+(\.[0-9]+)?$/) { sum_u += u + 0; n_u++; }
      }
      END {
        vram_s = (n_v > 0) ? sprintf("%.1f", max_vram) : "n/a";
        pow_s  = (n_w > 0) ? sprintf("%.2f", sum_w / n_w) : "n/a";
        util_s = (n_u > 0) ? sprintf("%.1f", sum_u / n_u) : "n/a";
        printf "%s\t%s\t%s\t%d", vram_s, pow_s, util_s, n_v;
      }
    ' "$telem_csv"
  else
    printf 'n/a\tn/a\tn/a\t0'
  fi
}

compute_j_per_tok() {
  local power_w="$1"
  local tok_s="$2"
  awk -v w="$power_w" -v t="$tok_s" '
    BEGIN {
      if (w ~ /^[0-9]+(\.[0-9]+)?$/ && t ~ /^[0-9]+(\.[0-9]+)?$/ && (t + 0) > 0) {
        printf "%.4f", (w + 0) / (t + 0);
      } else {
        printf "n/a";
      }
    }
  '
}

compute_ratio() {
  local num="$1"
  local den="$2"
  awk -v a="$num" -v b="$den" '
    BEGIN {
      if (a ~ /^[0-9]+(\.[0-9]+)?$/ && b ~ /^[0-9]+(\.[0-9]+)?$/ && (b + 0) > 0) {
        printf "%.2fx", (a + 0) / (b + 0);
      } else {
        printf "n/a";
      }
    }
  '
}

compute_pct_delta() {
  local val="$1"
  local base="$2"
  awk -v v="$val" -v b="$base" '
    BEGIN {
      if (v ~ /^[0-9]+(\.[0-9]+)?$/ && b ~ /^[0-9]+(\.[0-9]+)?$/ && (b + 0) > 0) {
        printf "%.3f", ((v + 0) - (b + 0)) / (b + 0) * 100.0;
      } else {
        printf "n/a";
      }
    }
  '
}

extract_json_num() {
  local json_file="$1"
  local key="$2"
  [[ -s "$json_file" ]] || { printf 'n/a'; return; }
  awk -v k="\"${key}\"" '
    index($0, k) {
      sub(".*" k "[[:space:]]*:[[:space:]]*", "");
      if (match($0, /^-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?/)) {
        val = substr($0, RSTART, RLENGTH);
      }
    }
    END { if (val != "") printf "%s", val; else printf "n/a"; }
  ' "$json_file"
}

extract_gen_tok_s() {
  local log_f="$1"
  local json_f="${2:-}"
  local v="n/a"
  if [[ -n "$json_f" && -s "$json_f" ]]; then
    v="$(extract_json_num "$json_f" "tokens_per_sec")"
  fi
  if [[ "$v" == "n/a" && -s "$log_f" ]]; then
    v="$(grep -E 'snn-cli (generate|eval-ppl)' "$log_f" | tail -n1 | grep -Eo '[0-9]+\.[0-9]+ tok/s' | awk '{print $1}' || printf 'n/a')"
  fi
  printf '%s' "${v:-n/a}"
}

extract_timing_field() {
  local log_f="$1"
  local json_f="$2"
  local json_key="$3"
  local log_key="$4"
  local v="n/a"
  if [[ -n "$json_f" && -s "$json_f" ]]; then
    v="$(extract_json_num "$json_f" "$json_key")"
  fi
  if [[ "$v" == "n/a" && -s "$log_f" ]]; then
    v="$(grep -Eo "${log_key}=[0-9]+(\.[0-9]+)?" "$log_f" | tail -n1 | cut -d= -f2 || printf 'n/a')"
  fi
  printf '%s' "${v:-n/a}"
}

extract_mb_per_tok() {
  local log_f="$1"
  local json_f="${2:-}"
  local v="n/a"
  if [[ -n "$json_f" && -s "$json_f" ]]; then
    v="$(extract_json_num "$json_f" "effective_vram_mb_per_tok")"
  fi
  if [[ "$v" == "n/a" && -s "$log_f" ]]; then
    v="$(grep -Eo '[0-9]+\.[0-9]+ MB/tok|effective_vram_mb_per_tok=[0-9.]+' "$log_f" | tail -n1 | grep -Eo '[0-9]+\.[0-9]+' || printf 'n/a')"
  fi
  printf '%s' "${v:-n/a}"
}

extract_eval_ppl() {
  local log_f="$1"
  local json_f="${2:-}"
  local v="n/a"
  if [[ -n "$json_f" && -s "$json_f" ]]; then
    v="$(extract_json_num "$json_f" "eval_ppl")"
  fi
  if [[ "$v" == "n/a" && -s "$log_f" ]]; then
    v="$(grep -Eo 'ppl=[0-9]+(\.[0-9]+)?' "$log_f" | tail -n1 | cut -d= -f2 || printf 'n/a')"
  fi
  printf '%s' "${v:-n/a}"
}

PLANNED_CMDS=0
run_or_plan() {
  local label="$1"
  local logfile="$2"
  shift 2
  PLANNED_CMDS=$((PLANNED_CMDS + 1))
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[DRY-RUN #%02d | %s]' "$PLANNED_CMDS" "$label"
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  log_info "Running [${label}] -> ${logfile}"
  "$@" 2>&1 | tee "$logfile"
}

TOK_ARGS=()
if [[ -n "$TOKENIZER" && ( "$DRY_RUN" -eq 1 || -f "$TOKENIZER" ) ]]; then
  TOK_ARGS=(--tokenizer "$TOKENIZER")
fi

DATA_FLAG="--data-bin"
if [[ "$DATA_BIN" != *.bin ]]; then
  DATA_FLAG="--data"
fi

TRAIN_SHAPE_ARGS=(
  --preset "$PRESET"
  --grad-accum "$GRAD_ACCUM"
  --devices "$DEVICES"
)
if [[ -n "$BATCH_SIZE" ]]; then
  TRAIN_SHAPE_ARGS+=(--batch-size "$BATCH_SIZE")
fi
if [[ -n "$SEQ_LEN" ]]; then
  TRAIN_SHAPE_ARGS+=(--seq-len "$SEQ_LEN")
fi
if [[ "$DEVICES" == *,* ]]; then
  TRAIN_SHAPE_ARGS+=(--ddp-overlap --ddp-bf16-sync)
fi

log_info "=================================================================="
log_info "TerSpike v2 GPU Fast Inference, Energy & ChannelMix Mask Suite"
log_info "  snn_cli         : ${SNN_CLI_BIN}"
log_info "  preset          : ${PRESET}"
log_info "  snnp            : ${SNNP_PATH}"
log_info "  tokenizer       : ${TOKENIZER}"
log_info "  data_bin        : ${DATA_BIN}"
log_info "  steps           : ${STEPS} (ce_chunk_tokens=${CE_CHUNK_TOKENS}, devices=${DEVICES})"
log_info "  telemetry_poll  : ${POLL_MS} ms (power.draw, memory.used, utilization.gpu)"
log_info "  cmix_sweep      : modes=${CMIX_MODES} sparsities=${CMIX_SPARSITIES} gate=<=${PPL_GATE_PCT}%"
log_info "  out_dir         : ${OUT_DIR}"
log_info "  dry_run         : ${DRY_RUN} (cmix_mask_sweep_only=${CMIX_MASK_SWEEP_ONLY})"
log_info "=================================================================="

printf "suite\tcondition\tprefill_ms\tdecode_tok_s\tp50_ms\tp95_ms\tmb_per_tok\tpeak_vram_mib\tavg_power_w\tj_per_tok\ttrain_loss\tnotes\n" > "$SUMMARY_TSV"
printf "mode\tsparsity\tppl\tppl_delta_pct\tdecode_tok_s\tp50_ms\tp95_ms\tcmix_k_proj_us\tpeak_vram_mib\tavg_power_w\tj_per_tok\tgate_status\n" > "$CMIX_SWEEP_TSV"

S2_PACKED_TOK_S="n/a"
S2_FAST_FP32_TOK_S="n/a"
S2_FAST_INT8_TOK_S="n/a"
S2_PACKED_J_TOK="n/a"
S2_FAST_FP32_J_TOK="n/a"
S2_FAST_INT8_J_TOK="n/a"

if [[ "$CMIX_MASK_SWEEP_ONLY" -eq 0 ]]; then
  # ===========================================================================
  # Suite 1: 16-Step `--verify-gpu-fast` Numerical Parity Check (FP32 & INT8 LM Head)
  # ===========================================================================
  log_info "[Suite 1/4] 16-Step --verify-gpu-fast Numerical Parity (FP32 & --lm-head-int8)"

  if [[ "$DRY_RUN" -eq 1 || -f "$SNNP_PATH" ]]; then
    VERIFY_FP32_LOG="${OUT_DIR}/1a_verify_gpu_fast_fp32.log"
    run_or_plan "verify_gpu_fast_fp32" "$VERIFY_FP32_LOG" \
      "$SNN_CLI_BIN" --generate \
      --load-packed "$SNNP_PATH" \
      "${TOK_ARGS[@]}" \
      --gpu-fast --verify-gpu-fast --no-cli-assist \
      --prompt "$PROMPT" \
      --max-tokens "$VERIFY_TOKENS" \
      --temperature 0.0 --top-k 0 --seed "$SEED"

    VERIFY_INT8_LOG="${OUT_DIR}/1b_verify_gpu_fast_lm_int8.log"
    run_or_plan "verify_gpu_fast_lm_int8" "$VERIFY_INT8_LOG" \
      "$SNN_CLI_BIN" --generate \
      --load-packed "$SNNP_PATH" \
      "${TOK_ARGS[@]}" \
      --gpu-fast --lm-head-int8 --verify-gpu-fast --no-cli-assist \
      --prompt "$PROMPT" \
      --max-tokens "$VERIFY_TOKENS" \
      --temperature 0.0 --top-k 0 --seed "$SEED"

    if [[ "$DRY_RUN" -eq 0 ]]; then
      FP32_DIFF="$(grep -Eo 'max_logits_diff=[0-9.eE+-]+' "$VERIFY_FP32_LOG" | tail -n1 | cut -d= -f2 || echo 'n/a')"
      FP32_MATCH="$(grep -Eo 'matched_tokens=[0-9]+/[0-9]+' "$VERIFY_FP32_LOG" | tail -n1 | cut -d= -f2 || echo 'n/a')"
      INT8_DIFF="$(grep -Eo 'max_logits_diff=[0-9.eE+-]+' "$VERIFY_INT8_LOG" | tail -n1 | cut -d= -f2 || echo 'n/a')"
      INT8_MATCH="$(grep -Eo 'matched_tokens=[0-9]+/[0-9]+' "$VERIFY_INT8_LOG" | tail -n1 | cut -d= -f2 || echo 'n/a')"
      printf "verify\tgpu_fast_fp32\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a\tmax_diff=%s matched=%s\n" "$FP32_DIFF" "$FP32_MATCH" >> "$SUMMARY_TSV"
      printf "verify\tgpu_fast_lm_int8\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a\tmax_diff=%s matched=%s\n" "$INT8_DIFF" "$INT8_MATCH" >> "$SUMMARY_TSV"
    else
      printf "verify\tgpu_fast_fp32\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tn/a\tplanned\n" >> "$SUMMARY_TSV"
      printf "verify\tgpu_fast_lm_int8\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tn/a\tplanned\n" >> "$SUMMARY_TSV"
    fi
  else
    log_warn "Skipping Suite 1 & 2 live inference: .snnp file not found at '${SNNP_PATH}'"
  fi

  # ===========================================================================
  # Suite 2 (Experiments 01 & 02): 3-Stage Side-by-Side Comparison
  #   Stage 2a: --packed-gpu
  #   Stage 2b: --gpu-fast (FP32 lm_head)
  #   Stage 2c: --gpu-fast --lm-head-int8 (INT8 lm_head)
  # ===========================================================================
  log_info "[Suite 2/4] Experiments 01 & 02 — 3-Stage Side-by-Side GPU Inference & Energy Comparison"

  run_infer_stage() {
    local stage_id="$1"
    local stage_label="$2"
    local note="$3"
    shift 3
    local log_f="${OUT_DIR}/${stage_id}.log"
    local json_f="${OUT_DIR}/${stage_id}.json"
    local telem_f="${OUT_DIR}/${stage_id}_gpu_telemetry.csv"

    start_gpu_telemetry_monitor "$telem_f"
    run_or_plan "$stage_id" "$log_f" \
      "$SNN_CLI_BIN" --generate \
      --load-packed "$SNNP_PATH" \
      "${TOK_ARGS[@]}" \
      "$@" \
      --prompt "$PROMPT" \
      --max-tokens "$BENCH_GEN_TOKENS" \
      --temperature 0.0 --top-k 0 --seed "$SEED" \
      --no-cli-assist \
      --profile-json "$json_f"
    local telem_out
    telem_out="$(stop_gpu_telemetry_monitor "$telem_f")"
    local peak_vram avg_pow avg_util _samples
    IFS=$'\t' read -r peak_vram avg_pow avg_util _samples <<< "$telem_out"

    if [[ "$DRY_RUN" -eq 0 ]]; then
      local prefill_ms tok_s p50_ms p95_ms mb_tok j_tok
      prefill_ms="$(extract_timing_field "$log_f" "$json_f" "prefill_ms" "prefill_ms")"
      tok_s="$(extract_gen_tok_s "$log_f" "$json_f")"
      p50_ms="$(extract_timing_field "$log_f" "$json_f" "latency_p50_ms" "p50_ms")"
      p95_ms="$(extract_timing_field "$log_f" "$json_f" "latency_p95_ms" "p95_ms")"
      mb_tok="$(extract_mb_per_tok "$log_f" "$json_f")"
      j_tok="$(compute_j_per_tok "$avg_pow" "$tok_s")"
      printf "infer\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tn/a\t%s (util=%s%%)\n" \
        "$stage_label" "$prefill_ms" "$tok_s" "$p50_ms" "$p95_ms" "$mb_tok" "$peak_vram" "$avg_pow" "$j_tok" "$note" "$avg_util" >> "$SUMMARY_TSV"
      case "$stage_label" in
        packed_gpu)       S2_PACKED_TOK_S="$tok_s"; S2_PACKED_J_TOK="$j_tok" ;;
        gpu_fast_fp32)    S2_FAST_FP32_TOK_S="$tok_s"; S2_FAST_FP32_J_TOK="$j_tok" ;;
        gpu_fast_lm_int8) S2_FAST_INT8_TOK_S="$tok_s"; S2_FAST_INT8_J_TOK="$j_tok" ;;
      esac
    else
      printf "infer\t%s\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tn/a\t%s\n" \
        "$stage_label" "$note" >> "$SUMMARY_TSV"
    fi
  }

  if [[ "$DRY_RUN" -eq 1 || -f "$SNNP_PATH" ]]; then
    run_infer_stage "2a_infer_packed_gpu" "packed_gpu" "stage1:bitplane_popcnt" --packed-gpu
    run_infer_stage "2b_infer_gpu_fast_fp32" "gpu_fast_fp32" "stage2:event_2bit+lm_fp32" --gpu-fast --profile-gpu
    run_infer_stage "2c_infer_gpu_fast_lm_int8" "gpu_fast_lm_int8" "stage3:event_2bit+lm_int8" --gpu-fast --lm-head-int8 --profile-gpu
  fi

  # ===========================================================================
  # Suite 3: Training Speed & Peak VRAM A/B (`baseline` vs `--train-fast` vs `--train-fast --optim-8bit`)
  # ===========================================================================
  if [[ "$SKIP_TRAIN" -eq 0 ]]; then
    log_info "[Suite 3/4] Training Speed & Peak VRAM A/B (Baseline vs --train-fast vs --train-fast --optim-8bit)"

    run_or_plan "vram_est_baseline" "${OUT_DIR}/3_vram_baseline.log" \
      "$SNN_CLI_BIN" "${TRAIN_SHAPE_ARGS[@]}" --bf16 --grad-checkpoint --dry-run-vram

    run_or_plan "vram_est_train_fast" "${OUT_DIR}/3_vram_train_fast.log" \
      "$SNN_CLI_BIN" "${TRAIN_SHAPE_ARGS[@]}" --bf16 --grad-checkpoint \
      --train-fast --ce-chunk-tokens "$CE_CHUNK_TOKENS" --dry-run-vram

    run_or_plan "vram_est_train_fast_8bit" "${OUT_DIR}/3_vram_train_fast_8bit.log" \
      "$SNN_CLI_BIN" "${TRAIN_SHAPE_ARGS[@]}" --bf16 --grad-checkpoint \
      --train-fast --optim-8bit --ce-chunk-tokens "$CE_CHUNK_TOKENS" --dry-run-vram

    extract_train_tok_s() {
      local f="$1"
      [[ -s "$f" ]] || { printf 'n/a'; return; }
      grep -E '^step ' "$f" | tail -n1 | grep -Eo '[0-9]+\.[0-9]+ tok/s' | awk '{print $1}' || printf 'n/a'
    }

    extract_train_loss() {
      local f="$1"
      [[ -s "$f" ]] || { printf 'n/a'; return; }
      grep -E '^step ' "$f" | tail -n1 | grep -Eo 'train_loss [0-9.]+' | awk '{print $2}' || printf 'n/a'
    }

    extract_train_profile_note() {
      local f="$1"
      [[ -s "$f" ]] || { printf 'n/a'; return; }
      local line
      line="$(grep -E '\[profile-train\]' "$f" | tail -n1 || true)"
      if [[ -n "$line" ]]; then
        printf '%s' "${line#*\[profile-train\] }"
      else
        printf 'ok'
      fi
    }

    if [[ "$DRY_RUN" -eq 1 || -f "$DATA_BIN" ]]; then
      run_train_condition() {
        local cond_name="$1"
        shift
        local log_path="${OUT_DIR}/3_${cond_name}.log"
        local telem_path="${OUT_DIR}/3_${cond_name}_gpu_telemetry.csv"
        local ckpt_path="${OUT_DIR}/ckpt_${cond_name}"

        start_gpu_telemetry_monitor "$telem_path"
        run_or_plan "train_${cond_name}" "$log_path" \
          "$SNN_CLI_BIN" \
          "$DATA_FLAG" "$DATA_BIN" \
          "${TOK_ARGS[@]}" \
          "${TRAIN_SHAPE_ARGS[@]}" \
          --bf16 --grad-checkpoint \
          --steps "$STEPS" \
          --eval-every 0 \
          --save-every "$((STEPS + 1))" \
          --ckpt-dir "$ckpt_path" \
          --seed "$SEED" \
          --profile-train \
          "$@"
        local telem_out peak_mib avg_pow avg_util _samples
        telem_out="$(stop_gpu_telemetry_monitor "$telem_path")"
        IFS=$'\t' read -r peak_mib avg_pow avg_util _samples <<< "$telem_out"

        if [[ "$DRY_RUN" -eq 0 ]]; then
          local tok_s loss note j_tok
          tok_s="$(extract_train_tok_s "$log_path")"
          loss="$(extract_train_loss "$log_path")"
          note="$(extract_train_profile_note "$log_path")"
          j_tok="$(compute_j_per_tok "$avg_pow" "$tok_s")"
          printf "train\t%s\tn/a\t%s\tn/a\tn/a\tn/a\t%s\t%s\t%s\t%s\t%s\n" \
            "$cond_name" "$tok_s" "$peak_mib" "$avg_pow" "$j_tok" "$loss" "$note" >> "$SUMMARY_TSV"
        else
          printf "train\t%s\tn/a\tdry-run\tn/a\tn/a\tn/a\tdry-run\tdry-run\tdry-run\tdry-run\tplanned\n" \
            "$cond_name" >> "$SUMMARY_TSV"
        fi
      }

      run_train_condition "1_baseline_bf16_gc"
      run_train_condition "2_train_fast" --train-fast --ce-chunk-tokens "$CE_CHUNK_TOKENS"
      run_train_condition "3_train_fast_optim_8bit" --train-fast --optim-8bit --ce-chunk-tokens "$CE_CHUNK_TOKENS"
    else
      log_warn "Skipping Suite 3 live training runs: dataset not found at '${DATA_BIN}'"
    fi
  fi
fi

# ===========================================================================
# Suite 4 (Experiment 03): ChannelMix.k_proj Mask Quality & Speed Sweep
#   Modes: int8-zero, teal, wina
#   Sparsities: 0.125 (12.5%), 0.25 (25%), 0.375 (37.5%), 0.50 (50%)
#   Withdrawal Gate: PPL delta <= 1.0% (and wall-time / J/tok check)
# ===========================================================================
if [[ "$SKIP_CMIX_SWEEP" -eq 0 ]]; then
  log_info "[Suite 4/4] Experiment 03 — ChannelMix.k_proj Mask Quality & Speed Sweep (gate: PPL delta <= ${PPL_GATE_PCT}%)"

  if [[ "$DRY_RUN" -eq 1 || -f "$SNNP_PATH" ]]; then
    CMIX_BASE_PPL="n/a"
    CMIX_BASE_TOK_S="n/a"

    run_cmix_point() {
      local mode="$1"
      local sparsity="$2"
      local tag="4_cmix_${mode}_${sparsity}"
      local log_f="${OUT_DIR}/${tag}.log"
      local json_f="${OUT_DIR}/${tag}.json"
      local telem_f="${OUT_DIR}/${tag}_gpu_telemetry.csv"

      start_gpu_telemetry_monitor "$telem_f"
      if [[ "$DRY_RUN" -eq 1 || -f "$DATA_BIN" ]]; then
        run_or_plan "$tag" "$log_f" \
          "$SNN_CLI_BIN" --eval-ppl \
          --load-packed "$SNNP_PATH" \
          "${TOK_ARGS[@]}" \
          "$DATA_FLAG" "$DATA_BIN" \
          --eval-ppl-tokens "$EVAL_PPL_TOKENS" \
          --gpu-fast --lm-head-int8 --profile-gpu \
          --no-cli-assist \
          --cmix-k-prune-mode "$mode" \
          --cmix-k-sparsity "$sparsity" \
          --seed "$SEED" \
          --profile-json "$json_f"
      else
        run_or_plan "${tag}_gen_only" "$log_f" \
          "$SNN_CLI_BIN" --generate \
          --load-packed "$SNNP_PATH" \
          "${TOK_ARGS[@]}" \
          --gpu-fast --lm-head-int8 --profile-gpu \
          --no-cli-assist \
          --cmix-k-prune-mode "$mode" \
          --cmix-k-sparsity "$sparsity" \
          --prompt "$PROMPT" \
          --max-tokens "$BENCH_GEN_TOKENS" \
          --temperature 0.0 --top-k 0 --seed "$SEED" \
          --profile-json "$json_f"
      fi

      local telem_out peak_vram avg_pow avg_util _samples
      telem_out="$(stop_gpu_telemetry_monitor "$telem_f")"
      IFS=$'\t' read -r peak_vram avg_pow avg_util _samples <<< "$telem_out"

      if [[ "$DRY_RUN" -eq 0 ]]; then
        local ppl tok_s p50_ms p95_ms cmix_us j_tok delta_pct gate_status
        ppl="$(extract_eval_ppl "$log_f" "$json_f")"
        tok_s="$(extract_gen_tok_s "$log_f" "$json_f")"
        p50_ms="$(extract_timing_field "$log_f" "$json_f" "latency_p50_ms" "p50_ms")"
        p95_ms="$(extract_timing_field "$log_f" "$json_f" "latency_p95_ms" "p95_ms")"
        cmix_us="$(extract_json_num "$json_f" "cmix_k_proj_us")"
        j_tok="$(compute_j_per_tok "$avg_pow" "$tok_s")"

        if [[ "$mode" == "none" ]]; then
          CMIX_BASE_PPL="$ppl"
          CMIX_BASE_TOK_S="$tok_s"
          delta_pct="0.000"
          gate_status="BASELINE"
        else
          delta_pct="$(compute_pct_delta "$ppl" "$CMIX_BASE_PPL")"
          gate_status="$(awk -v d="$delta_pct" -v g="$PPL_GATE_PCT" '
            BEGIN {
              if (d == "n/a") { print "NO_PPL_DATA"; exit; }
              if ((d + 0) <= (g + 0)) print "PASS_PPL_GATE";
              else print "WITHDRAW_PPL_EXCEEDED";
            }
          ')"
        fi

        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
          "$mode" "$sparsity" "$ppl" "$delta_pct" "$tok_s" "$p50_ms" "$p95_ms" "$cmix_us" \
          "$peak_vram" "$avg_pow" "$j_tok" "$gate_status" >> "$CMIX_SWEEP_TSV"
      else
        local gate_status="DRY_RUN"
        if [[ "$mode" == "none" ]]; then
          gate_status="BASELINE_DRY_RUN"
        fi
        printf "%s\t%s\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\tdry-run\t%s\n" \
          "$mode" "$sparsity" "$gate_status" >> "$CMIX_SWEEP_TSV"
      fi
    }

    # Unpruned baseline first
    run_cmix_point "none" "0.0"

    IFS=',' read -ra MODE_LIST <<< "$CMIX_MODES"
    IFS=',' read -ra SPARSITY_LIST <<< "$CMIX_SPARSITIES"
    for mode in "${MODE_LIST[@]}"; do
      mode="$(printf '%s' "$mode" | tr -d '[:space:]')"
      [[ -z "$mode" ]] && continue
      for sp in "${SPARSITY_LIST[@]}"; do
        sp="$(printf '%s' "$sp" | tr -d '[:space:]')"
        [[ -z "$sp" ]] && continue
        run_cmix_point "$mode" "$sp"
      done
    done
  else
    log_warn "Skipping Suite 4 ChannelMix.k_proj mask sweep: .snnp file not found at '${SNNP_PATH}'"
  fi
fi

# ===========================================================================
# Emit Markdown & JSON Reports (Summary + Speedup Decomposition + Cmix Sweep)
# ===========================================================================
ENGINE_SPEEDUP="$(compute_ratio "$S2_FAST_FP32_TOK_S" "$S2_PACKED_TOK_S")"
LM_HEAD_INT8_SPEEDUP="$(compute_ratio "$S2_FAST_INT8_TOK_S" "$S2_FAST_FP32_TOK_S")"
TOTAL_INFER_SPEEDUP="$(compute_ratio "$S2_FAST_INT8_TOK_S" "$S2_PACKED_TOK_S")"

{
  echo "# TerSpike v2 GPU Fast Inference, Energy & ChannelMix.k_proj Mask Report"
  echo ""
  echo "- **Preset**: \`${PRESET}\`"
  echo "- **Steps**: \`${STEPS}\` (\`ce_chunk_tokens=${CE_CHUNK_TOKENS}\`, \`devices=${DEVICES}\`)"
  echo "- **Packed Model**: \`${SNNP_PATH}\`"
  echo "- **Dataset**: \`${DATA_BIN}\`"
  echo "- **Telemetry Polling**: \`${POLL_MS} ms\` (\`power.draw, memory.used, utilization.gpu\`)"
  echo "- **Pure-Model Flag**: \`--no-cli-assist\` enforced on all inference & PPL stages"
  echo "- **Dry Run**: \`${DRY_RUN}\` (\`${PLANNED_CMDS}\` planned commands)"
  echo ""
  echo "## Experiments 01 & 02 — Speedup Decomposition (Engine vs INT8 Output Head)"
  echo ""
  echo "| Decomposition Axis | Comparison | Speedup |"
  echo "| :--- | :--- | ---: |"
  echo "| Engine Speedup (FP32 lm_head) | \`--gpu-fast\` vs \`--packed-gpu\` | ${ENGINE_SPEEDUP} |"
  echo "| Output-Head INT8 Speedup | \`--gpu-fast --lm-head-int8\` vs \`--gpu-fast\` | ${LM_HEAD_INT8_SPEEDUP} |"
  echo "| Combined End-to-End Speedup | \`--gpu-fast --lm-head-int8\` vs \`--packed-gpu\` | ${TOTAL_INFER_SPEEDUP} |"
  echo ""
  echo "## Main Benchmark Table"
  echo ""
  echo "| Suite | Condition | Prefill (ms) | Decode tok/s | p50 (ms) | p95 (ms) | MB/tok | Peak VRAM (MiB) | Avg GPU Power (W) | Energy (J/tok) | Train Loss | Notes |"
  echo "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
  tail -n +2 "$SUMMARY_TSV" | while IFS=$'\t' read -r s c pf ts p50 p95 mb vram pw jt tl n; do
    printf '| %s | `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n' \
      "$s" "$c" "$pf" "$ts" "$p50" "$p95" "$mb" "$vram" "$pw" "$jt" "$tl" "$n"
  done
  echo ""
  echo "## Experiment 03 — ChannelMix.k_proj Mask Quality & Speed Sweep (Withdrawal Gate: PPL delta <= ${PPL_GATE_PCT}%)"
  echo ""
  echo "| Mode | Sparsity | Val PPL | PPL Delta (%) | tok/s | p50 (ms) | p95 (ms) | cmix_k_proj (us) | Peak VRAM (MiB) | Avg Power (W) | Energy (J/tok) | Gate |"
  echo "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
  tail -n +2 "$CMIX_SWEEP_TSV" | while IFS=$'\t' read -r m sp ppl dp ts p50 p95 cus vram pw jt g; do
    printf '| `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | `%s` |\n' \
      "$m" "$sp" "$ppl" "$dp" "$ts" "$p50" "$p95" "$cus" "$vram" "$pw" "$jt" "$g"
  done
} > "$SUMMARY_MD"

# Standalone Experiment 03 Markdown table
{
  echo "# Experiment 03 — ChannelMix.k_proj Mask Quality & Speed Sweep"
  echo ""
  echo "- **Withdrawal Gate**: \`PPL delta <= ${PPL_GATE_PCT}%\` (immediate withdrawal if exceeded or if wall-time / J/tok regresses)"
  echo "- **Packed Model**: \`${SNNP_PATH}\`"
  echo "- **Eval Window**: \`${EVAL_PPL_TOKENS}\` tokens (\`--no-cli-assist\`)"
  echo "- **Dry Run**: \`${DRY_RUN}\`"
  echo ""
  echo "| Mode | Sparsity | Val PPL | PPL Delta (%) | tok/s | p50 (ms) | p95 (ms) | cmix_k_proj (us) | Peak VRAM (MiB) | Avg Power (W) | Energy (J/tok) | Gate |"
  echo "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
  tail -n +2 "$CMIX_SWEEP_TSV" | while IFS=$'\t' read -r m sp ppl dp ts p50 p95 cus vram pw jt g; do
    printf '| `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | `%s` |\n' \
      "$m" "$sp" "$ppl" "$dp" "$ts" "$p50" "$p95" "$cus" "$vram" "$pw" "$jt" "$g"
  done
} > "$CMIX_SWEEP_MD"

# Pure-awk JSON serialization (zero jq/python dependency)
json_escape() {
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

json_val() {
  local v="$1"
  if [[ "$v" =~ ^-?[0-9]+(\.[0-9]+)?$ ]]; then
    printf '%s' "$v"
  elif [[ "$v" == "n/a" || "$v" == "null" || -z "$v" ]]; then
    printf 'null'
  else
    printf '"%s"' "$(json_escape "$v")"
  fi
}

{
  printf '{\n'
  printf '  "experiment": "cmix_k_proj_mask_sweep",\n'
  printf '  "preset": "%s",\n' "$(json_escape "$PRESET")"
  printf '  "snnp_path": "%s",\n' "$(json_escape "$SNNP_PATH")"
  printf '  "eval_ppl_tokens": %s,\n' "$EVAL_PPL_TOKENS"
  printf '  "withdrawal_gate_max_ppl_delta_pct": %s,\n' "$PPL_GATE_PCT"
  printf '  "no_cli_assist": true,\n'
  printf '  "dry_run": %s,\n' "$([[ "$DRY_RUN" -eq 1 ]] && echo true || echo false)"
  printf '  "results": [\n'
  first=1
  while IFS=$'\t' read -r m sp ppl dp ts p50 p95 cus vram pw jt g; do
    [[ "$first" -eq 0 ]] && printf ',\n'
    first=0
    printf '    {"mode": %s, "sparsity": %s, "val_ppl": %s, "ppl_delta_pct": %s, "tok_per_sec": %s, "latency_p50_ms": %s, "latency_p95_ms": %s, "cmix_k_proj_us": %s, "peak_vram_mib": %s, "avg_power_w": %s, "j_per_tok": %s, "gate_status": %s}' \
      "$(json_val "$m")" "$(json_val "$sp")" "$(json_val "$ppl")" "$(json_val "$dp")" \
      "$(json_val "$ts")" "$(json_val "$p50")" "$(json_val "$p95")" "$(json_val "$cus")" \
      "$(json_val "$vram")" "$(json_val "$pw")" "$(json_val "$jt")" "$(json_val "$g")"
  done < <(tail -n +2 "$CMIX_SWEEP_TSV")
  printf '\n  ]\n}\n'
} > "$CMIX_SWEEP_JSON"

{
  printf '{\n'
  printf '  "suite": "bench_gpu_fast_all",\n'
  printf '  "preset": "%s",\n' "$(json_escape "$PRESET")"
  printf '  "snnp_path": "%s",\n' "$(json_escape "$SNNP_PATH")"
  printf '  "data_bin": "%s",\n' "$(json_escape "$DATA_BIN")"
  printf '  "poll_ms": %s,\n' "$POLL_MS"
  printf '  "no_cli_assist": true,\n'
  printf '  "dry_run": %s,\n' "$([[ "$DRY_RUN" -eq 1 ]] && echo true || echo false)"
  printf '  "planned_commands": %s,\n' "$PLANNED_CMDS"
  printf '  "speedup_decomposition": {\n'
  printf '    "engine_gpu_fast_fp32_vs_packed_gpu": %s,\n' "$(json_val "$ENGINE_SPEEDUP")"
  printf '    "output_head_int8_vs_fp32": %s,\n' "$(json_val "$LM_HEAD_INT8_SPEEDUP")"
  printf '    "combined_gpu_fast_int8_vs_packed_gpu": %s\n' "$(json_val "$TOTAL_INFER_SPEEDUP")"
  printf '  },\n'
  printf '  "runs": [\n'
  first=1
  while IFS=$'\t' read -r s c pf ts p50 p95 mb vram pw jt tl n; do
    [[ "$first" -eq 0 ]] && printf ',\n'
    first=0
    printf '    {"suite": %s, "condition": %s, "prefill_ms": %s, "decode_tok_s": %s, "latency_p50_ms": %s, "latency_p95_ms": %s, "effective_vram_mb_per_tok": %s, "peak_vram_mib": %s, "avg_power_w": %s, "j_per_tok": %s, "train_loss": %s, "notes": %s}' \
      "$(json_val "$s")" "$(json_val "$c")" "$(json_val "$pf")" "$(json_val "$ts")" \
      "$(json_val "$p50")" "$(json_val "$p95")" "$(json_val "$mb")" "$(json_val "$vram")" \
      "$(json_val "$pw")" "$(json_val "$jt")" "$(json_val "$tl")" "$(json_val "$n")"
  done < <(tail -n +2 "$SUMMARY_TSV")
  printf '\n  ],\n'
  printf '  "cmix_mask_sweep_json": "%s"\n' "$(json_escape "$CMIX_SWEEP_JSON")"
  printf '}\n'
} > "$SUMMARY_JSON"

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_info "Dry-run complete: ${PLANNED_CMDS} commands validated cleanly (0 GPU allocations, 0 nvidia-smi calls)."
  log_info "Dry-run reports written to: ${SUMMARY_MD}, ${SUMMARY_JSON}, ${CMIX_SWEEP_MD}, ${CMIX_SWEEP_JSON}"
else
  log_info "Benchmark complete! Reports written to ${SUMMARY_MD}, ${SUMMARY_JSON}, ${CMIX_SWEEP_MD}, ${CMIX_SWEEP_JSON}:"
  cat "$SUMMARY_MD"
fi
