#!/usr/bin/env bash
# TerSpike v2 — Turnkey GPU Fast Inference & Fast Training A/B Benchmark Suite
#
# Ready to run the moment a hardware GPU is free (or with `--dry-run` on any host).
# Executes 3 end-to-end verification & performance suites:
#   1. 16-step `--verify-gpu-fast` numerical parity check vs CPU `PackedSpikingRwkv`
#      (both FP32 `lm_head` and `--lm-head-int8`).
#   2. GPU inference throughput & VRAM bandwidth comparison (`tok/s`, `MB/tok`, `GB/s`,
#      kernel µs breakdown via `--profile-gpu`):
#        a) `--packed-gpu` (baseline BitPlane AND+POPCNT)
#        b) `--gpu-fast --profile-gpu` (event-driven 2-bit + FP32 lm_head)
#        c) `--gpu-fast --lm-head-int8 --profile-gpu` (event-driven 2-bit + INT8 lm_head)
#   3. GPU training speed (`tok/s`, `--profile-train` ms breakdown) & peak VRAM
#      (`nvidia-smi` background monitor + `--dry-run-vram` analytical comparison):
#        a) Baseline  : `--bf16 --grad-checkpoint --profile-train`
#        b) TrainFast : `--bf16 --grad-checkpoint --train-fast --profile-train`
#        c) Fast+8bit : `--bf16 --grad-checkpoint --train-fast --optim-8bit --profile-train`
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
#   # Dry-run (zero GPU allocation; validates flags & prints exact planned commands):
#   bash colab/bench_gpu_fast_all.sh --preset 500m --dry-run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRY_RUN=0
ALLOW_SHARED_GPU=0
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

Turnkey GPU benchmark suite for TerSpike v2 (`--gpu-fast`, `--train-fast`, `--optim-8bit`).

Options:
  --snnp <PATH>             Path to bit-packed `.snnp` checkpoint (env: SNNP_PATH)
  --tokenizer <PATH>        Path to HuggingFace `tokenizer.json` (env: TOKENIZER)
  --data-bin <PATH>         Path to pre-tokenized `.bin` (`SNNT0001`/`SNNT0002`) or text corpus (env: DATA_BIN)
  --preset <115m|500m|3b>   Model preset for training & VRAM benchmarks (default: 500m)
  --steps <N>               Training steps per A/B condition (default: 20)
  --out-dir <DIR>           Output directory for logs, VRAM traces, and summary tables (env: OUT_DIR)
  --snn-cli <PATH>          Explicit path to `snn-cli` binary (env: SNN_CLI)
  --batch-size <N>          Optional micro-batch size override (default: preset default)
  --grad-accum <N>          Gradient accumulation micro-steps (default: 1)
  --seq-len <N>             Optional sequence length override (default: preset default)
  --ce-chunk-tokens <N>     Chunked Fused Cross-Entropy token chunk size (default: 1024)
  --devices <CSV>           Device index or comma list for Sync-DDP (default: 0)
  --verify-tokens <N>       Tokens generated in `--verify-gpu-fast` check (default: 16)
  --max-tokens <N>          Tokens generated in `--profile-gpu` throughput benchmark (default: 128)
  --seed <N>                Deterministic RNG seed (default: 42)
  --allow-shared-gpu        Bypass active `snn-v2-500m-ddp.service` live-GPU safety guard
  --dry-run                 Print exact planned commands without allocating GPU memory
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

ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }
log_info() { echo "[bench_gpu_fast_all $(ts)] $*"; }
log_warn() { echo "[bench_gpu_fast_all $(ts)][WARN] $*" >&2; }
log_err()  { echo "[bench_gpu_fast_all $(ts)][ERROR] $*" >&2; }

if [[ -d "/content" ]]; then
  DEFAULT_WORK_ROOT="/content/work"
else
  DEFAULT_WORK_ROOT="${WORKSPACE:-${REPO_ROOT}/bench_work}"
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

start_vram_monitor() {
  local vram_log="$1"
  : > "$vram_log"
  if [[ "$DRY_RUN" -eq 0 ]] && command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -i "$PRIMARY_GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 \
      > "$vram_log" 2>/dev/null &
    ACTIVE_MON_PID="$!"
  fi
}

stop_vram_monitor_get_peak_mib() {
  local vram_log="$1"
  cleanup_monitor
  if [[ -s "$vram_log" ]]; then
    awk 'BEGIN{m=0} {gsub(/[^0-9.]/,"",$1); if($1+0>m) m=$1+0} END{printf "%.1f", m}' "$vram_log"
  else
    printf 'n/a'
  fi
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
log_info "TerSpike v2 GPU Fast Inference & Training Benchmark Suite"
log_info "  snn_cli         : ${SNN_CLI_BIN}"
log_info "  preset          : ${PRESET}"
log_info "  snnp            : ${SNNP_PATH}"
log_info "  tokenizer       : ${TOKENIZER}"
log_info "  data_bin        : ${DATA_BIN}"
log_info "  steps           : ${STEPS} (ce_chunk_tokens=${CE_CHUNK_TOKENS}, devices=${DEVICES})"
log_info "  out_dir         : ${OUT_DIR}"
log_info "  dry_run         : ${DRY_RUN}"
log_info "=================================================================="

printf "suite\tcondition\ttok_s\tmb_per_tok\tpeak_vram_mib\ttrain_loss\tnotes\n" > "$SUMMARY_TSV"

# ===========================================================================
# Suite 1: 16-Step `--verify-gpu-fast` Numerical Parity Check (FP32 & INT8 LM Head)
# ===========================================================================
log_info "[Suite 1/3] 16-Step --verify-gpu-fast Numerical Parity (FP32 & --lm-head-int8)"

if [[ "$DRY_RUN" -eq 1 || -f "$SNNP_PATH" ]]; then
  VERIFY_FP32_LOG="${OUT_DIR}/1a_verify_gpu_fast_fp32.log"
  run_or_plan "verify_gpu_fast_fp32" "$VERIFY_FP32_LOG" \
    "$SNN_CLI_BIN" --generate \
    --load-packed "$SNNP_PATH" \
    "${TOK_ARGS[@]}" \
    --gpu-fast --verify-gpu-fast \
    --prompt "$PROMPT" \
    --max-tokens "$VERIFY_TOKENS" \
    --temperature 0.0 --top-k 0 --seed "$SEED"

  VERIFY_INT8_LOG="${OUT_DIR}/1b_verify_gpu_fast_lm_int8.log"
  run_or_plan "verify_gpu_fast_lm_int8" "$VERIFY_INT8_LOG" \
    "$SNN_CLI_BIN" --generate \
    --load-packed "$SNNP_PATH" \
    "${TOK_ARGS[@]}" \
    --gpu-fast --lm-head-int8 --verify-gpu-fast \
    --prompt "$PROMPT" \
    --max-tokens "$VERIFY_TOKENS" \
    --temperature 0.0 --top-k 0 --seed "$SEED"

  if [[ "$DRY_RUN" -eq 0 ]]; then
    FP32_DIFF="$(grep -Eo 'max_logits_diff=[0-9.eE+-]+' "$VERIFY_FP32_LOG" | tail -n1 | cut -d= -f2 || echo 'n/a')"
    FP32_MATCH="$(grep -Eo 'matched_tokens=[0-9]+/[0-9]+' "$VERIFY_FP32_LOG" | tail -n1 | cut -d= -f2 || echo 'n/a')"
    INT8_DIFF="$(grep -Eo 'max_logits_diff=[0-9.eE+-]+' "$VERIFY_INT8_LOG" | tail -n1 | cut -d= -f2 || echo 'n/a')"
    INT8_MATCH="$(grep -Eo 'matched_tokens=[0-9]+/[0-9]+' "$VERIFY_INT8_LOG" | tail -n1 | cut -d= -f2 || echo 'n/a')"
    printf "verify\tgpu_fast_fp32\tn/a\tn/a\tn/a\tn/a\tmax_diff=%s matched=%s\n" "$FP32_DIFF" "$FP32_MATCH" >> "$SUMMARY_TSV"
    printf "verify\tgpu_fast_lm_int8\tn/a\tn/a\tn/a\tn/a\tmax_diff=%s matched=%s\n" "$INT8_DIFF" "$INT8_MATCH" >> "$SUMMARY_TSV"
  fi
else
  log_warn "Skipping Suite 1 & 2 live inference: .snnp file not found at '${SNNP_PATH}'"
fi

# ===========================================================================
# Suite 2: `--packed-gpu` vs `--gpu-fast` vs `--gpu-fast --lm-head-int8` (`--profile-gpu`)
# ===========================================================================
log_info "[Suite 2/3] GPU Inference Throughput & Bandwidth (--packed-gpu vs --gpu-fast vs --gpu-fast --lm-head-int8)"

extract_gen_tok_s() {
  local f="$1"
  [[ -s "$f" ]] || { printf 'n/a'; return; }
  grep -E 'snn-cli generate' "$f" | tail -n1 | grep -Eo '[0-9]+\.[0-9]+ tok/s' | awk '{print $1}' || printf 'n/a'
}

extract_mb_per_tok() {
  local f="$1"
  [[ -s "$f" ]] || { printf 'n/a'; return; }
  grep -Eo '[0-9]+\.[0-9]+ MB/tok|effective_vram_mb_per_tok=[0-9.]+' "$f" | tail -n1 | grep -Eo '[0-9]+\.[0-9]+' || printf 'n/a'
}

if [[ "$DRY_RUN" -eq 1 || -f "$SNNP_PATH" ]]; then
  INF_PACKED_LOG="${OUT_DIR}/2a_infer_packed_gpu.log"
  run_or_plan "infer_packed_gpu" "$INF_PACKED_LOG" \
    "$SNN_CLI_BIN" --generate \
    --load-packed "$SNNP_PATH" \
    "${TOK_ARGS[@]}" \
    --packed-gpu \
    --prompt "$PROMPT" \
    --max-tokens "$BENCH_GEN_TOKENS" \
    --temperature 0.0 --top-k 0 --seed "$SEED" \
    --no-symbol-virtualize --no-trie-bias --no-auto-salience

  INF_FAST_FP32_LOG="${OUT_DIR}/2b_infer_gpu_fast_fp32.log"
  run_or_plan "infer_gpu_fast_fp32" "$INF_FAST_FP32_LOG" \
    "$SNN_CLI_BIN" --generate \
    --load-packed "$SNNP_PATH" \
    "${TOK_ARGS[@]}" \
    --gpu-fast --profile-gpu \
    --prompt "$PROMPT" \
    --max-tokens "$BENCH_GEN_TOKENS" \
    --temperature 0.0 --top-k 0 --seed "$SEED" \
    --no-symbol-virtualize --no-trie-bias --no-auto-salience

  INF_FAST_INT8_LOG="${OUT_DIR}/2c_infer_gpu_fast_lm_int8.log"
  run_or_plan "infer_gpu_fast_lm_int8" "$INF_FAST_INT8_LOG" \
    "$SNN_CLI_BIN" --generate \
    --load-packed "$SNNP_PATH" \
    "${TOK_ARGS[@]}" \
    --gpu-fast --lm-head-int8 --profile-gpu \
    --prompt "$PROMPT" \
    --max-tokens "$BENCH_GEN_TOKENS" \
    --temperature 0.0 --top-k 0 --seed "$SEED" \
    --no-symbol-virtualize --no-trie-bias --no-auto-salience

  if [[ "$DRY_RUN" -eq 0 ]]; then
    printf "infer\tpacked_gpu\t%s\t%s\tn/a\tn/a\tbitplane_popcnt\n" \
      "$(extract_gen_tok_s "$INF_PACKED_LOG")" "$(extract_mb_per_tok "$INF_PACKED_LOG")" >> "$SUMMARY_TSV"
    printf "infer\tgpu_fast_fp32\t%s\t%s\tn/a\tn/a\tevent_2bit+lm_fp32\n" \
      "$(extract_gen_tok_s "$INF_FAST_FP32_LOG")" "$(extract_mb_per_tok "$INF_FAST_FP32_LOG")" >> "$SUMMARY_TSV"
    printf "infer\tgpu_fast_lm_int8\t%s\t%s\tn/a\tn/a\tevent_2bit+lm_int8\n" \
      "$(extract_gen_tok_s "$INF_FAST_INT8_LOG")" "$(extract_mb_per_tok "$INF_FAST_INT8_LOG")" >> "$SUMMARY_TSV"
  fi
fi

# ===========================================================================
# Suite 3: Training Speed & Peak VRAM A/B (`baseline` vs `--train-fast` vs `--train-fast --optim-8bit`)
# ===========================================================================
log_info "[Suite 3/3] Training Speed & Peak VRAM A/B (Baseline vs --train-fast vs --train-fast --optim-8bit)"

# 3.0 Zero-allocation analytical `--dry-run-vram` comparison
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
  DATA_FLAG="--data-bin"
  if [[ "$DATA_BIN" != *.bin ]]; then
    DATA_FLAG="--data"
  fi

  run_train_condition() {
    local cond_name="$1"
    shift
    local log_path="${OUT_DIR}/3_${cond_name}.log"
    local vram_path="${OUT_DIR}/3_${cond_name}_vram.csv"
    local ckpt_path="${OUT_DIR}/ckpt_${cond_name}"

    start_vram_monitor "$vram_path"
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
    local peak_mib
    peak_mib="$(stop_vram_monitor_get_peak_mib "$vram_path")"

    if [[ "$DRY_RUN" -eq 0 ]]; then
      local tok_s loss note
      tok_s="$(extract_train_tok_s "$log_path")"
      loss="$(extract_train_loss "$log_path")"
      note="$(extract_train_profile_note "$log_path")"
      printf "train\t%s\t%s\tn/a\t%s\t%s\t%s\n" \
        "$cond_name" "$tok_s" "$peak_mib" "$loss" "$note" >> "$SUMMARY_TSV"
    fi
  }

  run_train_condition "1_baseline_bf16_gc"
  run_train_condition "2_train_fast" --train-fast --ce-chunk-tokens "$CE_CHUNK_TOKENS"
  run_train_condition "3_train_fast_optim_8bit" --train-fast --optim-8bit --ce-chunk-tokens "$CE_CHUNK_TOKENS"
else
  log_warn "Skipping Suite 3 live training runs: dataset not found at '${DATA_BIN}'"
fi

# ===========================================================================
# Markdown Summary Report
# ===========================================================================
{
  echo "# TerSpike v2 GPU Fast Inference & Training Benchmark Summary"
  echo ""
  echo "- **Preset**: \`${PRESET}\`"
  echo "- **Steps**: \`${STEPS}\` (\`ce_chunk_tokens=${CE_CHUNK_TOKENS}\`, \`devices=${DEVICES}\`)"
  echo "- **Packed Model**: \`${SNNP_PATH}\`"
  echo "- **Dataset**: \`${DATA_BIN}\`"
  echo "- **Dry Run**: \`${DRY_RUN}\` (\`${PLANNED_CMDS}\` commands)"
  echo ""
  echo "| Suite | Condition | tok/s | MB/tok | Peak VRAM (MiB) | Train Loss | Notes |"
  echo "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |"
  tail -n +2 "$SUMMARY_TSV" | while IFS=$'\t' read -r s c t m v l n; do
    printf '| %s | `%s` | %s | %s | %s | %s | %s |\n' "$s" "$c" "$t" "$m" "$v" "$l" "$n"
  done
} > "$SUMMARY_MD"

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_info "Dry-run complete: ${PLANNED_CMDS} commands validated cleanly (0 GPU allocations)."
else
  log_info "Benchmark complete! Summary written to ${SUMMARY_MD} and ${SUMMARY_TSV}:"
  cat "$SUMMARY_MD"
fi
