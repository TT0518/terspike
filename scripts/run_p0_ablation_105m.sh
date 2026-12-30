#!/usr/bin/env bash
# TerSpike v2 — P0 105.9M 3-Way Controlled Zero-From-Scratch Ablation Script
#
# Runs 3 controlled 105.9M-parameter (`--preset 115m`, tied embeddings) conditions on:
#   - IDENTICAL dataset (`--data-bin`)
#   - IDENTICAL vocabulary (`v2_bpe16k.json`)
#   - IDENTICAL RNG seed (`--seed`), batch/seq shape, LR schedule, and step budget
#   (preserving 500M GPU budget by isolating architecture ablations at 105.9M scale):
#
#   1) dense_rwkv        : Standard FP/Dense RWKV       (`--preset 115m --dense-rwkv`)
#   2) no_spike_ternary  : Non-Spiking Ternary RWKV     (`--preset 115m --no-spike-ternary`)
#   3) terspike          : Standard TerSpike (ISN+1.58) (`--preset 115m`)
#
# Measures and aggregates into Markdown (`p0_ablation_105m_summary.md`) and JSON
# (`p0_ablation_105m_summary.json`):
#   - Fixed-window Val PPL (`--eval-ppl --no-cli-assist`)
#   - Firing rate (`fire`), weight zero ratio (`w_zero`), effective ops (`eff_ops`)
#   - Pure-model task success rate hook (`--no-cli-assist`)
#   - Inference throughput (`tok/s`), latency `p50` / `p95` (ms)
#   - Peak VRAM (MiB), average GPU wattage (W), and energy per token (`J/tok`) via `nvidia-smi`
#
# Usage:
#   # Dry-run (zero GPU allocation, zero checkpoint writes, exits 0):
#   bash scripts/run_p0_ablation_105m.sh --dry-run
#
#   # Live execution (when GPU is free):
#   bash scripts/run_p0_ablation_105m.sh \
#     --data-bin data/v2_edu_corpus.bin \
#     --tokenizer data/v2_bpe16k.json \
#     --steps 2000 \
#     --out-dir runs/p0_ablation_105m

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRY_RUN=0
ALLOW_SHARED_GPU=0
PRESET="115m"
DATA_BIN="${DATA_BIN:-data/v2_edu_corpus.bin}"
TOKENIZER="${TOKENIZER:-data/v2_bpe16k.json}"
OUT_DIR="${OUT_DIR:-runs/p0_ablation_105m}"
SNN_CLI="${SNN_CLI:-}"
STEPS="${STEPS:-2000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
SEQ_LEN="${SEQ_LEN:-1024}"
LR="${LR:-6e-4}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.1}"
LR_SCHEDULE="${LR_SCHEDULE:-wsd}"
WSD_DECAY_RATIO="${WSD_DECAY_RATIO:-0.2}"
EVAL_EVERY="${EVAL_EVERY:-250}"
EVAL_BATCHES="${EVAL_BATCHES:-10}"
EVAL_PPL_TOKENS="${EVAL_PPL_TOKENS:-2048}"
GEN_TOKENS="${GEN_TOKENS:-128}"
SEED="${SEED:-42}"
DEVICES="${DEVICES:-0}"
POLL_MS="${POLL_MS:-150}"
TASK_EVAL_CMD="${TASK_EVAL_CMD:-}"
PROMPT="${PROMPT:-Explain ownership and borrowing in Rust concisely:}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-bin|--train-bin|--data)
      DATA_BIN="$2"
      shift 2
      ;;
    --tokenizer)
      TOKENIZER="$2"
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
    --steps)
      STEPS="$2"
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
    --lr)
      LR="$2"
      shift 2
      ;;
    --min-lr-ratio)
      MIN_LR_RATIO="$2"
      shift 2
      ;;
    --lr-schedule)
      LR_SCHEDULE="$2"
      shift 2
      ;;
    --wsd-decay-ratio)
      WSD_DECAY_RATIO="$2"
      shift 2
      ;;
    --eval-every)
      EVAL_EVERY="$2"
      shift 2
      ;;
    --eval-batches)
      EVAL_BATCHES="$2"
      shift 2
      ;;
    --eval-ppl-tokens)
      EVAL_PPL_TOKENS="$2"
      shift 2
      ;;
    --gen-tokens|--max-tokens)
      GEN_TOKENS="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --devices)
      DEVICES="$2"
      shift 2
      ;;
    --poll-ms)
      POLL_MS="$2"
      shift 2
      ;;
    --task-eval-cmd)
      TASK_EVAL_CMD="$2"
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
Usage: bash scripts/run_p0_ablation_105m.sh [OPTIONS]

Runs the P0 3-way 105.9M controlled zero-from-scratch ablation (`--preset 115m`):
  1. dense_rwkv       : --preset 115m --dense-rwkv        (Standard FP/Dense RWKV)
  2. no_spike_ternary : --preset 115m --no-spike-ternary  (Non-Spiking Ternary RWKV)
  3. terspike         : --preset 115m                     (Standard TerSpike)

Options:
  --data-bin <PATH>          Shared pre-tokenized `.bin` or text corpus (default: data/v2_edu_corpus.bin)
  --tokenizer <PATH>         Shared BPE tokenizer JSON (default: data/v2_bpe16k.json)
  --out-dir <DIR>            Output directory for checkpoints, logs, & tables (default: runs/p0_ablation_105m)
  --snn-cli <PATH>           Explicit path to `snn-cli` binary
  --steps <N>                Identical optimizer step budget per arm (default: 2000)
  --batch-size <N>           Micro-batch size per GPU (default: 8)
  --grad-accum <N>           Gradient accumulation steps (default: 4)
  --seq-len <N>              Training sequence length (default: 1024)
  --lr <FLOAT>               Peak learning rate (default: 6e-4)
  --lr-schedule <cosine|wsd> LR schedule (default: wsd)
  --eval-every <N>           Periodic validation interval during training (default: 250)
  --eval-ppl-tokens <N>      Fixed validation token window for post-train PPL (default: 2048)
  --gen-tokens <N>           Decode tokens for pure-model throughput & J/tok benchmark (default: 128)
  --seed <N>                 Shared deterministic RNG seed across all 3 arms (default: 42)
  --devices <CSV>            GPU device list (default: 0)
  --poll-ms <N>              nvidia-smi telemetry polling interval in ms (default: 150)
  --task-eval-cmd <CMD>      Optional task-success evaluation hook (receives ABLATION_* env vars + --no-cli-assist)
  --allow-shared-gpu         Bypass active `snn-v2-500m-ddp.service` live-GPU safety guard
  --dry-run                  Print all planned commands & emit dry-run schema without touching GPU or checkpoints
  -h, --help                 Show this help message
EOF
      exit 0
      ;;
    *)
      echo "[run_p0_ablation_105m][ERROR] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if ! [[ "$STEPS" =~ ^[0-9]+$ ]] || [[ "$STEPS" -lt 1 ]]; then
  echo "[run_p0_ablation_105m][ERROR] --steps must be a positive integer, got '${STEPS}'" >&2
  exit 2
fi
if ! [[ "$POLL_MS" =~ ^[0-9]+$ ]] || [[ "$POLL_MS" -lt 20 ]]; then
  echo "[run_p0_ablation_105m][ERROR] --poll-ms must be an integer >= 20, got '${POLL_MS}'" >&2
  exit 2
fi

ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }
log_info() { echo "[p0_ablation_105m $(ts)] $*"; }
log_warn() { echo "[p0_ablation_105m $(ts)][WARN] $*" >&2; }
log_err()  { echo "[p0_ablation_105m $(ts)][ERROR] $*" >&2; }

resolve_snn_cli() {
  if [[ -n "$SNN_CLI" ]]; then
    printf '%s' "$SNN_CLI"
    return 0
  fi
  local candidates=(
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

# Live GPU protection guard (skipped in --dry-run)
if [[ "$DRY_RUN" -eq 0 && "$ALLOW_SHARED_GPU" -eq 0 ]]; then
  if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet snn-v2-500m-ddp.service; then
    log_err "snn-v2-500m-ddp.service is actively running on local GPUs! Aborting to protect 500M training."
    log_err "Wait until GPUs are free, run with --dry-run, or pass --allow-shared-gpu if intentional."
    exit 3
  fi
fi

DATA_FLAG="--data-bin"
if [[ "$DATA_BIN" != *.bin ]]; then
  DATA_FLAG="--data"
fi

PRIMARY_GPU_ID="${DEVICES%%,*}"
TOKENS_PER_STEP=$((BATCH_SIZE * GRAD_ACCUM * SEQ_LEN))
TOTAL_TOKENS=$((STEPS * TOKENS_PER_STEP))

ACTIVE_MON_PID=""
cleanup_monitor() {
  if [[ -n "$ACTIVE_MON_PID" ]]; then
    kill "$ACTIVE_MON_PID" >/dev/null 2>&1 || true
    wait "$ACTIVE_MON_PID" >/dev/null 2>&1 || true
    ACTIVE_MON_PID=""
  fi
}
trap cleanup_monitor EXIT INT TERM

start_gpu_telemetry_monitor() {
  local telem_csv="$1"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    return 0
  fi
  : > "$telem_csv"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -i "$PRIMARY_GPU_ID" \
      --query-gpu=power.draw,memory.used,utilization.gpu \
      --format=csv,noheader,nounits \
      -lms "$POLL_MS" \
      > "$telem_csv" 2>/dev/null &
    ACTIVE_MON_PID="$!"
  fi
}

stop_gpu_telemetry_monitor() {
  local telem_csv="$1"
  cleanup_monitor
  if [[ "$DRY_RUN" -eq 0 && -s "$telem_csv" ]]; then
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
        printf "%s\t%s\t%s", vram_s, pow_s, util_s;
      }
    ' "$telem_csv"
  else
    printf 'n/a\tn/a\tn/a'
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

pct_from_ratio() {
  local r="$1"
  awk -v x="$r" '
    BEGIN {
      if (x ~ /^[0-9]+(\.[0-9]+)?$/) printf "%.2f", (x + 0) * 100.0;
      else printf "n/a";
    }
  '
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

log_info "============================================================================"
log_info "TerSpike v2 — P0 105.9M 3-Way Controlled Zero-From-Scratch Ablation"
log_info "  snn_cli         : ${SNN_CLI_BIN}"
log_info "  preset          : ${PRESET} (~105.9M params, tied embeddings)"
log_info "  data_bin        : ${DATA_BIN}"
log_info "  tokenizer       : ${TOKENIZER}"
log_info "  budget          : steps=${STEPS}, bs=${BATCH_SIZE}x${GRAD_ACCUM}, seq=${SEQ_LEN} (${TOKENS_PER_STEP} tok/step, ${TOTAL_TOKENS} total tok)"
log_info "  lr / schedule   : lr=${LR}, sched=${LR_SCHEDULE}, min_ratio=${MIN_LR_RATIO}, seed=${SEED}"
log_info "  eval_ppl_window : ${EVAL_PPL_TOKENS} tokens (--no-cli-assist)"
log_info "  devices / poll  : devices=${DEVICES}, nvidia-smi poll=${POLL_MS}ms"
log_info "  out_dir         : ${OUT_DIR}"
log_info "  dry_run         : ${DRY_RUN}"
log_info "============================================================================"

if [[ "$DRY_RUN" -eq 0 ]]; then
  if [[ ! -f "$DATA_BIN" ]]; then
    log_err "Dataset not found at '${DATA_BIN}'. Pass --data-bin <path> or use --dry-run."
    exit 1
  fi
  if [[ ! -f "$TOKENIZER" ]]; then
    log_err "Tokenizer not found at '${TOKENIZER}'. Pass --tokenizer <path> or use --dry-run."
    exit 1
  fi
  mkdir -p "$OUT_DIR"
fi

# In --dry-run, do NOT create checkpoint directories; buffer summary table in memory/stdout
# (and only write files if OUT_DIR was explicitly created or in live mode).
SUMMARY_ROWS=()

run_ablation_arm() {
  local arm_id="$1"
  local arm_title="$2"
  local extra_flag="$3"

  local arm_dir="${OUT_DIR}/${arm_id}"
  local ckpt_dir="${arm_dir}/ckpt"
  local snnp_path="${arm_dir}/model.snnp"
  local vram_log="${arm_dir}/1_dry_run_vram.log"
  local train_log="${arm_dir}/2_train.log"
  local train_telem="${arm_dir}/2_train_gpu_telemetry.csv"
  local ppl_log="${arm_dir}/3_eval_ppl.log"
  local ppl_json="${arm_dir}/3_eval_ppl.json"
  local ppl_telem="${arm_dir}/3_eval_ppl_gpu_telemetry.csv"
  local infer_log="${arm_dir}/4_infer_bench.log"
  local infer_json="${arm_dir}/4_infer_bench.json"
  local infer_telem="${arm_dir}/4_infer_bench_gpu_telemetry.csv"
  local task_log="${arm_dir}/5_task_eval.log"
  local task_json="${arm_dir}/5_task_eval.json"

  local flag_desc="--preset ${PRESET}"
  local extra_args=()
  if [[ -n "$extra_flag" ]]; then
    flag_desc="--preset ${PRESET} ${extra_flag}"
    extra_args=("$extra_flag")
  fi

  local ddp_args=()
  if [[ "$DEVICES" == *,* ]]; then
    ddp_args=(--ddp-overlap --ddp-bf16-sync)
  fi

  if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$arm_dir" "$ckpt_dir"
  fi

  log_info "----------------------------------------------------------------------------"
  log_info "[Arm: ${arm_id}] ${arm_title} (${flag_desc})"
  log_info "----------------------------------------------------------------------------"

  # Step A: Analytical VRAM estimate (zero GPU allocation)
  run_or_plan "${arm_id}_vram" "$vram_log" \
    "$SNN_CLI_BIN" \
    --preset "$PRESET" "${extra_args[@]}" \
    --tokenizer "$TOKENIZER" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --seq-len "$SEQ_LEN" \
    --devices "$DEVICES" \
    --bf16 --grad-checkpoint --train-fast \
    --dry-run-vram

  # Step B: Controlled zero-from-scratch training + atomic .snnp export
  start_gpu_telemetry_monitor "$train_telem"
  run_or_plan "${arm_id}_train" "$train_log" \
    "$SNN_CLI_BIN" \
    "$DATA_FLAG" "$DATA_BIN" \
    --tokenizer "$TOKENIZER" \
    --preset "$PRESET" "${extra_args[@]}" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --seq-len "$SEQ_LEN" \
    --devices "$DEVICES" "${ddp_args[@]}" \
    --bf16 --grad-checkpoint --train-fast \
    --lr "$LR" --min-lr-ratio "$MIN_LR_RATIO" \
    --lr-schedule "$LR_SCHEDULE" --wsd-decay-ratio "$WSD_DECAY_RATIO" \
    --steps "$STEPS" --total-steps "$STEPS" \
    --eval-every "$EVAL_EVERY" --eval-batches "$EVAL_BATCHES" \
    --save-every "$STEPS" \
    --ckpt-dir "$ckpt_dir" \
    --export-packed "$snnp_path" \
    --seed "$SEED" \
    --profile-train
  local train_telem_out train_peak_vram train_avg_w _train_util
  train_telem_out="$(stop_gpu_telemetry_monitor "$train_telem")"
  IFS=$'\t' read -r train_peak_vram train_avg_w _train_util <<< "$train_telem_out"

  # Step C: Fixed-window Val PPL evaluation (--no-cli-assist)
  start_gpu_telemetry_monitor "$ppl_telem"
  run_or_plan "${arm_id}_eval_ppl" "$ppl_log" \
    "$SNN_CLI_BIN" --eval-ppl \
    --load-packed "$snnp_path" \
    --tokenizer "$TOKENIZER" \
    "$DATA_FLAG" "$DATA_BIN" \
    --eval-ppl-tokens "$EVAL_PPL_TOKENS" \
    --gpu-fast --profile-gpu \
    --no-cli-assist \
    --seed "$SEED" \
    --profile-json "$ppl_json"
  local _ppl_telem_out
  _ppl_telem_out="$(stop_gpu_telemetry_monitor "$ppl_telem")"

  # Step D: Pure-model Inference throughput & GPU Wattage / J/tok benchmark (--no-cli-assist)
  start_gpu_telemetry_monitor "$infer_telem"
  run_or_plan "${arm_id}_infer_bench" "$infer_log" \
    "$SNN_CLI_BIN" --generate \
    --load-packed "$snnp_path" \
    --tokenizer "$TOKENIZER" \
    --gpu-fast --profile-gpu \
    --no-cli-assist \
    --prompt "$PROMPT" \
    --max-tokens "$GEN_TOKENS" \
    --temperature 0.0 --top-k 0 \
    --seed "$SEED" \
    --profile-json "$infer_json"
  local infer_telem_out infer_peak_vram infer_avg_w infer_avg_util
  infer_telem_out="$(stop_gpu_telemetry_monitor "$infer_telem")"
  IFS=$'\t' read -r infer_peak_vram infer_avg_w infer_avg_util <<< "$infer_telem_out"

  # Step E: Task Success Rate Hook (strictly --no-cli-assist pure-model evaluation)
  local task_success="n/a"
  if [[ -n "$TASK_EVAL_CMD" ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      PLANNED_CMDS=$((PLANNED_CMDS + 1))
      printf '[DRY-RUN #%02d | %s_task_eval] ABLATION_ARM=%q ABLATION_SNNP=%q ABLATION_TOKENIZER=%q ABLATION_NO_CLI_ASSIST=1 ABLATION_OUT_JSON=%q bash -c %q\n' \
        "$PLANNED_CMDS" "$arm_id" "$arm_id" "$snnp_path" "$TOKENIZER" "$task_json" "$TASK_EVAL_CMD"
    else
      log_info "Running [${arm_id}_task_eval] hook -> ${task_log}"
      ABLATION_ARM="$arm_id" \
      ABLATION_SNNP="$snnp_path" \
      ABLATION_CKPT_DIR="$ckpt_dir" \
      ABLATION_TOKENIZER="$TOKENIZER" \
      ABLATION_NO_CLI_ASSIST="1" \
      ABLATION_OUT_JSON="$task_json" \
      bash -c "$TASK_EVAL_CMD" 2>&1 | tee "$task_log"
      task_success="$(extract_json_num "$task_json" "task_success_rate")"
      if [[ "$task_success" == "n/a" ]]; then
        task_success="$(extract_json_num "$task_json" "overall_score")"
      fi
    fi
  elif [[ -f "${REPO_ROOT}/eval/bench_64_sessions.py" ]]; then
    run_or_plan "${arm_id}_task_eval_pure" "$task_log" \
      python3 "${REPO_ROOT}/eval/bench_64_sessions.py" \
      --backend snn-cli \
      --conditions model_only \
      --session-counts 8 \
      --snn-cli "$SNN_CLI_BIN" \
      --model-snnp "$snnp_path" \
      --tokenizer "$TOKENIZER" \
      --snn-exec-mode gpu-fast \
      --gpu-power-mode nvidia-smi \
      --gpu-index "$PRIMARY_GPU_ID" \
      --seed "$SEED" \
      --out-json "$task_json"
    if [[ "$DRY_RUN" -eq 0 && -s "$task_json" ]]; then
      task_success="$(extract_json_num "$task_json" "task_success_rate")"
      if [[ "$task_success" == "n/a" ]]; then
        task_success="$(extract_json_num "$task_json" "latest_value_exact_match_rate")"
      fi
    fi
  else
    run_or_plan "${arm_id}_task_eval_hook" "$task_log" \
      "$SNN_CLI_BIN" --generate \
      --load-packed "$snnp_path" \
      --tokenizer "$TOKENIZER" \
      --gpu-fast --no-cli-assist \
      --prompt "Task verification (pure-model --no-cli-assist): What is 17 * 23? Answer:" \
      --max-tokens 32 --temperature 0.0 --top-k 0 --seed "$SEED"
  fi

  if [[ "$DRY_RUN" -eq 0 ]]; then
    local val_ppl fire_pct w_zero_pct eff_ops_pct tok_s p50_ms p95_ms j_tok
    val_ppl="$(extract_json_num "$ppl_json" "eval_ppl")"
    fire_pct="$(pct_from_ratio "$(extract_json_num "$ppl_json" "avg_fire_rate")")"
    w_zero_pct="$(pct_from_ratio "$(extract_json_num "$ppl_json" "avg_w_zero")")"
    eff_ops_pct="$(pct_from_ratio "$(extract_json_num "$ppl_json" "eff_ops")")"
    tok_s="$(extract_json_num "$infer_json" "tokens_per_sec")"
    p50_ms="$(extract_json_num "$infer_json" "latency_p50_ms")"
    p95_ms="$(extract_json_num "$infer_json" "latency_p95_ms")"
    j_tok="$(compute_j_per_tok "$infer_avg_w" "$tok_s")"
    SUMMARY_ROWS+=("${arm_id}"$'\t'"${arm_title}"$'\t'"${flag_desc}"$'\t'"${val_ppl}"$'\t'"${fire_pct}"$'\t'"${w_zero_pct}"$'\t'"${eff_ops_pct}"$'\t'"${task_success}"$'\t'"${tok_s}"$'\t'"${p50_ms}"$'\t'"${p95_ms}"$'\t'"${infer_avg_w}"$'\t'"${j_tok}"$'\t'"${infer_peak_vram}"$'\t'"${train_peak_vram}"$'\t'"${train_avg_w}")
  else
    SUMMARY_ROWS+=("${arm_id}"$'\t'"${arm_title}"$'\t'"${flag_desc}"$'\t'"dry-run"$'\t'"dry-run"$'\t'"dry-run"$'\t'"dry-run"$'\t'"dry-run"$'\t'"dry-run"$'\t'"dry-run"$'\t'"dry-run"$'\t'"dry-run"$'\t'"dry-run"$'\t'"dry-run"$'\t'"dry-run"$'\t'"dry-run")
  fi
}

# Execute the 3 controlled 105.9M ablation arms:
run_ablation_arm "1_dense_rwkv"       "Standard FP/Dense RWKV"     "--dense-rwkv"
run_ablation_arm "2_no_spike_ternary" "Non-Spiking Ternary RWKV"   "--no-spike-ternary"
run_ablation_arm "3_terspike"         "Standard TerSpike"          ""

# ===========================================================================
# Emit Aggregated Markdown & JSON Comparison Table
# ===========================================================================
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

render_markdown() {
  echo "# TerSpike v2 — P0 105.9M 3-Way Zero-Training Ablation Summary"
  echo ""
  echo "- **Preset**: \`${PRESET}\` (~105.9M params, tied embeddings)"
  echo "- **Dataset**: \`${DATA_BIN}\`"
  echo "- **Tokenizer**: \`${TOKENIZER}\`"
  echo "- **Budget**: \`${STEPS}\` steps x \`${TOKENS_PER_STEP}\` tok/step = \`${TOTAL_TOKENS}\` tokens (\`seed=${SEED}\`)"
  echo "- **Pure-Model Evaluation**: \`--no-cli-assist\` enforced on Val PPL, inference benchmark, and task hook"
  echo "- **Telemetry**: \`nvidia-smi\` @ \`${POLL_MS}ms\` (\`power.draw, memory.used, utilization.gpu\`)"
  echo "- **Dry Run**: \`${DRY_RUN}\` (\`${PLANNED_CMDS}\` planned commands)"
  echo ""
  echo "| Arm | Condition | CLI Flags | Fixed Val PPL | Fire (%) | w_zero (%) | eff_ops (%) | Task Success (--no-cli-assist) | Decode tok/s | p50 (ms) | p95 (ms) | Avg GPU W | Energy (J/tok) | Infer Peak VRAM (MiB) | Train Peak VRAM (MiB) |"
  echo "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
  local row
  for row in "${SUMMARY_ROWS[@]}"; do
    IFS=$'\t' read -r arm title flags ppl fire wz eops task ts p50 p95 pw jt ivram tvram _tw <<< "$row"
    printf '| `%s` | %s | `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n' \
      "$arm" "$title" "$flags" "$ppl" "$fire" "$wz" "$eops" "$task" "$ts" "$p50" "$p95" "$pw" "$jt" "$ivram" "$tvram"
  done
}

render_json() {
  printf '{\n'
  printf '  "experiment": "p0_ablation_105m_3way",\n'
  printf '  "preset": "%s",\n' "$(json_escape "$PRESET")"
  printf '  "target_params_m": 105.9,\n'
  printf '  "data_bin": "%s",\n' "$(json_escape "$DATA_BIN")"
  printf '  "tokenizer": "%s",\n' "$(json_escape "$TOKENIZER")"
  printf '  "seed": %s,\n' "$SEED"
  printf '  "steps": %s,\n' "$STEPS"
  printf '  "tokens_per_step": %s,\n' "$TOKENS_PER_STEP"
  printf '  "total_tokens": %s,\n' "$TOTAL_TOKENS"
  printf '  "eval_ppl_tokens": %s,\n' "$EVAL_PPL_TOKENS"
  printf '  "no_cli_assist": true,\n'
  printf '  "dry_run": %s,\n' "$([[ "$DRY_RUN" -eq 1 ]] && echo true || echo false)"
  printf '  "planned_commands": %s,\n' "$PLANNED_CMDS"
  printf '  "arms": [\n'
  local first=1 row
  for row in "${SUMMARY_ROWS[@]}"; do
    IFS=$'\t' read -r arm title flags ppl fire wz eops task ts p50 p95 pw jt ivram tvram tw <<< "$row"
    [[ "$first" -eq 0 ]] && printf ',\n'
    first=0
    printf '    {"arm": %s, "condition": %s, "cli_flags": %s, "fixed_val_ppl": %s, "fire_rate_pct": %s, "w_zero_pct": %s, "eff_ops_pct": %s, "task_success_no_cli_assist": %s, "decode_tok_s": %s, "latency_p50_ms": %s, "latency_p95_ms": %s, "infer_avg_gpu_w": %s, "energy_j_per_tok": %s, "infer_peak_vram_mib": %s, "train_peak_vram_mib": %s, "train_avg_gpu_w": %s}' \
      "$(json_val "$arm")" "$(json_val "$title")" "$(json_val "$flags")" "$(json_val "$ppl")" \
      "$(json_val "$fire")" "$(json_val "$wz")" "$(json_val "$eops")" "$(json_val "$task")" \
      "$(json_val "$ts")" "$(json_val "$p50")" "$(json_val "$p95")" "$(json_val "$pw")" \
      "$(json_val "$jt")" "$(json_val "$ivram")" "$(json_val "$tvram")" "$(json_val "$tw")"
  done
  printf '\n  ]\n}\n'
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_info "Dry-run complete: ${PLANNED_CMDS} commands validated cleanly (0 GPU allocations, 0 checkpoint directories created)."
  echo ""
  render_markdown
else
  SUMMARY_MD="${OUT_DIR}/p0_ablation_105m_summary.md"
  SUMMARY_JSON="${OUT_DIR}/p0_ablation_105m_summary.json"
  render_markdown > "$SUMMARY_MD"
  render_json > "$SUMMARY_JSON"
  log_info "P0 105.9M 3-way ablation complete! Reports written to:"
  log_info "  Markdown: ${SUMMARY_MD}"
  log_info "  JSON    : ${SUMMARY_JSON}"
  cat "$SUMMARY_MD"
fi
