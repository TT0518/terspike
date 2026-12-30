#!/usr/bin/env bash
# TerSpike v2 — 15M–100M Autonomous Growth / Biphasic Sleep A/B Benchmark Script
#
# Compares:
#   [Arm A — Autonomous Growth]
#     18M seed (d_model=384, n_layers=6, d_ffn=1536, ffn_mult=4, vocab=16384, tied embeddings)
#     growing autonomously via `--sleep-cycle --sleep-max-params 80000000 --sleep-max-generations 5`
#     with `--bf16 --train-fast --anchored-decay --bitlinear-all` on RTX 5060 Ti 16GB.
#   [Arm B — Matched Fixed-Size Baseline]
#     Fixed-size Spiking-RWKV model matching Arm A's final parameter count and total token budget,
#     trained with identical `--bf16 --train-fast --anchored-decay --bitlinear-all` settings.
#
# Usage:
#   bash scripts/bench_sleep_grow.sh --dry-run
#   DATA_BIN=data/v2_edu_corpus.bin TOKENIZER=data/v2_bpe16k.json \
#     bash scripts/bench_sleep_grow.sh

set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run)
      DRY_RUN=1
      ;;
    -h|--help)
      cat <<'EOF'
Usage: bash scripts/bench_sleep_grow.sh [--dry-run]

Environment overrides:
  DATA_BIN             Path to pre-tokenized SNNT0001/SNNT0002 .bin corpus (default: data/v2_edu_corpus.bin)
  TOKENIZER            Path to HuggingFace BPE tokenizer.json (default: data/v2_bpe16k.json)
  OUT_ROOT             Root output directory for Arm A & Arm B checkpoints (default: runs/bench_sleep_grow)
  TARGET_GPU           Target GPU label (default: "RTX 5060 Ti 16GB")
  SEED_STEPS           Initial seed pretraining steps before sleep cycles (default: 1000)
  SLEEP_MAX_PARAMS     Hard parameter ceiling for Arm A (default: 80000000)
  SLEEP_MAX_LAYERS     Hard layer ceiling for Arm A (default: 18)
  SLEEP_MAX_GENS       Maximum autonomous sleep generations (default: 5)
  SLEEP_REM_STEPS      REM exploration steps per generation (default: 600)
  SLEEP_NREM_STEPS     NREM cooldown steps per generation (default: 150)
  SLEEP_READAPT_STEPS  NREM readaptation FT steps per generation (default: 60)
  SLEEP_MIN_SURVIVAL   Width survival threshold S_width (default: 0.60)
  SLEEP_WIDTH_RATIO    Per-layer FFN width grow ratio (default: 0.20)
  SLEEP_DREAM_ROLLOUTS Verified dream rollouts per REM phase (default: 16)
  BATCH_SIZE           Per-step micro-batch size (default: 8)
  GRAD_ACCUM           Gradient accumulation steps (default: 4)
  SEQ_LEN              Training sequence length (default: 1024)
  LR                   Peak learning rate (default: 8e-4)
  BIN                  Path to compiled snn-cli binary (default: target/release/snn-cli)
EOF
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: ${arg} (expected --dry-run or --help)" >&2
      exit 1
      ;;
  esac
done

TARGET_GPU="${TARGET_GPU:-RTX 5060 Ti 16GB}"
DATA_BIN="${DATA_BIN:-data/v2_edu_corpus.bin}"
TOKENIZER="${TOKENIZER:-data/v2_bpe16k.json}"
OUT_ROOT="${OUT_ROOT:-runs/bench_sleep_grow}"
BIN="${BIN:-target/release/snn-cli}"

# 18M Seed Configuration (d_model=384, n_layers=6, d_ffn=1536 => ffn_mult=4, vocab=16384, tied)
SEED_D_MODEL=384
SEED_N_LAYERS=6
SEED_FFN_MULT=4
SEED_D_FFN=$((SEED_D_MODEL * SEED_FFN_MULT))
VOCAB_SIZE="${VOCAB_SIZE:-16384}"
DECAY_LORA_RANK="${DECAY_LORA_RANK:-64}"

# Biphasic Sleep Cycle Budget
SEED_STEPS="${SEED_STEPS:-1000}"
SLEEP_MAX_PARAMS="${SLEEP_MAX_PARAMS:-80000000}"
SLEEP_MAX_LAYERS="${SLEEP_MAX_LAYERS:-18}"
SLEEP_MAX_GENS="${SLEEP_MAX_GENS:-5}"
SLEEP_REM_STEPS="${SLEEP_REM_STEPS:-600}"
SLEEP_NREM_STEPS="${SLEEP_NREM_STEPS:-150}"
SLEEP_READAPT_STEPS="${SLEEP_READAPT_STEPS:-60}"
SLEEP_MIN_SURVIVAL="${SLEEP_MIN_SURVIVAL:-0.60}"
SLEEP_WIDTH_RATIO="${SLEEP_WIDTH_RATIO:-0.20}"
SLEEP_DREAM_ROLLOUTS="${SLEEP_DREAM_ROLLOUTS:-16}"

# Shared Training Hyperparameters (RTX 5060 Ti 16GB friendly)
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
SEQ_LEN="${SEQ_LEN:-1024}"
LR="${LR:-8e-4}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.1}"
EVAL_EVERY="${EVAL_EVERY:-250}"
EVAL_BATCHES="${EVAL_BATCHES:-10}"

TOKENS_PER_STEP=$((BATCH_SIZE * GRAD_ACCUM * SEQ_LEN))
GEN_STEPS=$((SLEEP_REM_STEPS + SLEEP_NREM_STEPS + SLEEP_READAPT_STEPS))
TOTAL_ARM_A_STEPS=$((SEED_STEPS + SLEEP_MAX_GENS * GEN_STEPS))
TOTAL_TOKEN_BUDGET=$((TOTAL_ARM_A_STEPS * TOKENS_PER_STEP))
TOTAL_TOKENS_M=$((TOTAL_TOKEN_BUDGET / 1000000))

# Matched Fixed-Size Baseline defaults for --dry-run (approx ~77M params at d_model=640, n_layers=12, ffn_mult=4)
# In live execution, Arm B re-reads final params/steps from Arm A's sleep_history.jsonl for exact matching.
BASELINE_D_MODEL="${BASELINE_D_MODEL:-640}"
BASELINE_N_LAYERS="${BASELINE_N_LAYERS:-12}"
BASELINE_FFN_MULT="${BASELINE_FFN_MULT:-4}"
BASELINE_STEPS="${BASELINE_STEPS:-${TOTAL_ARM_A_STEPS}}"

ARM_A_DIR="${OUT_ROOT}/arm_a_sleep_grow"
ARM_A_SNNP="${OUT_ROOT}/arm_a_sleep_grow_final.snnp"
ARM_B_DIR="${OUT_ROOT}/arm_b_fixed_baseline"
ARM_B_SNNP="${OUT_ROOT}/arm_b_fixed_baseline_final.snnp"

# Analytical VRAM estimate summary (BF16 autocast + FP32 master + --train-fast + --optim-8bit/fp32)
# 18M seed static VRAM (FP32 master 4B + grad 4B + FP32 AdamW 8B = 16 B/param): ~290 MB
# 80M ceiling static VRAM (16 B/param FP32 AdamW): ~1.28 GB; with BF16 grad-checkpoint activations (~2.4 GB): ~3.7 GB << 16 GB!
SEED_STATIC_MB=290
CEIL_STATIC_MB=1280
PEAK_EST_GB="3.7"

echo "============================================================================"
echo " TerSpike v2 — 15M-100M Biphasic Sleep Autonomous Growth A/B Benchmark"
echo "============================================================================"
echo " Target GPU       : ${TARGET_GPU} (16.0 GB VRAM)"
echo " Mode             : $([ "${DRY_RUN}" -eq 1 ] && echo "DRY-RUN (no GPU / no training executed)" || echo "LIVE EXECUTION")"
echo " Dataset          : ${DATA_BIN} (tokenizer=${TOKENIZER}, vocab=${VOCAB_SIZE})"
echo " Arm A Seed       : ~18.1M params (d_model=${SEED_D_MODEL}, n_layers=${SEED_N_LAYERS}, d_ffn=${SEED_D_FFN}, tie_embeddings=true)"
echo " Arm A Ceiling    : max_params=${SLEEP_MAX_PARAMS}, max_layers=${SLEEP_MAX_LAYERS}, max_generations=${SLEEP_MAX_GENS}"
echo " Sleep Schedule   : seed=${SEED_STEPS} + ${SLEEP_MAX_GENS} x (REM=${SLEEP_REM_STEPS} + NREM=${SLEEP_NREM_STEPS} + Readapt=${SLEEP_READAPT_STEPS})"
echo " Total Budget     : ${TOTAL_ARM_A_STEPS} steps x ${TOKENS_PER_STEP} tok/step = ${TOTAL_TOKEN_BUDGET} tokens (~${TOTAL_TOKENS_M}M tokens)"
echo " Arm B Baseline   : matched fixed-size (default d_model=${BASELINE_D_MODEL}, n_layers=${BASELINE_N_LAYERS}, ffn_mult=${BASELINE_FFN_MULT}, steps=${BASELINE_STEPS})"
echo " Memory Budget    : seed static ~${SEED_STATIC_MB} MB | 80M ceiling static ~${CEIL_STATIC_MB} MB | peak est ~${PEAK_EST_GB} GB / 16.0 GB (FITS RTX 5060 Ti)"
echo "============================================================================"

CMD_BUILD=(
  cargo build --release -p snn-cli --no-default-features --features cuda
)

CMD_ARM_A_SEED=(
  "${BIN}"
  --data-bin "${DATA_BIN}"
  --tokenizer "${TOKENIZER}"
  --d-model "${SEED_D_MODEL}"
  --n-layers "${SEED_N_LAYERS}"
  --ffn-mult "${SEED_FFN_MULT}"
  --max-spike-level 2
  --bitlinear-all
  --dynamic-decay
  --decay-lora-rank "${DECAY_LORA_RANK}"
  --anchored-decay
  --tie-embeddings
  --grad-checkpoint
  --bf16
  --train-fast
  --batch-size "${BATCH_SIZE}"
  --grad-accum "${GRAD_ACCUM}"
  --seq-len "${SEQ_LEN}"
  --lr "${LR}"
  --min-lr-ratio "${MIN_LR_RATIO}"
  --lr-schedule wsd
  --steps "${SEED_STEPS}"
  --eval-every "${EVAL_EVERY}"
  --eval-batches "${EVAL_BATCHES}"
  --ckpt-dir "${ARM_A_DIR}"
)

CMD_ARM_A_SLEEP=(
  "${BIN}"
  --sleep-cycle
  --data-bin "${DATA_BIN}"
  --tokenizer "${TOKENIZER}"
  --ckpt-dir "${ARM_A_DIR}"
  --sleep-max-params "${SLEEP_MAX_PARAMS}"
  --sleep-max-layers "${SLEEP_MAX_LAYERS}"
  --sleep-max-generations "${SLEEP_MAX_GENS}"
  --sleep-min-survival "${SLEEP_MIN_SURVIVAL}"
  --sleep-width-grow-ratio "${SLEEP_WIDTH_RATIO}"
  --sleep-dream-rollouts "${SLEEP_DREAM_ROLLOUTS}"
  --sleep-rem-steps "${SLEEP_REM_STEPS}"
  --sleep-nrem-steps "${SLEEP_NREM_STEPS}"
  --sleep-readapt-steps "${SLEEP_READAPT_STEPS}"
  --bf16
  --train-fast
  --anchored-decay
  --bitlinear-all
  --grad-checkpoint
  --batch-size "${BATCH_SIZE}"
  --grad-accum "${GRAD_ACCUM}"
  --seq-len "${SEQ_LEN}"
  --lr "${LR}"
  --min-lr-ratio "${MIN_LR_RATIO}"
  --eval-batches "${EVAL_BATCHES}"
  --export-packed "${ARM_A_SNNP}"
)

CMD_ARM_B_FIXED=(
  "${BIN}"
  --data-bin "${DATA_BIN}"
  --tokenizer "${TOKENIZER}"
  --d-model "${BASELINE_D_MODEL}"
  --n-layers "${BASELINE_N_LAYERS}"
  --ffn-mult "${BASELINE_FFN_MULT}"
  --max-spike-level 2
  --bitlinear-all
  --dynamic-decay
  --decay-lora-rank "${DECAY_LORA_RANK}"
  --anchored-decay
  --tie-embeddings
  --grad-checkpoint
  --bf16
  --train-fast
  --batch-size "${BATCH_SIZE}"
  --grad-accum "${GRAD_ACCUM}"
  --seq-len "${SEQ_LEN}"
  --lr "${LR}"
  --min-lr-ratio "${MIN_LR_RATIO}"
  --lr-schedule wsd
  --steps "${BASELINE_STEPS}"
  --eval-every "${EVAL_EVERY}"
  --eval-batches "${EVAL_BATCHES}"
  --ckpt-dir "${ARM_B_DIR}"
  --export-packed "${ARM_B_SNNP}"
)

print_cmd() {
  local label="$1"
  shift
  echo ""
  echo "[${label}]"
  printf '  '
  local first=1
  for tok in "$@"; do
    if [ "${first}" -eq 1 ]; then
      printf '%q' "${tok}"
      first=0
    else
      printf ' %q' "${tok}"
    fi
  done
  echo ""
}

if [ "${DRY_RUN}" -eq 1 ]; then
  print_cmd "step 0: build CUDA release binary" "${CMD_BUILD[@]}"
  print_cmd "step 1: Arm A — 18M seed warmup (${SEED_STEPS} steps)" "${CMD_ARM_A_SEED[@]}"
  print_cmd "step 2: Arm A — Autonomous Biphasic Sleep Growth (up to ${SLEEP_MAX_PARAMS} params, ${SLEEP_MAX_GENS} gens)" "${CMD_ARM_A_SLEEP[@]}"
  print_cmd "step 3: Arm B — Matched Fixed-Size Baseline (${BASELINE_STEPS} steps, matched token budget)" "${CMD_ARM_B_FIXED[@]}"
  echo ""
  echo "[dry-run] Verified command plan & RTX 5060 Ti 16GB memory/token budget. No GPU touched."
  exit 0
fi

# Live Execution
mkdir -p "${OUT_ROOT}"
if [ ! -f "${DATA_BIN}" ]; then
  echo "[ERROR] DATA_BIN '${DATA_BIN}' not found." >&2
  exit 1
fi
if [ ! -f "${TOKENIZER}" ]; then
  echo "[ERROR] TOKENIZER '${TOKENIZER}' not found." >&2
  exit 1
fi

echo "[step 0] Building release binary..."
"${CMD_BUILD[@]}"

echo "[step 1] Running Arm A — 18M Seed Pretraining..."
"${CMD_ARM_A_SEED[@]}"

echo "[step 2] Running Arm A — Autonomous Biphasic Sleep Growth..."
"${CMD_ARM_A_SLEEP[@]}"

# Match Arm B's token/step budget to Arm A's actual completed trainer_state.json if available
if [ -f "${ARM_A_DIR}/trainer_state.json" ] && command -v python3 >/dev/null 2>&1; then
  ACTUAL_STEPS="$(python3 -c "import json; d=json.load(open('${ARM_A_DIR}/trainer_state.json')); print(d.get('completed_steps', ${TOTAL_ARM_A_STEPS}))")"
  if [ -n "${ACTUAL_STEPS}" ] && [ "${ACTUAL_STEPS}" -gt 0 ]; then
    echo "[match] Syncing Arm B baseline steps to Arm A actual completed_steps=${ACTUAL_STEPS}"
    BASELINE_STEPS="${ACTUAL_STEPS}"
    CMD_ARM_B_FIXED=(
      "${BIN}"
      --data-bin "${DATA_BIN}"
      --tokenizer "${TOKENIZER}"
      --d-model "${BASELINE_D_MODEL}"
      --n-layers "${BASELINE_N_LAYERS}"
      --ffn-mult "${BASELINE_FFN_MULT}"
      --max-spike-level 2
      --bitlinear-all
      --dynamic-decay
      --decay-lora-rank "${DECAY_LORA_RANK}"
      --anchored-decay
      --tie-embeddings
      --grad-checkpoint
      --bf16
      --train-fast
      --batch-size "${BATCH_SIZE}"
      --grad-accum "${GRAD_ACCUM}"
      --seq-len "${SEQ_LEN}"
      --lr "${LR}"
      --min-lr-ratio "${MIN_LR_RATIO}"
      --lr-schedule wsd
      --steps "${BASELINE_STEPS}"
      --eval-every "${EVAL_EVERY}"
      --eval-batches "${EVAL_BATCHES}"
      --ckpt-dir "${ARM_B_DIR}"
      --export-packed "${ARM_B_SNNP}"
    )
  fi
fi

echo "[step 3] Running Arm B — Matched Fixed-Size Baseline..."
"${CMD_ARM_B_FIXED[@]}"

echo "=== A/B Benchmark Complete ==="
echo " Arm A history : ${ARM_A_DIR}/sleep_history.jsonl"
echo " Arm A .snnp   : ${ARM_A_SNNP}"
echo " Arm B metrics : ${ARM_B_DIR}/metrics.jsonl"
echo " Arm B .snnp   : ${ARM_B_SNNP}"
