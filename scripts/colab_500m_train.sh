#!/usr/bin/env bash
# TerSpike v2 — Colab A100 (40GB / 80GB) Zero-From-Scratch Pretraining Launcher
# Supports Task 8 Milestone 1 (500M) and Milestone 2 (1.5B) with:
#   - BF16 Mixed Precision Autocast (--precision bf16; master weights & AdamW in FP32)
#   - Block-level Gradient Checkpointing (--grad-checkpoint)
#   - Warmup-Stable-Decay LR schedule (--lr-schedule wsd --wsd-decay-ratio 0.2)
#   - Full-Block BitNet b1.58 (--bitlinear-all)
#   - RWKV-6 Dynamic Decay (--dynamic-decay) + Anchored Multiscale Decay (--anchored-decay) + Weight Tying (--tie-embeddings)
#   - Automatic --resume on restart, time_decay_raw diagnostics, and --export-hf bundle
#
# Usage:
#   SCALE=500m DATA_BIN=/content/drive/MyDrive/terspike/v2_edu.bin \
#     TOKENIZER=/content/drive/MyDrive/terspike/v2_bpe16k.json \
#     CKPT_DIR=/content/drive/MyDrive/terspike/ckpt_500m \
#     bash scripts/colab_500m_train.sh
#
#   SCALE=1.5b TOTAL_STEPS=100000 bash scripts/colab_500m_train.sh

set -euo pipefail

SCALE="${SCALE:-500m}"
DATA_TEXT="${DATA_TEXT:-data/v2_edu_corpus.txt}"
DATA_BIN="${DATA_BIN:-data/v2_edu_corpus.bin}"
TOKENIZER="${TOKENIZER:-data/v2_bpe16k.json}"
VOCAB_SIZE="${VOCAB_SIZE:-16384}"
CKPT_DIR="${CKPT_DIR:-checkpoints_${SCALE}}"
HF_OUT="${HF_OUT:-hf_release_${SCALE}}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"

case "${SCALE}" in
  500m|500M)
    D_MODEL="${D_MODEL:-1280}"
    N_LAYERS="${N_LAYERS:-24}"
    FFN_MULT="${FFN_MULT:-4}"
    SEQ_LEN="${SEQ_LEN:-1024}"
    BATCH_SIZE="${BATCH_SIZE:-4}"
    GRAD_ACCUM="${GRAD_ACCUM:-8}"
    LR="${LR:-6e-4}"
    TOTAL_STEPS="${TOTAL_STEPS:-60000}"
    WARMUP_STEPS="${WARMUP_STEPS:-1000}"
    ;;
  1.5b|1.5B)
    D_MODEL="${D_MODEL:-2048}"
    N_LAYERS="${N_LAYERS:-24}"
    FFN_MULT="${FFN_MULT:-4}"
    SEQ_LEN="${SEQ_LEN:-1024}"
    BATCH_SIZE="${BATCH_SIZE:-2}"
    GRAD_ACCUM="${GRAD_ACCUM:-16}"
    LR="${LR:-4e-4}"
    TOTAL_STEPS="${TOTAL_STEPS:-100000}"
    WARMUP_STEPS="${WARMUP_STEPS:-2000}"
    ;;
  dense500m)
    # Task 8 Milestone 1 dense RWKV baseline ablation
    D_MODEL="${D_MODEL:-1280}"
    N_LAYERS="${N_LAYERS:-24}"
    FFN_MULT="${FFN_MULT:-4}"
    SEQ_LEN="${SEQ_LEN:-1024}"
    BATCH_SIZE="${BATCH_SIZE:-4}"
    GRAD_ACCUM="${GRAD_ACCUM:-8}"
    LR="${LR:-6e-4}"
    TOTAL_STEPS="${TOTAL_STEPS:-60000}"
    WARMUP_STEPS="${WARMUP_STEPS:-1000}"
    EXTRA_FLAGS="--dense-rwkv ${EXTRA_FLAGS}"
    ;;
  *)
    echo "[ERROR] Unsupported SCALE='${SCALE}'. Use 500m, 1.5b, or dense500m." >&2
    exit 1
    ;;
esac

STEPS_PER_RUN="${STEPS_PER_RUN:-${TOTAL_STEPS}}"
PRECISION="${PRECISION:-bf16}"
WSD_DECAY_RATIO="${WSD_DECAY_RATIO:-0.2}"
EVAL_EVERY="${EVAL_EVERY:-500}"
SAVE_EVERY="${SAVE_EVERY:-1000}"
DECAY_LORA_RANK="${DECAY_LORA_RANK:-64}"

echo "=== TerSpike v2 Colab A100 Launcher (SCALE=${SCALE}) ==="
echo "d_model=${D_MODEL} n_layers=${N_LAYERS} ffn_mult=${FFN_MULT} seq_len=${SEQ_LEN} bs=${BATCH_SIZE}x${GRAD_ACCUM} precision=${PRECISION}"
echo "lr=${LR} total_steps=${TOTAL_STEPS} steps_per_run=${STEPS_PER_RUN} wsd_decay_ratio=${WSD_DECAY_RATIO}"
echo "ckpt_dir=${CKPT_DIR} data_bin=${DATA_BIN} tokenizer=${TOKENIZER}"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

# 1. Build snn-cli with CUDA feature
cargo build --release -p snn-cli --no-default-features --features cuda
BIN="target/release/snn-cli"

# 2. Train ByteLevel BPE tokenizer (with all 10 chat/think/harness control tokens) if missing
if [ ! -f "${TOKENIZER}" ]; then
  if [ ! -f "${DATA_TEXT}" ]; then
    echo "[ERROR] Neither TOKENIZER (${TOKENIZER}) nor DATA_TEXT (${DATA_TEXT}) exists." >&2
    echo "Run: python3 scripts/prepare_v2_edu_corpus.py --out ${DATA_TEXT} --target-mb 4096" >&2
    exit 1
  fi
  echo "[step] training BPE tokenizer -> ${TOKENIZER}"
  "${BIN}" --train-tokenizer \
    --data "${DATA_TEXT}" \
    --vocab-size "${VOCAB_SIZE}" \
    --min-frequency 2 \
    --train-tokenizer-max-mb 128 \
    --out "${TOKENIZER}"
fi

# 3. Pre-tokenize corpus into fast SNNT0001 .bin dataset if missing
if [ ! -f "${DATA_BIN}" ]; then
  echo "[step] preparing binary dataset -> ${DATA_BIN}"
  "${BIN}" --prepare-data \
    --data "${DATA_TEXT}" \
    --tokenizer "${TOKENIZER}" \
    --out "${DATA_BIN}"
fi

# 4. Launch fresh or auto-resumed WSD + Gradient-Checkpointed training
RESUME_FLAG=""
if [ -f "${CKPT_DIR}/latest.safetensors" ] && [ -f "${CKPT_DIR}/config.json" ]; then
  echo "[step] existing checkpoint found in ${CKPT_DIR} -> enabling --resume"
  RESUME_FLAG="--resume"
fi

# shellcheck disable=SC2086
"${BIN}" \
  ${RESUME_FLAG} \
  --data-bin "${DATA_BIN}" \
  --tokenizer "${TOKENIZER}" \
  --ckpt-dir "${CKPT_DIR}" \
  --d-model "${D_MODEL}" \
  --n-layers "${N_LAYERS}" \
  --ffn-mult "${FFN_MULT}" \
  --seq-len "${SEQ_LEN}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --lr "${LR}" \
  --lr-schedule wsd \
  --wsd-decay-ratio "${WSD_DECAY_RATIO}" \
  --warmup-steps "${WARMUP_STEPS}" \
  --total-steps "${TOTAL_STEPS}" \
  --steps "${STEPS_PER_RUN}" \
  --min-lr-ratio 0.1 \
  --grad-clip 1.0 \
  --bitlinear-all \
  --dynamic-decay \
  --decay-lora-rank "${DECAY_LORA_RANK}" \
  --anchored-decay \
  --tie-embeddings \
  --grad-checkpoint \
  --precision "${PRECISION}" \
  --eval-every "${EVAL_EVERY}" \
  --save-every "${SAVE_EVERY}" \
  --sample-prompt "Rustの所有権システムとは、" \
  ${EXTRA_FLAGS}

# 5. Diagnose time_decay_raw half-life survival & export HF release bundle
"${BIN}" --diagnose-decay \
  --ckpt-dir "${CKPT_DIR}" \
  --diagnose-json "${CKPT_DIR}/decay_diagnostics.json"

"${BIN}" --export-hf "${HF_OUT}" \
  --ckpt-dir "${CKPT_DIR}" \
  --tokenizer "${TOKENIZER}"

echo "=== Completed SCALE=${SCALE} -> ${HF_OUT} ==="
