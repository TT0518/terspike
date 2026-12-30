#!/usr/bin/env bash
# TerSpike v2 — Production 500M Pretraining Launch Runbook (Colab L4/A100 & Vast.ai)
#
# Model preset : 500m (493.47M params, d_model=1280, n_layers=22, ffn_mult=4, rank=64, vocab=16384)
# Core flags   : --preset 500m --bf16 --grad-checkpoint --bitlinear-all
#                --dynamic-decay --anchored-decay --tie-embeddings
# Analytical VRAM (`snn-cli --dry-run-vram`, BF16 + GC, seq_len=1024):
#   - bs=4  : 11.07 GiB (L4 24GB ~11.4 GiB headroom | A100 40GB ~27.9 GiB | A100 80GB ~67.4 GiB)
#   - bs=8  : 12.70 GiB (L4 24GB  ~9.8 GiB headroom | A100 40GB ~26.3 GiB | A100 80GB ~65.8 GiB)
#   - bs=16 : 15.97 GiB (L4 24GB  ~6.5 GiB headroom | A100 40GB ~23.0 GiB | A100 80GB ~62.5 GiB)
#
# Usage:
#   # Auto-detect GPU (L4 / A100 40GB / A100 80GB), WSD stable phase:
#   bash colab/run_500m.sh
#
#   # Dry-run (CPU-safe, prints resolved config & runs --dry-run-vram, exits 0):
#   GPU_TIER=a100_80g bash colab/run_500m.sh --dry-run
#
#   # Switch from WSD Stable continuation to WSD Decay phase (auto-resumes):
#   PHASE=decay TOTAL_STEPS=38147 WSD_DECAY_RATIO=0.2 bash colab/run_500m.sh
#
#   # Vast.ai spot mode with Hugging Face checkpoint sync & auto-pull:
#   SYNC_TARGET=hf HF_CKPT_REPO=your-user/terspike-v2-500m-ckpt \
#     DATA_BIN=/workspace/data/v3_pretrain_5b_u16.bin \
#     TOKENIZER=/workspace/data/v2_bpe16k.json \
#     CKPT_DIR=/workspace/ckpt_500m \
#     bash colab/run_500m.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: run_500m.sh [--dry-run] [-h|--help]

Environment Variables:
  GPU_TIER          auto | l4 | a100_40g | a100_80g (default: auto via nvidia-smi)
  BATCH_SIZE        Override micro-batch size (auto: l4=8, a100_40g=16, a100_80g=16)
  GRAD_ACCUM        Override grad accumulation (auto: l4=8 [65k], a100_40g=4 [65k], a100_80g=8 [131k])
  SEQ_LEN           Sequence length (default: 1024)
  TARGET_TOKENS     Token horizon for auto TOTAL_STEPS (default: 5000000000)
  TOTAL_STEPS       Global WSD LR horizon across resumes (default: ceil(TARGET_TOKENS / eff_tok))
  STEPS             Optimizer steps for this session (default: TOTAL_STEPS)
  LR                Peak AdamW learning rate (default: 5e-4)
  WARMUP_STEPS      Linear warmup steps (default: 1000)
  MIN_LR_RATIO      Final decay LR multiplier (default: 0.1)
  PHASE             stable (wsd_decay_ratio=0.0) | decay (wsd_decay_ratio=0.2) | full (0.2)
  WSD_DECAY_RATIO   Explicit override for --wsd-decay-ratio in [0.0, 1.0]
  DECAY_STEPS       Optional helper for PHASE=decay: computes WSD_DECAY_RATIO = DECAY_STEPS / TOTAL_STEPS
  WEIGHT_DECAY      AdamW weight decay (default: 0.01)
  GRAD_CLIP         Global gradient clipping norm (default: 1.0)
  VAL_RATIO         Validation split ratio on DATA_BIN (default: 0.01)
  EVAL_EVERY        Evaluate every N steps (default: 500)
  EVAL_BATCHES      Validation batches per eval (default: 10)
  SAVE_EVERY        Atomic checkpoint interval in steps (default: 1000)
  SEED              Deterministic RNG seed (default: 42)
  SAMPLE_PROMPT     Periodic sample generation prompt (default: Rust/JA probe)
  SNN_CLI           Path to snn-cli binary (auto-detected if unset)
  DATA_BIN          Pre-tokenized SNNT0002/SNNT0001 .bin path (default: v3_pretrain_5b_u16.bin)
  VAL_BIN           Optional held-out validation .bin path (recorded for external eval; snn-cli uses --val-ratio)
  TOKENIZER         Tokenizer JSON path (default: v2_bpe16k.json)
  CKPT_DIR          Local fast SSD checkpoint dir
  LOG_FILE          Training log path (default: <CKPT_DIR>/train_500m.log)
  SYNC_TARGET       drive | hf | none (default: drive on Colab, hf if HF_CKPT_REPO set, else none)
  DRIVE_CKPT_DIR    Google Drive backup dir when SYNC_TARGET=drive
  HF_CKPT_REPO      Hugging Face repo ID (e.g. user/terspike-500m-ckpt) when SYNC_TARGET=hf
  HF_AUTO_PULL      Auto-download checkpoints from HF_CKPT_REPO when local CKPT_DIR is empty (default: 1)
  SYNC_INTERVAL     Background sync polling interval in seconds (default: 60)
EOF
      exit 0
      ;;
    *)
      echo "[run_500m][ERROR] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }
log_info() { echo "[run_500m $(ts)] $*"; }
log_warn() { echo "[run_500m $(ts)][WARN] $*" >&2; }
log_err() { echo "[run_500m $(ts)][ERROR] $*" >&2; }

# ---------------------------------------------------------------------------
# 1. Portable path defaults (Colab vs Vast.ai / standalone Linux)
# ---------------------------------------------------------------------------
if [[ -d "/content" ]]; then
  DEFAULT_WORK_ROOT="/content/work"
else
  DEFAULT_WORK_ROOT="${WORKSPACE:-/workspace}"
fi

CKPT_DIR="${CKPT_DIR:-${DEFAULT_WORK_ROOT}/ckpt_500m}"
DATA_BIN="${DATA_BIN:-${DEFAULT_WORK_ROOT}/data/v3_pretrain_5b_u16.bin}"
VAL_BIN="${VAL_BIN:-}"
TOKENIZER="${TOKENIZER:-${DEFAULT_WORK_ROOT}/data/v2_bpe16k.json}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/terspike/ckpt_500m}"
HF_CKPT_REPO="${HF_CKPT_REPO:-}"
HF_AUTO_PULL="${HF_AUTO_PULL:-1}"
SYNC_INTERVAL="${SYNC_INTERVAL:-60}"
LOG_FILE="${LOG_FILE:-${CKPT_DIR}/train_500m.log}"

if [[ -z "${SYNC_TARGET:-}" ]]; then
  if [[ -d "/content/drive/MyDrive" ]]; then
    SYNC_TARGET="drive"
  elif [[ -n "$HF_CKPT_REPO" ]]; then
    SYNC_TARGET="hf"
  else
    SYNC_TARGET="none"
  fi
fi

case "$SYNC_TARGET" in
  drive|hf|none) ;;
  *)
    log_err "SYNC_TARGET must be 'drive', 'hf', or 'none' (got '${SYNC_TARGET}')."
    exit 2
    ;;
esac

# ---------------------------------------------------------------------------
# 2. Locate snn-cli binary
# ---------------------------------------------------------------------------
resolve_snn_cli() {
  if [[ -n "${SNN_CLI:-}" ]]; then
    echo "$SNN_CLI"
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
      echo "$c"
      return 0
    fi
  done
  if command -v snn-cli >/dev/null 2>&1; then
    command -v snn-cli
    return 0
  fi
  echo "snn-cli"
}
SNN_CLI_BIN="$(resolve_snn_cli)"

# ---------------------------------------------------------------------------
# 3. GPU VRAM detection & VRAM-safe (bs, ga) selection
#    Target effective batch size: 65,536 - 131,072 tok/step at seq_len=1024
# ---------------------------------------------------------------------------
GPU_TIER="${GPU_TIER:-auto}"
GPU_NAME="unknown"
GPU_VRAM_MIB=0
GPU_VRAM_GIB="0.0"

detect_gpu() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 1
  fi
  local line
  line="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  if [[ -z "$line" ]]; then
    return 1
  fi
  GPU_NAME="$(echo "$line" | cut -d',' -f1 | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
  GPU_VRAM_MIB="$(echo "$line" | cut -d',' -f2 | tr -dc '0-9')"
  if [[ -z "$GPU_VRAM_MIB" || "$GPU_VRAM_MIB" -le 0 ]]; then
    return 1
  fi
  GPU_VRAM_GIB="$(awk -v m="$GPU_VRAM_MIB" 'BEGIN { printf "%.2f", m / 1024.0 }')"
  return 0
}

if [[ "$GPU_TIER" == "auto" ]]; then
  if detect_gpu; then
    if [[ "$GPU_VRAM_MIB" -ge 71680 ]]; then
      GPU_TIER="a100_80g"
    elif [[ "$GPU_VRAM_MIB" -ge 35840 ]]; then
      GPU_TIER="a100_40g"
    elif [[ "$GPU_VRAM_MIB" -ge 20480 ]]; then
      GPU_TIER="l4"
    else
      GPU_TIER="low_vram_16g"
    fi
  else
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log_warn "nvidia-smi unavailable in --dry-run mode; defaulting GPU_TIER=l4 (override via GPU_TIER=l4|a100_40g|a100_80g)."
      GPU_TIER="l4"
      GPU_NAME="dry-run-simulated(l4)"
      GPU_VRAM_MIB=24576
      GPU_VRAM_GIB="24.00"
    else
      log_err "nvidia-smi not found and GPU_TIER=auto. Set GPU_TIER explicitly or run on a CUDA GPU host."
      exit 1
    fi
  fi
else
  # Normalize user-supplied GPU_TIER (also query nvidia-smi for logging if present).
  detect_gpu || true
  case "${GPU_TIER,,}" in
    l4|l4_24g|24g)           GPU_TIER="l4" ;;
    a100_40g|a100-40g|40g)   GPU_TIER="a100_40g" ;;
    a100_80g|a100-80g|80g)   GPU_TIER="a100_80g" ;;
    low_vram_16g|16g)        GPU_TIER="low_vram_16g" ;;
    *)
      log_err "Invalid GPU_TIER='${GPU_TIER}'. Expected: auto | l4 | a100_40g | a100_80g"
      exit 2
      ;;
  esac
fi

# Analytical --dry-run-vram grounded defaults (BF16 + GC, seq_len=1024):
#   bs=4  -> 11.07 GiB | bs=8 -> 12.70 GiB | bs=16 -> 15.97 GiB
case "$GPU_TIER" in
  a100_80g)
    DEFAULT_BS=16
    DEFAULT_GA=8    # 128 seqs = 131,072 tok/step (~62.5 GiB headroom)
    EST_VRAM_LABEL="15.97 GiB (~62.5 GiB headroom on 80GB)"
    ;;
  a100_40g)
    DEFAULT_BS=16
    DEFAULT_GA=4    # 64 seqs = 65,536 tok/step (~23.0 GiB headroom)
    EST_VRAM_LABEL="15.97 GiB (~23.0 GiB headroom on 40GB)"
    ;;
  l4)
    DEFAULT_BS=8
    DEFAULT_GA=8    # 64 seqs = 65,536 tok/step (~9.8 GiB headroom)
    EST_VRAM_LABEL="12.70 GiB (~9.8 GiB headroom on L4 24GB)"
    ;;
  low_vram_16g)
    DEFAULT_BS=4
    DEFAULT_GA=16   # 64 seqs = 65,536 tok/step (~4.4 GiB headroom on 16GB)
    EST_VRAM_LABEL="11.07 GiB (~4.4 GiB headroom on 16GB)"
    ;;
esac

SEQ_LEN="${SEQ_LEN:-1024}"
BATCH_SIZE="${BATCH_SIZE:-$DEFAULT_BS}"
GRAD_ACCUM="${GRAD_ACCUM:-$DEFAULT_GA}"
EFF_SEQS=$(( BATCH_SIZE * GRAD_ACCUM ))
EFF_TOKENS_PER_STEP=$(( EFF_SEQS * SEQ_LEN ))

# ---------------------------------------------------------------------------
# 4. WSD LR Schedule (Stable continuation vs Decay switch)
# ---------------------------------------------------------------------------
LR="${LR:-5e-4}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.1}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
VAL_RATIO="${VAL_RATIO:-0.01}"
EVAL_EVERY="${EVAL_EVERY:-500}"
EVAL_BATCHES="${EVAL_BATCHES:-10}"
SAVE_EVERY="${SAVE_EVERY:-1000}"
SEED="${SEED:-42}"
SAMPLE_PROMPT="${SAMPLE_PROMPT:-Rustの所有権システムと借用チェッカーについて、}"

TARGET_TOKENS="${TARGET_TOKENS:-5000000000}"
if [[ -z "${TOTAL_STEPS:-}" ]]; then
  TOTAL_STEPS=$(( (TARGET_TOKENS + EFF_TOKENS_PER_STEP - 1) / EFF_TOKENS_PER_STEP ))
fi
STEPS="${STEPS:-$TOTAL_STEPS}"

PHASE="${PHASE:-stable}"
case "${PHASE,,}" in
  stable)
    WSD_DECAY_RATIO="${WSD_DECAY_RATIO:-0.0}"
    ;;
  decay)
    if [[ -n "${DECAY_STEPS:-}" && -z "${WSD_DECAY_RATIO:-}" ]]; then
      WSD_DECAY_RATIO="$(awk -v d="$DECAY_STEPS" -v t="$TOTAL_STEPS" 'BEGIN { r = d / t; if (r < 0) r = 0; if (r > 1) r = 1; printf "%.6f", r }')"
    else
      WSD_DECAY_RATIO="${WSD_DECAY_RATIO:-0.2}"
    fi
    ;;
  full)
    WSD_DECAY_RATIO="${WSD_DECAY_RATIO:-0.2}"
    ;;
  *)
    log_err "Invalid PHASE='${PHASE}'. Expected: stable | decay | full"
    exit 2
    ;;
esac

# ---------------------------------------------------------------------------
# 5. Checkpoint restore (Drive / HF) & Auto-Resume detection
# ---------------------------------------------------------------------------
RESTORE_FILES=(
  "config.json"
  "latest.safetensors"
  "best.safetensors"
  "trainer_state.json"
  "metrics.jsonl"
)

restore_from_drive() {
  [[ -d "$DRIVE_CKPT_DIR" ]] || return 0
  mkdir -p "$CKPT_DIR"
  local restored=0
  for f in "${RESTORE_FILES[@]}"; do
    if [[ -f "${DRIVE_CKPT_DIR}/${f}" ]]; then
      if [[ ! -f "${CKPT_DIR}/${f}" || "${DRIVE_CKPT_DIR}/${f}" -nt "${CKPT_DIR}/${f}" ]]; then
        cp -p "${DRIVE_CKPT_DIR}/${f}" "${CKPT_DIR}/${f}"
        restored=$((restored + 1))
      fi
    fi
  done
  if [[ "$restored" -gt 0 ]]; then
    log_info "Restored ${restored} checkpoint file(s) from Drive (${DRIVE_CKPT_DIR}) -> ${CKPT_DIR}"
  fi
}

pull_from_hf() {
  [[ -n "$HF_CKPT_REPO" ]] || return 0
  [[ "$HF_AUTO_PULL" == "1" ]] || return 0
  if [[ -f "${CKPT_DIR}/latest.safetensors" && -f "${CKPT_DIR}/config.json" ]]; then
    return 0
  fi
  mkdir -p "$CKPT_DIR"
  log_info "Local checkpoint missing; attempting HF spot auto-pull from '${HF_CKPT_REPO}' -> ${CKPT_DIR}..."
  python3 - "$HF_CKPT_REPO" "$CKPT_DIR" <<'PYEOF' || log_warn "HF auto-pull skipped (repo empty/new or offline)."
import os, sys
from huggingface_hub import snapshot_download
repo_id, local_dir = sys.argv[1], sys.argv[2]
snapshot_download(
    repo_id=repo_id,
    repo_type="model",
    local_dir=local_dir,
    allow_patterns=["config.json", "latest.safetensors", "best.safetensors", "trainer_state.json", "metrics.jsonl"],
    token=os.environ.get("HF_TOKEN") or None,
)
print(f"[hf_pull] Synced existing checkpoints from {repo_id} -> {local_dir}")
PYEOF
}

if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$CKPT_DIR"
  if [[ "$SYNC_TARGET" == "drive" ]]; then
    restore_from_drive
  elif [[ "$SYNC_TARGET" == "hf" ]]; then
    pull_from_hf
  fi
fi

RESUME_ENABLED=0
if [[ -f "${CKPT_DIR}/latest.safetensors" && -f "${CKPT_DIR}/config.json" ]]; then
  RESUME_ENABLED=1
elif [[ -f "${CKPT_DIR}/latest.safetensors" ]]; then
  log_warn "${CKPT_DIR}/latest.safetensors exists without config.json; cannot auto-resume safely."
fi

# ---------------------------------------------------------------------------
# 6. Build exact snn-cli command
# ---------------------------------------------------------------------------
TRAIN_CMD=(
  "$SNN_CLI_BIN"
  --preset 500m
  --bf16
  --grad-checkpoint
  --bitlinear-all
  --dynamic-decay
  --anchored-decay
  --tie-embeddings
  --data-bin "$DATA_BIN"
  --tokenizer "$TOKENIZER"
  --ckpt-dir "$CKPT_DIR"
  --seq-len "$SEQ_LEN"
  --batch-size "$BATCH_SIZE"
  --grad-accum "$GRAD_ACCUM"
  --lr "$LR"
  --lr-schedule wsd
  --wsd-decay-ratio "$WSD_DECAY_RATIO"
  --warmup-steps "$WARMUP_STEPS"
  --min-lr-ratio "$MIN_LR_RATIO"
  --weight-decay "$WEIGHT_DECAY"
  --grad-clip "$GRAD_CLIP"
  --total-steps "$TOTAL_STEPS"
  --steps "$STEPS"
  --val-ratio "$VAL_RATIO"
  --eval-every "$EVAL_EVERY"
  --eval-batches "$EVAL_BATCHES"
  --save-every "$SAVE_EVERY"
  --seed "$SEED"
  --sample-prompt "$SAMPLE_PROMPT"
)

if [[ "$RESUME_ENABLED" -eq 1 ]]; then
  TRAIN_CMD+=(--resume)
fi

# ---------------------------------------------------------------------------
# 7. Print resolved execution plan
# ---------------------------------------------------------------------------
log_info "================ TerSpike v2 500M Launch Plan ================"
log_info "GPU             : ${GPU_NAME} (${GPU_VRAM_GIB} GiB) -> tier=${GPU_TIER}"
log_info "Batch / Tokens  : bs=${BATCH_SIZE} x ga=${GRAD_ACCUM} = ${EFF_SEQS} seqs (${EFF_TOKENS_PER_STEP} tok/step @ seq_len=${SEQ_LEN})"
log_info "Est. VRAM       : ${EST_VRAM_LABEL}"
log_info "WSD Schedule    : phase=${PHASE} | lr=${LR} | warmup=${WARMUP_STEPS} | wsd_decay_ratio=${WSD_DECAY_RATIO} | min_lr_ratio=${MIN_LR_RATIO}"
log_info "Horizon         : total_steps=${TOTAL_STEPS} (steps=${STEPS}, target_tokens=${TARGET_TOKENS})"
log_info "Auto-Resume     : ${RESUME_ENABLED} (ckpt_dir=${CKPT_DIR})"
log_info "Dataset / Tok   : data_bin=${DATA_BIN} | tokenizer=${TOKENIZER} | val_ratio=${VAL_RATIO}"
if [[ -n "$VAL_BIN" ]]; then
  log_info "Held-Out ValBin : ${VAL_BIN} (note: snn-cli splits val via --val-ratio; VAL_BIN reserved for external eval)"
fi
log_info "Sync Target     : ${SYNC_TARGET} (drive=${DRIVE_CKPT_DIR} | hf=${HF_CKPT_REPO:-<unset>} | interval=${SYNC_INTERVAL}s)"
log_info "Binary          : ${SNN_CLI_BIN}"
printf '[run_500m] Command:\n  '
printf '%q ' "${TRAIN_CMD[@]}"
printf '\n'

# ---------------------------------------------------------------------------
# 8. Dry-run exit (runs --dry-run-vram if binary available, zero GPU allocation)
# ---------------------------------------------------------------------------
if [[ "$DRY_RUN" -eq 1 ]]; then
  if [[ -x "$SNN_CLI_BIN" ]] || command -v "$SNN_CLI_BIN" >/dev/null 2>&1; then
    log_info "Running zero-allocation --dry-run-vram check..."
    "$SNN_CLI_BIN" \
      --preset 500m \
      --bf16 \
      --grad-checkpoint \
      --bitlinear-all \
      --dynamic-decay \
      --anchored-decay \
      --tie-embeddings \
      --batch-size "$BATCH_SIZE" \
      --seq-len "$SEQ_LEN" \
      --dry-run-vram
  else
    log_warn "snn-cli binary not found at '${SNN_CLI_BIN}'; skipping live --dry-run-vram invocation."
  fi
  log_info "[dry-run] Pre-flight check complete (exiting 0 without starting GPU training)."
  exit 0
fi

# ---------------------------------------------------------------------------
# 9. Validate inputs before starting training
# ---------------------------------------------------------------------------
if [[ ! -x "$SNN_CLI_BIN" ]] && ! command -v "$SNN_CLI_BIN" >/dev/null 2>&1; then
  log_err "snn-cli binary not found at '${SNN_CLI_BIN}'. Build with --features cuda or set SNN_CLI."
  exit 1
fi
if [[ ! -f "$DATA_BIN" ]]; then
  log_err "DATA_BIN not found: ${DATA_BIN}"
  exit 1
fi
if [[ ! -f "$TOKENIZER" ]]; then
  log_err "TOKENIZER not found: ${TOKENIZER}"
  exit 1
fi
if [[ "$SYNC_TARGET" == "hf" && -z "$HF_CKPT_REPO" ]]; then
  log_err "SYNC_TARGET=hf requires HF_CKPT_REPO (e.g. export HF_CKPT_REPO=user/terspike-v2-500m-ckpt)."
  exit 2
fi

# ---------------------------------------------------------------------------
# 10. Background portable checkpoint sync (drive | hf) + final trap
# ---------------------------------------------------------------------------
SYNC_PID=""
SYNC_PID_FILE="${CKPT_DIR}/sync_ckpt.pid"

hf_sync_once() {
  python3 - "$HF_CKPT_REPO" "$CKPT_DIR" "$LOG_FILE" <<'PYEOF'
import os, shutil, sys, tempfile
from pathlib import Path
from huggingface_hub import HfApi

repo_id, ckpt_dir, log_file = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
token = os.environ.get("HF_TOKEN") or None
api = HfApi(token=token)
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=True)

files = ["config.json", "latest.safetensors", "best.safetensors", "trainer_state.json", "metrics.jsonl", "decay_diagnostics.json"]
with tempfile.TemporaryDirectory(prefix="terspike_hf_sync_") as tmp:
    staged = 0
    for name in files:
        p = ckpt_dir / name
        if p.is_file():
            shutil.copy2(p, Path(tmp) / name)
            staged += 1
    if log_file.is_file():
        shutil.copy2(log_file, Path(tmp) / log_file.name)
        staged += 1
    if staged > 0:
        api.upload_folder(
            folder_path=tmp,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Sync TerSpike 500m checkpoint ({staged} files)",
        )
        print(f"[hf_sync] Uploaded {staged} file(s) -> {repo_id}", flush=True)
PYEOF
}

start_hf_sync_daemon() {
  (
    local last_sig=""
    while true; do
      sleep "$SYNC_INTERVAL"
      local cur_sig=""
      for f in "${RESTORE_FILES[@]}"; do
        if [[ -f "${CKPT_DIR}/${f}" ]]; then
          cur_sig+="$(stat -c '%Y:%s' "${CKPT_DIR}/${f}" 2>/dev/null || stat -f '%m:%z' "${CKPT_DIR}/${f}" 2>/dev/null || echo 0);"
        fi
      done
      if [[ -n "$cur_sig" && "$cur_sig" != "$last_sig" ]]; then
        if hf_sync_once; then
          last_sig="$cur_sig"
        else
          echo "[run_500m][WARN] Periodic HF sync failed; will retry." >&2
        fi
      fi
    done
  ) &
  SYNC_PID=$!
  log_info "Started background HF checkpoint sync daemon (pid=${SYNC_PID}, repo=${HF_CKPT_REPO}, interval=${SYNC_INTERVAL}s)"
}

cleanup() {
  local rc=$?
  log_info "Training exited (rc=${rc}); running final checkpoint sync (${SYNC_TARGET})..."
  if [[ "$SYNC_TARGET" == "drive" ]]; then
    bash "${SCRIPT_DIR}/sync_ckpt.sh" --pid-file "$SYNC_PID_FILE" --stop || true
    bash "${SCRIPT_DIR}/sync_ckpt.sh" \
      --src "$CKPT_DIR" \
      --dst "$DRIVE_CKPT_DIR" \
      --log-file "$LOG_FILE" \
      --once || log_warn "Final Drive sync failed."
  elif [[ "$SYNC_TARGET" == "hf" ]]; then
    if [[ -n "$SYNC_PID" ]] && kill -0 "$SYNC_PID" 2>/dev/null; then
      kill -TERM "$SYNC_PID" 2>/dev/null || true
      wait "$SYNC_PID" 2>/dev/null || true
    fi
    hf_sync_once || log_warn "Final HF sync failed."
  fi
  exit "$rc"
}

trap cleanup EXIT INT TERM

if [[ "$SYNC_TARGET" == "drive" ]]; then
  bash "${SCRIPT_DIR}/sync_ckpt.sh" \
    --src "$CKPT_DIR" \
    --dst "$DRIVE_CKPT_DIR" \
    --log-file "$LOG_FILE" \
    --interval "$SYNC_INTERVAL" \
    --pid-file "$SYNC_PID_FILE" &
  SYNC_PID=$!
  log_info "Started background Drive sync daemon (pid=${SYNC_PID}, dst=${DRIVE_CKPT_DIR})"
elif [[ "$SYNC_TARGET" == "hf" ]]; then
  start_hf_sync_daemon
fi

# ---------------------------------------------------------------------------
# 11. Launch training (tee stdout+stderr to LOG_FILE)
# ---------------------------------------------------------------------------
mkdir -p "$(dirname "$LOG_FILE")"
"${TRAIN_CMD[@]}" 2>&1 | tee -a "$LOG_FILE"
