#!/usr/bin/env bash
# TerSpike v2 — Production 3B Pretraining Launch Runbook (A100 80GB / H100 80GB: Colab & Vast.ai Spot)
#
# Model preset : 3b (2.962B params, d_model=2560, n_layers=34, ffn_mult=4, rank=128, vocab=16384)
# Core flags   : --preset 3b --bf16 --grad-checkpoint --bitlinear-all
#                --dynamic-decay --anchored-decay --tie-embeddings
# Analytical VRAM (`snn-cli --dry-run-vram`, BF16 + GC, seq_len=1024):
#   - bs=1 : 53.63 GiB (Static 49.65 + Act 0.71 + Overhead 3.27 GiB | ~24.9 GiB headroom on A100 80GB)
#   - bs=2 : 54.38 GiB (Static 49.65 + Act 1.42 + Overhead 3.30 GiB | ~24.1 GiB headroom on A100 80GB)
#   - bs=4 : 55.87 GiB (Static 49.65 + Act 2.85 + Overhead 3.37 GiB | ~22.6 GiB headroom on A100 80GB)
#
# Default optimal batching on A100 80GB:
#   - BATCH_SIZE=4, GRAD_ACCUM=32 -> 128 seqs = 131,072 tok/step (5B tokens = 38,147 steps, ~22.6 GiB headroom)
#   - Conservative fallback if allocator fragments: BATCH_SIZE=2 GRAD_ACCUM=32 (65,536 tok/step, ~24.1 GiB headroom)
#
# Usage:
#   # Colab A100 80GB (Drive sync auto-selected):
#   bash colab/run_3b_a100_80g.sh
#
#   # Vast.ai A100 80GB Spot (HF checkpoint sync + spot auto-pull on restart):
#   SYNC_TARGET=hf HF_CKPT_REPO=your-user/terspike-v2-3b-ckpt \
#     DATA_BIN=/workspace/data/v3_pretrain_5b_u16.bin \
#     TOKENIZER=/workspace/data/v2_bpe16k.json \
#     CKPT_DIR=/workspace/ckpt_3b \
#     bash colab/run_3b_a100_80g.sh
#
#   # CPU-safe dry-run (runs bs=1/2/4 --dry-run-vram preflight comparison & prints exact command):
#   bash colab/run_3b_a100_80g.sh --dry-run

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
Usage: run_3b_a100_80g.sh [--dry-run] [-h|--help]

Hard VRAM Guardrail:
  Requires >= 75 GiB GPU VRAM (A100 80GB / H100 80GB) unless --dry-run is passed.

Environment Variables:
  BATCH_SIZE        Micro-batch size (default: 4 -> 55.87 GiB est., ~22.6 GiB headroom; fallback: 2 or 1)
  GRAD_ACCUM        Gradient accumulation (default: 32 -> 131,072 tok/step @ bs=4, seq_len=1024)
  SEQ_LEN           Sequence length (default: 1024)
  TARGET_TOKENS     Token horizon for auto TOTAL_STEPS (default: 5000000000 = 5B tokens)
  TOTAL_STEPS       Global WSD LR horizon across resumes (default: ceil(TARGET_TOKENS / eff_tok) = 38147)
  STEPS             Optimizer steps for this session (default: TOTAL_STEPS)
  LR                Peak AdamW learning rate (default: 3e-4)
  WARMUP_STEPS      Linear warmup steps (default: 1500)
  MIN_LR_RATIO      Final decay LR multiplier (default: 0.1)
  PHASE             stable (wsd_decay_ratio=0.0) | decay (wsd_decay_ratio=0.2) | full (0.2)
  WSD_DECAY_RATIO   Explicit override for --wsd-decay-ratio in [0.0, 1.0]
  DECAY_STEPS       Optional helper for PHASE=decay: computes WSD_DECAY_RATIO = DECAY_STEPS / TOTAL_STEPS
  WEIGHT_DECAY      AdamW weight decay (default: 0.01)
  GRAD_CLIP         Global gradient clipping norm (default: 1.0)
  VAL_RATIO         Validation split ratio on DATA_BIN (default: 0.01)
  EVAL_EVERY        Evaluate every N steps (default: 500)
  EVAL_BATCHES      Validation batches per eval (default: 10)
  SAVE_EVERY        Atomic checkpoint interval in steps (default: 500)
  SEED              Deterministic RNG seed (default: 42)
  SAMPLE_PROMPT     Periodic sample generation prompt
  SNN_CLI           Path to snn-cli binary (auto-detected if unset)
  CKPT_DIR          Local fast SSD checkpoint dir (default: /content/work/ckpt_3b or /workspace/ckpt_3b)
  DATA_BIN          Pre-tokenized SNNT0002 .bin (default: .../data/v3_pretrain_5b_u16.bin)
  VAL_BIN           Optional held-out validation .bin (default: .../data/v3_val_u16.bin if present;
                    note: snn-cli splits val via --val-ratio and does not accept --val-bin)
  TOKENIZER         Tokenizer JSON path (default: .../data/v2_bpe16k.json)
  LOG_FILE          Training log path (default: <CKPT_DIR>/train_3b.log)
  SYNC_TARGET       drive | hf | none (auto: drive on Colab, hf if HF_CKPT_REPO set, else none)
  DRIVE_CKPT_DIR    Google Drive backup dir when SYNC_TARGET=drive
  HF_CKPT_REPO      Hugging Face repo ID when SYNC_TARGET=hf (e.g. user/terspike-v2-3b-ckpt)
  HF_AUTO_PULL      Auto-pull checkpoints on fresh Vast.ai spot startup if local CKPT_DIR empty (default: 1)
  SYNC_INTERVAL     Background sync polling interval in seconds (default: 60)
  SKIP_PREFLIGHT    Set to 1 to skip bs=1/2/4 --dry-run-vram comparison table (default: 0)
EOF
      exit 0
      ;;
    *)
      echo "[run_3b][ERROR] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }
log_info() { echo "[run_3b $(ts)] $*"; }
log_warn() { echo "[run_3b $(ts)][WARN] $*" >&2; }
log_err() { echo "[run_3b $(ts)][ERROR] $*" >&2; }

# ---------------------------------------------------------------------------
# 1. Portable Colab / Vast.ai paths & sync defaults
# ---------------------------------------------------------------------------
if [[ -d "/content" ]]; then
  PLATFORM="colab"
  DEFAULT_WORK_ROOT="/content/work"
else
  PLATFORM="vastai_or_linux"
  DEFAULT_WORK_ROOT="${WORKSPACE:-/workspace}"
fi

CKPT_DIR="${CKPT_DIR:-${DEFAULT_WORK_ROOT}/ckpt_3b}"
DATA_BIN="${DATA_BIN:-${DEFAULT_WORK_ROOT}/data/v3_pretrain_5b_u16.bin}"
VAL_BIN="${VAL_BIN:-${DEFAULT_WORK_ROOT}/data/v3_val_u16.bin}"
TOKENIZER="${TOKENIZER:-${DEFAULT_WORK_ROOT}/data/v2_bpe16k.json}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/terspike/ckpt_3b}"
HF_CKPT_REPO="${HF_CKPT_REPO:-}"
HF_AUTO_PULL="${HF_AUTO_PULL:-1}"
SYNC_INTERVAL="${SYNC_INTERVAL:-60}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"
LOG_FILE="${LOG_FILE:-${CKPT_DIR}/train_3b.log}"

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
# 3. Hard VRAM Guardrail: >= 75 GiB (76,800 MiB) unless --dry-run
# ---------------------------------------------------------------------------
MIN_VRAM_MIB=76800  # 75.00 GiB
GPU_NAME="dry-run-simulated(A100-SXM4-80GB)"
GPU_VRAM_MIB=81920
GPU_VRAM_GIB="80.00"
GPU_DETECTED=0

if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_line="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  if [[ -n "$gpu_line" ]]; then
    GPU_NAME="$(echo "$gpu_line" | cut -d',' -f1 | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
    GPU_VRAM_MIB="$(echo "$gpu_line" | cut -d',' -f2 | tr -dc '0-9')"
    if [[ -n "$GPU_VRAM_MIB" && "$GPU_VRAM_MIB" -gt 0 ]]; then
      GPU_VRAM_GIB="$(awk -v m="$GPU_VRAM_MIB" 'BEGIN { printf "%.2f", m / 1024.0 }')"
      GPU_DETECTED=1
    fi
  fi
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  if [[ "$GPU_DETECTED" -ne 1 ]]; then
    log_err "[GUARDRAIL] nvidia-smi unavailable. TerSpike v2 3B requires a >= 75 GiB GPU (A100 80GB / H100 80GB)."
    exit 1
  fi
  if [[ "$GPU_VRAM_MIB" -lt "$MIN_VRAM_MIB" ]]; then
    log_err "[GUARDRAIL] Detected ${GPU_NAME} with ${GPU_VRAM_GIB} GiB (< 75.00 GiB required)."
    log_err "TerSpike v2 3B static VRAM is 49.65 GiB (total 53.63-55.87 GiB w/ BF16+GC) and CANNOT fit on < 75 GiB GPUs."
    log_err "Switch to A100 80GB / H100 80GB or use colab/run_500m.sh instead."
    exit 1
  fi
else
  if [[ "$GPU_DETECTED" -eq 1 && "$GPU_VRAM_MIB" -lt "$MIN_VRAM_MIB" ]]; then
    log_warn "[dry-run] Local GPU (${GPU_NAME}, ${GPU_VRAM_GIB} GiB) is < 75 GiB; continuing ONLY because --dry-run was passed."
  elif [[ "$GPU_DETECTED" -ne 1 ]]; then
    log_info "[dry-run] No local GPU detected; simulating A100 80GB pre-flight check."
  fi
fi

# ---------------------------------------------------------------------------
# 4. Optimal Batching, Horizon & WSD Schedule
#    Grounded in --dry-run-vram:
#      bs=1 -> 53.63 GiB (~24.9 GiB spare)
#      bs=2 -> 54.38 GiB (~24.1 GiB spare)
#      bs=4 -> 55.87 GiB (~22.6 GiB spare) -> default for A100 80GB throughput
# ---------------------------------------------------------------------------
SEQ_LEN="${SEQ_LEN:-1024}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-32}"
EFF_SEQS=$(( BATCH_SIZE * GRAD_ACCUM ))
EFF_TOKENS_PER_STEP=$(( EFF_SEQS * SEQ_LEN ))

LR="${LR:-3e-4}"
WARMUP_STEPS="${WARMUP_STEPS:-1500}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.1}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
VAL_RATIO="${VAL_RATIO:-0.01}"
EVAL_EVERY="${EVAL_EVERY:-500}"
EVAL_BATCHES="${EVAL_BATCHES:-10}"
SAVE_EVERY="${SAVE_EVERY:-500}"
SEED="${SEED:-42}"
SAMPLE_PROMPT="${SAMPLE_PROMPT:-Rustの所有権システムとゼロコスト抽象化について、}"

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
# 5. Pre-flight --dry-run-vram comparison across bs=1, bs=2, bs=4
# ---------------------------------------------------------------------------
run_preflight_vram_comparison() {
  if [[ "$SKIP_PREFLIGHT" == "1" ]]; then
    log_info "Skipping bs=1/2/4 pre-flight comparison (SKIP_PREFLIGHT=1)."
    return 0
  fi
  if [[ ! -x "$SNN_CLI_BIN" ]] && ! command -v "$SNN_CLI_BIN" >/dev/null 2>&1; then
    log_warn "snn-cli binary not found at '${SNN_CLI_BIN}'; skipping live --dry-run-vram pre-flight."
    return 0
  fi
  log_info "=== Pre-Flight 3B VRAM Headroom Comparison (bs=1, bs=2, bs=4 @ seq_len=${SEQ_LEN}, BF16 + GC) ==="
  printf '  %-6s | %-18s | %-16s | %-16s | %-28s\n' "bs" "Subtotal Static" "Subtotal Act" "TOTAL Est. VRAM" "A100 80GB Verdict"
  printf '  %s\n' "----------------------------------------------------------------------------------------------"
  for bs_probe in 1 2 4; do
    local out static_v act_v total_v verdict_v
    out="$("$SNN_CLI_BIN" \
      --preset 3b \
      --bf16 \
      --grad-checkpoint \
      --bitlinear-all \
      --dynamic-decay \
      --anchored-decay \
      --tie-embeddings \
      --batch-size "$bs_probe" \
      --seq-len "$SEQ_LEN" \
      --dry-run-vram)"
    static_v="$(echo "$out" | awk -F':' '/Subtotal Static VRAM/ { gsub(/^[[:space:]]+/, "", $2); print $2; exit }')"
    act_v="$(echo "$out" | awk -F':' '/Subtotal Activation VRAM/ { gsub(/^[[:space:]]+/, "", $2); print $2; exit }')"
    total_v="$(echo "$out" | awk -F':' '/TOTAL Est\. Training VRAM/ { gsub(/^[[:space:]]+/, "", $2); print $2; exit }')"
    verdict_v="$(echo "$out" | awk -F'|' '/A100 80GB/ { gsub(/^[[:space:]]+|[[:space:]]+$/, "", $5); print $5; exit }')"
    printf '  bs=%-3s | %-18s | %-16s | %-16s | %s\n' "$bs_probe" "$static_v" "$act_v" "$total_v" "$verdict_v"
  done
  log_info "Selected micro-batch: bs=${BATCH_SIZE} (ga=${GRAD_ACCUM}, eff=${EFF_TOKENS_PER_STEP} tok/step). Tip: set BATCH_SIZE=2 or 1 if CUDA allocator fragments."
}

# ---------------------------------------------------------------------------
# 6. Checkpoint restore (Drive / Vast.ai Spot HF auto-pull) & Auto-Resume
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
  log_info "Fresh spot/local CKPT_DIR detected; pulling existing checkpoints from HF '${HF_CKPT_REPO}' -> ${CKPT_DIR}..."
  python3 - "$HF_CKPT_REPO" "$CKPT_DIR" <<'PYEOF' || log_warn "HF auto-pull found no existing checkpoint (starting fresh)."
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
print(f"[hf_pull] Restored checkpoints from {repo_id} -> {local_dir}")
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
# 7. Build exact snn-cli command
# ---------------------------------------------------------------------------
TRAIN_CMD=(
  "$SNN_CLI_BIN"
  --preset 3b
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
# 8. Print resolved plan & run bs=1/2/4 pre-flight comparison
# ---------------------------------------------------------------------------
log_info "================ TerSpike v2 3B Launch Plan ================"
log_info "Platform / GPU  : ${PLATFORM} | ${GPU_NAME} (${GPU_VRAM_GIB} GiB)"
log_info "Batch / Tokens  : bs=${BATCH_SIZE} x ga=${GRAD_ACCUM} = ${EFF_SEQS} seqs (${EFF_TOKENS_PER_STEP} tok/step @ seq_len=${SEQ_LEN})"
log_info "WSD Schedule    : phase=${PHASE} | lr=${LR} | warmup=${WARMUP_STEPS} | wsd_decay_ratio=${WSD_DECAY_RATIO} | min_lr_ratio=${MIN_LR_RATIO}"
log_info "Horizon         : total_steps=${TOTAL_STEPS} (steps=${STEPS}, target_tokens=${TARGET_TOKENS})"
log_info "Auto-Resume     : ${RESUME_ENABLED} (ckpt_dir=${CKPT_DIR})"
log_info "Dataset / Tok   : data_bin=${DATA_BIN} | tokenizer=${TOKENIZER} | val_ratio=${VAL_RATIO}"
if [[ -n "$VAL_BIN" ]]; then
  log_info "Held-Out ValBin : ${VAL_BIN} (note: snn-cli splits val via --val-ratio; VAL_BIN reserved for external eval)"
fi
log_info "Sync Target     : ${SYNC_TARGET} (drive=${DRIVE_CKPT_DIR} | hf=${HF_CKPT_REPO:-<unset>} | auto_pull=${HF_AUTO_PULL} | interval=${SYNC_INTERVAL}s)"
log_info "Binary          : ${SNN_CLI_BIN}"
printf '[run_3b] Command:\n  '
printf '%q ' "${TRAIN_CMD[@]}"
printf '\n'

run_preflight_vram_comparison

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_info "[dry-run] Pre-flight check complete (exiting 0 without starting GPU training)."
  exit 0
fi

# ---------------------------------------------------------------------------
# 9. Validate inputs before launch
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
  log_err "SYNC_TARGET=hf requires HF_CKPT_REPO (e.g. export HF_CKPT_REPO=user/terspike-v2-3b-ckpt)."
  exit 2
fi

# ---------------------------------------------------------------------------
# 10. Background portable checkpoint sync (drive | hf) + spot-safe final trap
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
with tempfile.TemporaryDirectory(prefix="terspike_3b_hf_sync_") as tmp:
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
            commit_message=f"Sync TerSpike 3b checkpoint ({staged} files)",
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
          echo "[run_3b][WARN] Periodic HF sync failed; will retry." >&2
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
# 11. Launch 3B training
# ---------------------------------------------------------------------------
mkdir -p "$(dirname "$LOG_FILE")"
"${TRAIN_CMD[@]}" 2>&1 | tee -a "$LOG_FILE"
