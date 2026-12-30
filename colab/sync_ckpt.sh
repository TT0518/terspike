#!/usr/bin/env bash
# TerSpike v2 — Crash-Safe Google Colab -> Google Drive Checkpoint & Log Synchronizer
#
# Watches a local fast SSD checkpoint directory (e.g. /content/work/ckpt_500m) and
# atomically copies updated checkpoints and logs to Google Drive (cp -> .tmp -> mv)
# so Colab disconnects never leave half-written Drive checkpoints.
#
# Synced files (when present & modified):
#   - config.json           (required for `snn-cli --resume`)
#   - latest.safetensors    (latest model weights)
#   - best.safetensors      (lowest val-loss model weights)
#   - trainer_state.json    (completed_steps, best_val_loss, tokens_seen)
#   - metrics.jsonl         (step-by-step training/eval metrics)
#   - decay_diagnostics.json (if present)
#   - Optional pipeline log (--log-file /content/work/train.log)
#
# Usage:
#   # Start background daemon (checks every 60s; syncs whenever checkpoints change):
#   bash colab/sync_ckpt.sh \
#     --src /content/work/ckpt_500m \
#     --dst /content/drive/MyDrive/terspike/ckpt_500m \
#     --log-file /content/work/train_500m.log \
#     --interval 60 &
#
#   # One-shot final sync (e.g., after training exits or before disconnecting):
#   bash colab/sync_ckpt.sh \
#     --src /content/work/ckpt_500m \
#     --dst /content/drive/MyDrive/terspike/ckpt_500m \
#     --log-file /content/work/train_500m.log \
#     --once
#
#   # Stop a running background synchronizer cleanly (triggers final sync):
#   bash colab/sync_ckpt.sh --pid-file /content/work/ckpt_500m/sync_ckpt.pid --stop

set -euo pipefail

SRC_DIR="${SRC_CKPT_DIR:-}"
DST_DIR="${DST_CKPT_DIR:-}"
LOG_FILE="${SYNC_LOG_FILE:-}"
INTERVAL="${SYNC_INTERVAL:-60}"
MIN_STEP_DELTA="${SYNC_MIN_STEP_DELTA:-0}"
PID_FILE="${SYNC_PID_FILE:-}"
ONCE=0
STOP_ONLY=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: sync_ckpt.sh --src <LOCAL_CKPT_DIR> --dst <DRIVE_CKPT_DIR> [OPTIONS]

Options:
  --src <DIR>             Local fast SSD checkpoint directory (env: SRC_CKPT_DIR)
  --dst <DIR>             Google Drive destination directory (env: DST_CKPT_DIR)
  --log-file <PATH>       Optional training stdout/stderr log file to sync alongside checkpoints
  --interval <SEC>        Polling interval in seconds (default: 60)
  --min-step-delta <N>    Minimum step delta between heavy .safetensors syncs (default: 0 = sync on every save)
  --pid-file <PATH>       PID file path (default: <SRC_DIR>/sync_ckpt.pid)
  --once                  Run a single full sync pass and exit
  --stop                  Stop a running sync_ckpt.sh daemon via --pid-file
  --dry-run               Print files that would be synced without writing to --dst
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src)
      SRC_DIR="$2"
      shift 2
      ;;
    --dst)
      DST_DIR="$2"
      shift 2
      ;;
    --log-file)
      LOG_FILE="$2"
      shift 2
      ;;
    --interval)
      INTERVAL="$2"
      shift 2
      ;;
    --min-step-delta)
      MIN_STEP_DELTA="$2"
      shift 2
      ;;
    --pid-file)
      PID_FILE="$2"
      shift 2
      ;;
    --once)
      ONCE=1
      shift
      ;;
    --stop)
      STOP_ONLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[sync_ckpt][ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

ts() {
  date -u "+%Y-%m-%dT%H:%M:%SZ"
}

log_info() {
  echo "[sync_ckpt $(ts)] $*"
}

log_warn() {
  echo "[sync_ckpt $(ts)][WARN] $*" >&2
}

if [[ "$STOP_ONLY" -eq 1 ]]; then
  if [[ -z "$PID_FILE" && -n "$SRC_DIR" ]]; then
    PID_FILE="${SRC_DIR}/sync_ckpt.pid"
  fi
  if [[ -z "$PID_FILE" ]]; then
    echo "[sync_ckpt][ERROR] --stop requires --pid-file or --src." >&2
    exit 2
  fi
  if [[ ! -f "$PID_FILE" ]]; then
    log_info "No PID file found at ${PID_FILE}; nothing to stop."
    exit 0
  fi
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    log_info "Stopping sync_ckpt daemon (pid=${OLD_PID})..."
    kill -TERM "$OLD_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      if ! kill -0 "$OLD_PID" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    if kill -0 "$OLD_PID" 2>/dev/null; then
      log_warn "Daemon pid=${OLD_PID} did not exit within 10s; sending SIGKILL."
      kill -KILL "$OLD_PID" 2>/dev/null || true
    fi
  fi
  rm -f "$PID_FILE"
  log_info "Stopped."
  exit 0
fi

if [[ -z "$SRC_DIR" || -z "$DST_DIR" ]]; then
  echo "[sync_ckpt][ERROR] Both --src and --dst are required." >&2
  usage >&2
  exit 2
fi

if ! [[ "$INTERVAL" =~ ^[0-9]+$ ]] || [[ "$INTERVAL" -lt 1 ]]; then
  echo "[sync_ckpt][ERROR] --interval must be a positive integer (got '${INTERVAL}')." >&2
  exit 2
fi

if ! [[ "$MIN_STEP_DELTA" =~ ^[0-9]+$ ]]; then
  echo "[sync_ckpt][ERROR] --min-step-delta must be a non-negative integer (got '${MIN_STEP_DELTA}')." >&2
  exit 2
fi

if [[ -z "$PID_FILE" ]]; then
  PID_FILE="${SRC_DIR}/sync_ckpt.pid"
fi

# Cross-platform mtime:size file fingerprint (Linux GNU stat + BSD/macOS fallback).
file_sig() {
  local f="$1"
  if stat -c '%Y:%s' "$f" 2>/dev/null; then
    return 0
  fi
  stat -f '%m:%z' "$f" 2>/dev/null || echo "0:0"
}

# Extract completed_steps from trainer_state.json without requiring jq.
read_completed_steps() {
  local state_file="${SRC_DIR}/trainer_state.json"
  if [[ ! -f "$state_file" ]]; then
    echo "-1"
    return 0
  fi
  local val
  val="$(grep -oE '"completed_steps"[[:space:]]*:[[:space:]]*[0-9]+' "$state_file" 2>/dev/null | head -n 1 | grep -oE '[0-9]+' || true)"
  if [[ -n "$val" ]]; then
    echo "$val"
  else
    echo "-1"
  fi
}

# Atomically copy a single file to DST_DIR via temporary file + mv.
atomic_copy() {
  local src_file="$1"
  local dst_name="$2"
  local dst_file="${DST_DIR}/${dst_name}"
  local tmp_file="${DST_DIR}/.${dst_name}.tmp.$$"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_info "[dry-run] would copy ${src_file} -> ${dst_file}"
    return 0
  fi

  mkdir -p "$DST_DIR"
  if cp -p "$src_file" "$tmp_file"; then
    if mv -f "$tmp_file" "$dst_file"; then
      return 0
    else
      rm -f "$tmp_file"
      log_warn "Failed to atomically move ${tmp_file} -> ${dst_file}"
      return 1
    fi
  else
    rm -f "$tmp_file"
    log_warn "Failed to copy ${src_file} -> ${tmp_file}"
    return 1
  fi
}

declare -A LAST_SIGS=()
LAST_WEIGHT_SYNC_STEP=-1

# Files inside SRC_DIR to watch (order puts config/state alongside weights cleanly).
WATCH_FILES=(
  "config.json"
  "latest.safetensors"
  "best.safetensors"
  "trainer_state.json"
  "metrics.jsonl"
  "decay_diagnostics.json"
)

sync_pass() {
  local force_weights="${1:-0}"
  local updated=0
  local cur_step
  cur_step="$(read_completed_steps)"

  if [[ ! -d "$SRC_DIR" ]]; then
    return 0
  fi

  local allow_weights=1
  if [[ "$force_weights" -eq 0 && "$MIN_STEP_DELTA" -gt 0 && "$cur_step" -ge 0 && "$LAST_WEIGHT_SYNC_STEP" -ge 0 ]]; then
    local delta=$(( cur_step - LAST_WEIGHT_SYNC_STEP ))
    if [[ "$delta" -lt "$MIN_STEP_DELTA" ]]; then
      allow_weights=0
    fi
  fi

  local synced_latest=0
  for fname in "${WATCH_FILES[@]}"; do
    local src_path="${SRC_DIR}/${fname}"
    if [[ ! -f "$src_path" ]]; then
      continue
    fi
    # Optionally throttle latest.safetensors by step delta (best.safetensors always syncs on improvement).
    if [[ "$fname" == "latest.safetensors" && "$allow_weights" -eq 0 ]]; then
      continue
    fi
    local sig
    sig="$(file_sig "$src_path")"
    if [[ "$force_weights" -eq 0 && "${LAST_SIGS[$fname]:-}" == "$sig" ]]; then
      continue
    fi
    if atomic_copy "$src_path" "$fname"; then
      LAST_SIGS["$fname"]="$sig"
      updated=$((updated + 1))
      if [[ "$fname" == "latest.safetensors" ]]; then
        synced_latest=1
      fi
    fi
  done

  # Sync optional external pipeline log file.
  if [[ -n "$LOG_FILE" && -f "$LOG_FILE" ]]; then
    local log_key="__ext_log__"
    local log_base
    log_base="$(basename "$LOG_FILE")"
    local log_sig
    log_sig="$(file_sig "$LOG_FILE")"
    if [[ "$force_weights" -eq 1 || "${LAST_SIGS[$log_key]:-}" != "$log_sig" ]]; then
      if atomic_copy "$LOG_FILE" "$log_base"; then
        LAST_SIGS["$log_key"]="$log_sig"
        updated=$((updated + 1))
      fi
    fi
  fi

  if [[ "$synced_latest" -eq 1 && "$cur_step" -ge 0 ]]; then
    LAST_WEIGHT_SYNC_STEP="$cur_step"
  fi

  if [[ "$updated" -gt 0 ]]; then
    if [[ "$cur_step" -ge 0 ]]; then
      log_info "Synced ${updated} file(s) at step=${cur_step} -> ${DST_DIR}"
    else
      log_info "Synced ${updated} file(s) -> ${DST_DIR}"
    fi
  fi
}

if [[ "$ONCE" -eq 1 ]]; then
  log_info "Running one-shot sync: ${SRC_DIR} -> ${DST_DIR}"
  sync_pass 1
  log_info "One-shot sync complete."
  exit 0
fi

# Prevent duplicate background daemons sharing the same PID file.
mkdir -p "$(dirname "$PID_FILE")"
if [[ -f "$PID_FILE" ]]; then
  EXISTING_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$EXISTING_PID" ]] && kill -0 "$EXISTING_PID" 2>/dev/null; then
    log_warn "Another sync_ckpt instance is already running (pid=${EXISTING_PID}, pid_file=${PID_FILE}); exiting."
    exit 0
  fi
fi

echo "$$" > "$PID_FILE"

STOP_REQUESTED=0
SLEEP_PID=""

on_signal() {
  STOP_REQUESTED=1
  if [[ -n "$SLEEP_PID" ]]; then
    kill "$SLEEP_PID" 2>/dev/null || true
  fi
}

cleanup() {
  if [[ "$STOP_REQUESTED" -eq 1 ]]; then
    log_info "Shutdown signal received; performing final atomic sync..."
    sync_pass 1 || true
  fi
  if [[ -f "$PID_FILE" ]]; then
    local recorded
    recorded="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ "$recorded" == "$$" ]]; then
      rm -f "$PID_FILE"
    fi
  fi
  log_info "Exiting cleanly."
}

trap on_signal INT TERM
trap cleanup EXIT

log_info "Started background sync daemon (pid=$$, interval=${INTERVAL}s, min_step_delta=${MIN_STEP_DELTA})"
log_info "  src=${SRC_DIR}"
log_info "  dst=${DST_DIR}"
if [[ -n "$LOG_FILE" ]]; then
  log_info "  log=${LOG_FILE}"
fi

while [[ "$STOP_REQUESTED" -eq 0 ]]; do
  sync_pass 0 || log_warn "Sync pass encountered a non-fatal error; will retry."
  if [[ "$STOP_REQUESTED" -ne 0 ]]; then
    break
  fi
  sleep "$INTERVAL" &
  SLEEP_PID=$!
  wait "$SLEEP_PID" 2>/dev/null || true
  SLEEP_PID=""
done
