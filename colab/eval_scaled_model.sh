#!/usr/bin/env bash
# TerSpike v2 — Single-Command Post-Training Export, Verification & Salience Eval Runbook
#
# End-to-end post-training pipeline for `500m` and `3b` checkpoints:
#   1. Converts `best.safetensors` (or specified CKPT_PATH) -> `.snnp` via `--export-packed`
#      and verifies packed MiB against analytical targets:
#        - 500m : ~166.66 MiB (BF16 embed) - 206.66 MiB (FP32 embed)
#        - 3b   : ~859.30 MiB (BF16 embed) - 939.30 MiB (FP32 embed)
#   2. Runs exact packed numerical parity verification (`--generate --verify-packed`)
#      comparing Burn FP32 checkpoint vs bit-packed `.snnp` side-by-side.
#   3. Runs `--diagnose-decay` (+ JSON export) to confirm ultra-long decay channels survived.
#   4. Runs deterministic generation + `--auto-salience --show-salience` benchmark on 3 probes:
#        - Probe 1: Japanese technical explanation
#        - Probe 2: Safe Rust coding prompt (`pub fn binary_search`)
#        - Probe 3: Long prompt with embedded UUID (`7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a`)
#                   + single-token / 1-char condition flip (`ALLOW` -> `DENY`, `許可` -> `禁止`)
#
# Note on `best.safetensors` staging:
#   `snn-cli` loads `<ckpt-dir>/latest.safetensors` + `<ckpt-dir>/config.json`. When CKPT_PATH
#   points to `best.safetensors` (or any file not named `latest.safetensors`), this script
#   creates a clean temporary staging directory (cleaned up on EXIT) symlinking `latest.safetensors`
#   to CKPT_PATH so the real training checkpoint directory is never modified.
#
# Usage:
#   PRESET=500m CKPT_PATH=/content/work/ckpt_500m/best.safetensors \
#     TOKENIZER=/content/work/data/v2_bpe16k.json \
#     OUT_DIR=/content/drive/MyDrive/terspike/eval_500m \
#     bash colab/eval_scaled_model.sh
#
#   # CPU-safe dry-run:
#   PRESET=3b bash colab/eval_scaled_model.sh --dry-run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRY_RUN=0
PRESET="${PRESET:-500m}"
CKPT_PATH="${CKPT_PATH:-}"
TOKENIZER="${TOKENIZER:-}"
OUT_DIR="${OUT_DIR:-}"
SNN_CLI="${SNN_CLI:-}"
USE_PACKED_GPU="${USE_PACKED_GPU:-auto}"
MAX_TOKENS="${MAX_TOKENS:-96}"
VERIFY_MAX_TOKENS="${VERIFY_MAX_TOKENS:-32}"
SEED="${SEED:-42}"
REP_PENALTY="${REP_PENALTY:-1.15}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset)
      PRESET="$2"
      shift 2
      ;;
    --ckpt-path)
      CKPT_PATH="$2"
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
    --packed-gpu)
      USE_PACKED_GPU="1"
      shift
      ;;
    --packed-cpu)
      USE_PACKED_GPU="0"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: eval_scaled_model.sh [OPTIONS]

Options / Environment Variables:
  --preset <500m|3b>      Model preset (env: PRESET, default: 500m)
  --ckpt-path <PATH>      Path to best.safetensors or latest.safetensors (env: CKPT_PATH)
  --tokenizer <PATH>      Path to v2_bpe16k.json (env: TOKENIZER)
  --out-dir <DIR>         Output directory for .snnp, decay JSON, and probe logs (env: OUT_DIR)
  --snn-cli <PATH>        Path to snn-cli binary (env: SNN_CLI, auto-detected if unset)
  --packed-gpu            Force --packed-gpu during generation probes (env: USE_PACKED_GPU=1)
  --packed-cpu            Force CPU --load-packed inference (env: USE_PACKED_GPU=0)
  --dry-run               Print full 4-step evaluation plan, run --dry-run-vram if available, exit 0
  -h, --help              Show this help message
EOF
      exit 0
      ;;
    *)
      echo "[eval_scaled][ERROR] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }
log_info() { echo "[eval_scaled $(ts)] $*"; }
log_warn() { echo "[eval_scaled $(ts)][WARN] $*" >&2; }
log_err() { echo "[eval_scaled $(ts)][ERROR] $*" >&2; }

PRESET="${PRESET,,}"
case "$PRESET" in
  500m)
    EXPECTED_SNNP_LOW_MIB="166.7"
    EXPECTED_SNNP_HIGH_MIB="206.7"
    EXPECTED_SNNP_DESC="~166.7-206.7 MiB (166.66 MiB BF16 embed / 206.66 MiB FP32 embed)"
    ;;
  3b)
    EXPECTED_SNNP_LOW_MIB="859.3"
    EXPECTED_SNNP_HIGH_MIB="939.3"
    EXPECTED_SNNP_DESC="~859.3-939.3 MiB (859.30 MiB BF16 embed / 939.30 MiB FP32 embed)"
    ;;
  *)
    log_err "PRESET must be '500m' or '3b' (got '${PRESET}')."
    exit 2
    ;;
esac

if [[ -d "/content" ]]; then
  DEFAULT_WORK_ROOT="/content/work"
else
  DEFAULT_WORK_ROOT="${WORKSPACE:-/workspace}"
fi

CKPT_PATH="${CKPT_PATH:-${DEFAULT_WORK_ROOT}/ckpt_${PRESET}/best.safetensors}"
TOKENIZER="${TOKENIZER:-${DEFAULT_WORK_ROOT}/data/v2_bpe16k.json}"
OUT_DIR="${OUT_DIR:-${DEFAULT_WORK_ROOT}/eval_${PRESET}}"

# Locate snn-cli binary
resolve_snn_cli() {
  if [[ -n "$SNN_CLI" ]]; then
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

# Resolve --packed-gpu flag (auto enables only when nvidia-smi reports a GPU and not dry-run)
PACKED_GPU_ARGS=()
if [[ "$USE_PACKED_GPU" == "1" ]]; then
  PACKED_GPU_ARGS=(--packed-gpu)
elif [[ "$USE_PACKED_GPU" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    PACKED_GPU_ARGS=(--packed-gpu)
  fi
fi

SNNP_PATH="${OUT_DIR}/terspike_v2_${PRESET}.snnp"
DECAY_JSON="${OUT_DIR}/decay_diagnostics_${PRESET}.json"
VERIFY_LOG="${OUT_DIR}/verify_packed_${PRESET}.log"
SUMMARY_TXT="${OUT_DIR}/eval_summary_${PRESET}.txt"

# ---------------------------------------------------------------------------
# Deterministic Evaluation Probes (with UUID + single-token / 1-char flip)
# ---------------------------------------------------------------------------
PROBE_UUID="7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a"

PROMPT_P1_JA=$'Rustの所有権システム、借用チェッカー、ライフタイムがメモリ安全性をどのように保証するかを技術的に説明してください。\n解説:'

PROMPT_P2_RUST='/// Safe generic binary search on a sorted slice in Rust (zero unsafe).
pub fn binary_search<T: Ord>(slice: &[T], target: &T) -> Option<usize> {
'

LONG_BG="System audit log entry 001: routine heartbeat OK on node alpha-01. System audit log entry 002: cache flush completed in 12ms. System audit log entry 003: metrics snapshot written to disk without errors. System audit log entry 004: background compaction idle. System audit log entry 005: network latency 0.4ms nominal."

PROMPT_P3A_ALLOW="${LONG_BG} CRITICAL SECURITY RECORD: session_uuid=${PROBE_UUID} | access_policy=ALLOW | 判定条件=許可. Question: Repeat the exact session_uuid and state whether access_policy is ALLOW or DENY (許可 or 禁止). Answer:"

PROMPT_P3B_DENY="${LONG_BG} CRITICAL SECURITY RECORD: session_uuid=${PROBE_UUID} | access_policy=DENY | 判定条件=禁止. Question: Repeat the exact session_uuid and state whether access_policy is ALLOW or DENY (許可 or 禁止). Answer:"

# ---------------------------------------------------------------------------
# Print Evaluation Plan
# ---------------------------------------------------------------------------
CKPT_SRC_DIR="$(dirname "$CKPT_PATH")"
CKPT_BASENAME="$(basename "$CKPT_PATH")"
STAGED_CKPT_DIR=""

log_info "================ TerSpike v2 Scaled Evaluation Plan ================"
log_info "Preset            : ${PRESET} (expected .snnp size: ${EXPECTED_SNNP_DESC})"
log_info "Checkpoint        : ${CKPT_PATH} (config: ${CKPT_SRC_DIR}/config.json)"
log_info "Tokenizer         : ${TOKENIZER}"
log_info "Output Directory  : ${OUT_DIR}"
log_info "Exported .snnp    : ${SNNP_PATH}"
log_info "Decay JSON        : ${DECAY_JSON}"
log_info "Packed GPU Mode   : ${USE_PACKED_GPU} (flags: ${PACKED_GPU_ARGS[*]:-<cpu-packed>})"
log_info "Binary            : ${SNN_CLI_BIN}"
log_info "Step 1            : --ckpt-dir <staged> --export-packed ${SNNP_PATH}"
log_info "Step 2            : --generate --ckpt-dir <staged> --load-packed ${SNNP_PATH} --verify-packed --temperature 0.0 --max-tokens ${VERIFY_MAX_TOKENS}"
log_info "Step 3            : --diagnose-decay --load-packed ${SNNP_PATH} --diagnose-json ${DECAY_JSON}"
log_info "Step 4            : 3 deterministic probes (JA tech, Rust binary_search, UUID ${PROBE_UUID} + ALLOW->DENY / 許可->禁止 flip) with --auto-salience --show-salience"

if [[ "$DRY_RUN" -eq 1 ]]; then
  if [[ -x "$SNN_CLI_BIN" ]] || command -v "$SNN_CLI_BIN" >/dev/null 2>&1; then
    log_info "Running zero-allocation --dry-run-vram reference check for preset=${PRESET}..."
    "$SNN_CLI_BIN" \
      --preset "$PRESET" \
      --bf16 \
      --grad-checkpoint \
      --bitlinear-all \
      --dynamic-decay \
      --anchored-decay \
      --tie-embeddings \
      --seq-len 1024 \
      --dry-run-vram
  else
    log_warn "snn-cli binary not found at '${SNN_CLI_BIN}'; skipping live --dry-run-vram reference."
  fi
  log_info "[dry-run] Evaluation plan validated (exiting 0 without loading model weights)."
  exit 0
fi

# ---------------------------------------------------------------------------
# Validate inputs & stage best.safetensors safely for snn-cli --ckpt-dir
# ---------------------------------------------------------------------------
if [[ ! -x "$SNN_CLI_BIN" ]] && ! command -v "$SNN_CLI_BIN" >/dev/null 2>&1; then
  log_err "snn-cli binary not found at '${SNN_CLI_BIN}'."
  exit 1
fi
if [[ ! -f "$CKPT_PATH" ]]; then
  log_err "CKPT_PATH not found: ${CKPT_PATH}"
  exit 1
fi
if [[ ! -f "${CKPT_SRC_DIR}/config.json" ]]; then
  log_err "Missing config.json alongside checkpoint: ${CKPT_SRC_DIR}/config.json"
  exit 1
fi
if [[ ! -f "$TOKENIZER" ]]; then
  log_err "TOKENIZER not found: ${TOKENIZER}"
  exit 1
fi

mkdir -p "$OUT_DIR"

cleanup_staging() {
  if [[ -n "$STAGED_CKPT_DIR" && -d "$STAGED_CKPT_DIR" ]]; then
    rm -rf "$STAGED_CKPT_DIR"
  fi
}
trap cleanup_staging EXIT INT TERM

if [[ "$CKPT_BASENAME" == "latest.safetensors" ]]; then
  EVAL_CKPT_DIR="$CKPT_SRC_DIR"
else
  STAGED_CKPT_DIR="$(mktemp -d -t terspike_eval_ckpt.XXXXXX)"
  ABS_CKPT_PATH="$(cd "$CKPT_SRC_DIR" && pwd)/${CKPT_BASENAME}"
  ABS_CFG_PATH="$(cd "$CKPT_SRC_DIR" && pwd)/config.json"
  ln -s "$ABS_CKPT_PATH" "${STAGED_CKPT_DIR}/latest.safetensors" 2>/dev/null \
    || cp -p "$ABS_CKPT_PATH" "${STAGED_CKPT_DIR}/latest.safetensors"
  ln -s "$ABS_CFG_PATH" "${STAGED_CKPT_DIR}/config.json" 2>/dev/null \
    || cp -p "$ABS_CFG_PATH" "${STAGED_CKPT_DIR}/config.json"
  EVAL_CKPT_DIR="$STAGED_CKPT_DIR"
  log_info "Staged ${CKPT_BASENAME} -> ${EVAL_CKPT_DIR}/latest.safetensors (read-only view; original ckpt dir untouched)"
fi

# ---------------------------------------------------------------------------
# Step 1: Export best.safetensors -> .snnp and check packed MiB
# ---------------------------------------------------------------------------
log_info "=== [Step 1/4] Exporting bit-packed .snnp -> ${SNNP_PATH} ==="
"$SNN_CLI_BIN" \
  --ckpt-dir "$EVAL_CKPT_DIR" \
  --export-packed "$SNNP_PATH" | tee "${OUT_DIR}/export_packed_${PRESET}.log"

SNNP_BYTES="$(stat -c '%s' "$SNNP_PATH" 2>/dev/null || stat -f '%z' "$SNNP_PATH")"
SNNP_MIB="$(awk -v b="$SNNP_BYTES" 'BEGIN { printf "%.2f", b / 1048576.0 }')"
SIZE_CHECK="$(awk -v m="$SNNP_MIB" -v lo="$EXPECTED_SNNP_LOW_MIB" -v hi="$EXPECTED_SNNP_HIGH_MIB" 'BEGIN {
  if (m >= (lo - 10.0) && m <= (hi + 10.0)) print "WITHIN_EXPECTED_BAND";
  else print "OUTSIDE_EXPECTED_BAND";
}')"
log_info "Exported .snnp size: ${SNNP_MIB} MiB (${SNNP_BYTES} B) vs expected ${EXPECTED_SNNP_DESC} -> ${SIZE_CHECK}"

# ---------------------------------------------------------------------------
# Step 2: Exact Packed Verification (--verify-packed)
# ---------------------------------------------------------------------------
log_info "=== [Step 2/4] Running --verify-packed (Burn FP32 vs Packed .snnp parity) ==="
"$SNN_CLI_BIN" \
  --generate \
  --ckpt-dir "$EVAL_CKPT_DIR" \
  --load-packed "$SNNP_PATH" \
  ${PACKED_GPU_ARGS[@]+"${PACKED_GPU_ARGS[@]}"} \
  --tokenizer "$TOKENIZER" \
  --verify-packed \
  --prompt "Rustの所有権システムとライフタイムの基本:" \
  --max-tokens "$VERIFY_MAX_TOKENS" \
  --temperature 0.0 \
  --top-k 0 \
  --rep-penalty 1.0 \
  --seed "$SEED" | tee "$VERIFY_LOG"

# ---------------------------------------------------------------------------
# Step 3: Multiscale Decay Survival Diagnostics (--diagnose-decay)
# ---------------------------------------------------------------------------
log_info "=== [Step 3/4] Running --diagnose-decay -> ${DECAY_JSON} ==="
"$SNN_CLI_BIN" \
  --diagnose-decay \
  --load-packed "$SNNP_PATH" \
  --diagnose-json "$DECAY_JSON" | tee "${OUT_DIR}/diagnose_decay_${PRESET}.log"

# ---------------------------------------------------------------------------
# Step 4: 3 Deterministic Probes + Semantic Salience Auto-Pinning Benchmark
# ---------------------------------------------------------------------------
run_probe() {
  local tag="$1"
  local prompt="$2"
  local log_path="${OUT_DIR}/probe_${tag}_${PRESET}.log"
  log_info "=== [Step 4/4] Probe '${tag}' (--auto-salience --show-salience, greedy T=0.0) ==="
  "$SNN_CLI_BIN" \
    --generate \
    --load-packed "$SNNP_PATH" \
    ${PACKED_GPU_ARGS[@]+"${PACKED_GPU_ARGS[@]}"} \
    --tokenizer "$TOKENIZER" \
    --prompt "$prompt" \
    --max-tokens "$MAX_TOKENS" \
    --temperature 0.0 \
    --top-k 0 \
    --rep-penalty "$REP_PENALTY" \
    --seed "$SEED" \
    --auto-salience \
    --show-salience | tee "$log_path"
}

run_probe "1_ja_tech" "$PROMPT_P1_JA"
run_probe "2_rust_code" "$PROMPT_P2_RUST"
run_probe "3a_salience_uuid_allow" "$PROMPT_P3A_ALLOW"
run_probe "3b_salience_uuid_deny" "$PROMPT_P3B_DENY"

# ---------------------------------------------------------------------------
# Summary Report
# ---------------------------------------------------------------------------
VERIFY_LINE="$(grep -E 'verify_packed \|' "$VERIFY_LOG" | tail -n 1 || echo 'verify_packed summary not found')"
{
  echo "TerSpike v2 Scaled Evaluation Summary (${PRESET})"
  echo "Timestamp      : $(ts)"
  echo "Checkpoint     : ${CKPT_PATH}"
  echo "Packed .snnp   : ${SNNP_PATH} (${SNNP_MIB} MiB | expected ${EXPECTED_SNNP_DESC} | ${SIZE_CHECK})"
  echo "Verify Packed  : ${VERIFY_LINE}"
  echo "Decay JSON     : ${DECAY_JSON}"
  echo "Probe 1 (JA)   : ${OUT_DIR}/probe_1_ja_tech_${PRESET}.log"
  echo "Probe 2 (Rust) : ${OUT_DIR}/probe_2_rust_code_${PRESET}.log"
  echo "Probe 3a ALLOW : ${OUT_DIR}/probe_3a_salience_uuid_allow_${PRESET}.log"
  echo "Probe 3b DENY  : ${OUT_DIR}/probe_3b_salience_uuid_deny_${PRESET}.log"
} | tee "$SUMMARY_TXT"

log_info "All 4 evaluation stages complete! Summary saved to ${SUMMARY_TXT}"
