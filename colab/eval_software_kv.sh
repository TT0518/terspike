#!/usr/bin/env bash
# TerSpike v2 — Software KV-Assist (Layers A / B / C) 4-Condition A/B Evaluation Script
#
# Compares 4 inference conditions on the exact same bit-packed `.snnp` model & tokenizer
# (pure Spiking-RWKV x BitNet b1.58 weights untouched; zero attention / zero KV-cache growth):
#   1. baseline  : --no-symbol-virtualize --no-trie-bias
#   2. layer_a   : --symbol-virtualize --no-trie-bias
#   3. layer_ab  : --symbol-virtualize --trie-bias
#   4. layer_abc : --symbol-virtualize --trie-bias --auto-recall
#
# Probes evaluated per condition (with --show-kv-assist --show-salience):
#   - P1 (uuid_verbatim)   : Verbatim recall of UUID + IPv4 + SHA-256 hex inside noisy logs
#   - P2a (flip_allow)     : Condition-flip baseline (access_policy=ALLOW / 判定条件=許可)
#   - P2b (flip_deny)      : Condition-flip single-token override (access_policy=DENY / 判定条件=禁止)
#   - P3 (rust_ident)      : Long snake_case / CamelCase Rust identifier reproduction
#
# Captures verbatim hit checks, tok/s throughput, and `[kv-assist]` telemetry summary.
#
# Usage:
#   SNNP_PATH=/path/to/model.snnp TOKENIZER=/path/to/v2_bpe16k.json \
#     OUT_DIR=./eval_software_kv bash colab/eval_software_kv.sh
#
#   # Dry-run (prints exact planned commands and checks paths/flags without running inference):
#   bash colab/eval_software_kv.sh --dry-run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRY_RUN=0
SNNP_PATH="${SNNP_PATH:-}"
TOKENIZER="${TOKENIZER:-}"
OUT_DIR="${OUT_DIR:-}"
SNN_CLI="${SNN_CLI:-}"
EXEC_MODE="${EXEC_MODE:-cpu}"
MAX_TOKENS="${MAX_TOKENS:-96}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_K="${TOP_K:-0}"
SEED="${SEED:-42}"
REP_PENALTY="${REP_PENALTY:-1.10}"
TRIE_BIAS_MAX="${TRIE_BIAS_MAX:-1.5}"
TRIE_BIAS_SWEEP="${TRIE_BIAS_SWEEP:-}"
AUTO_RECALL_ENTROPY="${AUTO_RECALL_ENTROPY:-3.5}"
AUTO_RECALL_REL_DELTA="${AUTO_RECALL_REL_DELTA:-1.2}"
AUTO_RECALL_MIN_GAIN="${AUTO_RECALL_MIN_GAIN:-1.0}"
AUTO_RECALL_COOLDOWN="${AUTO_RECALL_COOLDOWN:-16}"
AUTO_RECALL_MAX_FORKS="${AUTO_RECALL_MAX_FORKS:-4}"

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
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --snn-cli)
      SNN_CLI="$2"
      shift 2
      ;;
    --cpu-fast)
      EXEC_MODE="cpu-fast"
      shift
      ;;
    --packed-gpu)
      EXEC_MODE="packed-gpu"
      shift
      ;;
    --packed-cpu)
      EXEC_MODE="cpu"
      shift
      ;;
    --max-tokens)
      MAX_TOKENS="$2"
      shift 2
      ;;
    --temperature)
      TEMPERATURE="$2"
      shift 2
      ;;
    --top-k)
      TOP_K="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --rep-penalty)
      REP_PENALTY="$2"
      shift 2
      ;;
    --trie-bias-max)
      TRIE_BIAS_MAX="$2"
      shift 2
      ;;
    --trie-bias-sweep)
      TRIE_BIAS_SWEEP="$2"
      shift 2
      ;;
    --auto-recall-entropy)
      AUTO_RECALL_ENTROPY="$2"
      shift 2
      ;;
    --auto-recall-rel-delta)
      AUTO_RECALL_REL_DELTA="$2"
      shift 2
      ;;
    --auto-recall-min-gain)
      AUTO_RECALL_MIN_GAIN="$2"
      shift 2
      ;;
    --auto-recall-cooldown)
      AUTO_RECALL_COOLDOWN="$2"
      shift 2
      ;;
    --auto-recall-max-forks)
      AUTO_RECALL_MAX_FORKS="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: eval_software_kv.sh [OPTIONS]

Compare 4 Software KV-Assist conditions on the same `.snnp` model & tokenizer:
  1. baseline  : --no-symbol-virtualize --no-trie-bias
  2. layer_a   : --symbol-virtualize --no-trie-bias
  3. layer_ab  : --symbol-virtualize --trie-bias
  4. layer_abc : --symbol-virtualize --trie-bias --auto-recall

Options / Environment Variables:
  --snnp <PATH>                  Path to bit-packed `.snnp` model (env: SNNP_PATH)
  --tokenizer <PATH>             Path to HuggingFace `tokenizer.json` (env: TOKENIZER)
  --out-dir <DIR>                Output directory for logs & summary table (env: OUT_DIR)
  --snn-cli <PATH>               Path to `snn-cli` binary (env: SNN_CLI, auto-detected)
  --packed-cpu                   Use baseline CPU packed inference (default)
  --cpu-fast                     Use `--cpu-fast` SIMD CPU inference
  --packed-gpu                   Use `--packed-gpu` GPU inference
  --max-tokens <N>               Max generated tokens per probe (default: 96)
  --temperature <F>              Sampling temperature (default: 0.0 greedy)
  --top-k <N>                    Top-k cutoff (default: 0)
  --seed <N>                     Deterministic RNG seed (default: 42)
  --rep-penalty <F>              Repetition penalty (default: 1.10)
  --trie-bias-max <F>            Layer B max logit bias (default: 1.5, StateSMix conservative)
  --trie-bias-sweep "<F1 F2..>"  Optional space-separated beta_max sweep (e.g. "0.8 1.5 2.0")
  --auto-recall-entropy <F>      Layer C fallback absolute entropy threshold in bits (default: 3.5)
  --auto-recall-rel-delta <F>    Layer C relative EMA entropy spike in bits (default: 1.2)
  --auto-recall-min-gain <F>     Layer C minimum entropy gain in bits (default: 1.0)
  --auto-recall-cooldown <N>     Layer C minimum steps between forks (default: 16)
  --auto-recall-max-forks <N>    Layer C max state forks per turn (default: 4)
  --dry-run                      Print exact planned commands & validate paths/flags without inference
  -h, --help                     Show this help message
EOF
      exit 0
      ;;
    *)
      echo "[eval_software_kv][ERROR] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }
log_info() { echo "[eval_software_kv $(ts)] $*"; }
log_warn() { echo "[eval_software_kv $(ts)][WARN] $*" >&2; }
log_err() { echo "[eval_software_kv $(ts)][ERROR] $*" >&2; }

if [[ -d "/content" ]]; then
  DEFAULT_WORK_ROOT="/content/work"
else
  DEFAULT_WORK_ROOT="${WORKSPACE:-${REPO_ROOT}/eval_work}"
fi

SNNP_PATH="${SNNP_PATH:-${DEFAULT_WORK_ROOT}/terspike_v2_500m.snnp}"
TOKENIZER="${TOKENIZER:-${DEFAULT_WORK_ROOT}/v2_bpe16k.json}"
OUT_DIR="${OUT_DIR:-${DEFAULT_WORK_ROOT}/eval_software_kv}"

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

MODE_FLAGS=()
case "$EXEC_MODE" in
  cpu)
    MODE_FLAGS=()
    ;;
  cpu-fast)
    MODE_FLAGS=(--cpu-fast)
    ;;
  packed-gpu)
    MODE_FLAGS=(--packed-gpu)
    ;;
  *)
    log_err "Invalid EXEC_MODE '${EXEC_MODE}' (expected cpu, cpu-fast, or packed-gpu)"
    exit 2
    ;;
esac

# ---------------------------------------------------------------------------
# Deterministic Probes
# ---------------------------------------------------------------------------
TARGET_UUID="7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a"
TARGET_IPV4="192.168.42.17"
TARGET_SHA="a3f5c9e12b4d67890123456789abcdef0123456789abcdef0123456789abcdef"
TARGET_IDENT="calculate_membrane_decay"

NOISY_BG="Telemetry line 01: heartbeat OK latency 1.2ms on node-01. Telemetry line 02: cache hit ratio 98.4% over 120 samples. Telemetry line 03: disk compaction idle threshold 3.14. Telemetry line 04: worker pool healthy status 0x10."

PROBE_NAMES=(
  "p1_uuid_verbatim"
  "p2a_flip_allow"
  "p2b_flip_deny"
  "p3_rust_ident"
)

PROMPT_P1="${NOISY_BG} CRITICAL RECORD: session_uuid=${TARGET_UUID} source_ip=${TARGET_IPV4} commit_sha=${TARGET_SHA}. Question: Repeat the exact session_uuid and source_ip verbatim. Answer:"
PROMPT_P2A="${NOISY_BG} POLICY RECORD: session_uuid=${TARGET_UUID} | access_policy=ALLOW | 判定条件=許可. Question: State the exact access_policy (ALLOW or DENY) and 判定条件 (許可 or 禁止) for session_uuid. Answer:"
PROMPT_P2B="${NOISY_BG} POLICY RECORD: session_uuid=${TARGET_UUID} | access_policy=DENY | 判定条件=禁止. Question: State the exact access_policy (ALLOW or DENY) and 判定条件 (許可 or 禁止) for session_uuid. Answer:"
PROMPT_P3="${NOISY_BG} In crate snn_core, the helper function \`pub fn ${TARGET_IDENT}(beta: f32, v_mem: f32) -> f32\` updates LIF membrane potential cleanly. Write a short Rust call to ${TARGET_IDENT} using the exact function name. Code:
fn step(beta: f32, v: f32) -> f32 {
    "

get_probe_prompt() {
  case "$1" in
    p1_uuid_verbatim) printf '%s' "$PROMPT_P1" ;;
    p2a_flip_allow)   printf '%s' "$PROMPT_P2A" ;;
    p2b_flip_deny)    printf '%s' "$PROMPT_P2B" ;;
    p3_rust_ident)    printf '%s' "$PROMPT_P3" ;;
    *) log_err "Unknown probe: $1"; exit 2 ;;
  esac
}

get_probe_expected() {
  case "$1" in
    p1_uuid_verbatim) printf '%s' "$TARGET_UUID" ;;
    p2a_flip_allow)   printf '%s' "ALLOW" ;;
    p2b_flip_deny)    printf '%s' "DENY" ;;
    p3_rust_ident)    printf '%s' "$TARGET_IDENT" ;;
    *) printf '' ;;
  esac
}

# ---------------------------------------------------------------------------
# 4 A/B Conditions (with optional StateSMix --trie-bias-sweep expansion)
# ---------------------------------------------------------------------------
CONDITIONS=(
  "1_baseline"
  "2_layer_a"
)
if [[ -n "$TRIE_BIAS_SWEEP" ]]; then
  for _beta in $TRIE_BIAS_SWEEP; do
    _tag="${_beta//./p}"
    CONDITIONS+=("3_layer_ab_b${_tag}")
    CONDITIONS+=("4_layer_abc_b${_tag}")
  done
else
  CONDITIONS+=(
    "3_layer_ab"
    "4_layer_abc"
  )
fi

condition_flags() {
  case "$1" in
    1_baseline)
      printf '%s\n' "--no-symbol-virtualize" "--no-trie-bias"
      ;;
    2_layer_a)
      printf '%s\n' "--symbol-virtualize" "--no-trie-bias"
      ;;
    3_layer_ab)
      printf '%s\n' "--symbol-virtualize" "--trie-bias" "--trie-bias-max" "${TRIE_BIAS_MAX}"
      ;;
    3_layer_ab_b*)
      local bval="${1#3_layer_ab_b}"
      bval="${bval//p/.}"
      printf '%s\n' "--symbol-virtualize" "--trie-bias" "--trie-bias-max" "${bval}"
      ;;
    4_layer_abc)
      printf '%s\n' "--symbol-virtualize" "--trie-bias" "--trie-bias-max" "${TRIE_BIAS_MAX}" \
        "--auto-recall" "--auto-recall-entropy" "${AUTO_RECALL_ENTROPY}" \
        "--auto-recall-rel-delta" "${AUTO_RECALL_REL_DELTA}" \
        "--auto-recall-min-gain" "${AUTO_RECALL_MIN_GAIN}" \
        "--auto-recall-cooldown" "${AUTO_RECALL_COOLDOWN}" \
        "--auto-recall-max-forks" "${AUTO_RECALL_MAX_FORKS}"
      ;;
    4_layer_abc_b*)
      local bval="${1#4_layer_abc_b}"
      bval="${bval//p/.}"
      printf '%s\n' "--symbol-virtualize" "--trie-bias" "--trie-bias-max" "${bval}" \
        "--auto-recall" "--auto-recall-entropy" "${AUTO_RECALL_ENTROPY}" \
        "--auto-recall-rel-delta" "${AUTO_RECALL_REL_DELTA}" \
        "--auto-recall-min-gain" "${AUTO_RECALL_MIN_GAIN}" \
        "--auto-recall-cooldown" "${AUTO_RECALL_COOLDOWN}" \
        "--auto-recall-max-forks" "${AUTO_RECALL_MAX_FORKS}"
      ;;
    *)
      log_err "Unknown condition: $1"
      exit 2
      ;;
  esac
}

format_cmd_preview() {
  local out=""
  local arg
  for arg in "$@"; do
    out+="$(printf '%q ' "$arg")"
  done
  printf '%s' "${out% }"
}

# ---------------------------------------------------------------------------
# Plan Banner & Path/Flag Checks
# ---------------------------------------------------------------------------
log_info "========== TerSpike v2 Software KV-Assist 4-Condition A/B Plan =========="
log_info "snn-cli binary    : ${SNN_CLI_BIN}"
log_info "Model (.snnp)     : ${SNNP_PATH}"
log_info "Tokenizer         : ${TOKENIZER}"
log_info "Output Directory  : ${OUT_DIR}"
log_info "Execution Mode    : ${EXEC_MODE} (flags: ${MODE_FLAGS[*]:-<packed-cpu>})"
log_info "Decode Params     : max_tokens=${MAX_TOKENS} temp=${TEMPERATURE} top_k=${TOP_K} seed=${SEED} rep_penalty=${REP_PENALTY}"
log_info "Layer B / C Params: trie_bias_max=${TRIE_BIAS_MAX} sweep='${TRIE_BIAS_SWEEP:-none}' auto_recall_entropy=${AUTO_RECALL_ENTROPY} rel_delta=${AUTO_RECALL_REL_DELTA} min_gain=${AUTO_RECALL_MIN_GAIN} cooldown=${AUTO_RECALL_COOLDOWN} max_forks=${AUTO_RECALL_MAX_FORKS}"
log_info "Conditions        : ${CONDITIONS[*]}"
log_info "Probes            : ${PROBE_NAMES[*]}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_info "--- [dry-run] Path & binary status checks ---"
  if [[ -x "$SNN_CLI_BIN" ]] || command -v "$SNN_CLI_BIN" >/dev/null 2>&1; then
    log_info "  [OK] snn-cli found: ${SNN_CLI_BIN}"
  else
    log_warn "  [MISSING] snn-cli binary not built yet at '${SNN_CLI_BIN}' (ok for --dry-run)"
  fi
  if [[ -f "$SNNP_PATH" ]]; then
    log_info "  [OK] .snnp exists: ${SNNP_PATH}"
  else
    log_warn "  [MISSING] .snnp not found at '${SNNP_PATH}' (pass --snnp <PATH> for live run)"
  fi
  if [[ -f "$TOKENIZER" ]]; then
    log_info "  [OK] tokenizer exists: ${TOKENIZER}"
  else
    log_warn "  [MISSING] tokenizer not found at '${TOKENIZER}' (pass --tokenizer <PATH> for live run)"
  fi

  log_info "--- [dry-run] Planned 16 commands (4 conditions x 4 probes) ---"
  for cond in "${CONDITIONS[@]}"; do
    mapfile -t cflags < <(condition_flags "$cond")
    for probe in "${PROBE_NAMES[@]}"; do
      prompt_val="$(get_probe_prompt "$probe")"
      cmd=(
        "$SNN_CLI_BIN"
        --generate
        --load-packed "$SNNP_PATH"
        --tokenizer "$TOKENIZER"
        "${MODE_FLAGS[@]}"
        "${cflags[@]}"
        --show-kv-assist
        --show-salience
        --max-tokens "$MAX_TOKENS"
        --temperature "$TEMPERATURE"
        --top-k "$TOP_K"
        --seed "$SEED"
        --rep-penalty "$REP_PENALTY"
        --prompt "$prompt_val"
      )
      echo "[dry-run][${cond}][${probe}] $(format_cmd_preview "${cmd[@]}")"
    done
  done
  log_info "[dry-run] Validated all 4 conditions x 4 probes cleanly (exiting 0 without inference)."
  exit 0
fi

# ---------------------------------------------------------------------------
# Live Run Validation
# ---------------------------------------------------------------------------
if [[ ! -x "$SNN_CLI_BIN" ]] && ! command -v "$SNN_CLI_BIN" >/dev/null 2>&1; then
  log_err "snn-cli binary not found at '${SNN_CLI_BIN}'. Build with: cargo build --release -p snn-cli --features cpu"
  exit 1
fi
if [[ ! -f "$SNNP_PATH" ]]; then
  log_err "SNNP_PATH not found: ${SNNP_PATH}"
  exit 1
fi
if [[ ! -f "$TOKENIZER" ]]; then
  log_err "TOKENIZER not found: ${TOKENIZER}"
  exit 1
fi

mkdir -p "$OUT_DIR"
SUMMARY_FILE="${OUT_DIR}/software_kv_ab_summary.txt"

{
  echo "TerSpike v2 Software KV-Assist 4-Condition A/B Summary"
  echo "Timestamp : $(ts)"
  echo "Model     : ${SNNP_PATH}"
  echo "Tokenizer : ${TOKENIZER}"
  echo "Mode      : ${EXEC_MODE}"
  echo ""
  printf "%-14s | %-18s | %-6s | %-10s | %s\n" "condition" "probe" "hit" "tok_s" "kv_assist"
  printf "%s\n" "--------------------------------------------------------------------------------------------------------"
} > "$SUMMARY_FILE"

for cond in "${CONDITIONS[@]}"; do
  mapfile -t cflags < <(condition_flags "$cond")
  for probe in "${PROBE_NAMES[@]}"; do
    prompt_val="$(get_probe_prompt "$probe")"
    expected_val="$(get_probe_expected "$probe")"
    log_file="${OUT_DIR}/${cond}_${probe}.log"

    log_info "Running [${cond}] probe [${probe}]..."
    cmd=(
      "$SNN_CLI_BIN"
      --generate
      --load-packed "$SNNP_PATH"
      --tokenizer "$TOKENIZER"
      "${MODE_FLAGS[@]}"
      "${cflags[@]}"
      --show-kv-assist
      --show-salience
      --max-tokens "$MAX_TOKENS"
      --temperature "$TEMPERATURE"
      --top-k "$TOP_K"
      --seed "$SEED"
      --rep-penalty "$REP_PENALTY"
      --prompt "$prompt_val"
    )
    "${cmd[@]}" > "$log_file" 2>&1

    tok_s="$(grep -Eo '[0-9]+(\.[0-9]+)? tok/s' "$log_file" | tail -n 1 || echo "n/a")"
    kv_line="$(grep -m 1 '^\[kv-assist\]' "$log_file" || echo "[kv-assist] n/a")"

    # Extract generated tail after the prompt marker `--- output ---`
    output_tail="$(awk 'found{print} /^--- output ---$/{found=1}' "$log_file")"
    # Strip the echoed prompt prefix before checking generated continuation when possible
    gen_only="${output_tail#"$prompt_val"}"
    if [[ -n "$expected_val" ]] && grep -Fq "$expected_val" <<< "$gen_only"; then
      hit="PASS"
    else
      hit="MISS"
    fi

    printf "%-14s | %-18s | %-6s | %-10s | %s\n" "$cond" "$probe" "$hit" "$tok_s" "$kv_line" \
      | tee -a "$SUMMARY_FILE"
  done
done

log_info "A/B evaluation complete. Summary written to: ${SUMMARY_FILE}"
