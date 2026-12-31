#!/usr/bin/env bash
# TerSpike — RWKV-7 Stage 1 vs Stage 2 PTQ Conversion & Inference Benchmark Script
#
# Runs 3 controlled conversions on the exact same input `.safetensors` & calibration data:
#   1) Stage 1 (`ffn-ternary`):
#        --quant-scope ffn-ternary
#   2) Stage 2 Safe Fallback (`full-ternary` w/ cos_sim >= 0.96 auto-INT8 fallback):
#        --quant-scope full-ternary --fallback-cos-sim 0.96
#   3) Stage 2 No Fallback (`full-ternary` w/ fallback disabled):
#        --quant-scope full-ternary --fallback-cos-sim 0.0
#
# Runs `snn-cli infer-rwkv7` on each resulting `.snnp` (`SNNP0003`) checkpoint and
# aggregates a Markdown + JSON comparison table:
#   .snnp size, compression ratio, fallback_layers, eff_ops, fp_ppl, quant_ppl,
#   delta_ppl, tok/s, and generated sample snippet.
#
# Usage:
#   bash scripts/bench_rwkv7_convert.sh --dry-run
#   bash scripts/bench_rwkv7_convert.sh \
#     --input models/rwkv7_2.9b.safetensors \
#     --calib-data data/calib.jsonl \
#     --out-dir runs/bench_rwkv7_2.9b

set -euo pipefail

DRY_RUN=0
INPUT="${INPUT:-models/rwkv7.safetensors}"
CALIB_DATA="${CALIB_DATA:-data/rwkv7_calib.jsonl}"
OUT_DIR="${OUT_DIR:-runs/bench_rwkv7_convert}"
BIN="${BIN:-target/release/snn-cli}"
VOCAB="${VOCAB:-}"
CALIB_SAMPLES="${CALIB_SAMPLES:-128}"
CALIB_SEQ_LEN="${CALIB_SEQ_LEN:-512}"
SPIKE_MODE="${SPIKE_MODE:-isn2}"
SMOOTH_ALPHA="${SMOOTH_ALPHA:-0.5}"
HADAMARD_BLOCK_SIZE="${HADAMARD_BLOCK_SIZE:-0}"
THREADS="${THREADS:-4}"
PROMPT="${PROMPT:-The future of neuromorphic language models is}"
MAX_TOKENS="${MAX_TOKENS:-64}"
SEED="${SEED:-42}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  cat <<'EOF'
Usage: bash scripts/bench_rwkv7_convert.sh [options]

Options:
  --input <path>               Input RWKV-7 .safetensors checkpoint
  --calib-data <path>          Calibration dataset (.jsonl or .txt)
  --out-dir <dir>              Output directory for .snnp, reports, and tables
  --bin <path>                 Path to snn-cli binary (default: target/release/snn-cli)
  --vocab <path>               Optional RWKV World vocab file (.json or .txt)
  --calib-samples <int>        Calibration sample count (default: 128)
  --calib-seq-len <int>        Calibration sequence length (default: 512)
  --spike-mode <mode>          Spike mode: isn2|bipolar|relu2 (default: isn2)
  --smooth-alpha <float>       SmoothQuant alpha (default: 0.5)
  --hadamard-block-size <int>  Hadamard block size: 0|64|128 (default: 0)
  --threads <int>              CPU worker threads (default: 4)
  --prompt <str>               Inference benchmark prompt
  --max-tokens <int>           Inference max generated tokens (default: 64)
  --seed <int>                 Deterministic seed (default: 42)
  --dry-run                    Print planned commands and exit 0 with zero mutations
  -h, --help                   Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input) INPUT="$2"; shift 2 ;;
    --calib-data) CALIB_DATA="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --vocab) VOCAB="$2"; shift 2 ;;
    --calib-samples) CALIB_SAMPLES="$2"; shift 2 ;;
    --calib-seq-len) CALIB_SEQ_LEN="$2"; shift 2 ;;
    --spike-mode) SPIKE_MODE="$2"; shift 2 ;;
    --smooth-alpha) SMOOTH_ALPHA="$2"; shift 2 ;;
    --hadamard-block-size) HADAMARD_BLOCK_SIZE="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

# 3 controlled comparison arms
ARM_IDS=(
  "stage1_ffn_ternary"
  "stage2_full_ternary_safe"
  "stage2_full_ternary_nofb"
)
ARM_LABELS=(
  "Stage 1 (ffn-ternary)"
  "Stage 2 (full-ternary, fb=0.96)"
  "Stage 2 (full-ternary, fb=0.0)"
)
ARM_SCOPES=(
  "ffn-ternary"
  "full-ternary"
  "full-ternary"
)
ARM_FALLBACKS=(
  "0.96"
  "0.96"
  "0.0"
)

echo "============================================================================"
echo "TerSpike RWKV-7 PTQ Stage 1 vs Stage 2 Comparison Benchmark"
echo "============================================================================"
echo "  input              : ${INPUT}"
echo "  calib_data         : ${CALIB_DATA}"
echo "  out_dir            : ${OUT_DIR}"
echo "  bin                : ${BIN}"
echo "  vocab              : ${VOCAB:-<utf8-byte-fallback>}"
echo "  calib_samples      : ${CALIB_SAMPLES}"
echo "  calib_seq_len      : ${CALIB_SEQ_LEN}"
echo "  spike_mode         : ${SPIKE_MODE}"
echo "  smooth_alpha       : ${SMOOTH_ALPHA}"
echo "  hadamard_block_size: ${HADAMARD_BLOCK_SIZE}"
echo "  threads            : ${THREADS}"
echo "  prompt             : ${PROMPT}"
echo "  max_tokens         : ${MAX_TOKENS}"
echo "  dry_run            : ${DRY_RUN}"
echo "============================================================================"

build_convert_cmd() {
  local scope="$1"
  local fb="$2"
  local out_snnp="$3"
  local out_report="$4"
  local -a cmd=(
    "${BIN}" convert-rwkv7
    --input "${INPUT}"
    --calib-data "${CALIB_DATA}"
    --calib-samples "${CALIB_SAMPLES}"
    --calib-seq-len "${CALIB_SEQ_LEN}"
    --quant-scope "${scope}"
    --fallback-cos-sim "${fb}"
    --spike-mode "${SPIKE_MODE}"
    --smooth-alpha "${SMOOTH_ALPHA}"
    --hadamard-block-size "${HADAMARD_BLOCK_SIZE}"
    --lm-head-int8
    --threads "${THREADS}"
    --output "${out_snnp}"
    --report "${out_report}"
  )
  if [[ -n "${VOCAB}" ]]; then
    cmd+=(--vocab "${VOCAB}")
  fi
  printf '%q ' "${cmd[@]}"
}

build_infer_cmd() {
  local snnp="$1"
  local -a cmd=(
    "${BIN}" infer-rwkv7
    --snnp "${snnp}"
    --prompt "${PROMPT}"
    --max-tokens "${MAX_TOKENS}"
    --temperature 0.0
    --top-k 40
    --seed "${SEED}"
    --threads "${THREADS}"
  )
  if [[ -n "${VOCAB}" ]]; then
    cmd+=(--vocab "${VOCAB}")
  fi
  printf '%q ' "${cmd[@]}"
}

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo ""
  echo "[DRY-RUN] Zero files or GPU state will be mutated."
  for i in "${!ARM_IDS[@]}"; do
    id="${ARM_IDS[$i]}"
    label="${ARM_LABELS[$i]}"
    scope="${ARM_SCOPES[$i]}"
    fb="${ARM_FALLBACKS[$i]}"
    snnp_path="${OUT_DIR}/${id}.snnp"
    report_path="${OUT_DIR}/${id}_report.json"
    infer_log="${OUT_DIR}/${id}_infer.log"

    echo ""
    echo "--- Arm $((i + 1))/3: ${label} ---"
    echo "  Convert: $(build_convert_cmd "${scope}" "${fb}" "${snnp_path}" "${report_path}")"
    echo "  Infer  : $(build_infer_cmd "${snnp_path}") > ${infer_log}"
  done
  echo ""
  echo "  Aggregate Markdown: ${OUT_DIR}/comparison_table.md"
  echo "  Aggregate JSON    : ${OUT_DIR}/comparison_report.json"
  echo "[DRY-RUN] Validation complete."
  exit 0
fi

# Live execution checks
if [[ ! -f "${INPUT}" ]]; then
  echo "[ERROR] Input safetensors not found: ${INPUT}" >&2
  exit 1
fi
if [[ ! -f "${CALIB_DATA}" ]]; then
  echo "[ERROR] Calibration data not found: ${CALIB_DATA}" >&2
  exit 1
fi
if [[ ! -x "${BIN}" && ! -f "${BIN}.exe" ]]; then
  echo "[ERROR] snn-cli binary not found: ${BIN}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

for i in "${!ARM_IDS[@]}"; do
  id="${ARM_IDS[$i]}"
  label="${ARM_LABELS[$i]}"
  scope="${ARM_SCOPES[$i]}"
  fb="${ARM_FALLBACKS[$i]}"
  snnp_path="${OUT_DIR}/${id}.snnp"
  report_path="${OUT_DIR}/${id}_report.json"
  infer_log="${OUT_DIR}/${id}_infer.log"

  echo ""
  echo ">>> Running Arm $((i + 1))/3: ${label}"

  convert_args=(
    convert-rwkv7
    --input "${INPUT}"
    --calib-data "${CALIB_DATA}"
    --calib-samples "${CALIB_SAMPLES}"
    --calib-seq-len "${CALIB_SEQ_LEN}"
    --quant-scope "${scope}"
    --fallback-cos-sim "${fb}"
    --spike-mode "${SPIKE_MODE}"
    --smooth-alpha "${SMOOTH_ALPHA}"
    --hadamard-block-size "${HADAMARD_BLOCK_SIZE}"
    --lm-head-int8
    --threads "${THREADS}"
    --output "${snnp_path}"
    --report "${report_path}"
  )
  if [[ -n "${VOCAB}" ]]; then
    convert_args+=(--vocab "${VOCAB}")
  fi
  "${BIN}" "${convert_args[@]}"

  infer_args=(
    infer-rwkv7
    --snnp "${snnp_path}"
    --prompt "${PROMPT}"
    --max-tokens "${MAX_TOKENS}"
    --temperature 0.0
    --top-k 40
    --seed "${SEED}"
    --threads "${THREADS}"
  )
  if [[ -n "${VOCAB}" ]]; then
    infer_args+=(--vocab "${VOCAB}")
  fi
  "${BIN}" "${infer_args[@]}" | tee "${infer_log}"
done

# Aggregate Markdown + JSON comparison table
"${PYTHON_BIN}" - "${INPUT}" "${OUT_DIR}" <<'PYEOF'
import json
import os
import re
import sys
from pathlib import Path

input_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
input_bytes = input_path.stat().st_size if input_path.exists() else 0

arms = [
    ("stage1_ffn_ternary", "Stage 1 (ffn-ternary)"),
    ("stage2_full_ternary_safe", "Stage 2 (full-ternary, fb=0.96)"),
    ("stage2_full_ternary_nofb", "Stage 2 (full-ternary, fb=0.0)"),
]

rows = []
for arm_id, label in arms:
    snnp_path = out_dir / f"{arm_id}.snnp"
    report_path = out_dir / f"{arm_id}_report.json"
    infer_log_path = out_dir / f"{arm_id}_infer.log"

    snnp_bytes = snnp_path.stat().st_size if snnp_path.exists() else 0
    snnp_mib = snnp_bytes / (1024.0 * 1024.0)
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    infer_text = infer_log_path.read_text(encoding="utf-8", errors="replace") if infer_log_path.exists() else ""

    compression_ratio = report.get("compression_ratio")
    if compression_ratio is None and snnp_bytes > 0 and input_bytes > 0:
        compression_ratio = input_bytes / float(snnp_bytes)

    fallback_layers = report.get("fallback_layers", [])
    if not fallback_layers and isinstance(report.get("layers"), list):
        fallback_layers = [
            ly["layer"] for ly in report["layers"] if ly.get("fallback_triggered")
        ]

    eff_ops = report.get("avg_eff_ops")
    if eff_ops is None:
        eff_ops = report.get("eff_ops")
    if eff_ops is None:
        m_eff = re.search(r"eff_ops\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)", infer_text)
        eff_ops = float(m_eff.group(1)) if m_eff else None

    tok_s = None
    m_tps = re.search(r"tok/s\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)", infer_text)
    if not m_tps:
        m_tps = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*tok/s", infer_text)
    if m_tps:
        tok_s = float(m_tps.group(1))

    snippet = ""
    m_gen = re.search(r"generated:\s*(.*)", infer_text)
    if m_gen:
        snippet = m_gen.group(1).strip()
    else:
        lines = [ln.strip() for ln in infer_text.splitlines() if ln.strip()]
        snippet = lines[-1] if lines else ""
    snippet = snippet.replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    if len(snippet) > 64:
        snippet = snippet[:61] + "..."

    fp_ppl = report.get("fp_ppl")
    quant_ppl = report.get("quant_ppl")
    delta_ppl = report.get("delta_ppl")
    if delta_ppl is None and fp_ppl is not None and quant_ppl is not None:
        delta_ppl = quant_ppl - fp_ppl

    rows.append(
        {
            "arm_id": arm_id,
            "label": label,
            "snnp_bytes": snnp_bytes,
            "snnp_mib": round(snnp_mib, 3),
            "compression_ratio": round(float(compression_ratio), 3) if compression_ratio is not None else None,
            "fallback_layers": fallback_layers,
            "fallback_count": len(fallback_layers),
            "eff_ops": round(float(eff_ops), 4) if eff_ops is not None else None,
            "fp_ppl": round(float(fp_ppl), 4) if fp_ppl is not None else None,
            "quant_ppl": round(float(quant_ppl), 4) if quant_ppl is not None else None,
            "delta_ppl": round(float(delta_ppl), 4) if delta_ppl is not None else None,
            "tok_per_s": round(float(tok_s), 2) if tok_s is not None else None,
            "sample_snippet": snippet,
        }
    )

json_out = out_dir / "comparison_report.json"
json_out.write_text(
    json.dumps({"input": str(input_path), "input_bytes": input_bytes, "arms": rows}, indent=2) + "\n",
    encoding="utf-8",
)

def fmt(v, spec="{:.3f}"):
    return "N/A" if v is None else spec.format(v)

md_lines = [
    "# RWKV-7 Stage 1 vs Stage 2 Conversion Comparison",
    "",
    "| Arm | `.snnp` MiB | Comp. Ratio | Fallback Layers | `eff_ops` | `fp_ppl` | `quant_ppl` | `delta_ppl` | `tok/s` | Sample Snippet |",
    "|---|---:|---:|---|---:|---:|---:|---:|---:|---|",
]
for r in rows:
    fb_str = f"{r['fallback_count']} {r['fallback_layers']}" if r["fallback_layers"] else "0 []"
    md_lines.append(
        f"| {r['label']} | {fmt(r['snnp_mib'], '{:.2f}')} | {fmt(r['compression_ratio'], '{:.2f}x')} "
        f"| `{fb_str}` | {fmt(r['eff_ops'], '{:.4f}')} | {fmt(r['fp_ppl'], '{:.3f}')} "
        f"| {fmt(r['quant_ppl'], '{:.3f}')} | {fmt(r['delta_ppl'], '{:+.3f}')} "
        f"| {fmt(r['tok_per_s'], '{:.2f}')} | `{r['sample_snippet']}` |"
    )

md_out = out_dir / "comparison_table.md"
md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
print("\n" + "\n".join(md_lines))
print(f"\n[OK] Wrote {md_out} and {json_out}")
PYEOF
