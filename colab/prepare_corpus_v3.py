#!/usr/bin/env python3
"""
TerSpike v2 (v3 Pipeline) Anti-Wikipedia-Bias Streaming Corpus Builder -> `.bin` (`SNNT0002` u16).

Streams multilingual pretraining datasets directly from Hugging Face (low RAM), tokenizes with
`v2_bpe16k.json` (`vocab_size = 16384`), enforces strict anti-Wikipedia-bias and C/C++
contamination guardrails, writes crash-safe sharded `.bin` files with a resume `manifest.json`,
and merges shards into a single `.bin` file ready for `snn-cli --data-bin`.

Default Domain Mix (all ratios CLI-overridable, 100% ungated public HF streams):
  - Japanese (~45%):
      * hotchpotch/fineweb-2-edu-japanese (score >= 2.5)       ~55.25% of JA (24.86% total)
      * tohoku-nlp/nanochat-jp-pretrain (config/split="v4")    ~29.75% of JA (13.39% total)
      * wikimedia/wikipedia (20231101.ja) -- STRICTLY CAPPED <= 15% of JA (<= 6.75% total)
  - Coding (~30%) -- Rust & Python ONLY (strict C/C++ contamination filter):
      * ammarnasr/the-stack-rust-clean (rust)                  45% of code (13.50% total)
      * codeparrot/codeparrot-clean (python)                   40% of code (12.00% total)
      * Nan-Do/code-search-net-python (python docstring+code)  15% of code ( 4.50% total)
  - Logic & Math (~20%):
      * HuggingFaceTB/finemath (finemath-4plus)                45% of math ( 9.00% total)
      * open-web-math/open-web-math                            35% of math ( 7.00% total)
      * meta-math/MetaMathQA                                   12% of math ( 2.40% total)
      * ryota39/gsm8k-ja                                        8% of math ( 1.60% total)
  - English Baseline (~5%):
      * HuggingFaceFW/fineweb-edu (sample-10BT, score >= 3.0) 100% of en   ( 5.00% total)

Binary Formats (matches `crates/snn-cli/src/data.rs`):
  - `SNNT0002` (default, 2 B/tok): 20-byte header = b"SNNT0002" + u32 LE vocab_size + u64 LE num_tokens,
    followed by raw little-endian `u16` token IDs (requires vocab_size <= 65535; 50% smaller on Drive!).
  - `SNNT0001` (optional, 4 B/tok): 20-byte header = b"SNNT0001" + u32 LE vocab_size + u64 LE num_tokens,
    followed by raw little-endian `u32` token IDs.

Examples:
  # Offline dry-run (no network/HF credentials needed):
  python colab/prepare_corpus_v3.py --dry-run --target-tokens 2000000000

  # Offline self-test (verifies C/C++ filter, caps, SNNT0002 u16 write/resume/merge):
  python colab/prepare_corpus_v3.py --self-test

  # Build 2B-token 500M corpus in 100M-token u16 shards and merge:
  python colab/prepare_corpus_v3.py \
      --tokenizer /content/drive/MyDrive/terspike/v2_bpe16k.json \
      --out-dir /content/drive/MyDrive/terspike/corpus_v3_shards \
      --target-tokens 2000000000 --shard-tokens 100000000 \
      --merge-shards --out /content/drive/MyDrive/terspike/v3_corpus_2b_u16.bin

  # Merge already-completed shards without streaming:
  python colab/prepare_corpus_v3.py \
      --out-dir /content/drive/MyDrive/terspike/corpus_v3_shards \
      --merge-shards --merge-only \
      --out /content/drive/MyDrive/terspike/v3_corpus_2b_u16.bin
"""

from __future__ import annotations

import argparse
from array import array
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
import random
import re
import struct
import sys
import tempfile
import time
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Binary format constants (byte-for-byte compatible with snn-cli)
# ---------------------------------------------------------------------------

MAGIC_SNNT0001 = b"SNNT0001"  # u32 LE tokens (4 bytes/token)
MAGIC_SNNT0002 = b"SNNT0002"  # u16 LE tokens (2 bytes/token, vocab_size <= 65535)
HEADER_STRUCT = struct.Struct("<8sIQ")  # 8B magic + u32 LE vocab_size + u64 LE num_tokens
HEADER_BYTES = HEADER_STRUCT.size  # 20 bytes

FORMAT_SPECS: Dict[str, Tuple[bytes, int, str, int]] = {
    # format_name -> (magic, bytes_per_token, array_typecode, max_token_id)
    "snnt0002": (MAGIC_SNNT0002, 2, "H", 65535),
    "snnt0001": (MAGIC_SNNT0001, 4, "I", 0xFFFFFFFF),
}

DEFAULT_VOCAB_SIZE = 16384
DEFAULT_TARGET_TOKENS = 2_000_000_000  # 2B tokens (500M preset default)
DEFAULT_SHARD_TOKENS = 100_000_000  # 100M tokens/shard (~200 MB in u16)
EOS_TOKEN_STR = "<|eos|>"

# Strict anti-Wikipedia-bias hard ceilings
HARD_MAX_JA_WIKI_OF_JA = 0.15  # <= 15.0% of Japanese domain
HARD_MAX_JA_WIKI_OF_TOTAL = 0.0675  # <= 6.75% of total corpus

# Patterns indicating C/C++ contamination (prohibited in Coding sources to prevent Rust C-drift).
# Carefully crafted so legitimate Rust (`std::collections`, `->`, `Vec<T>`) and Python pass cleanly.
C_CPP_CONTAMINATION_RE = re.compile(
    r"(?:"
    r"^\s*#\s*include\s*[<\"][^>\"]+[>\"]"
    r"|^\s*#\s*(?:ifndef|ifdef|pragma\s+once)\b"
    r"|\busing\s+namespace\s+std\s*;"
    r"|\bstd::(?:vector|string|cout|cin|cerr|endl|shared_ptr|unique_ptr|make_shared|make_unique|unordered_map|ifstream|ofstream|stringstream)\b"
    r"|\b(?:printf|scanf|fprintf|sprintf|snprintf|malloc|calloc|realloc|free|memcpy|memset)\s*\("
    r"|\bint\s+main\s*\(\s*(?:void|int\s+argc)\b"
    r"|\bnullptr\b"
    r"|\btemplate\s*<\s*(?:typename|class)\b"
    r"|\bclass\s+[A-Za-z_]\w*\s*:\s*(?:public|private|protected)\s+[A-Za-z_]\w*"
    r")",
    re.MULTILINE,
)


# ---------------------------------------------------------------------------
# Dataset specification & ratio normalization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceSpec:
    name: str
    domain: str  # japanese | coding | math | english
    hf_dataset: str
    hf_config: Optional[str]
    split: str
    text_fields: Tuple[str, ...]
    weight: float  # normalized share of total corpus (sums to 1.0)
    min_score: Optional[float] = None
    score_field: Optional[str] = None
    filter_no_cpp: bool = False
    is_wikipedia: bool = False
    notes: str = ""


def normalize_domain_ratios(
    ja_ratio: float,
    code_ratio: float,
    math_ratio: float,
    en_ratio: float,
) -> Dict[str, float]:
    """Validate and normalize the 4 domain ratios so they sum to 1.0."""
    raw = {
        "japanese": float(ja_ratio),
        "coding": float(code_ratio),
        "math": float(math_ratio),
        "english": float(en_ratio),
    }
    for k, v in raw.items():
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"Domain ratio '{k}' must be finite and >= 0 (got {v}).")
    total = sum(raw.values())
    if total <= 0.0:
        raise ValueError("Sum of domain ratios must be > 0.")
    return {k: v / total for k, v in raw.items()}


def build_v3_sources(
    ja_ratio: float = 0.45,
    code_ratio: float = 0.30,
    math_ratio: float = 0.20,
    en_ratio: float = 0.05,
    ja_wiki_max_of_ja: float = 0.15,
    ja_wiki_max_of_total: float = HARD_MAX_JA_WIKI_OF_TOTAL,
    min_ja_edu_score: float = 2.5,
    min_en_edu_score: float = 3.0,
) -> Tuple[List[SourceSpec], Dict[str, float]]:
    """
    Construct the v3 anti-Wikipedia-bias source specification list.

    Enforces:
      - Japanese Wikipedia <= min(ja_wiki_max_of_ja * norm_ja, ja_wiki_max_of_total)
      - Hard ceiling: ja_wiki_max_of_ja <= 0.15 and ja_wiki_max_of_total <= 0.0675
    """
    if ja_wiki_max_of_ja < 0.0 or ja_wiki_max_of_ja > HARD_MAX_JA_WIKI_OF_JA + 1e-12:
        raise ValueError(
            f"--ja-wiki-max-of-ja={ja_wiki_max_of_ja:.4f} violates anti-Wikipedia cap "
            f"(must be in [0.0, {HARD_MAX_JA_WIKI_OF_JA:.2f}])."
        )
    if ja_wiki_max_of_total < 0.0 or ja_wiki_max_of_total > HARD_MAX_JA_WIKI_OF_TOTAL + 1e-12:
        raise ValueError(
            f"--ja-wiki-max-of-total={ja_wiki_max_of_total:.4f} violates anti-Wikipedia cap "
            f"(must be in [0.0, {HARD_MAX_JA_WIKI_OF_TOTAL:.4f}])."
        )

    domains = normalize_domain_ratios(ja_ratio, code_ratio, math_ratio, en_ratio)
    ja_total = domains["japanese"]
    code_total = domains["coding"]
    math_total = domains["math"]
    en_total = domains["english"]

    # Japanese domain: Wikipedia strictly capped; remaining >=85% goes to non-wiki JA edu/natural prose
    ja_wiki_weight = min(ja_total * ja_wiki_max_of_ja, ja_wiki_max_of_total)
    ja_non_wiki_weight = max(0.0, ja_total - ja_wiki_weight)

    sources: List[SourceSpec] = [
        # --- Japanese (~45% default) ---
        SourceSpec(
            name="fineweb2_edu_ja",
            domain="japanese",
            hf_dataset="hotchpotch/fineweb-2-edu-japanese",
            hf_config=None,
            split="train",
            text_fields=("text",),
            weight=ja_non_wiki_weight * 0.65,
            min_score=min_ja_edu_score,
            score_field="score",
            notes=f"score >= {min_ja_edu_score:g}",
        ),
        SourceSpec(
            name="nanochat_jp_pretrain",
            domain="japanese",
            hf_dataset="tohoku-nlp/nanochat-jp-pretrain",
            hf_config="v4",
            split="v4",
            text_fields=("text",),
            weight=ja_non_wiki_weight * 0.35,
            notes="natural JA web/dialogue prose (v4)",
        ),
        SourceSpec(
            name="ja_wikipedia_capped",
            domain="japanese",
            hf_dataset="wikimedia/wikipedia",
            hf_config="20231101.ja",
            split="train",
            text_fields=("text",),
            weight=ja_wiki_weight,
            is_wikipedia=True,
            notes="STRICT CAP <= 15% of JA (<= 6.75% total)",
        ),
        # --- Coding (~30% default; ungated Rust & Python only, zero C/C++) ---
        SourceSpec(
            name="stack_rust_clean",
            domain="coding",
            hf_dataset="ammarnasr/the-stack-rust-clean",
            hf_config=None,
            split="train",
            text_fields=("content", "text"),
            weight=code_total * 0.45,
            filter_no_cpp=True,
            notes="ungated Rust, no-C/C++ regex filter",
        ),
        SourceSpec(
            name="codeparrot_python",
            domain="coding",
            hf_dataset="codeparrot/codeparrot-clean",
            hf_config=None,
            split="train",
            text_fields=("content", "text"),
            weight=code_total * 0.40,
            filter_no_cpp=True,
            notes="ungated Python bulk, no-C/C++ regex filter",
        ),
        SourceSpec(
            name="codesearchnet_python",
            domain="coding",
            hf_dataset="Nan-Do/code-search-net-python",
            hf_config=None,
            split="train",
            text_fields=("docstring", "code"),
            weight=code_total * 0.15,
            filter_no_cpp=True,
            notes="ungated Python docstring+code, no-C/C++ filter",
        ),
        # --- Logic & Math (~20% default) ---
        SourceSpec(
            name="finemath_4plus",
            domain="math",
            hf_dataset="HuggingFaceTB/finemath",
            hf_config="finemath-4plus",
            split="train",
            text_fields=("text",),
            weight=math_total * 0.45,
            notes="high-quality math/reasoning web",
        ),
        SourceSpec(
            name="open_web_math",
            domain="math",
            hf_dataset="open-web-math/open-web-math",
            hf_config=None,
            split="train",
            text_fields=("text",),
            weight=math_total * 0.35,
            notes="mathematical web documents",
        ),
        SourceSpec(
            name="metamath_qa",
            domain="math",
            hf_dataset="meta-math/MetaMathQA",
            hf_config=None,
            split="train",
            text_fields=("query", "response"),
            weight=math_total * 0.12,
            notes="EN step-by-step math QA",
        ),
        SourceSpec(
            name="gsm8k_ja",
            domain="math",
            hf_dataset="ryota39/gsm8k-ja",
            hf_config=None,
            split="train",
            text_fields=("question", "answer"),
            weight=math_total * 0.08,
            notes="JA math word problems",
        ),
        # --- English Baseline (~5% default) ---
        SourceSpec(
            name="fineweb_edu_en",
            domain="english",
            hf_dataset="HuggingFaceFW/fineweb-edu",
            hf_config="sample-10BT",
            split="train",
            text_fields=("text",),
            weight=en_total,
            min_score=min_en_edu_score,
            score_field="score",
            notes=f"score >= {min_en_edu_score:g}",
        ),
    ]

    # Drop zero-weight sources cleanly while keeping weights summing to 1.0
    active_sources = [s for s in sources if s.weight > 0.0]
    w_sum = sum(s.weight for s in active_sources)
    if w_sum <= 0.0:
        raise ValueError("No active sources with positive weight.")
    normalized = [
        SourceSpec(
            name=s.name,
            domain=s.domain,
            hf_dataset=s.hf_dataset,
            hf_config=s.hf_config,
            split=s.split,
            text_fields=s.text_fields,
            weight=s.weight / w_sum,
            min_score=s.min_score,
            score_field=s.score_field,
            filter_no_cpp=s.filter_no_cpp,
            is_wikipedia=s.is_wikipedia,
            notes=s.notes,
        )
        for s in active_sources
    ]
    return normalized, domains


# ---------------------------------------------------------------------------
# Filtering & text extraction
# ---------------------------------------------------------------------------


def is_clean_code_sample(text: str, min_chars: int = 40) -> bool:
    """Return True iff `text` is non-trivial code free of C/C++ contamination."""
    if not text or len(text) < min_chars:
        return False
    return C_CPP_CONTAMINATION_RE.search(text) is None


def extract_text(row: dict, spec: SourceSpec, min_chars: int = 64) -> Tuple[Optional[str], bool]:
    """
    Extract cleaned text from a Hugging Face dataset row.
    Returns `(text_or_none, rejected_for_cpp)`.
    """
    if spec.min_score is not None and spec.score_field is not None:
        score = row.get(spec.score_field)
        if score is not None:
            try:
                if float(score) < spec.min_score:
                    return None, False
            except (TypeError, ValueError):
                pass

    if spec.text_fields == ("query", "response"):
        q = str(row.get("query") or "").strip()
        a = str(row.get("response") or "").strip()
        if not q or not a:
            return None, False
        text = f"Question: {q}\nAnswer: {a}"
        return (text, False) if len(text) >= min_chars else (None, False)

    if spec.text_fields == ("question", "answer"):
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or "").strip()
        if not q or not a:
            return None, False
        text = f"問題: {q}\n解答: {a}"
        return (text, False) if len(text) >= min_chars else (None, False)

    if spec.text_fields == ("docstring", "code"):
        doc = str(row.get("docstring") or "").strip()
        code = str(row.get("code") or "").strip()
        if not code:
            return None, False
        text = f'"""{doc}"""\n{code}' if doc else code
        if spec.filter_no_cpp and not is_clean_code_sample(text, min_chars=min(min_chars, 40)):
            return None, True
        return (text, False) if len(text) >= min_chars else (None, False)

    for field in spec.text_fields:
        val = row.get(field)
        if isinstance(val, str):
            text = val.strip()
            if not text:
                continue
            if spec.filter_no_cpp:
                if not is_clean_code_sample(text, min_chars=min(min_chars, 40)):
                    return None, True
            if len(text) < min_chars:
                return None, False
            return text, False
    return None, False


# ---------------------------------------------------------------------------
# Binary .bin writer / reader / merger (SNNT0002 u16 & SNNT0001 u32)
# ---------------------------------------------------------------------------


def pack_header(fmt: str, vocab_size: int, num_tokens: int) -> bytes:
    if fmt not in FORMAT_SPECS:
        raise ValueError(f"Unsupported format '{fmt}'; expected one of {sorted(FORMAT_SPECS)}.")
    magic, _, _, max_id = FORMAT_SPECS[fmt]
    if vocab_size < 1 or vocab_size > max_id + 1:
        raise ValueError(
            f"vocab_size={vocab_size} out of range for format '{fmt}' (max {max_id + 1})."
        )
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be >= 0 (got {num_tokens}).")
    return HEADER_STRUCT.pack(magic, vocab_size, num_tokens)


def read_bin_header(path: str) -> Tuple[str, int, int, int]:
    """
    Validate and parse a `.bin` file header.
    Returns `(fmt_name, vocab_size, num_tokens, file_size_bytes)`.
    """
    file_size = os.path.getsize(path)
    if file_size < HEADER_BYTES:
        raise ValueError(f"File '{path}' too small ({file_size} bytes < {HEADER_BYTES}B header).")
    with open(path, "rb") as f:
        raw = f.read(HEADER_BYTES)
    magic, vocab_size, num_tokens = HEADER_STRUCT.unpack(raw)
    if magic == MAGIC_SNNT0002:
        fmt = "snnt0002"
    elif magic == MAGIC_SNNT0001:
        fmt = "snnt0001"
    else:
        raise ValueError(f"Unrecognized binary magic {magic!r} in '{path}'.")
    _, bpt, _, _ = FORMAT_SPECS[fmt]
    expected_size = HEADER_BYTES + num_tokens * bpt
    if file_size != expected_size:
        raise ValueError(
            f"Size mismatch in '{path}': actual={file_size} bytes, expected={expected_size} "
            f"(header={HEADER_BYTES} + {num_tokens} * {bpt})."
        )
    return fmt, vocab_size, num_tokens, file_size


def encode_tokens_bytes(token_ids: Sequence[int], fmt: str, vocab_size: int) -> bytes:
    """Pack a sequence of integer token IDs into raw little-endian u16 or u32 bytes."""
    _, bpt, typecode, max_id = FORMAT_SPECS[fmt]
    limit = min(vocab_size - 1, max_id)
    for tid in token_ids:
        if tid < 0 or tid > limit:
            raise ValueError(
                f"Token ID {tid} out of bounds for format={fmt}, vocab_size={vocab_size} "
                f"(valid range 0..={limit})."
            )
    arr = array(typecode, token_ids)
    if arr.itemsize == bpt:
        if sys.byteorder != "little":
            arr.byteswap()
        return arr.tobytes()
    # Portable fallback if platform C unsigned short/int width ever differs
    struct_code = "H" if bpt == 2 else "I"
    return struct.pack(f"<{len(token_ids)}{struct_code}", *token_ids)


def read_bin_tokens(path: str) -> Tuple[str, int, List[int]]:
    """Read a small `.bin` file completely (intended for self-test / verification)."""
    fmt, vocab_size, num_tokens, _ = read_bin_header(path)
    _, bpt, typecode, _ = FORMAT_SPECS[fmt]
    with open(path, "rb") as f:
        f.seek(HEADER_BYTES)
        payload = f.read()
    arr = array(typecode)
    if arr.itemsize == bpt:
        arr.frombytes(payload)
        if sys.byteorder != "little":
            arr.byteswap()
        tokens = arr.tolist()
    else:
        struct_code = "H" if bpt == 2 else "I"
        tokens = list(struct.unpack(f"<{num_tokens}{struct_code}", payload))
    if len(tokens) != num_tokens:
        raise ValueError(f"Token count mismatch in '{path}': {len(tokens)} != {num_tokens}")
    return fmt, vocab_size, tokens


class AtomicBinShardWriter:
    """Streams token batches to `<path>.tmp`, backfills header, and atomically renames."""

    def __init__(self, final_path: str, fmt: str, vocab_size: int) -> None:
        self.final_path = final_path
        self.tmp_path = final_path + ".tmp"
        self.fmt = fmt
        self.vocab_size = vocab_size
        self.num_tokens = 0
        self._hasher = hashlib.sha256()
        os.makedirs(os.path.dirname(os.path.abspath(final_path)), exist_ok=True)
        self._fp = open(self.tmp_path, "wb")
        self._fp.write(b"\x00" * HEADER_BYTES)

    def write_tokens(self, token_ids: Sequence[int]) -> int:
        if not token_ids:
            return 0
        raw = encode_tokens_bytes(token_ids, self.fmt, self.vocab_size)
        self._fp.write(raw)
        self._hasher.update(raw)
        self.num_tokens += len(token_ids)
        return len(token_ids)

    def finalize(self) -> Tuple[int, int, str]:
        """Backfill header, close, atomically rename, return `(num_tokens, file_bytes, sha256_prefix)`."""
        if self.num_tokens < 2:
            self.abort()
            raise ValueError(
                f"Shard '{self.final_path}' collected only {self.num_tokens} tokens (need >= 2)."
            )
        header = pack_header(self.fmt, self.vocab_size, self.num_tokens)
        self._fp.seek(0)
        self._fp.write(header)
        self._fp.flush()
        os.fsync(self._fp.fileno())
        self._fp.close()
        os.replace(self.tmp_path, self.final_path)
        file_bytes = os.path.getsize(self.final_path)
        return self.num_tokens, file_bytes, self._hasher.hexdigest()[:16]

    def abort(self) -> None:
        try:
            if not self._fp.closed:
                self._fp.close()
        finally:
            if os.path.exists(self.tmp_path):
                try:
                    os.remove(self.tmp_path)
                except OSError:
                    pass


def merge_shards(
    out_dir: str,
    merged_out_path: str,
    expected_fmt: Optional[str] = None,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> Dict[str, object]:
    """
    Stream-merge all completed `shard_*.bin` files in `out_dir` into a single `.bin` file
    using constant memory (`chunk_bytes`), atomic `.tmp -> rename`, and header verification.
    """
    manifest_path = os.path.join(out_dir, "manifest.json")
    shard_paths: List[str] = []

    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        for entry in sorted(manifest.get("completed_shards", []), key=lambda x: x["shard_index"]):
            p = os.path.join(out_dir, entry["filename"])
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Shard listed in manifest is missing: {p}")
            shard_paths.append(p)
    else:
        names = sorted(
            f for f in os.listdir(out_dir) if f.startswith("shard_") and f.endswith(".bin")
        )
        shard_paths = [os.path.join(out_dir, f) for f in names]

    if not shard_paths:
        raise ValueError(f"No shard_*.bin files found to merge in '{out_dir}'.")

    fmt_ref: Optional[str] = expected_fmt
    vocab_ref: Optional[int] = None
    total_tokens = 0

    for sp in shard_paths:
        s_fmt, s_vocab, s_tokens, _ = read_bin_header(sp)
        if fmt_ref is None:
            fmt_ref = s_fmt
        elif s_fmt != fmt_ref:
            raise ValueError(f"Mixed formats during merge: '{sp}' is {s_fmt}, expected {fmt_ref}.")
        if vocab_ref is None:
            vocab_ref = s_vocab
        elif s_vocab != vocab_ref:
            raise ValueError(
                f"Mixed vocab_size during merge: '{sp}' has {s_vocab}, expected {vocab_ref}."
            )
        total_tokens += s_tokens

    assert fmt_ref is not None and vocab_ref is not None
    os.makedirs(os.path.dirname(os.path.abspath(merged_out_path)), exist_ok=True)
    tmp_path = merged_out_path + ".tmp"
    t0 = time.time()
    try:
        with open(tmp_path, "wb") as fout:
            fout.write(pack_header(fmt_ref, vocab_ref, total_tokens))
            for sp in shard_paths:
                with open(sp, "rb") as fin:
                    fin.seek(HEADER_BYTES)
                    while True:
                        buf = fin.read(chunk_bytes)
                        if not buf:
                            break
                        fout.write(buf)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp_path, merged_out_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    # Verify merged file header and exact size
    m_fmt, m_vocab, m_tokens, m_bytes = read_bin_header(merged_out_path)
    elapsed = time.time() - t0
    return {
        "merged_path": merged_out_path,
        "format": m_fmt,
        "vocab_size": m_vocab,
        "num_shards": len(shard_paths),
        "total_tokens": m_tokens,
        "total_bytes": m_bytes,
        "elapsed_secs": round(elapsed, 3),
    }


# ---------------------------------------------------------------------------
# Manifest helpers (atomic save + resume validation)
# ---------------------------------------------------------------------------


def save_manifest_atomic(manifest_path: str, manifest: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    tmp = manifest_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, manifest_path)


def load_or_init_manifest(
    out_dir: str,
    fmt: str,
    vocab_size: int,
    target_tokens: int,
    shard_tokens: int,
    seed: int,
    domains: Dict[str, float],
    sources: Sequence[SourceSpec],
) -> Tuple[dict, Dict[int, dict]]:
    manifest_path = os.path.join(out_dir, "manifest.json")
    valid_completed: Dict[int, dict] = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("format") != fmt:
            raise ValueError(
                f"Existing manifest in '{out_dir}' uses format={existing.get('format')}, "
                f"but requested format={fmt}. Use a new --out-dir or match --format."
            )
        if int(existing.get("vocab_size", -1)) != vocab_size:
            raise ValueError(
                f"Existing manifest vocab_size={existing.get('vocab_size')} != {vocab_size}."
            )
        for entry in existing.get("completed_shards", []):
            idx = int(entry["shard_index"])
            sp = os.path.join(out_dir, entry["filename"])
            if not os.path.isfile(sp):
                continue
            try:
                s_fmt, s_vocab, s_tokens, _ = read_bin_header(sp)
                if s_fmt == fmt and s_vocab == vocab_size and s_tokens == int(entry["num_tokens"]):
                    valid_completed[idx] = entry
            except Exception:
                continue

    manifest = {
        "schema_version": 3,
        "format": fmt,
        "magic": FORMAT_SPECS[fmt][0].decode("ascii"),
        "bytes_per_token": FORMAT_SPECS[fmt][1],
        "vocab_size": vocab_size,
        "target_tokens": target_tokens,
        "shard_tokens": shard_tokens,
        "seed": seed,
        "domain_ratios": domains,
        "sources": [asdict(s) for s in sources],
        "completed_shards": [valid_completed[k] for k in sorted(valid_completed)],
        "total_tokens_written": sum(int(e["num_tokens"]) for e in valid_completed.values()),
    }
    return manifest, valid_completed


# ---------------------------------------------------------------------------
# Streaming shard builder (used by both live HF runs & offline self-test)
# ---------------------------------------------------------------------------


def build_shards_from_streams(
    out_dir: str,
    sources: Sequence[SourceSpec],
    domains: Dict[str, float],
    stream_factory: Callable[[SourceSpec, int, int], Iterator[Tuple[str, bool]]],
    encode_fn: Callable[[str], List[int]],
    eos_ids: Sequence[int],
    fmt: str,
    vocab_size: int,
    target_tokens: int,
    shard_tokens: int,
    seed: int,
    max_shards: Optional[int] = None,
    quiet: bool = False,
) -> dict:
    """
    Build sharded `.bin` files up to `target_tokens` with full resume support via `manifest.json`.
    `stream_factory(spec, seed, shard_idx)` yields `(text, rejected_cpp_flag)` tuples.
    """
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")
    manifest, completed = load_or_init_manifest(
        out_dir=out_dir,
        fmt=fmt,
        vocab_size=vocab_size,
        target_tokens=target_tokens,
        shard_tokens=shard_tokens,
        seed=seed,
        domains=domains,
        sources=sources,
    )
    save_manifest_atomic(manifest_path, manifest)

    total_shards = max(1, math.ceil(target_tokens / shard_tokens))
    shards_built_this_run = 0

    source_index_map: Dict[str, int] = {s.name: idx for idx, s in enumerate(sources)}
    active_streams: Dict[str, Tuple[SourceSpec, Iterator[Tuple[str, bool]]]] = {}
    stream_epochs: Dict[str, int] = {s.name: 0 for s in sources}
    streams_initialized = False

    def open_single_stream(spec: SourceSpec, shard_idx: int) -> Optional[Iterator[Tuple[str, bool]]]:
        s_idx = source_index_map[spec.name]
        epoch = stream_epochs[spec.name]
        stream_epochs[spec.name] = epoch + 1
        stream_seed = seed + shard_idx * 7919 + s_idx * 101 + epoch * 104729
        try:
            return stream_factory(spec, stream_seed, shard_idx)
        except Exception as exc:
            print(
                f"[WARN] shard {shard_idx:05d}: failed to open source '{spec.name}' "
                f"({spec.hf_dataset}, epoch={epoch}): {exc}",
                file=sys.stderr,
                flush=True,
            )
            return None

    try:
        for shard_idx in range(total_shards):
            if shard_idx in completed:
                if not quiet:
                    print(
                        f"[resume] skipping completed shard {shard_idx:05d}/{total_shards:05d} "
                        f"({completed[shard_idx]['num_tokens']:,} tokens)",
                        flush=True,
                    )
                continue

            if max_shards is not None and shards_built_this_run >= max_shards:
                break

            already_written = sum(int(e["num_tokens"]) for e in completed.values())
            remaining_total = target_tokens - already_written
            if remaining_total <= 0:
                break
            this_shard_target = min(shard_tokens, remaining_total)

            # Lazily open persistent streams once per run (avoids repeating cold starts across shards)
            if not streams_initialized:
                for s in sources:
                    it = open_single_stream(s, shard_idx)
                    if it is not None:
                        active_streams[s.name] = (s, it)
                streams_initialized = True

            if not active_streams:
                raise RuntimeError("No dataset streams could be opened for shard generation.")

            shard_name = f"shard_{shard_idx:05d}.bin"
            shard_path = os.path.join(out_dir, shard_name)
            shard_rng = random.Random(seed + shard_idx * 7919)

            # Per-source token budgets inside this shard
            budgets: Dict[str, int] = {}
            for s in sources:
                budgets[s.name] = max(1, int(round(this_shard_target * s.weight)))

            source_tokens: Dict[str, int] = {s.name: 0 for s in sources}
            reopens_in_shard: Dict[str, int] = {s.name: 0 for s in sources}
            docs_written = 0
            rejected_cpp = 0
            t_shard = time.time()
            last_log_t = t_shard

            writer = AtomicBinShardWriter(shard_path, fmt=fmt, vocab_size=vocab_size)
            try:
                while active_streams and writer.num_tokens < this_shard_target:
                    under_budget = [
                        name
                        for name in active_streams
                        if source_tokens[name] < budgets[name]
                    ]
                    candidates = under_budget if under_budget else list(active_streams.keys())
                    weights = [active_streams[name][0].weight for name in candidates]
                    chosen = shard_rng.choices(candidates, weights=weights, k=1)[0]
                    spec, it = active_streams[chosen]

                    try:
                        text, was_cpp_reject = next(it)
                    except StopIteration:
                        if reopens_in_shard[chosen] < 3:
                            reopens_in_shard[chosen] += 1
                            new_it = open_single_stream(spec, shard_idx)
                            if new_it is not None:
                                active_streams[chosen] = (spec, new_it)
                                continue
                        del active_streams[chosen]
                        continue
                    except Exception as exc:
                        print(
                            f"[WARN] shard {shard_idx:05d}: stream error in '{chosen}': {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                        if reopens_in_shard[chosen] < 2:
                            reopens_in_shard[chosen] += 1
                            new_it = open_single_stream(spec, shard_idx)
                            if new_it is not None:
                                active_streams[chosen] = (spec, new_it)
                                continue
                        del active_streams[chosen]
                        continue

                    if was_cpp_reject:
                        rejected_cpp += 1
                        continue
                    if not text:
                        continue

                    ids = encode_fn(text)
                    if not ids:
                        continue
                    if eos_ids:
                        ids = list(ids) + list(eos_ids)

                    # Trim cleanly to exact shard target when crossing the boundary
                    space_left = this_shard_target - writer.num_tokens
                    if len(ids) > space_left:
                        ids = ids[:space_left]
                    if not ids:
                        break

                    n_tok = writer.write_tokens(ids)
                    source_tokens[chosen] += n_tok
                    docs_written += 1

                    now = time.time()
                    if not quiet and (docs_written % 1000 == 0 or (now - last_log_t) >= 30.0):
                        pct = 100.0 * writer.num_tokens / max(1, this_shard_target)
                        rate = writer.num_tokens / max(1e-6, now - t_shard)
                        print(
                            f"[shard {shard_idx:05d}/{total_shards:05d}] "
                            f"tokens={writer.num_tokens:,}/{this_shard_target:,} ({pct:5.1f}%) "
                            f"docs={docs_written:,} cpp_rejected={rejected_cpp:,} "
                            f"rate={rate:,.0f} tok/s",
                            flush=True,
                        )
                        last_log_t = now

                n_written, f_bytes, sha_prefix = writer.finalize()
            except Exception:
                writer.abort()
                raise

            entry = {
                "shard_index": shard_idx,
                "filename": shard_name,
                "num_tokens": n_written,
                "bytes": f_bytes,
                "sha256_prefix": sha_prefix,
                "docs_written": docs_written,
                "rejected_cpp_docs": rejected_cpp,
                "source_tokens": source_tokens,
                "elapsed_secs": round(time.time() - t_shard, 2),
            }
            completed[shard_idx] = entry
            manifest["completed_shards"] = [completed[k] for k in sorted(completed)]
            manifest["total_tokens_written"] = sum(int(e["num_tokens"]) for e in completed.values())
            save_manifest_atomic(manifest_path, manifest)
            shards_built_this_run += 1

            if not quiet:
                print(
                    f"[shard {shard_idx:05d} DONE] {shard_name} | {n_written:,} tokens | "
                    f"{f_bytes / (1024 * 1024):.2f} MiB | cpp_rejected={rejected_cpp:,} | "
                    f"total={manifest['total_tokens_written']:,}/{target_tokens:,}",
                    flush=True,
                )
    finally:
        active_streams.clear()
        gc.collect()

    return manifest


def make_hf_stream_factory(min_chars: int = 64) -> Callable[[SourceSpec, int, int], Iterator[Tuple[str, bool]]]:
    """Create a low-RAM Hugging Face streaming generator factory (zero Arrow shuffle buffer)."""
    from datasets import load_dataset  # type: ignore

    def factory(spec: SourceSpec, stream_seed: int, _shard_idx: int) -> Iterator[Tuple[str, bool]]:
        kwargs: Dict[str, object] = {"split": spec.split, "streaming": True}
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if hf_token:
            kwargs["token"] = hf_token
        if spec.hf_config is not None:
            ds = load_dataset(spec.hf_dataset, spec.hf_config, **kwargs)
        else:
            ds = load_dataset(spec.hf_dataset, **kwargs)

        # Prune unused columns before iterating to keep Arrow record batches tiny
        if getattr(ds, "column_names", None):
            keep = set(spec.text_fields)
            if spec.score_field:
                keep.add(spec.score_field)
            drop = [c for c in ds.column_names if c not in keep]
            if drop:
                ds = ds.remove_columns(drop)

        # Zero-buffer shard-order shuffling (avoids BufferShuffledExamplesIterable Arrow concat OOM;
        # per-document mixing across all 11 sources is handled by shard_rng.choices).
        if (
            getattr(ds, "n_shards", 1) > 1
            and hasattr(ds, "_ex_iterable")
            and hasattr(ds._ex_iterable, "shuffle_data_sources")
        ):
            import numpy as np  # type: ignore

            ds._ex_iterable = ds._ex_iterable.shuffle_data_sources(
                np.random.default_rng(stream_seed)
            )

        for row in ds:
            text, cpp_rej = extract_text(row, spec, min_chars=min_chars)
            if cpp_rej:
                yield ("", True)
            elif text is not None:
                yield (text, False)

    return factory


# ---------------------------------------------------------------------------
# Dry-run report
# ---------------------------------------------------------------------------


def print_dry_run_report(
    sources: Sequence[SourceSpec],
    domains: Dict[str, float],
    target_tokens: int,
    shard_tokens: int,
    fmt: str,
    vocab_size: int,
    out_dir: str,
    merged_out: Optional[str],
    ja_wiki_max_of_ja: float,
) -> None:
    _, bpt, _, _ = FORMAT_SPECS[fmt]
    num_shards = max(1, math.ceil(target_tokens / shard_tokens))

    ja_share = sum(s.weight for s in sources if s.domain == "japanese")
    ja_wiki_share = sum(s.weight for s in sources if s.is_wikipedia)
    wiki_of_ja = (ja_wiki_share / ja_share) if ja_share > 0.0 else 0.0
    wiki_pass = (wiki_of_ja <= HARD_MAX_JA_WIKI_OF_JA + 1e-9) and (
        ja_wiki_share <= HARD_MAX_JA_WIKI_OF_TOTAL + 1e-9
    )

    # Storage estimates (GiB = 1024^3)
    gib = 1024.0 ** 3
    mib = 1024.0 ** 2
    u16_total_bytes = num_shards * HEADER_BYTES + target_tokens * 2
    u32_total_bytes = num_shards * HEADER_BYTES + target_tokens * 4
    u16_merged_bytes = HEADER_BYTES + target_tokens * 2
    u32_merged_bytes = HEADER_BYTES + target_tokens * 4
    u16_shard_mib = (HEADER_BYTES + min(shard_tokens, target_tokens) * 2) / mib
    u32_shard_mib = (HEADER_BYTES + min(shard_tokens, target_tokens) * 4) / mib

    print("=" * 100)
    print("TerSpike v2 (v3 Pipeline) Anti-Wikipedia-Bias Corpus Plan [--dry-run]")
    print("=" * 100)
    print(f"target_tokens  : {target_tokens:,} ({target_tokens / 1e9:.2f}B tokens)")
    print(f"shard_tokens   : {shard_tokens:,} ({num_shards} shard(s))")
    print(f"binary_format  : {fmt.upper()} (magic={FORMAT_SPECS[fmt][0].decode('ascii')}, {bpt} B/tok, header={HEADER_BYTES}B)")
    print(f"vocab_size     : {vocab_size:,} (v2_bpe16k compatible)")
    print(f"out_dir        : {out_dir}")
    if merged_out:
        print(f"merged_out     : {merged_out}")

    print("\n--- Domain Mix ---")
    print(f"{'domain':<16} | {'share':>8} | {'tokens':>16}")
    print("-" * 48)
    for dom in ("japanese", "coding", "math", "english"):
        d_share = sum(s.weight for s in sources if s.domain == dom)
        d_toks = int(round(target_tokens * d_share))
        print(f"{dom:<16} | {d_share * 100:>7.2f}% | {d_toks:>16,}")

    print("\n--- Source Mix ---")
    print(f"{'source':<22} | {'domain':<10} | {'share':>7} | {'tokens':>14} | {'dataset (config)':<42} | notes")
    print("-" * 130)
    for s in sources:
        s_toks = int(round(target_tokens * s.weight))
        ds_label = f"{s.hf_dataset} ({s.hf_config})" if s.hf_config else s.hf_dataset
        print(
            f"{s.name:<22} | {s.domain:<10} | {s.weight * 100:>6.2f}% | {s_toks:>14,} | "
            f"{ds_label:<42} | {s.notes}"
        )

    print("\n--- Anti-Wikipedia-Bias Guardrail Check ---")
    print(
        f"JA Wikipedia share of JA    : {wiki_of_ja * 100:6.2f}% "
        f"(limit <= {min(ja_wiki_max_of_ja, HARD_MAX_JA_WIKI_OF_JA) * 100:.2f}%)"
    )
    print(
        f"JA Wikipedia share of Total : {ja_wiki_share * 100:6.2f}% "
        f"(limit <= {HARD_MAX_JA_WIKI_OF_TOTAL * 100:.2f}%)"
    )
    print(f"Wikipedia Cap Verdict       : {'PASS' if wiki_pass else 'FAIL'}")

    print("\n--- Estimated Google Drive Storage (u16 SNNT0002 vs u32 SNNT0001) ---")
    print(
        f"SNNT0002 (u16, 2 B/tok) : {u16_shard_mib:7.2f} MiB/shard | "
        f"shards={u16_total_bytes / gib:6.2f} GiB | merged={u16_merged_bytes / gib:6.2f} GiB"
    )
    print(
        f"SNNT0001 (u32, 4 B/tok) : {u32_shard_mib:7.2f} MiB/shard | "
        f"shards={u32_total_bytes / gib:6.2f} GiB | merged={u32_merged_bytes / gib:6.2f} GiB"
    )
    print(
        f"Storage saved with u16  : {(u32_merged_bytes - u16_merged_bytes) / gib:6.2f} GiB "
        f"(50.0% reduction per copy)"
    )
    print("=" * 100)


# ---------------------------------------------------------------------------
# Offline self-test (zero network / zero HF deps)
# ---------------------------------------------------------------------------


def run_self_test() -> int:
    print("=== Running prepare_corpus_v3.py --self-test (offline) ===")

    # 1. C/C++ contamination filter tests
    bad_cpp_samples = [
        "#include <iostream>\nint main(void) { std::cout << \"hi\" << std::endl; return 0; }\n",
        "void* buf = malloc(1024);\nmemset(buf, 0, 1024);\nfree(buf);\n",
        "template <typename T>\nstd::vector<T> make_vec() { return {}; }\n",
        "int* ptr = nullptr;\nprintf(\"%p\\n\", (void*)ptr);\n",
        "class Derived : public Base { public: int x; };\n// padding comment to exceed 40 chars",
    ]
    good_code_samples = [
        "use std::collections::HashMap;\nfn main() -> Result<(), Box<dyn std::error::Error>> {\n"
        "    let mut m: HashMap<String, Vec<u16>> = HashMap::new();\n    m.insert(\"k\".into(), vec![1, 2, 3]);\n    Ok(())\n}\n",
        "def fibonacci(n: int) -> list[int]:\n    seq = [0, 1]\n    for _ in range(max(0, n - 2)):\n"
        "        seq.append(seq[-1] + seq[-2])\n    return seq[:n]\n",
    ]
    for idx, sample in enumerate(bad_cpp_samples):
        assert not is_clean_code_sample(sample), f"C/C++ sample #{idx} was NOT rejected!"
    for idx, sample in enumerate(good_code_samples):
        assert is_clean_code_sample(sample), f"Clean Rust/Python sample #{idx} was falsely rejected!"
    print(f"[PASS] C/C++ contamination filter ({len(bad_cpp_samples)} rejected, {len(good_code_samples)} Rust/Python accepted)")

    # 2. Ratio normalization & strict Wikipedia cap tests
    sources, domains = build_v3_sources()
    total_w = sum(s.weight for s in sources)
    assert abs(total_w - 1.0) < 1e-9, f"Weights sum to {total_w} != 1.0"
    ja_w = sum(s.weight for s in sources if s.domain == "japanese")
    wiki_w = sum(s.weight for s in sources if s.is_wikipedia)
    assert abs(ja_w - 0.45) < 1e-9, f"Default JA ratio {ja_w} != 0.45"
    assert wiki_w / ja_w <= HARD_MAX_JA_WIKI_OF_JA + 1e-9
    assert wiki_w <= HARD_MAX_JA_WIKI_OF_TOTAL + 1e-9

    # Non-unit user ratios normalize cleanly while preserving Wikipedia cap
    custom_sources, _ = build_v3_sources(ja_ratio=60, code_ratio=20, math_ratio=15, en_ratio=5)
    assert abs(sum(s.weight for s in custom_sources) - 1.0) < 1e-9
    c_wiki = sum(s.weight for s in custom_sources if s.is_wikipedia)
    assert c_wiki <= HARD_MAX_JA_WIKI_OF_TOTAL + 1e-9

    # Over-cap ja_wiki_max_of_ja must raise ValueError
    cap_rejected = False
    try:
        build_v3_sources(ja_wiki_max_of_ja=0.25)
    except ValueError:
        cap_rejected = True
    assert cap_rejected, "Expected ValueError when ja_wiki_max_of_ja > 0.15"
    print("[PASS] Domain ratio normalization & anti-Wikipedia cap (<=15% of JA, <=6.75% of total)")

    # 3. u16 bounds enforcement test
    bounds_rejected = False
    try:
        encode_tokens_bytes([0, 16383, 65536], fmt="snnt0002", vocab_size=65536)
    except ValueError:
        bounds_rejected = True
    assert bounds_rejected, "Expected ValueError for token ID 65536 in u16 SNNT0002"
    print("[PASS] SNNT0002 u16 token-ID range guardrail")

    # 4. Synthetic SNNT0002 u16 sharded write + disconnect/resume + merge roundtrip
    with tempfile.TemporaryDirectory(prefix="terspike_v3_selftest_") as tmpdir:
        shard_dir = os.path.join(tmpdir, "shards_u16")
        merged_u16 = os.path.join(tmpdir, "merged_u16.bin")

        def synth_encode(text: str) -> List[int]:
            # Deterministic synthetic token IDs within 0..16383 (includes high u16 IDs > 255)
            raw = text.encode("utf-8")
            return [((b * 61 + (i % 13)) % 16380) + 1 for i, b in enumerate(raw)]

        def synth_factory(spec: SourceSpec, s_seed: int, s_idx: int) -> Iterator[Tuple[str, bool]]:
            rng = random.Random(s_seed)
            n = 0
            while True:
                n += 1
                if spec.filter_no_cpp and n % 4 == 0:
                    # Inject periodic C++ doc to verify rejection counter works during streaming
                    yield ("#include <vector>\nstd::vector<int> x; int* p = nullptr;\n", True)
                    continue
                payload = (
                    f"[{spec.name}|shard={s_idx}|doc={n}|r={rng.randint(1000, 9999)}] "
                    f"Rust所有権と線形計算の検証テキスト sample code fn run() -> usize {{ 42 }}"
                )
                yield (payload, False)

        # Phase A: write first 2 shards (simulating Colab disconnect before shard 2)
        m1 = build_shards_from_streams(
            out_dir=shard_dir,
            sources=sources,
            domains=domains,
            stream_factory=synth_factory,
            encode_fn=synth_encode,
            eos_ids=[16383],
            fmt="snnt0002",
            vocab_size=DEFAULT_VOCAB_SIZE,
            target_tokens=2500,
            shard_tokens=1000,
            seed=42,
            max_shards=2,
            quiet=True,
        )
        assert len(m1["completed_shards"]) == 2
        assert m1["total_tokens_written"] == 2000

        # Record mtime of shard 0 to confirm resume skips it without rewriting
        s0_path = os.path.join(shard_dir, "shard_00000.bin")
        s0_mtime_before = os.path.getmtime(s0_path)

        # Phase B: resume and finish remaining shard (500 tokens -> 2500 total)
        m2 = build_shards_from_streams(
            out_dir=shard_dir,
            sources=sources,
            domains=domains,
            stream_factory=synth_factory,
            encode_fn=synth_encode,
            eos_ids=[16383],
            fmt="snnt0002",
            vocab_size=DEFAULT_VOCAB_SIZE,
            target_tokens=2500,
            shard_tokens=1000,
            seed=42,
            max_shards=None,
            quiet=True,
        )
        assert len(m2["completed_shards"]) == 3
        assert m2["total_tokens_written"] == 2500
        assert os.path.getmtime(s0_path) == s0_mtime_before, "Shard 0 should be skipped on resume!"

        # Verify each shard individually + collect expected concatenated tokens
        expected_tokens: List[int] = []
        for idx, expected_len in enumerate((1000, 1000, 500)):
            sp = os.path.join(shard_dir, f"shard_{idx:05d}.bin")
            s_fmt, s_vocab, s_toks = read_bin_tokens(sp)
            assert s_fmt == "snnt0002"
            assert s_vocab == DEFAULT_VOCAB_SIZE
            assert len(s_toks) == expected_len
            expected_tokens.extend(s_toks)

        # Merge shards and verify byte-exact roundtrip
        merge_info = merge_shards(shard_dir, merged_u16, expected_fmt="snnt0002")
        assert merge_info["total_tokens"] == 2500
        assert merge_info["total_bytes"] == HEADER_BYTES + 2500 * 2
        m_fmt, m_vocab, m_toks = read_bin_tokens(merged_u16)
        assert m_fmt == "snnt0002"
        assert m_vocab == DEFAULT_VOCAB_SIZE
        assert m_toks == expected_tokens
        print(
            f"[PASS] SNNT0002 (u16) shard write + manifest resume + merge roundtrip "
            f"(3 shards -> {merge_info['total_tokens']:,} tokens, {merge_info['total_bytes']:,} bytes)"
        )

        # 5. SNNT0001 (u32) compatibility roundtrip
        u32_path = os.path.join(tmpdir, "compat_u32.bin")
        w32 = AtomicBinShardWriter(u32_path, fmt="snnt0001", vocab_size=DEFAULT_VOCAB_SIZE)
        sample_u32 = [0, 1, 255, 256, 4096, 16383, 42, 9999]
        w32.write_tokens(sample_u32)
        n32, b32, _ = w32.finalize()
        assert n32 == len(sample_u32)
        assert b32 == HEADER_BYTES + len(sample_u32) * 4
        r_fmt, r_vocab, r_toks = read_bin_tokens(u32_path)
        assert r_fmt == "snnt0001" and r_vocab == DEFAULT_VOCAB_SIZE and r_toks == sample_u32
        print(f"[PASS] SNNT0001 (u32) compatibility write/read roundtrip ({b32} bytes)")

    print("=== ALL SELF-TESTS PASSED ===")
    return 0


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "TerSpike v2 (v3) Anti-Wikipedia-Bias Streaming Corpus Builder -> "
            "SNNT0002 (u16) / SNNT0001 (u32) sharded .bin files."
        )
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="data/v2_bpe16k.json",
        help="Path to HuggingFace tokenizer JSON (default: data/v2_bpe16k.json).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=DEFAULT_VOCAB_SIZE,
        help=f"Expected vocabulary size for --dry-run (default: {DEFAULT_VOCAB_SIZE}).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/corpus_v3_shards",
        help="Directory for sharded shard_XXXXX.bin files and manifest.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output path for merged single .bin file (used with --merge-shards).",
    )
    parser.add_argument(
        "--format",
        choices=("snnt0002", "snnt0001"),
        default="snnt0002",
        help="Binary token format: snnt0002 (u16 LE, 2 B/tok, default) or snnt0001 (u32 LE, 4 B/tok).",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=DEFAULT_TARGET_TOKENS,
        help=f"Total target token count (default: {DEFAULT_TARGET_TOKENS:,} = 2B; use 5000000000 for 5B).",
    )
    parser.add_argument(
        "--shard-tokens",
        type=int,
        default=DEFAULT_SHARD_TOKENS,
        help=f"Tokens per shard (default: {DEFAULT_SHARD_TOKENS:,} = ~200 MB/shard in u16).",
    )
    parser.add_argument(
        "--max-shards",
        type=int,
        default=None,
        help="Optional cap on new shards built in this invocation (for bounded Colab sessions).",
    )
    parser.add_argument(
        "--merge-shards",
        action="store_true",
        help="Merge completed shards in --out-dir into a single .bin at --out.",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Skip streaming and only merge existing completed shards in --out-dir -> --out.",
    )
    # Domain mix ratios
    parser.add_argument("--ja-ratio", type=float, default=0.45, help="Japanese domain share (default: 0.45).")
    parser.add_argument("--code-ratio", type=float, default=0.30, help="Coding domain share (default: 0.30).")
    parser.add_argument("--math-ratio", type=float, default=0.20, help="Logic & Math domain share (default: 0.20).")
    parser.add_argument("--en-ratio", type=float, default=0.05, help="English baseline share (default: 0.05).")
    parser.add_argument(
        "--ja-wiki-max-of-ja",
        type=float,
        default=0.15,
        help="Hard cap on Japanese Wikipedia share within JA domain (must be <= 0.15; default: 0.15).",
    )
    parser.add_argument(
        "--ja-wiki-max-of-total",
        type=float,
        default=HARD_MAX_JA_WIKI_OF_TOTAL,
        help="Hard cap on Japanese Wikipedia share of total corpus (must be <= 0.0675; default: 0.0675).",
    )
    parser.add_argument(
        "--min-ja-edu-score",
        type=float,
        default=2.5,
        help="Minimum edu_score for hotchpotch/fineweb-2-edu-japanese (default: 2.5).",
    )
    parser.add_argument(
        "--min-en-edu-score",
        type=float,
        default=3.0,
        help="Minimum score for HuggingFaceTB/fineweb-edu (default: 3.0).",
    )
    parser.add_argument("--min-chars", type=int, default=64, help="Minimum document length in chars (default: 64).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline dry-run: print domain/source token budgets, Wikipedia cap check, and Drive storage.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline synthetic unit & roundtrip test suite without HF downloads.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.target_tokens < 2:
        print("[ERROR] --target-tokens must be >= 2.", file=sys.stderr)
        return 2
    if args.shard_tokens < 2:
        print("[ERROR] --shard-tokens must be >= 2.", file=sys.stderr)
        return 2

    try:
        sources, domains = build_v3_sources(
            ja_ratio=args.ja_ratio,
            code_ratio=args.code_ratio,
            math_ratio=args.math_ratio,
            en_ratio=args.en_ratio,
            ja_wiki_max_of_ja=args.ja_wiki_max_of_ja,
            ja_wiki_max_of_total=args.ja_wiki_max_of_total,
            min_ja_edu_score=args.min_ja_edu_score,
            min_en_edu_score=args.min_en_edu_score,
        )
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    merged_out = args.out
    if (args.merge_shards or args.merge_only) and not merged_out:
        merged_out = os.path.join(args.out_dir, f"v3_corpus_{args.format}.bin")

    if args.dry_run:
        print_dry_run_report(
            sources=sources,
            domains=domains,
            target_tokens=args.target_tokens,
            shard_tokens=args.shard_tokens,
            fmt=args.format,
            vocab_size=args.vocab_size,
            out_dir=args.out_dir,
            merged_out=merged_out,
            ja_wiki_max_of_ja=args.ja_wiki_max_of_ja,
        )
        return 0

    if args.merge_only:
        assert merged_out is not None
        info = merge_shards(args.out_dir, merged_out, expected_fmt=args.format)
        print(
            f"[merged] {info['num_shards']} shard(s) -> {info['merged_path']} "
            f"({info['format'].upper()}, vocab={info['vocab_size']}, "
            f"tokens={info['total_tokens']:,}, "
            f"size={info['total_bytes'] / (1024 ** 3):.2f} GiB, {info['elapsed_secs']}s)"
        )
        return 0

    # Live streaming mode: require HuggingFace `tokenizers` and `datasets`
    try:
        from tokenizers import Tokenizer  # type: ignore
    except ImportError:
        print(
            "[ERROR] Missing `tokenizers` package. Install via: pip install tokenizers datasets huggingface_hub",
            file=sys.stderr,
        )
        return 1

    try:
        import datasets  # noqa: F401
    except ImportError:
        print(
            "[ERROR] Missing `datasets` package. Install via: pip install tokenizers datasets huggingface_hub",
            file=sys.stderr,
        )
        return 1

    if not os.path.isfile(args.tokenizer):
        print(f"[ERROR] Tokenizer file not found: {args.tokenizer}", file=sys.stderr)
        return 1

    tok = Tokenizer.from_file(args.tokenizer)
    if hasattr(tok, "compile") and not hasattr(tok, "encode"):
        tok = tok.compile()
    vocab_size = int(tok.get_vocab_size(with_added_tokens=True))
    _, _, _, max_id = FORMAT_SPECS[args.format]
    if vocab_size > max_id + 1:
        print(
            f"[ERROR] Tokenizer vocab_size={vocab_size} exceeds {args.format.upper()} limit "
            f"({max_id + 1}). Pass --format snnt0001 for u32.",
            file=sys.stderr,
        )
        return 2

    eos_id = tok.token_to_id(EOS_TOKEN_STR)
    eos_ids = [int(eos_id)] if eos_id is not None else []
    if eos_id is None:
        print(
            f"[WARN] Special token {EOS_TOKEN_STR!r} not found in {args.tokenizer}; "
            "documents will be separated by newline.",
            file=sys.stderr,
        )

    def encode_doc(text: str) -> List[int]:
        payload = text.replace("\r\n", "\n").strip() + "\n"
        return list(tok.encode(payload, add_special_tokens=False).ids)

    print_dry_run_report(
        sources=sources,
        domains=domains,
        target_tokens=args.target_tokens,
        shard_tokens=args.shard_tokens,
        fmt=args.format,
        vocab_size=vocab_size,
        out_dir=args.out_dir,
        merged_out=merged_out if args.merge_shards else None,
        ja_wiki_max_of_ja=args.ja_wiki_max_of_ja,
    )

    stream_factory = make_hf_stream_factory(min_chars=args.min_chars)
    manifest = build_shards_from_streams(
        out_dir=args.out_dir,
        sources=sources,
        domains=domains,
        stream_factory=stream_factory,
        encode_fn=encode_doc,
        eos_ids=eos_ids,
        fmt=args.format,
        vocab_size=vocab_size,
        target_tokens=args.target_tokens,
        shard_tokens=args.shard_tokens,
        seed=args.seed,
        max_shards=args.max_shards,
        quiet=False,
    )
    print(
        f"[done] shards={len(manifest['completed_shards'])} "
        f"total_tokens={manifest['total_tokens_written']:,}/{args.target_tokens:,} "
        f"manifest={os.path.join(args.out_dir, 'manifest.json')}"
    )

    if args.merge_shards:
        assert merged_out is not None
        info = merge_shards(args.out_dir, merged_out, expected_fmt=args.format)
        print(
            f"[merged] {info['num_shards']} shard(s) -> {info['merged_path']} "
            f"({info['format'].upper()}, vocab={info['vocab_size']}, "
            f"tokens={info['total_tokens']:,}, "
            f"size={info['total_bytes'] / (1024 ** 3):.2f} GiB, {info['elapsed_secs']}s)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
