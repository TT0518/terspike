#!/usr/bin/env python3
"""
TerSpike v2 (Section 3.5) Anti-Wikipedia-Bias Educational Pretraining Corpus Builder.

Builds a balanced multilingual (Japanese + Code + Math/Logic + English Edu) pretraining
corpus for 105.9M annealing and 500M / 1.5B zero-from-scratch pretraining, strictly
enforcing Section 3.5 of `design_snn_bitnet_v2.md`:

  - Japanese natural/educational prose (35-45%, default 40%):
      * hotchpotch/fineweb-2-edu-japanese (high-score filter)
      * tohoku-nlp/nanochat-jp-pretrain
      * wikimedia/wikipedia (20231101.ja) -- STRICTLY capped at 10-20% of total (default 12%)
  - Code: Rust & Python ONLY (default 30%):
      * Strictly rejects C / C++ syntax contamination (#include, malloc, std::vector, etc.)
      * Sources: bigcode/starcoderdata (rust, python), HuggingFaceTB/smollm-corpus (python-edu)
  - Logic & Math (default 22%):
      * HuggingFaceTB/finemath (finemath-4plus), open-web-math/open-web-math, meta-math/MetaMathQA
  - English Edu baseline (default 8%):
      * HuggingFaceTB/fineweb-edu (sample-10BT, edu score >= 3.0)

Usage:
  python scripts/prepare_v2_edu_corpus.py --dry-run --target-mb 2048
  python scripts/prepare_v2_edu_corpus.py --out data/v2_edu_500m.txt --target-mb 2048 --seed 42
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple


# Patterns indicating C/C++ contamination (prohibited per Section 3.5 to prevent Rust C-drift)
C_CPP_CONTAMINATION_RE = re.compile(
    r"(?:"
    r"^\s*#\s*include\s*[<\"][^>\"]+[>\"]"
    r"|^\s*#\s*ifndef\s+\w+"
    r"|\bstd::(?:vector|string|cout|cin|endl|shared_ptr|unique_ptr)\b"
    r"|\b(?:printf|scanf|fprintf|malloc|calloc|realloc|free)\s*\("
    r"|\bint\s+main\s*\(\s*(?:void|int\s+argc)"
    r"|\bnullptr\b|\btemplate\s*<\s*(?:typename|class)\b"
    r")",
    re.MULTILINE,
)

EOS_MARKER = "<|eos|>"


@dataclass
class SourceSpec:
    name: str
    group: str
    hf_dataset: str
    hf_config: Optional[str]
    split: str
    text_fields: Tuple[str, ...]
    weight: float
    min_score: Optional[float] = None
    score_field: Optional[str] = None
    filter_no_cpp: bool = False


def build_default_sources(
    ja_wiki_cap: float = 0.12,
    min_edu_score: float = 2.5,
) -> List[SourceSpec]:
    """Return Section 3.5 source specifications with Wikipedia strictly capped."""
    ja_wiki_cap = max(0.0, min(0.20, ja_wiki_cap))
    ja_non_wiki = max(0.20, 0.40 - ja_wiki_cap)
    return [
        # --- Japanese natural/educational text (~40% total, Wikipedia strictly capped <= 20%) ---
        SourceSpec(
            name="fineweb2_edu_ja",
            group="japanese",
            hf_dataset="hotchpotch/fineweb-2-edu-japanese",
            hf_config=None,
            split="train",
            text_fields=("text",),
            weight=ja_non_wiki * 0.65,
            min_score=min_edu_score,
            score_field="edu_score",
        ),
        SourceSpec(
            name="nanochat_jp_pretrain",
            group="japanese",
            hf_dataset="tohoku-nlp/nanochat-jp-pretrain",
            hf_config=None,
            split="train",
            text_fields=("text",),
            weight=ja_non_wiki * 0.35,
        ),
        SourceSpec(
            name="ja_wikipedia_capped",
            group="japanese_wiki",
            hf_dataset="wikimedia/wikipedia",
            hf_config="20231101.ja",
            split="train",
            text_fields=("text",),
            weight=ja_wiki_cap,
        ),
        # --- Code: Rust & Python strictly filtered (30% total, zero C/C++ contamination) ---
        SourceSpec(
            name="starcoder_rust",
            group="code",
            hf_dataset="bigcode/starcoderdata",
            hf_config="rust",
            split="train",
            text_fields=("content", "text"),
            weight=0.16,
            filter_no_cpp=True,
        ),
        SourceSpec(
            name="python_edu",
            group="code",
            hf_dataset="HuggingFaceTB/smollm-corpus",
            hf_config="python-edu",
            split="train",
            text_fields=("text", "content"),
            weight=0.14,
            filter_no_cpp=True,
        ),
        # --- Logic & Math (22% total) ---
        SourceSpec(
            name="finemath_4plus",
            group="math",
            hf_dataset="HuggingFaceTB/finemath",
            hf_config="finemath-4plus",
            split="train",
            text_fields=("text",),
            weight=0.14,
        ),
        SourceSpec(
            name="metamath_qa",
            group="math",
            hf_dataset="meta-math/MetaMathQA",
            hf_config=None,
            split="train",
            text_fields=("query", "response"),
            weight=0.08,
        ),
        # --- English Edu baseline (8% total) ---
        SourceSpec(
            name="fineweb_edu_en",
            group="english_edu",
            hf_dataset="HuggingFaceTB/fineweb-edu",
            hf_config="sample-10BT",
            split="train",
            text_fields=("text",),
            weight=0.08,
            min_score=3.0,
            score_field="score",
        ),
    ]


def is_clean_code_sample(text: str) -> bool:
    """Reject C/C++ contamination so small models never drift from Rust into C syntax."""
    if not text or len(text) < 40:
        return False
    return C_CPP_CONTAMINATION_RE.search(text) is None


def extract_text(row: dict, spec: SourceSpec) -> Optional[str]:
    if spec.min_score is not None and spec.score_field is not None:
        score = row.get(spec.score_field)
        if score is not None:
            try:
                if float(score) < spec.min_score:
                    return None
            except (TypeError, ValueError):
                pass

    if spec.text_fields == ("query", "response"):
        q = str(row.get("query") or "").strip()
        a = str(row.get("response") or "").strip()
        if not q or not a:
            return None
        return f"Question: {q}\nAnswer: {a}"

    for field in spec.text_fields:
        val = row.get(field)
        if isinstance(val, str) and val.strip():
            text = val.strip()
            if spec.filter_no_cpp and not is_clean_code_sample(text):
                return None
            return text
    return None


def stream_source(spec: SourceSpec, seed: int) -> Iterator[str]:
    from datasets import load_dataset  # type: ignore

    kwargs = {"split": spec.split, "streaming": True}
    if spec.hf_config is not None:
        ds = load_dataset(spec.hf_dataset, spec.hf_config, **kwargs)
    else:
        ds = load_dataset(spec.hf_dataset, **kwargs)
    ds = ds.shuffle(seed=seed, buffer_size=4096)
    for row in ds:
        text = extract_text(row, spec)
        if text is not None and len(text) >= 64:
            yield text


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build TerSpike v2 Section 3.5 anti-Wikipedia-bias pretraining corpus."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/v2_edu_corpus.txt",
        help="Output UTF-8 text corpus path (written atomically via .tmp -> rename).",
    )
    parser.add_argument(
        "--target-mb",
        type=float,
        default=1024.0,
        help="Total output corpus size target in MiB (default: 1024 MiB).",
    )
    parser.add_argument(
        "--ja-wiki-max-ratio",
        type=float,
        default=0.12,
        help="Hard cap on Japanese Wikipedia share (Section 3.5: <= 0.20, default: 0.12).",
    )
    parser.add_argument(
        "--min-edu-score",
        type=float,
        default=2.5,
        help="Minimum educational score filter for fineweb-2-edu-japanese (default: 2.5).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print exact byte budgets and source configuration without downloading.",
    )
    args = parser.parse_args()

    if args.ja_wiki_max_ratio > 0.20:
        print(
            f"[ERROR] --ja-wiki-max-ratio={args.ja_wiki_max_ratio} exceeds Section 3.5 cap of 0.20!",
            file=sys.stderr,
        )
        return 2

    sources = build_default_sources(
        ja_wiki_cap=args.ja_wiki_max_ratio,
        min_edu_score=args.min_edu_score,
    )
    total_weight = sum(s.weight for s in sources)
    target_bytes = int(args.target_mb * 1024 * 1024)

    print("=== TerSpike v2 Section 3.5 Corpus Mix ===")
    print(f"target_size : {args.target_mb:.1f} MiB ({target_bytes:,} bytes)")
    print(f"output_path : {args.out}")
    print(f"seed        : {args.seed}")
    print(f"{'source':<24} | {'group':<14} | {'share':>7} | {'budget_mb':>10} | dataset")
    print("-" * 92)
    budgets = {}
    for s in sources:
        share = s.weight / total_weight
        b_bytes = int(target_bytes * share)
        budgets[s.name] = b_bytes
        cfg = f" ({s.hf_config})" if s.hf_config else ""
        print(
            f"{s.name:<24} | {s.group:<14} | {share*100:>6.2f}% | {b_bytes/(1024*1024):>10.2f} | {s.hf_dataset}{cfg}"
        )

    if args.dry_run:
        return 0

    try:
        import datasets  # noqa: F401
    except ImportError:
        print(
            "[ERROR] HuggingFace `datasets` package not installed. Run: pip install datasets",
            file=sys.stderr,
        )
        return 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_path = args.out + ".tmp"
    rng = random.Random(args.seed)

    active = {}
    for idx, s in enumerate(sources):
        if budgets[s.name] <= 0:
            continue
        try:
            active[s.name] = (s, stream_source(s, seed=args.seed + idx * 101))
        except Exception as exc:
            print(f"[WARN] skipping source {s.name} ({s.hf_dataset}): {exc}", file=sys.stderr)

    if not active:
        print("[ERROR] no dataset streams could be opened.", file=sys.stderr)
        return 1

    written_per_source = {name: 0 for name in active}
    total_written = 0
    docs_written = 0

    with open(tmp_path, "w", encoding="utf-8") as fout:
        while active and total_written < target_bytes:
            candidates = [
                name for name in active if written_per_source[name] < budgets[name]
            ]
            if not candidates:
                break
            weights = [active[name][0].weight for name in candidates]
            chosen = rng.choices(candidates, weights=weights, k=1)[0]
            _, it = active[chosen]
            try:
                doc = next(it)
            except StopIteration:
                del active[chosen]
                continue
            except Exception as exc:
                print(f"[WARN] stream error in {chosen}: {exc}", file=sys.stderr)
                del active[chosen]
                continue

            payload = doc.replace("\r\n", "\n").strip() + f"\n{EOS_MARKER}\n"
            n_bytes = len(payload.encode("utf-8"))
            fout.write(payload)
            written_per_source[chosen] += n_bytes
            total_written += n_bytes
            docs_written += 1

            if docs_written % 5000 == 0:
                pct = 100.0 * total_written / max(1, target_bytes)
                print(
                    f"[progress] docs={docs_written:,} written={total_written/(1024*1024):.1f} MiB ({pct:.1f}%)"
                )

    os.replace(tmp_path, args.out)
    print(
        f"[done] wrote {docs_written:,} docs ({total_written/(1024*1024):.2f} MiB) -> {args.out}"
    )
    for name, n_bytes in written_per_source.items():
        pct = 100.0 * n_bytes / max(1, total_written)
        print(f"  - {name:<24}: {n_bytes/(1024*1024):>8.2f} MiB ({pct:5.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
