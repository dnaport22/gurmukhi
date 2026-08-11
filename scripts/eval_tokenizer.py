#!/usr/bin/env python3
"""
Evaluate one or more trained tokenizers against a sample of the corpus:
tokens/char (fertility), chars/token, and per-document distribution.

Use this to pick a vocab size from data instead of a rule of thumb - run
the vocab-size sweep in train_bpe.py first, then point this at all the
resulting tokenizer.json files.

Usage:
    # single tokenizer
    python scripts/eval_tokenizer.py \\
        --tokenizer tokenizer/gurmukhi_bpe_50m.json \\
        --input data/processed/sangraha/verified/pan

    # compare a vocab-size sweep in one table
    python scripts/eval_tokenizer.py \\
        --tokenizer tokenizer/smoke_8000.json \\
        --tokenizer tokenizer/smoke_16000.json \\
        --tokenizer tokenizer/smoke_32000.json \\
        --tokenizer tokenizer/smoke_50000.json \\
        --input data/processed/sangraha/verified/pan \\
        --max-docs 50000
"""
import argparse
import glob
import gzip
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def sample_texts(input_dirs, max_docs=None, sample_rate=1.0, seed=7):
    """
    Draws an eval sample from a *different* random stream (seed=7 by default,
    vs. seed=13 used for training in train_bpe.py) so this isn't just
    re-measuring memorized training documents.
    """
    rng = random.Random(seed)
    shards = []
    for d in input_dirs:
        shards.extend(sorted(glob.glob(os.path.join(d, "**", "*.jsonl.gz"), recursive=True)))
    if not shards:
        raise SystemExit(f"No .jsonl.gz shards found under {input_dirs}")

    texts = []
    for fp in shards:
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if sample_rate < 1.0 and rng.random() > sample_rate:
                    continue
                rec = json.loads(line)
                text = rec.get("text")
                if text:
                    texts.append(text)
                if max_docs is not None and len(texts) >= max_docs:
                    return texts
    return texts


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0
    k = (len(sorted_vals) - 1) * p
    f, c = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", action="append", required=True,
                     help="Path to a tokenizer.json; repeat to compare several")
    ap.add_argument("--input", action="append", required=True,
                     help="A data/processed/... directory; repeat for multiple sources")
    ap.add_argument("--max-docs", type=int, default=20_000,
                     help="Cap the eval sample size (full-corpus encode is slow to just eyeball)")
    ap.add_argument("--sample-rate", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    try:
        from tokenizers import Tokenizer
    except ImportError as e:
        raise ImportError("pip install tokenizers") from e

    print(f"[eval] sampling eval set from {args.input} ...")
    texts = sample_texts(args.input, max_docs=args.max_docs,
                          sample_rate=args.sample_rate, seed=args.seed)
    total_chars = sum(len(t) for t in texts)
    print(f"[eval] eval set: {len(texts):,} docs, {total_chars:,} chars\n")

    rows = []
    for tok_path in args.tokenizer:
        tok = Tokenizer.from_file(tok_path)
        per_doc_tokens = []
        n_tokens = 0
        for text in texts:
            n = len(tok.encode(text).ids)
            n_tokens += n
            per_doc_tokens.append(n)
        per_doc_tokens.sort()

        rows.append({
            "path": tok_path,
            "vocab_size": tok.get_vocab_size(),
            "tok_per_char": n_tokens / total_chars if total_chars else 0,
            "chars_per_tok": total_chars / n_tokens if n_tokens else 0,
            "median_toks_doc": percentile(per_doc_tokens, 0.5),
            "p90_toks_doc": percentile(per_doc_tokens, 0.9),
        })

    rows.sort(key=lambda r: r["vocab_size"])

    header = f"{'tokenizer':<28} {'vocab':>8} {'tok/char':>10} {'chars/tok':>10} {'median tok/doc':>15} {'p90 tok/doc':>12}"
    print(header)
    print("-" * len(header))
    for r in rows:
        name = os.path.basename(r["path"])
        print(f"{name:<28} {r['vocab_size']:>8,} {r['tok_per_char']:>10.4f} "
              f"{r['chars_per_tok']:>10.2f} {r['median_toks_doc']:>15.1f} {r['p90_toks_doc']:>12.1f}")

    if len(rows) > 1:
        print("\n[eval] look for where tok/char stops dropping much between "
              "consecutive vocab sizes - that's your diminishing-returns knee.")


if __name__ == "__main__":
    main()