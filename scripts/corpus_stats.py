#!/usr/bin/env python3
"""
Quick sanity report over one or more processed jsonl.gz directories.
Run this before handing data to the BPE trainer.

Usage:
    python scripts/corpus_stats.py data/processed/sangraha/verified/pan
    python scripts/corpus_stats.py data/processed/*/*/pan   # shell-expanded
"""
import argparse
import glob
import gzip
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def iter_records(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, "**", "*.jsonl.gz"), recursive=True)))
        else:
            files.extend(sorted(glob.glob(p)))
    for fp in files:
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="Directories or glob patterns of jsonl.gz shards")
    ap.add_argument("--char-sample", type=int, default=2_000_000,
                     help="Max chars to sample per source for the char-frequency table")
    args = ap.parse_args()

    n_docs = 0
    n_chars = 0
    by_source = Counter()
    by_subset = Counter()
    ratio_bucket = Counter()
    char_freq = Counter()
    chars_sampled = 0

    for rec in iter_records(args.paths):
        n_docs += 1
        n_chars += rec.get("n_chars", len(rec.get("text", "")))
        by_source[rec.get("source", "?")] += 1
        by_subset[f"{rec.get('source','?')}/{rec.get('subset','?')}"] += 1
        r = rec.get("gurmukhi_ratio", 0.0)
        bucket = f"{int(r * 10) * 10}-{int(r * 10) * 10 + 10}%"
        ratio_bucket[bucket] += 1
        if chars_sampled < args.char_sample:
            text = rec.get("text", "")
            char_freq.update(text)
            chars_sampled += len(text)

    print("=" * 60)
    print(f"Documents           : {n_docs:,}")
    print(f"Total characters     : {n_chars:,}")
    print()
    print("By source:")
    for k, v in by_source.most_common():
        print(f"  {k:20s} {v:,}")
    print()
    print("By source/subset:")
    for k, v in by_subset.most_common():
        print(f"  {k:30s} {v:,}")
    print()
    print("Gurmukhi-ratio distribution:")
    for k in sorted(ratio_bucket, key=lambda x: int(x.split("-")[0])):
        print(f"  {k:10s} {ratio_bucket[k]:,}")
    print()
    print(f"Top 30 characters (sampled {chars_sampled:,} chars):")
    for ch, cnt in char_freq.most_common(30):
        display = repr(ch) if ch.isspace() else ch
        print(f"  {display!r:6s} U+{ord(ch):04X}  {cnt:,}")


if __name__ == "__main__":
    main()
