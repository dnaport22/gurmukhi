#!/usr/bin/env python3
"""
Download all Sangraha Punjabi (Gurmukhi) subsets in parallel.

Each subset (verified, unverified, synthetic) runs in its own process so
network + CPU work overlap. Uses hf_transfer when installed for faster
Hub downloads.

Usage:
    python scripts/fetch_all_punjabi.py
    python scripts/fetch_all_punjabi.py --workers 3 --max-docs 5000   # smoke test
    python scripts/fetch_all_punjabi.py --no-streaming --workers 8  # bulk + parallel normalize
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.hf_utils import enable_hf_transfer
from fetchers.sangraha import DEFAULT_PUNJABI_SUBSETS, GURMUKHI_LANG

FETCH_SCRIPT = os.path.join(os.path.dirname(__file__), "fetch.py")


def _run_subset(args_tuple):
    subset, common_args = args_tuple
    cmd = [sys.executable, FETCH_SCRIPT, "--source", "sangraha", "--subset", subset,
           "--lang", GURMUKHI_LANG]
    cmd.extend(common_args)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0
    return subset, proc.returncode, elapsed, proc.stdout, proc.stderr


def parse_args():
    p = argparse.ArgumentParser(description="Fetch all Sangraha Punjabi subsets in parallel.")
    p.add_argument("--subsets", nargs="+", default=list(DEFAULT_PUNJABI_SUBSETS),
                    help=f"Subsets to fetch (default: {list(DEFAULT_PUNJABI_SUBSETS)}). "
                         f"All use {GURMUKHI_LANG} (Gurmukhi script only).")
    p.add_argument("--parallel-subsets", type=int, default=None,
                    help="How many subsets to download at once (default: all requested)")
    p.add_argument("--workers", type=int, default=None,
                    help="Per-subset normalize workers passed to fetch.py")
    p.add_argument("--batch-size", type=int, default=256,
                    help="Per-subset batch size passed to fetch.py")
    p.add_argument("--out-root", default="data/processed")
    p.add_argument("--min-gurmukhi-ratio", type=float, default=0.5)
    p.add_argument("--min-chars", type=int, default=20)
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--no-streaming", action="store_true")
    p.add_argument("--shard-size", type=int, default=50_000)
    p.add_argument("--dedup-file", default=None)
    p.add_argument("--no-hf-transfer", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.no_hf_transfer and enable_hf_transfer():
        print("[fetch_all] hf_transfer enabled for faster Hub downloads")
    elif not args.no_hf_transfer:
        print("[fetch_all] tip: pip install hf_transfer for faster downloads")

    common_args = [
        "--out-root", args.out_root,
        "--min-gurmukhi-ratio", str(args.min_gurmukhi_ratio),
        "--min-chars", str(args.min_chars),
        "--shard-size", str(args.shard_size),
        "--batch-size", str(args.batch_size),
    ]
    if args.workers is not None:
        common_args.extend(["--workers", str(args.workers)])
    if args.max_docs is not None:
        common_args.extend(["--max-docs", str(args.max_docs)])
    if args.no_streaming:
        common_args.append("--no-streaming")
    if args.dedup_file:
        common_args.extend(["--dedup-file", args.dedup_file])

    n_parallel = args.parallel_subsets or len(args.subsets)
    n_parallel = min(n_parallel, len(args.subsets))
    print(f"[fetch_all] subsets={args.subsets} parallel={n_parallel}")

    t0 = time.time()
    failures = []
    with ProcessPoolExecutor(max_workers=n_parallel) as pool:
        futures = {
            pool.submit(_run_subset, (subset, common_args)): subset
            for subset in args.subsets
        }
        for fut in as_completed(futures):
            subset, rc, elapsed, stdout, stderr = fut.result()
            if rc == 0:
                print(f"[fetch_all] {subset}: OK in {elapsed:.1f}s")
                if stdout.strip():
                    for line in stdout.strip().splitlines()[-4:]:
                        print(f"  {line}")
            else:
                print(f"[fetch_all] {subset}: FAILED (exit {rc}) in {elapsed:.1f}s")
                if stderr.strip():
                    print(stderr.strip()[-2000:])
                failures.append(subset)

    print("-" * 60)
    print(f"[fetch_all] done in {time.time() - t0:.1f}s")
    if failures:
        print(f"[fetch_all] failed subsets: {failures}")
        raise SystemExit(1)
    print("[fetch_all] all subsets fetched successfully")


if __name__ == "__main__":
    main()
