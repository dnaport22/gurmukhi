#!/usr/bin/env python3
"""
Uniform fetch CLI. Every source produces the same output shape at:

    data/processed/<source>/<subset>/<lang>/<source>-<shard>.jsonl.gz

Examples
--------
# Sangraha, human-verified Gurmukhi Punjabi text, streamed
python scripts/fetch.py --source sangraha --subset verified --lang pan

# Same, but cap it while you're testing the pipeline
python scripts/fetch.py --source sangraha --subset verified --lang pan --max-docs 2000

# Multicore normalize/filter (Hub download stays single-stream)
python scripts/fetch.py --source sangraha --subset verified --lang pan --workers 8

# Bulk download + parallel datasets filtering (fastest for full pulls)
python scripts/fetch.py --source sangraha --subset verified --lang pan --no-streaming --workers 8

# All Punjabi subsets in parallel
python scripts/fetch_all_punjabi.py --workers 8
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.dedup import DedupStore
from common.hf_utils import enable_hf_transfer
from common.parallel import batched, default_workers
from common.schema import validate_record
from common.writer import ShardedJsonlWriter
from fetchers.registry import get_fetcher_class
from fetchers.worker import normalize_batch


def parse_args():
    p = argparse.ArgumentParser(description="Fetch and normalize Gurmukhi corpus data.")
    p.add_argument("--source", required=True, help="Registered source name, e.g. 'sangraha'")
    p.add_argument("--subset", default="verified", help="Source-specific subset, e.g. 'verified'")
    p.add_argument("--lang", default="pan_Guru",
                    help="Language/script tag (default: pan_Guru, Gurmukhi only)")
    p.add_argument("--out-root", default="data/processed", help="Root output directory")
    p.add_argument("--shard-size", type=int, default=50_000, help="Records per output shard")
    p.add_argument("--min-gurmukhi-ratio", type=float, default=0.5,
                    help="Drop docs below this fraction of Gurmukhi-script characters")
    p.add_argument("--min-chars", type=int, default=20, help="Drop docs shorter than this")
    p.add_argument("--max-docs", type=int, default=None, help="Stop after N raw docs (testing)")
    p.add_argument("--no-streaming", action="store_true", help="Download full split instead of streaming")
    p.add_argument("--workers", type=int, default=1,
                    help="Parallel workers for normalize/filter (default: 1). "
                         "With --no-streaming, passed to datasets.filter num_proc.")
    p.add_argument("--batch-size", type=int, default=256,
                    help="Raw docs per worker batch when --workers > 1 and streaming")
    p.add_argument("--dedup-file", default=None,
                    help="Path to persist seen-doc hashes across runs/sources "
                         "(default: <out-root>/.dedup_hashes.txt)")
    p.add_argument("--log-every", type=int, default=5000,
                    help="Progress log interval. Use 10-50 for archive_panjabi (~2.4k books).")
    p.add_argument("--no-hf-transfer", action="store_true",
                    help="Do not enable hf_transfer even if installed")
    return p.parse_args()


def _fetcher_kwargs(args) -> dict:
    kwargs = {
        "lang": args.lang,
        "subset": args.subset,
        "min_gurmukhi_ratio": args.min_gurmukhi_ratio,
        "min_chars": args.min_chars,
        "max_docs": args.max_docs,
    }
    if args.source == "sangraha":
        kwargs.update({
            "streaming": not args.no_streaming,
            "num_proc": default_workers(args.workers) if args.no_streaming else 1,
        })
    return kwargs


def _write_record(rec_dict, dedup, writer):
    if not dedup.add_if_new(rec_dict["text"]):
        return False, 0
    validate_record(rec_dict)
    writer.write(rec_dict)
    return True, rec_dict["n_chars"]


def _fetch_sequential(fetcher, dedup, writer, args):
    seen_raw = 0
    kept = 0
    dropped_dup = 0
    total_chars = 0
    t0 = time.time()

    for rec in fetcher.run():
        seen_raw += 1
        rec_dict = rec.to_json()
        ok, nchars = _write_record(rec_dict, dedup, writer)
        if ok:
            kept += 1
            total_chars += nchars
        else:
            dropped_dup += 1
        if seen_raw % args.log_every == 0:
            elapsed = time.time() - t0
            rate = seen_raw / elapsed if elapsed > 0 else 0
            print(f"[fetch] raw={seen_raw} kept={kept} dup={dropped_dup} ({rate:.1f} docs/s)")

    return seen_raw, kept, dropped_dup, total_chars


def _fetch_archive_parallel(fetcher, dedup, writer, args):
    """I/O-bound: one book per thread, write as each download finishes."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    workers = default_workers(args.workers)
    seen_raw = 0
    kept = 0
    dropped_dup = 0
    dropped_filter = 0
    total_chars = 0
    t0 = time.time()
    last_log_kept = 0

    def process_one(raw):
        rec = fetcher.normalize(raw)
        return rec.to_json() if rec is not None else None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        for raw in fetcher.iter_raw():
            seen_raw += 1
            pending.add(pool.submit(process_one, raw))

            if len(pending) < workers * 2:
                continue

            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                rec_dict = fut.result()
                if rec_dict is None:
                    dropped_filter += 1
                    continue
                ok, nchars = _write_record(rec_dict, dedup, writer)
                if ok:
                    kept += 1
                    total_chars += nchars
                else:
                    dropped_dup += 1

            if kept - last_log_kept >= args.log_every:
                elapsed = time.time() - t0
                rate = seen_raw / elapsed if elapsed > 0 else 0
                print(f"[fetch] raw={seen_raw} kept={kept} dup={dropped_dup} "
                      f"filtered={dropped_filter} chars={total_chars:,} ({rate:.1f} raw/s)")
                last_log_kept = kept

        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                rec_dict = fut.result()
                if rec_dict is None:
                    dropped_filter += 1
                    continue
                ok, nchars = _write_record(rec_dict, dedup, writer)
                if ok:
                    kept += 1
                    total_chars += nchars
                else:
                    dropped_dup += 1

    return seen_raw, kept, dropped_dup, total_chars


def _fetch_parallel_streaming(fetcher, dedup, writer, args):
    from concurrent.futures import ProcessPoolExecutor

    workers = default_workers(args.workers)
    fetcher_kwargs = _fetcher_kwargs(args)
    payload_base = (args.source, fetcher_kwargs)

    seen_raw = 0
    kept = 0
    dropped_dup = 0
    dropped_filter = 0
    total_chars = 0
    t0 = time.time()
    last_log_kept = 0

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = []
        for batch in batched(fetcher.iter_raw(), args.batch_size):
            seen_raw += len(batch)
            futures.append(pool.submit(normalize_batch, (*payload_base, batch)))

            while len(futures) > workers * 2:
                batch_kept = 0
                batch_n = 0
                for rec_dict in futures.pop(0).result():
                    batch_n += 1
                    ok, nchars = _write_record(rec_dict, dedup, writer)
                    if ok:
                        kept += 1
                        batch_kept += 1
                        total_chars += nchars
                    else:
                        dropped_dup += 1
                dropped_filter += batch_n - batch_kept

                if kept - last_log_kept >= args.log_every or seen_raw % args.log_every == 0:
                    elapsed = time.time() - t0
                    rate = seen_raw / elapsed if elapsed > 0 else 0
                    print(f"[fetch] raw={seen_raw} kept={kept} dup={dropped_dup} "
                          f"filtered={dropped_filter} chars={total_chars:,} ({rate:.1f} raw/s)")
                    last_log_kept = kept

        for fut in futures:
            batch_kept = 0
            batch_n = 0
            for rec_dict in fut.result():
                batch_n += 1
                ok, nchars = _write_record(rec_dict, dedup, writer)
                if ok:
                    kept += 1
                    batch_kept += 1
                    total_chars += nchars
                else:
                    dropped_dup += 1
            dropped_filter += batch_n - batch_kept

    return seen_raw, kept, dropped_dup, total_chars


def main():
    args = parse_args()

    if not args.no_hf_transfer and enable_hf_transfer():
        print("[fetch] hf_transfer enabled")
    elif not args.no_hf_transfer:
        print("[fetch] tip: pip install hf_transfer for faster Hub downloads")

    fetcher_cls = get_fetcher_class(args.source)
    fetcher = fetcher_cls(**_fetcher_kwargs(args))

    out_dir = os.path.join(args.out_root, args.source, args.subset, args.lang)
    dedup_path = args.dedup_file or os.path.join(args.out_root, ".dedup_hashes.txt")
    os.makedirs(os.path.dirname(dedup_path) or ".", exist_ok=True)

    dedup = DedupStore(dedup_path)
    writer = ShardedJsonlWriter(out_dir, prefix=f"{args.source}-{args.subset}-{args.lang}",
                                 shard_size=args.shard_size)

    workers = default_workers(args.workers)
    use_archive_parallel = (
        workers > 1
        and not args.no_streaming
        and args.source == "archive_panjabi"
    )
    use_parallel_stream = (
        workers > 1
        and not args.no_streaming
        and args.source == "sangraha"
    )

    print(f"[fetch] source={args.source} subset={args.subset} lang={args.lang} "
          f"streaming={not args.no_streaming} workers={workers}")
    if use_archive_parallel:
        print("[fetch] archive mode: thread pool, one book per download (writes stream in)")
    if hasattr(fetcher, "data_dir"):
        print(f"[fetch] hub data_dir={fetcher.data_dir}")
    print(f"[fetch] writing to {out_dir}")
    print(f"[fetch] dedup hashes: {dedup_path} (loaded {len(dedup)} existing)")

    t0 = time.time()
    seen_raw = kept = dropped_dup = total_chars = 0
    try:
        if use_archive_parallel:
            seen_raw, kept, dropped_dup, total_chars = _fetch_archive_parallel(
                fetcher, dedup, writer, args)
        elif use_parallel_stream:
            seen_raw, kept, dropped_dup, total_chars = _fetch_parallel_streaming(
                fetcher, dedup, writer, args)
        else:
            seen_raw, kept, dropped_dup, total_chars = _fetch_sequential(
                fetcher, dedup, writer, args)
    except KeyboardInterrupt:
        print("\n[fetch] interrupted, flushing what we have...")
    finally:
        writer.close()
        dedup.close()

    dropped_filter = seen_raw - kept - dropped_dup
    elapsed = time.time() - t0
    print("-" * 60)
    print(f"[fetch] done in {elapsed:.1f}s")
    print(f"[fetch] raw docs seen     : {seen_raw}")
    print(f"[fetch] kept              : {kept}")
    print(f"[fetch] dropped (filters) : {dropped_filter}  "
          f"(non-Gurmukhi / too short / empty)")
    print(f"[fetch] dropped (dup)     : {dropped_dup}")
    print(f"[fetch] total chars kept  : {total_chars:,}")
    print(f"[fetch] output dir        : {out_dir}")


if __name__ == "__main__":
    main()
