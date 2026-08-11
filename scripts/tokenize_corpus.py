#!/usr/bin/env python3
"""
Encode the corpus through a trained tokenizer into flat binary token arrays
ready for GPU pretraining data loaders.

BPE encoding is CPU-bound (HuggingFace `tokenizers` is Rust, not CUDA).
Speedup comes from multiprocessing shards + encode_batch, not the GPU.

Design: writes ONE FLAT, CONCATENATED array of token IDs per split (not
pre-sliced into fixed-length blocks). Documents are separated by an EOS
token. "Chunking" into fixed sequence length happens virtually at data-load
time via memmap slicing - see common/packed_dataset.py.

Usage:
    # full run on a big CPU box (e.g. GCP)
    python scripts/tokenize_corpus.py \\
        --tokenizer tokenizer/gurmukhi_bpe.json \\
        --input data/processed/sangraha/verified/pan \\
        --input data/processed/archive_panjabi/books/pan_Guru \\
        --val-fraction 0.001 \\
        --workers 32 \\
        --out-dir data/tokenized/v2

    # smoke / bounded
    python scripts/tokenize_corpus.py \\
        --tokenizer tokenizer/gurmukhi_bpe.json \\
        --input data/processed/sangraha/verified/pan \\
        --max-chars 5000000 \\
        --workers 8 \\
        --out-dir data/tokenized/poc
"""
import argparse
import gzip
import json
import os
import random
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.parallel import default_workers
from common.shards import list_shards


def _shard_seed(base_seed: int, shard_path: str) -> int:
    return (base_seed ^ (hash(shard_path) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _encode_shard(payload: Tuple) -> Dict[str, Any]:
    """
    Worker: read one .jsonl.gz shard, batch-encode, write temp train/val bins.

    Returns paths + per-doc token lengths (for building final doc_idx offsets).
    """
    (
        shard_path,
        tokenizer_path,
        eos_token,
        dtype_name,
        sample_rate,
        val_fraction,
        seed,
        batch_size,
        tmp_dir,
        max_chars,
        max_docs,
    ) = payload

    # Avoid nested rayon + process-pool oversubscription.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import numpy as np
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    eos_id = tok.token_to_id(eos_token)
    np_dtype = np.uint16 if dtype_name == "uint16" else np.int32

    rng = random.Random(_shard_seed(seed, shard_path))
    val_rng = random.Random(_shard_seed(seed + 1, shard_path))

    texts: List[str] = []
    splits: List[str] = []
    n_chars = 0
    n_docs = 0

    with gzip.open(shard_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if sample_rate < 1.0 and rng.random() > sample_rate:
                continue
            rec = json.loads(line)
            text = rec.get("text")
            if not text:
                continue

            texts.append(text)
            split = "val" if (val_fraction > 0 and val_rng.random() < val_fraction) else "train"
            splits.append(split)
            n_chars += len(text)
            n_docs += 1

            if max_chars is not None and n_chars >= max_chars:
                break
            if max_docs is not None and n_docs >= max_docs:
                break

    shard_tag = f"{os.path.basename(shard_path)}.{os.getpid()}"
    out_paths = {
        "train": os.path.join(tmp_dir, f"{shard_tag}.train.bin"),
        "val": os.path.join(tmp_dir, f"{shard_tag}.val.bin"),
    }
    doc_lengths = {"train": [], "val": []}
    token_counts = {"train": 0, "val": 0}
    doc_counts = {"train": 0, "val": 0}

    files = {s: open(out_paths[s], "wb") for s in ("train", "val")}
    try:
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_splits = splits[i : i + batch_size]
            encodings = tok.encode_batch(batch_texts)
            for enc, split in zip(encodings, batch_splits):
                ids = enc.ids
                ids.append(eos_id)
                arr = np.asarray(ids, dtype=np_dtype)
                files[split].write(arr.tobytes())
                doc_lengths[split].append(len(ids))
                token_counts[split] += len(ids)
                doc_counts[split] += 1
    finally:
        for fh in files.values():
            fh.close()

    # Drop empty val file to keep merge simple.
    if doc_counts["val"] == 0 and os.path.exists(out_paths["val"]):
        os.remove(out_paths["val"])
        out_paths["val"] = None

    return {
        "shard": shard_path,
        "n_chars": n_chars,
        "paths": out_paths,
        "doc_lengths": doc_lengths,
        "token_counts": token_counts,
        "doc_counts": doc_counts,
    }


def _merge_bins(
    results: List[Dict[str, Any]],
    out_dir: str,
    splits: List[str],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Concatenate per-shard bins in shard order; build doc_idx.npy files."""
    import numpy as np

    token_counts = {s: 0 for s in splits}
    doc_counts = {s: 0 for s in splits}
    doc_offsets = {s: [] for s in splits}

    out_files = {s: open(os.path.join(out_dir, f"{s}.bin"), "wb") for s in splits}
    try:
        for res in results:
            for split in splits:
                path = res["paths"].get(split)
                lengths = res["doc_lengths"].get(split, [])
                if not lengths:
                    continue
                if path and os.path.exists(path):
                    with open(path, "rb") as src:
                        while True:
                            chunk = src.read(8 * 1024 * 1024)
                            if not chunk:
                                break
                            out_files[split].write(chunk)
                    os.remove(path)

                for n in lengths:
                    doc_offsets[split].append(token_counts[split])
                    token_counts[split] += n
                    doc_counts[split] += 1
    finally:
        for fh in out_files.values():
            fh.close()

    for split in splits:
        offs = np.asarray(doc_offsets[split], dtype=np.int64)
        np.save(os.path.join(out_dir, f"{split}.doc_idx.npy"), offs)

    return token_counts, doc_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="Path to a trained tokenizer.json")
    ap.add_argument("--input", action="append", required=True,
                     help="A data/processed/... directory; repeat for multiple sources")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eos-token", default="</s>")
    ap.add_argument("--dtype", choices=["uint16", "int32"], default="uint16")
    ap.add_argument("--val-fraction", type=float, default=0.0)
    ap.add_argument("--sample-rate", type=float, default=1.0)
    ap.add_argument("--max-chars", type=int, default=None,
                     help="Stop after this many chars (applied per-shard when --workers>1; "
                          "use --workers 1 for a global hard cap)")
    ap.add_argument("--max-docs", type=int, default=None,
                     help="Stop after this many docs (same caveat as --max-chars)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--workers", type=int, default=None,
                     help="Parallel shard workers (default: cpu_count - 1). "
                          "BPE is CPU-bound; GPU is unused here.")
    ap.add_argument("--batch-size", type=int, default=1024,
                     help="Docs per encode_batch call inside each worker")
    ap.add_argument("--log-every", type=int, default=1,
                     help="Print progress every N completed shards")
    args = ap.parse_args()

    try:
        import numpy as np
        from tokenizers import Tokenizer
    except ImportError as e:
        raise ImportError("pip install tokenizers numpy") from e

    tok = Tokenizer.from_file(args.tokenizer)
    eos_id = tok.token_to_id(args.eos_token)
    if eos_id is None:
        raise SystemExit(f"'{args.eos_token}' not found in tokenizer vocab - check --eos-token")

    vocab_size = tok.get_vocab_size()
    if args.dtype == "uint16" and vocab_size - 1 > 65535:
        raise SystemExit(f"vocab_size={vocab_size} exceeds uint16 range; use --dtype int32")

    shards = list_shards(args.input)
    if not shards:
        raise SystemExit(f"No .jsonl.gz shards found under {args.input}")

    workers = default_workers(args.workers)
    # Hard global caps need sequential streaming to stay exact.
    if (args.max_chars is not None or args.max_docs is not None) and workers > 1:
        print("[tokenize] note: --max-chars/--max-docs with --workers>1 are applied "
              "per shard (approximate). Use --workers 1 for a strict global cap.")

    print(f"[tokenize] {len(shards)} shard file(s), tokenizer vocab_size={vocab_size}, "
          f"eos_id={eos_id}, dtype={args.dtype}, workers={workers}, batch_size={args.batch_size}")

    os.makedirs(args.out_dir, exist_ok=True)
    splits = ["train"]
    if args.val_fraction > 0:
        splits.append("val")

    t0 = time.time()
    tmp_dir = tempfile.mkdtemp(prefix="tokenize_", dir=args.out_dir)

    payloads = [
        (
            shard,
            args.tokenizer,
            args.eos_token,
            args.dtype,
            args.sample_rate,
            args.val_fraction,
            args.seed,
            args.batch_size,
            tmp_dir,
            args.max_chars,
            args.max_docs,
        )
        for shard in shards
    ]

    results_by_shard: Dict[str, Dict[str, Any]] = {}
    done = 0
    total_chars = 0

    try:
        if workers <= 1:
            for payload in payloads:
                res = _encode_shard(payload)
                results_by_shard[res["shard"]] = res
                done += 1
                total_chars += res["n_chars"]
                if done % args.log_every == 0 or done == len(shards):
                    elapsed = time.time() - t0
                    print(f"[tokenize] shards {done}/{len(shards)} "
                          f"({total_chars:,} chars, {elapsed:.1f}s)")
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_encode_shard, p): p[0] for p in payloads}
                for fut in as_completed(futures):
                    res = fut.result()
                    results_by_shard[res["shard"]] = res
                    done += 1
                    total_chars += res["n_chars"]
                    if done % args.log_every == 0 or done == len(shards):
                        elapsed = time.time() - t0
                        rate = done / elapsed if elapsed > 0 else 0
                        print(f"[tokenize] shards {done}/{len(shards)} "
                              f"({total_chars:,} chars, {rate:.2f} shards/s, {elapsed:.1f}s)")

        # Merge in original shard order so the flat stream is deterministic.
        ordered = [results_by_shard[s] for s in shards if s in results_by_shard]
        print(f"[tokenize] merging {len(ordered)} shard outputs...")
        token_counts, doc_counts = _merge_bins(ordered, args.out_dir, splits)
    finally:
        # Cleanup any leftover temps.
        for name in os.listdir(tmp_dir):
            try:
                os.remove(os.path.join(tmp_dir, name))
            except OSError:
                pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass

    meta = {
        "tokenizer_path": args.tokenizer,
        "vocab_size": vocab_size,
        "eos_token": args.eos_token,
        "eos_id": eos_id,
        "dtype": args.dtype,
        "workers": workers,
        "splits": {
            s: {"n_tokens": token_counts[s], "n_docs": doc_counts[s]}
            for s in splits
        },
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("-" * 60)
    print(f"[tokenize] done in {time.time() - t0:.1f}s")
    for s in splits:
        print(f"[tokenize] {s}: {doc_counts[s]:,} docs, {token_counts[s]:,} tokens "
              f"-> {os.path.join(args.out_dir, s + '.bin')}")
    print(f"[tokenize] meta written to {os.path.join(args.out_dir, 'meta.json')}")


if __name__ == "__main__":
    main()
