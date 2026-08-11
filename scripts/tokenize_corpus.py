#!/usr/bin/env python3
"""
Encode the corpus through a trained tokenizer into flat binary token arrays
ready for GPU pretraining data loaders.

Design: writes ONE FLAT, CONCATENATED array of token IDs per split (not
pre-sliced into fixed-length blocks). Documents are separated by an EOS
token. "Chunking" into fixed sequence length happens virtually at data-load
time via memmap slicing - see common/packed_dataset.py. This is the
standard nanoGPT/GPT-NeoX/Megatron approach: a memmap slice is O(1) random
access with no decode/copy cost, and it doesn't lock in a sequence length
at prep time (you can train at 2048 today and 4096 later from the same
.bin file with zero re-tokenization).

Output per split (default splits: train, val):
    <out_dir>/<split>.bin        - flat token IDs, dtype uint16 or int32
    <out_dir>/<split>.doc_idx.npy - int64 array: token offset where each
                                    document starts (for doc-aware sampling)
    <out_dir>/meta.json           - dtype, vocab_size, eos_id, counts, etc.

Usage:
    # PoC first - bound it, same discipline as the tokenizer training runs
    python scripts/tokenize_corpus.py \\
        --tokenizer tokenizer/gurmukhi_bpe_v1.json \\
        --input data/processed/sangraha/verified/pan \\
        --input data/processed/sangraha/unverified/pan \\
        --max-chars 5000000 \\
        --out-dir data/tokenized/poc

    # full run
    python scripts/tokenize_corpus.py \\
        --tokenizer tokenizer/gurmukhi_bpe_v1.json \\
        --input data/processed/sangraha/verified/pan \\
        --input data/processed/sangraha/unverified/pan \\
        --val-fraction 0.001 \\
        --out-dir data/tokenized/v1
"""
import argparse
import gzip
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.shards import list_shards


def iter_records(shards, sample_rate=1.0, max_chars=None, max_docs=None, seed=13, log_every=200_000):
    rng = random.Random(seed)
    n_docs = 0
    n_chars = 0
    t0 = time.time()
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
                if not text:
                    continue

                n_docs += 1
                n_chars += len(text)
                yield rec

                if n_docs % log_every == 0:
                    elapsed = time.time() - t0
                    rate = n_chars / elapsed if elapsed > 0 else 0
                    print(f"[tokenize] streamed {n_docs:,} docs, {n_chars:,} chars "
                          f"({rate:,.0f} chars/s)")

                if max_chars is not None and n_chars >= max_chars:
                    print(f"[tokenize] hit --max-chars ({max_chars:,}), stopping stream")
                    return
                if max_docs is not None and n_docs >= max_docs:
                    print(f"[tokenize] hit --max-docs ({max_docs:,}), stopping stream")
                    return
    print(f"[tokenize] stream exhausted: {n_docs:,} docs, {n_chars:,} chars total")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="Path to a trained tokenizer.json")
    ap.add_argument("--input", action="append", required=True,
                     help="A data/processed/... directory; repeat for multiple sources")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eos-token", default="</s>",
                     help="Special token inserted between documents in the flat stream")
    ap.add_argument("--dtype", choices=["uint16", "int32"], default="uint16",
                     help="uint16 halves disk/IO vs int32 and comfortably fits a 32k vocab "
                          "(max id 65535). Standard practice (nanoGPT etc.): store as uint16, "
                          "cast to int64 only when building a torch batch tensor. Use int32 "
                          "only if you expect vocab_size > 65536 later.")
    ap.add_argument("--val-fraction", type=float, default=0.0,
                     help="Fraction of documents reserved for a val split, e.g. 0.001. "
                          "Held out at the document level so no document straddles both.")
    ap.add_argument("--sample-rate", type=float, default=1.0)
    ap.add_argument("--max-chars", type=int, default=None)
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--log-every", type=int, default=200_000)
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
    np_dtype = np.uint16 if args.dtype == "uint16" else np.int32
    if args.dtype == "uint16" and vocab_size - 1 > 65535:
        raise SystemExit(f"vocab_size={vocab_size} exceeds uint16 range; use --dtype int32")

    shards = list_shards(args.input)
    if not shards:
        raise SystemExit(f"No .jsonl.gz shards found under {args.input}")
    print(f"[tokenize] {len(shards)} shard file(s), tokenizer vocab_size={vocab_size}, "
          f"eos_id={eos_id}, dtype={args.dtype}")

    os.makedirs(args.out_dir, exist_ok=True)
    splits = ["train"]
    if args.val_fraction > 0:
        splits.append("val")

    files = {s: open(os.path.join(args.out_dir, f"{s}.bin"), "wb") for s in splits}
    doc_offsets = {s: [] for s in splits}
    token_counts = {s: 0 for s in splits}
    doc_counts = {s: 0 for s in splits}

    rng = random.Random(args.seed + 1)  # separate stream from the sampling rng
    t0 = time.time()
    total_seen = 0

    try:
        for rec in iter_records(shards, sample_rate=args.sample_rate, max_chars=args.max_chars,
                                 max_docs=args.max_docs, seed=args.seed, log_every=args.log_every):
            text = rec["text"]
            ids = tok.encode(text).ids
            ids.append(eos_id)

            split = "val" if (args.val_fraction > 0 and rng.random() < args.val_fraction) else "train"
            arr = np.asarray(ids, dtype=np_dtype)

            doc_offsets[split].append(token_counts[split])
            files[split].write(arr.tobytes())
            token_counts[split] += len(ids)
            doc_counts[split] += 1
            total_seen += 1

            if total_seen % args.log_every == 0:
                elapsed = time.time() - t0
                rate = total_seen / elapsed if elapsed > 0 else 0
                print(f"[tokenize] encoded {total_seen:,} docs "
                      f"(train={token_counts['train']:,} tok, "
                      f"val={token_counts.get('val', 0):,} tok) "
                      f"{rate:,.0f} docs/s")
    finally:
        for f in files.values():
            f.close()

    for split in splits:
        offs = np.asarray(doc_offsets[split], dtype=np.int64)
        np.save(os.path.join(args.out_dir, f"{split}.doc_idx.npy"), offs)

    meta = {
        "tokenizer_path": args.tokenizer,
        "vocab_size": vocab_size,
        "eos_token": args.eos_token,
        "eos_id": eos_id,
        "dtype": args.dtype,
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