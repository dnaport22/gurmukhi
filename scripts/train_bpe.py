#!/usr/bin/env python3
"""
BPE trainer over the uniform corpus produced by fetch.py.

At corpus sizes in the hundreds-of-millions-to-billions of characters, run
a subsample first (--sample-rate or --max-chars) to catch config mistakes
in minutes instead of hours, then do the full run once that looks right.

Usage:
    # 1. smoke test on ~1% of the corpus
    python scripts/train_bpe.py \\
        --input data/processed/sangraha/verified/pan \\
        --input data/processed/sangraha/unverified/pan \\
        --vocab-size 32000 \\
        --sample-rate 0.01 \\
        --out tokenizer/gurmukhi_bpe_smoke.json

    # 2. full run (multicore BPE + parallel shard I/O)
    python scripts/train_bpe.py \\
        --input data/processed/sangraha/verified/pan \\
        --input data/processed/sangraha/unverified/pan \\
        --vocab-size 32000 \\
        --workers 8 \\
        --out tokenizer/gurmukhi_bpe.json
"""
import argparse
import gzip
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from queue import Queue
from threading import Thread
from typing import Iterator, List, Optional, Set

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.gurmukhi_alphabet import default_gurmukhi_alphabet
from common.parallel import default_workers, set_tokenizer_threads
from common.shards import list_shards


def iter_texts(
    shards,
    sample_rate=1.0,
    max_chars=None,
    seed=13,
    log_every=200_000,
    prefetch_workers: int = 1,
) -> Iterator[str]:
    """
    Yields document texts, optionally subsampled by document (--sample-rate)
    and/or capped by total characters (--max-chars).
    """
    if prefetch_workers <= 1:
        yield from _iter_texts_sequential(
            shards, sample_rate, max_chars, seed, log_every)
        return
    yield from _iter_texts_prefetch(
        shards, sample_rate, max_chars, seed, log_every, prefetch_workers)


def _read_shard_texts(fp: str, sample_rate: float, seed: int) -> Iterator[str]:
    rng = random.Random(seed ^ (hash(fp) & 0xFFFFFFFF))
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
                yield text


def _iter_texts_sequential(shards, sample_rate, max_chars, seed, log_every):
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
                yield text

                if n_docs % log_every == 0:
                    elapsed = time.time() - t0
                    rate = n_chars / elapsed if elapsed > 0 else 0
                    print(f"[train_bpe] streamed {n_docs:,} docs, "
                          f"{n_chars:,} chars ({rate:,.0f} chars/s)")

                if max_chars is not None and n_chars >= max_chars:
                    print(f"[train_bpe] hit --max-chars ({max_chars:,}), stopping stream")
                    return
    print(f"[train_bpe] stream exhausted: {n_docs:,} docs, {n_chars:,} chars total")


def _iter_texts_prefetch(shards, sample_rate, max_chars, seed, log_every, prefetch_workers):
    """Read upcoming shards on a thread pool while BPE consumes the current one."""
    n_docs = 0
    n_chars = 0
    t0 = time.time()
    q: Queue = Queue(maxsize=prefetch_workers * 2)
    stop_token = object()

    def _load_shard(fp: str) -> List[str]:
        return list(_read_shard_texts(fp, sample_rate, seed))

    def _producer():
        with ThreadPoolExecutor(max_workers=prefetch_workers) as pool:
            for texts in pool.map(_load_shard, shards):
                for text in texts:
                    q.put(text)
        q.put(stop_token)

    Thread(target=_producer, daemon=True).start()

    while True:
        item = q.get()
        if item is stop_token:
            break
        n_docs += 1
        n_chars += len(item)
        yield item

        if n_docs % log_every == 0:
            elapsed = time.time() - t0
            rate = n_chars / elapsed if elapsed > 0 else 0
            print(f"[train_bpe] streamed {n_docs:,} docs, "
                  f"{n_chars:,} chars ({rate:,.0f} chars/s)")

        if max_chars is not None and n_chars >= max_chars:
            print(f"[train_bpe] hit --max-chars ({max_chars:,}), stopping stream")
            return

    print(f"[train_bpe] stream exhausted: {n_docs:,} docs, {n_chars:,} chars total")


def _alphabet_from_shard(args: tuple) -> Set[str]:
    fp, sample_rate, seed = args
    chars: Set[str] = set()
    for text in _read_shard_texts(fp, sample_rate, seed):
        chars.update(text)
    return chars


def build_alphabet(
    shards: List[str],
    sample_rate: float,
    max_chars: Optional[int],
    seed: int,
    workers: int,
    fast_alphabet: bool,
) -> List[str]:
    if fast_alphabet:
        print("[train_bpe] using built-in Gurmukhi alphabet (skip corpus pre-scan)")
        return default_gurmukhi_alphabet()

    print("[train_bpe] pre-scanning corpus for character alphabet...")
    if sample_rate < 1.0:
        print("[train_bpe] note: parallel alphabet scan with --sample-rate < 1 "
              "uses independent RNG per shard (slight bias vs sequential)")

    if workers <= 1:
        alphabet: Set[str] = set()
        n_chars = 0
        for text in iter_texts(shards, sample_rate=sample_rate, max_chars=max_chars,
                               seed=seed, log_every=10**9):
            alphabet.update(text)
            n_chars += len(text)
        initial = sorted(alphabet)
        print(f"[train_bpe] alphabet size: {len(initial)} distinct characters")
        return initial

    alphabet = set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(fp, sample_rate, seed) for fp in shards]
        for chars in pool.map(_alphabet_from_shard, jobs, chunksize=1):
            alphabet |= chars
    initial = sorted(alphabet)
    print(f"[train_bpe] alphabet size: {len(initial)} distinct characters "
          f"({workers} workers)")
    return initial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True,
                     help="A data/processed/... directory; repeat for multiple sources")
    ap.add_argument("--vocab-size", type=int, default=32_000)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--sample-rate", type=float, default=1.0,
                     help="Fraction of documents to keep, e.g. 0.05 for a 5%% smoke test")
    ap.add_argument("--max-chars", type=int, default=None,
                     help="Stop streaming after this many characters, regardless of sample-rate")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="tokenizer/gurmukhi_bpe.json")
    ap.add_argument("--workers", type=int, default=None,
                     help="CPU workers for BPE training (rayon) and parallel I/O "
                          "(default: cpu_count - 1)")
    ap.add_argument("--scan-alphabet", action="store_true",
                     help="Pre-scan corpus for exact character alphabet (extra pass). "
                          "Default: use built-in Gurmukhi block seed (faster).")
    ap.add_argument("--also-save-legacy", action="store_true",
                     help="Also write vocab.json + merges.txt next to --out, for libraries "
                          "that expect the pre-tokenizers.json format")
    ap.add_argument("--level", choices=["byte", "char"], default="char",
                     help="'byte' = GPT-2-style ByteLevel BPE, robust to any input byte but "
                          "wastes vocab reassembling multi-codepoint Gurmukhi graphemes "
                          "(bindi/tippi/addak/vowel signs don't precompose under NFC). "
                          "'char' = operate on Unicode codepoints directly (SentencePiece-style, "
                          "what IndicBERT/mT5 use for Indic scripts) - default, and strongly "
                          "recommended for Gurmukhi.")
    ap.add_argument("--normalizer", choices=["nfc", "nfkc"], default="nfkc",
                     help="NFC and NFKC are identical for Gurmukhi's own combining sequences "
                          "(nukta forms etc. - those are canonical, not compatibility, "
                          "decompositions). NFKC additionally collapses compatibility "
                          "characters (ligatures like 'fi', full-width digits, superscripts) "
                          "that show up as OCR artifacts in the 'verified' subset's PDF-sourced "
                          "docs. This is lossy/irreversible on non-Gurmukhi content where such "
                          "distinctions matter - validated safe on this corpus, see README.")
    args = ap.parse_args()

    workers = default_workers(args.workers)
    set_tokenizer_threads(workers)

    try:
        from tokenizers import Tokenizer, decoders, pre_tokenizers, trainers
        from tokenizers.models import BPE
        from tokenizers.normalizers import NFC, NFKC
    except ImportError as e:
        raise ImportError("pip install tokenizers") from e

    shards = list_shards(args.input)
    if not shards:
        raise SystemExit(f"No .jsonl.gz shards found under {args.input}")
    print(f"[train_bpe] {len(shards)} shard file(s) found")
    print(f"[train_bpe] level={args.level} normalizer={args.normalizer} workers={workers}")

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    normalizer_cls = NFKC if args.normalizer == "nfkc" else NFC
    tokenizer.normalizer = normalizer_cls()

    if args.level == "byte":
        byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.pre_tokenizer = byte_level
        tokenizer.decoder = decoders.ByteLevel()
        initial_alphabet = byte_level.alphabet()
    else:
        meta = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always")
        tokenizer.pre_tokenizer = meta
        tokenizer.decoder = decoders.Metaspace(replacement="\u2581", prepend_scheme="always")
        initial_alphabet = build_alphabet(
            shards,
            sample_rate=args.sample_rate,
            max_chars=args.max_chars,
            seed=args.seed,
            workers=workers,
            fast_alphabet=not args.scan_alphabet,
        )

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
        initial_alphabet=initial_alphabet,
        show_progress=True,
    )

    print(f"[train_bpe] inputs: {args.input}")
    print(f"[train_bpe] vocab_size={args.vocab_size} sample_rate={args.sample_rate} "
          f"max_chars={args.max_chars}")

    t0 = time.time()
    tokenizer.train_from_iterator(
        iter_texts(
            shards,
            sample_rate=args.sample_rate,
            max_chars=args.max_chars,
            seed=args.seed,
            prefetch_workers=workers,
        ),
        trainer=trainer,
    )
    print(f"[train_bpe] training took {time.time() - t0:.1f}s")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tokenizer.save(args.out)
    print(f"[train_bpe] saved tokenizer to {args.out}")
    print(f"[train_bpe] final vocab size: {tokenizer.get_vocab_size()}")

    if args.also_save_legacy:
        model_dir = os.path.dirname(args.out) or "."
        tokenizer.model.save(model_dir)
        print(f"[train_bpe] also saved vocab.json + merges.txt in {model_dir}")

    _sanity_check(tokenizer, normalizer_name=args.normalizer)


def _sanity_check(tokenizer, normalizer_name="nfc"):
    """Encode a couple of Gurmukhi sentences so a bad run is obvious immediately."""
    import unicodedata
    samples = [
        "ਪੰਜਾਬੀ ਭਾਸ਼ਾ ਗੁਰਮੁਖੀ ਲਿਪੀ ਵਿੱਚ ਲਿਖੀ ਜਾਂਦੀ ਹੈ।",
        "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    ]
    norm_form = "NFKC" if normalizer_name == "nfkc" else "NFC"
    print("\n[train_bpe] sanity check:")
    for s in samples:
        enc = tokenizer.encode(s)
        n_words = len(s.split())
        print(f"  text     : {s}")
        print(f"  toks     : {enc.tokens}")
        print(f"  n        : {len(enc.tokens)} tokens for {len(s)} chars, {n_words} words")
        print(f"  fertility: {len(enc.tokens) / max(n_words, 1):.2f} tok/word, "
              f"{len(enc.tokens) / max(len(s), 1):.2f} tok/char")
        decoded = tokenizer.decode(enc.ids)
        expected = unicodedata.normalize(norm_form, s)
        ok = decoded.strip() == expected.strip()
        print(f"  round-trip ok ({norm_form}-normalized): {ok}")
        if not ok:
            print(f"  !! decoded : {decoded!r}")
            print(f"  !! expected: {expected!r}")
        print()


if __name__ == "__main__":
    main()
