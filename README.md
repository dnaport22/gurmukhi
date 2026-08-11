# Gurmukhi Corpus Pipeline

Fetches text from multiple sources into one **uniform schema**, so building
a Gurmukhi BPE vocabulary later just means pointing the trainer at
`data/processed/**/*.jsonl.gz`, regardless of how many sources feed it.

## Layout

```
common/
  schema.py       # CorpusRecord - the one record shape every source outputs
  text_utils.py   # Gurmukhi-script detection, NFC normalization, cleaning
  dedup.py        # persistent hash-based dedup across runs/sources
  writer.py        # sharded gzip-jsonl writer
fetchers/
  base.py         # BaseFetcher interface - implement this per source
  sangraha.py     # ai4bharat/sangraha fetcher
  registry.py     # source name -> fetcher class
scripts/
  fetch.py         # CLI: fetch + clean + filter + dedup + write, any source
  corpus_stats.py  # sanity report over processed shards
  train_bpe.py     # starting point for the actual BPE training step
config/
  sources.yaml     # checklist of sources, current + planned
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Fetch Sangraha (Gurmukhi Punjabi)

```bash
# human-verified Gurmukhi split (pan_Guru) - start here, highest quality
python scripts/fetch.py --source sangraha --subset verified

# test the pipeline on a small sample first
python scripts/fetch.py --source sangraha --subset verified --max-docs 2000

# then the larger, noisier perplexity-filtered split
python scripts/fetch.py --source sangraha --subset unverified
```

### Faster parallel download (all Punjabi subsets)

```bash
pip install hf_transfer   # optional but recommended - much faster Hub downloads

# Download verified + unverified + synthetic in parallel, multicore filter
python scripts/fetch_all_punjabi.py --workers 8

# Fastest single-subset pull: bulk download + datasets.filter num_proc
python scripts/fetch.py --source sangraha --subset verified \
  --no-streaming --workers 8

# Streaming download with multicore normalize/filter
python scripts/fetch.py --source sangraha --subset verified --workers 8
```

Output lands at `data/processed/sangraha/<subset>/pan_Guru/*.jsonl.gz`, one JSON
object per line:

```json
{"id": "sangraha:verified:12345", "text": "...", "source": "sangraha",
 "subset": "verified", "lang": "pan_Guru", "script": "guru", "n_chars": 842,
 "gurmukhi_ratio": 0.97, "meta": {"source_type": "ocr"}}
```

**Why `gurmukhi_ratio` exists:** Sangraha's `pan` split is a *language*
label, not a *script* filter - it can include romanized or Shahmukhi text.
`fetch.py` measures the actual fraction of Unicode-Gurmukhi-block characters
per document and drops anything below `--min-gurmukhi-ratio` (default 0.5),
so what lands in `data/processed` is what you actually want for a Gurmukhi
vocabulary.

Dedup hashes persist at `data/processed/.dedup_hashes.txt` - run the
unverified split after verified and it will skip anything already kept.

## Check what you got

```bash
python scripts/corpus_stats.py data/processed/sangraha/verified/pan_Guru
```

Prints doc/char counts, the Gurmukhi-ratio distribution, and the top
characters seen - useful for catching encoding issues before training.

## Train a first-pass BPE tokenizer

```bash
python scripts/train_bpe.py \
  --input data/processed/sangraha/verified/pan_Guru \
  --input data/processed/sangraha/unverified/pan_Guru \
  --vocab-size 32000 \
  --workers 8 \
  --out tokenizer/gurmukhi_bpe.json
```

`--workers` enables multicore BPE training (Rust/rayon) and parallel shard
I/O. By default the built-in Gurmukhi alphabet is used (no extra corpus pass);
pass `--scan-alphabet` for an exact pre-scan at the cost of one full read.

## Adding a new source later

1. `fetchers/your_source.py` - implement `BaseFetcher.iter_raw()` (yield raw
   dicts from the source) and `.normalize()` (turn one raw dict into a
   `CorpusRecord`, or `None` to drop it).
2. Register it: add one line to `FETCHER_REGISTRY` in `fetchers/registry.py`.
3. `python scripts/fetch.py --source your_source ...` - no changes needed
   anywhere else, `corpus_stats.py` and `train_bpe.py` pick it up
   automatically since the output format is identical.

Good next candidates: `ai4bharat/IndicCorpV2` (`pa` split),
`HuggingFaceFW/fineweb-2` (`pan_Guru` split), Punjabi Wikipedia dumps.

## Notes / limitations

- Not tested against a live HF connection in this environment (sandbox
  network is restricted) - the code is written directly from Sangraha's
  documented `load_dataset(..., data_dir="<subset>/<lang_code>")` usage and
  its published `verified`/`unverified`/`synthetic` schemas, but run the
  `--max-docs 100` smoke test first in your own environment before a full pull.
- On the Hub, verified/unverified use the `pan` directory but output is tagged
  and stored as `pan_Guru`. Synthetic uses `synthetic/pan_Guru` directly.
  `pan_Latn` is not fetched.
- Dedup is exact-hash only (post-cleaning). For near-duplicate removal at
  scale, plug a MinHash/LSH step between `fetcher.run()` and the writer in
  `fetch.py`.
