"""
Fetcher for ai4bharat/sangraha (https://huggingface.co/datasets/ai4bharat/sangraha).

Sangraha is split into three top-level subsets, each holding one HF "split"
per language:

    verified/pan    - human-verified scraped web text, OCR'd PDFs, transcripts
                       (fields: doc_id, type, text)
    unverified/pan  - perplexity-filtered web text from existing corpora
                       (fields: doc_id, text)
    synthetic/pan_Guru - Wikimedia MT'd Punjabi in Gurmukhi script (NOT synthetic/pan)

We stream (no full-subset download) and filter with `data_dir="<subset>/pan"`
so only the Punjabi shard is pulled, per HF's documented usage:

    load_dataset("ai4bharat/sangraha", data_dir="verified/pan")

Note: Sangraha's "pan" label is the language, not the script - a small
fraction of rows can be romanized or otherwise not in Gurmukhi. We still
filter every document by actual Gurmukhi-Unicode-block content in
`normalize()` rather than trusting the label, since our goal is a
Gurmukhi-script vocabulary.
"""
from typing import Any, Dict, Iterator, Optional

from common.schema import CorpusRecord
from common.text_utils import (
    basic_clean,
    gurmukhi_char_ratio,
    is_gurmukhi_document,
    looks_like_boilerplate,
)
from fetchers.base import BaseFetcher
from fetchers.sangraha_paths import (
    DEFAULT_PUNJABI_SUBSETS,
    GURMUKHI_LANG,
    SANGRAHA_HF_ID,
    VALID_SUBSETS,
    normalize_lang,
    punjabi_data_dir_exists,
    resolve_data_dir,
)

# Re-export for scripts that import from here.
__all__ = ["SangrahaFetcher", "VALID_SUBSETS", "DEFAULT_PUNJABI_SUBSETS", "GURMUKHI_LANG"]


class SangrahaFetcher(BaseFetcher):
    name = "sangraha"

    def __init__(
        self,
        lang: str = GURMUKHI_LANG,
        subset: str = "verified",
        streaming: bool = True,
        min_gurmukhi_ratio: float = 0.5,
        min_chars: int = 20,
        max_docs: Optional[int] = None,
        num_proc: int = 1,
        **kwargs,
    ):
        super().__init__(lang=lang, subset=subset, **kwargs)
        if subset not in VALID_SUBSETS:
            raise ValueError(f"subset must be one of {VALID_SUBSETS}, got {subset!r}")
        self.lang = normalize_lang(lang)
        self.streaming = streaming
        self.min_gurmukhi_ratio = min_gurmukhi_ratio
        self.min_chars = min_chars
        self.max_docs = max_docs
        self.num_proc = max(1, num_proc)
        self.data_dir = resolve_data_dir(self.subset, self.lang)

    def _load_dataset(self, streaming: Optional[bool] = None):
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise ImportError(
                "The 'datasets' package is required. Install with: "
                "pip install datasets huggingface_hub"
            ) from e

        stream = self.streaming if streaming is None else streaming
        exists, data_dir = punjabi_data_dir_exists(self.subset, self.lang)
        if not exists:
            raise RuntimeError(
                f"Sangraha split '{data_dir}' does not exist on Hugging Face. "
                f"Check https://huggingface.co/datasets/ai4bharat/sangraha"
            )

        try:
            return load_dataset(
                SANGRAHA_HF_ID,
                data_dir=data_dir,
                streaming=stream,
                split="train" if not stream else None,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load ai4bharat/sangraha data_dir='{data_dir}'. "
                f"Original error: {e}"
            ) from e

    def iter_raw(self) -> Iterator[Dict[str, Any]]:
        ds = self._load_dataset()
        # data_dir loads a single split; IterableDatasetDict uses "train".
        n = 0
        train = ds["train"] if hasattr(ds, "keys") else ds
        for row in train:
            yield row
            n += 1
            if self.max_docs is not None and n >= self.max_docs:
                break

    def normalize(self, raw: Dict[str, Any]) -> Optional[CorpusRecord]:
        text = raw.get("text")
        if not text:
            return None

        text = basic_clean(text)
        if looks_like_boilerplate(text, min_chars=self.min_chars):
            return None

        ratio = gurmukhi_char_ratio(text)
        if ratio < self.min_gurmukhi_ratio:
            return None

        doc_id = raw.get("doc_id") or raw.get("id")
        if doc_id is None:
            return None

        meta = {}
        if "type" in raw:  # only present in the 'verified' subset
            meta["source_type"] = raw["type"]

        return CorpusRecord(
            id=f"{self.name}:{self.subset}:{doc_id}",
            text=text,
            source=self.name,
            subset=self.subset,
            lang=self.lang,
            script="guru",
            n_chars=len(text),
            gurmukhi_ratio=round(ratio, 4),
            meta=meta,
        )

    def run(self):
        if not self.streaming and self.num_proc > 1:
            yield from self._run_bulk_parallel()
            return
        yield from super().run()

    def _run_bulk_parallel(self):
        """Download full split once, then filter with datasets num_proc."""
        ds = self._load_dataset(streaming=False)
        train = ds["train"] if hasattr(ds, "keys") else ds
        min_ratio = self.min_gurmukhi_ratio
        min_chars = self.min_chars

        def _keep(row):
            text = row.get("text")
            if not text:
                return False
            text = basic_clean(text)
            if looks_like_boilerplate(text, min_chars=min_chars):
                return False
            return gurmukhi_char_ratio(text) >= min_ratio

        train = train.filter(_keep, num_proc=self.num_proc, desc="gurmukhi filter")

        n = 0
        for row in train:
            rec = self.normalize(row)
            if rec is not None:
                yield rec
            n += 1
            if self.max_docs is not None and n >= self.max_docs:
                break
