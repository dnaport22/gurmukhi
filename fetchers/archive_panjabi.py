"""
Internet Archive Panjabi books collection (text/OCR only).

Collection: https://archive.org/details/booksbylanguage_panjabi

Fast path: list identifiers via the search API, then download OCR text directly:
  https://archive.org/download/{id}/{id}_djvu.txt
  https://archive.org/stream/{id}/{filename}

Falls back to a single metadata JSON call when the filename != identifier
(e.g. punjab-da-itihas -> Punjab Da Itihas_djvu.txt). No per-item get_item().
"""
import time
from typing import Any, Dict, Iterator, Optional

import requests

from common.schema import CorpusRecord
from common.text_utils import basic_clean, gurmukhi_char_ratio, looks_like_boilerplate
from fetchers.archive_urls import download_text, text_url
from fetchers.base import BaseFetcher
from fetchers.sangraha_paths import GURMUKHI_LANG, normalize_lang

COLLECTION = "booksbylanguage_panjabi"
SEARCH_URL = "https://archive.org/advancedsearch.php"
USER_AGENT = "gurmukhi-corpus/1.0 (research; archive.org text fetch)"
SEARCH_PAGE_SIZE = 500


def _search_items(query: str) -> Iterator[Dict[str, Any]]:
    """Paginate the IA advanced search API (identifiers + titles only)."""
    page = 1
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    while True:
        resp = session.get(
            SEARCH_URL,
            params={
                "q": query,
                "fl": "identifier,title,mediatype",
                "rows": SEARCH_PAGE_SIZE,
                "page": page,
                "output": "json",
            },
            timeout=60,
        )
        resp.raise_for_status()
        docs = resp.json().get("response", {}).get("docs", [])
        if not docs:
            break
        yield from docs
        if len(docs) < SEARCH_PAGE_SIZE:
            break
        page += 1


def search_collection_size(query: str) -> int:
    """Return numFound for an IA search query (one lightweight API call)."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    resp = session.get(
        SEARCH_URL,
        params={"q": query, "rows": 0, "output": "json"},
        timeout=60,
    )
    resp.raise_for_status()
    return int(resp.json().get("response", {}).get("numFound", 0))


class ArchivePanjabiFetcher(BaseFetcher):
    name = "archive_panjabi"

    def __init__(
        self,
        lang: str = GURMUKHI_LANG,
        subset: str = "books",
        min_gurmukhi_ratio: float = 0.5,
        min_chars: int = 20,
        max_docs: Optional[int] = None,
        log_every: int = 50,
        **kwargs,
    ):
        super().__init__(lang=lang, subset=subset, **kwargs)
        self.lang = normalize_lang(lang)
        self.min_gurmukhi_ratio = min_gurmukhi_ratio
        self.min_chars = min_chars
        self.max_docs = max_docs
        self.log_every = log_every

    def _search_query(self) -> str:
        return f"collection:{COLLECTION} AND mediatype:texts"

    def iter_raw(self) -> Iterator[Dict[str, Any]]:
        query = self._search_query()
        total = search_collection_size(query)
        print(f"[archive_panjabi] searching: {query}")
        print(f"[archive_panjabi] ~{total:,} items in collection (download phase follows listing)")

        n_queued = 0
        t0 = time.time()

        for hit in _search_items(query):
            identifier = hit.get("identifier")
            if not identifier:
                continue

            n_queued += 1
            yield {
                "doc_id": identifier,
                "title": hit.get("title", ""),
                "mediatype": hit.get("mediatype", ""),
                "ia_url": f"https://archive.org/details/{identifier}",
            }

            if n_queued % self.log_every == 0:
                elapsed = time.time() - t0
                rate = n_queued / elapsed if elapsed > 0 else 0
                print(f"[archive_panjabi] queued {n_queued} identifiers ({rate:.0f}/s)")

            if self.max_docs is not None and n_queued >= self.max_docs:
                break

        print(f"[archive_panjabi] listing done: {n_queued} identifiers queued")

    def normalize(self, raw: Dict[str, Any]) -> Optional[CorpusRecord]:
        identifier = raw["doc_id"]

        try:
            text_file, text = download_text(identifier)
        except (requests.RequestException, FileNotFoundError) as e:
            print(f"[archive_panjabi] skip {identifier}: {e}")
            return None

        text = basic_clean(text)
        if looks_like_boilerplate(text, min_chars=self.min_chars):
            return None

        ratio = gurmukhi_char_ratio(text)
        if ratio < self.min_gurmukhi_ratio:
            return None

        return CorpusRecord(
            id=f"{self.name}:{self.subset}:{identifier}",
            text=text,
            source=self.name,
            subset=self.subset,
            lang=self.lang,
            script="guru",
            n_chars=len(text),
            gurmukhi_ratio=round(ratio, 4),
            meta={
                "title": raw.get("title", ""),
                "text_file": text_file,
                "text_url": text_url(identifier, text_file),
                "ia_url": raw.get("ia_url", ""),
                "mediatype": raw.get("mediatype", ""),
            },
        )
