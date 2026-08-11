"""Fast Internet Archive text URL resolution and download (no per-item get_item)."""
from __future__ import annotations

import gzip
from functools import lru_cache
from typing import Optional, Tuple
from urllib.parse import quote

import requests

USER_AGENT = "gurmukhi-corpus/1.0 (research; archive.org text fetch)"
DOWNLOAD_TIMEOUT = 120
METADATA_TIMEOUT = 30

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": USER_AGENT})


def text_url(identifier: str, filename: str, stream: bool = False) -> str:
    """Build a direct text URL (stream and download are equivalent for plain text)."""
    base = "stream" if stream else "download"
    return f"https://archive.org/{base}/{identifier}/{quote(filename)}"


@lru_cache(maxsize=4096)
def _metadata_files(identifier: str) -> tuple[str, ...]:
    resp = _SESSION.get(
        f"https://archive.org/metadata/{identifier}",
        timeout=METADATA_TIMEOUT,
    )
    resp.raise_for_status()
    files = resp.json().get("files", [])
    return tuple(f["name"] for f in files if isinstance(f, dict) and "name" in f)


def _pick_from_names(names: tuple[str, ...]) -> Optional[str]:
    djvu = sorted(n for n in names if n.endswith("_djvu.txt"))
    if djvu:
        return djvu[0]
    hocr = sorted(n for n in names if n.endswith("_hocr_searchtext.txt.gz"))
    return hocr[0] if hocr else None


def resolve_text_filename(identifier: str) -> Optional[str]:
    """
    Resolve the OCR text filename for an item.

    1. Fast path: ``{identifier}_djvu.txt`` (works for ~most items).
    2. Fallback: one lightweight metadata JSON call (e.g. ``Punjab Da Itihas_djvu.txt``).
    """
    guess = f"{identifier}_djvu.txt"
    head = _SESSION.head(
        text_url(identifier, guess),
        timeout=METADATA_TIMEOUT,
        allow_redirects=True,
    )
    if head.status_code == 200:
        return guess

    try:
        names = _metadata_files(identifier)
    except requests.RequestException:
        return None
    return _pick_from_names(names)


def download_text(identifier: str, filename: Optional[str] = None) -> Tuple[str, str]:
    """
    Download OCR plain text for an archive.org item.

    Returns (filename, text). Tries download URL first, then stream URL.
    """
    filename = filename or resolve_text_filename(identifier)
    if not filename:
        raise FileNotFoundError(f"No OCR text file for {identifier}")

    last_err: Optional[Exception] = None
    for stream in (False, True):
        url = text_url(identifier, filename, stream=stream)
        try:
            resp = _SESSION.get(url, timeout=DOWNLOAD_TIMEOUT)
            resp.raise_for_status()
            data = resp.content
            if filename.endswith(".gz"):
                data = gzip.decompress(data)
            return filename, data.decode("utf-8", errors="replace")
        except requests.RequestException as e:
            last_err = e
    raise last_err or RuntimeError(f"download failed for {identifier}")
