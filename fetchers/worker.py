"""Pickle-safe worker entry points for parallel fetch."""
from typing import Any, Dict, List, Optional, Tuple

from fetchers.registry import get_fetcher_class


def normalize_batch(payload: Tuple[str, Dict[str, Any], List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """
    Normalize a batch of raw source records in a worker process.

    payload = (source_name, fetcher_kwargs, [raw, ...])
    Returns list of CorpusRecord dicts (filtered rows omitted).
    """
    source_name, fetcher_kwargs, raw_batch = payload
    fetcher_cls = get_fetcher_class(source_name)
    fetcher = fetcher_cls(**fetcher_kwargs)
    out: List[Dict[str, Any]] = []
    for raw in raw_batch:
        rec = fetcher.normalize(raw)
        if rec is not None:
            out.append(rec.to_json())
    return out
