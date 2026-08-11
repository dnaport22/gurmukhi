"""
Central registry of available fetchers.

To add a new source later (IndicCorpV2, FineWeb-2, Wikipedia dumps, OSCAR,
your own scraped data, ...):
  1. Create fetchers/<name>.py with a class implementing BaseFetcher.
  2. Add one line here: "<name>": YourFetcherClass.
  3. It's immediately usable via `python scripts/fetch.py --source <name>`.
"""
from typing import Dict, Type

from fetchers.archive_panjabi import ArchivePanjabiFetcher
from fetchers.base import BaseFetcher
from fetchers.sangraha import SangrahaFetcher

FETCHER_REGISTRY: Dict[str, Type[BaseFetcher]] = {
    "archive_panjabi": ArchivePanjabiFetcher,
    "sangraha": SangrahaFetcher,
}


def get_fetcher_class(source: str) -> Type[BaseFetcher]:
    try:
        return FETCHER_REGISTRY[source]
    except KeyError as e:
        available = ", ".join(sorted(FETCHER_REGISTRY))
        raise ValueError(f"Unknown source '{source}'. Available: {available}") from e
