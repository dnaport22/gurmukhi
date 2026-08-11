"""
Every data source (Sangraha today; IndicCorp, FineWeb-2, Wikipedia,
OSCAR, ... tomorrow) implements this interface. As long as `iter_raw`
and `normalize` are implemented, `scripts/fetch.py` can drive it without
knowing anything source-specific.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, Optional

from common.schema import CorpusRecord


class BaseFetcher(ABC):
    name: str = "base"

    def __init__(self, lang: str = "pan", subset: str = "default", **kwargs):
        self.lang = lang
        self.subset = subset
        self.kwargs = kwargs

    @abstractmethod
    def iter_raw(self) -> Iterator[Dict[str, Any]]:
        """Yield raw records straight from the source (no cleaning required)."""
        raise NotImplementedError

    @abstractmethod
    def normalize(self, raw: Dict[str, Any]) -> Optional[CorpusRecord]:
        """Convert one raw record into a CorpusRecord, or return None to drop it."""
        raise NotImplementedError

    def run(self) -> Iterator[CorpusRecord]:
        for raw in self.iter_raw():
            rec = self.normalize(raw)
            if rec is not None:
                yield rec
