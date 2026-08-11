"""
Simple persistent exact-dedup based on a normalized-text hash.

Not a MinHash/near-dedup system (Sangraha's "verified" split is already
fairly clean) - this just prevents the same document being written twice,
including across separate runs/sources, via a hash file on disk.

For corpora that grow past a few tens of millions of docs, swap the `set()`
below for a disk-backed structure (e.g. SQLite table on `text_hash`, or a
bloom filter) - the interface (`seen`, `add`, `close`) would stay the same.
"""
import hashlib
import os
from contextlib import contextmanager
from typing import Optional

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore


def _hash_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class DedupStore:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self._seen = set()
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    h = line.strip()
                    if h:
                        self._seen.add(h)
        self._fh = open(path, "a", encoding="utf-8") if path else None
        self._lock_fh = open(path, "a", encoding="utf-8") if path else None

    @contextmanager
    def _locked(self):
        if self._lock_fh is None or fcntl is None:
            yield
            return
        fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)

    def is_dup(self, text: str) -> bool:
        return _hash_text(text) in self._seen

    def add(self, text: str) -> str:
        h = _hash_text(text)
        self._seen.add(h)
        if self._fh:
            self._fh.write(h + "\n")
        return h

    def add_if_new(self, text: str) -> bool:
        """Returns True if text was new (and records it), False if a duplicate."""
        h = _hash_text(text)
        with self._locked():
            if h in self._seen:
                return False
            # Re-read tail in case another process appended while we waited.
            if self.path and os.path.exists(self.path):
                with open(self.path, "r", encoding="utf-8") as f:
                    for line in f:
                        line_h = line.strip()
                        if line_h:
                            self._seen.add(line_h)
                if h in self._seen:
                    return False
            self._seen.add(h)
            if self._fh:
                self._fh.write(h + "\n")
                self._fh.flush()
        return True

    def __len__(self):
        return len(self._seen)

    def close(self):
        if self._fh:
            self._fh.close()
        if self._lock_fh and self._lock_fh is not self._fh:
            self._lock_fh.close()
