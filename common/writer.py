"""
Sharded, gzip-compressed JSONL writer.

All fetchers write to the same format regardless of source, so the BPE
training step just needs to glob `data/processed/**/*.jsonl.gz`.
"""
import gzip
import json
import os


class ShardedJsonlWriter:
    def __init__(self, out_dir: str, prefix: str, shard_size: int = 50_000):
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_size = shard_size
        os.makedirs(out_dir, exist_ok=True)
        self.shard_idx = 0
        self.count_in_shard = 0
        self.total_written = 0
        self._fh = None
        self._opened = False

    def _shard_path(self) -> str:
        return os.path.join(self.out_dir, f"{self.prefix}-{self.shard_idx:05d}.jsonl.gz")

    def _open_new_shard(self):
        if self._fh:
            self._fh.close()
        self._fh = gzip.open(self._shard_path(), "wt", encoding="utf-8")
        self._opened = True
        self.count_in_shard = 0

    def write(self, record: dict):
        if not self._opened:
            self._open_new_shard()
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.count_in_shard += 1
        self.total_written += 1
        if self.count_in_shard >= self.shard_size:
            self.shard_idx += 1
            self._open_new_shard()

    def close(self):
        if self._fh:
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
