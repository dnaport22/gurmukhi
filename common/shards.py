"""
Shared shard-listing utility.

Round-robin interleaves .jsonl.gz shards across multiple --input
directories, rather than concatenating them. This matters whenever a
consumer uses --max-chars/--max-docs to bound a run: concatenating would
mean a cutoff smaller than the first source's total size silently never
reaches later sources at all (bit us once in train_bpe.py - see project
history). Every script that streams from --input dirs should use this.
"""
import glob
import os
from itertools import zip_longest
from typing import List


def list_shards(input_dirs: List[str]) -> List[str]:
    per_dir = []
    for d in input_dirs:
        shards = sorted(glob.glob(os.path.join(d, "**", "*.jsonl.gz"), recursive=True))
        if not shards:
            print(f"[shards] warning: no shards found under {d}")
        per_dir.append(shards)

    interleaved = []
    for group in zip_longest(*per_dir):
        for shard in group:
            if shard is not None:
                interleaved.append(shard)
    return interleaved
