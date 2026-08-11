"""
Reads the flat .bin files produced by scripts/tokenize_corpus.py and serves
fixed-length chunks on demand, via memmap - no upfront chunking, no full
file load into RAM, no CPU-side decode per batch.

This is the "chunk into uniform sequence length" step from Milestone 3 -
done here, virtually, at load time, rather than by writing a redundant
pre-sliced copy of the data to disk. Changing --seq-len later needs zero
re-tokenization: just point this at the same .bin file.
"""
import json
import os

import numpy as np


class PackedTokenDataset:
    """
    Minimal, framework-light dataset over a flat token .bin file.
    Works as-is with torch.utils.data.DataLoader (implements __len__/__getitem__),
    without requiring torch to be installed just to use this class.
    """

    def __init__(self, bin_path: str, seq_len: int, dtype: str = "uint16"):
        self.seq_len = seq_len
        np_dtype = np.uint16 if dtype == "uint16" else np.int32
        self.data = np.memmap(bin_path, dtype=np_dtype, mode="r")
        # -1: need seq_len+1 tokens per example (inputs + shifted-by-one labels)
        self.n_examples = max(0, (len(self.data) - 1) // seq_len)

    def __len__(self):
        return self.n_examples

    def __getitem__(self, idx: int):
        start = idx * self.seq_len
        chunk = self.data[start: start + self.seq_len + 1]
        x = chunk[:-1].astype(np.int64)   # input ids
        y = chunk[1:].astype(np.int64)    # next-token labels
        return x, y

    def to_torch_dataset(self):
        """Optional: wrap as a torch.utils.data.Dataset, only imports torch here."""
        import torch
        from torch.utils.data import Dataset

        outer = self

        class _Torch(Dataset):
            def __len__(self):
                return len(outer)

            def __getitem__(self, idx):
                x, y = outer[idx]
                return torch.from_numpy(x), torch.from_numpy(y)

        return _Torch()


def load_meta(out_dir: str) -> dict:
    with open(os.path.join(out_dir, "meta.json")) as f:
        return json.load(f)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Smoke-test a tokenized split")
    ap.add_argument("--dir", required=True, help="Output dir from tokenize_corpus.py")
    ap.add_argument("--split", default="train")
    ap.add_argument("--seq-len", type=int, default=2048)
    args = ap.parse_args()

    meta = load_meta(args.dir)
    bin_path = os.path.join(args.dir, f"{args.split}.bin")
    ds = PackedTokenDataset(bin_path, seq_len=args.seq_len, dtype=meta["dtype"])
    print(f"split={args.split} tokens={meta['splits'][args.split]['n_tokens']:,} "
          f"docs={meta['splits'][args.split]['n_docs']:,} "
          f"seq_len={args.seq_len} -> {len(ds):,} examples")
    x, y = ds[0]
    print(f"example 0: x.shape={x.shape} y.shape={y.shape} x[:10]={x[:10].tolist()}")
