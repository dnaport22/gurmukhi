#!/usr/bin/env python3
"""
Generate text from a checkpoint saved by scripts/train.py.

Usage:
    python scripts/generate.py \
        --checkpoint checkpoints/gurmukhi_micro_v1/latest.pt \
        --tokenizer tokenizer/poc/gurmukhi_bpe_300m_v32k.json \
        --prompt "ਪੰਜਾਬੀ ਭਾਸ਼ਾ" \
        --max-new-tokens 100
"""
import argparse
import os
import sys

# Same fix as every other script here: insert the project root (parent of
# scripts/) onto sys.path so `from common.xxx import yyy` works no matter
# what directory you invoke this from. This is what was missing before -
# `python scripts/generate.py` run from elsewhere (or without this line)
# can't see the `common` package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="Path to a .pt file saved by scripts/train.py")
    ap.add_argument("--tokenizer", required=True, help="Path to the tokenizer.json used for training")
    ap.add_argument("--prompt", default="", help="Text prompt; empty string starts from BOS/nothing")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    try:
        import torch
    except ImportError as e:
        raise ImportError("pip install torch") from e
    try:
        from tokenizers import Tokenizer
    except ImportError as e:
        raise ImportError("pip install tokenizers") from e

    from common.model import GPT, GPTConfig

    if args.seed is not None:
        torch.manual_seed(args.seed)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    print(f"[generate] device={device}")

    if not os.path.exists(args.checkpoint):
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)

    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    step = ckpt.get("step", "?")
    n_params = model.num_params()
    print(f"[generate] loaded checkpoint from step {step}, {n_params/1e6:.1f}M params "
          f"(non-embedding), seq_len={config.seq_len}")

    tok = Tokenizer.from_file(args.tokenizer)

    if args.prompt:
        ids = tok.encode(args.prompt).ids
        if len(ids) >= config.seq_len:
            print(f"[generate] warning: prompt ({len(ids)} tokens) >= model seq_len "
                  f"({config.seq_len}), truncating to the last {config.seq_len - 1} tokens")
            ids = ids[-(config.seq_len - 1):]
    else:
        # no prompt: seed with a single token so generate() has something to extend.
        # Uses <s> if present in the vocab, else falls back to token id 0.
        bos_id = tok.token_to_id("<s>")
        ids = [bos_id if bos_id is not None else 0]

    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    for i in range(args.num_samples):
        with torch.no_grad():
            out = model.generate(x, max_new_tokens=args.max_new_tokens,
                                  temperature=args.temperature, top_k=args.top_k)
        out_ids = out[0].tolist()
        text = tok.decode(out_ids)
        print(f"\n--- sample {i + 1}/{args.num_samples} ---")
        print(text)


if __name__ == "__main__":
    main()