#!/usr/bin/env python3
"""
Training loop for the GPT model in common/model.py, over the .bin files
produced by scripts/tokenize_corpus.py.

ALWAYS smoke test before a real run:
    python scripts/train.py \
        --data-dir data/tokenized/poc \
        --n-layer 2 --n-head 2 --n-embd 64 --seq-len 128 --batch-size 4 \
        --max-steps 20 --eval-interval 10 --log-interval 1

If loss doesn't trend down over those 20 steps on a small model, something
is wrong with the data or the config - fix that before spending real
compute. This script was written and reviewed carefully but NOT
execution-tested in this environment (no torch/GPU available here) -
run the smoke test above yourself before a full run.

Usage (real run, adjust sizes to your GPU):
    python scripts/train.py \
        --data-dir data/tokenized/v1 \
        --n-layer 8 --n-head 8 --n-embd 512 --seq-len 2048 \
        --batch-size 32 --grad-accum-steps 4 \
        --max-steps 20000 --warmup-steps 500 \
        --out-dir checkpoints/gurmukhi_gpt_v1
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    """Linear warmup, then cosine decay to min_lr."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, (max_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="Output dir from tokenize_corpus.py")
    ap.add_argument("--out-dir", default="checkpoints/run1")

    # model
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-embd", type=int, default=384)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.0)

    # optimization
    ap.add_argument("--batch-size", type=int, default=32, help="Per-step micro-batch size")
    ap.add_argument("--grad-accum-steps", type=int, default=1,
                     help="Effective batch size = batch_size * grad_accum_steps")
    ap.add_argument("--max-lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)

    # logging / eval / checkpointing
    ap.add_argument("--log-interval", type=int, default=20)
    ap.add_argument("--eval-interval", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--ckpt-interval", type=int, default=1000)
    ap.add_argument("--resume", action="store_true", help="Resume from --out-dir/latest.pt if present")

    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    try:
        import numpy as np
        import torch
    except ImportError as e:
        raise ImportError("pip install torch numpy") from e

    from common.model import GPT, GPTConfig
    from common.packed_dataset import PackedTokenDataset, load_meta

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
    print(f"[train] device={device}")


    meta = load_meta(args.data_dir)
    vocab_size = meta["vocab_size"]
    train_ds = PackedTokenDataset(os.path.join(args.data_dir, "train.bin"),
                                   seq_len=args.seq_len, dtype=meta["dtype"])
    val_path = os.path.join(args.data_dir, "val.bin")
    val_ds = None
    if os.path.exists(val_path) and "val" in meta["splits"]:
        val_ds = PackedTokenDataset(val_path, seq_len=args.seq_len, dtype=meta["dtype"])
    print(f"[train] vocab_size={vocab_size} train_examples={len(train_ds):,} "
          f"val_examples={len(val_ds) if val_ds else 0:,}")

    config = GPTConfig(vocab_size=vocab_size, seq_len=args.seq_len, n_layer=args.n_layer,
                        n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
    model = GPT(config).to(device)
    n_params = model.num_params()
    print(f"[train] model params (non-embedding): {n_params:,} ({n_params/1e6:.1f}M)")

    # standard practice: no weight decay on biases, LayerNorm, or embeddings
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.dim() < 2 else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.max_lr, betas=(0.9, 0.95),
    )

    use_amp = device in ["cuda", "mps"]
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    # Use modern PyTorch API and ONLY enable the scaler for CUDA hardware
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and amp_dtype == torch.float16))

    os.makedirs(args.out_dir, exist_ok=True)
    start_step = 0
    ckpt_path = os.path.join(args.out_dir, "latest.pt")
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        print(f"[train] resumed from {ckpt_path} at step {start_step}")

    def get_batch(ds, batch_size, rng):
        idxs = rng.integers(0, len(ds), size=batch_size)
        xs, ys = zip(*[ds[i] for i in idxs])
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        return x, y

    rng = np.random.default_rng(args.seed)

    @torch.no_grad()
    def evaluate():
        if val_ds is None or len(val_ds) == 0:
            return None
        model.eval()
        losses = []
        for _ in range(min(args.eval_batches, max(1, len(val_ds) // args.batch_size))):
            x, y = get_batch(val_ds, args.batch_size, rng)
            with torch.autocast(device_type=device if device != "mps" else "cpu",
                                 dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses) if losses else None

    print(f"[train] starting at step {start_step}, target {args.max_steps} steps")
    t0 = time.time()
    tokens_per_step = args.batch_size * args.grad_accum_steps * args.seq_len
    model.train()

    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.max_lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum_steps):
            x, y = get_batch(train_ds, args.batch_size, rng)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
                loss = loss / args.grad_accum_steps
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum_loss += loss.item()

        if args.grad_clip > 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if step % args.log_interval == 0:
            elapsed = time.time() - t0
            toks_per_sec = tokens_per_step * (step - start_step + 1) / max(elapsed, 1e-6)
            print(f"[train] step {step:6d} | loss {accum_loss:.4f} | lr {lr:.2e} | "
                  f"{toks_per_sec:,.0f} tok/s")

        if val_ds is not None and step > 0 and step % args.eval_interval == 0:
            val_loss = evaluate()
            print(f"[train] step {step:6d} | val_loss {val_loss:.4f}")

        if step > 0 and step % args.ckpt_interval == 0:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "step": step, "config": config.__dict__},
                       ckpt_path)
            print(f"[train] checkpoint saved at step {step} -> {ckpt_path}")

    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": args.max_steps - 1, "config": config.__dict__},
               ckpt_path)
    print(f"[train] final checkpoint saved -> {ckpt_path}")


if __name__ == "__main__":
    main()