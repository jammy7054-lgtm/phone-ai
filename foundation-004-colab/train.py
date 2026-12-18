#!/usr/bin/env python3
"""Language Foundation 004 — Colab PyTorch training.

Decoder-only Transformer trained from random weights (no pretrained weights,
no AI API). Default config is ~100M parameters. FP16 mixed precision +
gradient accumulation on CUDA (Tesla T4 on Colab free tier), optional
gradient checkpointing, AdamW, warmup+cosine LR, train/val split,
byte-level BPE tokenizer learned from data/*.txt, periodic checkpoints
(model + optimizer + step + config) with automatic resume.

Examples (Colab):
  python train.py --steps 2000
  python train.py --steps 2000 --batch-size 8 --accum 4 --grad-checkpointing
Tiny CPU smoke test:
  python train.py --steps 5 --vocab-size 512 --d-model 64 --layers 2 \
      --heads 4 --context 64 --batch-size 2 --accum 2
"""
import argparse, json, math, os, random, re, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------- BPE tokenizer -----------------------------
# Byte-level BPE learned from the training text (subword tokens).
# Base vocab = 256 bytes; merges are learned by pair frequency over
# pre-tokenized words/whitespace chunks. Saved as tokenizer.json.
PRETOK = re.compile(r"\S+|\s+")

class BPETokenizer:
    def __init__(self, merges=None):
        self.merges = merges or []          # list of [a, b] token-id pairs, in rank order
        self.rank = {tuple(m): i for i, m in enumerate(self.merges)}
        # token id -> bytes; ids 0..255 are single bytes, merge i -> id 256+i
        self.id2bytes = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.id2bytes.append(self.id2bytes[a] + self.id2bytes[b])

    @property
    def vocab_size(self):
        return 256 + len(self.merges)

    @classmethod
    def train(cls, text, vocab_size, max_chars=2_000_000):
        text = text[:max_chars]
        word_freq = Counter(PRETOK.findall(text))
        # each word type as list of byte ids
        words = {w: list(w.encode("utf-8")) for w in word_freq}
        merges = []
        while 256 + len(merges) < vocab_size:
            pair_counts = Counter()
            for w, ids in words.items():
                f = word_freq[w]
                for a, b in zip(ids, ids[1:]):
                    pair_counts[(a, b)] += f
            if not pair_counts:
                break
            (a, b), count = pair_counts.most_common(1)[0]
            if count < 2:
                break
            new_id = 256 + len(merges)
            merges.append([a, b])
            for w, ids in words.items():
                if len(ids) < 2:
                    continue
                out, i = [], 0
                while i < len(ids):
                    if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                        out.append(new_id); i += 2
                    else:
                        out.append(ids[i]); i += 1
                words[w] = out
        return cls(merges)

    def encode(self, text):
        ids = []
        for chunk in PRETOK.findall(text):
            seq = list(chunk.encode("utf-8"))
            while len(seq) > 1:
                pairs = [(self.rank.get((seq[i], seq[i + 1]), 10**9), i)
                         for i in range(len(seq) - 1)]
                best_rank, best_i = min(pairs)
                if best_rank == 10**9:
                    break
                a, b = seq[best_i], seq[best_i + 1]
                new_id = 256 + best_rank
                out, i = [], 0
                while i < len(seq):
                    if i < len(seq) - 1 and seq[i] == a and seq[i + 1] == b:
                        out.append(new_id); i += 2
                    else:
                        out.append(seq[i]); i += 1
                seq = out
            ids.extend(seq)
        return ids

    def decode(self, ids):
        return b"".join(self.id2bytes[i] for i in ids if 0 <= i < len(self.id2bytes)).decode("utf-8", "replace")

    def save(self, path):
        Path(path).write_text(json.dumps({"type": "byte-bpe", "merges": self.merges}))

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text())["merges"])

# ----------------------------- Model -----------------------------
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg["d_model"], cfg["heads"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, cfg["ffn"]), nn.GELU(),
                                 nn.Linear(cfg["ffn"], d))
        self.drop = nn.Dropout(cfg.get("dropout", 0.0))

    def forward(self, x, mask):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x),
                         attn_mask=mask, need_weights=False)
        x = x + self.drop(a)
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x

class TransformerLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg["d_model"]
        self.tok_emb = nn.Embedding(cfg["vocab_size"], d)
        self.pos_emb = nn.Embedding(cfg["context"], d)
        self.drop = nn.Dropout(cfg.get("dropout", 0.0))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg["layers"]))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg["vocab_size"], bias=False)
        self.head.weight = self.tok_emb.weight  # tied embeddings
        self.grad_checkpointing = False
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
        mask = torch.triu(torch.full((T, T), float("-inf"), device=idx.device), 1)
        for blk in self.blocks:
            if self.grad_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, mask, use_reentrant=False)
            else:
                x = blk(x, mask)
        logits = self.head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new=80, temperature=0.8):
        self.eval()
        for _ in range(max_new):
            logits, _ = self(idx[:, -self.cfg["context"]:])
            probs = F.softmax(logits[:, -1] / max(temperature, 1e-6), dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        self.train()
        return idx

def param_count(model):
    return sum(p.numel() for p in model.parameters())

# ----------------------------- Training -----------------------------
def get_batch(data, batch, ctx, device):
    ix = torch.randint(len(data) - ctx - 1, (batch,))
    x = torch.stack([data[i:i + ctx] for i in ix])
    y = torch.stack([data[i + 1:i + ctx + 1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def eval_loss(model, data, batch, ctx, device, iters=20):
    model.eval(); losses = []
    for _ in range(iters):
        x, y = get_batch(data, batch, ctx, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)

def save_checkpoint(path, model, opt, step, cfg, tok_path, scaler=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "step": step, "config": cfg, "tokenizer": str(tok_path),
                "scaler": scaler.state_dict() if scaler else None}, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000, help="optimizer steps this run")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation micro-steps")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--ffn", type=int, default=0, help="0 = 4*d_model")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--data-dir", default=str(Path(__file__).parent / "data"))
    ap.add_argument("--checkpoint-dir", default="")
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true", help="resume latest.pt if present (default behaviour)")
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoint, start from random weights")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else " — CPU (no GPU)"))

    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (
        Path("/content/drive/MyDrive/foundation-004-checkpoints")
        if Path("/content/drive/MyDrive").exists() else Path("checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest = ckpt_dir / "latest.pt"
    tok_path = ckpt_dir / "tokenizer.json"

    # Data
    files = sorted(Path(args.data_dir).glob("*.txt"))
    if not files: raise SystemExit(f"No .txt files in {args.data_dir}")
    text = "\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files)
    print(f"data: {len(files)} files, {len(text):,} chars")

    # Tokenizer (load saved, else train + save)
    if tok_path.exists() and not args.fresh:
        tok = BPETokenizer.load(tok_path); print(f"tokenizer loaded: vocab={tok.vocab_size}")
    else:
        t0 = time.time(); tok = BPETokenizer.train(text, args.vocab_size)
        tok.save(tok_path)
        print(f"tokenizer trained in {time.time()-t0:.1f}s: vocab={tok.vocab_size} -> {tok_path}")
    ids = tok.encode(text)
    assert tok.decode(ids[:2000]) == text[:len(tok.decode(ids[:2000]))], "tokenizer round-trip failed"
    print(f"tokens: {len(ids):,}  (chars/token {len(text)/max(len(ids),1):.2f})")
    data = torch.tensor(ids, dtype=torch.long)
    n_val = max(args.context + 2, int(len(data) * 0.1))
    train_data, val_data = data[:-n_val], data[-n_val:]

    cfg = {"vocab_size": tok.vocab_size, "d_model": args.d_model, "layers": args.layers,
           "heads": args.heads, "context": args.context,
           "ffn": args.ffn or 4 * args.d_model, "dropout": args.dropout}
    model = TransformerLM(cfg).to(device)
    model.grad_checkpointing = args.grad_checkpointing
    print(f"config={cfg}\nparameters: {param_count(model):,} ({param_count(model)/1e6:.1f}M)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.1, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_step = 0
    if latest.exists() and not args.fresh:
        ck = torch.load(latest, map_location=device, weights_only=False)
        if ck["config"] != cfg:
            print(f"WARNING checkpoint config {ck['config']} != current {cfg}; starting fresh")
        else:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
            if ck.get("scaler") and device.type == "cuda": scaler.load_state_dict(ck["scaler"])
            start_step = ck["step"]
            print(f"resumed from {latest} at step {start_step}")

    total = start_step + args.steps
    def lr_at(step):
        if step < args.warmup: return args.lr * (step + 1) / max(args.warmup, 1)
        p = min(1.0, (step - args.warmup) / max(total - args.warmup, 1))
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    model.train()
    for step in range(start_step, total):
        for g in opt.param_groups: g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.accum):
            x, y = get_batch(train_data, args.batch_size, args.context, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                _, loss = model(x, y)
            scaler.scale(loss / args.accum).backward()
            accum_loss += loss.item() / args.accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        done = step + 1
        if done % 10 == 0 or done == total:
            msg = f"step {done}/{total} train_loss={accum_loss:.4f} lr={lr_at(step):.2e}"
            if done % args.eval_every == 0 or done == total:
                msg += f" val_loss={eval_loss(model, val_data, args.batch_size, args.context, device):.4f}"
            print(msg, flush=True)
        if done % args.save_every == 0 or done == total:
            save_checkpoint(latest, model, opt, done, cfg, tok_path, scaler)
            save_checkpoint(ckpt_dir / f"step_{done}.pt", model, opt, done, cfg, tok_path, scaler)
            print(f"checkpoint saved: {latest} (step {done})")

    # Sample generation from the trained/resumed model
    prompt = "Hello, how are you?"
    pids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(pids, max_new=60)
    print("\n--- sample ---\n" + tok.decode(out[0].tolist()))
    print(f"\ndone. final step={total}, checkpoint={latest}")

if __name__ == "__main__":
    main()
