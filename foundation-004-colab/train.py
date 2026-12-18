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
import argparse, json, math, os, random, re, shutil, time
from datetime import datetime, timezone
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

# Fixed evaluation prompts: same every session, so samples are comparable.
# Loss falling alone never proves fluent English; judge these samples.
EVAL_PROMPTS = [
    "Hello, how are you?",
    "My name is",
    "The cat sat on",
    "In Lagos, people",
    "Artificial intelligence is",
    "Q: What is your name?\nA:",
    "Once upon a time,",
    "The computer can",
]

def gpu_memory_mb(device):
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    return 0

@torch.no_grad()
def fixed_eval_samples(model, tok, device, max_new=60):
    samples = []
    for prompt in EVAL_PROMPTS:
        pids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(pids, max_new=max_new, temperature=0.8)
        samples.append({"prompt": prompt, "generated": tok.decode(out[0].tolist())})
    return samples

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

def save_checkpoint(path, model, opt, step, cfg, tok_path, scaler=None,
                    scheduler=None, tokens_processed=0, elapsed_sec=0.0,
                    vocab_size=None, param_total=None, best_val_loss=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # Keep a tokenizer copy beside every checkpoint dir for exact resume.
    tok_copy = Path(path).parent / "tokenizer.json"
    if Path(tok_path).exists() and Path(tok_path).resolve() != tok_copy.resolve():
        shutil.copyfile(tok_path, tok_copy)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "scheduler": scheduler, "step": step, "config": cfg,
                "tokenizer": str(tok_copy), "tokenizer_path": str(tok_copy),
                "vocab_size": vocab_size, "param_count": param_total,
                "tokens_processed": tokens_processed,
                "best_val_loss": best_val_loss,
                "elapsed_sec": elapsed_sec,
                "saved_at": datetime.now(timezone.utc).isoformat(),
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
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoint, start from random weights (tokenizer is still kept)")
    ap.add_argument("--fresh-tokenizer", action="store_true",
                    help="retrain tokenizer even if tokenizer.json exists in checkpoint dir. "
                         "WARNING: changing vocab makes existing checkpoints incompatible (embedding/output shapes).")
    ap.add_argument("--early-stop-patience", type=int, default=0,
                    help="stop after this many evals without val_loss improvement (0 = disabled)")
    ap.add_argument("--early-stop-min-delta", type=float, default=0.0,
                    help="minimum val_loss improvement that counts as a new best")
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
    # --data-dir may point at a Drive corpus folder, e.g.
    # /content/drive/MyDrive/foundation-004-data (searched recursively).
    files = sorted(Path(args.data_dir).rglob("*.txt"))
    if not files: raise SystemExit(f"No .txt files in {args.data_dir}")
    text = "\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files)
    print(f"data: {len(files)} files, {len(text):,} chars")

    # Tokenizer: keep the existing tokenizer.json in the checkpoint dir
    # whenever present, so vocab (e.g. 3417) and checkpoint embedding /
    # output shapes stay compatible. Only --fresh-tokenizer retrains it;
    # --fresh alone restarts weights but keeps the tokenizer.
    if tok_path.exists() and not args.fresh_tokenizer:
        tok = BPETokenizer.load(tok_path); print(f"tokenizer loaded (kept for checkpoint compatibility): vocab={tok.vocab_size}")
    else:
        if tok_path.exists():
            print("WARNING --fresh-tokenizer: retraining tokenizer; existing checkpoints "
                  "with the old vocab will be incompatible and cannot resume.")
        t0 = time.time(); tok = BPETokenizer.train(text, args.vocab_size)
        tok.save(tok_path)
        print(f"tokenizer trained in {time.time()-t0:.1f}s: vocab={tok.vocab_size} -> {tok_path}")
    ids = tok.encode(text)
    assert tok.decode(ids[:2000]) == text[:len(tok.decode(ids[:2000]))], "tokenizer round-trip failed"
    print(f"tokens: {len(ids):,}  (chars/token {len(text)/max(len(ids),1):.2f})")
    data = torch.tensor(ids, dtype=torch.long)
    n_val = max(args.context + 2, int(len(data) * 0.1))
    # Validation is the final 10% tail, completely separate: never sampled
    # for training batches, only used by eval_loss().
    train_data, val_data = data[:-n_val], data[-n_val:]
    print(f"split: train_tokens={len(train_data):,} val_tokens={len(val_data):,} (val held out, never trained on)")

    cfg = {"vocab_size": tok.vocab_size, "d_model": args.d_model, "layers": args.layers,
           "heads": args.heads, "context": args.context,
           "ffn": args.ffn or 4 * args.d_model, "dropout": args.dropout}
    model = TransformerLM(cfg).to(device)
    model.grad_checkpointing = args.grad_checkpointing
    pc = param_count(model)
    print(f"config={cfg}\nparameters: {pc:,} ({pc/1e6:.1f}M)")
    if args.d_model >= 512 and args.layers >= 8:  # full-size config only
        assert 80_000_000 <= pc <= 120_000_000, f"parameter count {pc:,} outside ~100M target range 80M-120M"
        print("parameter count verified: within ~100M target range (80M-120M)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.1, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_step = 0
    tokens_processed = 0
    elapsed_before = 0.0
    best_val_loss = float("inf")
    evals_since_best = 0
    if latest.exists() and not args.fresh:
        ck = torch.load(latest, map_location=device, weights_only=False)
        if ck["config"] != cfg:
            print(f"WARNING checkpoint config {ck['config']} != current {cfg}; starting fresh")
        else:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
            if ck.get("scaler") and device.type == "cuda": scaler.load_state_dict(ck["scaler"])
            start_step = ck["step"]
            tokens_processed = ck.get("tokens_processed", 0)
            elapsed_before = ck.get("elapsed_sec", 0.0)
            if ck.get("best_val_loss") is not None:
                best_val_loss = float(ck["best_val_loss"])
            print(f"resumed from {latest} at step {start_step} tokens_processed={tokens_processed:,} elapsed_sec={elapsed_before:.1f} best_val_loss={best_val_loss}")

    total = start_step + args.steps
    def lr_at(step):
        if step < args.warmup: return args.lr * (step + 1) / max(args.warmup, 1)
        p = min(1.0, (step - args.warmup) / max(total - args.warmup, 1))
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    run_start = time.time()
    metrics_path = ckpt_dir / "metrics.jsonl"
    def scheduler_state(step):
        # LR schedule is deterministic (warmup+cosine); store it explicitly
        # so resume is exact even if defaults change later.
        return {"type": "warmup_cosine", "base_lr": args.lr,
                "warmup": args.warmup, "total_steps_planned": total,
                "step": step, "lr": lr_at(step)}
    def elapsed_total():
        return elapsed_before + (time.time() - run_start)
    model.train()
    final_step = start_step
    last_saved_step = -1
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
        tokens_processed += args.batch_size * args.accum * args.context
        done = step + 1
        final_step = done
        is_eval = (done % args.eval_every == 0 or done == total)
        vl = None
        if is_eval:
            vl = eval_loss(model, val_data, args.batch_size, args.context, device)
            is_best = vl < best_val_loss - args.early_stop_min_delta
            if is_best:
                best_val_loss = vl
                evals_since_best = 0
            else:
                evals_since_best += 1
            rec = {"step": done, "train_loss": round(accum_loss, 6),
                   "val_loss": round(vl, 6),
                   "best_val_loss": round(best_val_loss, 6),
                   "is_best": bool(is_best),
                   "evals_since_best": evals_since_best,
                   "tokens_processed": tokens_processed,
                   "gpu_memory_mb": gpu_memory_mb(device),
                   "elapsed_sec": round(elapsed_total(), 1),
                   "lr": lr_at(step),
                   "time": datetime.now(timezone.utc).isoformat()}
            with open(metrics_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            # Fixed eval samples at every eval, saved per step.
            samples = fixed_eval_samples(model, tok, device)
            (ckpt_dir / f"eval_samples_step_{done}.json").write_text(
                json.dumps({"step": done, "val_loss": vl,
                            "best_val_loss": best_val_loss,
                            "samples": samples}, indent=2), encoding="utf-8")
            (ckpt_dir / f"eval_samples_step_{done}.txt").write_text(
                "\n\n".join(f"PROMPT: {x['prompt']}\nGENERATED: {x['generated']}"
                            for x in samples), encoding="utf-8")
            model.train()
            if is_best:
                kw = dict(scheduler=scheduler_state(done),
                          tokens_processed=tokens_processed,
                          elapsed_sec=elapsed_total(),
                          vocab_size=tok.vocab_size, param_total=pc,
                          best_val_loss=best_val_loss)
                save_checkpoint(ckpt_dir / "best.pt", model, opt, done, cfg,
                                tok_path, scaler, **kw)
                print(f"new best val_loss={best_val_loss:.4f}: saved {ckpt_dir / 'best.pt'} (step {done})", flush=True)
        if done % 10 == 0 or done == total or is_eval:
            msg = f"step {done}/{total} train_loss={accum_loss:.4f} lr={lr_at(step):.2e}"
            if vl is not None:
                msg += (f" val_loss={vl:.4f} best_val_loss={best_val_loss:.4f} "
                        f"tokens={tokens_processed:,} gpu_mem_mb={gpu_memory_mb(device)} "
                        f"elapsed={elapsed_total():.1f}s")
            print(msg, flush=True)
        if done % args.save_every == 0 or done == total:
            kw = dict(scheduler=scheduler_state(done),
                      tokens_processed=tokens_processed,
                      elapsed_sec=elapsed_total(),
                      vocab_size=tok.vocab_size, param_total=pc,
                      best_val_loss=(None if best_val_loss == float("inf") else best_val_loss))
            save_checkpoint(latest, model, opt, done, cfg, tok_path, scaler, **kw)
            save_checkpoint(ckpt_dir / f"step_{done}.pt", model, opt, done, cfg, tok_path, scaler, **kw)
            last_saved_step = done
            print(f"checkpoint saved: {latest} (step {done})")
        if (args.early_stop_patience > 0 and is_eval
                and evals_since_best >= args.early_stop_patience):
            print(f"early stopping: no val_loss improvement for "
                  f"{evals_since_best} evals (best_val_loss={best_val_loss:.4f})")
            break

    total = final_step
    if last_saved_step != total and total > start_step:
        kw = dict(scheduler=scheduler_state(total),
                  tokens_processed=tokens_processed,
                  elapsed_sec=elapsed_total(),
                  vocab_size=tok.vocab_size, param_total=pc,
                  best_val_loss=(None if best_val_loss == float("inf") else best_val_loss))
        save_checkpoint(latest, model, opt, total, cfg, tok_path, scaler, **kw)
        save_checkpoint(ckpt_dir / f"step_{total}.pt", model, opt, total, cfg, tok_path, scaler, **kw)
        print(f"final checkpoint saved: {latest} (step {total})")
    # Fixed evaluation set: same prompts every session, saved + printed.
    # Judge English from these samples, never from loss reduction alone.
    samples = fixed_eval_samples(model, tok, device)
    eval_json = ckpt_dir / f"eval_samples_step_{total}.json"
    eval_txt = ckpt_dir / f"eval_samples_step_{total}.txt"
    eval_json.write_text(json.dumps({"step": total, "best_val_loss": best_val_loss, "samples": samples}, indent=2), encoding="utf-8")
    eval_txt.write_text("\n\n".join(
        f"PROMPT: {x['prompt']}\nGENERATED: {x['generated']}" for x in samples), encoding="utf-8")
    print("\n--- fixed evaluation samples (judge English from these, not loss alone) ---")
    for x in samples:
        print(f"\nPROMPT: {x['prompt']}\nGENERATED: {x['generated']}")
    print(f"\neval samples saved: {eval_txt} and {eval_json}")
    print(f"metrics log: {metrics_path}")
    print(f"done. final step={total}, best_val_loss={best_val_loss:.4f}, best_checkpoint={ckpt_dir / 'best.pt'}, tokens_processed={tokens_processed:,}, "
          f"elapsed_sec={elapsed_total():.1f}, gpu_memory_mb={gpu_memory_mb(device)}, checkpoint={latest}")

if __name__ == "__main__":
    main()
