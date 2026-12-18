# Language Foundation 004

A language model project trained **entirely from randomly initialized weights**
on text you import yourself. No pretrained weights. No AI API. Everything runs
in the browser and is stored on the device (IndexedDB), so it works as a static
GitHub Pages site at `/phone-ai/foundation-004/`.

## Files

| File | What it does |
|---|---|
| `index.html` | Dashboard: dataset/tokenizer/checkpoint status, WebGPU detection, train a new model or resume from a checkpoint, live train + validation loss. |
| `data-manager.html` | Import large `.txt` files (multiple) or paste text. Adding datasets never deletes existing ones. Cleaning, duplicate-line removal, exact-duplicate dataset detection (SHA-256), deterministic train/validation split, dataset preview/delete, BPE tokenizer training + encode test. |
| `tokenizer.js` | Genuine Byte Pair Encoding: learns subword merges from your training text, encode/decode round-trips, serializes vocabulary + merges. Special tokens `<pad> <unk> <bos> <eos>`. |
| `storage.js` | IndexedDB (`language-foundation-004`) with **separate** stores: `datasets`, `tokenizer`, `checkpoints`, `meta`. Plus text cleaning, hashing, splitting, stats. |
| `model.js` | Decoder-only Transformer: token + positional embeddings, causal multi-head self-attention, tanh feed-forward layers, residual connections, next-token prediction. Real forward **and backpropagation** (gradient-checked against numerical gradients). |
| `trainer.js` | Adam optimizer, gradient clipping, random-window training, validation loss, text generation (temperature sampling), checkpoint save/resume including **optimizer state**, step count and loss history. WebGPU detection (honest reporting). |
| `chat.html` | Generate text from your own saved checkpoint only. If no checkpoint exists it says so — no fake or placeholder replies. |

## Default model size (configurable on the dashboard)

- Vocabulary: whatever your BPE tokenizer learns (default target 512)
- d_model 32, 2 layers, 4 attention heads, context 32 tokens, feed-forward 64
- Roughly 20k–60k parameters depending on vocabulary — small enough to train on a phone.

## How to use

1. Open `data-manager.html`, import `.txt` file(s) or paste text, tap **Import / Add dataset**.
2. Tap **Train + save tokenizer**.
3. Open `index.html`, tap **Train new model from random weights**. Watch train/validation loss fall. A checkpoint is saved automatically.
4. Train more later with **Resume training from selected checkpoint** — weights, optimizer state and step count continue where they stopped.
5. Open `chat.html`, give starting text, generate from your checkpoint.

Data lives in the browser that trained it. Clearing Safari website data deletes
datasets, tokenizer and checkpoints. Use the same browser/device to resume.

## What is real vs not yet implemented

Real and working now:

- BPE subword tokenizer learned from your text (not characters, not pretrained).
- Dataset import/cleaning/dedup/split, IndexedDB persistence, separate stores.
- Transformer forward + backprop training with Adam; loss genuinely decreases;
  validation loss on held-out lines; checkpoint/resume with optimizer state.
- Generation from your checkpoint only.

Not yet implemented (honest list):

- **GPU training.** WebGPU availability is detected and reported, but training
  currently runs on the **CPU** in JavaScript. Nothing claims otherwise.
- Layer normalization, dropout, learning-rate schedules, batched training
  (one random window per step), mixed precision.
- Instruction/chat tuning — generation is text completion in the style of your data.
- Export/import of checkpoints as files (they live in IndexedDB on the device).
- Scale: this is a tiny model. With a few paragraphs it learns patterns and
  style fragments, not general knowledge. More clean text + more steps = better.

## Notes for bigger training

- Tokenizer merge learning samples at most 300,000 characters so phones stay responsive.
- Keep vocabulary modest (256–1024) on a phone; larger vocabularies slow every step.
- Loss is cross-entropy per token; validation loss rising while train loss falls means overfitting — add more varied data.
