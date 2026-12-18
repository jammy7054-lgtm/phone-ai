# Language Foundation 004 — Colab PyTorch training

Genuine from-scratch training: decoder-only Transformer, random weights,
no pretrained weights, no AI API. Default config is ~100M parameters
(vocab 16384, d_model 768, 12 layers, 12 heads, context 512, FFN 3072,
tied embeddings; exact count printed at startup).

Features: PyTorch, FP16 mixed precision (autocast + GradScaler on CUDA),
gradient accumulation, optional gradient checkpointing, AdamW,
warmup + cosine LR, train/validation split, byte-level BPE tokenizer
learned from `data/*.txt` (subword tokens, saved as `tokenizer.json`),
periodic checkpoints with automatic resume (model + optimizer + step +
config + scaler state).

## Run in Google Colab (free Tesla T4)

1. Open the notebook `foundation-004-training.ipynb` in the repo root
   (or create a notebook), Runtime → Change runtime type → **T4 GPU**.
2. Mount Drive so checkpoints survive the temporary GPU session:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Clone the repo and train:
   ```bash
   !git clone https://github.com/jammy7054-lgtm/phone-ai.git
   %cd phone-ai/foundation-004-colab
   !pip install -r requirements.txt
   !python train.py --steps 2000 --batch-size 8 --accum 4
   ```
   Checkpoints default to `/content/drive/MyDrive/foundation-004-checkpoints`
   when Drive is mounted, else `./checkpoints`.
4. Next session: repeat steps 1–3. `train.py` automatically resumes from
   `latest.pt` (weights, optimizer, step) and continues training.
   Use `--fresh` to start over from random weights.
5. Save the notebook itself back to GitHub: File → Save a copy in GitHub
   (Colab is already connected to the jammy7054-lgtm account).

Useful flags: `--steps --batch-size --accum --lr --grad-checkpointing
--checkpoint-dir --data-dir --save-every --eval-every` and size overrides
`--vocab-size --d-model --layers --heads --context --ffn`.

## Honest data warning

`data/` currently holds 7 text files, about 77k characters total. That is
**far too small to train a 100M model to real quality** — this setup is a
smoke/resume proof: it will memorise/overfit this text quickly (watch
validation loss rise). For a model that actually learns general English,
add much more clean text (millions of characters and up) into `data/`
as extra `.txt` files; the tokenizer and training pick them up
automatically (delete `tokenizer.json` in the checkpoint folder or use
`--fresh` when the dataset changes a lot).

## Files

- `train.py` — tokenizer + model + trainer (single file, no other deps)
- `data/*.txt` — training text (7 categories)
- `requirements.txt` — PyTorch (preinstalled on Colab)
