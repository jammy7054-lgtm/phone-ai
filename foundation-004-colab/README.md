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

## Checkpoint, metrics and evaluation guarantees

- Parameter count is calculated from the built model, printed, and for
  full-size configs asserted within the ~100M target range (80M–120M;
  default config is 98,032,128 parameters).
- Checkpoints (`latest.pt` + `step_N.pt`, saved every `--save-every`
  steps and at the end of a run) contain: model weights, optimizer
  state, scheduler state (warmup+cosine, base LR, warmup, planned total,
  step, current LR), GradScaler state, tokenizer copy (`tokenizer.json`
  beside the checkpoint) + vocab size, full config, training step,
  tokens processed, elapsed training time, parameter count and save
  timestamp. Point `--checkpoint-dir` at Google Drive
  (`/content/drive/MyDrive/foundation-004-checkpoints`, the Colab
  default when Drive is mounted) so progress survives disconnects;
  rerunning the same command resumes exactly from `latest.pt`.
- Validation data is the final 10% of tokens, completely separate and
  never sampled for training batches; it is used only for val loss.
- Fixed evaluation prompts (same every session) are generated after each
  training run, printed, and saved as `eval_samples_step_N.txt` and
  `eval_samples_step_N.json` in the checkpoint folder.
- `metrics.jsonl` in the checkpoint folder records at every evaluation:
  step, train loss, validation loss, tokens processed, GPU memory MB
  (`torch.cuda.max_memory_allocated`, 0 on CPU), elapsed seconds, LR.
- Fluent English is never claimed from loss reduction alone — judge the
  fixed-prompt samples.

## Next stage: bigger corpus, best checkpoint, overfitting control

First 300-step run (88,073,472 params, vocab 3417): train loss fell
5.20 → 1.93 while validation loss rose 4.48 → 5.19. That is
overfitting: the model memorised the tiny 77k-char dataset and got
worse at predicting unseen text, so samples stayed gibberish. More
parameters will not fix a lack of diverse data, and forcing vocab to
16,384 just to hit 100M is not the priority.

Tokenizer/checkpoint compatibility: the existing checkpoint
(`latest.pt`, preserved as the first successful training checkpoint)
uses vocab 3417. Changing the tokenizer changes embedding/output
shapes and makes that checkpoint incompatible. So `train.py` now keeps
the existing `tokenizer.json` in the checkpoint folder whenever it is
present — including with `--fresh` — and only retrains it if you pass
`--fresh-tokenizer` (which prints a warning). New corpus text is simply
encoded with the kept tokenizer.

Build a much larger, diverse, clean English corpus on Drive:

```bash
!pip install -q datasets
!python prepare_corpus.py --tinystories-mb 50 --wikitext-mb 50
# writes /content/drive/MyDrive/foundation-004-data/*.txt
# + corpus_manifest.json (sources, licenses, counts)
```

`prepare_corpus.py` streams capped subsets of TinyStories
(roneneldan/TinyStories) and WikiText-103 (Salesforce/wikitext,
wikitext-103-raw-v1), cleans text, deduplicates lines globally, and
mixes in our 7 local category files at small weight. Use
`--local-only` for a no-download build; if `datasets` is missing or a
download fails it stops with a clear error instead of faking a corpus.

Train on the corpus, resuming the existing checkpoint, with frequent
validation and best-checkpoint saving:

```bash
!python train.py --data-dir /content/drive/MyDrive/foundation-004-data \
    --steps 2000 --batch-size 8 --accum 4 \
    --eval-every 100 --save-every 250 --early-stop-patience 5
```

- `best.pt` is saved whenever validation loss improves (in addition to
  `latest.pt` / `step_N.pt`); `best_val_loss` is recorded in every
  checkpoint and in `metrics.jsonl`, and restored on resume.
- `--early-stop-patience N` stops after N evals with no val improvement
  (`--early-stop-min-delta` sets the minimum improvement that counts).
- Fixed-prompt eval samples are generated and saved at every eval
  (`eval_samples_step_N.txt/.json`), not only at the end.
- Track validation loss and the generated samples, not just train
  loss. Fluent English is never claimed from loss alone.
