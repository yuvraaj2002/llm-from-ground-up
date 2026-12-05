# Building an LLM From Scratch

Practical build plan: next-token prediction → small decoder-only Transformer → generate text. Learn details while implementing.

**Task:** autoregressive language modeling (next-token prediction).  
**Data:** TinyStories (`data/raw/tinystories`).  
**Later (separate):** fine-tune for chat / summarization / etc.

## Ground rules

- Implement tokenizer, model, training loop, and decoding yourself in PyTorch.
- No pretrained weights. Train the tokenizer on the **train** split only.
- Start with the debug model; scale only after the pipeline runs end-to-end.
- Keep configs, seeds, and checkpoints reproducible.

## Target model

M3 MacBook Air, 24 GB. Prefer MPS; use CPU for tiny checks.

| | Debug | Main |
|---|---:|---:|
| Params (approx.) | 0.53M | 12.59M |
| Vocab | 1,024 | 8,192 |
| Context | 128 | 512 |
| Hidden / blocks | 128 / 2 | 384 / 6 |
| Heads (Q / KV) | 4 / 4 | 6 / 2 |
| Head dim | 32 | 64 |
| FFN (SwiGLU) | 352 | 1,024 |
| Position / norm | RoPE / Pre-RMSNorm | same |
| Embeddings | tied | tied |

Start with MHA; add GQA once MHA works. Optimizer starting point: AdamW, lr `3e-4`, betas `(0.9, 0.95)`, weight decay `0.1`, grad clip `1.0`, warmup + cosine, float32 first.

## Pipeline

```text
TinyStories → BPE tokenizer → token windows (x, y=shift)
  → embeddings → decoder blocks → logits → CE loss → AdamW
  → checkpoints → generate
```

## Components (build in this order)

### 0 — Done / bootstrap

- [x] Repo, `uv` env, core deps
- [x] TinyStories download/save (`scripts/download_tinystories.py`)

### 1 — Tokenizer

- [ ] Byte-level BPE: train merges on **train** text only
- [ ] Special tokens: BOS / EOS / PAD
- [ ] `encode` / `decode`, save/load tokenizer artifacts
- [ ] Quick round-trip checks (ascii, unicode, emoji)

### 2 — Data loading

- [ ] Tokenize train + validation; cache token ids under `data/processed/`
- [ ] Pack into contiguous windows of length `T`
- [ ] Batches: `x = tokens[i:i+T]`, `y = tokens[i+1:i+T+1]`
- [ ] EOS between documents; ignore PAD in the loss if used

### 3 — Model pieces

Build and unit-smoke each piece, then stack:

- [ ] Token embedding (+ tied output projection)
- [ ] RMSNorm
- [ ] RoPE
- [ ] Causal attention (single-head → MHA → optional GQA)
- [ ] SwiGLU MLP
- [ ] Pre-norm decoder block
- [ ] Full model: `logits [B, T, V]`

### 4 — Training

- [ ] Forward → CE loss (on logits, not softmaxed probs) → backward → AdamW
- [ ] Grad accumulation + clipping
- [ ] LR warmup + cosine
- [ ] Log train/val loss, tokens/sec
- [ ] Checkpoint / resume (model, opt, step, config)
- [ ] Debug model first, then main

### 5 — Generation

- [ ] Greedy + temperature / top-k / top-p sampling
- [ ] EOS and max-new-tokens handling
- [ ] KV cache (optional once greedy works)
- [ ] CLI: load checkpoint + tokenizer → print samples

### 6 — Sanity checks (lightweight)

- [ ] Val loss moves down; samples look like stories
- [ ] Debug model can overfit a tiny slice
- [ ] Optional: one or two ablations (e.g. MHA vs GQA) if useful

## Suggested layout

```text
configs/           # debug.yaml, main.yaml
src/mini_llm/      # tokenizer, data, model modules, train, generate
scripts/           # download, train_tokenizer, train, generate
tests/             # small component checks
data/raw/          # TinyStories (gitignored)
data/processed/    # tokenized caches (gitignored)
checkpoints/       # gitignored
```

## Training budgets (rough)

| Run | Tokens | Why |
|---|---:|---|
| Smoke | 10k–100k | Shapes / loss / OOM |
| Pilot | 100k–1M | Stability + throughput |
| Main | 5M–20M | Actual story patterns |

Measure tokens/sec on your machine and size runs from that.

## Definition of done

- [ ] Custom BPE + TinyStories pipeline
- [ ] Decoder-only model trained from scratch
- [ ] Train/generate scripts documented in README
- [ ] Checkpoint + tokenizer saved and reloadable

## Next action

**Tokenizer (component 1):** train byte-level BPE on the TinyStories train split and save artifacts.
