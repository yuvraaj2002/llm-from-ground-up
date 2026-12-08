![LLM From Ground Up banner](assets/banner.png)

# Building an LLM From Scratch

A first-principles engineering project: train a small, modern decoder-only language model from randomly initialized weights — from raw text through tokenization, architecture, training, and autoregressive generation.

## Goal

Understand every major component mathematically, implement it in PyTorch, test it, and measure its behavior. The objective is engineering and research competence, not competing with commercial LLMs.

This project sits between a completed decision-model project (representation learning, contrastive objectives) and a future reasoning-model project (SFT, DPO, GRPO, and RL).

## Ground rules

- Implement the model, BPE learning algorithm, training loop, and decoding yourself in PyTorch.
- Use libraries for tensor ops, dataset access, and experiment tracking; use reference code to validate correctness, not as a substitute for learning.
- No pretrained weights. Train the tokenizer on training data only.
- Keep the repository reproducible: seeds, dataset provenance, configs, environment versions, and checkpoints.

## Target architecture

Decoder-only Transformer with RoPE, Pre-RMSNorm, SwiGLU, and tied embeddings.  
**Hardware:** M3 MacBook Air, 24 GB unified memory — all PyTorch work defaults to **MPS** (`mini_llm.device.get_device()`). BPE tokenizer training stays on CPU (no GPU benefit).

| | Value |
|---|---:|
| Parameters (approx.) | ~11M |
| Vocabulary | 4,096 |
| Context length | 512 |
| Hidden dim / blocks | 384 / 6 |
| Heads (Q / KV) | 6 / 2 |

## Roadmap (high level)

1. **Tokenizer** — byte-level BPE on TinyStories train split
2. **Data loading** — tokenize, window, shifted `(x, y)` batches
3. **Model** — embeddings, attention, RoPE, SwiGLU, RMSNorm → full decoder
4. **Training** — CE loss, AdamW, checkpoints
5. **Generation** — sampling (+ optional KV cache)

See [`LLM_FROM_SCRATCH_ROADMAP.md`](./LLM_FROM_SCRATCH_ROADMAP.md) for the component checklist.

## Environment

This project uses a local uv venv at `.venv`. If another project’s env is active
(e.g. `(decisionmodel)`), `uv run` will ignore it and print a warning. Fix that with:

```bash
deactivate
source .venv/bin/activate
```

Or just use `uv run ...` from this repo after `deactivate` — uv will use `.venv`
automatically. Cursor/VS Code is pointed at `.venv` via `.vscode/settings.json`.

```bash
uv sync
uv run python main.py   # should print device=mps + a matmul smoke test
```

## Data

Primary pretraining corpus: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).

```bash
uv run python scripts/download_tinystories.py          # working subset → data/raw/tinystories
uv run python scripts/download_tinystories.py --load-only
uv run python scripts/download_tinystories.py --full --force   # full dataset
```

See [`data/README.md`](./data/README.md) for layout details.

## Tokenizer

Train a byte-level BPE on the TinyStories **train** split (vocab = 4096):

```bash
uv run python scripts/train_tokenizer.py              # 2000 stories (fast default)
uv run python scripts/train_tokenizer.py --all-texts  # full train split (slow)
uv run python scripts/train_tokenizer.py --demo-only
```

Artifacts land in `data/processed/tokenizer/`. Core class: `src/mini_llm/tokenizer.py`.

## Status

Components 0–1 done (bootstrap + BPE tokenizer). Next: tokenized data loading / `(x, y)` batches.
