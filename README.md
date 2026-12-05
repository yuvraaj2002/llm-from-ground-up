# Building an LLM From Scratch

A first-principles engineering project: train a small, modern decoder-only language model from randomly initialized weights — from raw text through tokenization, architecture, training, and autoregressive generation.

## Goal

Understand every major component mathematically, implement it in PyTorch, test it, and measure its behavior. The objective is engineering and research competence, not competing with commercial LLMs.

This project sits between a completed decision-model project (representation learning, contrastive objectives) and a future reasoning-model project (SFT, DPO, GRPO, and RL).

## Ground rules

- Implement the model, BPE learning algorithm, training loop, and decoding yourself in PyTorch.
- Use libraries for tensor ops, dataset access, and experiment tracking; use reference code to validate correctness, not as a substitute for learning.
- No pretrained weights in the main experiment. Train the tokenizer on training data only.
- Start small, establish correctness, then scale.
- Keep the repository reproducible: seeds, dataset provenance, configs, environment versions, and checkpoints.

## Target architecture

Decoder-only Transformer with RoPE, Pre-RMSNorm, SwiGLU, and tied embeddings. Development targets an M3 MacBook Air (24 GB) with PyTorch MPS where supported.

| | Debug model | Main model |
|---|---:|---:|
| Parameters (approx.) | 0.53M | 12.59M |
| Vocabulary | 1,024 | 8,192 |
| Context length | 128 | 512 |
| Hidden dim / blocks | 128 / 2 | 384 / 6 |

## Roadmap (high level)

1. **Foundations** — bigram baseline, softmax/cross-entropy, seeds and device setup
2. **Data & tokenizer** — corpus splits, byte-level BPE, tokenization
3. **Transformer blocks** — embeddings, attention (MHA → GQA), RoPE, SwiGLU, RMSNorm
4. **Training** — batches, AdamW, schedules, checkpoints, validation loss
5. **Generation & evaluation** — autoregressive decoding, metrics, ablations

See [`LLM_FROM_SCRATCH_ROADMAP.md`](./LLM_FROM_SCRATCH_ROADMAP.md) for the full phase-by-phase plan, exit criteria, and design notes.

## Status

Repository initialized. Implementation work starts from Phase 0 in the roadmap.
