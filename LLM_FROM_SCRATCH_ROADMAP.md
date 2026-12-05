# Building an LLM From Scratch

> A first-principles engineering roadmap: from raw text to a pretrained, autoregressive language model, ready for future post-training experiments.

## 1. Project vision

Build a small, modern decoder-only language model from randomly initialized weights. Understand every major component mathematically, implement it, test it, and measure its behavior. The objective is engineering and research competence, not competing with commercial LLMs.

This project follows the decision-model project (representation learning, contrastive objectives, bi-encoders and evaluation) and precedes a separate reasoning-model project (SFT, DPO, GRPO and reinforcement learning).

### Ground rules

- Use PyTorch for the primary implementation; implement the model, BPE learning algorithm, training loop and decoding yourself.
- Use libraries for tensor operations, dataset access and experiment tracking. Use reference implementations to validate correctness, not as substitutes for learning.
- No pretrained weights in the main experiment. Train the tokenizer on training data only.
- Start small, establish correctness, then scale. Never optimize a broken baseline.
- For each component: derive the math, implement it, write tests, run an experiment, document findings.
- Keep the repository reproducible: seeds, dataset provenance, configurations, environment versions and checkpoints.

## 2. Hardware and target architecture

Development machine: M3 MacBook Air, 24 GB unified memory. Use PyTorch MPS when supported and CPU for tiny correctness tests. Treat throughput and memory as measured quantities, not promises. The fanless Mac may throttle during long training runs. Cloud GPU use is optional, not required for completing the educational baseline.

| Parameter | Debug model | Main model |
|---|---:|---:|
| Vocabulary | 1,024 | 8,192 |
| Context length | 128 | 512 |
| Hidden dimension | 128 | 384 |
| Decoder blocks | 2 | 6 |
| Query heads | 4 | 6 |
| KV heads | 4 | 2 |
| Head dimension | 32 | 64 |
| SwiGLU intermediate dimension | 352 | 1,024 |
| Position encoding | RoPE | RoPE |
| Normalization | Pre-RMSNorm | Pre-RMSNorm |
| Embedding / output weights | Tied | Tied |
| Approximate parameters | 0.53M | 12.59M |

Counts assume bias-free projections, two RMSNorms per block, final RMSNorm and tied output embeddings. The debug model count is approximate (about 0.53M). Verify both with `sum(p.numel() for p in model.parameters())`. The main model uses Qwen/Llama-inspired components, not an exact reproduction of either architecture. Start with ordinary multi-head attention (MHA), then introduce grouped-query attention (GQA) as a controlled architectural change.

Suggested starting settings: AdamW, learning rate 3e-4, betas (0.9, 0.95), weight decay 0.1 on matrix weights, gradient clipping 1.0, warmup followed by cosine decay, microbatch 1–4 sequences, gradient accumulation targeting 4,096 tokens/update. These are hypotheses to tune, not optimal settings. Use float32 first; test lower precision only after validating numerical behavior on your backend.

## 3. System overview

```mermaid
flowchart TD
    A[Raw documents] --> B[Clean and split documents]
    B --> C[Train byte-level BPE on train split]
    C --> D[Tokenize train and validation splits]
    D --> E[Create shifted input and target batches]
    E --> F[Token embeddings]
    F --> G[Decoder blocks: RMSNorm, RoPE, GQA, SwiGLU]
    G --> H[Final RMSNorm and vocabulary logits]
    H --> I[Next-token cross entropy]
    I --> J[Backpropagation and AdamW]
    J --> K[Checkpoints and evaluation]
    K --> L[Autoregressive generation]
```

## 4. Implementation roadmap

Suggested duration: 6–9 weeks of part-time work, adjustable to your pace. Do not move on merely because a week has ended; use the exit criteria.

### Phase 0 — Foundations and setup (2–3 sessions)

**Learn:** probability distributions, softmax, log likelihood, cross-entropy, tensor shapes, matrix multiplication, gradients and computational graphs. Connect your previous InfoNCE experience to next-token cross-entropy: both compare logits through a normalized probability distribution, but the prediction targets differ.

- [ ] Initialize repository, virtual environment, configuration and pytest.
- [ ] Implement a bigram language model as a baseline.
- [ ] Derive softmax and cross-entropy; compare a manual implementation against PyTorch.
- [ ] Verify device selection, random seeds and a tiny training run.

**Exit criteria:** bigram model trains, generates tokens and reports validation loss; explain why minimizing negative log likelihood learns a conditional token distribution.

### Phase 1 — Data and tokenizer (week 1)

**Learn:** Unicode, UTF-8 bytes, vocabulary, BPE merges, special tokens, token fertility and why tokenization affects compute.

- [ ] Start with a tiny public-domain text corpus for debugging, then use a documented dataset such as TinyStories for the main experiment; verify dataset terms and provenance.
- [ ] Split by document before tokenizer training; check exact duplicates across splits. Record split seed, dataset revision and token counts.
- [ ] Implement byte-level BPE: count adjacent pairs, merge frequent pairs, store merge ranks, encode and decode with deterministic tie-breaking.
- [ ] Reserve BOS/EOS/PAD IDs, ensure arbitrary UTF-8 text round-trips, save and reload tokenizer artifacts.
- [ ] Produce contiguous token windows with `x=tokens[i:i+T]`, `y=tokens[i+1:i+T+1]`; insert EOS between documents and document whether cross-document attention is allowed. Ignore padding in the loss if used.
- [ ] Compare vocabulary sizes and compression (bytes/token), vocabulary utilization and tokenizer speed.

**Exit criteria:** encode/decode round-trip tests pass for whitespace, Punjabi, emoji and unseen strings; train/validation separation is verified; batches have shape `[B,T]` and targets are shifted exactly one token.

### Phase 2 — Attention and transformer blocks (weeks 2–3)

**Learn:** causal self-attention, query/key/value projections, scaled dot products, residual streams, normalization, positional encoding, gating and parameter sharing.

Core mathematics:

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_h}+M)V$$

Here the causal mask M is zero for permitted positions and negative infinity for future positions. Softmax is over keys.

$$\operatorname{RMSNorm}(x)=g\odot x/\sqrt{\operatorname{mean}(x^2)+\epsilon}$$

$$\operatorname{SwiGLU}(x)=W_d[\operatorname{SiLU}(W_gx)\odot W_ux]$$

RoPE rotates pairs of query/key coordinates by position-dependent angles; derive the relative-position property and implement the rotations explicitly.

- [ ] Implement token embeddings and single-head causal attention with explicit tensor operations.
- [ ] Extend to MHA, then GQA; ensure query heads are divisible by KV heads. Group KV heads consistently.
- [ ] Implement RMSNorm, RoPE, SwiGLU, residual connections and a pre-norm decoder block.
- [ ] Stack blocks, add final norm and tied output projection; return logits `[B,T,V]`.
- [ ] Track shapes: Q `[B,Hq,T,Dh]`, K/V `[B,Hkv,T,Dh]`, attention scores `[B,Hq,T,T]` after grouping/broadcasting.
- [ ] Compare manual attention against PyTorch scaled dot-product attention in a supported configuration. Keep the manual implementation for study.
- [ ] Test causal invariance (changing future tokens cannot alter earlier logits), normalization, RoPE relative positions, weight tying, finite gradients and output dimensions.

**Exit criteria:** all component tests pass; explain how information flows through each layer and calculate its parameter count. A tiny model can memorize a single batch with dropout disabled.

### Phase 3 — Pretraining (weeks 4–5)

**Learn:** autoregressive factorization, teacher forcing, optimization, initialization, learning-rate schedules, gradient accumulation, overfitting and compute budgets.

$$p(x_1,\ldots,x_T)=\prod_{t=1}^{T}p(x_t\mid x_{<t})$$

$$\mathcal{L}=-\frac{1}{N}\sum_{i=1}^{N}\log p_\theta(y_i\mid x_{\le i})$$

N counts non-padding target tokens. Do not softmax logits before PyTorch cross-entropy.

- [ ] Build explicit forward/loss/backward/optimizer loop, zero gradients, accumulate and clip gradients before optimizer updates. Normalize by the actual number of target tokens per update.
- [ ] Implement warmup/cosine schedule and separate weight-decay groups.
- [ ] Track training/validation loss, perplexity, tokens/sec, learning rate, gradient norm and total tokens seen using Trackio or local JSONL logs.
- [ ] Implement checkpoint/resume: model, optimizer, scheduler, step, RNG state where supported, data position and configuration. Validate resume on the same backend; exact determinism may not be available on MPS.
- [ ] Run debug model first, then a short main-model pilot. Inspect loss curves, numerical stability, temperature and throughput before scaling.
- [ ] Evaluate periodically with `model.eval()` and no gradients on a fixed validation set.

**Exit criteria:** validation loss beats the bigram baseline using the same tokenizer and validation set, checkpoints reload, and a resumed run behaves consistently with an uninterrupted run within backend limitations.

### Phase 4 — Generation and inference (week 6)

**Learn:** autoregressive decoding, temperature, top-k/top-p sampling, EOS handling, prefill vs decode, KV cache and latency.

- [ ] Implement greedy decoding, temperature sampling, top-k and nucleus sampling with reproducible seeds.
- [ ] Handle EOS, maximum new tokens and context overflow explicitly.
- [ ] Implement a KV cache that preserves absolute RoPE positions and causal masking for cached decoding. Initially stop generation at the context limit rather than implement sliding-window caching.
- [ ] Compare cached and uncached logits within numerical tolerance; benchmark identical prompts and output lengths.
- [ ] Build a CLI to load tokenizer/checkpoint and generate text.

**Exit criteria:** generation works from saved weights; cached and uncached greedy outputs agree on test prompts (allow numerical tolerance for logits); report prefill and decode throughput separately.

### Phase 5 — Evaluation and research experiments (week 7)

**Learn:** perplexity, reproducible ablations, compute/data tradeoffs, data leakage, qualitative evaluation and limitations.

- [ ] Compute validation perplexity as `exp(total_nll / total_target_tokens)`; compare only under the same tokenization and comparable data. For different tokenizers report bits per byte on the same raw text.
- [ ] Create a fixed prompt suite (story continuation, grammar, repetition, unseen names, short logical patterns). Save prompts, outputs, sampling settings and checkpoints.
- [ ] Run controlled ablations using fixed data order, tokenizer and token budget where possible; log parameter count and runtime for every variant.
- [ ] Report negative findings and limitations. Keep a separate final test split if repeatedly tuning on validation data.

**Exit criteria:** a research report explains baseline, configuration, training curves, ablations, inference results, failure cases and reproducibility steps. No claim of general reasoning ability based on a small story corpus.

### Phase 6 — Handoff to post-training (optional, week 8+)

- [ ] Export a clean base-model checkpoint, tokenizer and model config.
- [ ] Document the interface for returning logits, calculating log probabilities and sampling completions.
- [ ] Optionally implement a small supervised instruction-tuning smoke test with assistant-only loss masking; keep base and tuned checkpoints separate.
- [ ] Start the next repository: a reasoning model using a capable pretrained small model for meaningful SFT/DPO/GRPO experiments. Your own tiny model is useful for mechanism demonstrations but may lack the base capabilities for useful reinforcement learning.

## 5. Training budget and scaling strategy

| Run | Suggested token budget | Purpose |
|---|---:|---|
| Debug | 10k–100k | Catch shape, loss and data bugs |
| Memorization | One repeated batch | Verify model can fit targets |
| Pilot | 100k–1M | Measure throughput and stability |
| Main | 5M–20M initially | Learn meaningful text patterns |
| Extended | 50M+ if practical | Investigate scaling and quality |

These are educational budgets; the main run will be substantially undertrained relative to typical modern language-model pretraining. Repeated epochs count toward tokens processed, not unique tokens.

Approximate dense-transformer training compute: `6 × parameters × tokens` FLOPs, excluding important overheads such as attention and backend inefficiency. For 12.6M parameters and 20M tokens this gives roughly 1.5e15 FLOPs. Use measured end-to-end throughput for runtime estimates instead:

`hours = target_tokens / measured_tokens_per_second / 3600`

At 500 tokens/sec, 20M tokens would take about 11.1 hours; at 100 tokens/sec about 55.6 hours. These are examples, not benchmarks of your Mac. Reduce context, batch size or model width if memory/thermal limits appear. Save checkpoints frequently enough to avoid losing a long run.

## 6. Experiment matrix

Run the baseline first, then one change at a time. A small learning-rate sweep can precede architecture comparisons. Repeat promising results with multiple seeds if compute permits.

| ID | Variable | Comparison | Main metric |
|---|---|---|---|
| E01 | Baseline | Bigram vs decoder | Validation NLL |
| E02 | Position encoding | Learned absolute vs RoPE | NLL, longer-context behavior |
| E03 | Normalization | Pre-LayerNorm vs pre-RMSNorm | NLL, gradient stability |
| E04 | FFN | GELU vs SwiGLU (roughly matched parameters) | NLL, throughput |
| E05 | Attention | MHA vs GQA | NLL, KV cache size, latency |
| E06 | Learning rate | 1e-4 / 3e-4 / 1e-3 | NLL at fixed tokens |
| E07 | Model size | Debug vs main | NLL, parameters, throughput |
| E08 | Inference | Cached vs uncached | Logit agreement, latency |

Architecture comparisons may change parameter count; report this and distinguish fixed-token from fixed-compute conclusions. Use Optuna only after the training pipeline is stable, with a small trial budget and validation metric defined in advance.

## 7. Suggested repository structure

```text
building-llm-from-scratch/
├── README.md
├── ROADMAP.md
├── pyproject.toml
├── configs/
│   ├── debug.yaml
│   └── main.yaml
├── src/mini_llm/
│   ├── tokenizer.py
│   ├── data.py
│   ├── attention.py
│   ├── rope.py
│   ├── normalization.py
│   ├── mlp.py
│   ├── model.py
│   ├── training.py
│   ├── generation.py
│   └── evaluation.py
├── scripts/
│   ├── prepare_data.py
│   ├── train_tokenizer.py
│   ├── train.py
│   ├── generate.py
│   └── evaluate.py
├── tests/
├── experiments/
│   ├── registry.md
│   └── results/
├── docs/
│   ├── mathematics.md
│   ├── architecture.md
│   └── research_report.md
├── .gitignore
└── LICENSE
```

Keep raw datasets, large checkpoints and secrets out of Git. Store artifact manifests and download instructions instead. Choose a code license and review dataset/model artifact redistribution terms separately.

## 8. Reading references

Read the relevant material alongside implementation; do not attempt to finish every paper before coding. These are foundational references, not a claim about the latest tooling.

| Topic | Resource |
|---|---|
| End-to-end language modeling | [Andrej Karpathy — nanoGPT](https://github.com/karpathy/nanoGPT) |
| Building from first principles | [Sebastian Raschka — LLMs from scratch](https://github.com/rasbt/LLMs-from-scratch) |
| Tokenizer implementation | [Karpathy — minBPE](https://github.com/karpathy/minbpe) |
| Transformer | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| Rotary embeddings | [RoFormer](https://arxiv.org/abs/2104.09864) |
| RMSNorm | [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) |
| Gated feed-forward networks | [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) |
| Grouped-query attention | [GQA](https://arxiv.org/abs/2305.13245) |
| Small-model training data | [TinyStories](https://arxiv.org/abs/2305.07759) |
| Modern model architecture | [Llama 2](https://arxiv.org/abs/2307.09288) |
| Scaling | [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) |
| Mac acceleration | [PyTorch MPS documentation](https://docs.pytorch.org/docs/stable/notes/mps.html) |

## 9. Definition of done

- [ ] Custom tokenizer trained from raw text and tested.
- [ ] Decoder-only transformer implemented without importing a pretrained architecture.
- [ ] Model trained from random initialization; validation results beat a meaningful baseline.
- [ ] Reproducible training, evaluation and generation commands documented in README.
- [ ] Model architecture and parameter counts explained with math and tensor shapes.
- [ ] Experiment curves, qualitative outputs and at least three controlled ablations published.
- [ ] KV-cache correctness and performance evaluated.
- [ ] Base checkpoint and tokenizer saved with provenance and limitations.
- [ ] Research report identifies what worked, what failed and what to investigate next.

## 10. First working session

1. Create the repository and copy this file as `ROADMAP.md`.
2. Set up PyTorch, pytest and device selection.
3. Download or prepare a small legally reusable text corpus and create document-level splits.
4. Implement a simple byte or character tokenizer and bigram model for debugging.
5. Run one training/evaluation experiment and log the result.
6. Commit the working baseline before implementing BPE or attention.

The central question throughout the project: **Why does this component exist, what happens if I remove it, and can I demonstrate its effect experimentally?**
