"""Print embedding input → output.

Run:
  uv run python tests/demo_embedding.py
"""

from __future__ import annotations

import torch

from mini_llm.config import BASE_VOCAB_SIZE, DEFAULT_MODEL
from mini_llm.embedding import TokenEmbedding
from mini_llm.tokenizer import BPETokenizer


def main() -> None:
    texts = [
        "Once upon a time",
        "The cat sat",
        "Hi",
    ]

    # Small toy tokenizer so the demo runs without a saved artifact.
    tok = BPETokenizer()
    tok.train(texts, vocab_size=BASE_VOCAB_SIZE + 16, show_progress=False)
    token_ids, attention_mask = tok.encode_batch(texts)

    emb = TokenEmbedding(
        vocab_size=tok.vocab_size,
        embed_dim=8,  # tiny E so printed vectors are readable
        init_std=DEFAULT_MODEL.embed_init_std,
    )
    embeddings = emb(token_ids)

    print("=" * 60)
    print("EMBEDDING DEMO")
    print("=" * 60)
    print(f"embedding: {emb}")
    print(f"weight table shape: {tuple(emb.weight.shape)}  (V, E)")
    print()

    print("--- pipeline: strings → token ids → embeddings ---")
    print(f"INPUT texts:              {texts}")
    print(f"INPUT  token_ids shape:   {tuple(token_ids.shape)}  (B, N)")
    print(f"OUTPUT embeddings shape:  {tuple(embeddings.shape)}  (B, N, E)")
    print()

    print("token_ids:")
    print(token_ids)
    print()
    print("attention_mask:")
    print(attention_mask)
    print()

    # Show first real token vector for each sequence (not PAD).
    print("first real token embedding per sequence (E=8):")
    for i in range(token_ids.shape[0]):
        n_real = int(attention_mask[i].sum().item())
        vec = embeddings[i, 0].detach()
        print(
            f"  seq {i}: id={token_ids[i, 0].item():3d}  "
            f"len={n_real}  vec={torch.round(vec, decimals=4).tolist()}"
        )


if __name__ == "__main__":
    main()
