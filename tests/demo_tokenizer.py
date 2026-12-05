"""Print tokenizer input → output.

Run:
  uv run python tests/demo_tokenizer.py
"""

from __future__ import annotations

from mini_llm.config import BASE_VOCAB_SIZE
from mini_llm.tokenizer import BPETokenizer


def main() -> None:
    texts = [
        "Once upon a time",
        "The cat sat",
        "Hi",
    ]

    tok = BPETokenizer()
    tok.train(texts, vocab_size=BASE_VOCAB_SIZE + 16, show_progress=False)

    print("=" * 60)
    print("TOKENIZER DEMO")
    print("=" * 60)
    print(f"tokenizer: {tok}")
    print()

    # --- single string ---
    sample = texts[0]
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    print("--- encode (one string) ---")
    print(f"INPUT:  {sample!r}")
    print(f"OUTPUT: {ids}")
    print(f"DECODE: {tok.decode(ids)!r}")
    print()

    # --- batch ---
    token_ids, attention_mask = tok.encode_batch(texts, add_bos=True, add_eos=True)
    print("--- encode_batch (list of strings) ---")
    print(f"INPUT:  {texts}")
    print(f"OUTPUT token_ids shape:      {tuple(token_ids.shape)}  (B, N)")
    print(f"OUTPUT attention_mask shape: {tuple(attention_mask.shape)}")
    print()
    print("token_ids:")
    print(token_ids)
    print()
    print("attention_mask (1=real, 0=PAD):")
    print(attention_mask)
    print()
    for i, text in enumerate(texts):
        row = token_ids[i][attention_mask[i].bool()].tolist()
        print(f"  row {i} decode: {tok.decode(row)!r}  ← from {text!r}")


if __name__ == "__main__":
    main()
