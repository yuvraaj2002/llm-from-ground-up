"""Unit tests for BPETokenizer."""

from __future__ import annotations

from pathlib import Path

from mini_llm.config import BASE_VOCAB_SIZE, BOS_ID, EOS_ID, PAD_ID
from mini_llm.tokenizer import BPETokenizer


def test_train_encode_decode_roundtrip(tmp_path: Path) -> None:
    texts = [
        "Once upon a time there was a cat.",
        "The cat sat on the mat.",
        "Once upon a time the dog ran.",
    ]
    tok = BPETokenizer()
    tok.train(texts, vocab_size=BASE_VOCAB_SIZE + 32, show_progress=False)

    sample = "Once upon a time there was a cat."
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == BOS_ID
    assert ids[-1] == EOS_ID
    assert tok.decode(ids) == sample

    path = tmp_path / "tokenizer.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode(sample) == tok.encode(sample)
    assert loaded.decode(ids) == sample


def test_special_token_ids() -> None:
    tok = BPETokenizer()
    assert tok.pad_id == PAD_ID
    assert tok.bos_id == BOS_ID
    assert tok.eos_id == EOS_ID
    assert tok.vocab_size == BASE_VOCAB_SIZE


def test_encode_batch_pads_to_max_length_in_batch() -> None:
    tok = BPETokenizer()
    texts = ["hi", "hello", "a"]
    token_ids, attention_mask = tok.encode_batch(texts)

    assert token_ids.ndim == 2
    assert token_ids.shape == attention_mask.shape
    b, n = token_ids.shape
    assert b == 3
    lengths = [len(tok.encode(t)) for t in texts]
    assert n == max(lengths)

    for i, length in enumerate(lengths):
        assert attention_mask[i, :length].tolist() == [1] * length
        if length < n:
            assert attention_mask[i, length:].tolist() == [0] * (n - length)
            assert token_ids[i, length:].tolist() == [PAD_ID] * (n - length)


def test_encode_batch_respects_max_length_and_specials() -> None:
    tok = BPETokenizer()
    texts = ["abcdef", "ab"]
    token_ids, attention_mask = tok.encode_batch(
        texts, add_bos=True, add_eos=True, max_length=4
    )
    assert token_ids.shape == (2, 4)
    assert token_ids[0, 0].item() == BOS_ID
    assert attention_mask.sum().item() == 8
