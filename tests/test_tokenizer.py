"""Smoke tests for the byte-level BPE tokenizer."""

from __future__ import annotations

from pathlib import Path

from mini_llm.tokenizer import BASE_VOCAB_SIZE, BOS_ID, EOS_ID, PAD_ID, BPETokenizer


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
