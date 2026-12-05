"""Unit tests for TokenEmbedding."""

from __future__ import annotations

import torch

from mini_llm.config import DEFAULT_MODEL
from mini_llm.embedding import TokenEmbedding


def test_forward_shape_b_n_to_b_n_e() -> None:
    vocab_size, embed_dim = 64, 16
    emb = TokenEmbedding(vocab_size, embed_dim)
    token_ids = torch.tensor(
        [
            [12, 7, 44, 3, 15, 5],
            [8, 22, 15, 0, 0, 0],
            [4, 33, 9, 18, 0, 0],
            [61, 2, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    out = emb(token_ids)
    assert out.shape == (4, 6, embed_dim)


def test_default_config_dims() -> None:
    emb = TokenEmbedding()
    assert emb.vocab_size == DEFAULT_MODEL.vocab_size
    assert emb.embed_dim == DEFAULT_MODEL.embed_dim
    assert emb.weight.shape == (
        DEFAULT_MODEL.vocab_size,
        DEFAULT_MODEL.embed_dim,
    )


def test_weight_is_trainable_parameter() -> None:
    emb = TokenEmbedding(32, 8)
    assert isinstance(emb.weight, torch.nn.Parameter)
    assert emb.weight.requires_grad

    token_ids = torch.randint(0, 32, (2, 5))
    loss = emb(token_ids).sum()
    loss.backward()
    assert emb.weight.grad is not None
    assert emb.weight.grad.abs().sum().item() > 0


def test_lookup_selects_correct_row() -> None:
    emb = TokenEmbedding(10, 4)
    with torch.no_grad():
        emb.weight.zero_()
        emb.weight[3] = torch.tensor([1.0, 2.0, 3.0, 4.0])

    out = emb(torch.tensor([[3, 0]], dtype=torch.long))
    assert torch.equal(out[0, 0], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.equal(out[0, 1], torch.zeros(4))
