"""Unit tests for RMSNorm."""

from __future__ import annotations

import torch

from mini_llm.config import DEFAULT_MODEL
from mini_llm.rms_norm import RMSNorm


def test_forward_shape_unchanged() -> None:
    norm = RMSNorm(embed_dim=8)
    x = torch.randn(2, 5, 8)
    y = norm(x)
    assert y.shape == (2, 5, 8)


def test_default_config_dims() -> None:
    norm = RMSNorm()
    assert norm.embed_dim == DEFAULT_MODEL.embed_dim
    assert norm.eps == DEFAULT_MODEL.rms_norm_eps
    assert norm.weight.shape == (DEFAULT_MODEL.embed_dim,)


def test_gamma_initialized_to_ones() -> None:
    norm = RMSNorm(embed_dim=16)
    assert torch.allclose(norm.weight, torch.ones(16))


def test_rms_near_one_when_gamma_is_ones() -> None:
    """With γ=1, each token vector should have RMS ≈ 1 (up to eps)."""
    torch.manual_seed(0)
    norm = RMSNorm(embed_dim=32, eps=1e-5)
    x = torch.randn(3, 4, 32) * 5.0  # deliberately large scale
    y = norm(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_gamma_scales_features() -> None:
    norm = RMSNorm(embed_dim=4, eps=1e-5)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([1.0, 2.0, 0.5, 1.0]))

    x = torch.ones(1, 1, 4)
    y = norm(x)
    # All features equal → after norm each is 1 before γ, then × γ.
    assert torch.allclose(y[0, 0], torch.tensor([1.0, 2.0, 0.5, 1.0]), atol=1e-5)


def test_weight_is_trainable() -> None:
    norm = RMSNorm(embed_dim=8)
    x = torch.randn(2, 3, 8)
    loss = norm(x).sum()
    loss.backward()
    assert norm.weight.grad is not None
    assert norm.weight.grad.abs().sum().item() > 0
