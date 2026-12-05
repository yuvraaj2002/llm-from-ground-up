"""RMSNorm: stabilize each token's feature vector.

  (B, N, E) → RMSNorm → (B, N, E)

Per-token over the last dim ``E`` (not across batch or sequence):

  y_i = x_i / sqrt(mean_j(x_j^2) + eps) * γ_i

``weight`` is the learnable scale γ (init all ones). Used as Pre-RMSNorm
before attention / FFN inside each decoder block.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mini_llm.config import DEFAULT_MODEL


class RMSNorm(nn.Module):
    """Root-mean-square layer norm with learnable scale γ."""

    def __init__(
        self,
        embed_dim: int = DEFAULT_MODEL.embed_dim,
        *,
        eps: float = DEFAULT_MODEL.rms_norm_eps,
    ) -> None:
        super().__init__()
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {embed_dim}")
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")

        self.embed_dim = embed_dim
        self.eps = eps
        # Learnable scale γ — one value per feature dim.
        self.weight = nn.Parameter(torch.ones(embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, N, E)`` → ``(B, N, E)`` after RMSNorm."""
        if x.ndim != 3:
            raise ValueError(f"x must have shape (B, N, E), got {tuple(x.shape)}")
        if x.shape[-1] != self.embed_dim:
            raise ValueError(
                f"last dim must be embed_dim={self.embed_dim}, got {x.shape[-1]}"
            )

        # mean(x^2) over E, keep dims for broadcast → (B, N, 1)
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight

    def extra_repr(self) -> str:
        return f"embed_dim={self.embed_dim}, eps={self.eps}"
