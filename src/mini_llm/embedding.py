"""Token embedding lookup: token ids → dense vectors.

  Token ids (B, N) → Embedding lookup → Embeddings (B, N, E)

Trainable ``(V, E)`` table. Row ``i`` is the vector for token id ``i``.
Initialized randomly; updated by backprop. ``weight`` can later be tied as
the LM head (E → V).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mini_llm.config import DEFAULT_MODEL


class TokenEmbedding(nn.Module):
    """Lookup table from token ids to embedding vectors."""

    def __init__(
        self,
        vocab_size: int = DEFAULT_MODEL.vocab_size,
        embed_dim: int = DEFAULT_MODEL.embed_dim,
        *,
        init_std: float = DEFAULT_MODEL.embed_init_std,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be > 0, got {vocab_size}")
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {embed_dim}")

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.weight = nn.Parameter(torch.empty(vocab_size, embed_dim))
        self._init_std = init_std
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=self._init_std)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """``(B, N)`` token ids → ``(B, N, E)`` embeddings."""
        if token_ids.ndim != 2:
            raise ValueError(
                f"token_ids must have shape (B, N), got {tuple(token_ids.shape)}"
            )
        return self.weight[token_ids]

    def extra_repr(self) -> str:
        return f"vocab_size={self.vocab_size}, embed_dim={self.embed_dim}"
