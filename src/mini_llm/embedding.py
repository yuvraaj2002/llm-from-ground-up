"""Token embedding lookup: token ids → dense vectors.

Matches the architecture diagram step:
  Token ids (B, N) → Embedding lookup → Embeddings (B, N, E)

This is a trainable ``(V, E)`` table (not a multi-layer net). Row ``i`` is the
vector for token id ``i``. Weights are initialized randomly and updated by
backprop when the full network trains. The same ``weight`` matrix can later be
tied as the LM head (E → V).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Lookup table from token ids to embedding vectors.

    Args:
        vocab_size: ``V`` — number of token ids (rows in the table).
        embed_dim: ``E`` — width of each embedding vector.
        init_std: std of the normal init for ``weight`` (GPT-style default 0.02).
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        *,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be > 0, got {vocab_size}")
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {embed_dim}")

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        # Trainable (V, E) table — optimizers will update these during training.
        self.weight = nn.Parameter(torch.empty(vocab_size, embed_dim))
        self._init_std = init_std
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=self._init_std)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Look up embeddings for a batch of token ids.

        Args:
            token_ids: Integer tensor of shape ``(B, N)`` (padded batch).

        Returns:
            Float tensor of shape ``(B, N, E)``.
        """
        if token_ids.ndim != 2:
            raise ValueError(
                f"token_ids must have shape (B, N), got {tuple(token_ids.shape)}"
            )
        # Advanced indexing: each id selects its row from the (V, E) table.
        return self.weight[token_ids]

    def extra_repr(self) -> str:
        return f"vocab_size={self.vocab_size}, embed_dim={self.embed_dim}"
