"""Shared config: tokenizer layout + model hyperparameters.

Change defaults here — modules import from this file instead of
scattering magic numbers across the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Tokenizer vocabulary layout (fixed ids)
# ---------------------------------------------------------------------------
SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<bos>", "<eos>")
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = len(SPECIAL_TOKENS)  # 3
NUM_BYTE_TOKENS = 256
BASE_VOCAB_SIZE = BYTE_OFFSET + NUM_BYTE_TOKENS  # 259


# ---------------------------------------------------------------------------
# Model hyperparameters (target ~11M decoder)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 4096
    embed_dim: int = 384
    context_length: int = 512
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2
    ffn_dim: int = 1024
    embed_init_std: float = 0.02
    rms_norm_eps: float = 1e-5


DEFAULT_MODEL = ModelConfig()
