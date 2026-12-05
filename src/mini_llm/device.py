"""Device selection for Apple Silicon first.

Preference order: MPS (M-series) → CUDA → CPU.
Tokenizer / BPE training stays on CPU (pure Python, no tensors).
All model + training tensor work should go through `get_device()`.
"""

from __future__ import annotations

import torch


def get_device(prefer: str | None = None) -> torch.device:
    """Return the best available torch device.

    Args:
        prefer: Optional force override: "mps" | "cuda" | "cpu".
                If the preferred backend is unavailable, raises RuntimeError.
    """
    if prefer is not None:
        prefer = prefer.lower()
        if prefer == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS requested but not available")
            return torch.device("mps")
        if prefer == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but not available")
            return torch.device("cuda")
        if prefer == "cpu":
            return torch.device("cpu")
        raise ValueError(f"Unknown device prefer={prefer!r}")

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_summary(device: torch.device | None = None) -> str:
    """Human-readable one-liner for logs / smoke checks."""
    device = device or get_device()
    parts = [
        f"device={device}",
        f"mps_built={torch.backends.mps.is_built()}",
        f"mps_available={torch.backends.mps.is_available()}",
        f"cuda_available={torch.cuda.is_available()}",
    ]
    return ", ".join(parts)
