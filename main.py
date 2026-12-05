"""Environment smoke check: confirm MPS on Apple Silicon."""

from __future__ import annotations

import torch

from mini_llm.device import device_summary, get_device


def main() -> None:
    device = get_device()  # prefers MPS on M3 Air
    x = torch.randn(2048, 2048, device=device)
    y = x @ x
    print(f"torch {torch.__version__}")
    print(device_summary(device))
    print(f"matmul ok: {tuple(y.shape)} mean={float(y.mean()):.4f}")


if __name__ == "__main__":
    main()
