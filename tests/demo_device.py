"""Print device selection.

Run:
  uv run python tests/demo_device.py
"""

from __future__ import annotations

import torch

from mini_llm.device import device_summary, get_device


def main() -> None:
    device = get_device()
    x = torch.randn(4, 4, device=device)
    y = x @ x

    print("=" * 60)
    print("DEVICE DEMO")
    print("=" * 60)
    print(f"INPUT:  prefer=None (auto)")
    print(f"OUTPUT: {device_summary(device)}")
    print(f"matmul on {device}: {tuple(x.shape)} @ {tuple(x.shape)} → {tuple(y.shape)}")


if __name__ == "__main__":
    main()
