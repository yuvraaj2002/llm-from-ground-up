"""Print RMSNorm input → output.

Run:
  uv run python tests/demo_rms_norm.py
"""

from __future__ import annotations

import torch

from mini_llm.rms_norm import RMSNorm


def _rms(v: torch.Tensor) -> float:
    return float(v.detach().pow(2).mean().sqrt())


def main() -> None:
    torch.manual_seed(0)
    b, n, e = 2, 3, 4
    x = torch.tensor(
        [
            [[2.0, 0.0, -2.0, 0.0], [4.0, 4.0, 4.0, 4.0], [0.1, -0.2, 0.3, -0.4]],
            [[1.0, 1.0, 1.0, 1.0], [10.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        ]
    )

    norm = RMSNorm(embed_dim=e, eps=1e-5)
    y = norm(x)

    print("=" * 60)
    print("RMSNorm DEMO")
    print("=" * 60)
    print(f"module: {norm}")
    print(f"γ (weight): {norm.weight.detach().tolist()}")
    print()
    print(f"INPUT  shape: {tuple(x.shape)}  (B, N, E)")
    print(f"OUTPUT shape: {tuple(y.shape)}  (B, N, E)")
    print()
    print("INPUT x:")
    print(x)
    print()
    print("OUTPUT y = RMSNorm(x):")
    print(torch.round(y.detach(), decimals=4))
    print()
    print("per-token RMS before → after (expect after ≈ 1 when γ=1):")
    for bi in range(b):
        for ni in range(n):
            before = _rms(x[bi, ni])
            after = _rms(y[bi, ni])
            print(
                f"  [{bi},{ni}]  rms_in={before:.4f}  rms_out={after:.4f}  "
                f"vec_out={torch.round(y[bi, ni].detach(), decimals=4).tolist()}"
            )


if __name__ == "__main__":
    main()
