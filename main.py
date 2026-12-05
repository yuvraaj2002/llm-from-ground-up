"""Environment smoke check for the LLM-from-scratch project."""

import torch


def main() -> None:
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    x = torch.randn(2, 3, device=device)
    print(f"torch {torch.__version__}")
    print(f"device: {device}")
    print(f"sample tensor: {x.shape} on {x.device}")


if __name__ == "__main__":
    main()
