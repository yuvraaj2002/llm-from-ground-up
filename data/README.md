# Data

Local datasets live under this directory and are gitignored (except this README).

| Path | Purpose |
|---|---|
| `raw/tinystories/` | TinyStories saved with Hugging Face `save_to_disk` |
| `cache/huggingface/` | HF download cache |
| `processed/` | Tokenized / windowed training artifacts (later) |

## Download TinyStories

Small debug subset via streaming (default: 10k train / 1k validation):

```bash
uv run python scripts/download_tinystories.py
```

Reload and print a summary without downloading:

```bash
uv run python scripts/download_tinystories.py --load-only
```

Full dataset (large; ~2M train stories):

```bash
uv run python scripts/download_tinystories.py --full --force
```

Source: [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories).
