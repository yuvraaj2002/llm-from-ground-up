"""Download TinyStories and persist train/validation splits to disk.

Default writes a small debug subset under data/raw/tinystories using
streaming (only the requested number of examples are materialized).
Pass --full for the complete Hugging Face splits (large download).

Examples:
  uv run python scripts/download_tinystories.py
  uv run python scripts/download_tinystories.py --max-train 5000 --max-validation 500
  uv run python scripts/download_tinystories.py --full
  uv run python scripts/download_tinystories.py --load-only
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "roneneldan/TinyStories"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "raw" / "tinystories"
DEFAULT_HF_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "huggingface"
DEFAULT_MAX_TRAIN = 10_000
DEFAULT_MAX_VALIDATION = 1_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directory for save_to_disk artifacts (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Download the full TinyStories train/validation splits",
    )
    parser.add_argument(
        "--max-train",
        type=int,
        default=DEFAULT_MAX_TRAIN,
        help=f"Train examples when not using --full (default: {DEFAULT_MAX_TRAIN})",
    )
    parser.add_argument(
        "--max-validation",
        type=int,
        default=DEFAULT_MAX_VALIDATION,
        help=(
            "Validation examples when not using --full "
            f"(default: {DEFAULT_MAX_VALIDATION})"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if output-dir already exists",
    )
    parser.add_argument(
        "--load-only",
        action="store_true",
        help="Only load and summarize an existing on-disk dataset",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=DEFAULT_HF_CACHE_DIR,
        help="Hugging Face datasets cache directory",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    """Resolve relative paths against the repo root, not the caller's cwd."""
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _take_streaming_split(
    split: str,
    limit: int,
    hf_cache_dir: Path,
) -> Dataset:
    print(f"Streaming {DATASET_ID} split={split!r} (taking {limit:,})...", flush=True)
    stream = load_dataset(
        DATASET_ID,
        split=split,
        streaming=True,
        cache_dir=str(hf_cache_dir),
    )
    rows = []
    for i, row in enumerate(islice(stream, limit), start=1):
        rows.append({"text": row["text"]})
        if i % 500 == 0 or i == limit:
            print(f"  {split}: collected {i:,}/{limit:,}", flush=True)
    return Dataset.from_list(rows)


def download_tinystories(
    *,
    full: bool,
    max_train: int,
    max_validation: int,
    hf_cache_dir: Path,
) -> DatasetDict:
    if full:
        print(f"Loading full {DATASET_ID} (this is large)...", flush=True)
        dataset = load_dataset(
            DATASET_ID,
            cache_dir=str(hf_cache_dir),
        )
        assert isinstance(dataset, DatasetDict)
        return dataset

    train = _take_streaming_split("train", max_train, hf_cache_dir)
    validation = _take_streaming_split("validation", max_validation, hf_cache_dir)
    return DatasetDict({"train": train, "validation": validation})


def write_manifest(
    output_dir: Path,
    dataset: DatasetDict,
    args: argparse.Namespace,
) -> Path:
    manifest = {
        "dataset_id": DATASET_ID,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "output_dir": str(output_dir.resolve()),
        "full_download": bool(args.full),
        "max_train": None if args.full else args.max_train,
        "max_validation": None if args.full else args.max_validation,
        "num_examples": {name: split.num_rows for name, split in dataset.items()},
        "features": {name: str(split.features) for name, split in dataset.items()},
        "hf_cache_dir": str(args.hf_cache_dir.resolve()),
    }
    path = output_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def summarize(dataset: DatasetDict) -> None:
    print("Loaded TinyStories from disk:", flush=True)
    for name, split in dataset.items():
        print(
            f"  {name}: {split.num_rows:,} examples, features={split.features}",
            flush=True,
        )
    sample = dataset["train"][0]["text"]
    preview = sample if len(sample) <= 200 else sample[:200] + "..."
    print("  train[0] preview:", flush=True)
    print(f"    {preview!r}", flush=True)


def main() -> None:
    args = parse_args()
    output_dir = resolve_path(args.output_dir)
    hf_cache_dir = resolve_path(args.hf_cache_dir)
    args.hf_cache_dir = hf_cache_dir

    if args.load_only:
        if not output_dir.exists():
            raise SystemExit(
                "No dataset found at "
                f"{output_dir}. Run without --load-only first:\n"
                "  uv run python scripts/download_tinystories.py"
            )
        dataset = load_from_disk(str(output_dir))
        assert isinstance(dataset, DatasetDict)
        summarize(dataset)
        return

    if output_dir.exists() and not args.force:
        print(f"Found existing dataset at {output_dir}", flush=True)
        dataset = load_from_disk(str(output_dir))
        assert isinstance(dataset, DatasetDict)
        summarize(dataset)
        print("Use --force to re-download and overwrite.", flush=True)
        return

    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = download_tinystories(
        full=args.full,
        max_train=args.max_train,
        max_validation=args.max_validation,
        hf_cache_dir=hf_cache_dir,
    )

    if output_dir.exists() and args.force:
        shutil.rmtree(output_dir)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving to {output_dir.resolve()}", flush=True)
    dataset.save_to_disk(str(output_dir))
    manifest_path = write_manifest(output_dir, dataset, args)
    summarize(dataset)
    print(f"Wrote manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
