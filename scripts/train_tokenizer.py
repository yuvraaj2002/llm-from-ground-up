"""Train a byte-level BPE tokenizer on TinyStories train text.

BPE training is CPU-only (pair counting). MPS / GPU does not speed this up.

Examples:
  uv run python scripts/train_tokenizer.py                 # vocab 4096 on 2000 stories (~few min)
  uv run python scripts/train_tokenizer.py --all-texts     # use full train split (much slower)
  uv run python scripts/train_tokenizer.py --demo-only     # load saved tokenizer and print round-trips
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from datasets import load_from_disk

from mini_llm.config import BASE_VOCAB_SIZE, DEFAULT_MODEL
from mini_llm.tokenizer import BPETokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "tinystories"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed" / "tokenizer"
DEFAULT_VOCAB_SIZE = DEFAULT_MODEL.vocab_size
DEFAULT_MAX_TEXTS = 2000  # enough for TinyStories BPE; full split is optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"TinyStories save_to_disk dir (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Where to write tokenizer.json (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=DEFAULT_VOCAB_SIZE,
        help=f"Final vocab size including specials+bytes (default: {DEFAULT_VOCAB_SIZE})",
    )
    parser.add_argument(
        "--max-texts",
        type=int,
        default=DEFAULT_MAX_TEXTS,
        help=f"Cap on train stories used for BPE (default: {DEFAULT_MAX_TEXTS})",
    )
    parser.add_argument(
        "--all-texts",
        action="store_true",
        help="Use the full train split (slow; overrides --max-texts)",
    )
    parser.add_argument(
        "--demo-only",
        action="store_true",
        help="Load an existing tokenizer and print encode/decode demos",
    )
    return parser.parse_args()


def _iter_train_texts(data_dir: Path, max_texts: int | None) -> list[str]:
    if not data_dir.exists():
        raise FileNotFoundError(
            f"No dataset at {data_dir}. "
            "Run: uv run python scripts/download_tinystories.py"
        )
    ds = load_from_disk(str(data_dir))
    if "train" not in ds:
        raise KeyError(f"Expected a 'train' split in {data_dir}")
    texts = ds["train"]["text"]
    if max_texts is not None:
        texts = texts[:max_texts]
    return list(texts)


def _round_trip_checks(tok: BPETokenizer) -> None:
    samples = [
        "Once upon a time, there was a little girl.",
        "Hello, world! 123",
        "unicode: café — naïve",
        "emoji: 😀🚀",
    ]
    print("\nRound-trip checks:")
    for s in samples:
        ids = tok.encode(s, add_bos=True, add_eos=True)
        back = tok.decode(ids)
        ok = back == s
        print(f"  {'OK' if ok else 'FAIL'}: {s!r}")
        print(f"       ids({len(ids)}): {ids[:24]}{'...' if len(ids) > 24 else ''}")
        if not ok:
            print(f"       decoded: {back!r}")


def _write_manifest(out_dir: Path, tok: BPETokenizer, n_texts: int, vocab_size: int) -> None:
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "vocab_size_requested": vocab_size,
        "vocab_size_actual": tok.vocab_size,
        "num_merges": len(tok.merges),
        "base_vocab_size": BASE_VOCAB_SIZE,
        "num_train_texts": n_texts,
        "tokenizer_file": "tokenizer.json",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    out_path = args.output_dir / "tokenizer.json"

    if args.demo_only:
        if not out_path.exists():
            raise FileNotFoundError(
                f"No tokenizer at {out_path}. Train one first without --demo-only."
            )
        tok = BPETokenizer.load(out_path)
        print(tok.summary())
        _round_trip_checks(tok)
        return

    if args.vocab_size < BASE_VOCAB_SIZE:
        raise SystemExit(
            f"--vocab-size must be >= {BASE_VOCAB_SIZE} "
            f"(got {args.vocab_size})"
        )

    max_texts = None if args.all_texts else args.max_texts
    texts = _iter_train_texts(args.data_dir, max_texts)
    print(f"Training BPE on {len(texts):,} train stories → vocab_size={args.vocab_size}")

    tok = BPETokenizer()
    tok.train(texts, vocab_size=args.vocab_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tok.save(out_path)
    _write_manifest(args.output_dir, tok, len(texts), args.vocab_size)

    print(f"\nSaved {tok.summary()}")
    print(f"  → {out_path}")
    _round_trip_checks(tok)


if __name__ == "__main__":
    main()
