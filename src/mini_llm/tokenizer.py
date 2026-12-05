"""Byte-level BPE tokenizer trained from scratch.

Layout of the vocabulary (fixed):
  0     <pad>
  1     <bos>
  2     <eos>
  3..258  raw UTF-8 bytes (256 ids)
  259..   learned merges

Training only looks at the train-split text. Special tokens are reserved
up front and are never produced by the merge loop.

BPE training is CPU-only (pair counting / rewriting). MPS does not help.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator

from tqdm import tqdm

SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>")
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = len(SPECIAL_TOKENS)  # 3
NUM_BYTE_TOKENS = 256
BASE_VOCAB_SIZE = BYTE_OFFSET + NUM_BYTE_TOKENS  # 259

# Document boundary inside the flat training stream. Never merged.
_SEP = -1


def _bytes_to_ids(text: str) -> list[int]:
    """UTF-8 bytes → initial token ids (no merges applied)."""
    return [b + BYTE_OFFSET for b in text.encode("utf-8")]


def _flatten_with_sep(sequences: list[list[int]]) -> list[int]:
    """Join stories into one stream with SEP between docs."""
    flat: list[int] = []
    for i, ids in enumerate(sequences):
        if i:
            flat.append(_SEP)
        flat.extend(ids)
    return flat


def _count_pairs(ids: list[int]) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for a, b in zip(ids, ids[1:]):
        if a == _SEP or b == _SEP:
            continue
        counts[a, b] += 1
    return counts


def _merge_pair_update_counts(
    ids: list[int],
    pair: tuple[int, int],
    new_id: int,
    counts: dict[tuple[int, int], int],
) -> list[int]:
    """Left-to-right non-overlapping merge + incremental pair-count updates.

    Avoids a full O(n) recount after every merge (the old bottleneck).
    """
    a, b = pair
    counts[pair] = 0
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            left = out[-1] if out else None
            right = ids[i + 2] if i + 2 < n else None

            if left is not None and left != _SEP and a != _SEP:
                key = (left, a)
                if key in counts:
                    counts[key] -= 1
            if right is not None and b != _SEP and right != _SEP:
                key = (b, right)
                if key in counts:
                    counts[key] -= 1

            if left is not None and left != _SEP:
                counts[left, new_id] += 1
            if right is not None and right != _SEP:
                counts[new_id, right] += 1

            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Trainable byte-level BPE with encode / decode / save / load."""

    def __init__(
        self,
        merges: list[tuple[int, int]] | None = None,
        vocab: dict[int, bytes] | None = None,
    ) -> None:
        self.merges: list[tuple[int, int]] = list(merges or [])
        # rank: earlier merge = lower rank = higher priority at encode time
        self.merge_ranks: dict[tuple[int, int], int] = {
            pair: i for i, pair in enumerate(self.merges)
        }
        self.vocab: dict[int, bytes] = vocab if vocab is not None else self._build_base_vocab()
        self.id_to_token: dict[int, str] = {
            PAD_ID: "<pad>",
            BOS_ID: "<bos>",
            EOS_ID: "<eos>",
        }
        self.token_to_id: dict[str, int] = {v: k for k, v in self.id_to_token.items()}

    @staticmethod
    def _build_base_vocab() -> dict[int, bytes]:
        vocab: dict[int, bytes] = {
            PAD_ID: b"<pad>",
            BOS_ID: b"<bos>",
            EOS_ID: b"<eos>",
        }
        for b in range(NUM_BYTE_TOKENS):
            vocab[BYTE_OFFSET + b] = bytes([b])
        return vocab

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def bos_id(self) -> int:
        return BOS_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    # ------------------------------------------------------------------ train

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int,
        *,
        show_progress: bool = True,
    ) -> None:
        """Learn merges from raw strings until `vocab_size` is reached."""
        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size must be >= {BASE_VOCAB_SIZE} "
                f"(specials + 256 bytes), got {vocab_size}"
            )

        sequences = [_bytes_to_ids(t) for t in texts if t]
        if not sequences:
            raise ValueError("No training texts provided")

        self.vocab = self._build_base_vocab()
        self.merges = []
        self.merge_ranks = {}

        # One flat stream + incremental pair counts (CPU). Much faster than
        # rescanning every story after each merge.
        ids = _flatten_with_sep(sequences)
        counts = _count_pairs(ids)

        n_merges = vocab_size - BASE_VOCAB_SIZE
        iterator: Iterator[int] = range(n_merges)
        if show_progress:
            iterator = tqdm(iterator, desc="BPE merges", unit="merge")

        for _ in iterator:
            best_pair = None
            best_count = 1
            for pair, count in counts.items():
                if count > best_count:
                    best_pair, best_count = pair, count
            if best_pair is None:
                break

            new_id = BASE_VOCAB_SIZE + len(self.merges)
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = len(self.merges) - 1
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            ids = _merge_pair_update_counts(ids, best_pair, new_id, counts)

            # Drop dead entries occasionally so max(...) stays cheap
            if len(self.merges) % 500 == 0:
                counts = defaultdict(
                    int, {p: c for p, c in counts.items() if c > 0}
                )

    # ---------------------------------------------------------------- encode

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Map a string to token ids using learned merges."""
        ids = _bytes_to_ids(text)

        # Greedy: always merge the adjacent pair with the lowest merge rank.
        while len(ids) >= 2:
            pairs = list(zip(ids, ids[1:]))
            ranked = [
                (self.merge_ranks[p], i)
                for i, p in enumerate(pairs)
                if p in self.merge_ranks
            ]
            if not ranked:
                break
            _, i = min(ranked)
            new_id = BASE_VOCAB_SIZE + self.merge_ranks[pairs[i]]
            ids = ids[:i] + [new_id] + ids[i + 2 :]

        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def decode(self, ids: Iterable[int], *, skip_special: bool = True) -> str:
        """Map token ids back to a UTF-8 string."""
        chunks: list[bytes] = []
        for tid in ids:
            if skip_special and tid in (PAD_ID, BOS_ID, EOS_ID):
                continue
            piece = self.vocab.get(int(tid))
            if piece is None:
                continue
            if tid in (PAD_ID, BOS_ID, EOS_ID):
                chunks.append(piece)
            else:
                chunks.append(piece)
        return b"".join(chunks).decode("utf-8", errors="replace")

    # ------------------------------------------------------------- save/load

    def save(self, path: str | Path) -> Path:
        """Write tokenizer artifacts as a single JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        vocab_hex = {str(k): v.hex() for k, v in self.vocab.items()}
        payload = {
            "version": 1,
            "special_tokens": list(SPECIAL_TOKENS),
            "byte_offset": BYTE_OFFSET,
            "base_vocab_size": BASE_VOCAB_SIZE,
            "vocab_size": self.vocab_size,
            "merges": [list(p) for p in self.merges],
            "vocab_hex": vocab_hex,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        merges = [tuple(p) for p in payload["merges"]]
        vocab = {int(k): bytes.fromhex(v) for k, v in payload["vocab_hex"].items()}
        return cls(merges=merges, vocab=vocab)

    def summary(self) -> str:
        return (
            f"BPETokenizer(vocab_size={self.vocab_size}, "
            f"merges={len(self.merges)}, "
            f"specials={list(SPECIAL_TOKENS)})"
        )
