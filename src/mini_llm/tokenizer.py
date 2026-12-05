"""Byte-level BPE tokenizer: text ↔ token ids.

Vocabulary layout (see ``mini_llm.config``):
  0 <pad> · 1 <bos> · 2 <eos> · 3..258 bytes · 259.. merges

Training is CPU-only (pair counting). MPS does not help.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import torch
from tqdm import tqdm

from mini_llm import bpe
from mini_llm.config import (
    BASE_VOCAB_SIZE,
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    NUM_BYTE_TOKENS,
    PAD_ID,
    SPECIAL_TOKENS,
)

# Re-export config ids so callers can do: from mini_llm.tokenizer import PAD_ID
__all__ = [
    "BPETokenizer",
    "BASE_VOCAB_SIZE",
    "BOS_ID",
    "EOS_ID",
    "PAD_ID",
    "SPECIAL_TOKENS",
]


class BPETokenizer:
    """Trainable byte-level BPE with encode / decode / save / load."""

    def __init__(
        self,
        merges: list[tuple[int, int]] | None = None,
        vocab: dict[int, bytes] | None = None,
    ) -> None:
        self.merges = list(merges or [])
        self.merge_ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = vocab if vocab is not None else self._build_base_vocab()

    # ------------------------------------------------------------------ setup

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

    # ----------------------------------------------------------------- train

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int,
        *,
        show_progress: bool = True,
    ) -> None:
        """Learn merges from raw strings until ``vocab_size`` is reached."""
        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size must be >= {BASE_VOCAB_SIZE}, got {vocab_size}"
            )

        sequences = [bpe.bytes_to_ids(t) for t in texts if t]
        if not sequences:
            raise ValueError("No training texts provided")

        self.vocab = self._build_base_vocab()
        self.merges = []
        self.merge_ranks = {}

        ids = bpe.flatten_with_sep(sequences)
        counts = bpe.count_pairs(ids)

        n_merges = vocab_size - BASE_VOCAB_SIZE
        steps: Iterator[int] = range(n_merges)
        if show_progress:
            steps = tqdm(steps, desc="BPE merges", unit="merge")

        for _ in steps:
            best_pair, best_count = None, 1
            for pair, count in counts.items():
                if count > best_count:
                    best_pair, best_count = pair, count
            if best_pair is None:
                break

            new_id = BASE_VOCAB_SIZE + len(self.merges)
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = len(self.merges) - 1
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            ids = bpe.merge_pair(ids, best_pair, new_id, counts)

            if len(self.merges) % 500 == 0:
                counts = defaultdict(int, {p: c for p, c in counts.items() if c > 0})

    # ---------------------------------------------------------------- encode

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Map one string → token ids."""
        ids = bpe.bytes_to_ids(text)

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

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch of strings → padded token ids ``(B, N)`` + attention mask.

        Shorter sequences are padded with ``PAD_ID``. Mask is ``1`` = real,
        ``0`` = PAD. Optional ``max_length`` truncates from the right.
        """
        if not texts:
            raise ValueError("texts must be a non-empty batch of strings")
        if max_length is not None and max_length <= 0:
            raise ValueError(f"max_length must be > 0, got {max_length}")

        sequences = [
            self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts
        ]
        if max_length is not None:
            sequences = [ids[:max_length] for ids in sequences]

        b = len(sequences)
        n = max(len(ids) for ids in sequences)
        token_ids = torch.full((b, n), PAD_ID, dtype=torch.long)
        attention_mask = torch.zeros((b, n), dtype=torch.long)

        for i, ids in enumerate(sequences):
            if not ids:
                continue
            token_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, : len(ids)] = 1

        return token_ids, attention_mask

    def decode(self, ids: Iterable[int], *, skip_special: bool = True) -> str:
        """Map token ids → UTF-8 string."""
        specials = {PAD_ID, BOS_ID, EOS_ID}
        chunks: list[bytes] = []
        for tid in ids:
            tid = int(tid)
            if skip_special and tid in specials:
                continue
            piece = self.vocab.get(tid)
            if piece is not None:
                chunks.append(piece)
        return b"".join(chunks).decode("utf-8", errors="replace")

    # ------------------------------------------------------------ save/load

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "special_tokens": list(SPECIAL_TOKENS),
            "byte_offset": BYTE_OFFSET,
            "base_vocab_size": BASE_VOCAB_SIZE,
            "vocab_size": self.vocab_size,
            "merges": [list(p) for p in self.merges],
            "vocab_hex": {str(k): v.hex() for k, v in self.vocab.items()},
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [tuple(p) for p in payload["merges"]]
        vocab = {int(k): bytes.fromhex(v) for k, v in payload["vocab_hex"].items()}
        return cls(merges=merges, vocab=vocab)

    def summary(self) -> str:
        return (
            f"BPETokenizer(vocab_size={self.vocab_size}, "
            f"merges={len(self.merges)}, "
            f"specials={list(SPECIAL_TOKENS)})"
        )

    def __repr__(self) -> str:
        return (
            f"BPETokenizer(vocab_size={self.vocab_size}, "
            f"merges={len(self.merges)})"
        )
