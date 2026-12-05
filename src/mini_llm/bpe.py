"""Low-level byte-level BPE helpers (pair count + merge).

Used only by ``BPETokenizer.train`` / ``encode``. Not part of the public API.
"""

from __future__ import annotations

from collections import defaultdict

from mini_llm.config import BYTE_OFFSET

# Document boundary inside the flat training stream. Never merged.
SEP = -1


def bytes_to_ids(text: str) -> list[int]:
    """UTF-8 bytes → initial token ids (no merges applied)."""
    return [b + BYTE_OFFSET for b in text.encode("utf-8")]


def flatten_with_sep(sequences: list[list[int]]) -> list[int]:
    """Join sequences into one stream with SEP between docs."""
    flat: list[int] = []
    for i, ids in enumerate(sequences):
        if i:
            flat.append(SEP)
        flat.extend(ids)
    return flat


def count_pairs(ids: list[int]) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for a, b in zip(ids, ids[1:]):
        if a == SEP or b == SEP:
            continue
        counts[a, b] += 1
    return counts


def merge_pair(
    ids: list[int],
    pair: tuple[int, int],
    new_id: int,
    counts: dict[tuple[int, int], int],
) -> list[int]:
    """Left-to-right non-overlapping merge + incremental pair-count updates."""
    a, b = pair
    counts[pair] = 0
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            left = out[-1] if out else None
            right = ids[i + 2] if i + 2 < n else None

            if left is not None and left != SEP and a != SEP:
                key = (left, a)
                if key in counts:
                    counts[key] -= 1
            if right is not None and b != SEP and right != SEP:
                key = (b, right)
                if key in counts:
                    counts[key] -= 1

            if left is not None and left != SEP:
                counts[left, new_id] += 1
            if right is not None and right != SEP:
                counts[new_id, right] += 1

            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
