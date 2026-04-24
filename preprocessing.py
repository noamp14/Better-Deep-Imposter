"""Hebrew text preprocessing per Phase A Section 3.1.1.

Strips Niqqud (vowel signs) and Teamim (cantillation marks) to leave only
the consonantal skeleton, then partitions token sequences into equal-length
batches for the Deep Impostor pipeline.
"""

from __future__ import annotations

import re
from typing import List

import torch

from utils import HEBREW_DIACRITICS


def clean_hebrew(text: str) -> str:
    """Remove Niqqud and Teamim from Hebrew text.

    Deletes the entire Unicode block U+0591..U+05C7, which covers cantillation
    marks and vowel points. Consonants (U+05D0..U+05EA) and whitespace are
    preserved. Trailing whitespace is stripped; internal whitespace is not
    collapsed here — let the caller decide whether to normalize further.
    """
    return re.sub(HEBREW_DIACRITICS, "", text).strip()


def normalize_whitespace(text: str) -> str:
    """Collapse all runs of whitespace (incl. newlines) into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def chunk_tokens(tokens: List[int], chunk_size: int) -> List[List[int]]:
    """Partition a token list into consecutive fixed-size chunks.

    Drops any trailing partial chunk so every returned chunk has exactly
    `chunk_size` tokens. Matches the Shakespeare paper's Eq. (1), which
    omits the final short segment.
    """
    n_full = len(tokens) // chunk_size
    return [tokens[i * chunk_size:(i + 1) * chunk_size] for i in range(n_full)]


def group_batches_to_chunks(batches: list, k: int) -> list:
    """Group consecutive batches into chunks of k batches each.

    Shakespeare-paper two-unit structure: the signal is constructed by
    grouping every k consecutive batches and averaging their per-batch
    scores. This helper handles the grouping; the averaging happens at
    the caller (signal construction) because the per-batch scores are
    only known after the JSD comparison.

    Parameters
    ----------
    batches :
        A list of arbitrary per-batch items (scores, embeddings, indices,
        etc.). Type-agnostic — any ordered sequence works.
    k :
        Number of batches per chunk (typically 5 in our setup).

    Returns
    -------
    List of chunks. Each chunk is a list of k items, taken contiguously
    from `batches`. Any trailing partial chunk is dropped, matching the
    Shakespeare paper's Eq. (1) which omits the short final segment.

    Examples
    --------
    >>> group_batches_to_chunks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], k=3)
    [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    n_chunks = len(batches) // k
    return [batches[i * k : (i + 1) * k] for i in range(n_chunks)]


def pad_and_mask(
    chunk: List[int],
    chunk_size: int,
    pad_id: int = 0,
) -> dict:
    """Pad a (possibly short) chunk to fixed length and build its attention mask.

    Returns a dict with `input_ids` and `attention_mask` as CPU tensors of
    shape (chunk_size,). The caller is responsible for moving to device and
    adding a batch dimension.
    """
    pad_len = chunk_size - len(chunk)
    if pad_len < 0:
        raise ValueError(
            f"chunk length {len(chunk)} exceeds chunk_size {chunk_size}"
        )
    input_ids = torch.tensor(chunk + [pad_id] * pad_len, dtype=torch.long)
    attention_mask = torch.tensor(
        [1] * len(chunk) + [0] * pad_len, dtype=torch.long
    )
    return {"input_ids": input_ids, "attention_mask": attention_mask}