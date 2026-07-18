"""Hebrew text preprocessing per Phase A Section 3.1.1.

Strips Niqqud (vowel signs) and Teamim (cantillation marks) to leave only
the consonantal skeleton, then partitions token sequences into equal-length
batches for the Deep Impostor pipeline.
"""

from __future__ import annotations

import html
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
    return re.sub(HEBREW_DIACRITICS, "", html.unescape(text)).strip()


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
    """Group consecutive batches into non-overlapping chunks of k batches each.

    Shakespeare-paper two-unit structure: the signal is constructed by
    grouping every k consecutive batches and averaging their per-batch
    scores. This helper handles the grouping; the averaging happens at
    the caller (signal construction) because the per-batch scores are
    only known after the JSD comparison.

    Used for **training and impostor profiling** where non-overlapping
    chunks are required for a clean train/test split. For Torah signal
    generation use ``sliding_window_chunks`` instead (5× higher resolution).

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


def sliding_window_chunks(batches: list, k: int, stride: int = 1) -> list:
    """Overlapping sliding-window grouping of batches.

    Produces ~k× more windows than ``group_batches_to_chunks`` at stride=1,
    yielding a continuous, high-resolution stylometric signal where the
    i-th window covers batches[i : i+k].

    Used for **Torah signal generation, pair plots, and Isolation Forest
    timelines** to pinpoint exact batch-level stylistic transitions rather
    than averaging over coarse non-overlapping blocks.

    Parameters
    ----------
    batches :
        A list of arbitrary per-batch items.  Type-agnostic.
    k :
        Window size (number of batches averaged per window).
    stride :
        Step size between successive windows.  Default = 1 gives maximum
        resolution (every possible window of size k).

    Returns
    -------
    List of windows. Each window is a list of k items. The last window
    starts at index ``n - k`` so no partial windows are returned.

    Window count = max(0, (n - k) // stride + 1).

    Examples
    --------
    >>> sliding_window_chunks([1, 2, 3, 4, 5, 6, 7], k=3, stride=1)
    [[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6], [5, 6, 7]]
    >>> sliding_window_chunks([1, 2, 3, 4, 5, 6, 7], k=3, stride=2)
    [[1, 2, 3], [3, 4, 5], [5, 6, 7]]
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    n = len(batches)
    return [batches[i : i + k] for i in range(0, n - k + 1, stride)]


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