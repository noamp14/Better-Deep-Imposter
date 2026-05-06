"""Contrastive learning objective and pair dataset (Phase A Section 2.1.3).

Pairs drawn from the same author are pulled together in the embedding space
(minimize JSD); pairs from different authors are pushed apart up to a margin.
This is the "geometric separator" that replaces the Shakespeare paper's
explicit per-pair binary classifier.
"""

from __future__ import annotations

import random
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from distances import jsd_gaussian
from preprocessing import chunk_tokens


class JSDContrastiveLoss(nn.Module):
    """Contrastive hinge loss on the JSD between two probabilistic embeddings.

    For each pair ``(P, Q, label)``:

    * label = 1 (same author)   → minimize JSD(P, Q)
    * label = 0 (diff authors)  → maximize JSD(P, Q) up to `margin`

    Implemented as the standard contrastive form::

        L = label · d + (1 − label) · max(margin − d, 0)

    where d is the per-example JSD.
    """

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(
        self,
        mu1: torch.Tensor, var1: torch.Tensor,
        mu2: torch.Tensor, var2: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        dist = jsd_gaussian(mu1, var1, mu2, var2)
        loss = label * dist + (1.0 - label) * torch.clamp(
            self.margin - dist, min=0.0
        )
        return loss.mean()


class ImpostorPairDataset(Dataset):
    """Tokenized same-author / different-author chunk pairs.

    Takes a ``{author_name: cleaned_hebrew_text}`` dict and produces equally
    many positive (same-author) and negative (different-author) pairs per
    author. Pairs are sampled at construction time so the epoch size is
    deterministic once the seed is set.
    """

    def __init__(
        self,
        texts_by_author: Dict[str, str],
        tokenizer,
        chunk_size: int = 50,
    ):
        if len(texts_by_author) < 2:
            raise ValueError(
                "Need at least two authors to form negative pairs"
            )

        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.pad_id = tokenizer.pad_token_id or 0
        self.author_chunks: Dict[str, List[List[int]]] = {}

        for author, text in texts_by_author.items():
            tokens = tokenizer(
                text, add_special_tokens=False, truncation=False
            )["input_ids"]
            chunks = chunk_tokens(tokens, chunk_size)
            if len(chunks) < 2:
                raise ValueError(
                    f"Author {author!r} has only {len(chunks)} full chunks "
                    f"at chunk_size={chunk_size}; need ≥2 for positive pairs"
                )
            self.author_chunks[author] = chunks

        self.samples = self._build_pairs()

    def _build_pairs(self) -> List[tuple]:
        authors = list(self.author_chunks.keys())
        samples: List[tuple] = []
        for author in authors:
            chunks = self.author_chunks[author]
            # Aim for ~one positive and one negative pair per chunk
            for _ in range(len(chunks)):
                # Positive pair
                c1, c2 = random.sample(chunks, 2)
                samples.append((c1, c2, 1.0))
                # Negative pair
                other = random.choice([a for a in authors if a != author])
                c3 = random.choice(chunks)
                c4 = random.choice(self.author_chunks[other])
                samples.append((c3, c4, 0.0))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _pad(self, chunk: List[int]) -> tuple:
        pad_len = self.chunk_size - len(chunk)
        input_ids = torch.tensor(chunk + [self.pad_id] * pad_len, dtype=torch.long)
        mask = torch.tensor([1] * len(chunk) + [0] * pad_len, dtype=torch.long)
        return input_ids, mask

    def __getitem__(self, idx: int) -> dict:
        c1, c2, label = self.samples[idx]
        ids1, m1 = self._pad(c1)
        ids2, m2 = self._pad(c2)
        return {
            "input_ids_1": ids1,
            "attention_mask_1": m1,
            "input_ids_2": ids2,
            "attention_mask_2": m2,
            "label": torch.tensor(label, dtype=torch.float),
        }


class ChunkPairDataset(Dataset):
    """Balanced author-pair dataset from pre-tokenized chunks.

    Improvements over ``ImpostorPairDataset`` for multi-author (N >= 2) runs:

    * Takes ``Dict[author, List[List[int]]]`` directly — skips re-tokenizing.
    * Generates the **same number** of positive and negative pairs per
      author, so a small corpus (e.g. 44 Mishnah Berakhot chunks) contributes
      equally to training as a large one (e.g. 217 Ben Sira chunks).
      Without this, gradient magnitude is ~5x larger for the big corpus and
      the model biases toward it.
    * Deterministic given a seed.

    Parameters
    ----------
    chunks_by_author :
        Mapping from author name → list of token-id lists, one per chunk.
        Every chunk must have exactly ``chunk_size`` tokens.
    pairs_per_author :
        How many positive AND how many negative pairs to generate per
        author (so total samples = 2 * pairs_per_author * n_authors).
        Defaults to the size of the largest corpus, which oversamples the
        smaller ones via sampling-with-replacement.
    """

    def __init__(
        self,
        chunks_by_author: Dict[str, List[List[int]]],
        pad_id: int = 0,
        chunk_size: int = 50,
        pairs_per_author: int | None = None,
        seed: int = 42,
    ):
        if len(chunks_by_author) < 2:
            raise ValueError("Need at least two authors to form negative pairs")
        for a, chunks in chunks_by_author.items():
            if len(chunks) < 2:
                raise ValueError(
                    f"Author {a!r} has {len(chunks)} chunks; need >=2 for positive pairs"
                )

        self.pad_id = pad_id
        self.chunk_size = chunk_size
        self.author_chunks = chunks_by_author

        if pairs_per_author is None:
            pairs_per_author = max(len(c) for c in chunks_by_author.values())

        rng = random.Random(seed)
        self.samples = self._build_pairs(pairs_per_author, rng)

    def _build_pairs(self, k: int, rng: random.Random) -> List[tuple]:
        authors = list(self.author_chunks.keys())
        samples: List[tuple] = []
        for author in authors:
            own = self.author_chunks[author]
            others = [a for a in authors if a != author]
            for _ in range(k):
                # Positive: two chunks from this author (distinct)
                c1, c2 = rng.sample(own, 2)
                # Store (chunk1, author1, chunk2, author2, label)
                samples.append((c1, author, c2, author, 1.0))
                # Negative: one from this author, one from another
                other = rng.choice(others)
                c3 = rng.choice(own)
                c4 = rng.choice(self.author_chunks[other])
                samples.append((c3, author, c4, other, 0.0))
        rng.shuffle(samples)
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _pad(self, chunk: List[int]) -> tuple:
        pad_len = self.chunk_size - len(chunk)
        input_ids = torch.tensor(
            chunk + [self.pad_id] * pad_len, dtype=torch.long
        )
        mask = torch.tensor(
            [1] * len(chunk) + [0] * pad_len, dtype=torch.long
        )
        return input_ids, mask

    def __getitem__(self, idx: int) -> dict:
        c1, author1, c2, author2, label = self.samples[idx]
        ids1, m1 = self._pad(c1)
        ids2, m2 = self._pad(c2)
        return {
            "input_ids_1": ids1,
            "attention_mask_1": m1,
            "author_1": author1,       # book name — selects the right head
            "input_ids_2": ids2,
            "attention_mask_2": m2,
            "author_2": author2,       # book name — selects the right head
            "label": torch.tensor(label, dtype=torch.float),
        }