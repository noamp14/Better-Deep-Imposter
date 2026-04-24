"""Chunk-level manifest: the design ledger for every experiment in Phases 2+.

After Phase 1, every decision about what to train on and what to evaluate on
is made by filtering rows in corpora/manifest.csv. This decouples model code
from data provenance: Phase 2's profile builder asks "give me all chunks
where role=impostor and split=train", not "open ben_sira.txt and take
tokens 1000-5000".

CSV columns
-----------
chunk_id        : unique int across all corpora
role            : 'target' or 'impostor'
corpus          : filename stem (e.g. 'ben_sira')
author          : same as corpus for now — kept separate so that when we
                  add multiple books by one author later (e.g. several
                  Mishnah tractates attributed to Judah HaNasi), we don't
                  have to reshape the schema.
era, genre      : from config.CorpusSpec, copied in for easy filtering
chunk_index     : 0-based index of this chunk within its corpus
n_tokens        : always CHUNK_SIZE for full chunks (partials are dropped
                  to match the Shakespeare paper's Eq. (1))
split           : 'train' or 'test'. Target chunks are always 'test'.

Splits
------
Impostor corpora are split 80/20 contiguously: first 80% of chunks = train,
last 20% = test. Contiguous split (vs random) prevents adjacent-chunk
leakage — two sentences 50 tokens apart are more similar than two sentences
100 chapters apart, so a random split would slightly overstate accuracy.
"""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from transformers import AutoTokenizer

from config import (
    ALL_CORPORA, DEFAULT_SPLIT_STRATEGY, TARGET_SPLIT, TRAIN_FRACTION,
    CorpusSpec,
)
from data import load_corpus
from preprocessing import chunk_tokens
from utils import CHUNK_SIZE, MODEL_NAME, set_seed, setup_logging


@dataclass
class ChunkRow:
    chunk_id: int
    role: str
    corpus: str
    author: str
    era: str
    genre: str
    chunk_index: int
    n_tokens: int
    split: str


def assign_splits(
    n_chunks: int,
    role: str,
    strategy: str = DEFAULT_SPLIT_STRATEGY,
    train_fraction: float = TRAIN_FRACTION,
    seed: int = 42,
) -> List[str]:
    """Return a list of 'train'/'test' tags, one per chunk.

    Target corpora are fully 'test'. Impostor corpora are split per
    `strategy` ('contiguous' puts the first train_fraction in train;
    'random' shuffles first).
    """
    if role == "target":
        return [TARGET_SPLIT] * n_chunks

    if n_chunks == 0:
        return []

    n_train = int(n_chunks * train_fraction)

    if strategy == "contiguous":
        return ["train"] * n_train + ["test"] * (n_chunks - n_train)

    if strategy == "random":
        # Use a plain list rather than np.array to avoid numpy's silent
        # truncation of "train" (5 chars) to fit a '<U4' array created
        # from ["test"] * n.
        rng = np.random.default_rng(seed)
        indices = np.arange(n_chunks)
        rng.shuffle(indices)
        tags = ["test"] * n_chunks
        for i in indices[:n_train]:
            tags[int(i)] = "train"
        return tags

    raise ValueError(f"Unknown split strategy: {strategy!r}")


def build_manifest_for_corpus(
    spec: CorpusSpec,
    corpus_dir: Path,
    tokenizer,
    next_chunk_id: int,
    logger: logging.Logger,
    chunk_size: int = CHUNK_SIZE,
) -> List[ChunkRow]:
    """Produce chunk rows for one corpus. Returns empty list if file missing."""
    path = corpus_dir / f"{spec.filename}.txt"
    if not path.exists():
        logger.warning("Skipping %s — file not found at %s",
                       spec.filename, path)
        return []

    text = load_corpus(path)
    tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    chunks = chunk_tokens(tokens, chunk_size)
    splits = assign_splits(len(chunks), role=spec.role)

    rows: List[ChunkRow] = []
    for idx, split_tag in enumerate(splits):
        rows.append(ChunkRow(
            chunk_id=next_chunk_id + idx,
            role=spec.role,
            corpus=spec.filename,
            author=spec.filename,  # 1:1 for now; see module docstring
            era=spec.era,
            genre=spec.genre,
            chunk_index=idx,
            n_tokens=chunk_size,
            split=split_tag,
        ))
    logger.info(
        "%-20s %-8s chars=%6d tokens=%6d chunks=%4d (train=%d test=%d)",
        spec.filename, spec.role, len(text), len(tokens), len(chunks),
        sum(1 for s in splits if s == "train"),
        sum(1 for s in splits if s == "test"),
    )
    return rows


def write_manifest(rows: List[ChunkRow], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["chunk_id", "role", "corpus", "author", "era", "genre",
                    "chunk_index", "n_tokens", "split"])
        for r in rows:
            w.writerow([r.chunk_id, r.role, r.corpus, r.author, r.era,
                        r.genre, r.chunk_index, r.n_tokens, r.split])


def summarise(rows: List[ChunkRow], logger: logging.Logger) -> None:
    """Print a compact summary of the manifest for sanity checking."""
    if not rows:
        logger.warning("Manifest is empty.")
        return

    by_role: dict[str, int] = {}
    by_corpus: dict[str, dict[str, int]] = {}
    for r in rows:
        by_role[r.role] = by_role.get(r.role, 0) + 1
        d = by_corpus.setdefault(r.corpus, {"train": 0, "test": 0, "role": r.role})
        d[r.split] = d.get(r.split, 0) + 1

    logger.info("=" * 72)
    logger.info("MANIFEST SUMMARY  total chunks = %d", len(rows))
    for role, n in sorted(by_role.items()):
        logger.info("  by role: %-10s %d", role, n)
    logger.info("-" * 72)
    logger.info("%-20s %-8s %-6s %-6s", "corpus", "role", "train", "test")
    for corpus, d in sorted(by_corpus.items()):
        logger.info("%-20s %-8s %-6d %-6d",
                    corpus, d["role"], d.get("train", 0), d.get("test", 0))
    logger.info("=" * 72)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build chunk-level manifest CSV")
    ap.add_argument("--corpus-dir", default="corpora",
                    help="Directory with *.txt files (default: corpora)")
    ap.add_argument("--out", default="corpora/manifest.csv",
                    help="Output CSV path (default: corpora/manifest.csv)")
    args = ap.parse_args()

    logger = setup_logging()
    set_seed()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    corpus_dir = Path(args.corpus_dir)

    logger.info("Building manifest from %s/", corpus_dir)
    logger.info("Split strategy: %s (train_fraction=%.2f)",
                DEFAULT_SPLIT_STRATEGY, TRAIN_FRACTION)

    all_rows: List[ChunkRow] = []
    next_id = 0
    for spec in ALL_CORPORA:
        rows = build_manifest_for_corpus(
            spec, corpus_dir, tokenizer, next_id, logger
        )
        all_rows.extend(rows)
        next_id += len(rows)

    write_manifest(all_rows, Path(args.out))
    logger.info("Wrote %d rows to %s", len(all_rows), args.out)
    summarise(all_rows, logger)


if __name__ == "__main__":
    main()