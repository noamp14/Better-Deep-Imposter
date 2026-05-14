"""Fetch all corpora for Control Test 2 (Ancient vs. Modern Hebrew mix).

Handles three source types:
  - sefaria    : uses existing fetch_sefaria_book_safe()
  - benyehuda  : uses fetch_benyehuda_author() from data.py
  - wikipedia_he: uses fetch_wikipedia_hebrew() from data.py
  - file       : Torah books already on disk — skipped

Usage:
    python fetch_control2.py                 # fetch missing files
    python fetch_control2.py --force         # re-download everything
    python fetch_control2.py --out corpora   # custom dir (default: corpora)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Tuple

from config_control2 import ALL_CORPORA, CorpusSpec
from data import (
    fetch_benyehuda_author,
    fetch_sefaria_book_safe,
    fetch_wikipedia_hebrew,
    save_corpus,
)
from utils import set_seed, setup_logging


def fetch_one(spec: CorpusSpec, out_dir: Path, force: bool,
              logger: logging.Logger) -> Tuple[str, str]:
    """Fetch one corpus. Returns (status, detail)."""
    out_path = out_dir / f"{spec.filename}.txt"

    if out_path.exists() and not force:
        size = out_path.stat().st_size
        logger.info("SKIP  %-22s exists (%d bytes)", spec.filename, size)
        return "skipped", f"{size} bytes"

    # Torah books already on disk from main run — never re-download
    if spec.source == "file":
        if out_path.exists():
            logger.info("SKIP  %-22s target book already on disk", spec.filename)
            return "skipped", "target — pre-existing"
        else:
            logger.error("MISS  %-22s target file not found — run fetch_corpora.py first",
                         spec.filename)
            return "failed", "target file missing — run fetch_corpora.py first"

    logger.info("FETCH %-22s source=%s", spec.filename, spec.source)

    try:
        if spec.source == "sefaria":
            text, ref_used = fetch_sefaria_book_safe(spec.sefaria_refs)
            if text is None:
                return "failed", "all Sefaria refs exhausted"
            detail = f"{len(text)} chars via {ref_used!r}"

        elif spec.source == "benyehuda":
            text = fetch_benyehuda_author(spec.benyehuda_dir)
            detail = f"{len(text)} chars from Ben-Yehuda/{spec.benyehuda_dir}"

        elif spec.source == "wikipedia_he":
            text = fetch_wikipedia_hebrew(n_articles=250)
            detail = f"{len(text)} chars from Hebrew Wikipedia"

        else:
            return "failed", f"unknown source: {spec.source!r}"

    except Exception as exc:
        logger.error("FAIL  %-22s %s", spec.filename, exc)
        return "failed", str(exc)

    save_corpus(text, out_path)
    logger.info("  → saved %d chars to %s", len(text), out_path)
    return "ok", detail


def run(out_dir: Path, force: bool = False) -> None:
    logger = setup_logging()
    set_seed()
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for spec in ALL_CORPORA:
        status, detail = fetch_one(spec, out_dir, force, logger)
        results.append((spec, status, detail))

    # Summary
    logger.info("=" * 72)
    logger.info("%-22s | %-6s | %-7s | %s", "corpus", "source", "status", "detail")
    logger.info("-" * 72)
    for spec, status, detail in results:
        logger.info("%-22s | %-6s | %-7s | %s",
                    spec.filename, spec.source[:6], status, detail)
    logger.info("=" * 72)
    n_ok   = sum(1 for _, s, _ in results if s == "ok")
    n_skip = sum(1 for _, s, _ in results if s == "skipped")
    n_fail = sum(1 for _, s, _ in results if s == "failed")
    logger.info("Done: %d fetched  %d skipped  %d failed", n_ok, n_skip, n_fail)
    if n_fail:
        logger.warning("%d corpora failed — check logs above.", n_fail)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="corpora")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run(Path(args.out), force=args.force)


if __name__ == "__main__":
    main()
