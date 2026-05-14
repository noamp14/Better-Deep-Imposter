"""Fetch all corpora for Control Test 3 (Genre-Stratified Biblical Hebrew).

All impostors are fetched from Sefaria. Psalms and Job are already on disk
from Control Test 2 (source="file") and are skipped automatically.
Torah targets are also already on disk.

Handles three source types:
  - file           : already on disk — skipped
  - sefaria        : single book via fetch_sefaria_book_safe()
  - sefaria_concat : fetch each part separately, concatenate

Usage:
    python fetch_control3.py                 # fetch missing files
    python fetch_control3.py --force         # re-download everything
    python fetch_control3.py --out corpora   # custom dir (default: corpora)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Tuple

from config_control3 import ALL_CORPORA, CorpusSpec
from data import fetch_sefaria_book_safe, save_corpus
from utils import set_seed, setup_logging


def fetch_one(spec: CorpusSpec, out_dir: Path, force: bool,
              logger: logging.Logger) -> Tuple[str, str]:
    """Fetch one corpus. Returns (status, detail)."""
    out_path = out_dir / f"{spec.filename}.txt"

    if out_path.exists() and not force:
        size = out_path.stat().st_size
        logger.info("SKIP  %-22s exists (%d bytes)", spec.filename, size)
        return "skipped", f"{size} bytes"

    if spec.source == "file":
        if out_path.exists():
            logger.info("SKIP  %-22s already on disk", spec.filename)
            return "skipped", "pre-existing"
        else:
            logger.error("MISS  %-22s not found — run fetch_corpora.py first",
                         spec.filename)
            return "failed", "file missing"

    logger.info("FETCH %-22s source=%s", spec.filename, spec.source)

    try:
        if spec.source == "sefaria":
            text, ref_used = fetch_sefaria_book_safe(spec.sefaria_refs)
            if text is None:
                return "failed", "all Sefaria refs exhausted"
            detail = f"{len(text)} chars via {ref_used!r}"

        elif spec.source == "sefaria_concat":
            parts = []
            refs_used = []
            for candidate_list in spec.sefaria_parts:
                part_text, ref_used = fetch_sefaria_book_safe(candidate_list)
                if part_text is None:
                    return "failed", f"Sefaria refs exhausted for part {candidate_list}"
                parts.append(part_text)
                refs_used.append(ref_used)
            text = " ".join(parts)
            detail = f"{len(text)} chars via {refs_used}"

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
