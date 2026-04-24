"""Fetch every corpus in the registry (Torah + impostors).

Reads config.py, downloads whatever isn't already on disk, handles
candidate-ref fallback, and reports a summary at the end. Safe to re-run:
existing files are skipped unless --force is passed.

Usage:
    python fetch_corpora.py                    # fetch into corpora/, skip existing
    python fetch_corpora.py --force            # re-download everything
    python fetch_corpora.py --out data/raw     # custom output dir
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List, Tuple

from config import ALL_CORPORA, CorpusSpec
from data import fetch_sefaria_book_safe, save_corpus
from utils import set_seed, setup_logging


def fetch_one(spec: CorpusSpec, out_dir: Path, force: bool, logger: logging.Logger
              ) -> Tuple[str, str]:
    """Fetch a single corpus. Returns (status, detail) for the summary table.

    status values: 'ok', 'skipped', 'failed'.
    """
    out_path = out_dir / f"{spec.filename}.txt"

    if out_path.exists() and not force:
        size = out_path.stat().st_size
        logger.info("SKIP  %-20s exists on disk (%d bytes)", spec.filename, size)
        return "skipped", f"{size} bytes"

    logger.info("FETCH %-20s candidates=%s", spec.filename, spec.sefaria_refs)
    text, ref_used = fetch_sefaria_book_safe(spec.sefaria_refs)
    if text is None:
        logger.error("FAIL  %-20s all candidates exhausted", spec.filename)
        return "failed", "all refs exhausted"

    save_corpus(text, out_path)
    return "ok", f"{len(text)} chars via {ref_used!r}"


def run(out_dir: Path, force: bool = False) -> None:
    logger = setup_logging()
    set_seed()
    out_dir.mkdir(parents=True, exist_ok=True)

    results: List[Tuple[CorpusSpec, str, str]] = []
    for spec in ALL_CORPORA:
        status, detail = fetch_one(spec, out_dir, force, logger)
        results.append((spec, status, detail))

    # Summary table
    logger.info("=" * 72)
    logger.info("%-20s | %-8s | %-8s | %s", "corpus", "role", "status", "detail")
    logger.info("-" * 72)
    for spec, status, detail in results:
        logger.info("%-20s | %-8s | %-8s | %s",
                    spec.filename, spec.role, status, detail)
    logger.info("=" * 72)

    n_ok = sum(1 for _, s, _ in results if s == "ok")
    n_skip = sum(1 for _, s, _ in results if s == "skipped")
    n_fail = sum(1 for _, s, _ in results if s == "failed")
    logger.info(
        "Summary: %d fetched, %d skipped, %d failed, %d total",
        n_ok, n_skip, n_fail, len(results),
    )
    if n_fail:
        logger.warning(
            "%d corpora failed. They won't block the rest of the pipeline, "
            "but you should either fix the ref in config.py or remove the spec.",
            n_fail,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="corpora",
                    help="Output directory (default: corpora)")
    ap.add_argument("--force", action="store_true",
                    help="Re-download even if file exists")
    args = ap.parse_args()
    run(Path(args.out), force=args.force)


if __name__ == "__main__":
    main()