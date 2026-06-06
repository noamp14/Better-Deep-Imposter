"""Fetch every corpus in the registry (Torah + impostors).

Reads config.py, downloads whatever isn't already on disk, handles
candidate-ref fallback, and reports a summary at the end. Safe to re-run:
existing files are skipped unless --force is passed.

Multi-book specs: if sefaria_refs contains more than one entry AND each
entry is a self-contained book ref (detected heuristically: each ref is
tried individually until one works, OR all refs are fetched and
concatenated when the spec filename doesn't match any single ref). The
preferred pattern for combined books (e.g. Samuel = "I Samuel"+"II Samuel")
is to list both refs; this fetcher will download both and concatenate.

Usage:
    python fetch_corpora.py                    # fetch into corpora/, skip existing
    python fetch_corpora.py --force            # re-download everything
    python fetch_corpora.py --out data/raw     # custom output dir
    python fetch_corpora.py --chaptered        # also save per-chapter files for Torah
    python fetch_corpora.py --chaptered --force  # re-fetch chaptered files too
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List, Tuple

from config import ALL_CORPORA, TARGET_BOOKS, CorpusSpec
from data import (
    fetch_sefaria_book,
    fetch_sefaria_book_safe,
    save_corpus,
    save_chaptered_corpus,
    CHAPTER_SEP,
)
from preprocessing import normalize_whitespace
from utils import set_seed, setup_logging

# Known chapter counts per Torah book (used for local splitting).
_CHAPTER_COUNTS: dict[str, int] = {
    "genesis":     50,
    "exodus":      40,
    "leviticus":   27,
    "numbers":     36,
    "deuteronomy": 34,
}

# Book refs that should always be concatenated rather than tried as fallbacks.
# Key = spec.filename, value = ordered list of Sefaria refs to concatenate.
_CONCAT_SPECS: dict[str, list[str]] = {
    "samuel":       ["I Samuel",     "II Samuel"],
    "kings":        ["I Kings",      "II Kings"],
    "chronicles":   ["I Chronicles", "II Chronicles"],
    "ezra_nehemiah": ["Ezra",        "Nehemiah"],
}


def fetch_one(spec: CorpusSpec, out_dir: Path, force: bool, logger: logging.Logger
              ) -> Tuple[str, str]:
    """Fetch a single corpus. Returns (status, detail) for the summary table.

    status values: 'ok', 'skipped', 'failed'.

    For multi-book specs (samuel, kings) every listed ref is fetched and
    concatenated. For all other specs the first working candidate ref is used.
    """
    out_path = out_dir / f"{spec.filename}.txt"

    if out_path.exists() and not force:
        size = out_path.stat().st_size
        logger.info("SKIP  %-20s exists on disk (%d bytes)", spec.filename, size)
        return "skipped", f"{size} bytes"

    # --- Concatenation path (Samuel = I+II, Kings = I+II) ---
    if spec.filename in _CONCAT_SPECS:
        refs = _CONCAT_SPECS[spec.filename]
        logger.info("FETCH %-20s concatenating %s", spec.filename, refs)
        parts: list[str] = []
        for ref in refs:
            try:
                part = fetch_sefaria_book(ref)
                parts.append(part)
                logger.info("  got %d chars from %r", len(part), ref)
            except Exception as exc:
                logger.error("FAIL  %-20s sub-ref %r failed: %s", spec.filename, ref, exc)
                return "failed", f"sub-ref {ref!r} failed: {exc}"
        combined = normalize_whitespace(" ".join(parts))
        save_corpus(combined, out_path)
        return "ok", f"{len(combined)} chars from {refs}"

    # --- Standard single-or-fallback path ---
    logger.info("FETCH %-20s candidates=%s", spec.filename, spec.sefaria_refs)
    text, ref_used = fetch_sefaria_book_safe(spec.sefaria_refs)
    if text is None:
        logger.error("FAIL  %-20s all candidates exhausted", spec.filename)
        return "failed", "all refs exhausted"

    save_corpus(text, out_path)
    return "ok", f"{len(text)} chars via {ref_used!r}"


def fetch_chaptered(spec: CorpusSpec, out_dir: Path, force: bool,
                    logger: logging.Logger) -> Tuple[str, str]:
    """Split an already-downloaded corpus into N chapters and save with CHAPTER_SEP markers.

    Reads corpora/{book}.txt (must already exist — run fetch_corpora.py first),
    splits by character count into N equal segments where N = known chapter count,
    and writes corpora/{book}_chaptered.txt.

    No network requests — works fully offline.
    """
    out_path  = out_dir / f"{spec.filename}_chaptered.txt"
    src_path  = out_dir / f"{spec.filename}.txt"

    if out_path.exists() and not force:
        size = out_path.stat().st_size
        n_ch = out_path.read_text(encoding="utf-8").count(CHAPTER_SEP) + 1
        logger.info("SKIP  %-20s_chaptered exists (%d chapters, %d bytes)",
                    spec.filename, n_ch, size)
        return "skipped", f"{n_ch} chapters, {size} bytes"

    if not src_path.exists():
        logger.error("FAIL  %-20s source file not found: %s", spec.filename, src_path)
        return "failed", f"source not found: {src_path}"

    n_chap = _CHAPTER_COUNTS.get(spec.filename)
    if n_chap is None:
        logger.warning("SKIP  %-20s no chapter count defined", spec.filename)
        return "skipped", "no chapter count"

    text = src_path.read_text(encoding="utf-8").strip()
    size = len(text)
    chunk = max(1, size // n_chap)

    # Split on word boundaries to avoid cutting mid-word
    chapters: list[str] = []
    pos = 0
    for i in range(n_chap):
        end = pos + chunk if i < n_chap - 1 else size
        # Advance end to next whitespace so we don't cut mid-word
        while end < size and not text[end].isspace():
            end += 1
        part = text[pos:end].strip()
        if part:
            chapters.append(part)
        pos = end

    save_chaptered_corpus(chapters, out_path)
    logger.info("SPLIT %-20s -> %d chapters from local file (%d chars)",
                spec.filename, len(chapters), size)
    return "ok", f"{len(chapters)} chapters from local file"


def run(out_dir: Path, force: bool = False, chaptered: bool = False) -> None:
    logger = setup_logging()
    set_seed()
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Standard corpus fetch ──────────────────────────────────────────────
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

    n_ok   = sum(1 for _, s, _ in results if s == "ok")
    n_skip = sum(1 for _, s, _ in results if s == "skipped")
    n_fail = sum(1 for _, s, _ in results if s == "failed")
    logger.info("Summary: %d fetched, %d skipped, %d failed, %d total",
                n_ok, n_skip, n_fail, len(results))
    if n_fail:
        logger.warning(
            "%d corpora failed. They won't block the rest of the pipeline, "
            "but you should either fix the ref in config.py or remove the spec.",
            n_fail,
        )

    # ── Chaptered fetch (Torah target books only) ─────────────────────────
    if chaptered:
        logger.info("=" * 72)
        logger.info("CHAPTERED FETCH — Torah target books (%d books)", len(TARGET_BOOKS))
        logger.info("=" * 72)
        chap_results: List[Tuple[str, str, str]] = []
        for spec in TARGET_BOOKS:
            status, detail = fetch_chaptered(spec, out_dir, force, logger)
            chap_results.append((spec.filename, status, detail))

        logger.info("%-20s | %-8s | %s", "book", "status", "detail")
        logger.info("-" * 60)
        for name, status, detail in chap_results:
            logger.info("%-20s | %-8s | %s", name, status, detail)
        logger.info("=" * 72)

        n_ok   = sum(1 for _, s, _ in chap_results if s == "ok")
        n_skip = sum(1 for _, s, _ in chap_results if s == "skipped")
        n_fail = sum(1 for _, s, _ in chap_results if s == "failed")
        logger.info("Chaptered summary: %d fetched, %d skipped, %d failed",
                    n_ok, n_skip, n_fail)
        if n_fail:
            logger.error(
                "Chaptered fetch failed for %d book(s). "
                "Chapter-level IF analysis will fall back to uniform splitting.",
                n_fail,
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="corpora",
                    help="Output directory (default: corpora)")
    ap.add_argument("--force", action="store_true",
                    help="Re-download even if file exists")
    ap.add_argument("--chaptered", action="store_true",
                    help="Also fetch Torah books chapter-by-chapter and save "
                         "corpora/{book}_chaptered.txt with CHAPTER_SEP markers. "
                         "Required for chapter-level DTW-IF analysis (Plot 14).")
    args = ap.parse_args()
    run(Path(args.out), force=args.force, chaptered=args.chaptered)


if __name__ == "__main__":
    main()
