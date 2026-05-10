"""Data layer: fetch Hebrew corpora from Sefaria and persist them locally.

Sefaria's /api/texts/<ref> endpoint with a book-level ref returns only the
first chapter. `fetch_sefaria_book` walks chapter-by-chapter and
concatenates; missing chapters (e.g. Ben Sira 17, 22-24, 29, 36 — the
Cairo Genizah gaps) are logged and skipped. Cleaning (strip Niqqud/Teamim
+ whitespace normalization) happens once on the concatenated text.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Union

import requests

from preprocessing import clean_hebrew, normalize_whitespace

logger = logging.getLogger("deep_impostor.data")

SEFARIA_BASE = "https://www.sefaria.org/api/texts"
DEFAULT_TIMEOUT = 30       # seconds per HTTP request
INTER_REQUEST_DELAY = 0.3  # seconds between chapter requests (rate-limit etiquette)


def _flatten_nested(nested: Union[str, list]) -> str:
    """Flatten Sefaria's nested Hebrew arrays into one string.

    Sefaria returns whole books as lists of chapters (each a list of verses,
    each a string), but individual-chapter responses may be a flat list or
    a single string. Recursion handles every shape. HTML tags like `<b>`
    and `<br>` are stripped per-leaf.
    """
    if isinstance(nested, str):
        return re.sub(r"<[^>]+>", "", nested)
    if isinstance(nested, list):
        return " ".join(_flatten_nested(item) for item in nested)
    return ""


def _fetch_chapter_raw(ref: str, timeout: int) -> str:
    """Fetch a single Sefaria ref, return raw (uncleaned) Hebrew string.

    Returns an empty string if the chapter has no Hebrew content or the API
    returns 404/empty payload. Non-404 HTTP errors are re-raised.
    Retries up to 3 times with exponential backoff on 429/503/403 (rate limit).
    """
    url = f"{SEFARIA_BASE}/{ref}?context=0"
    # Waits: 5s, 15s, 45s, 90s, 180s — handles Sefaria rate-limit windows
    # that can persist for 2-3 min when the main pipeline and control test
    # run back-to-back in the same Colab session.
    _waits = [5, 15, 45, 90, 180]
    for attempt in range(len(_waits) + 1):
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 404:
            return ""
        if resp.status_code in (403, 429, 503) and attempt < len(_waits):
            wait = _waits[attempt]
            logger.warning("HTTP %d for %s — retrying in %ds (attempt %d/%d)",
                           resp.status_code, ref, wait, attempt + 1, len(_waits))
            time.sleep(wait)
            continue
        if resp.status_code in (403, 429, 503):
            logger.warning("HTTP %d for %s — stopping walk", resp.status_code, ref)
            return ""
        resp.raise_for_status()
        break

    try:
        payload = resp.json()
    except ValueError:
        return ""

    hebrew = payload.get("he")
    if not hebrew:
        return ""
    return _flatten_nested(hebrew)


def fetch_sefaria_book(
    ref: str,
    max_chapters: int = 120,
    timeout: int = DEFAULT_TIMEOUT,
    delay: float = INTER_REQUEST_DELAY,
) -> str:
    """Fetch a complete Sefaria book by iterating through its chapters.

    Parameters
    ----------
    ref :
        Book-level Sefaria reference, e.g. ``"Ben Sira"`` or ``"Pirkei Avot"``.
    max_chapters :
        Upper bound on chapter numbers to try. 120 covers every book in the
        Phase A impostor set with room to spare.
    timeout :
        Per-request HTTP timeout in seconds.
    delay :
        Seconds to sleep between chapter requests. Keeps us polite to
        Sefaria's free service; for Ben Sira (51 chapters) this is ~15s total.

    Returns
    -------
    str
        Whitespace-normalized, devocalized Hebrew text covering every
        non-empty chapter. Ready for tokenization.

    Raises
    ------
    RuntimeError
        If no chapters contained Hebrew content (ref almost certainly wrong).
    requests.HTTPError
        On non-404 HTTP errors from Sefaria.
    """
    logger.info("Fetching %r from Sefaria (walking chapters)", ref)
    chapters_raw: list[str] = []
    missing: list[int] = []
    last_hit = 0

    for ch in range(1, max_chapters + 1):
        chapter_ref = f"{ref}.{ch}"
        try:
            raw = _fetch_chapter_raw(chapter_ref, timeout)
        except requests.HTTPError as exc:
            logger.warning(
                "HTTP %s for %s — stopping walk",
                exc.response.status_code, chapter_ref,
            )
            break

        if raw.strip():
            chapters_raw.append(raw)
            last_hit = ch
        else:
            missing.append(ch)

        # Stop when we've seen 8 consecutive empty chapters after the last
        # real one — safely past any Cairo Genizah gap (widest is 22-24).
        if ch - last_hit >= 8:
            logger.info(
                "%s: 8 consecutive empty chapters past ch.%d, stopping",
                ref, last_hit,
            )
            break

        if delay:
            time.sleep(delay)

    if not chapters_raw:
        raise RuntimeError(f"Sefaria returned no Hebrew for any chapter of {ref!r}")

    real_gaps = [c for c in missing if c <= last_hit]
    combined = " ".join(chapters_raw)
    cleaned = normalize_whitespace(clean_hebrew(combined))
    logger.info(
        "Fetched %s: %d chapters (last=%d), %d chars after cleaning, gaps at %s",
        ref, len(chapters_raw), last_hit, len(cleaned),
        real_gaps if real_gaps else "none",
    )
    return cleaned


def fetch_sefaria_book_safe(
    candidate_refs: list[str],
    min_chars: int = 500,
    max_chapters: int = 120,
    timeout: int = DEFAULT_TIMEOUT,
    delay: float = INTER_REQUEST_DELAY,
) -> tuple[str | None, str | None]:
    """Try a list of candidate refs in order and return the first that works.

    Some Sefaria resources live under multiple names ("Pirkei Avot" vs
    "Mishnah Avot"). This wrapper lets callers list alternates so a rename
    on Sefaria's side doesn't break the pipeline.

    Parameters
    ----------
    candidate_refs :
        Refs to try, in preference order.
    min_chars :
        Treat a fetch as successful only if cleaned text is at least this long.
        Guards against partial/empty responses that don't raise.

    Returns
    -------
    (text, ref_used) on success, or (None, None) if every candidate failed.
    All errors are caught and logged as warnings — the caller decides how
    to react.
    """
    for ref in candidate_refs:
        try:
            text = fetch_sefaria_book(
                ref, max_chapters=max_chapters, timeout=timeout, delay=delay
            )
        except Exception as exc:
            logger.warning("Candidate %r failed: %s", ref, exc)
            continue
        if len(text) < min_chars:
            logger.warning(
                "Candidate %r returned only %d chars (<%d min); trying next",
                ref, len(text), min_chars,
            )
            continue
        return text, ref
    return None, None


def fetch_sefaria(ref: str, timeout: int = DEFAULT_TIMEOUT) -> str:
    """Fetch a single Sefaria ref (chapter or verse range) and clean it.

    For full-book fetches use ``fetch_sefaria_book`` instead — Sefaria's
    single-ref endpoint only returns Chapter 1 when given a book-level ref.
    """
    url = f"{SEFARIA_BASE}/{ref}?context=0"
    logger.info("Fetching single ref %r from Sefaria", ref)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    hebrew = payload.get("he")
    if not hebrew:
        raise RuntimeError(f"Sefaria returned no Hebrew text for {ref!r}")
    raw = _flatten_nested(hebrew)
    cleaned = normalize_whitespace(clean_hebrew(raw))
    logger.info("Fetched %s: %d chars after cleaning", ref, len(cleaned))
    return cleaned


def save_corpus(text: str, path: Union[str, Path]) -> Path:
    """Persist a cleaned Hebrew corpus to disk as UTF-8."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    logger.info("Wrote %d chars to %s", len(text), path)
    return path


def load_corpus(path: Union[str, Path]) -> str:
    """Read a cleaned Hebrew corpus back from disk."""
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    logger.info("Loaded %d chars from %s", len(text), path)
    return text