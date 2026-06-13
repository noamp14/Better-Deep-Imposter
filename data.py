"""Data layer: fetch Hebrew corpora from Sefaria and persist them locally.

Sefaria's /api/texts/<ref> endpoint with a book-level ref returns only the
first chapter. `fetch_sefaria_book` walks chapter-by-chapter and
concatenates; missing chapters (e.g. Ben Sira 17, 22-24, 29, 36 — the
Cairo Genizah gaps) are logged and skipped. Cleaning (strip Niqqud/Teamim
+ whitespace normalization) happens once on the concatenated text.
"""

from __future__ import annotations

import html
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

# Marker inserted between chapters in chaptered corpus files.
# Chosen to be invisible to Hebrew tokenisers (pure ASCII, never appears in
# cleaned Hebrew text) so split("\n" + CHAPTER_SEP + "\n") is unambiguous.
CHAPTER_SEP = "<<<CHAPTER_BREAK>>>"


def _flatten_nested(nested: Union[str, list]) -> str:
    """Flatten Sefaria's nested Hebrew arrays into one string.

    Sefaria returns whole books as lists of chapters (each a list of verses,
    each a string), but individual-chapter responses may be a flat list or
    a single string. Recursion handles every shape. HTML tags like `<b>`
    and `<br>` are stripped per-leaf.
    """
    if isinstance(nested, str):
        return html.unescape(re.sub(r"<[^>]+>", "", nested))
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
    # Retry waits for 429/503 (transient rate-limit): 5s, 15s, 45s.
    # 403 = IP blocked by Sefaria — retrying is pointless; fail immediately.
    _waits = [5, 15, 45]
    for attempt in range(len(_waits) + 1):
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 404:
            return ""
        if resp.status_code == 403:
            # Hard block from Sefaria (common on Colab IPs) — stop immediately.
            logger.warning("HTTP 403 for %s — IP blocked, stopping walk", ref)
            return ""
        if resp.status_code in (429, 503) and attempt < len(_waits):
            wait = _waits[attempt]
            logger.warning("HTTP %d for %s — retrying in %ds (attempt %d/%d)",
                           resp.status_code, ref, wait, attempt + 1, len(_waits))
            time.sleep(wait)
            continue
        if resp.status_code in (429, 503):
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


def fetch_sefaria_book_chaptered(
    ref: str,
    max_chapters: int = 120,
    timeout: int = DEFAULT_TIMEOUT,
    delay: float = INTER_REQUEST_DELAY,
) -> list[str]:
    """Like fetch_sefaria_book but returns one cleaned string **per chapter**.

    Each element of the returned list corresponds to one non-empty Sefaria
    chapter. The caller can join them with CHAPTER_SEP to produce a chaptered
    corpus file, or process each chapter independently.

    Returns
    -------
    list[str]
        Cleaned, whitespace-normalised Hebrew text for each chapter.
        Empty chapters (Genizah gaps, numbering holes) are skipped.

    Raises
    ------
    RuntimeError
        If no chapters contained Hebrew content.
    """
    logger.info("Fetching %r chapter-by-chapter (chaptered mode)", ref)
    chapters: list[str] = []
    last_hit = 0

    for ch in range(1, max_chapters + 1):
        chapter_ref = f"{ref}.{ch}"
        try:
            raw = _fetch_chapter_raw(chapter_ref, timeout)
        except requests.HTTPError as exc:
            logger.warning("HTTP %s for %s — stopping", exc.response.status_code, chapter_ref)
            break

        if raw.strip():
            cleaned = normalize_whitespace(clean_hebrew(raw))
            if cleaned:
                chapters.append(cleaned)
                last_hit = ch

        if ch - last_hit >= 8:
            logger.info("%s: stopping after 8 empty chapters past ch.%d", ref, last_hit)
            break

        if delay:
            time.sleep(delay)

    if not chapters:
        raise RuntimeError(f"Sefaria returned no Hebrew for any chapter of {ref!r}")

    logger.info("Fetched %r: %d chapters", ref, len(chapters))
    return chapters


def save_chaptered_corpus(chapters: list[str], path: Union[str, Path]) -> Path:
    """Save a list of chapter strings as a single file with CHAPTER_SEP markers.

    The resulting file can be split back into chapters with load_book_chapters().
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = f"\n{CHAPTER_SEP}\n".join(chapters)
    path.write_text(content, encoding="utf-8")
    logger.info("Wrote %d chapters (%d chars) to %s", len(chapters), len(content), path)
    return path


def load_book_chapters(path: Union[str, Path]) -> list[str]:
    """Load a chaptered corpus file and return one string per chapter.

    Expects the file was saved by save_chaptered_corpus() with CHAPTER_SEP
    markers between chapters.

    Returns
    -------
    list[str]
        One cleaned Hebrew string per chapter, in order.

    Raises
    ------
    FileNotFoundError
        If the chaptered file does not exist (run fetch_corpora.py --chaptered first).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Chaptered corpus not found: {path}\n"
            f"Run:  python fetch_corpora.py --chaptered"
        )
    content = path.read_text(encoding="utf-8")
    chapters = [c.strip() for c in content.split(CHAPTER_SEP) if c.strip()]
    logger.info("Loaded %d chapters from %s", len(chapters), path)
    return chapters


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


def fetch_benyehuda_author(author_dir: str, min_chars_per_file: int = 200,
                           delay: float = 0.3) -> str:
    """Fetch all texts for one author from the Project Ben-Yehuda GitHub dump.

    Parameters
    ----------
    author_dir :
        Directory name inside the ``txt/`` folder of the public_domain_dump
        repo, e.g. ``"bialik_hayim_nahman"``.  The fetcher lists the directory
        via the GitHub Contents API and downloads every ``.txt`` file found.
    min_chars_per_file :
        Skip files shorter than this (stubs / table-of-contents entries).
    delay :
        Seconds to sleep between file downloads (rate-limit etiquette).

    Returns
    -------
    str
        Whitespace-normalised, devocalised concatenation of all texts.

    Raises
    ------
    RuntimeError
        If the directory is not found or contains no usable text files.
    """
    import re as _re

    API_BASE = ("https://api.github.com/repos/"
                "projectbenyehuda/public_domain_dump/contents/txt")
    RAW_BASE = ("https://raw.githubusercontent.com/"
                "projectbenyehuda/public_domain_dump/master/txt")

    headers = {"Accept": "application/vnd.github.v3+json"}
    url = f"{API_BASE}/{author_dir}"
    logger.info("Ben-Yehuda: listing %s", url)
    resp = requests.get(url, headers=headers, timeout=30)
    if resp.status_code == 404:
        raise RuntimeError(f"Ben-Yehuda: author dir not found: {author_dir!r}")
    resp.raise_for_status()

    entries = resp.json()
    txt_files = [e for e in entries if e["name"].endswith(".txt")]
    if not txt_files:
        raise RuntimeError(f"Ben-Yehuda: no .txt files in {author_dir!r}")

    texts: list[str] = []
    for entry in txt_files:
        raw_url = f"{RAW_BASE}/{author_dir}/{entry['name']}"
        try:
            r = requests.get(raw_url, timeout=30)
            r.raise_for_status()
            content = r.text.strip()
            # Strip any residual HTML tags
            content = _re.sub(r"<[^>]+>", "", content)
            if len(content) >= min_chars_per_file:
                texts.append(content)
                logger.debug("  got %d chars from %s", len(content), entry["name"])
        except Exception as exc:
            logger.warning("  skip %s: %s", entry["name"], exc)
        if delay:
            time.sleep(delay)

    if not texts:
        raise RuntimeError(
            f"Ben-Yehuda: all files in {author_dir!r} were too short or failed"
        )

    combined = normalize_whitespace(clean_hebrew(" ".join(texts)))
    logger.info(
        "Ben-Yehuda %s: %d files → %d chars after cleaning",
        author_dir, len(texts), len(combined),
    )
    return combined


def fetch_wikipedia_hebrew(categories: list[str] | None = None,
                           n_articles: int = 200,
                           delay: float = 0.15) -> str:
    """Fetch Hebrew Wikipedia articles from given categories.

    Collects article titles from each category via the MediaWiki API, then
    fetches plain-text extracts and concatenates them into one corpus.

    Parameters
    ----------
    categories :
        Hebrew category names (without the ``קטגוריה:`` prefix).
        Defaults to a science/technology mix for clearly modern vocabulary.
    n_articles :
        Approximate total number of articles to fetch across all categories.
    delay :
        Seconds between API calls.

    Returns
    -------
    str
        Cleaned, whitespace-normalised Hebrew text ready for tokenisation.
    """
    if categories is None:
        categories = [
            "מדע", "טכנולוגיה", "ביולוגיה", "פיזיקה",
            "כימיה", "מדעי_המחשב", "רפואה",
        ]

    API = "https://he.wikipedia.org/w/api.php"
    per_cat = max(1, n_articles // len(categories))
    # Wikipedia requires a descriptive User-Agent; anonymous requests get 403
    headers = {
        "User-Agent": "DeepImpostor/1.0 (Biblical Hebrew authorship study; "
                      "contact: shulman.jacob07@gmail.com)"
    }

    # ── Collect article titles ──────────────────────────────────────────
    titles: set[str] = set()
    for cat in categories:
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": f"קטגוריה:{cat}",
            "cmlimit": str(per_cat),
            "cmtype": "page",
            "format": "json",
        }
        try:
            r = requests.get(API, params=params, headers=headers, timeout=30)
            r.raise_for_status()
            for member in r.json().get("query", {}).get("categorymembers", []):
                titles.add(member["title"])
        except Exception as exc:
            logger.warning("Wikipedia: category %r failed: %s", cat, exc)
        time.sleep(delay)

    logger.info("Wikipedia: %d article titles collected", len(titles))

    # ── Fetch plain-text extracts ───────────────────────────────────────
    texts: list[str] = []
    for title in list(titles)[:n_articles]:
        params = {
            "action": "query",
            "prop": "extracts",
            "explaintext": True,
            "titles": title,
            "format": "json",
        }
        try:
            r = requests.get(API, params=params, headers=headers, timeout=30)
            r.raise_for_status()
            pages = r.json().get("query", {}).get("pages", {})
            for page in pages.values():
                extract = page.get("extract", "").strip()
                if len(extract) >= 300:
                    texts.append(extract)
        except Exception as exc:
            logger.warning("Wikipedia: article %r failed: %s", title, exc)
        time.sleep(delay)

    if not texts:
        raise RuntimeError("Wikipedia Hebrew: no articles fetched")

    combined = normalize_whitespace(clean_hebrew(" ".join(texts)))
    logger.info(
        "Wikipedia Hebrew: %d articles → %d chars after cleaning",
        len(texts), len(combined),
    )
    return combined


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