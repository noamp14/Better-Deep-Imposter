"""Fetch the two impostor books and save them locally.

Picks Ben Sira and Pirkei Avot because they're the two Phase A impostors
reliably available through Sefaria's public API. Uses `fetch_sefaria_book`
to walk every chapter — a book-level single-ref call to Sefaria only
returns Chapter 1, which silently gives you a fraction of the real corpus.
"""

from __future__ import annotations

from pathlib import Path

from data import fetch_sefaria_book, save_corpus
from utils import set_seed, setup_logging


IMPOSTORS = {
    "ben_sira": "Ben Sira",         # c. 180 BCE, wisdom lit, biblical-adjacent
    "pirkei_avot": "Pirkei Avot",   # c. 200 CE, Mishnaic Hebrew, clearly later
}


def main(out_dir: Path) -> None:
    logger = setup_logging()
    set_seed()
    out_dir.mkdir(parents=True, exist_ok=True)

    for filename, sefaria_ref in IMPOSTORS.items():
        logger.info("Downloading %s ...", sefaria_ref)
        text = fetch_sefaria_book(sefaria_ref)
        save_corpus(text, out_dir / f"{filename}.txt")

    logger.info("Done. %d impostor books saved to %s", len(IMPOSTORS), out_dir)


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("corpora")
    main(out)