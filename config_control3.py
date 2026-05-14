"""Corpus registry for Control Test 3 — Genre-Stratified Biblical Hebrew.

PURPOSE
-------
This control test validates that the Deep Impostor pipeline distinguishes
stylometric GENRE signals within a single linguistic era (Classical Biblical
Hebrew, ~10th–4th c. BCE).

All 10 impostors are written in the same era and language register as Torah
— Classical Biblical Hebrew. The only variable is GENRE:

  - Poetry/liturgy    : Psalms
  - Wisdom/drama      : Job
  - Wisdom/aphorism   : Proverbs
  - Prophetic/poetic  : Isaiah
  - Prophetic/prose   : Jeremiah
  - Priestly/prophecy : Ezekiel
  - Prose narrative   : Samuel (I+II), Joshua
  - Historical prose  : Kings (I+II), Chronicles (I+II)

EXPECTED RESULTS
----------------
PCA  : 4-5 separated genre clusters (poetry / wisdom / prophecy / narrative /
       historical) — no single mega-cluster because impostors differ in genre.
Confusion matrix : distributed across multiple impostors, each Torah book
       voting for the impostor whose genre best matches its dominant style:
         Genesis/Exodus    → Samuel / Joshua  (narrative prose)
         Leviticus         → Ezekiel          (priestly legal)
         Deuteronomy       → Isaiah / Jeremiah (oratory / homiletic)
         Numbers           → mixed split

This validates that MsBERT learns fine-grained stylometric signals (genre
differences within an era), not just coarse era-level register.

FETCH SOURCES
-------------
  file           → already on disk (Psalms, Job from CT2; Torah targets)
  sefaria        → single-book fetch via existing fetch_sefaria_book_safe()
  sefaria_concat → fetch multiple books separately and concatenate
                   (used for Samuel I+II, Kings I+II, Chronicles I+II)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal


@dataclass(frozen=True)
class CorpusSpec:
    """Metadata for one corpus in the CT3 genre-stratified registry."""
    filename: str                            # stem → corpora/<filename>.txt
    role: Literal["target", "impostor"]
    era: str
    genre: str
    source: Literal["sefaria", "sefaria_concat", "file"]
    sefaria_refs: List[str] = field(default_factory=list)
    # For sefaria_concat: each inner list is one book's candidate refs (fallbacks)
    sefaria_parts: List[List[str]] = field(default_factory=list)
    notes: str = ""


# =============================================================
# TARGET CORPUS — 5 Torah books (already on disk)
# =============================================================
TARGET_BOOKS: List[CorpusSpec] = [
    CorpusSpec("genesis",     role="target", era="biblical", genre="narrative/legal",
               source="file"),
    CorpusSpec("exodus",      role="target", era="biblical", genre="narrative/legal",
               source="file"),
    CorpusSpec("leviticus",   role="target", era="biblical", genre="priestly legal",
               source="file"),
    CorpusSpec("numbers",     role="target", era="biblical", genre="narrative/legal",
               source="file"),
    CorpusSpec("deuteronomy", role="target", era="biblical", genre="legal/homiletic",
               source="file"),
]


# =============================================================
# IMPOSTOR CORPORA — 10 texts, genre-stratified Classical BH
# =============================================================
IMPOSTOR_BOOKS: List[CorpusSpec] = [

    # ── POETRY / LITURGY ─────────────────────────────────────────────
    CorpusSpec("psalms",   role="impostor", era="10th–5th c. BCE",
               genre="poetry/liturgy", source="file",
               notes="Already on disk from CT2. 150 chapters; Classical BH poetry."),

    # ── WISDOM LITERATURE ────────────────────────────────────────────
    CorpusSpec("job",      role="impostor", era="~6th c. BCE",
               genre="wisdom/drama", source="file",
               notes="Already on disk from CT2. Dramatic dialogue; archaic vocabulary."),

    CorpusSpec("proverbs", role="impostor", era="~10th–6th c. BCE",
               genre="wisdom/aphorism", source="sefaria",
               sefaria_refs=["Proverbs"],
               notes="31 chapters; terse aphoristic prose; Classical BH."),

    # ── MAJOR PROPHECY — POETIC ──────────────────────────────────────
    CorpusSpec("isaiah",   role="impostor", era="~8th–6th c. BCE",
               genre="prophetic/poetic", source="sefaria",
               sefaria_refs=["Isaiah"],
               notes="66 chapters; elevated poetic prophecy; rich imagery; Classical BH."),

    # ── MAJOR PROPHECY — PROSE ───────────────────────────────────────
    CorpusSpec("jeremiah", role="impostor", era="~7th–6th c. BCE",
               genre="prophetic/prose", source="sefaria",
               sefaria_refs=["Jeremiah"],
               notes="52 chapters; prose-heavy prophecy; autobiographical; late Classical BH."),

    # ── PRIESTLY PROPHECY ────────────────────────────────────────────
    CorpusSpec("ezekiel",  role="impostor", era="~6th c. BCE",
               genre="priestly/prophetic", source="sefaria",
               sefaria_refs=["Ezekiel"],
               notes="48 chapters; priestly legal + prophetic; bridges P-source and prophecy."),

    # ── PROSE NARRATIVE ──────────────────────────────────────────────
    CorpusSpec("samuel",   role="impostor", era="~11th–10th c. BCE",
               genre="prose narrative", source="sefaria_concat",
               sefaria_parts=[["I Samuel"], ["II Samuel"]],
               notes="I+II Samuel concatenated; court narrative; Classical BH prose."),

    CorpusSpec("joshua",   role="impostor", era="~13th–11th c. BCE",
               genre="conquest narrative", source="sefaria",
               sefaria_refs=["Joshua"],
               notes="24 chapters; military/conquest prose; early Classical BH."),

    # ── HISTORICAL PROSE ─────────────────────────────────────────────
    CorpusSpec("kings",    role="impostor", era="~10th–6th c. BCE",
               genre="historical narrative", source="sefaria_concat",
               sefaria_parts=[["I Kings"], ["II Kings"]],
               notes="I+II Kings concatenated; royal annals; late Classical BH."),

    CorpusSpec("chronicles", role="impostor", era="~4th c. BCE",
               genre="late BH historical", source="sefaria_concat",
               sefaria_parts=[["I Chronicles"], ["II Chronicles"]],
               notes="I+II Chronicles concatenated; Late Biblical Hebrew; "
                     "genealogical + historical; distinct from Kings despite parallel content."),
]


ALL_CORPORA: List[CorpusSpec] = TARGET_BOOKS + IMPOSTOR_BOOKS

TRAIN_FRACTION: float = 0.8
