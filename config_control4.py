"""Corpus registry for Control Test 4 — DTW-IF Anomaly Validation.

PURPOSE
-------
This control test validates that the DTW-IF detector (Step 12) correctly
identifies an out-of-distribution text as anomalous.

DESIGN
------
  Impostors : Same 10 Biblical Hebrew texts as the main pipeline.
              The DTW-IF model is trained on their switching patterns,
              so "in-distribution" = looks like these texts.

  Targets   : 5 Torah books  +  hebrew_wikipedia (6th "target")
              • Torah books → expected POSITIVE DTW-IF score (in-distribution)
              • wikipedia_he → expected NEGATIVE DTW-IF score (anomalous)

WHY wikipedia_he IS EXPECTED TO BE ANOMALOUS
---------------------------------------------
The DTW-IF Isolation Forest is fitted on 45-D DTW feature vectors built
from pair-wise switching patterns between the 10 Biblical Hebrew impostors.
These vectors capture how a text's JSD trace correlates with each impostor
pair's stylometric signature.

Torah books share the same language register (Classical Biblical Hebrew) and
compositional era as the impostors, so their switching patterns fall inside
the same region of feature space → long isolation path → positive score.

Modern Hebrew Wikipedia articles are encyclopedic, written in contemporary
Israeli Hebrew (21st c.), with uniform neutral style and no stylometric
affinity to any Biblical Hebrew pair.  Its DTW distances to all impostor
pairs are near-equal and structurally different from any Biblical Hebrew
switching pattern → short isolation path → negative score (anomaly).

VALIDATION LOGIC
----------------
  PASS  :  All 5 Torah books have positive DTW-IF scores
            wikipedia_he has a negative DTW-IF score
  FAIL  :  Any Torah book or wikipedia_he produces the wrong sign

This provides a sanity-check that DTW-IF is detecting genuine stylometric
anomalies and not just returning a constant.

CORPUS FILES
------------
All files are already on disk from earlier fetches:
  corpora/genesis.txt ... corpora/deuteronomy.txt   (main pipeline)
  corpora/isaiah.txt  ... corpora/ben_sira.txt      (main pipeline)
  corpora/wikipedia_he.txt                           (CT2 fetch)
No new fetching is required.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal


@dataclass(frozen=True)
class CorpusSpec:
    """Metadata for one corpus in the CT4 registry."""
    filename: str                          # stem → corpora/<filename>.txt
    role: Literal["target", "impostor"]
    era: str
    genre: str
    source: Literal["sefaria", "file"]
    sefaria_refs: List[str] = field(default_factory=list)
    max_chars: int | None = None           # truncate at load time (None = no limit)
    notes: str = ""


# =============================================================
# TARGET CORPUS
# 5 Torah books (Biblical Hebrew, in-distribution — should be POSITIVE)
# + wikipedia_he (Modern Hebrew, out-of-distribution — should be NEGATIVE)
# =============================================================
TARGET_BOOKS: List[CorpusSpec] = [
    # ── Biblical Hebrew targets (expected: DTW-IF > 0) ──────────────────
    CorpusSpec("genesis",      role="target", era="biblical", genre="narrative/legal",
               source="file",
               notes="Expected: positive DTW-IF (in-distribution with Biblical Hebrew)"),
    CorpusSpec("exodus",       role="target", era="biblical", genre="narrative/legal",
               source="file",
               notes="Expected: positive DTW-IF (in-distribution with Biblical Hebrew)"),
    CorpusSpec("leviticus",    role="target", era="biblical", genre="priestly legal",
               source="file",
               notes="Expected: positive DTW-IF (in-distribution with Biblical Hebrew)"),
    CorpusSpec("numbers",      role="target", era="biblical", genre="narrative/legal",
               source="file",
               notes="Expected: positive DTW-IF (in-distribution with Biblical Hebrew)"),
    CorpusSpec("deuteronomy",  role="target", era="biblical", genre="legal/homiletic",
               source="file",
               notes="Expected: positive DTW-IF (in-distribution with Biblical Hebrew)"),

    # ── Modern Hebrew target (expected: DTW-IF < 0, anomalous) ──────────
    CorpusSpec("wikipedia_he", role="target", era="2000s+", genre="encyclopedic prose",
               source="file",
               max_chars=200_000,
               notes="Contemporary Israeli Hebrew; uniform neutral style; "
                     "no affinity to any Biblical Hebrew impostor pair. "
                     "Truncated to 200k chars (~600 batches, comparable to Genesis) "
                     "to keep runtime manageable. "
                     "Expected: NEGATIVE DTW-IF score (anomaly flagged). "
                     "File already on disk from CT2."),
]


# =============================================================
# IMPOSTOR CORPORA — identical to main pipeline (config.py)
# 10 Biblical Hebrew texts spanning 10th–2nd c. BCE
# The DTW-IF Isolation Forest is fitted on these texts' switching patterns.
# =============================================================
IMPOSTOR_BOOKS: List[CorpusSpec] = [
    # --- Major Prophets ---
    CorpusSpec("isaiah",    role="impostor", era="8th–6th c. BCE", genre="prophetic",
               source="file",
               notes="66 chapters; Classical Biblical Hebrew prophecy"),
    CorpusSpec("jeremiah",  role="impostor", era="7th–6th c. BCE", genre="prophetic",
               source="file",
               notes="52 chapters; prose+poetry; Deuteronomistic influence"),
    CorpusSpec("ezekiel",   role="impostor", era="6th c. BCE", genre="prophetic",
               source="file",
               notes="48 chapters; priestly-visionary style"),

    # --- Minor Prophet ---
    CorpusSpec("amos",      role="impostor", era="8th c. BCE", genre="prophetic",
               source="file",
               notes="9 chapters; terse oracular style"),

    # --- Poetry / Wisdom ---
    CorpusSpec("psalms",    role="impostor", era="10th–5th c. BCE", genre="poetry/liturgy",
               source="file",
               notes="150 chapters; diverse liturgical poetry"),
    CorpusSpec("proverbs",  role="impostor", era="10th–4th c. BCE", genre="wisdom",
               source="file",
               notes="31 chapters; aphoristic wisdom"),
    CorpusSpec("job",       role="impostor", era="~6th c. BCE", genre="wisdom/poetry",
               source="file",
               notes="42 chapters; archaic vocabulary; most linguistically distinct"),

    # --- Historical Narrative ---
    CorpusSpec("samuel",    role="impostor", era="10th–8th c. BCE", genre="historical narrative",
               source="file",
               notes="I+II Samuel concatenated; DtrH prose"),
    CorpusSpec("kings",     role="impostor", era="10th–6th c. BCE", genre="historical narrative",
               source="file",
               notes="I+II Kings concatenated; Deuteronomistic editorial frame"),

    # --- Late Biblical Hebrew bridge ---
    CorpusSpec("ben_sira",  role="impostor", era="~180 BCE", genre="wisdom",
               source="file",
               notes="Cairo Genizah Hebrew fragments; transitional BH→MH register"),
]


ALL_CORPORA: List[CorpusSpec] = TARGET_BOOKS + IMPOSTOR_BOOKS

TRAIN_FRACTION: float = 0.8
