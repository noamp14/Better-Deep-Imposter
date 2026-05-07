"""Corpus registry — single source of truth for Phase 1+.

Every script that loads corpus data reads this file instead of hardcoding
names and Sefaria refs. To add a corpus, edit this module; no other
changes needed.

`sefaria_refs` is a list of candidates tried in order. Sefaria's API
occasionally renames things (e.g. "Mishnah Avot" ↔ "Pirkei Avot"), so
listing fallbacks makes the fetcher survive those changes.

NOTE: The 5 Torah books are used as the current proof-of-concept target.
The full Old Testament (39 books) is the ultimate goal and will be added
in a later phase once the pipeline is validated on the Torah.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal


@dataclass(frozen=True)
class CorpusSpec:
    """Metadata for one corpus in our collection."""
    filename: str              # local file stem: "genesis" -> corpora/genesis.txt
    sefaria_refs: List[str]    # candidate refs tried in order
    role: Literal["target", "impostor"]
    era: str                   # rough period label (used in plots/tables)
    genre: str                 # rough genre label (used in plots/tables)
    notes: str = ""            # free-form commentary for the thesis


# =============================================================
# TARGET CORPUS — the text under investigation (never trained on)
# Currently: Torah (5 books) as proof-of-concept.
# Future: extend to full Old Testament (39 books).
# =============================================================
TARGET_BOOKS: List[CorpusSpec] = [
    CorpusSpec("genesis",      ["Genesis"],
               role="target", era="biblical", genre="narrative/legal",
               notes="J, E, P sources interwoven per Documentary Hypothesis"),
    CorpusSpec("exodus",       ["Exodus"],
               role="target", era="biblical", genre="narrative/legal",
               notes="Contains Covenant Code (E), Priestly material (P)"),
    CorpusSpec("leviticus",    ["Leviticus"],
               role="target", era="biblical", genre="priestly legal",
               notes="Almost entirely P source; Holiness Code chs 17-26"),
    CorpusSpec("numbers",      ["Numbers"],
               role="target", era="biblical", genre="narrative/legal",
               notes="Mix of J, E, P per standard DH"),
    CorpusSpec("deuteronomy",  ["Deuteronomy"],
               role="target", era="biblical", genre="legal/homiletic",
               notes="D source — stylistically distinct from tetrateuch"),
]


# =============================================================
# IMPOSTOR CORPORA — reference points for stylistic comparison
# 10 texts spanning ~180 BCE to ~250 CE, three genre clusters:
#   - Wisdom literature (Ben Sira)
#   - Mishnaic legal (6 tractates from different legal domains)
#   - Tosefta supplement (3 discursive expansions)
# =============================================================
IMPOSTOR_BOOKS: List[CorpusSpec] = [
    # --- Wisdom ---
    CorpusSpec("ben_sira",         ["Ben Sira"],
               role="impostor", era="~180 BCE", genre="wisdom",
               notes="Hebrew fragments from Cairo Genizah; gaps at chs 17,22-24,29,36"),

    # --- Mishnah (legal, terse, ~200 CE) ---
    CorpusSpec("pirkei_avot",      ["Pirkei Avot", "Mishnah Avot"],
               role="impostor", era="~200 CE", genre="ethical maxims",
               notes="Mishnaic Hebrew; ethical/aphoristic register"),
    # mishnah_berakhot (55 chunks) and mishnah_yoma (74 chunks) were replaced
    # because they had too few tokens for reliable training and held-out eval.
    # Replacements chosen for size (>200 chunks) and genre diversity.
    # mishnah_ketubot was isolated far outside the Mishnah cluster in PCA
    # (its marriage-contract vocabulary, monetary formulae and Aramaic loanwords
    # push it ~3 SD from the other tractates).
    # mishnah_bava_metzia failed Sefaria fetch ("all refs exhausted") and was
    # replaced with mishnah_bava_batra — same "three Bavot" civil cluster,
    # 10 chapters covering property rights, commerce and inheritance.
    CorpusSpec("mishnah_bava_batra", ["Mishnah Bava Batra"],
               role="impostor", era="~200 CE", genre="civil halakhah",
               notes="10 chapters; property rights, commerce, inheritance — "
                     "replaces mishnah_bava_metzia (Sefaria fetch failed)"),
    CorpusSpec("mishnah_shabbat",  ["Mishnah Shabbat"],
               role="impostor", era="~200 CE", genre="legal halakhah",
               notes="24 chapters; casuistic Sabbath law"),
    CorpusSpec("mishnah_sanhedrin", ["Mishnah Sanhedrin"],
               role="impostor", era="~200 CE", genre="legal halakhah",
               notes="Courts, capital punishment, judicial procedure"),
    CorpusSpec("mishnah_bava_kamma", ["Mishnah Bava Kamma"],
               role="impostor", era="~200 CE", genre="civil halakhah",
               notes="Damages, torts, theft — civil/monetary law"),
    CorpusSpec("mishnah_hullin",   ["Mishnah Chullin", "Mishnah Hullin"],
               role="impostor", era="~200 CE", genre="ritual halakhah",
               notes="12 chapters; dietary laws, slaughter — replaces mishnah_yoma"),

    # --- Tosefta (supplement, discursive, ~250 CE) ---
    CorpusSpec("tosefta_berakhot", ["Tosefta Berakhot"],
               role="impostor", era="~250 CE", genre="tannaitic supplement",
               notes="Discursive supplement to Mishnah Berakhot"),
    CorpusSpec("tosefta_shabbat",  ["Tosefta Shabbat"],
               role="impostor", era="~250 CE", genre="tannaitic supplement",
               notes="Discursive supplement to Mishnah Shabbat"),
    CorpusSpec("tosefta_bava_batra", ["Tosefta Bava Batra"],
               role="impostor", era="~250 CE", genre="tannaitic supplement",
               notes="11 chapters; property/commerce supplement — replaces "
                     "tosefta_bava_kamma (Sefaria fetch failed) and "
                     "tosefta_sanhedrin (quoted Torah too heavily)"),
]


ALL_CORPORA: List[CorpusSpec] = TARGET_BOOKS + IMPOSTOR_BOOKS


# =============================================================
# Split configuration (used by manifest.py)
# =============================================================

# Fraction of each impostor corpus used for contrastive training.
# The remainder is held out for evaluation.
TRAIN_FRACTION: float = 0.8

# "contiguous" = first 80% train, last 20% test — safer for style analysis
# because it avoids adjacent-chunk leakage between train and test.
# "random"     = shuffle then split — useful for ablations.
DEFAULT_SPLIT_STRATEGY: Literal["contiguous", "random"] = "contiguous"

# Target corpus (Torah) chunks are never used for training.
TARGET_SPLIT: str = "test"