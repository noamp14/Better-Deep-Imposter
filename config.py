"""Corpus registry — single source of truth for Phase 1+.

Every script that loads corpus data reads this file instead of hardcoding
names and Sefaria refs. To add a corpus, edit this module; no other
changes needed.

`sefaria_refs` is a list of candidates tried in order by fetch_corpora.py.
For multi-book specs (samuel = I+II Samuel, kings = I+II Kings), the fetcher
concatenates all listed refs in order rather than trying them as fallbacks.
These "concat" filenames are listed in fetch_corpora._CONCAT_SPECS.

NOTE: The 5 Torah books are used as the current proof-of-concept target.
The full Old Testament (39 books) is the ultimate goal and will be added
in a later phase once the pipeline is validated on the Torah.

IMPOSTOR SET v2 (Phase B): Replaced Mishnaic/Tannaitic set (180 BCE–250 CE)
with diverse Biblical Hebrew texts (10th–2nd c. BCE). The Mishnaic set caused
all Torah books to score as OOD from the same narrow cluster, preventing
any intra-Torah differentiation for Documentary Hypothesis analysis.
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
# 10 texts spanning 10th–2nd century BCE, covering the full range
# of Biblical Hebrew registers:
#   - Prophetic literature (Isaiah, Jeremiah, Ezekiel, Amos)
#   - Poetry / Wisdom (Psalms, Proverbs, Job)
#   - Historical narrative (Samuel I+II combined, Kings I+II combined)
#   - Late Biblical Hebrew bridge text (Ben Sira ~180 BCE)
#
# Rationale for replacing the Mishnaic set:
#   All prior impostors were Mishnaic/Tannaitic (180 BCE–250 CE), a
#   single narrow register of late/Middle Hebrew. MsBERT correctly
#   flagged Torah as out-of-distribution from that cluster, preventing
#   any meaningful intra-Torah differentiation. Biblical Hebrew impostors
#   share the same language register as Torah and span multiple
#   compositional eras, enabling Documentary Hypothesis analysis.
# =============================================================
IMPOSTOR_BOOKS: List[CorpusSpec] = [
    # --- Major Prophets (8th–6th century BCE) ---
    # NOTE: Isaiah removed from impostors — it is used as an OOD target in
    # granularity runs (--granularity flag). Having it in both impostor training
    # and OOD target would bias the DTW-IF boundary toward it.
    CorpusSpec("jeremiah",         ["Jeremiah"],
               role="impostor", era="7th–6th c. BCE", genre="prophetic",
               notes="52 chapters; prose+poetry mix; strong Deuteronomistic "
                     "influence; stylistically close to Deuteronomy"),
    CorpusSpec("ezekiel",          ["Ezekiel"],
               role="impostor", era="6th c. BCE", genre="prophetic",
               notes="48 chapters; priestly-visionary style; closest to P source"),

    # --- Minor Prophets ---
    CorpusSpec("amos",             ["Amos"],
               role="impostor", era="8th c. BCE", genre="prophetic",
               notes="9 chapters; earliest canonical prophet; terse oracular style"),

    # --- Poetry / Wisdom ---
    CorpusSpec("psalms",           ["Psalms"],
               role="impostor", era="10th–5th c. BCE", genre="poetry/liturgy",
               notes="150 chapters; most tokens of any single book; diverse "
                     "sub-genres (lament, hymn, royal, wisdom)"),
    CorpusSpec("proverbs",         ["Proverbs"],
               role="impostor", era="10th–4th c. BCE", genre="wisdom",
               notes="31 chapters; aphoristic wisdom; parallel bi-cola structure"),
    CorpusSpec("job",              ["Job"],
               role="impostor", era="uncertain (c. 6th c. BCE?)", genre="wisdom/poetry",
               notes="42 chapters; archaic vocabulary; non-standard syntax; "
                     "most linguistically distinct of any HB book"),

    # --- Historical Narrative (Deuteronomistic History + Chronicler) ---
    CorpusSpec("samuel",           ["I Samuel", "II Samuel"],
               role="impostor", era="10th–8th c. BCE (composed)", genre="historical narrative",
               notes="I Samuel (31 ch) + II Samuel (24 ch) concatenated = 55 chapters; "
                     "DtrH prose; closely related to Jeremiah source style; "
                     "sefaria_refs lists both books — fetcher concatenates them"),
    CorpusSpec("kings",            ["I Kings", "II Kings"],
               role="impostor", era="10th–6th c. BCE (composed)", genre="historical narrative",
               notes="I Kings (22 ch) + II Kings (25 ch) = 47 chapters; "
                     "Deuteronomistic editorial frame; annalistic prose"),
    CorpusSpec("chronicles",       ["I Chronicles", "II Chronicles"],
               role="impostor", era="4th c. BCE (composed)", genre="historical narrative",
               notes="I Chronicles (29 ch) + II Chronicles (36 ch) = 65 chapters; "
                     "Chronicler's distinctive late Biblical Hebrew; reworks Samuel/Kings "
                     "with Priestly-Levitical perspective; fills Isaiah's slot; "
                     "sefaria_refs lists both books — fetcher concatenates them"),

    # --- Late Biblical Hebrew bridge (2nd c. BCE) ---
    CorpusSpec("ben_sira",         ["Ben Sira"],
               role="impostor", era="~180 BCE", genre="wisdom",
               notes="Cairo Genizah Hebrew fragments; ~51 chapters with gaps; "
                     "transitional BH→MH register; bridges biblical and rabbinic"),

    # --- Five Megillot + additional Biblical Hebrew registers (v3 expansion) ---
    CorpusSpec("ruth",             ["Ruth"],
               role="impostor", era="10th–6th c. BCE", genre="short narrative",
               notes="4 chapters; elegant classical Hebrew prose; "
                     "often attributed to same circle as Samuel; "
                     "adds short-narrative register to impostor set"),
    CorpusSpec("esther",           ["Esther"],
               role="impostor", era="4th–3rd c. BCE", genre="short narrative",
               notes="10 chapters; late Biblical Hebrew prose; "
                     "Persian court setting; distinct administrative vocabulary"),
    CorpusSpec("lamentations",     ["Lamentations"],
               role="impostor", era="6th c. BCE", genre="poetry/lament",
               notes="5 chapters; acrostic dirge poems; attributed to Jeremiah circle; "
                     "dense poetic grief register; distinct from narrative prose"),
    CorpusSpec("song_of_songs",    ["Song of Songs"],
               role="impostor", era="uncertain (10th–3rd c. BCE)", genre="poetry/lyric",
               notes="8 chapters; erotic lyric poetry; unique vocabulary; "
                     "most distinctive register in the Hebrew Bible"),
    CorpusSpec("ecclesiastes",     ["Ecclesiastes"],
               role="impostor", era="3rd c. BCE", genre="wisdom/philosophical",
               notes="12 chapters; late Biblical Hebrew; philosophical prose; "
                     "Persian/Hellenistic loanwords; pessimistic wisdom register"),
    CorpusSpec("ezra_nehemiah",    ["Ezra", "Nehemiah"],
               role="impostor", era="5th–4th c. BCE", genre="historical/memoir",
               notes="Ezra (10 ch) + Nehemiah (13 ch) = 23 chapters concatenated; "
                     "late Biblical Hebrew; mixed prose memoir + administrative lists; "
                     "sefaria_refs lists both books — fetcher concatenates them"),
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