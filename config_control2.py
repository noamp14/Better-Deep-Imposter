"""Corpus registry for Control Test 2 — Ancient vs. Modern Hebrew mix.

PURPOSE
-------
This control test validates that the Deep Impostor pipeline correctly
distinguishes Biblical Hebrew from later/modern Hebrew registers.

The impostor set deliberately mixes:
  - 3 ancient Biblical Hebrew texts   (should be IN-distribution with Torah)
  - 1 bridge text (~180 BCE)          (should be borderline)
  - 1 Rabbinic Hebrew text (~200 CE)  (should be mild OOD)
  - 4 modern Hebrew revival texts     (~1900–1940s, clear OOD)
  - 2 contemporary/modern Hebrew      (2000s+, strong OOD)

EXPECTED RESULTS
----------------
PCA  : Two well-separated clouds — ancient Biblical cluster vs. modern cluster.
IF   : Ancient impostors green; modern impostors red (anomalous).
Attribution : Torah books should attribute only to the 3 ancient impostors,
              never to modern Hebrew texts.

This validates that the model has learned genuine stylometric signals rather
than surface noise.

TARGETS
-------
Same 5 Torah books as the main run (already fetched in corpora/).

FETCH SOURCES
-------------
  sefaria    → existing Sefaria chapter-walk fetcher (fetch_corpora.py)
  benyehuda  → Project Ben-Yehuda GitHub dump (fetch_control2.py)
  wikipedia  → Hebrew Wikipedia API             (fetch_control2.py)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal


@dataclass(frozen=True)
class CorpusSpec:
    """Metadata for one corpus in the control-test registry."""
    filename: str                          # stem → corpora/<filename>.txt
    role: Literal["target", "impostor"]
    era: str
    genre: str
    source: Literal["sefaria", "benyehuda", "wikipedia_he", "file"]
    sefaria_refs: List[str] = field(default_factory=list)
    benyehuda_dir: str = ""                # directory in public_domain_dump/txt/
    notes: str = ""


# =============================================================
# TARGET CORPUS — 5 Torah books (same as main run, already on disk)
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
# IMPOSTOR CORPORA — 10 texts spanning ~6th c. BCE to 2020s CE
# =============================================================
IMPOSTOR_BOOKS: List[CorpusSpec] = [

    # ── ANCIENT BIBLICAL HEBREW (should be in-distribution with Torah) ──
    CorpusSpec("psalms",    role="impostor", era="10th–5th c. BCE",
               genre="poetry/liturgy", source="sefaria",
               sefaria_refs=["Psalms"],
               notes="150 chapters; diverse liturgical poetry; Classical BH"),
    CorpusSpec("job",       role="impostor", era="~6th c. BCE",
               genre="wisdom/poetry", source="sefaria",
               sefaria_refs=["Job"],
               notes="42 chapters; archaic vocabulary; Classical BH"),
    CorpusSpec("ben_sira",  role="impostor", era="~180 BCE",
               genre="wisdom", source="sefaria",
               sefaria_refs=["Ben Sira"],
               notes="Bridge text; transitional BH→MH; Cairo Genizah fragments"),

    # ── RABBINIC HEBREW (~200 CE) ──
    CorpusSpec("mishnah_berakhot", role="impostor", era="~200 CE",
               genre="legal halakhah", source="sefaria",
               sefaria_refs=["Mishnah Berakhot"],
               notes="First tractate of Mishnah; clear MH syntax break from BH"),

    # ── HEBREW REVIVAL / EARLY MODERN (~1890–1950) ──
    CorpusSpec("bialik",    role="impostor", era="~1890–1934",
               genre="modern poetry", source="benyehuda",
               benyehuda_dir="bialik_hayim_nahman",
               notes="H.N. Bialik — national Hebrew poet; revival register"),
    CorpusSpec("agnon",     role="impostor", era="~1910–1966",
               genre="modern narrative prose", source="benyehuda",
               benyehuda_dir="agnon_shmuel_yosef",
               notes="S.Y. Agnon — Nobel laureate; modern narrative Hebrew"),
    CorpusSpec("brenner",   role="impostor", era="~1900–1921",
               genre="modern realist prose", source="benyehuda",
               benyehuda_dir="brenner_yosef_hayim",
               notes="Y.H. Brenner — modern realist; stark prose; clear MH"),
    CorpusSpec("alterman",  role="impostor", era="~1934–1970",
               genre="modern poetry", source="benyehuda",
               benyehuda_dir="alterman_natan",
               notes="Nathan Alterman — urban modernist poetry; colloquial MH"),

    # ── CONTEMPORARY HEBREW (2000s+) ──
    CorpusSpec("amichai",   role="impostor", era="~1948–2000",
               genre="contemporary poetry", source="benyehuda",
               benyehuda_dir="amichai_yehuda",
               notes="Yehuda Amichai — colloquial, everyday modern Hebrew; "
                     "most striking contrast to biblical poetry register"),
    CorpusSpec("wikipedia_he", role="impostor", era="2000s+",
               genre="encyclopedic prose", source="wikipedia_he",
               notes="Hebrew Wikipedia science/technology articles; "
                     "contemporary standard Israeli Hebrew; clear 21st-century register"),
]


ALL_CORPORA: List[CorpusSpec] = TARGET_BOOKS + IMPOSTOR_BOOKS

TRAIN_FRACTION: float = 0.8
