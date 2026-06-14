# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Deep Impostor for Old Testament** — Jacob Shulman & Noam Anteby, Braude College.  
Advisors: Prof. Zeev Volkovich, Dr. Renata Avros.

Applies the Deep Impostor method (Volkovich-Avros 2025) to Hebrew biblical authorship analysis. The pipeline trains **BEREL** (`dicta-il/BEREL`) with contrastive learning using Gaussian embeddings and JSD distance, then analyses Torah books against 15 impostor corpora to detect stylistic anomalies consistent with the Documentary Hypothesis.

Primary entry point: `run_multi_impostor.py`. Production runs are executed via `phase_b_colab.ipynb` on Google Colab with A100 GPU.

---

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# RECOMMENDED production workflow:
python run_multi_impostor.py --train-only        # train + save checkpoint (skips tournament)
python run_multi_impostor.py --run-final         # chapter attribution + K-medoids (Run I methodology)

# Granularity runs (wholebook / quarterly / chapters)
python run_multi_impostor.py --granularity wholebook
python run_multi_impostor.py --granularity quarterly --gran-checkpoint results/run_wholebook/run_wholebook_checkpoint.pkl
python run_multi_impostor.py --granularity chapters

# Run D — Nearest-Neighbour JSD tournament
python run_multi_impostor.py --nn-jsd

# Run E — Mean-chunk JSD tournament
python run_multi_impostor.py --mean-chunk-jsd

# Run F — Binary-signal quarter attribution + DTW + IF (impostor-trained)
python run_multi_impostor.py --run-f

# Run G — Binary-signal chapter attribution + DTW + IF (impostor-trained)
python run_multi_impostor.py --run-g

# Run H — Same as Run G but IF trained on Torah chapters (not impostors)
python run_multi_impostor.py --run-h

# Run I — Same as Run H + K-medoids (k=2) data-driven threshold (PAPER METHODOLOGY)
python run_multi_impostor.py --run-i

# Run all unit tests (no network, no model download required)
python -m unittest discover tests -v

# Fetch all impostor corpora from Sefaria
python fetch_corpora.py

# Check which corpora are present
python manifest.py
```

Runs D/F/G/H/I and --run-final all auto-detect the checkpoint at
`results/run_wholebook/run_wholebook_checkpoint.pkl` — no `--gran-checkpoint` flag needed.

Results directories: `results/run_wholebook/`, `results/run_f/`, `results/run_g/`,
`results/run_h/`, `results/run_i/`, `results/final/`

---

## Current Architecture (as of May 2026)

### Backbone
**BEREL** (`dicta-il/BEREL`) — classical/ancient Hebrew BERT. NOT MsBERT. BEREL is trained
on classical Hebrew texts (Bible, Talmud, Midrash) and is the correct backbone for biblical
stylometry.

### Training — SINGLE PHASE (no freeze)

```python
EPOCHS      = 10       # single phase — no var_head freeze
ENCODER_LR  = 2e-5     # shared BEREL encoder LR (low to preserve Hebrew representations)
HEAD_LR     = 1e-4     # per-book head LR (heads start from random init)
```

Single phase with `BookHeadBank`. Achieves **100% test accuracy** on impostor classification.

**`--train-only` flag**: saves checkpoint after training (before Step 11 tournament) and exits.
Use this before `--run-final` to avoid the ~25 min tournament detour on the first run.

### Algorithm (two-unit structure)
- **Batch** = 50 tokens (`CHUNK_SIZE`) — atomic unit BEREL processes
- **Chunk** = k=5 batches = 250 tokens — one signal sample (`BATCHES_PER_CHUNK`)
- Training and profile construction operate on batches (max data volume)

### Module responsibilities

| Module | Role |
|---|---|
| `config.py` | Single source of truth for corpora. Defines `TARGET_BOOKS` (5 Torah books) and `IMPOSTOR_BOOKS` (15 texts). All corpus additions/changes go here only. |
| `model.py` | `HebrewBERTEncoder`: BEREL backbone. `BookHeadBank`: per-impostor head bank, one (mean_head, var_head) pair per impostor. `mean_head` and `var_head` are both Linear 768→768; `var_head` uses Softplus + 1e-6 floor. `PairHead`: pair-specific projections. `inject_noise`: Sen2Pro-style perturbation. Uses `attn_implementation="eager"` to avoid SDPA compatibility issues. |
| `distances.py` | `jsd_gaussian`: moment-matched JSD between diagonal Gaussians. `w2_gaussian_diag`: closed-form W2. Both accept batched tensors, return shape `(batch,)`. |
| `losses.py` | `JSDContrastiveLoss`: hinge loss. `ChunkPairDataset`: balanced same/different-author pair sampler. |
| `profiles.py` | `build_profile`: embeds all chunks, aggregates via law of total variance. Returns `AuthorProfile(mu, var, chunk_mus, chunk_vars)`. |
| `preprocessing.py` | `clean_hebrew`: strips Niqqud+Teamim (U+0591–U+05C7) AND HTML entities (&nbsp; &amp; etc). `chunk_tokens`: fixed-size non-overlapping chunks. Note: `clean_hebrew` is NOT imported at module level in `run_multi_impostor.py` — always use a local `from preprocessing import clean_hebrew` inside the block that needs it (use alias like `_clean_heb_rg`). |
| `data.py` | Sefaria API fetcher. `fetch_sefaria_book_safe` tries multiple refs in order. `load_corpus`/`save_corpus` for local I/O. `load_book_chapters` / `CHAPTER_SEP` for chaptered files. |
| `dtw_signal.py` | `smooth_signal`: moving average. `align_with_dtw`: DTW warping with Sakoe-Chiba band, two-level try/except fallback. |
| `utils.py` | Constants (`MODEL_NAME`, `CHUNK_SIZE`, `BATCHES_PER_CHUNK`), `set_seed`, `setup_logging`. |
| `run_multi_impostor.py` | Main pipeline: Steps 1–17+. Trains, profiles, evaluates, plots, runs IF OOD detection, Run D–I, Final Run. |
| `generate_report.py` | Standalone report generator — reads JSON results and produces formatted output. |
| `phase2_report.tex` | LaTeX source for the Phase 2 academic report. |
| `poster_a0.tex` | LaTeX source for the A0 conference poster. |

### Current Impostor Set (15 texts — v3 expansion)

```
jeremiah, ezekiel, amos, psalms, proverbs, job,
samuel, kings, chronicles, ben_sira,
esther, lamentations, song_of_songs, ecclesiastes, ezra_nehemiah
```

Expanded from 10 → 15 in v3. All from Hebrew Bible / Second Temple period.
Pair count: C(15,2) = **105 pairs** (was 45 with 10 impostors).
The 45D feature vectors in Run F/G/H/I are now **105D**.

**Why each was added:**
- `esther` — late BH prose; Persian administrative register
- `lamentations` — acrostic poetry; grief register; Jeremiah circle
- `song_of_songs` — lyric poetry; most unique vocabulary in HB
- `ecclesiastes` — philosophical wisdom; Hellenistic-era BH
- `ezra_nehemiah` — administrative memoir; legal register; closest to Covenant Code

**Isaiah is intentionally excluded from impostors** — it is used as an OOD target in
granularity runs. Having it in both training and OOD scoring would bias the IF boundary.

### Key constants (`utils.py`)
```python
MODEL_NAME        = "dicta-il/BEREL"   # classical Hebrew BERT
CHUNK_SIZE        = 50                  # tokens per batch
BATCHES_PER_CHUNK = 5                   # k for signal averaging
```

---

## Run Hierarchy (F → G → H → I → Final)

All runs share the same core algorithm (binary-signal → 105D → DTW → scoring).
They differ only in **segmentation** and **how the IF threshold is set**:

| Run | Segments | IF trained on | Threshold method | Key output |
|-----|----------|--------------|-----------------|------------|
| **F** | 20 quarters | 15×15 impostor DTW matrix | fixed contamination=0.1 | Closest impostor per quarter |
| **G** | ~187 chapters | 15×15 impostor DTW matrix | fixed contamination=0.1 | All scores negative (Torah OOD from impostors) |
| **H** | ~187 chapters | 187×15 Torah DTW matrix | fixed contamination=0.1 | ~10 anomalous chapters (fixed %) |
| **I** | ~187 chapters | 187×15 Torah DTW matrix | **K-medoids k=2 natural gap** | **61/187 anomalous, silhouette=0.623** |
| **Final** | ~187 chapters | 187×15 Torah DTW matrix | K-medoids k=2 | Output to `results/final/` |

**Run I is the paper methodology** (Volkovich-Avros §3.4).

---

## Run I — K-medoids Clustering (Paper Methodology)

### Algorithm

1. Build 187×15 Torah chapter DTW matrix (each chapter → 105D binary-signal → DTW vs 15 impostors → 15D)
2. Fit `IsolationForest(contamination="auto")` on the **Torah DTW matrix** (not impostors)
3. Get raw IF score per chapter (continuous, no threshold)
4. Run `KMeans(k=2)` on the 1D score vector → finds natural gap
5. Label the lower-mean cluster as anomalous (IF semantics: lower = more isolated)
6. Natural threshold = midpoint between max(anomalous cluster) and min(normal cluster)
7. Silhouette score measures separation quality (0=random, 1=perfect)

### Why K-means instead of fixed contamination
- Fixed `contamination=0.1` forces exactly 10% anomalies — arbitrary
- K-medoids finds the **natural gap** in the score distribution — data-driven
- Equivalent to K-medoids on 1D (means ≈ medoids when k=2 on 1D data)

### Run I Results (15 impostors, 187 chapters)

```
n_chapters:    187
n_anomalous:   61 / 187  (33%)
silhouette:    0.623  (strong separation — genuine gap exists)
threshold:     +0.0360  (natural K-medoids boundary)
```

**Impostor IF scores through Torah-trained IF** (how impostor style compares to Torah normal):
```
ben_sira       -0.138   ← most foreign to Torah style
proverbs       -0.133
psalms         -0.122
job            -0.111
lamentations   -0.068
amos           -0.024
ezra_nehemiah  -0.018
song_of_songs  -0.018
kings          -0.013
chronicles     -0.009
samuel         -0.003
esther         +0.002   ← closest to Torah normal style
ezekiel        +0.003
jeremiah       +0.014
ecclesiastes   +0.035   ← most Torah-like of all impostors
```

**Key anomalous chapters by book:**
- **Genesis**: Ch 5, 10, 15, 23–26 → genealogy lists (P), narrative outliers → Job/Kings
- **Exodus**: Ch 14–15 → Song of the Sea (poetry) → Lamentations; Ch 20–23 → Covenant Code (legal) → Ezra-Nehemiah
- **Leviticus**: Ch 13 (score −0.131, most anomalous) → skin disease laws; Ch 18, 27 → Holiness Code
- **Numbers**: Ch 9, 17, 19, 25–28 → scattered priestly/census chapters
- **Deuteronomy**: Ch 26, 28, 32–33 → curses + poems → Lamentations; Ch 21–24 → family law → Ezra-Nehemiah

**Interpretation**: The model independently recovers the same chapter-level boundaries that
Documentary Hypothesis scholars attribute to different sources (J/E/P/D):
1. **Poetry embedded in prose** (Ex 15, Deut 32–33) → ancient poems, stylistically distinct
2. **P-source genealogy lists** (Gen 5, 10) → formulaic priestly register
3. **Legal code sections** (Ex 20–23, Deut 21–25) → administrative Hebrew like Ezra-Nehemiah

---

## Run F/G/H Results Summary

### Run F (quarters, IF on impostors)
Per-book dominant stylistic affinity:
| Book | Closest impostor | DTW |
|------|-----------------|-----|
| Genesis | Kings | 1.77 |
| Exodus | Jeremiah | 1.99 |
| Leviticus | **Ezekiel** | 1.82 |
| Numbers | Jeremiah | 2.02 |
| Deuteronomy | **Jeremiah** | 1.92 |

Leviticus → Ezekiel (all 4 quarters) is the strongest signal — priestly P-source.
Deuteronomy Q2: DTW to Jeremiah = **1.12** (smallest in dataset).

### Run G/H (chapters, IF on impostors / Torah)
- Run G: All IF scores negative — Torah is OOD from impostor manifold (expected)
- Run H: ~10 chapters flagged with fixed 10% threshold (arbitrary)
- Run I: 61/187 chapters flagged with data-driven threshold (use this one)

---

## What Works / What Doesn't

### Works well
- **Training**: 100% test accuracy on all 15 impostor books
- **Run I K-medoids**: silhouette=0.623 → genuine two-cluster structure in Torah chapters
- **Genre separation**: Poetry impostors (Psalms, Proverbs, Job, Lamentations, Song of Songs) always score far from narrative Torah
- **Documentary Hypothesis recovery**: Model finds P-source, D-source, legal registers independently
- **Leviticus → Ezekiel**: Strongest and most consistent signal across all runs

### Limited signal
- **Run D / Run E**: Tournament votes fragmented; MPAR margins ~0.003–0.008 (noise level). Kept for completeness.
- **Run G/H IF labels**: All negative (G) or fixed-% (H) — use Run I instead.
- Step 11 (pair tournament) and Step 17 (final verdict) removed from `--run-final` as unused.

---

## Important Implementation Notes

- **BEREL not MsBERT** — `MODEL_NAME = "dicta-il/BEREL"`. Do not substitute.
- **`clean_hebrew` is NOT at module level** in `run_multi_impostor.py`. Every block that needs it must do a local import: `from preprocessing import clean_hebrew as _clean_heb_XX`. This pattern is required — a NameError will occur otherwise.
- **`clean_hebrew` now strips HTML entities** — `&nbsp;`, `&amp;`, `&#x05BE;` etc. from Sefaria API. Fixed in `preprocessing.py` and `data.py`.
- **`jsd_gaussian` expects tensors**, not numpy arrays. Use `.expand(N, -1)` for broadcasting.
- **`torah_cls_by_book[book]`** — raw BEREL CLS vectors (N_book, 768) on CPU. Built during Step 8. Required by Runs D, F, G, H, I.
- **`impostor_cls_train[imp]`** — raw BEREL CLS vectors for each impostor. Built during Step 7. Required by Runs D, F, G, H, I.
- **Chapter CLS reconstruction bug fixed** — RH0/RI0/RG0 now use `pad_and_mask` per-chunk instead of broken batch tokenizer call. Without this fix, chapter boundary indices were off.
- **DTW crash fix** — All `align_with_dtw` calls wrapped in two-level try/except: (1) retry without `window_size`, (2) L1 fallback. Needed because `amos` has ~46 batches → very short signals.
- **`attn_implementation="eager"`** — intentional, SDPA breaks with integer attention masks on some Colab environments.
- **105D not 45D** — with 15 impostors, C(15,2)=105 pairs. Any code referring to "45D" is outdated.
- **Checkpoint auto-detection** — All analysis runs (D, E, F, G, H, I, Final) auto-detect `results/run_wholebook/run_wholebook_checkpoint.pkl`. No `--gran-checkpoint` flag needed.

---

## Session History

### Completed work
1. Run D GPU speedup: pre-project all heads once; `_nn_min_jsd` full-matrix GPU; `_sliding_mean_gpu` via `torch.unfold`
2. DTW crash fixed for short signals (amos ~46 batches)
3. Run E (mean-chunk JSD) implemented → `results/run_e/`
4. Run F: binary-signal quarter attribution → 105D → DTW → IF → `results/run_f/`
5. Run F A100 optimised: JSD lookup table (GPU shots) → pure numpy RF4+RF5 → ~3–5 min
6. Run F executed: Leviticus→Ezekiel, Genesis→Kings, Deuteronomy→Jeremiah
7. `plot_torah_style.py`: DTW heatmap, closest-impostor bar, per-book profile curves
8. Run G: chapter-level segmentation (~187 chapters) → `results/run_g/`
9. Run G bug fixed: `clean_hebrew` NameError — local import alias `_clean_heb_rg`
10. Impostor set expanded: 10 → 15 texts (added Esther, Lamentations, Song of Songs, Ecclesiastes, Ezra-Nehemiah)
11. Run H: IF trained on Torah (not impostors) → meaningful intra-Torah anomaly detection
12. Run I: K-medoids (k=2) data-driven threshold → 61/187 chapters, silhouette=0.623
13. `--train-only` flag: save checkpoint before tournament, exit early for use with `--run-final`
14. `--run-final`: complete pipeline using Run I methodology → `results/final/`
15. Step 11 (tournament) + Step 17 (verdict) removed from `--run-final` (unused in final paper)
16. HTML entity stripping added to `clean_hebrew` and `_flatten_nested` in `data.py`
17. Chapter CLS reconstruction bug fixed (pad_and_mask per-chunk)
18. `phase2_report.tex` and `poster_a0.tex` added (LaTeX sources for paper and poster)

### Next session should start with
- Run `--run-final` on Colab with 15-impostor model and analyse `results/final/`
- Compare Run I chapter anomalies against JEDP source attributions chapter by chapter
- Check if Lev 17–26 (Holiness Code) shows different closest impostor than Lev 1–16
- Check Gen 1 (P) vs Gen 2–11 (J) chapter-level fingerprints in Run I
- Review `phase2_report.tex` and `poster_a0.tex` for accuracy against latest results
