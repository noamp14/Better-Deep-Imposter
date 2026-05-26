# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Deep Impostor for Old Testament** — Jacob Shulman & Noam Anteby, Braude College.  
Advisors: Prof. Zeev Volkovich, Dr. Renata Avros.

Applies the Deep Impostor method (Volkovich-Avros 2025) to Hebrew biblical authorship analysis. The pipeline trains **BEREL** (`dicta-il/BEREL`) with contrastive learning using Gaussian embeddings and JSD distance, then analyses Torah books against a set of impostor corpora to detect stylistic anomalies consistent with the Documentary Hypothesis.

Primary entry point: `run_multi_impostor.py`. Production runs are executed via `phase_b_colab.ipynb` on Google Colab with A100 GPU.

---

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run A/B/C — granularity runs (wholebook / quarterly / chapters)
python run_multi_impostor.py --granularity wholebook
python run_multi_impostor.py --granularity quarterly --gran-checkpoint results/run_wholebook/run_wholebook_checkpoint.pkl
python run_multi_impostor.py --granularity chapters

# Run D — Nearest-Neighbour JSD tournament
python run_multi_impostor.py --nn-jsd

# Run E — Mean-chunk JSD tournament (same graph set as Run A)
python run_multi_impostor.py --mean-chunk-jsd

# Run F — Binary-signal quarter attribution + DTW + Isolation Forest
python run_multi_impostor.py --run-f

# Run G — Binary-signal chapter attribution + DTW + Isolation Forest  ← NEW
python run_multi_impostor.py --run-g

# Run all unit tests (no network, no model download required)
python -m unittest discover tests -v

# Fetch all impostor corpora from Sefaria
python fetch_corpora.py

# Check which corpora are present
python manifest.py
```

Runs D/F/G auto-detect the wholebook checkpoint at `results/run_wholebook/run_wholebook_checkpoint.pkl` — no `--gran-checkpoint` flag needed if that file exists.

Results directories: `results/run_wholebook/`, `results/run_quarterly/`, `results/run_chapters/`, `results/run_d/`, `results/run_e/`, `results/run_f/`, `results/run_g/`.

---

## Current Architecture (as of May 2026)

### Backbone
**BEREL** (`dicta-il/BEREL`) — classical/ancient Hebrew BERT. NOT MsBERT. BEREL is trained on classical Hebrew texts (Bible, Talmud, Midrash) and is the correct backbone for biblical stylometry.

### Training — SINGLE PHASE (no freeze)

```python
EPOCHS      = 10       # single phase — no var_head freeze
ENCODER_LR  = 2e-5     # shared BEREL encoder LR (low to preserve Hebrew representations)
HEAD_LR     = 1e-4     # per-book head LR (heads start from random init)
```

The old two-phase schedule (Phase 1: frozen var_head, Phase 2: unfrozen) is gone. Single phase with `BookHeadBank`. Achieves **100% test accuracy** on impostor classification.

### Algorithm (two-unit structure)
- **Batch** = 50 tokens (`CHUNK_SIZE`) — atomic unit BEREL processes
- **Chunk** = k=5 batches = 250 tokens — one signal sample (`BATCHES_PER_CHUNK`)
- Training and profile construction operate on batches (max data volume)

### Module responsibilities

| Module | Role |
|---|---|
| `config.py` | Single source of truth for corpora. Defines `TARGET_BOOKS` (5 Torah books) and `IMPOSTOR_BOOKS` (10 texts). All corpus additions/changes go here only. |
| `model.py` | `HebrewBERTEncoder`: BEREL backbone. `BookHeadBank`: per-impostor head bank, one (mean_head, var_head) pair per impostor. `mean_head` and `var_head` are both Linear 768→768; `var_head` uses Softplus + 1e-6 floor. `PairHead`: pair-specific projections. `inject_noise`: Sen2Pro-style perturbation. Uses `attn_implementation="eager"` to avoid SDPA compatibility issues. |
| `distances.py` | `jsd_gaussian`: moment-matched JSD between diagonal Gaussians. `w2_gaussian_diag`: closed-form W2. Both accept batched tensors, return shape `(batch,)`. |
| `losses.py` | `JSDContrastiveLoss`: hinge loss. `ChunkPairDataset`: balanced same/different-author pair sampler. |
| `profiles.py` | `build_profile`: embeds all chunks, aggregates via law of total variance. Returns `AuthorProfile(mu, var, chunk_mus, chunk_vars)`. |
| `preprocessing.py` | `clean_hebrew`: strips Niqqud+Teamim (U+0591–U+05C7). `chunk_tokens`: fixed-size non-overlapping chunks. Note: `clean_hebrew` is NOT imported at module level in `run_multi_impostor.py` — always use a local `from preprocessing import clean_hebrew` inside the block that needs it. |
| `data.py` | Sefaria API fetcher. `fetch_sefaria_book_safe` tries multiple refs in order. `load_corpus`/`save_corpus` for local I/O. `load_book_chapters` / `CHAPTER_SEP` for chaptered files. |
| `dtw_signal.py` | `smooth_signal`: moving average. `align_with_dtw`: DTW warping with Sakoe-Chiba band, two-level try/except fallback. |
| `utils.py` | Constants (`MODEL_NAME`, `CHUNK_SIZE`, `BATCHES_PER_CHUNK`), `set_seed`, `setup_logging`. |
| `run_multi_impostor.py` | Main pipeline: Steps 1–17+. Trains, profiles, evaluates, plots, runs IF OOD detection, tournament, Run D, Run E, Run F, Run G. |

### Current Impostor Set (10 texts — all biblical, same period as Torah)

```
jeremiah, ezekiel, amos, psalms, proverbs, job, samuel, kings, chronicles, ben_sira
```

All are from the Hebrew Bible or Second Temple period — stylistically closer to Torah than the old Mishnah/Tosefta impostors.

### Key constants (`utils.py`)
```python
MODEL_NAME        = "dicta-il/BEREL"   # classical Hebrew BERT
CHUNK_SIZE        = 50                  # tokens per batch
BATCHES_PER_CHUNK = 5                   # k for signal averaging
```

---

## Run F — Binary-Signal Quarter Attribution

Applies the Volkovich-Avros §3.1 algorithm at the **quarter level** (4 equal slices per book = 20 segments total).

### Algorithm

1. Each Torah book → 4 equal quarters → **20 target segments**
2. For each of C(10,2)=**45 impostor pairs (A,B)** and each quarter:
   - Each batch `c` projected through head A → mean JSD vs all A chunks = `d_A(c)`
   - Same batch projected through head B → mean JSD vs all B chunks = `d_B(c)`
   - Binary: `0` if `d_A < d_B` (closer to A), `1` otherwise
   - Average over all batches → scalar ∈ [0,1]
3. Quarter → **45D feature vector** (one avg-binary-signal per pair)
4. Same computation on each impostor's own batches → **10 impostor 45D vectors**
5. **DTW**: each 45D vector vs all 10 impostor 45D vectors → **10D DTW-distance vector**
6. **Isolation Forest** trained on 10×10 impostor DTW matrix → scores 20 Torah quarters

### A100 optimisation — JSD lookup table
`d_A(batch c via head H vs impostor H's pool)` depends only on `(text, head H)`, not on which of the 45 pairs is being computed.

**Instead of 1350 CPU JSD calls:**
1. Pre-compute `jsd_lut[text][head]` = (N_text,) mean JSD array — **150 full-matrix GPU shots**
2. RF4 + RF5 become pure numpy slice + comparison — **zero JSD calls**
3. GPU tensors freed after table is built (`torch.cuda.empty_cache()`)

**Expected runtime on A100: ~3–5 minutes.**

### Output files (`results/run_f/`)
- `runf_binary_heatmap.png` — 20×45 binary-signal matrix (red border = IF anomalous)
- `runf_if_scores.png` — IF anomaly score per quarter + closest impostor by DTW
- `runf_per_book_trend.png` — per-book IF score across quarters
- `runf_results.json` — full numeric results

---

## Run G — Binary-Signal Chapter Attribution (NEW)

**Same algorithm as Run F** but segments each Torah book by **actual chapter boundaries** instead of equal quarters. Requires `{book}_chaptered.txt` files in `corpora/` (produced by `fetch_corpora.py`).

- ~170–180 segments (chapters) instead of 20 quarters
- Chapters with < 3 batches (~150 tokens) are **automatically skipped** and logged
- Enables chapter-resolution test of Documentary Hypothesis splice points (e.g. Gen 1 vs Gen 2, Lev 17–26 Holiness Code vs Lev 1–16, Deut 5–11 vs Deut 32)

### Chapter boundary computation (RG3)
For each chapter text from `{book}_chaptered.txt`:
```python
n_batches_ch = len(tokenizer(clean_hebrew(ch_text), add_special_tokens=False)["input_ids"]) // CHUNK_SIZE
```
Cumulative sum of `n_batches_ch` gives `[lo, hi)` indices into `torah_cls_by_book[book]`.

### Output files (`results/run_g/`)
- `rung_binary_heatmap.png` — ~180×45 binary-signal matrix
- `rung_if_scores.png` — IF score per chapter + closest impostor by DTW
- `rung_per_book_trend.png` — per-book IF score across all chapters
- `rung_results.json` — full numeric results including `skipped_chapters` list

**Expected runtime on A100: ~5–10 min.**

---

## Run F/G Results — Key Findings

### All IF scores are negative (expected behaviour)
The Isolation Forest is trained on the **10×10 impostor DTW matrix** only. The Torah is never seen during training → every Torah segment lands outside the impostor manifold → all IF scores are negative. This is the **correct** result: the Torah is genuinely OOD relative to any single impostor. The meaningful signal is in the **relative DTW distances** (which impostor each segment is *closest to*), not the anomaly label.

### Per-book stylistic affinity (from Run F results)

| Book | Closest impostor | Interpretation |
|------|-----------------|----------------|
| **Genesis** | Kings (1.77), Samuel (1.86) | Narrative prose — J/E source |
| **Exodus** | Jeremiah (1.99), Samuel (2.04) | Mixed narrative + legal |
| **Leviticus** | **Ezekiel (1.82)**, Jeremiah (2.54) | Priestly rhetoric — P source |
| **Numbers** | Jeremiah (2.02), Ezekiel (2.08) | Blend P + JE |
| **Deuteronomy** | **Jeremiah (1.92)**, Ezekiel (2.42) | Deuteronomistic rhetoric |

Leviticus → Ezekiel (all 4 quarters) is the strongest signal. Deuteronomy Q2 has the single smallest DTW to any impostor in the dataset: **jeremiah = 1.12**.

### MPAR data (from main pipeline)
```
Impostor     Genesis    Deuteronomy    Delta
jeremiah     0.114      0.147         +0.033  <- Deuteronomy pulls toward Jeremiah
kings        0.168      0.126         -0.042  <- Genesis pulls toward Kings
samuel       0.154      0.132         -0.022
ezekiel      0.144      0.137         -0.007
```

---

## What Works / What Doesn't

### Works well
- **Training**: 100% test accuracy on all 10 impostor books
- **Isolation Forest (main pipeline)**: All Torah batches correctly flagged as OOD
- **Genre separation**: Poetry impostors (Psalms, Proverbs, Job) always score near-zero against all Torah books
- **Run F/G DTW closest-impostor signal**: Leviticus → Ezekiel, Genesis → Kings/Samuel, Deuteronomy → Jeremiah. Consistent with Documentary Hypothesis.

### Limited signal
- **Run D / Run E**: Tournament produces fragmented votes; MPAR margins ~0.003–0.008 (noise level). Kept for completeness.
- `rund_scores.json` bug: all 5 Torah books show identical IF score (0.13806) — per-book slice not working. Not fixed yet.

---

## Important Implementation Notes

- **BEREL not MsBERT** — `MODEL_NAME = "dicta-il/BEREL"`. Do not substitute.
- **`clean_hebrew` is NOT at module level** in `run_multi_impostor.py`. Every block that needs it must do `from preprocessing import clean_hebrew` locally (or use an alias like `_clean_heb_rg`). This caught a NameError in Run G.
- **`jsd_gaussian` expects tensors**, not numpy arrays. Use `.expand(N, -1)` for broadcasting.
- **`torah_cls_by_book[book]`** — raw BEREL CLS vectors (N_book, 768) on CPU. Built during Step 8. Required by Run D, F, G.
- **`impostor_cls_train[imp]`** — raw BEREL CLS vectors for each impostor. Built during Step 7. Required by Run D, F, G.
- **DTW crash fix** — All `align_with_dtw` calls wrapped in two-level try/except: (1) retry without `window_size`, (2) L1 fallback. Needed because `amos` has only ~46 batches → very short signals.
- **`attn_implementation="eager"`** — intentional, SDPA breaks with integer attention masks on some Colab environments.
- **Run F/G require main pipeline to have run first** — needs `torah_cls_by_book`, `impostor_cls_train`, trained `head_bank` and `encoder` in scope (loaded from checkpoint automatically).
- **Checkpoint auto-detection** — `--run-f`, `--run-g`, `--nn-jsd`, `--mean-chunk-jsd` all auto-detect `results/run_wholebook/run_wholebook_checkpoint.pkl`. No need to pass `--gran-checkpoint` manually if the file exists.

---

## Session History

### Completed work
1. Run D GPU speedup: pre-project all heads once → `_rund_imp_all_mu[imp][head]`; `_nn_min_jsd` full-matrix GPU; `_sliding_mean_gpu` via `torch.unfold`
2. DTW crash fixed for short signals (amos ~46 batches)
3. Run E (mean-chunk JSD) implemented → `results/run_e/`
4. Run F designed and implemented: binary-signal quarter attribution → 45D → DTW → IF → `results/run_f/`
5. Run F A100 optimised: JSD lookup table (150 GPU shots) → RF4+RF5 pure numpy → ~3–5 min
6. Run F executed and results analysed: Leviticus→Ezekiel, Genesis→Kings, Deuteronomy→Jeremiah
7. Visualisation scripts: `plot_torah_style.py` — DTW heatmap, closest-impostor bar, per-book profile curves → `results/run_f/torah_style_heatmap.png` etc.
8. Run G designed and implemented: same as Run F but chapter-level segmentation (~180 chapters) → `results/run_g/`
9. Run G bug fixed: `clean_hebrew` NameError — added local import alias `_clean_heb_rg` in RG3
10. Notebook (`phase_b_colab.ipynb`) updated with Run G cells (md/run/view/push)

### Next session should start with
- Pull Run G results from Colab and analyse chapter-level patterns
- Compare Run G chapter-level closest-impostor map against Documentary Hypothesis source attributions (JEDP)
- Check if Leviticus 17–26 (Holiness Code) shows a different impostor than Leviticus 1–16
- Check if Genesis 1 (P-source) differs from Genesis 2–11 (J-source)
- Fix `rund_scores.json` per-book IF bug if Run D results needed for paper
