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

# Run all unit tests (no network, no model download required)
python -m unittest discover tests -v

# Fetch all impostor corpora from Sefaria
python fetch_corpora.py

# Check which corpora are present
python manifest.py
```

Results directories: `results/run_wholebook/`, `results/run_quarterly/`, `results/run_chapters/`, `results/run_d/`, `results/run_e/`, `results/run_f/`.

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
| `preprocessing.py` | `clean_hebrew`: strips Niqqud+Teamim (U+0591–U+05C7). `chunk_tokens`: fixed-size non-overlapping chunks. |
| `data.py` | Sefaria API fetcher. `fetch_sefaria_book_safe` tries multiple refs in order. `load_corpus`/`save_corpus` for local I/O. |
| `dtw_signal.py` | `smooth_signal`: moving average. `align_with_dtw`: DTW warping with Sakoe-Chiba band, two-level try/except fallback. |
| `utils.py` | Constants (`MODEL_NAME`, `CHUNK_SIZE`, `BATCHES_PER_CHUNK`), `set_seed`, `setup_logging`. |
| `run_multi_impostor.py` | Main pipeline: Steps 1–17+. Trains, profiles, evaluates, plots, runs IF OOD detection, tournament, Run D, Run E, Run F. |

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

## Run F — Binary-Signal Quarter Attribution (current main analysis)

This is the core novel contribution. It applies the Volkovich-Avros §3.1 algorithm at the **quarter level** to detect within-Torah stylistic discontinuities (Documentary Hypothesis test).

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

### Evolution from the paper
The paper (Phase A) uses a raw binary sequence passed to DTW. Our evolved method:
- Uses **mean JSD over all individual chunks** (not the whole-book Gaussian profile) — more granular
- **Averages per quarter** instead of keeping the raw sequence — reduces noise
- **45D feature vector** captures all pairwise stylometric relationships simultaneously
- DTW on the 45D fingerprint profile — aligns stylometric signatures rather than noisy bit sequences

### A100 optimisation — JSD lookup table
The core speedup: `d_A(batch c via head H vs impostor H's pool)` depends only on `(text, head H)`, not on which of the 45 pairs is being computed.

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

## What Works / What Doesn't

### ✅ What works well
- **Training**: 100% test accuracy on all 10 impostor books
- **Isolation Forest (main pipeline)**: All Torah batches correctly flagged as OOD relative to the impostor distribution — the Torah is genuinely unlike any single impostor
- **Genre separation**: Poetry impostors (Psalms, Proverbs, Job) always score near-zero against all Torah books — model correctly distinguishes prose from poetry
- **Deuteronomy → Jeremiah signal**: Deuteronomy scores highest MPAR toward Jeremiah (0.147 vs 0.127). Genesis pulls toward narrative prose (Kings/Samuel). Consistent with the Documentary Hypothesis.

### ⚠️ Run D / Run E — limited signal
- Tournament design produces fragmented votes (max 9/45 = 20%) because all 10 Biblical prose impostors are stylistically adjacent
- MPAR margins ~0.003–0.008 — noise level
- `rund_scores.json` bug: all 5 Torah books show identical IF score (0.13806) — per-book slice not working
- These runs are kept for completeness but the meaningful result is Run F

---

## Important Implementation Notes

- **BEREL not MsBERT** — `MODEL_NAME = "dicta-il/BEREL"`. Do not substitute MsBERT.
- **`jsd_gaussian` expects tensors**, not numpy arrays. Use `.expand(N, -1)` for broadcasting.
- **`torah_cls_by_book[book]`** — raw BEREL CLS vectors (N_book, 768) on CPU. Built during Step 8. Required by Run D and Run F.
- **`impostor_cls_train[imp]`** — raw BEREL CLS vectors for each impostor. Built during Step 7. Required by Run D and Run F.
- **`_nn_min_jsd` in Run D** — returns GPU tensor. Call `.cpu().numpy()` at usage site. Full N_t×N_r matrix on A100; mini-batch fallback on OOM (3-tier: full GPU → GPU bs=128 → CPU bs=16).
- **`_sliding_mean_gpu`** — GPU sliding-window mean via `torch.unfold`. ~100× faster than Python list comprehension.
- **DTW crash fix** — All `align_with_dtw` calls wrapped in two-level try/except: (1) retry without `window_size`, (2) L1 fallback. Needed because `amos` has only ~46 batches → very short signals → DTW window constraint fails.
- **`attn_implementation="eager"`** — intentional, SDPA breaks with integer attention masks on some Colab environments.
- **Run F requires main pipeline to have run first** — needs `torah_cls_by_book`, `impostor_cls_train`, trained `head_bank` and `encoder` in scope.

---

## Session History

### Completed work
1. Run D GPU speedup: pre-project all heads once → `_rund_imp_all_mu[imp][head]`; `_nn_min_jsd` full-matrix GPU; `_sliding_mean_gpu` via `torch.unfold`
2. DTW crash fixed for short signals (amos ~46 batches)
3. Run E (mean-chunk JSD) implemented with full Run A graph set → `results/run_e/`
4. Run F designed and implemented: binary-signal quarter attribution → 45D → DTW → 10D → IF
5. Run F A100 optimised: JSD lookup table (150 GPU shots) → RF4+RF5 pure numpy → ~3–5 min runtime
6. Notebook (`phase_b_colab.ipynb`) updated with correct Run E/F cells and descriptions

### Key finding from MPAR data
```
Impostor     Genesis    Deuteronomy    Δ
jeremiah     0.114      0.147         +0.033  ← Deuteronomy pulls toward Jeremiah
kings        0.168      0.126         -0.042  ← Genesis pulls toward Kings
samuel       0.154      0.132         -0.022
ezekiel      0.144      0.137         -0.007
```
Genesis → narrative prose (Kings/Samuel). Deuteronomy → prophetic rhetoric (Jeremiah). Consistent with Documentary Hypothesis.

### Next session should start with
- Running Run F on Colab A100 and analysing results
- Fixing `rund_scores.json` per-book IF bug if Run D results are needed for the paper

---

## MITRE ATT&CK Map (added 2026-05-26)

A full offline copy of the MITRE ATT&CK Enterprise matrix was downloaded and parsed in a separate session. These files live in the repo root:

| File | Description |
|---|---|
| `parse_attack.py` | First-pass parser — outputs techniques sorted by ID |
| `parse_attack_v2.py` | Final parser — matches the live website: techniques alphabetical by name, sub-techniques indented, tactic names match current site (incl. "Stealth" and "Defense Impairment" split) |
| `attack_map_v2.txt` | **Ready-to-read output** — 784 lines, 15 tactics, 254 techniques, 475 sub-techniques |

### How to regenerate
1. Download the raw STIX bundle (≈45 MB):
   ```
   https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json
   ```
   Save as `enterprise-attack.json` in the same folder as the scripts.
2. Run:
   ```bash
   python parse_attack_v2.py
   ```
   Outputs `attack_map_v2.txt`.

### Format of `attack_map_v2.txt`
```
======================================================================
  RECONNAISSANCE  (12 techniques)
======================================================================
  T1595        Active Scanning (3)
      T1595.001        Scanning IP Blocks
      T1595.002        Vulnerability Scanning
      T1595.003        Wordlist Scanning
  ...
```

### Current tactic list (live site as of 2026-05-26)
Reconnaissance → Resource Development → Initial Access → Execution → Persistence → Privilege Escalation → Stealth → Defense Impairment → Credential Access → Discovery → Lateral Movement → Collection → Command and Control → Exfiltration → Impact

> Note: the live site now splits old "Defense Evasion" into **Stealth** (30 techniques) and **Defense Impairment** (18 techniques).
