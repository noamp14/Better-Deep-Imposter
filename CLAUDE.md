# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Deep Impostor for Old Testament** — Jacob Shulman & Noam Anteby, Braude College.  
Advisors: Prof. Zeev Volkovich, Dr. Renata Avros.

Applies the Deep Impostor method (Volkovich-Avros 2025) to Hebrew biblical authorship analysis. The pipeline trains MsBERT (`dicta-il/MsBERT`) with contrastive learning using Gaussian embeddings and JSD distance, then compares Torah books against a set of impostor corpora to produce stylometric signals.

Primary entry point: `run_multi_impostor.py`. Production runs are executed via `phase_b_colab.ipynb` on Google Colab with T4 GPU.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline (two-phase training, all 10 impostors)
python run_multi_impostor.py

# Ablation: frozen var_head only (no Phase 2 fine-tune)
python run_multi_impostor.py --freeze-var

# Run all unit tests (no network, no model download required)
python -m unittest discover tests -v

# Run a single test module
python -m unittest tests.test_core -v

# Fetch all impostor corpora from Sefaria
python fetch_corpora.py corpora

# Check which corpora are present and their chunk counts
python check_corpora.py
```

Results are written to `results/multi/` (normal run) or `results/multi_frozen_var/` (`--freeze-var`).

## Architecture

### Algorithm (Volkovich-Avros 2025, two-unit structure)
- **Batch** = 50 tokens (`CHUNK_SIZE`) — atomic unit MsBERT processes
- **Chunk** = k=5 batches = 250 tokens — one signal sample (`BATCHES_PER_CHUNK`)
- Training and profile construction operate on batches (max data volume)
- The authorship signal is a k=5 group-mean over batch-level JSD scores → continuous values in {0, 0.2, …, 1}

### Module responsibilities

| Module | Role |
|---|---|
| `config.py` | Single source of truth for corpora. All corpus additions/changes go here only. Defines `TARGET_BOOKS` (5 Torah books) and `IMPOSTOR_BOOKS` (10 texts). |
| `model.py` | `GaussianMsBERT`: MsBERT backbone + parallel `mean_head` and `var_head` (both Linear 768→768). `var_head` uses Softplus + 1e-6 floor. Uses `attn_implementation="eager"` to avoid SDPA compatibility issues on PyTorch 2.x. Also has `PairHead` for pair-specific projections and `inject_noise` for Sen2Pro-style perturbation. |
| `distances.py` | `jsd_gaussian`: moment-matched JSD approximation between diagonal Gaussians. `w2_gaussian_diag`: closed-form W2. Both accept batched tensors, return shape `(batch,)`. |
| `losses.py` | `JSDContrastiveLoss`: hinge loss (`label·d + (1−label)·max(margin−d, 0)`). `ChunkPairDataset`: balanced same/different-author pair sampler — generates equal pairs per author to prevent large-corpus bias. |
| `profiles.py` | `build_profile`: embeds all chunks of a corpus, aggregates via law of total variance (`var = mean(var_i) + var(mu_i)`). Returns `AuthorProfile` dataclass with `(mu, var, chunk_mus, chunk_vars)`. |
| `preprocessing.py` | `clean_hebrew`: strips Niqqud+Teamim (U+0591–U+05C7). `chunk_tokens`: splits token list into fixed-size non-overlapping chunks. `group_batches_to_chunks`: groups k consecutive batch scores for signal averaging. |
| `data.py` | Sefaria API fetcher (chapter-by-chapter walk). `fetch_sefaria_book_safe` tries multiple candidate refs in order (handles Sefaria renames). `load_corpus`/`save_corpus` for local I/O. |
| `dtw_signal.py` | `smooth_signal`: moving average. `align_with_dtw`: DTW warping of Torah signal against impostor reference. |
| `utils.py` | Constants (`MODEL_NAME`, `CHUNK_SIZE`, `BATCHES_PER_CHUNK`), `set_seed` (covers random/numpy/torch/cuDNN), `setup_logging` (logger hierarchy under `deep_impostor.*`). |
| `run_multi_impostor.py` | Main pipeline: Steps 1–10b. Trains, profiles, evaluates, plots, runs Isolation Forest OOD detection. |

### Training: Two-phase schedule
Ablation confirmed a trainable `var_head` hurts accuracy ~19pp (σ² gradients compete with μ gradients in the shared encoder, collapsing embedding geometry 2D→1D).

- **Phase 1** (15 epochs, LR=2e-5): `var_head` frozen → encoder learns clean discriminative μ geometry
- **Phase 2** (5 epochs, LR=1e-6 for var_head only): `var_head` unfrozen at tiny LR via `optimizer.add_param_group()`
- `--freeze-var` flag skips Phase 2 entirely (used for ablation comparison in Steps 10/10b)

### OOD Detection (Steps 6, 8a, 8b)
- **Isolation Forest**: fitted on all impostor train-split μ-vectors (`n_estimators=200`, `contamination=0.05`). Applied to Torah batches using **already-computed** μ-vectors from Step 8's `embed_book_batches()` — stored in `per_book_mus` dict to avoid redundant re-embedding.
- **JSD threshold**: 95th percentile of impostor test chunk min-JSD → decision boundary for "unattributed" Torah batches.

### Corpus registry (`config.py`)
To add/replace a corpus, edit only `IMPOSTOR_BOOKS` in `config.py`. Each `CorpusSpec` takes:
- `filename`: stem for `corpora/<name>.txt`
- `sefaria_refs`: list of candidate API refs tried in order (fallbacks for Sefaria renames)
- `role`: `"target"` or `"impostor"`

Current 10 impostors: `ben_sira`, `pirkei_avot`, `mishnah_bava_metzia`, `mishnah_shabbat`, `mishnah_sanhedrin`, `mishnah_bava_kamma`, `mishnah_hullin`, `tosefta_berakhot`, `tosefta_shabbat`, `tosefta_sanhedrin`.

**Minimum chunk requirement**: each impostor needs ≥2 chunks for positive pairs, and practically ≥100 chunks for reliable train/test split. `mishnah_berakhot` (55 chunks) and `mishnah_yoma` (74 chunks) were replaced for this reason.

### Key constants (`utils.py`)
```python
MODEL_NAME = "dicta-il/MsBERT"   # public, no HuggingFace token needed
CHUNK_SIZE = 50                    # tokens per batch
BATCHES_PER_CHUNK = 5             # k for signal averaging
```

### Output files (`results/multi/`)
```
01_loss_curve.png          — training loss (Phase 1 + Phase 2)
04_multi_pca.png           — impostor embedding PCA
05_confusion_matrix.png    — Torah attribution confusion matrix
10_torah_jsd_traces.png    — JSD trace per impostor
13_torah_signal.png        — whole-Torah one-vs-rest chunk signal
14_isolation_forest.png    — per-batch IF anomaly scores
accuracy.json              — eval metrics (used by Step 10b ablation comparison)
if_scores.json             — per-book IF anomaly breakdown
pairs/pair_XX_A_vs_B.png   — 45 pairwise Torah signals
```

## Important Implementation Notes

- **`jsd_gaussian` expects tensors**, not numpy arrays. When broadcasting a single profile vector against N batch vectors, use `.expand(N, -1)` not numpy broadcasting.
- **`embed_book_batches`** returns CPU tensors `(mus, vars_, n_batches)`. The `mus` tensor must be saved to `per_book_mus[book]` during Step 8 and reused in Step 8a — do not re-embed.
- **Sefaria Hullin**: the API ref is `"Mishnah Chullin"` (not `"Mishnah Hullin"`). Always list both as fallbacks.
- **Colab GPU**: Colab resets to CPU on each new session. Always verify `torch.cuda.is_available()` before running. Runtime type must be set to T4 GPU and runtime restarted after changing.
- **`attn_implementation="eager"`** in `AutoModel.from_pretrained()` is intentional — SDPA (default in transformers ≥4.36) breaks with integer attention masks on some Colab environments.
