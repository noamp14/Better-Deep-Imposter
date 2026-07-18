# Deep Impostor for Old Testament — Phase B

**Jacob Shulman & Noam Anteby, Braude College**  
Advisors: Prof. Zeev Volkovich, Dr. Renata Avros

This project applies the "Deep Impostor" framework (Volkovich-Avros 2025) to conduct a computational analysis of the Torah's authorship.
The pipeline utilizes the BEREL (Biblical Hebrew BERT) backbone  to extract hidden states, which are then mapped to Gaussian embeddings.
The system employs contrastive learning with Jensen-Shannon Divergence (JSD) to compare the five books of the Torah against a set of 15 contemporaneous Biblical Hebrew impostor corpora to produce high-resolution stylometric attribution signals.

---

## Architecture

```
BEREL backbone  →  [CLS] hidden state (768-dim)
                           ↓
                  BookHeadBank (one head pair per impostor book)
                  ┌─────────────────────────────────────────────┐
                  │  book_A: mean_head_A  →  μ_A                │
                  │          var_head_A   →  σ²_A               │
                  │  book_B: mean_head_B  →  μ_B  ...           │
                  └─────────────────────────────────────────────┘
                           ↓
              Contrastive JSD loss (same-author / diff-author pairs)
                           ↓
              AuthorProfile (μ, σ²) per impostor book
                           ↓
              Torah attribution via min-JSD + Isolation Forest OOD
```

**Key design choices:**
- Each impostor book has its own `(mean_head, var_head)` pair → no gradient competition between μ and σ² heads; no freeze schedule needed
- `CHUNK_SIZE = 50` tokens (one MsBERT batch); `BATCHES_PER_CHUNK = 5` (250 tokens = one signal sample)
- Single-phase training (20 epochs); encoder LR = 2e-5, head LR = 1e-4
- OOD threshold calibrated Torah-centrically: 95th percentile of Torah's own min-JSD distribution

---

## Impostor Corpora

15 texts spanning ~180 BCE – ~250 CE across three genre clusters:

| Corpus | Era | Genre |
|--------|-----|-------|
| Ben Sira | ~180 BCE | Wisdom / apocrypha |
| Pirkei Avot | ~200 CE | Ethical maxims |
| Mishnah Shabbat | ~200 CE | Legal halakhah |
| Mishnah Sanhedrin | ~200 CE | Legal halakhah |
| Mishnah Bava Kamma | ~200 CE | Civil halakhah |
| Mishnah Bava Batra | ~200 CE | Civil halakhah |
| Mishnah Hullin | ~200 CE | Ritual halakhah |
| Tosefta Berakhot | ~250 CE | Tannaitic supplement |
| Tosefta Shabbat | ~250 CE | Tannaitic supplement |
| Tosefta Bava Batra | ~250 CE | Tannaitic supplement |
|Jeremiah |	~600 BCE	| Prophetic / Narrative
|Ezekiel |	~570 BCE |	Prophetic / Visionary
|Amos |	~750 BCE |	Prophetic
|Psalms |	~500 BCE |	Poetic / Liturgical
|Proverbs |	~400 BCE |	Wisdom

All corpora are fetched from the [Sefaria API](https://www.sefaria.org/developers). The `config.py` file is the single source of truth — all corpus additions/changes go there only.

---

## Installation

```bash
pip install -r requirements.txt
```

No HuggingFace token needed — `BEREL` is a public model.

---

## Running the Pipeline

### On Google Colab (recommended — T4 GPU)

Use `phase_b_colab.ipynb`. Steps:
1. Set runtime to **T4 GPU** and restart
2. Pull the latest code:
   ```python
   !git reset --hard origin/main
   !rm -rf results/multi
   ```
3. Fetch corpora (first run only):
   ```python
   !python fetch_corpora.py corpora
   ```
4. Run all notebook cells in order

### Locally

```bash
# Fetch all corpora from Sefaria
python fetch_corpora.py corpora

# Run the full pipeline
python run_multi_impostor.py

# Run unit tests (no network or model download required)
python -m unittest discover tests -v
```

---

## Module Layout

| Module | Role |
|--------|------|
| `config.py` | Single source of truth for all corpora. Add/replace impostors here only. |
| `model.py` | `BERELBackbone` (shared backbone) + `BookHeadBank` (per-book μ/σ² heads). Also `GaussianBEREL` for legacy/ablations. |
| `distances.py` | `jsd_gaussian`: moment-matched JSD between diagonal Gaussians. `w2_gaussian_diag`: closed-form Wasserstein-2. |
| `losses.py` | `JSDContrastiveLoss`: hinge loss. `ChunkPairDataset`: balanced same/diff-author pair sampler (equal pairs per author). |
| `profiles.py` | `build_profile`: aggregates chunk embeddings via law of total variance → `AuthorProfile(μ, σ², chunk_mus, chunk_vars)`. |
| `preprocessing.py` | `clean_hebrew`: strips Niqqud+Teamim (U+0591–U+05C7). `chunk_tokens`: non-overlapping fixed-size chunks. |
| `data.py` | Sefaria chapter-by-chapter fetcher with exponential-backoff retry on 403/429/503. |
| `utils.py` | `MODEL_NAME`, `CHUNK_SIZE`, `BATCHES_PER_CHUNK`, `set_seed`, `setup_logging`. |
| `run_multi_impostor.py` | Main pipeline (Steps 1–10). Trains, profiles, evaluates, plots, runs pair tournament + Isolation Forest. |
| `fetch_corpora.py` | CLI wrapper to download all corpora. |
| `manifest.py` | Check which corpus files are present locally. |

---

## Output Files (`results/multi/`)

| File | Description |
|------|-------------|
| `01_loss_curve.png` | Contrastive training loss per epoch |
| `04_multi_pca.png` | Impostor embeddings in PCA space — chunk scatter + 1σ uncertainty ellipses (aleatoric & epistemic) |
| `05_confusion_matrix.png` | Torah attribution by impostor — OOD-filtered (Torah-centric threshold) |
| `05b_confusion_matrix_raw.png` | Same without OOD filter — shows full attribution signal |
| `10_torah_jsd_traces.png` | Per-book normalised JSD trace per impostor across the Torah |
| `13_torah_signal.png` | Stacked-bar plurality-winner impostor per chunk across all 5 Torah books |
| `14_isolation_forest.png` | Isolation Forest anomaly scores across Torah batches |
| `accuracy.json` | Impostor held-out test accuracy (per-author + overall) |
| `if_scores.json` | Isolation Forest OOD breakdown per Torah book |
| `pairs/pair_XX_A_vs_B.png` | C(8,2) = 28 pairwise Torah attribution signals |
| `tournament/11a_tournament_heatmap.png` | Average vote share per Torah book × impostor |
| `tournament/11b_votes_<book>.png` | Per-chunk vote distribution for each Torah book |
| `tournament/11c_vote_matrix.json` | Raw vote data for all 483 Torah chunks |

---

## Key Results

| Metric | Value |
|--------|-------|
| Impostor classification accuracy | **100%** (269/269 held-out chunks) |
| Torah OOD (Isolation Forest) | **5.5%** (134/2417 batches) |
| Strongest Torah stylometric match | **Tosefta Berakhot + Tosefta Shabbat** (~20% vote share each) |
| Most distant from Torah | **Mishnah Hullin** (~3% vote share) |
| Deuteronomy distinctiveness | Slightly higher OOD rate (9.6%) — consistent with its unique rhetorical style |

### Scientific Interpretation

The pair tournament shows Torah's closest stylometric neighbours are the **Tosefta texts** (Berakhot + Shabbat), which blend biblical register with Tannaitic Hebrew. **Ben Sira** (~180 BCE) ranks third — closer to Torah than any Mishnah text. **Leviticus** shows higher affinity with Mishnah Sanhedrin and Bava Kamma (legal texts), consistent with its priestly legal code. **Mishnah Hullin** (terse dietary law listings) is the most distant from Torah's narrative prose.

---

## Tests

```bash
python -m unittest discover tests -v
```

Unit tests cover: Niqqud/Teamim stripping, token chunking edge cases, JSD identity/symmetry/monotonicity/batch shape, W2 identity/symmetry, deterministic seeding.
