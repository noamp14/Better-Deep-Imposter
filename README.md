# Deep Impostor for Old Testament — Phase 0

Hardened prototype: Jacob Shulman & Noam Anteby, Braude College
Advisors: Prof. Zeev Volkovich, Dr. Renata Avros

This is the refactored, tested baseline before scaling to the full 10-impostor
pipeline. Nothing here changes the methodology — it cleans up the Colab
prototype into something modular, reproducible, and unit-tested.

## Installation

```bash
pip install -r requirements.txt
```

You do **not** need a HuggingFace token. `dicta-il/MsBERT` is a public model
and `AutoModel.from_pretrained` loads it anonymously. If you hit a 401,
double-check the model name or pass a token via `HF_TOKEN` env var — but don't
paste tokens into notebooks or chats.

## Module layout

| File | Purpose |
|---|---|
| `utils.py` | `set_seed`, `setup_logging`, project constants |
| `preprocessing.py` | Hebrew cleaning (strip Niqqud/Teamim), token chunking |
| `data.py` | Sefaria API fetcher, local corpus I/O |
| `model.py` | `GaussianMsBERT`, `enable_mc_dropout`, `mc_embed` |
| `distances.py` | JSD (moment-matched) + W2 (Phase 2 ablation) |
| `losses.py` | `JSDContrastiveLoss`, `ImpostorPairDataset` |
| `fetch_impostors.py` | Download Ben Sira + Pirkei Avot |
| `tests/test_core.py` | 23 unit tests, no network required |

## Quick checks

```bash
# Run the full test suite (no network, no model download)
python -m unittest discover tests -v

# Download the two impostor books
python fetch_impostors.py corpora
```

After the fetch, `corpora/ben_sira.txt` and `corpora/pirkei_avot.txt` hold the
cleaned Hebrew, ready for the pipeline.

## What changed vs. the Colab prototype

- **Reproducibility.** `set_seed(42)` covers `random`, NumPy, PyTorch (CPU + CUDA), and cuDNN determinism.
- **Logging.** Every module uses a named logger under `deep_impostor.*`; no more bare `print` calls in library code.
- **Modular imports.** The monolithic script is split into six modules plus tests, so Phase 1/2 additions slot in without touching the rest.
- **Variance floor.** `GaussianMsBERT` adds `+1e-6` after Softplus so downstream JSD/W2 never divides by zero.
- **MC Dropout guard.** `enable_mc_dropout` returns the count of activated layers; `mc_embed` warns if it's zero (silent no-op would collapse epistemic variance).
- **Uncertainty decomposition.** `mc_embed` returns aleatoric + epistemic + total variance separately, per Kendall & Gal (2017). Phase A documents only total variance; splitting them is genuine novelty worth writing up in Chapter 1.2.5.
- **W2 distance.** Closed-form Wasserstein-2 between diagonal Gaussians added now so Phase 2's JSD-vs-W2 ablation is a one-line swap.
- **Tests.** 23 unit tests covering: Niqqud+Teamim stripping (including exhaustive codepoint coverage), chunking edge cases, JSD identity/symmetry/monotonicity/batch shape, W2 identity/symmetry, and deterministic seeding across three RNGs.

## Next up (Phase 1)

Add the other 8 impostor corpora (Arad Ostraca, Mesha Stele, 1QS, Siloam,
Lachish, Gezer, 4QMMT, Bar Kokhba). These are epigraphic and not on Sefaria —
need Brown's Inscriptions of Israel/Palestine, Dicta's DSS corpus, etc.
