"""Phase 2+ pipeline — train, analyse, and evaluate on all 5 impostors.

Implements the full flowchart algorithm from the book (Shulman &
Anteby): MsBERT → (μ, Σ) heads → Gaussian N(μ, Σ) → noise injection on
target → JSD separator → signal → smoothing → DTW alignment →
Isolation Forest. Produces seven diagnostic plots in ``results/multi/``:

    01_loss_curve.png           — balanced contrastive training
    02_jsd_heatmap.png          — N x N inter-profile divergences
    03_dendrogram.png           — hierarchical clustering of impostors
    04_multi_pca.png            — all chunks + profile centroids
    05_confusion_matrix.png     — predicted vs. actual on held-out test
    06_per_author_accuracy.png  — per-author recovery rate
    07_dtw_signal.png           — NEW: raw/smoothed/DTW-aligned signal trace

Uses the manifest-implied split: first 80% of each impostor's chunks are
training data, last 20% are held-out test. Never touches Torah chunks —
that's Phase 4.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from matplotlib.colors import ListedColormap
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config import IMPOSTOR_BOOKS, TRAIN_FRACTION
from data import load_corpus
from distances import jsd_gaussian
from dtw_signal import align_with_dtw, smooth_signal
from losses import ChunkPairDataset, JSDContrastiveLoss
from model import GaussianMsBERT, inject_noise
from preprocessing import chunk_tokens, pad_and_mask
from profiles import AuthorProfile, build_profile, embed_target_with_noise
from utils import CHUNK_SIZE, MODEL_NAME, set_seed, setup_logging


# ==========================
# Tunable hyperparameters
# ==========================
EPOCHS = 3
TRAIN_BATCH_SIZE = 8
LEARNING_RATE = 2e-5
PAIRS_PER_AUTHOR = 100   # balanced: 100 pos + 100 neg per author => 1000 total
NOISE_SIGMA = 0.1        # Sen2Pro inference-time perturbation (book's flowchart)
SMOOTHING_WINDOW = 5     # moving-avg window for Signal Averaging
DTW_WINDOW = 10          # Sakoe-Chiba radius for DTW warping band


# =========================
# Plotting
# =========================
def plot_loss_curve(losses, out_path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(losses) + 1), losses, marker="o",
            color="#d62728", lw=2)
    ax.set_title("Balanced contrastive training (5 impostors)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("JSD margin loss")
    ax.set_xticks(range(1, len(losses) + 1))
    ax.grid(True, alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_jsd_heatmap(dist_matrix, names, out_path):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(dist_matrix, cmap="viridis")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            val = dist_matrix[i, j]
            color = "white" if val < dist_matrix.max() * 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color=color, fontsize=9)
    ax.set_title("Inter-author JSD divergence (profile vs. profile)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="JSD")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_dendrogram(dist_matrix, names, out_path):
    """Hierarchical clustering view — which authors cluster together?"""
    # scipy expects a condensed upper-triangle 1D array
    condensed = squareform(dist_matrix, checks=False)
    Z = linkage(condensed, method="average")

    fig, ax = plt.subplots(figsize=(9, 5))
    dendrogram(Z, labels=names, ax=ax, leaf_rotation=25,
               color_threshold=0.7 * Z[:, 2].max())
    ax.set_title("Hierarchical clustering of impostor profiles (JSD, average linkage)")
    ax.set_ylabel("JSD distance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_multi_pca(profiles: List[AuthorProfile], pca: PCA, out_path):
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, len(profiles)))
    for color, prof in zip(colors, profiles):
        chunk_2d = pca.transform(prof.chunk_mus.numpy())
        centroid_2d = pca.transform(prof.mu.numpy().reshape(1, -1))[0]
        ax.scatter(chunk_2d[:, 0], chunk_2d[:, 1], c=[color], s=24,
                   alpha=0.45, label=prof.name)
        ax.plot(*centroid_2d, "*", ms=22, color=color,
                markeredgecolor="black", markeredgewidth=1.2)
    ax.set_title("All 5 impostors in shared PCA space (stars = profile centroids)")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_confusion(cm, names, out_path):
    fig, ax = plt.subplots(figsize=(8, 7))
    # Row-normalize so each row sums to 1 (per-class recall view)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sums > 0, cm / row_sums, 0)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted (closest profile)")
    ax.set_ylabel("Actual (source corpus)")
    for i in range(len(names)):
        for j in range(len(names)):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i,j]}\n({cm_norm[i,j]*100:.0f}%)",
                    ha="center", va="center", color=color, fontsize=9)
    ax.set_title("Held-out chunk attribution (row-normalised)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Fraction")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_per_author_accuracy(per_author, overall, out_path):
    names = list(per_author.keys())
    vals = [per_author[n] for n in names]
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(names)))
    bars = ax.bar(names, vals, color=colors)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                f"{v*100:.1f}%", ha="center", fontsize=10)
    ax.axhline(overall, color="black", ls="--", lw=1,
               label=f"Overall: {overall*100:.1f}%")
    ax.axhline(1 / len(names), color="gray", ls=":", lw=1,
               label=f"Chance ({100/len(names):.0f}%)")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Held-out chunk accuracy")
    ax.set_title("Per-author attribution accuracy on test set")
    ax.legend(loc="lower right")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_dtw_signal(raw, smoothed, dtw_cost, if_preds, splice_range,
                    name_a, name_b, out_path):
    """Three-panel view of the book's pipeline bottom half.

    Top:    raw binary signal (0=closer to A, 1=closer to B).
    Middle: smoothed signal (moving average).
    Bottom: DTW per-index cost + Isolation Forest flags (red = flagged).
    Orange band: ground-truth splice region.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    n = len(raw)
    x = np.arange(n)

    ax1.step(x, raw, where="mid", lw=2, color="#1f77b4")
    ax1.scatter(x, raw, c="#1f77b4", s=40, zorder=3)
    ax1.axvspan(splice_range[0], splice_range[1], alpha=0.2, color="orange",
                label=f"Splice (ground truth: {name_b})")
    ax1.set_ylim(-0.2, 1.2)
    ax1.set_ylabel(f"Raw signal\n(0={name_a}, 1={name_b})")
    ax1.set_title("Book pipeline: signal → smoothing → DTW alignment → anomaly")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3, ls="--")

    ax2.plot(x, smoothed, marker="o", lw=2, color="#2ca02c")
    ax2.axvspan(splice_range[0], splice_range[1], alpha=0.2, color="orange")
    ax2.set_ylabel("Smoothed\n(moving avg)")
    ax2.grid(True, alpha=0.3, ls="--")

    colors = ["#d62728" if p == -1 else "#888888" for p in if_preds]
    ax3.bar(x, dtw_cost, color=colors)
    ax3.axvspan(splice_range[0], splice_range[1], alpha=0.2, color="orange")
    ax3.set_xlabel("Chunk index")
    ax3.set_ylabel("DTW per-index cost\n(red = IF-flagged)")
    ax3.grid(True, alpha=0.3, ls="--")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# =========================
# Pipeline helpers
# =========================
def chunks_for_corpus(
    corpus_name: str, tokenizer, chunk_size: int
) -> List[List[int]]:
    """Tokenize + chunk a corpus file. Returns every full-size chunk."""
    text = load_corpus(f"corpora/{corpus_name}.txt")
    tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    return chunk_tokens(tokens, chunk_size)


def split_train_test(chunks, train_fraction=TRAIN_FRACTION):
    n_train = int(len(chunks) * train_fraction)
    return chunks[:n_train], chunks[n_train:]


def embed_chunks_list(
    chunks: List[List[int]], model, tokenizer, device, chunk_size: int
):
    model.eval()
    pad_id = tokenizer.pad_token_id or 0
    mus, vars_ = [], []
    with torch.no_grad():
        for ch in chunks:
            pm = pad_and_mask(ch, chunk_size, pad_id=pad_id)
            ids = pm["input_ids"].unsqueeze(0).to(device)
            mask = pm["attention_mask"].unsqueeze(0).to(device)
            mu, var = model(ids, mask)
            mus.append(mu.squeeze(0).cpu())
            vars_.append(var.squeeze(0).cpu())
    return torch.stack(mus), torch.stack(vars_)


def jsd_matrix(profiles: List[AuthorProfile]) -> np.ndarray:
    n = len(profiles)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            M[i, j] = jsd_gaussian(
                profiles[i].mu.unsqueeze(0), profiles[i].var.unsqueeze(0),
                profiles[j].mu.unsqueeze(0), profiles[j].var.unsqueeze(0),
            ).item()
    return M


def attribute_test_chunks(
    test_chunks_by_author: Dict[str, List[List[int]]],
    profiles: List[AuthorProfile],
    model, tokenizer, device, chunk_size: int,
    logger,
    noise_sigma: float = NOISE_SIGMA,
):
    """For each test chunk, find nearest profile by JSD; tally results.

    Target chunks go through `embed_target_with_noise` (Sen2Pro-style
    inference-time noise) — this is the `Noise Injection` box in the
    flowchart, always-on during inference.
    """
    profile_names = [p.name for p in profiles]
    name_to_idx = {n: i for i, n in enumerate(profile_names)}
    y_true, y_pred = [], []

    for author, chunks in test_chunks_by_author.items():
        if not chunks:
            logger.warning("%s has no test chunks, skipping", author)
            continue
        mus, vars_ = embed_target_with_noise(
            chunks, model, tokenizer, device, chunk_size,
            noise_sigma=noise_sigma,
        )
        for i in range(len(chunks)):
            dists = []
            for prof in profiles:
                d = jsd_gaussian(
                    mus[i].unsqueeze(0), vars_[i].unsqueeze(0),
                    prof.mu.unsqueeze(0), prof.var.unsqueeze(0),
                ).item()
                dists.append(d)
            pred_idx = int(np.argmin(dists))
            y_true.append(name_to_idx[author])
            y_pred.append(pred_idx)

    return np.array(y_true), np.array(y_pred), profile_names


# =========================
# Main
# =========================
def main():
    # Force UTF-8 on Windows stdout
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except AttributeError:
            pass

    logger = setup_logging()
    set_seed()
    results = Path("results/multi")
    results.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # ---- Step 1: tokenize + chunk every impostor
    logger.info("=" * 68)
    logger.info("STEP 1 -- load and chunk 5 impostor corpora")
    logger.info("=" * 68)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_chunks: Dict[str, List[List[int]]] = {}
    test_chunks: Dict[str, List[List[int]]] = {}
    for spec in IMPOSTOR_BOOKS:
        all_chunks = chunks_for_corpus(spec.filename, tokenizer, CHUNK_SIZE)
        tr, te = split_train_test(all_chunks, TRAIN_FRACTION)
        train_chunks[spec.filename] = tr
        test_chunks[spec.filename] = te
        logger.info("%-20s chunks: total=%d train=%d test=%d",
                    spec.filename, len(all_chunks), len(tr), len(te))

    # ---- Step 2: model
    logger.info("=" * 68)
    logger.info("STEP 2 -- load MsBERT with Gaussian heads")
    logger.info("=" * 68)
    model = GaussianMsBERT().to(device)

    # ---- Step 3: balanced contrastive training
    logger.info("=" * 68)
    logger.info("STEP 3 -- balanced contrastive training (%d pairs/author)",
                PAIRS_PER_AUTHOR)
    logger.info("=" * 68)
    pad_id = tokenizer.pad_token_id or 0
    dataset = ChunkPairDataset(
        train_chunks, pad_id=pad_id, chunk_size=CHUNK_SIZE,
        pairs_per_author=PAIRS_PER_AUTHOR,
    )
    logger.info("Total training pairs: %d (balanced across %d authors)",
                len(dataset), len(train_chunks))
    loader = DataLoader(dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = JSDContrastiveLoss(margin=1.0)

    epoch_losses = []
    n_batches = len(loader)
    for ep in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for i, batch in enumerate(loader, 1):
            optimizer.zero_grad()
            mu1, var1 = model(
                batch["input_ids_1"].to(device),
                batch["attention_mask_1"].to(device),
            )
            mu2, var2 = model(
                batch["input_ids_2"].to(device),
                batch["attention_mask_2"].to(device),
            )
            loss = criterion(mu1, var1, mu2, var2, batch["label"].to(device))
            loss.backward()
            optimizer.step()
            total += loss.item()
            if i % 20 == 0:
                logger.info("  epoch %d  batch %d/%d  loss=%.4f",
                            ep, i, n_batches, loss.item())
        avg = total / n_batches
        epoch_losses.append(avg)
        logger.info("Epoch %d/%d  avg loss = %.4f", ep, EPOCHS, avg)

    plot_loss_curve(epoch_losses, results / "01_loss_curve.png")
    logger.info("Saved %s", results / "01_loss_curve.png")

    # ---- Step 4: build per-author profiles from train chunks (no leakage)
    logger.info("=" * 68)
    logger.info("STEP 4 -- build 5 probabilistic profiles from train chunks")
    logger.info("=" * 68)
    profiles: List[AuthorProfile] = []
    for spec in IMPOSTOR_BOOKS:
        # Reconstruct the train slice of text for build_profile's text API:
        # decode the train tokens back to text. Using decode on contiguous
        # token spans is fine here; we don't round-trip through normalisation.
        train_tokens = [t for chunk in train_chunks[spec.filename] for t in chunk]
        train_text = tokenizer.decode(train_tokens, skip_special_tokens=True)
        prof = build_profile(
            spec.filename, train_text, model, tokenizer, device, CHUNK_SIZE
        )
        profiles.append(prof)

    # ---- Step 5: inter-profile JSD matrix + dendrogram
    logger.info("=" * 68)
    logger.info("STEP 5 -- inter-profile JSD matrix + hierarchical clustering")
    logger.info("=" * 68)
    M = jsd_matrix(profiles)
    names = [p.name for p in profiles]
    logger.info("JSD matrix:")
    for i, name in enumerate(names):
        logger.info("  %-20s %s", name,
                    np.array2string(M[i], precision=3, suppress_small=True))

    plot_jsd_heatmap(M, names, results / "02_jsd_heatmap.png")
    plot_dendrogram(M, names, results / "03_dendrogram.png")
    logger.info("Saved %s", results / "02_jsd_heatmap.png")
    logger.info("Saved %s", results / "03_dendrogram.png")

    # ---- Step 6: PCA over all author chunks + centroids
    logger.info("=" * 68)
    logger.info("STEP 6 -- PCA visualization across all 5 authors")
    logger.info("=" * 68)
    all_mus = np.vstack([p.chunk_mus.numpy() for p in profiles])
    pca = PCA(n_components=2).fit(all_mus)
    plot_multi_pca(profiles, pca, results / "04_multi_pca.png")
    logger.info("Saved %s", results / "04_multi_pca.png")

    # ---- Step 7: held-out attribution evaluation
    logger.info("=" * 68)
    logger.info("STEP 7 -- held-out test chunk attribution")
    logger.info("=" * 68)
    y_true, y_pred, profile_names = attribute_test_chunks(
        test_chunks, profiles, model, tokenizer, device, CHUNK_SIZE, logger
    )
    overall_acc = float((y_true == y_pred).mean())
    per_author = {}
    for idx, name in enumerate(profile_names):
        mask = y_true == idx
        if mask.sum() > 0:
            per_author[name] = float((y_pred[mask] == idx).mean())
        else:
            per_author[name] = 0.0

    logger.info("Overall held-out accuracy: %.3f (%d/%d correct)",
                overall_acc, int((y_true == y_pred).sum()), len(y_true))
    logger.info("Per-author accuracy:")
    for name, acc in per_author.items():
        logger.info("  %-20s %.3f", name, acc)

    cm = confusion_matrix(y_true, y_pred, labels=range(len(profile_names)))
    plot_confusion(cm, profile_names, results / "05_confusion_matrix.png")
    plot_per_author_accuracy(per_author, overall_acc,
                             results / "06_per_author_accuracy.png")
    logger.info("Saved %s", results / "05_confusion_matrix.png")
    logger.info("Saved %s", results / "06_per_author_accuracy.png")

    # ---- Step 8: DTW signal demonstration (book's flowchart bottom half)
    logger.info("=" * 68)
    logger.info("STEP 8 -- DTW alignment + Isolation Forest on synthetic splice")
    logger.info("=" * 68)
    # Build a canonical synthetic target: first impostor's test chunks,
    # then a splice of the second impostor's, then back to the first.
    # This mirrors the Phase 0 synthetic-redaction validation but uses
    # the full book pipeline (noise, signal averaging, DTW, IF).
    auth_a = profiles[0]  # typically ben_sira
    auth_b = profiles[1]  # typically pirkei_avot
    test_a = test_chunks[auth_a.name]
    test_b = test_chunks[auth_b.name]
    if len(test_a) >= 14 and len(test_b) >= 7:
        splice_chunks = test_a[:7] + test_b[:7] + test_a[7:14]
        splice_range = (7, 14)
        mus_n, vars_n = embed_target_with_noise(
            splice_chunks, model, tokenizer, device, CHUNK_SIZE,
            noise_sigma=NOISE_SIGMA,
        )
        # Binary signal via the S_{i,j} separator: 0 if closer to A, 1 if closer to B
        raw_signal = np.zeros(len(splice_chunks), dtype=float)
        for i in range(len(splice_chunks)):
            d_a = jsd_gaussian(
                mus_n[i].unsqueeze(0), vars_n[i].unsqueeze(0),
                auth_a.mu.unsqueeze(0), auth_a.var.unsqueeze(0),
            ).item()
            d_b = jsd_gaussian(
                mus_n[i].unsqueeze(0), vars_n[i].unsqueeze(0),
                auth_b.mu.unsqueeze(0), auth_b.var.unsqueeze(0),
            ).item()
            raw_signal[i] = 1.0 if d_a > d_b else 0.0

        smoothed = smooth_signal(raw_signal, window=SMOOTHING_WINDOW)
        # Align against "pure author A" reference (all zeros)
        per_idx_cost, total_dtw = align_with_dtw(
            smoothed, reference=np.zeros_like(smoothed),
            window_size=DTW_WINDOW,
        )
        # Isolation Forest on the DTW per-index cost
        if_clf = IsolationForest(random_state=42, contamination=0.3)
        if_preds = if_clf.fit_predict(per_idx_cost.reshape(-1, 1))
        flagged_idx = [i for i, p in enumerate(if_preds) if p == -1]

        logger.info("Raw signal     : %s", raw_signal.astype(int).tolist())
        logger.info("Smoothed signal: %s", np.round(smoothed, 2).tolist())
        logger.info("DTW total dist : %.3f", total_dtw)
        logger.info("IF-flagged idx : %s (ground truth: %d-%d)",
                    flagged_idx, splice_range[0], splice_range[1] - 1)

        plot_dtw_signal(raw_signal, smoothed, per_idx_cost, if_preds,
                        splice_range, auth_a.name, auth_b.name,
                        results / "07_dtw_signal.png")
        logger.info("Saved %s", results / "07_dtw_signal.png")
    else:
        logger.warning("Not enough test chunks to build the DTW demo splice — "
                       "skipping plot 07.")

    # ---- Summary
    logger.info("=" * 68)
    logger.info("DONE. All plots saved in %s/", results)
    logger.info("Headline: %.1f%% overall attribution accuracy "
                "(chance = %.1f%%)",
                overall_acc * 100, 100 / len(profile_names))
    logger.info("Flow: MsBERT -> (mu, sigma^2) -> N(mu, Sigma) -> "
                "noise injection (sigma=%.2f) -> JSD -> signal -> "
                "smoothing (w=%d) -> DTW (band=%d) -> Isolation Forest",
                NOISE_SIGMA, SMOOTHING_WINDOW, DTW_WINDOW)
    logger.info("=" * 68)


if __name__ == "__main__":
    main()