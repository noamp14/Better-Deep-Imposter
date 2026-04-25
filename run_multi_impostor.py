"""Phase 2+ pipeline — train, analyse, and evaluate on all 5 impostors.

Implements the flowchart algorithm from the book (Shulman & Anteby),
post-empirical-ablation: MsBERT → (μ, Σ) heads → Gaussian N(μ, Σ) →
JSD separator → batch-level 0/1 score → k-batch chunk averaging →
smoothing → DTW alignment → Isolation Forest. Produces nine
diagnostic plots in ``results/multi/``:

    01_loss_curve.png                    — balanced contrastive training
    02_jsd_heatmap.png                   — N x N inter-profile divergences
    04_multi_pca.png                     — impostor book distribution (PCA)
    05_confusion_matrix.png              — predicted vs. actual on held-out test
    07_dtw_signal.png                    — 4-panel splice-demo signal trace
    10_torah_jsd_traces.png              — JSD trace vs each impostor
    11_torah_per_book_summary.png        — bar chart, mean JSD per book per impostor
    12_torah_outlier_heatmap.png         — book × position min-JSD heatmap
    13_torah_shakespeare_signal.png      — whole-Torah one-vs-rest pipeline

NOTE on noise injection: an earlier version included always-on Sen2Pro
noise injection at inference (NOISE_SIGMA > 0). A sensitivity sweep on
sigma ∈ {0, 0.05, 0.1, 0.2} showed monotonic accuracy degradation on
this corpus (84.0 → 80.0 → 65.3 → 54.0 %). We therefore removed noise
injection from the main flow. The inject_noise() and
embed_target_with_noise() helpers remain in the codebase for future
targeted robustness experiments (Phase 4).

Uses a two-unit structure per Algorithm 2 of Volkovich-Avros 2025:
* "batch"  = 50 tokens   — the atomic unit MsBERT processes
* "chunk"  = k=5 batches = 250 tokens — one signal sample

Contrastive training and profile construction operate on batches (for
maximum data volume). The signal is a k=5 moving group-mean over the
batch-level 0/1 scores, giving continuous values in {0, 0.2, ..., 1}.
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config import IMPOSTOR_BOOKS, TARGET_BOOKS, TRAIN_FRACTION
from data import load_corpus
from distances import jsd_gaussian
from dtw_signal import align_with_dtw, smooth_signal
from losses import ChunkPairDataset, JSDContrastiveLoss
from model import GaussianMsBERT, PairHead
from preprocessing import chunk_tokens, group_batches_to_chunks, pad_and_mask
from profiles import AuthorProfile, build_profile
from utils import (
    BATCHES_PER_CHUNK, CHUNK_SIZE, MODEL_NAME, set_seed, setup_logging,
)


# ==========================
# Tunable hyperparameters
# ==========================
EPOCHS = 5               # rolled back from 3 — stable training budget
TRAIN_BATCH_SIZE = 8
LEARNING_RATE = 2e-5
PAIRS_PER_AUTHOR = 100   # balanced: 100 pos + 100 neg per author => 1000 total
SMOOTHING_WINDOW = 5     # moving-avg window for Signal Averaging
DTW_WINDOW = 10          # Sakoe-Chiba radius for DTW warping band
FREEZE_VAR_HEAD = False  # set True to ablate: does the variance head actually contribute?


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
    ax.set_title("Impostor book distribution\n"
                 "(stars = profile centroids; dots = individual chunks)")
    ax.set_xlabel(
        f"Stylistic axis 1  ({pca.explained_variance_ratio_[0]*100:.1f}% of variance)"
    )
    ax.set_ylabel(
        f"Stylistic axis 2  ({pca.explained_variance_ratio_[1]*100:.1f}% of variance)"
    )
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


def plot_dtw_signal(raw_batch_signal, chunk_signal, if_scores,
                    splice_batch_range, splice_chunk_range,
                    name_a, name_b, k, out_path,
                    ood_mask_batch=None):
    """Simplified 3-panel signal view for the splice demo.

    Panel 1: Per-batch binary dots (no step lines). OOD batches shown gray.
    Panel 2: Chunk-level signal (mean of k batches).
    Panel 3: Isolation Forest anomaly score per chunk (lower = more anomalous).

    Smoothing and DTW still happen internally before IF; they're just not
    shown as separate panels anymore.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 7.5))
    n_b = len(raw_batch_signal)
    n_c = len(chunk_signal)
    x_b = np.arange(n_b)
    x_c = np.arange(n_c)

    # Panel 1 — per-batch dots only
    if ood_mask_batch is not None:
        inlier = ~ood_mask_batch
        ax1.scatter(x_b[inlier], raw_batch_signal[inlier],
                    c="#1f77b4", s=30, zorder=3, label="Classified")
        ax1.scatter(x_b[ood_mask_batch], raw_batch_signal[ood_mask_batch],
                    c="#cccccc", s=30, zorder=3, marker="x", label="Original (OOD)")
    else:
        ax1.scatter(x_b, raw_batch_signal, c="#1f77b4", s=30, zorder=3)
    ax1.axvspan(splice_batch_range[0], splice_batch_range[1],
                alpha=0.2, color="orange",
                label=f"Splice (ground truth: {name_b})")
    ax1.set_ylim(-0.2, 1.2)
    ax1.set_ylabel(f"Per-batch score\n(0={name_a}, 1={name_b})")
    ax1.set_xlim(-0.5, n_b - 0.5)
    ax1.set_title(f"Pair signal: {name_a} vs {name_b}  (L=50 batch, k={k} chunk)")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, alpha=0.3, ls="--")

    # Panel 2 — chunk signal
    ax2.plot(x_c, chunk_signal, marker="o", lw=2, color="#9467bd")
    ax2.axvspan(splice_chunk_range[0], splice_chunk_range[1],
                alpha=0.2, color="orange")
    ax2.set_ylim(-0.1, 1.1)
    ax2.set_ylabel(f"Chunk signal\n(mean of {k} batches)")
    ax2.set_xlim(-0.5, n_c - 0.5)
    ax2.grid(True, alpha=0.3, ls="--")

    # Panel 3 — Isolation Forest anomaly score
    ax3.bar(x_c, if_scores, color="#2ca02c", alpha=0.7)
    ax3.axvspan(splice_chunk_range[0], splice_chunk_range[1],
                alpha=0.2, color="orange")
    ax3.set_xlabel("Chunk index")
    ax3.set_ylabel("IF anomaly score\n(lower = more anomalous)")
    ax3.set_xlim(-0.5, n_c - 0.5)
    ax3.grid(True, alpha=0.3, ls="--")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_pair_torah(
    raw_batch_signal, chunk_signal, if_scores,
    ood_mask_batch, book_boundaries, book_names,
    name_a, name_b, k, jsd_threshold, out_path,
):
    """3-panel Torah analysis for one impostor pair (A vs B).

    Panel 1: Per-batch dots (blue = classified, gray x = original/OOD).
    Panel 2: Chunk signal (k-batch average, continuous in [0,1]).
    Panel 3: Isolation Forest anomaly score (lower = more anomalous,
             detects regions where the Torah deviates from the expected
             pair-based pattern).

    Vertical gray lines mark Torah book boundaries.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13, 8))
    n_b = len(raw_batch_signal)
    n_c = len(chunk_signal)
    x_b = np.arange(n_b)
    x_c = np.arange(n_c)
    chunk_boundaries = [b // k for b in book_boundaries]

    # Panel 1 — per-batch dots
    inlier = ~ood_mask_batch
    n_ood = int(ood_mask_batch.sum())
    n_inlier = int(inlier.sum())
    ax1.scatter(x_b[inlier], raw_batch_signal[inlier],
                c="#1f77b4", s=12, zorder=3, alpha=0.6,
                label=f"Classified ({n_inlier})")
    if n_ood > 0:
        ax1.scatter(x_b[ood_mask_batch], raw_batch_signal[ood_mask_batch],
                    c="#cccccc", s=12, zorder=3, marker="x", alpha=0.6,
                    label=f"Original/OOD ({n_ood}, JSD > {jsd_threshold:.4f})")
    for b in book_boundaries[1:-1]:
        ax1.axvline(b, color="gray", lw=0.7, alpha=0.7)
    ax1.set_ylim(-0.2, 1.2)
    ax1.set_ylabel(f"Per-batch\n(0={name_a}\n1={name_b})")
    ax1.set_xlim(0, n_b)
    ax1.set_title(f"Torah pair analysis: {name_a} vs {name_b}  |  "
                  f"JSD threshold = {jsd_threshold:.4f}  |  "
                  f"{n_ood}/{n_b} batches marked as original")
    ax1.legend(loc="upper right", fontsize=8)

    # Book labels at top
    midpoints = [(book_boundaries[i] + book_boundaries[i+1]) / 2
                 for i in range(len(book_boundaries) - 1)]
    ax1.set_xticks(midpoints)
    ax1.set_xticklabels(book_names, fontsize=9)
    ax1.xaxis.set_ticks_position("top")

    # Panel 2 — chunk signal
    ax2.plot(x_c, chunk_signal, lw=1, color="#9467bd")
    for b in chunk_boundaries[1:-1]:
        ax2.axvline(b, color="gray", lw=0.7, alpha=0.7)
    ax2.set_ylim(-0.1, 1.1)
    ax2.set_ylabel(f"Chunk signal\n(mean of {k} batches)")
    ax2.set_xlim(0, n_c)
    ax2.grid(True, alpha=0.3, ls="--")

    # Panel 3 — IF anomaly score
    ax3.bar(x_c, if_scores, color="#2ca02c", alpha=0.7, width=1)
    for b in chunk_boundaries[1:-1]:
        ax3.axvline(b, color="gray", lw=0.7, alpha=0.7)
    ax3.set_xlabel("Chunk index across the Torah")
    ax3.set_ylabel("IF anomaly score\n(lower = more anomalous)")
    ax3.set_xlim(0, n_c)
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
):
    """For each test chunk, find the nearest profile by JSD; tally results.

    Plain deterministic forward pass — no noise injection. (The earlier
    Sen2Pro-style always-on perturbation was removed from the main flow
    after a sensitivity sweep showed monotonic accuracy degradation.)
    """
    profile_names = [p.name for p in profiles]
    name_to_idx = {n: i for i, n in enumerate(profile_names)}
    y_true, y_pred = [], []

    pad_id = tokenizer.pad_token_id or 0
    model.eval()

    for author, chunks in test_chunks_by_author.items():
        if not chunks:
            logger.warning("%s has no test chunks, skipping", author)
            continue
        with torch.no_grad():
            for ch in chunks:
                pm = pad_and_mask(ch, chunk_size, pad_id=pad_id)
                ids = pm["input_ids"].unsqueeze(0).to(device)
                mask = pm["attention_mask"].unsqueeze(0).to(device)
                mu, var = model(ids, mask)
                mu_cpu = mu.squeeze(0).cpu()
                var_cpu = var.squeeze(0).cpu()
                dists = [
                    jsd_gaussian(
                        mu_cpu.unsqueeze(0), var_cpu.unsqueeze(0),
                        prof.mu.unsqueeze(0), prof.var.unsqueeze(0),
                    ).item()
                    for prof in profiles
                ]
                pred_idx = int(np.argmin(dists))
                y_true.append(name_to_idx[author])
                y_pred.append(pred_idx)

    return np.array(y_true), np.array(y_pred), profile_names


# ===========================================================
# Torah analysis (Phase 3 preview): compute JSDs of every Torah
# batch against every impostor profile, then five views of that
# matrix. Five plots, all driven by one (n_batches x 5) matrix.
# ===========================================================

def embed_book_batches(
    book_name: str,
    tokenizer,
    model,
    device,
    chunk_size: int,
    logger,
):
    """Tokenize a Torah book, chunk into batches, return per-batch (mu, var).

    Returns a tuple (mus, vars_, n_batches). The model is run in eval mode
    with no_grad — no MC dropout, no noise injection, plain deterministic
    forward. We need consistent embeddings to compare against the profile
    centroids that were also built deterministically.
    """
    text = load_corpus(f"corpora/{book_name}.txt")
    tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    batches = chunk_tokens(tokens, chunk_size)
    pad_id = tokenizer.pad_token_id or 0
    model.eval()
    mus, vars_ = [], []
    with torch.no_grad():
        for ch in batches:
            pm = pad_and_mask(ch, chunk_size, pad_id=pad_id)
            ids = pm["input_ids"].unsqueeze(0).to(device)
            mask = pm["attention_mask"].unsqueeze(0).to(device)
            mu, var = model(ids, mask)
            mus.append(mu.squeeze(0).cpu())
            vars_.append(var.squeeze(0).cpu())
    logger.info("  %-12s -> %d batches embedded", book_name, len(batches))
    return torch.stack(mus), torch.stack(vars_), len(batches)


def torah_jsd_matrix(book_mus, book_vars, profiles):
    """Build (n_batches x n_profiles) JSD matrix for a single book."""
    n = book_mus.shape[0]
    n_p = len(profiles)
    M = np.zeros((n, n_p), dtype=float)
    for j, prof in enumerate(profiles):
        mu_p = prof.mu.unsqueeze(0).expand(n, -1)
        var_p = prof.var.unsqueeze(0).expand(n, -1)
        M[:, j] = jsd_gaussian(book_mus, book_vars, mu_p, var_p).numpy()
    return M


# ----- Plot 2: JSD vs each impostor over the whole Torah ---------------
def plot_torah_jsd_traces(
    full_jsd, book_boundaries, book_names, profile_names, out_path,
):
    """5 subplots, one per impostor. X = batch through whole Torah."""
    n_p = len(profile_names)
    fig, axes = plt.subplots(n_p, 1, figsize=(13, 1.8 * n_p + 1), sharex=True)
    colors = plt.cm.tab10(np.linspace(0, 1, n_p))
    n_total = full_jsd.shape[0]
    x = np.arange(n_total)

    for i, (ax, name, col) in enumerate(zip(axes, profile_names, colors)):
        ax.plot(x, full_jsd[:, i], lw=0.6, color=col, alpha=0.5)
        # Add a moving-average overlay so the eye sees structure, not jitter
        win = max(50, n_total // 200)
        smoothed = np.convolve(full_jsd[:, i], np.ones(win) / win, mode="same")
        ax.plot(x, smoothed, lw=1.5, color=col)
        ax.set_ylabel(f"JSD\n(vs {name})", fontsize=9)
        ax.grid(True, alpha=0.3, ls="--")
        # Vertical lines at book boundaries
        for boundary in book_boundaries[:-1]:
            ax.axvline(boundary, color="gray", lw=0.7, alpha=0.6)

    # Book-name labels along the top axis
    midpoints = [(book_boundaries[i] + book_boundaries[i+1]) / 2
                 for i in range(len(book_boundaries) - 1)]
    axes[0].set_xticks(midpoints)
    axes[0].set_xticklabels(book_names, fontsize=9)
    axes[0].xaxis.set_ticks_position("top")
    axes[0].xaxis.set_label_position("top")

    axes[0].set_title(
        "Plot 10 — Torah → impostors: stylistic distance trace, per impostor\n"
        "Each subplot tracks how 'far' every Torah batch is from one impostor profile (lower = more similar). "
        "Light line = per-batch JSD; dark line = moving average. Drops indicate Torah batches that "
        "look stylistically close to that particular impostor.",
        fontsize=11, pad=40, loc='left',
    )
    axes[-1].set_xlabel("Batch index across the whole Torah")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ----- Plot 3: Mean JSD per book × per impostor -------------------------
def plot_torah_per_book_jsd_summary(
    per_book_jsd, book_names, profile_names, out_path,
):
    n_b = len(book_names)
    n_p = len(profile_names)
    means = np.zeros((n_b, n_p))
    for i, b in enumerate(book_names):
        means[i] = per_book_jsd[b].mean(axis=0)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    width = 0.8 / n_p
    x = np.arange(n_b)
    colors = plt.cm.tab10(np.linspace(0, 1, n_p))

    for j, (name, col) in enumerate(zip(profile_names, colors)):
        offset = (j - (n_p - 1) / 2) * width
        bars = ax.bar(x + offset, means[:, j], width, label=name,
                      color=col, edgecolor="white", linewidth=0.5)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.0005,
                    f"{bar.get_height():.3f}",
                    ha="center", fontsize=7, rotation=90, va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels(book_names, rotation=15)
    ax.set_ylabel("Mean JSD (lower = more similar)")
    ax.set_title("Mean JSD: each Torah book vs each impostor")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3, ls="--", axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ----- Plot 4: Outlier heatmap (min-JSD across impostors) ---------------
def plot_torah_outlier_heatmap(
    per_book_jsd, book_names, out_path, n_cols=80,
):
    """Heatmap of book × position-bin, color = min JSD across impostors.

    Hot cells = batches that look like NOTHING in our impostor set. These
    are stylistic outliers worth investigating.
    """
    n_b = len(book_names)
    grid = np.zeros((n_b, n_cols))
    for i, book in enumerate(book_names):
        min_jsd = per_book_jsd[book].min(axis=1)  # shape (n_batches,)
        n = len(min_jsd)
        edges = np.linspace(0, n, n_cols + 1, dtype=int)
        for c in range(n_cols):
            seg = min_jsd[edges[c]:edges[c+1]]
            grid[i, c] = seg.mean() if len(seg) else np.nan

    fig, ax = plt.subplots(figsize=(13, 5.2))
    im = ax.imshow(grid, aspect="auto", cmap="magma_r", interpolation="nearest")
    ax.set_yticks(range(n_b))
    ax.set_yticklabels(book_names, fontsize=10)
    ax.set_xlabel("Position in book (binned, left=start, right=end)")
    ax.set_title(
        "Plot 12 — Torah outlier heatmap (mean min-JSD across impostors)\n"
        "Each cell = one position-bin in one book; color = min JSD to the closest impostor among the 5. "
        "Bright/dark cells flag stylistic outliers — passages that look unlike ANY of our reference texts. "
        "These are candidates for further investigation in Phase 4.",
        fontsize=11, loc='left', pad=12,
    )
    fig.colorbar(im, ax=ax, label="min JSD across the 5 impostors")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ----- Plot 5: Whole-Torah Shakespeare-style signal (one-vs-rest) -------
def plot_torah_shakespeare_signal(
    full_jsd, book_boundaries, book_names, profile_names,
    target_idx, k, smoothing_window, dtw_window, out_path,
):
    """One-vs-rest signal across the whole Torah.

    For each batch: 0 if nearest profile == target, 1 otherwise.
    Group into k-batch chunks, average, smooth, DTW vs zeros, IF outliers.
    Visually: 4 panels stacked (raw / chunk / smoothed / DTW+IF) with
    book boundaries marked.
    """
    target_name = profile_names[target_idx]
    nearest = full_jsd.argmin(axis=1)
    raw_signal = (nearest != target_idx).astype(float)

    # k-batch grouping → smooth → DTW → IF (internal computation)
    grouped = group_batches_to_chunks(raw_signal.tolist(), k)
    chunk_signal = np.array([np.mean(g) for g in grouped])
    smoothed = smooth_signal(chunk_signal, window=smoothing_window)
    per_idx_cost, _ = align_with_dtw(
        smoothed, reference=np.zeros_like(smoothed), window_size=dtw_window,
    )
    if_clf = IsolationForest(random_state=42, contamination=0.1)
    if_clf.fit(per_idx_cost.reshape(-1, 1))
    if_scores = if_clf.score_samples(per_idx_cost.reshape(-1, 1))

    # Convert book_boundaries (in batches) to chunk indices
    chunk_boundaries = [b // k for b in book_boundaries]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13, 8))
    n_b = len(raw_signal)
    n_c = len(chunk_signal)

    # Panel 1: per-batch dots
    ax1.scatter(np.arange(n_b), raw_signal, c="#1f77b4", s=8, alpha=0.4)
    ax1.set_ylabel(f"Per-batch\n(0={target_name},\n1=other)")
    ax1.set_ylim(-0.2, 1.2)
    ax1.set_xlim(0, n_b)
    for b in book_boundaries[1:-1]:
        ax1.axvline(b, color="gray", lw=0.7, alpha=0.7)
    ax1.set_title(
        f"Plot 13 — Whole-Torah signal (target = {target_name})\n"
        f"Panel 1: per-batch binary (0={target_name}, 1=other).  "
        f"Panel 2: k={k} chunk average.  "
        f"Panel 3: Isolation Forest anomaly score (lower = more anomalous).",
        fontsize=9.5, loc='left', pad=12,
    )
    # Book labels at top
    ax1.set_xticks([(book_boundaries[i] + book_boundaries[i+1]) / 2
                    for i in range(len(book_boundaries) - 1)])
    ax1.set_xticklabels(book_names, fontsize=9)
    ax1.xaxis.set_ticks_position("top")

    # Panel 2: chunk signal
    ax2.plot(np.arange(n_c), chunk_signal, lw=1, color="#9467bd")
    ax2.set_ylabel(f"Chunk signal\n(mean of {k} batches)")
    ax2.set_ylim(-0.1, 1.1)
    ax2.set_xlim(0, n_c)
    for b in chunk_boundaries[1:-1]:
        ax2.axvline(b, color="gray", lw=0.7, alpha=0.7)
    ax2.grid(True, alpha=0.3, ls="--")

    # Panel 3: IF anomaly score
    ax3.bar(np.arange(n_c), if_scores, color="#2ca02c", alpha=0.7, width=1)
    ax3.set_ylabel("IF anomaly score\n(lower = more anomalous)")
    ax3.set_xlim(0, n_c)
    for b in chunk_boundaries[1:-1]:
        ax3.axvline(b, color="gray", lw=0.7, alpha=0.7)
    ax3.set_xlabel("Chunk index across the Torah")
    ax3.grid(True, alpha=0.3, ls="--")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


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

    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--freeze-var", action="store_true",
        help="Ablation: freeze the variance head at its random init. "
             "If accuracy is unchanged from the non-frozen run, the "
             "Gaussian representation is collapsing to point-vector behavior.",
    )
    ap.add_argument(
        "--results-dir", default=None,
        help="Override output dir. Useful for side-by-side ablation runs "
             "(e.g. --results-dir results/frozen_var).",
    )
    args = ap.parse_args()

    freeze_var = args.freeze_var or FREEZE_VAR_HEAD

    logger = setup_logging()
    set_seed()
    out_subdir = args.results_dir or (
        "results/multi_frozen_var" if freeze_var else "results/multi"
    )
    results = Path(out_subdir)
    results.mkdir(parents=True, exist_ok=True)
    logger.info("Output dir: %s", results)
    logger.info("freeze_var=%s", freeze_var)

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

    if freeze_var:
        # Ablation path: freeze the variance head entirely. It keeps its random
        # initialization and no gradient updates it. If held-out accuracy is
        # unchanged vs. the trainable variant, the variance head isn't
        # contributing useful information — the model has collapsed to
        # effectively point-vector behavior wrapped in JSD.
        for p in model.var_head.parameters():
            p.requires_grad = False
        n_frozen = sum(p.numel() for p in model.var_head.parameters())
        n_total = sum(p.numel() for p in model.parameters())
        logger.info(
            "ABLATION: var_head frozen at init — %d of %d params frozen (%.1f%%)",
            n_frozen, n_total, 100 * n_frozen / n_total,
        )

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
    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
    )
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
    logger.info("STEP 5 -- inter-profile JSD matrix")
    logger.info("=" * 68)
    M = jsd_matrix(profiles)
    names = [p.name for p in profiles]
    logger.info("JSD matrix:")
    for i, name in enumerate(names):
        logger.info("  %-20s %s", name,
                    np.array2string(M[i], precision=3, suppress_small=True))

    plot_jsd_heatmap(M, names, results / "02_jsd_heatmap.png")
    logger.info("Saved %s", results / "02_jsd_heatmap.png")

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
        test_chunks, profiles, model, tokenizer, device, CHUNK_SIZE, logger,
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
    logger.info("Saved %s", results / "05_confusion_matrix.png")

    # ---- Step 8: Shakespeare-style signal construction (Algorithm 2)
    # ---- Two-unit structure: score at batch level, average into chunks of k=5
    logger.info("=" * 68)
    logger.info("STEP 8 -- Shakespeare signal (batch score -> k=%d chunk mean)",
                BATCHES_PER_CHUNK)
    logger.info("=" * 68)

    # Auto-pick the two impostors with the most total batches (train+test).
    # This demo is ILLUSTRATIVE — not a train/test evaluation — so using
    # train batches is fine and doesn't leak anything (no training decisions
    # depend on this plot). We just need enough material for a clean
    # 7-chunk / 7-chunk / 7-chunk = 21-chunk splice, i.e. 105 batches each.
    batches_per_segment = 7 * BATCHES_PER_CHUNK   # 35
    need_a = 2 * batches_per_segment              # 70 for the two outer segments
    need_b = batches_per_segment                  # 35 for the middle segment

    prof_by_name = {p.name: p for p in profiles}
    all_batches = {
        name: train_chunks[name] + test_chunks[name]
        for name in prof_by_name
    }
    # Rank authors by total-batch count, descending.
    ranked = sorted(
        all_batches.items(), key=lambda kv: len(kv[1]), reverse=True
    )
    # Pick the pair: the largest as A (needs 70 batches), second-largest as B (35).
    auth_a_name, batches_a = ranked[0]
    auth_b_name, batches_b = ranked[1]
    auth_a = prof_by_name[auth_a_name]
    auth_b = prof_by_name[auth_b_name]
    logger.info("Splice demo pair: A=%s (%d batches)  B=%s (%d batches)",
                auth_a_name, len(batches_a), auth_b_name, len(batches_b))

    if len(batches_a) >= need_a and len(batches_b) >= need_b:
        # Splice structure in BATCH indices:
        # [0 .. 35)    = auth_a
        # [35 .. 70)   = auth_b (the splice — "foreign" material)
        # [70 .. 105)  = auth_a
        splice_batches = (
            batches_a[:batches_per_segment]
            + batches_b[:batches_per_segment]
            + batches_a[batches_per_segment:2 * batches_per_segment]
        )
        splice_batch_range = (batches_per_segment, 2 * batches_per_segment)
        splice_chunk_range = (7, 14)  # 35..70 batches -> chunks 7..14 at k=5
        n_batches = len(splice_batches)

        # Plain deterministic forward — no noise injection in the main flow
        pad_id = tokenizer.pad_token_id or 0
        model.eval()
        mus_list = []
        vars_list = []
        with torch.no_grad():
            for ch in splice_batches:
                pm = pad_and_mask(ch, CHUNK_SIZE, pad_id=pad_id)
                ids = pm["input_ids"].unsqueeze(0).to(device)
                mask = pm["attention_mask"].unsqueeze(0).to(device)
                mu, var = model(ids, mask)
                mus_list.append(mu.squeeze(0).cpu())
                vars_list.append(var.squeeze(0).cpu())
        mus_n = torch.stack(mus_list)
        vars_n = torch.stack(vars_list)

        # Per-batch binary score: 0 if closer to auth_a, 1 if closer to auth_b
        raw_batch_signal = np.zeros(n_batches, dtype=float)
        for i in range(n_batches):
            d_a = jsd_gaussian(
                mus_n[i].unsqueeze(0), vars_n[i].unsqueeze(0),
                auth_a.mu.unsqueeze(0), auth_a.var.unsqueeze(0),
            ).item()
            d_b = jsd_gaussian(
                mus_n[i].unsqueeze(0), vars_n[i].unsqueeze(0),
                auth_b.mu.unsqueeze(0), auth_b.var.unsqueeze(0),
            ).item()
            raw_batch_signal[i] = 1.0 if d_a > d_b else 0.0

        # Group batches into chunks of k, then average each chunk's batches
        batch_groups = group_batches_to_chunks(
            raw_batch_signal.tolist(), BATCHES_PER_CHUNK
        )
        chunk_signal = np.array([np.mean(g) for g in batch_groups], dtype=float)

        smoothed = smooth_signal(chunk_signal, window=SMOOTHING_WINDOW)
        per_idx_cost, total_dtw = align_with_dtw(
            smoothed, reference=np.zeros_like(smoothed),
            window_size=DTW_WINDOW,
        )
        if_clf = IsolationForest(random_state=42, contamination=0.3)
        if_clf.fit(per_idx_cost.reshape(-1, 1))
        if_scores = if_clf.score_samples(per_idx_cost.reshape(-1, 1))

        logger.info("Total batches: %d -> %d chunks (k=%d)",
                    n_batches, len(chunk_signal), BATCHES_PER_CHUNK)
        logger.info("Chunk signal   : %s",
                    np.round(chunk_signal, 2).tolist())
        logger.info("DTW total dist : %.3f", total_dtw)
        logger.info("IF min score   : %.3f  (ground-truth chunks: %d..%d)",
                    if_scores.min(),
                    splice_chunk_range[0], splice_chunk_range[1] - 1)

        plot_dtw_signal(
            raw_batch_signal, chunk_signal, if_scores,
            splice_batch_range, splice_chunk_range,
            auth_a.name, auth_b.name, BATCHES_PER_CHUNK,
            results / "07_dtw_signal.png",
        )
        logger.info("Saved %s", results / "07_dtw_signal.png")
    else:
        logger.warning(
            "Even the two largest impostors are too small for the k=%d splice "
            "demo (need a>=%d b>=%d, have a=%d b=%d). Skipping plot 07.",
            BATCHES_PER_CHUNK, need_a, need_b,
            len(batches_a), len(batches_b),
        )

    # ---- Step 9: TORAH ANALYSIS — push Genesis..Deuteronomy through the
    # ---- model, compute JSD to every impostor profile, produce 5 plots.
    logger.info("=" * 68)
    logger.info("STEP 9 -- TORAH analysis (5 books vs 5 impostor profiles)")
    logger.info("=" * 68)

    # Embed every batch of every Torah book
    book_names = [spec.filename for spec in TARGET_BOOKS]
    per_book_jsd: Dict[str, np.ndarray] = {}
    per_book_argmin: Dict[str, np.ndarray] = {}
    book_lengths: List[int] = []

    logger.info("Embedding Torah batches and computing JSD...")
    for book in book_names:
        mus, vars_, n = embed_book_batches(
            book, tokenizer, model, device, CHUNK_SIZE, logger,
        )
        M = torah_jsd_matrix(mus, vars_, profiles)
        per_book_jsd[book] = M
        per_book_argmin[book] = M.argmin(axis=1)
        book_lengths.append(n)

    total_batches = sum(book_lengths)
    book_boundaries = [0]
    for ln in book_lengths:
        book_boundaries.append(book_boundaries[-1] + ln)
    full_jsd = np.vstack([per_book_jsd[b] for b in book_names])
    logger.info("Total Torah batches: %d", total_batches)

    # Quick log summary: which impostor each book leans toward on average
    logger.info("Mean JSD per book (lower = more similar):")
    for book in book_names:
        means = per_book_jsd[book].mean(axis=0)
        ranking = np.argsort(means)
        ranked_str = ", ".join(
            f"{profile_names[idx]}={means[idx]:.4f}"
            for idx in ranking
        )
        logger.info("  %-12s %s", book, ranked_str)

    # Distribution of nearest-impostor across the whole Torah
    all_argmin = full_jsd.argmin(axis=1)
    bincounts = np.bincount(all_argmin, minlength=len(profile_names))
    logger.info("Nearest-impostor distribution across all Torah batches:")
    for idx, name in enumerate(profile_names):
        pct = 100 * bincounts[idx] / total_batches
        logger.info("  %-20s %5d batches (%5.2f%%)",
                    name, bincounts[idx], pct)

    # ---- Generate the Torah plots
    plot_torah_jsd_traces(
        full_jsd, book_boundaries, book_names, profile_names,
        results / "10_torah_jsd_traces.png",
    )
    logger.info("Saved %s", results / "10_torah_jsd_traces.png")

    plot_torah_per_book_jsd_summary(
        per_book_jsd, book_names, profile_names,
        results / "11_torah_per_book_summary.png",
    )
    logger.info("Saved %s", results / "11_torah_per_book_summary.png")

    plot_torah_outlier_heatmap(
        per_book_jsd, book_names,
        results / "12_torah_outlier_heatmap.png",
    )
    logger.info("Saved %s", results / "12_torah_outlier_heatmap.png")

    # For Plot 13, target = ben_sira (most stylistically distant from
    # the rest, so the one-vs-rest signal is most informative).
    target_idx = profile_names.index("ben_sira") if "ben_sira" in profile_names else 0
    plot_torah_shakespeare_signal(
        full_jsd, book_boundaries, book_names, profile_names,
        target_idx, BATCHES_PER_CHUNK, SMOOTHING_WINDOW, DTW_WINDOW,
        results / "13_torah_shakespeare_signal.png",
    )
    logger.info("Saved %s (target=%s)",
                results / "13_torah_shakespeare_signal.png",
                profile_names[target_idx])

    # ---- Step 10: 10-pair tournament (C(5,2) = 10 binary classifiers)
    # ---- Shared backbone, pair-specific lightweight heads, JSD threshold
    logger.info("=" * 68)
    logger.info("STEP 10 -- 10-pair tournament (shared backbone, pair-specific heads)")
    logger.info("=" * 68)

    PAIR_EPOCHS = 5
    PAIR_LR = 1e-3         # higher LR for lightweight heads
    PAIR_PAIRS_PER_AUTH = 50

    # Freeze the backbone — only pair heads will learn
    model.bert.requires_grad_(False)
    backbone = model.bert
    backbone.eval()

    # Pre-compute CLS vectors for all impostor train + test chunks
    logger.info("Pre-computing CLS vectors for impostor chunks...")
    pad_id = tokenizer.pad_token_id or 0
    impostor_cls_train: Dict[str, torch.Tensor] = {}
    impostor_cls_test: Dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for name in train_chunks:
            cls_list = []
            for ch in train_chunks[name]:
                pm = pad_and_mask(ch, CHUNK_SIZE, pad_id=pad_id)
                ids = pm["input_ids"].unsqueeze(0).to(device)
                mask = pm["attention_mask"].unsqueeze(0).to(device)
                out = backbone(ids, mask)
                cls_list.append(out.last_hidden_state[:, 0, :].squeeze(0).cpu())
            impostor_cls_train[name] = torch.stack(cls_list)
            logger.info("  %-20s train CLS: %d", name, len(cls_list))

        for name in test_chunks:
            cls_list = []
            for ch in test_chunks[name]:
                pm = pad_and_mask(ch, CHUNK_SIZE, pad_id=pad_id)
                ids = pm["input_ids"].unsqueeze(0).to(device)
                mask = pm["attention_mask"].unsqueeze(0).to(device)
                out = backbone(ids, mask)
                cls_list.append(out.last_hidden_state[:, 0, :].squeeze(0).cpu())
            impostor_cls_test[name] = torch.stack(cls_list)

    # Pre-compute CLS vectors for Torah batches
    logger.info("Pre-computing CLS vectors for Torah batches...")
    torah_cls_by_book: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for book in book_names:
            text = load_corpus(f"corpora/{book}.txt")
            tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
            batches = chunk_tokens(tokens, CHUNK_SIZE)
            cls_list = []
            for ch in batches:
                pm = pad_and_mask(ch, CHUNK_SIZE, pad_id=pad_id)
                ids = pm["input_ids"].unsqueeze(0).to(device)
                mask = pm["attention_mask"].unsqueeze(0).to(device)
                out = backbone(ids, mask)
                cls_list.append(out.last_hidden_state[:, 0, :].squeeze(0).cpu())
            torah_cls_by_book[book] = torch.stack(cls_list)
            logger.info("  %-12s -> %d CLS vectors", book, len(cls_list))

    full_torah_cls = torch.cat([torah_cls_by_book[b] for b in book_names])

    # For each pair (A, B):
    pair_list = list(combinations(profile_names, 2))
    logger.info("Training %d pair-specific heads...", len(pair_list))

    pair_results_dir = results / "pairs"
    pair_results_dir.mkdir(exist_ok=True)

    for pair_idx, (name_a, name_b) in enumerate(pair_list):
        logger.info("---- Pair %d/%d: %s vs %s ----",
                    pair_idx + 1, len(pair_list), name_a, name_b)

        # Create and train a PairHead on CLS vectors
        pair_head = PairHead(hidden_size=768).to(device)
        pair_opt = optim.Adam(pair_head.parameters(), lr=PAIR_LR)
        criterion = JSDContrastiveLoss(margin=1.0)

        # Build training pairs from CLS vectors
        cls_a = impostor_cls_train[name_a]
        cls_b = impostor_cls_train[name_b]
        import random as _rng
        rng = _rng.Random(42 + pair_idx)

        pair_head.train()
        for ep in range(1, PAIR_EPOCHS + 1):
            total_loss = 0.0
            n_pairs = 0
            for _ in range(PAIR_PAIRS_PER_AUTH):
                # Positive pair (same author)
                i1, i2 = rng.sample(range(len(cls_a)), 2)
                mu1, v1 = pair_head(cls_a[i1].unsqueeze(0).to(device))
                mu2, v2 = pair_head(cls_a[i2].unsqueeze(0).to(device))
                loss_p = criterion(mu1, v1, mu2, v2,
                                   torch.tensor([1.0], device=device))

                i1, i2 = rng.sample(range(len(cls_b)), min(2, len(cls_b)))
                if len(cls_b) < 2:
                    i2 = i1  # fallback for tiny corpora
                mu1, v1 = pair_head(cls_b[i1].unsqueeze(0).to(device))
                mu2, v2 = pair_head(cls_b[i2].unsqueeze(0).to(device))
                loss_p2 = criterion(mu1, v1, mu2, v2,
                                    torch.tensor([1.0], device=device))

                # Negative pair (different authors)
                ia = rng.randrange(len(cls_a))
                ib = rng.randrange(len(cls_b))
                mu1, v1 = pair_head(cls_a[ia].unsqueeze(0).to(device))
                mu2, v2 = pair_head(cls_b[ib].unsqueeze(0).to(device))
                loss_n = criterion(mu1, v1, mu2, v2,
                                   torch.tensor([0.0], device=device))

                loss = (loss_p + loss_p2 + loss_n) / 3.0
                pair_opt.zero_grad()
                loss.backward()
                pair_opt.step()
                total_loss += loss.item()
                n_pairs += 1

            if ep == PAIR_EPOCHS:
                logger.info("    epoch %d  avg loss = %.4f", ep, total_loss / n_pairs)

        # Build pair-specific profiles from train CLS vectors
        pair_head.eval()
        with torch.no_grad():
            mu_a_all, var_a_all = pair_head(cls_a.to(device))
            mu_b_all, var_b_all = pair_head(cls_b.to(device))
            prof_a_mu = mu_a_all.mean(dim=0).cpu()
            prof_a_var = (var_a_all.mean(dim=0) + mu_a_all.var(dim=0)).cpu()
            prof_b_mu = mu_b_all.mean(dim=0).cpu()
            prof_b_var = (var_b_all.mean(dim=0) + mu_b_all.var(dim=0)).cpu()

        # Calibrate JSD threshold from test chunks (95th percentile of min-JSD)
        with torch.no_grad():
            test_cls_a = impostor_cls_test[name_a]
            test_cls_b = impostor_cls_test[name_b]
            all_test_cls = torch.cat([test_cls_a, test_cls_b])
            test_mu, test_var = pair_head(all_test_cls.to(device))
            test_mu = test_mu.cpu()
            test_var = test_var.cpu()

        n_test = test_mu.shape[0]
        test_jsd_a = jsd_gaussian(
            test_mu, test_var,
            prof_a_mu.unsqueeze(0).expand(n_test, -1),
            prof_a_var.unsqueeze(0).expand(n_test, -1),
        ).numpy()
        test_jsd_b = jsd_gaussian(
            test_mu, test_var,
            prof_b_mu.unsqueeze(0).expand(n_test, -1),
            prof_b_var.unsqueeze(0).expand(n_test, -1),
        ).numpy()
        test_min_jsd = np.minimum(test_jsd_a, test_jsd_b)
        jsd_threshold = float(np.percentile(test_min_jsd, 95))
        logger.info("    JSD threshold (95th pctl): %.4f", jsd_threshold)

        # Evaluate Torah through this pair
        with torch.no_grad():
            torah_mu, torah_var = pair_head(full_torah_cls.to(device))
            torah_mu = torah_mu.cpu()
            torah_var = torah_var.cpu()

        n_torah = torah_mu.shape[0]
        torah_jsd_a = jsd_gaussian(
            torah_mu, torah_var,
            prof_a_mu.unsqueeze(0).expand(n_torah, -1),
            prof_a_var.unsqueeze(0).expand(n_torah, -1),
        ).numpy()
        torah_jsd_b = jsd_gaussian(
            torah_mu, torah_var,
            prof_b_mu.unsqueeze(0).expand(n_torah, -1),
            prof_b_var.unsqueeze(0).expand(n_torah, -1),
        ).numpy()
        torah_min_jsd = np.minimum(torah_jsd_a, torah_jsd_b)

        # Apply threshold: OOD if min_jsd > threshold
        ood_mask = torah_min_jsd > jsd_threshold
        n_ood = int(ood_mask.sum())
        logger.info("    Torah: %d/%d batches marked OOD (%.1f%%)",
                    n_ood, n_torah, 100 * n_ood / n_torah)

        # Binary signal: 0 if closer to A, 1 if closer to B
        raw_batch_signal = (torah_jsd_a > torah_jsd_b).astype(float)
        # OOD batches keep their score for the signal but are marked in the plot

        # Group → smooth → DTW → IF anomaly scores
        grouped = group_batches_to_chunks(raw_batch_signal.tolist(), BATCHES_PER_CHUNK)
        chunk_signal = np.array([np.mean(g) for g in grouped])
        smoothed = smooth_signal(chunk_signal, window=SMOOTHING_WINDOW)
        per_idx_cost, _ = align_with_dtw(
            smoothed, reference=np.zeros_like(smoothed), window_size=DTW_WINDOW,
        )
        if_clf = IsolationForest(random_state=42, contamination=0.1)
        if_clf.fit(per_idx_cost.reshape(-1, 1))
        if_scores = if_clf.score_samples(per_idx_cost.reshape(-1, 1))

        # Plot
        plot_pair_torah(
            raw_batch_signal, chunk_signal, if_scores,
            ood_mask, book_boundaries, book_names,
            name_a, name_b, BATCHES_PER_CHUNK, jsd_threshold,
            pair_results_dir / f"pair_{pair_idx+1:02d}_{name_a}_vs_{name_b}.png",
        )
        logger.info("    Saved pair_%02d_%s_vs_%s.png",
                    pair_idx + 1, name_a, name_b)

    logger.info("All 10 pair plots saved in %s/", pair_results_dir)

    # ---- Summary
    logger.info("=" * 68)
    logger.info("DONE. All plots saved in %s/", results)
    logger.info("Headline: %.1f%% overall attribution accuracy "
                "(chance = %.1f%%)",
                overall_acc * 100, 100 / len(profile_names))
    logger.info("Flow: MsBERT -> (mu, sigma^2) -> N(mu, Sigma) -> "
                "JSD -> signal -> smoothing (w=%d) -> DTW (band=%d) "
                "-> Isolation Forest",
                SMOOTHING_WINDOW, DTW_WINDOW)
    if freeze_var:
        logger.info("ABLATION MODE: var_head was frozen at init")
    logger.info("=" * 68)


if __name__ == "__main__":
    main()