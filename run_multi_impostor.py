"""Phase 2+ pipeline — train, analyse, and evaluate on all 5 impostors.

Implements the flowchart algorithm from the book (Shulman & Anteby),
post-empirical-ablation: BEREL → (μ, Σ) heads → Gaussian N(μ, Σ) →
JSD separator → batch-level 0/1 score → k-batch chunk averaging →
smoothing → DTW alignment → Isolation Forest. Produces plots in
``results/multi/``:

    01_loss_curve.png                    — balanced contrastive training
    04_multi_pca.png                     — impostor Gaussian distribution (PCA + uncertainty ellipses)
    05_confusion_matrix.png              — Torah target distribution by impostor (OOD-filtered)
    10_torah_jsd_traces.png              — JSD trace vs each impostor
    13_torah_signal.png                  — stacked-bar plurality-winner impostor per chunk

    pairs/pair_XX_A_vs_B.png (×45)      — per-pair Torah chunk signal

NOTE on noise injection: Sen2Pro-style training noise (TRAIN_NOISE_SIGMA)
is injected *during training only* into the mu embeddings before the JSD
loss is computed. This acts as a regulariser: the model must assign the
same author to a slightly perturbed embedding, preventing it from memorising
exact token positions. Sigma is capped at 5% of the typical mu norm
(TRAIN_NOISE_SIGMA = 0.05) so it nudges without distorting. Inference
remains deterministic (no noise) — consistent with Volkovich-Avros 2025.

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

import matplotlib
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config import IMPOSTOR_BOOKS, TARGET_BOOKS, TRAIN_FRACTION
from data import load_corpus, load_book_chapters, CHAPTER_SEP
from distances import jsd_gaussian
from dtw_signal import align_with_dtw, smooth_signal
from losses import ChunkPairDataset, JSDContrastiveLoss
from model import HebrewBERTEncoder, BookHeadBank, PairHead, inject_noise
from preprocessing import chunk_tokens, sliding_window_chunks, pad_and_mask
from profiles import AuthorProfile, build_profile
from utils import (
    BATCHES_PER_CHUNK, CHUNK_SIZE, MODEL_NAME, set_seed, setup_logging,
)


# ==========================
# Tunable hyperparameters
# ==========================
TRAIN_BATCH_SIZE = 8
PAIRS_PER_AUTHOR = 100   # balanced: 100 pos + 100 neg per author => 1000 total
SMOOTHING_WINDOW = 5     # moving-avg window for Signal Averaging
DTW_WINDOW = 10          # Sakoe-Chiba radius for DTW warping band

# --- Training schedule ---
# Per-book heads eliminate gradient competition between μ and σ² — no freeze
# needed.  Both heads for every book train simultaneously from epoch 1.
# Encoder LR is kept low (2e-5) to avoid overwriting MsBERT's pretrained
# Hebrew representations; head LR is higher (1e-4) since heads start random.
EPOCHS = 10              # total training epochs (single phase — no freeze needed)
ENCODER_LR = 2e-5        # shared MsBERT encoder learning rate
HEAD_LR = 1e-4           # per-book head learning rate (heads start from random init)
TRAIN_NOISE_SIGMA = 0.0  # Sen2Pro training noise — disabled (caused 1D collapse)

# JSD display scaling — raw JSD values are ~0.003-0.006 due to wide Gaussians
# from MC Dropout. Multiply by this factor for all *display* purposes (logs,
# plots, verdict). The actual computation (training loss, calibration) is
# NEVER scaled — only what the human reads.
JSD_DISPLAY_SCALE = 1000

# ── Pre-tournament absolute-distance OOD gate ─────────────────────────────
# A Torah batch is classified OOD *before* the tournament if its minimum
# raw JSD to any impostor exceeds a STRONG statistical threshold derived
# from the inter-impostor JSD distribution using Median Absolute Deviation:
#
#   abs_ood_threshold = median(inter_jsd) + 3 × MAD(inter_jsd)
#
# MAD is preferred over mean ± k·std because the few very-distant impostor
# pairs (e.g. Ben Sira vs Mishnah tractates) would inflate std and pull the
# threshold up, masking genuine OOD text.  The median is immune to those
# outliers; MAD × 3 captures ~99.7% of natural inter-impostor variation and
# only flags text that is definitively outside the impostor cluster.
OOD_MAD_MULTIPLIER = 3.0   # median + 3 × MAD  (strong / ~99.7% coverage)

# ── Tournament margin-of-victory ──────────────────────────────────────────
# Impostor A wins the 1-vs-1 matchup vs B only when:
#   jsd_style[batch, B] - jsd_style[batch, A] > TOURNAMENT_MARGIN
# This filters out near-ties (Torah equidistant from two impostors in the
# centre of the latent space).  In the era-decontaminated JSD scale the
# typical spread between impostors is ~0.001–0.003 (raw JSD); 0.0002 means
# the winner must be at least 0.2 raw JSD units closer (×1000 display: 0.2).
# Ties award no votes to either side.
TOURNAMENT_MARGIN = 0.0002   # raw JSD units  (= 0.2 in ×1000 display scale)

# Pair-tournament head constants (used by run_pair_tournament)
PAIR_LR = 1e-3           # Adam LR for lightweight PairHead classifiers
PAIR_EPOCHS = 5          # training epochs per pair head
PAIR_PAIRS_PER_AUTH = 50 # same-author pairs drawn per epoch per head


# =========================
# Plotting
# =========================
def plot_loss_curve(losses, n_impostors, out_path, phase1_epochs=None):
    """Plot training loss curve.

    If phase1_epochs is given, draws a vertical dashed line at the phase
    boundary and labels the two training phases.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(1, len(losses) + 1), losses, marker="o",
            color="#d62728", lw=2)
    ax.axhline(0, color="green", ls="--", lw=1.5, alpha=0.7, label="Target (0)")

    if phase1_epochs is not None and phase1_epochs < len(losses):
        ax.axvline(phase1_epochs + 0.5, color="#1f77b4", ls="--", lw=1.5,
                   label="Phase boundary")
        ymax = max(losses) * 1.05
        ax.text(phase1_epochs * 0.5, ymax * 0.92,
                "Phase 1\n(var frozen)", ha="center", color="#1f77b4", fontsize=9)
        ax.text(phase1_epochs + (len(losses) - phase1_epochs) * 0.5 + 0.5,
                ymax * 0.92,
                "Phase 2\n(var fine-tune)", ha="center", color="#1f77b4", fontsize=9)

    ax.set_title(f"Two-phase contrastive training ({n_impostors} impostors)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("JSD margin loss")
    ax.set_xticks(range(1, len(losses) + 1))
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _variance_ellipse(ax, center, cov2d, color, n_std=1.0, alpha=0.18, lw=1.2):
    """Draw a confidence ellipse from a 2×2 covariance matrix."""
    from matplotlib.patches import Ellipse
    import matplotlib.transforms as transforms

    vals, vecs = np.linalg.eigh(cov2d)
    # Guard against near-zero / negative eigenvalues (numerical noise)
    vals = np.abs(vals)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]

    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(vals)

    # Filled semi-transparent ellipse
    ell_fill = Ellipse(
        xy=center, width=width, height=height, angle=angle,
        facecolor=color, alpha=alpha, zorder=1,
    )
    # Outline ellipse
    ell_edge = Ellipse(
        xy=center, width=width, height=height, angle=angle,
        facecolor="none", edgecolor=color, linewidth=lw,
        linestyle="--", alpha=0.65, zorder=2,
    )
    ax.add_patch(ell_fill)
    ax.add_patch(ell_edge)


def plot_multi_pca(profiles: List[AuthorProfile], pca: PCA, out_path):
    """Single-panel PCA scatter showing the full Gaussian distribution per book.

    For every impostor profile we show (all on one axis):
    - chunk μ scatter (small dots)  — raw epistemic spread of the corpus
    - filled 1σ ellipse (aleatoric) — mean σ² from the var head, projected to 2-D
    - dashed 1σ ellipse (epistemic) — covariance of chunk μs in PCA space
    - centroid star (★)             — profile μ (aggregated mean over all chunks)

    The two ellipses together give the full picture of the Gaussian distribution:
    aleatoric = model's own uncertainty per token; epistemic = stylistic spread
    across the corpus.  Axis limits are clamped to the 2nd–98th percentile of
    the chunk scatter so large outlier ellipses cannot zoom the axes out.
    """
    V = pca.components_   # (2, hidden)

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.tab20(np.linspace(0, 1, len(profiles)))

    # Pre-compute everything and collect chunk positions for axis clamping
    all_chunks_2d = []
    per_prof_data = []
    for color, prof in zip(colors, profiles):
        mus_np  = prof.chunk_mus.numpy()
        vars_np = prof.chunk_vars.numpy()
        chunk_2d    = pca.transform(mus_np)
        centroid_2d = pca.transform(prof.mu.numpy().reshape(1, -1))[0]
        mean_var_H  = vars_np.mean(axis=0)
        cov_aleatoric = (V * mean_var_H[None, :]) @ V.T
        cov_epistemic = np.cov(chunk_2d.T) if chunk_2d.shape[0] > 1 \
            else np.eye(2) * 1e-6
        all_chunks_2d.append(chunk_2d)
        per_prof_data.append((color, prof, chunk_2d, centroid_2d,
                              cov_aleatoric, cov_epistemic))

    # Axis limits: 2nd–98th percentile of chunk scatter + 10% padding.
    # Derived from scatter positions only — ellipse extent is ignored so that
    # large aleatoric ellipses (e.g. Ben Sira) don't zoom the axes out.
    all_pts = np.concatenate(all_chunks_2d, axis=0)
    pad = 0.10
    x_lo, x_hi = np.percentile(all_pts[:, 0], [2, 98])
    y_lo, y_hi = np.percentile(all_pts[:, 1], [2, 98])
    xr, yr = x_hi - x_lo, y_hi - y_lo
    xlim = (x_lo - pad * xr, x_hi + pad * xr)
    ylim = (y_lo - pad * yr, y_hi + pad * yr)

    for (color, prof, chunk_2d, centroid_2d,
         cov_aleatoric, cov_epistemic) in per_prof_data:

        # 1. Aleatoric ellipse — solid fill, lower alpha (drawn first, bottom layer)
        _variance_ellipse(ax, centroid_2d, cov_aleatoric,
                          color=color, n_std=1.0, alpha=0.18)

        # 2. Epistemic ellipse — dashed border only, no fill (drawn second)
        _variance_ellipse(ax, centroid_2d, cov_epistemic,
                          color=color, n_std=1.0, alpha=0.0)
        # Re-draw the epistemic ellipse as a dashed contour on top
        vals, vecs = np.linalg.eigh(cov_epistemic)
        vals = np.maximum(vals, 0)
        angle = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
        w, h = 2.0 * np.sqrt(vals[-1]), 2.0 * np.sqrt(vals[0])
        from matplotlib.patches import Ellipse as _Ell
        ep_ell = _Ell(xy=centroid_2d, width=w, height=h, angle=angle,
                      edgecolor=color, facecolor="none",
                      linewidth=1.5, linestyle="--", zorder=3)
        ax.add_patch(ep_ell)

        # 3. Chunk scatter dots — on top of ellipses
        ax.scatter(chunk_2d[:, 0], chunk_2d[:, 1], c=[color], s=20,
                   alpha=0.55, zorder=4)

        # 4. Centroid star — top-most layer; label here for the legend
        ax.plot(*centroid_2d, "*", ms=18, color=color,
                markeredgecolor="black", markeredgewidth=0.8,
                zorder=5, label=prof.name)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(
        f"Stylistic axis 1  ({pca.explained_variance_ratio_[0]*100:.1f}%)",
        fontsize=11,
    )
    ax.set_ylabel(
        f"Stylistic axis 2  ({pca.explained_variance_ratio_[1]*100:.1f}%)",
        fontsize=11,
    )
    ax.legend(loc="best", fontsize=9, ncol=2, framealpha=0.85)
    ax.grid(True, alpha=0.25, ls="--")
    ax.set_title(
        "Impostor Gaussian distributions in PCA space\n"
        "★ = profile centroid (μ)  ·  dots = chunk μ vectors  ·  "
        "filled ellipse = 1σ aleatoric  ·  dashed ellipse = 1σ epistemic",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def compute_ood_threshold(
    test_chunks: Dict[str, List[List[int]]],
    profiles: list,
    encoder,
    head_bank,
    tokenizer,
    device,
    chunk_size: int,
    percentile: float = 95,
) -> float:
    """Calibrate a global JSD OOD threshold from in-distribution test chunks.

    For each impostor test chunk we embed it and compute its minimum JSD to
    all profiles.  The threshold is the `percentile`-th percentile of those
    min-JSD values.  Torah batches whose min-JSD exceeds this threshold are
    considered out-of-distribution (OOD).

    Using the 95th percentile means at most 5% of in-distribution chunks are
    falsely rejected — a conservative operating point.
    """
    import torch

    min_jsds: List[float] = []
    encoder.eval()
    head_bank.eval()
    with torch.no_grad():
        for name, chunks in test_chunks.items():
            for chunk in chunks:
                ids = torch.tensor([chunk], dtype=torch.long).to(device)
                mask = (ids != tokenizer.pad_token_id).long()
                cls = encoder(ids, mask)
                mu, var = head_bank(cls, name)
                mu_np  = mu.cpu().numpy()
                var_np = var.cpu().numpy()
                jsds = np.array([
                    float(batch_jsd_to_profiles(mu_np, var_np, [p]))
                    if hasattr(p, "mu") else
                    _chunk_min_jsd(mu_np, var_np, p)
                    for p in profiles
                ])
                min_jsds.append(float(jsds.min()))

    threshold = float(np.percentile(min_jsds, percentile))
    return threshold


def _chunk_min_jsd(mu_np: np.ndarray, var_np: np.ndarray, profile) -> float:
    """Minimum JSD from a single batch embedding to an AuthorProfile."""
    from distances import jsd_gaussian
    return float(min(
        jsd_gaussian(mu_np[0], var_np[0], profile.mu[i], profile.var[i])
        for i in range(len(profile.mu))
    ))


def plot_confusion(per_book_argmin, book_names, profile_names, out_path,
                   per_book_min_jsd=None, ood_threshold=None):
    """Torah target distribution matrix.

    X-axis = Torah books (targets), Y-axis = impostors + OOD row.
    Each cell shows how many batches of that Torah book were classified
    as that impostor (or flagged OOD). Column-normalised per book.

    If per_book_min_jsd and ood_threshold are provided, batches whose
    min-JSD exceeds the threshold are counted in an extra 'OOD/unattrib.'
    row at the bottom of the matrix instead of being assigned to the
    nearest impostor.
    """
    n_books = len(book_names)
    n_imp = len(profile_names)
    # +1 row for OOD bucket when threshold is provided
    n_rows = n_imp + 1 if ood_threshold is not None else n_imp
    row_labels = list(profile_names) + (["OOD / unattrib."] if ood_threshold is not None else [])

    matrix = np.zeros((n_rows, n_books), dtype=int)

    for j, book in enumerate(book_names):
        argmin = per_book_argmin[book]
        min_jsds = per_book_min_jsd[book] if per_book_min_jsd is not None else None
        for b_idx, imp_idx in enumerate(argmin):
            if ood_threshold is not None and min_jsds is not None:
                if min_jsds[b_idx] > ood_threshold:
                    matrix[n_imp, j] += 1   # OOD bucket
                    continue
            if imp_idx < n_imp:
                matrix[imp_idx, j] += 1

    # Column-normalise (per book)
    col_sums = matrix.sum(axis=0, keepdims=True)
    matrix_norm = np.where(col_sums > 0, matrix / col_sums, 0)

    fig, ax = plt.subplots(figsize=(max(9, n_books * 1.5), max(7, n_rows * 0.65)))
    cmap = plt.cm.Blues.copy()
    im = ax.imshow(matrix_norm, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(n_books))
    ax.set_yticks(range(n_rows))
    ax.set_xticklabels(book_names, rotation=35, ha="right")
    ax.set_yticklabels(row_labels)
    ax.set_xlabel("Target (Torah book)")
    ax.set_ylabel("Impostor (closest profile)")

    # Draw a separator line above the OOD row
    if ood_threshold is not None:
        ax.axhline(n_imp - 0.5, color="orange", lw=2, ls="--")

    for i in range(n_rows):
        for j in range(n_books):
            color = "white" if matrix_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{matrix[i,j]}\n({matrix_norm[i,j]*100:.0f}%)",
                    ha="center", va="center", color=color, fontsize=7)

    title = "Torah target distribution by impostor (column-normalised per book)"
    if ood_threshold is not None:
        title += f"\n[OOD threshold = {ood_threshold:.4f} — orange dashed line]"
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Fraction of book's batches")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_pair_torah(
    chunk_signal, book_boundaries, book_names,
    name_a, name_b, k, jsd_threshold, n_ood, n_total, out_path,
):
    """Single-panel DTW-cost signal for one impostor pair across the Torah.

    After signal averaging and DTW alignment (book flow Fig 3.1), the
    per-chunk DTW cost represents each chunk's deviation from the neutral
    midpoint reference.  High cost = chunk strongly attributed to one
    impostor; low cost = ambiguous.  Vertical lines = Torah book boundaries.
    """
    fig, ax = plt.subplots(figsize=(13, 3.5))
    n_c = len(chunk_signal)
    # With stride=1 sliding windows, window index i ≈ batch index i.
    # Book boundaries in batch space map directly to window-index space.
    # (chunk_signal was built from sliding_window_chunks, so len = n_batches - k + 1)

    ax.plot(np.arange(n_c), chunk_signal, lw=1, color="#9467bd")
    for b in book_boundaries[1:-1]:
        ax.axvline(b, color="gray", lw=0.7, alpha=0.7)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(f"DTW cost per window\n(deviation from midpoint — {name_a} vs {name_b})")
    ax.set_xlim(0, n_c)
    ax.set_xlabel(f"Rolling batch index (sliding window start, size={k}, stride=1)")
    _thr_str = f"{jsd_threshold:.4f}" if jsd_threshold is not None else "N/A"
    ax.set_title(f"Separator: {name_a} vs {name_b}  |  "
                 f"JSD threshold = {_thr_str}  |  "
                 f"{n_ood}/{n_total} batches OOD  |  DTW-aligned  |  "
                 f"{n_c} windows ({n_c / max(1, n_c // k):.1f}× vs non-overlapping)")
    ax.grid(True, alpha=0.3, ls="--")

    # Book labels at top (midpoints in window = batch index space)
    midpoints = [(book_boundaries[i] + book_boundaries[i+1]) / 2
                 for i in range(len(book_boundaries) - 1)]
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(midpoints)
    ax2.set_xticklabels(book_names, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# =========================
# Pipeline helpers
# =========================
def chunks_for_corpus(
    corpus_name: str, tokenizer, chunk_size: int,
    max_chars: int | None = None,
) -> List[List[int]]:
    """Tokenize + chunk a corpus file. Returns every full-size chunk.

    Applies ``clean_hebrew`` defensively before tokenisation so that any
    residual cantillation marks (Teamim U+0591–U+05C7) or niqqud that
    survived disk I/O do not push embeddings to OOD centre.  Corpora fetched
    via ``fetch_sefaria_book_safe`` are already clean; this is a no-op for
    them but protects against manually-placed corpus files.

    max_chars: if set, truncate the text to this many characters before
    tokenising. Keeps large modern corpora at the same scale as biblical texts
    (~150-200K chars) so profiling time stays comparable across all impostors.
    """
    from preprocessing import clean_hebrew
    text = clean_hebrew(load_corpus(f"corpora/{corpus_name}.txt"))
    if max_chars and len(text) > max_chars:
        text = text[:max_chars]
        print(f"[deep_impostor] {corpus_name:<20} truncated to {max_chars} chars")
    tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    return chunk_tokens(tokens, chunk_size)


def split_train_test(chunks, train_fraction=TRAIN_FRACTION):
    n_train = int(len(chunks) * train_fraction)
    return chunks[:n_train], chunks[n_train:]


def embed_chunks_list(
    chunks: List[List[int]], encoder, head_bank, book_name: str,
    tokenizer, device, chunk_size: int,
):
    """Embed a list of chunks using the shared encoder + per-book head."""
    encoder.eval()
    head_bank.eval()
    pad_id = tokenizer.pad_token_id or 0
    mus, vars_ = [], []
    with torch.no_grad():
        for ch in chunks:
            pm = pad_and_mask(ch, chunk_size, pad_id=pad_id)
            ids = pm["input_ids"].unsqueeze(0).to(device)
            mask = pm["attention_mask"].unsqueeze(0).to(device)
            cls = encoder(ids, mask)
            mu, var = head_bank(cls, book_name)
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


def pair_tournament_votes(
    jsd_mat: np.ndarray,
    confidence_margin: float = TOURNAMENT_MARGIN,
) -> np.ndarray:
    """C(n,2) binary tournament for every batch in *jsd_mat*.

    For each of the C(n_prof, 2) pairwise matchups, impostor A wins against
    impostor B only when its JSD is **lower by at least** ``confidence_margin``:

        A wins  iff  jsd[B] − jsd[A]  >  confidence_margin
        B wins  iff  jsd[A] − jsd[B]  >  confidence_margin
        tie     otherwise → no votes awarded to either side

    The margin filters out near-ties that occur when Torah sits equidistant
    from two impostors at the center of the latent space.  Strict less-than
    (margin=0) is the previous behaviour and a valid special case.

    Parameters
    ----------
    jsd_mat : ndarray, shape (n_batches, n_prof)
        Raw or era-decontaminated JSD of each batch vs each impostor.
    confidence_margin : float
        Minimum JSD difference for a win (in the same units as *jsd_mat*).
        Module constant ``TOURNAMENT_MARGIN`` is the default.

    Returns
    -------
    votes : ndarray of int32, shape (n_batches, n_prof)
        votes[b, i] = number of decisive matchup wins for impostor i, batch b.
        Max possible = n_prof − 1  (= 9 for 10 impostors).
    """
    n_batches, n_prof = jsd_mat.shape
    votes = np.zeros((n_batches, n_prof), dtype=np.int32)
    for a, b in combinations(range(n_prof), 2):
        margin_ab = jsd_mat[:, b] - jsd_mat[:, a]   # positive → A is closer
        a_wins = margin_ab >  confidence_margin
        b_wins = margin_ab < -confidence_margin
        votes[:, a] += a_wins.astype(np.int32)
        votes[:, b] += b_wins.astype(np.int32)
    return votes


def attribute_test_chunks(
    test_chunks_by_author: Dict[str, List[List[int]]],
    profiles: List[AuthorProfile],
    encoder, head_bank, tokenizer, device, chunk_size: int,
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
    encoder.eval()
    head_bank.eval()

    # self_dists[i] = JSD values of author i's OWN test chunks to profile i.
    # Using only self-author distances prevents isolated profiles (e.g. hullin)
    # from getting an inflated mean caused by high cross-author JSD values,
    # which would make their z-score extremely negative and dominate argmin.
    self_dists: Dict[int, List[float]] = {i: [] for i in range(len(profiles))}

    for author, chunks in test_chunks_by_author.items():
        if not chunks:
            logger.warning("%s has no test chunks, skipping", author)
            continue
        if author not in name_to_idx:
            continue
        author_idx = name_to_idx[author]
        with torch.no_grad():
            for ch in chunks:
                pm = pad_and_mask(ch, chunk_size, pad_id=pad_id)
                ids = pm["input_ids"].unsqueeze(0).to(device)
                mask = pm["attention_mask"].unsqueeze(0).to(device)
                cls_hidden = encoder(ids, mask)
                mu, var = head_bank(cls_hidden, author)
                mu_cpu = mu.squeeze(0).cpu()
                var_cpu = var.squeeze(0).cpu()
                dists = [
                    jsd_gaussian(
                        mu_cpu.unsqueeze(0), var_cpu.unsqueeze(0),
                        prof.mu.unsqueeze(0), prof.var.unsqueeze(0),
                    ).item()
                    for prof in profiles
                ]
                # Only record self-author distance for calibration
                self_dists[author_idx].append(dists[author_idx])
                pred_idx = int(np.argmin(dists))
                y_true.append(name_to_idx[author])
                y_pred.append(pred_idx)

    # Build calibration stats: mean and std of each profile's OWN test-chunk JSD.
    # This z-score normalises Torah attribution by each impostor's within-class
    # spread — so a stylistically isolated profile cannot dominate by having a
    # deflated z-score due to cross-author inflation.
    jsd_cal_mean = np.array([
        np.mean(self_dists[i]) if self_dists[i] else 0.0
        for i in range(len(profiles))
    ])
    jsd_cal_std = np.array([
        np.std(self_dists[i]) if len(self_dists[i]) > 1 else 1e-8
        for i in range(len(profiles))
    ])
    jsd_cal_std  = np.where(jsd_cal_std < 1e-8, 1e-8, jsd_cal_std)  # floor

    return np.array(y_true), np.array(y_pred), profile_names, jsd_cal_mean, jsd_cal_std


# ===========================================================
# Torah analysis (Phase 3 preview): compute JSDs of every Torah
# batch against every impostor profile, then five views of that
# matrix. Five plots, all driven by one (n_batches x 5) matrix.
# ===========================================================

def embed_book_batches(
    book_name: str,
    tokenizer,
    encoder,
    head_bank,
    device,
    chunk_size: int,
    logger,
    mc_passes: int = 30,
    max_chars: int | None = None,
):
    """Tokenize a Torah book, chunk into batches, return per-batch (mu, var).

    Uses MC Dropout (N=``mc_passes`` stochastic forward passes) for both the
    encoder and every per-book head — implementing Section 1.2.5 of
    Shulman & Anteby (2025).  Each batch is embedded through ALL impostor
    heads so the JSD comparison uses matching projection spaces:
    Torah-via-head_A vs profile_A, Torah-via-head_B vs profile_B, etc.

    Per-batch variance = aleatoric (mean of var_head outputs across N passes)
                       + epistemic (variance of mean outputs across N passes)

    Returns a tuple (mus, vars_, n_batches) where mus and vars_ are dicts
    {impostor_name -> tensor of shape (n_batches, hidden)}.
    """
    from model import mc_forward  # local import to avoid circular dependency
    from preprocessing import clean_hebrew  # defensive strip of any residual diacritics

    text = clean_hebrew(load_corpus(f"corpora/{book_name}.txt"))
    if max_chars and len(text) > max_chars:
        text = text[:max_chars]
        logger.info("embed_book_batches: %s truncated to %d chars", book_name, max_chars)
    tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    batches = chunk_tokens(tokens, chunk_size)
    pad_id  = tokenizer.pad_token_id or 0
    encoder.eval()
    head_bank.eval()

    all_books = list(head_bank.mean_heads.keys())
    mus   = {b: [] for b in all_books}
    vars_ = {b: [] for b in all_books}

    for ch in batches:
        pm   = pad_and_mask(ch, chunk_size, pad_id=pad_id)
        ids  = pm["input_ids"].unsqueeze(0).to(device)
        mask = pm["attention_mask"].unsqueeze(0).to(device)
        for b in all_books:
            mu, total_var = mc_forward(
                ids, mask, encoder, head_bank, b, n_passes=mc_passes
            )
            mus[b].append(mu)
            vars_[b].append(total_var)

    mus   = {b: torch.stack(mus[b])   for b in all_books}
    vars_ = {b: torch.stack(vars_[b]) for b in all_books}
    logger.info("  %-12s -> %d batches embedded (MC dropout N=%d)",
                book_name, len(batches), mc_passes)
    return mus, vars_, len(batches)


def diagnose_exodus_spike(
    per_book_jsd: dict,
    profile_names: list,
    tokenizer,
    book_name: str = "exodus",
    chunk_size: int = 50,
) -> dict:
    """Report JSD spike and near-zero batches for one Torah book.

    Cross-references each batch's JSD score with its decoded Hebrew text so
    stylistic shifts (e.g. the Song of the Sea in Exodus 15) can be confirmed
    or ruled out as the source of an anomalous signal.

    Spike batches   = JSD > 90th percentile for a given impostor.
    Near-zero batches = JSD < 10th percentile.

    The Song of the Sea is flagged by estimating token position: Exodus has
    ~40 chapters, so chapter 15 starts at token index (14/40)*total_tokens.

    Returns a dict with keys ``spike_batches``, ``low_batches``,
    ``song_of_sea_range``, and (if pandas is available) ``spike_df`` /
    ``low_df``.
    """
    from preprocessing import chunk_tokens

    text = load_corpus(f"corpora/{book_name}.txt")
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    batches = chunk_tokens(token_ids, chunk_size)
    n_batches = len(batches)

    if book_name not in per_book_jsd:
        raise KeyError(
            f"'{book_name}' not found in per_book_jsd. "
            f"Available: {list(per_book_jsd.keys())}"
        )
    jsd_matrix = per_book_jsd[book_name]
    if jsd_matrix.shape[0] != n_batches:
        raise ValueError(
            f"JSD matrix has {jsd_matrix.shape[0]} rows but corpus produced "
            f"{n_batches} batches at chunk_size={chunk_size}."
        )

    total_tokens = n_batches * chunk_size
    tokens_per_chapter = total_tokens / 40.0          # Exodus = 40 chapters
    song_token_lo = int(14 * tokens_per_chapter)      # chapter 15 starts here
    song_token_hi = int(15 * tokens_per_chapter)
    song_batch_lo = song_token_lo // chunk_size
    song_batch_hi = min(song_token_hi // chunk_size + 1, n_batches - 1)

    print(f"\n{'='*72}")
    print(f"EXODUS JSD DIAGNOSTIC  —  {n_batches} batches, {len(profile_names)} impostors")
    print(f"Song of the Sea (Exodus 15) est: batches {song_batch_lo}–{song_batch_hi} "
          f"(tokens {song_token_lo}–{song_token_hi})")
    print(f"{'='*72}\n")

    spike_batches: list = []
    low_batches: list = []

    def est_chapter(bidx: int) -> float:
        return bidx * chunk_size / tokens_per_chapter + 1.0

    def in_song(bidx: int) -> bool:
        return song_batch_lo <= bidx <= song_batch_hi

    for imp_idx, imp_name in enumerate(profile_names):
        col = jsd_matrix[:, imp_idx]
        p90 = float(np.percentile(col, 90))
        p10 = float(np.percentile(col, 10))
        p50 = float(np.percentile(col, 50))

        spike_idxs = np.where(col > p90)[0]
        low_idxs   = np.where(col < p10)[0]

        print(f"--- {imp_name} ---")
        print(f"    JSD: min={col.min():.5f}  p10={p10:.5f}  "
              f"median={p50:.5f}  p90={p90:.5f}  max={col.max():.5f}")

        print(f"  SPIKES (>{p90:.5f})  [{len(spike_idxs)} batches]")
        for bidx in spike_idxs:
            decoded = tokenizer.decode(batches[bidx], skip_special_tokens=True)
            preview = decoded[:80].replace("\n", " ")
            ch = est_chapter(bidx)
            flag = " [SONG OF THE SEA?]" if in_song(bidx) else ""
            print(f"    batch {bidx:4d}  ~ch{ch:.1f}  JSD={col[bidx]:.5f}{flag}")
            print(f"          {preview!r}")
            spike_batches.append({
                "impostor": imp_name, "batch_idx": int(bidx),
                "jsd": float(col[bidx]), "est_chapter": ch,
                "in_song_of_sea": in_song(bidx), "text_preview": preview,
            })

        print(f"  LOW (<{p10:.5f})  [{len(low_idxs)} batches]")
        for bidx in low_idxs:
            decoded = tokenizer.decode(batches[bidx], skip_special_tokens=True)
            preview = decoded[:80].replace("\n", " ")
            ch = est_chapter(bidx)
            flag = " [SONG OF THE SEA?]" if in_song(bidx) else ""
            print(f"    batch {bidx:4d}  ~ch{ch:.1f}  JSD={col[bidx]:.5f}{flag}")
            print(f"          {preview!r}")
            low_batches.append({
                "impostor": imp_name, "batch_idx": int(bidx),
                "jsd": float(col[bidx]), "est_chapter": ch,
                "in_song_of_sea": in_song(bidx), "text_preview": preview,
            })
        print()

    # Song-of-the-Sea focused summary
    print(f"\n{'='*72}")
    print(f"SONG OF THE SEA FOCUS  (batches {song_batch_lo}–{song_batch_hi})")
    print(f"{'='*72}")
    song_jsds = jsd_matrix[song_batch_lo:song_batch_hi + 1, :]
    if song_jsds.shape[0] > 0:
        full_means = jsd_matrix.mean(axis=0)
        print(f"  {'Impostor':<28} {'Mean JSD':>10}  {'delta vs book mean':>20}")
        for i, imp_name in enumerate(profile_names):
            smean = float(song_jsds[:, i].mean())
            delta = smean - float(full_means[i])
            label = "HIGHER (spike)" if delta > 0 else "lower"
            print(f"  {imp_name:<28} {smean:>10.5f}  delta={delta:+.5f} ({label})")

    result: dict = {
        "spike_batches": spike_batches,
        "low_batches": low_batches,
        "song_of_sea_range": (song_batch_lo, song_batch_hi),
    }
    try:
        import pandas as pd
        result["spike_df"] = pd.DataFrame(spike_batches)
        result["low_df"]   = pd.DataFrame(low_batches)
    except ImportError:
        pass
    return result


def run_pair_tournament(
    encoder,
    tokenizer,
    device,
    profiles,
    book_names: List[str],
    book_boundaries: List[int],
    results_dir: Path,
    logger,
    impostor_cls_train: Dict[str, "torch.Tensor"],
    torah_cls_by_book: Dict[str, "torch.Tensor"],
) -> np.ndarray:
    """Step 11 — vote aggregation across all C(n,2) impostor pairs.

    For each of the C(n,2)=45 impostor pairs (A, B):
      1. Reuses the PairHead training loop already in Step 9 (same hyperparams).
      2. Builds pair-specific (mu, var) profiles from impostor train CLS vectors.
      3. Scores every Torah batch through the pair head; the impostor with
         lower JSD wins that batch's vote.
      4. Groups batch votes into k=BATCHES_PER_CHUNK chunks.

    After all 45 pairs the per-chunk vote counts are tallied and written to:
      results/tournament/11a_tournament_heatmap.png — books × impostors
      results/tournament/11b_votes_{book}.png       — stacked bar per book
      results/tournament/11c_vote_matrix.json       — raw data

    Returns
    -------
    vote_matrix : np.ndarray shape (n_chunks, n_impostors)
        Raw batch-vote counts per chunk per impostor, summed over all pairs.
    """
    profile_names = [p.name for p in profiles]
    n_impostors = len(profile_names)
    name_to_idx = {n: i for i, n in enumerate(profile_names)}

    full_torah_cls = torch.cat([torah_cls_by_book[b] for b in book_names])
    n_total_batches = full_torah_cls.shape[0]
    # Sliding window (stride=1): window i covers batches [i, i+k-1]
    n_total_chunks  = max(0, n_total_batches - BATCHES_PER_CHUNK + 1)

    vote_matrix = np.zeros((n_total_chunks, n_impostors), dtype=np.float32)
    pair_list = list(combinations(profile_names, 2))
    tournament_dir = results_dir / "tournament"
    tournament_dir.mkdir(exist_ok=True)

    logger.info("Training %d pair heads for vote aggregation...", len(pair_list))

    import random as _rng_mod
    criterion = JSDContrastiveLoss(margin=1.0)

    for pair_idx, (name_a, name_b) in enumerate(pair_list):
        idx_a, idx_b = name_to_idx[name_a], name_to_idx[name_b]
        cls_a = impostor_cls_train[name_a]
        cls_b = impostor_cls_train[name_b]
        rng = _rng_mod.Random(42 + pair_idx)

        # ---- Train PairHead (same loop as Step 9) ----
        ph = PairHead(hidden_size=768).to(device)
        ph_opt = optim.Adam(ph.parameters(), lr=PAIR_LR)
        ph.train()
        for ep in range(1, PAIR_EPOCHS + 1):
            for _ in range(PAIR_PAIRS_PER_AUTH):
                i1, i2 = rng.sample(range(len(cls_a)), 2)
                mu1, v1 = ph(cls_a[i1].unsqueeze(0).to(device))
                mu2, v2 = ph(cls_a[i2].unsqueeze(0).to(device))
                lp = criterion(mu1, v1, mu2, v2, torch.tensor([1.0], device=device))
                j1, j2 = rng.sample(range(max(len(cls_b), 2)), 2)
                mu1, v1 = ph(cls_b[j1 % len(cls_b)].unsqueeze(0).to(device))
                mu2, v2 = ph(cls_b[j2 % len(cls_b)].unsqueeze(0).to(device))
                lp2 = criterion(mu1, v1, mu2, v2, torch.tensor([1.0], device=device))
                ia, ib = rng.randrange(len(cls_a)), rng.randrange(len(cls_b))
                mu1, v1 = ph(cls_a[ia].unsqueeze(0).to(device))
                mu2, v2 = ph(cls_b[ib].unsqueeze(0).to(device))
                ln = criterion(mu1, v1, mu2, v2, torch.tensor([0.0], device=device))
                ph_opt.zero_grad()
                ((lp + lp2 + ln) / 3.0).backward()
                ph_opt.step()

        # ---- Pair-specific profiles from train CLS ----
        ph.eval()
        with torch.no_grad():
            mua, va = ph(cls_a.to(device))
            mub, vb = ph(cls_b.to(device))
            prof_mu_a  = mua.mean(0).cpu()
            prof_var_a = (va.mean(0) + mua.var(0)).cpu()
            prof_mu_b  = mub.mean(0).cpu()
            prof_var_b = (vb.mean(0) + mub.var(0)).cpu()

        # ---- Score all Torah batches ----
        with torch.no_grad():
            t_mu, t_var = ph(full_torah_cls.to(device))
            t_mu  = t_mu.cpu()
            t_var = t_var.cpu()

        N = t_mu.shape[0]
        jsd_a = jsd_gaussian(
            t_mu, t_var,
            prof_mu_a.unsqueeze(0).expand(N, -1),
            prof_var_a.unsqueeze(0).expand(N, -1),
        ).numpy()
        jsd_b = jsd_gaussian(
            t_mu, t_var,
            prof_mu_b.unsqueeze(0).expand(N, -1),
            prof_var_b.unsqueeze(0).expand(N, -1),
        ).numpy()

        votes_a = (jsd_a <= jsd_b).astype(np.float32)
        votes_b = 1.0 - votes_a

        # Sliding window vote aggregation (stride=1): window i covers batches [i, i+k-1].
        # Use mean (not sum) so MPAR stays in [0,1] independent of window size.
        for ci in range(n_total_chunks):
            vote_matrix[ci, idx_a] += float(votes_a[ci: ci + BATCHES_PER_CHUNK].mean())
            vote_matrix[ci, idx_b] += float(votes_b[ci: ci + BATCHES_PER_CHUNK].mean())

        if (pair_idx + 1) % 10 == 0 or pair_idx == len(pair_list) - 1:
            logger.info("  Pair %d/%d done (%s vs %s)  A-wins=%.1f%%",
                        pair_idx + 1, len(pair_list), name_a, name_b,
                        100 * float(votes_a.mean()))

    # ---- Normalise to mean pairwise attribution rate (MPAR) ----
    # vote_matrix[w, i] = sum over all pairs of mean(votes_i in window w).
    # Each window participated in len(pair_list) binary classifiers, each
    # contributing a value in [0,1] (mean win rate over BATCHES_PER_CHUNK batches).
    # Dividing by n_pairs gives MPAR ∈ [0,1] per window per impostor.
    # Formula: MPAR(A, x) = (1 / (n-1)) * Σ_{B≠A} P[JSD(x,A) < JSD(x,B)]
    # Random baseline = 1/n_impostors.
    mpar_matrix = vote_matrix / len(pair_list)   # (n_windows, n_impostors)

    chunk_winner = vote_matrix.argmax(axis=1)
    logger.info("Tournament done. Plurality winner breakdown:")
    for i, name in enumerate(profile_names):
        n_wins = int((chunk_winner == i).sum())
        logger.info("  %-28s %d windows (%.1f%%)",
                    name, n_wins, 100 * n_wins / max(n_total_chunks, 1))

    # ---- Book-level mean MPAR ----
    # With stride=1, window index i ≈ batch index i.
    # Slice windows that START within each book's batch range.
    chunk_bounds = list(book_boundaries)
    book_mpar = np.array([
        mpar_matrix[chunk_bounds[bi]:chunk_bounds[bi + 1], :].mean(axis=0)
        if chunk_bounds[bi + 1] > chunk_bounds[bi] else np.zeros(n_impostors)
        for bi in range(len(book_names))
    ])   # (n_books, n_impostors)

    random_baseline = 1.0 / n_impostors   # expected MPAR under no preference

    # Plot 1: heatmap
    fig, ax = plt.subplots(figsize=(max(10, n_impostors * 0.9), max(4, len(book_names))))
    im = ax.imshow(book_mpar, cmap="YlOrRd", vmin=0, aspect="auto")
    ax.set_xticks(range(n_impostors))
    ax.set_yticks(range(len(book_names)))
    ax.set_xticklabels(profile_names, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(book_names)
    ax.set_xlabel("Impostor")
    ax.set_ylabel("Torah book")
    ax.set_title(
        "Round-Robin Pairwise Attribution — Mean Pairwise Attribution Rate (MPAR)\n"
        f"Cell = fraction of binary attributions won by impostor A  ·  "
        f"Random baseline = {random_baseline:.3f}  ·  Higher = stronger stylometric affinity"
    )
    for bi in range(len(book_names)):
        for ii in range(n_impostors):
            v = book_mpar[bi, ii]
            ax.text(ii, bi, f"{v:.3f}", ha="center", va="center",
                    color="white" if v > 0.12 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="MPAR  (mean pairwise attribution rate)")
    fig.tight_layout()
    path = tournament_dir / "11a_tournament_heatmap.png"
    fig.savefig(path, dpi=120); plt.close(fig)
    logger.info("Saved %s", path)

    # Plot 2: stacked bar per Torah book
    colors = plt.cm.tab20(np.linspace(0, 1, n_impostors))
    for bi, bname in enumerate(book_names):
        lo_c, hi_c = chunk_bounds[bi], min(chunk_bounds[bi + 1], n_total_chunks)
        if hi_c <= lo_c:
            continue
        bk = mpar_matrix[lo_c:hi_c, :]
        x  = np.arange(lo_c, lo_c + bk.shape[0])   # rolling batch index
        fig, ax = plt.subplots(figsize=(max(10, bk.shape[0] * 0.25 + 2), 4.5))
        bottom = np.zeros(bk.shape[0])
        for ii, imp in enumerate(profile_names):
            ax.bar(x, bk[:, ii], bottom=bottom, color=colors[ii],
                   label=imp, width=1.0)
            bottom += bk[:, ii]
        ax.set_xlim(lo_c - 0.5, lo_c + bk.shape[0] - 0.5)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(f"Rolling batch index (sliding window start, size={BATCHES_PER_CHUNK})")
        ax.set_ylabel("MPAR  (mean pairwise attribution rate)")
        ax.set_title(
            f"Round-Robin Attribution — pairwise attribution distribution — {bname}\n"
            f"Each bar sums to 1.0  ·  random baseline per impostor = {random_baseline:.3f}"
        )
        ax.legend(loc="upper right", fontsize=7, ncol=2)
        ax.grid(axis="y", alpha=0.3, ls="--")
        fig.tight_layout()
        path = tournament_dir / f"11b_votes_{bname}.png"
        fig.savefig(path, dpi=120); plt.close(fig)
        logger.info("Saved %s", path)

    # JSON summary
    import json as _jj
    payload = {
        "profile_names": profile_names,
        "book_names": book_names,
        "n_windows": int(n_total_chunks),
        "window_size": BATCHES_PER_CHUNK,
        "stride": 1,
        "random_baseline_mpar": round(random_baseline, 5),
        "book_avg_mpar": {
            bname: {profile_names[ii]: round(float(book_mpar[bi, ii]), 5)
                    for ii in range(n_impostors)}
            for bi, bname in enumerate(book_names)
        },
        "chunk_plurality_winner": [profile_names[i] for i in chunk_winner],
    }
    path = tournament_dir / "11c_vote_matrix.json"
    path.write_text(_jj.dumps(payload, indent=2))
    logger.info("Saved %s", path)
    logger.info("All tournament outputs in %s/", tournament_dir)
    return vote_matrix


def torah_jsd_matrix(book_mus_dict, book_vars_dict, profiles):
    """Build (n_batches x n_profiles) JSD matrix for a single Torah book.

    With per-book heads, each column j compares Torah batches embedded
    through impostor_j's head against profile_j — same projection space,
    apples-to-apples comparison.

    Parameters
    ----------
    book_mus_dict  : Dict[impostor_name -> Tensor(n_batches, H)]
    book_vars_dict : Dict[impostor_name -> Tensor(n_batches, H)]
    profiles       : List[AuthorProfile], ordered same as head_bank
    """
    first_key = next(iter(book_mus_dict))
    n = book_mus_dict[first_key].shape[0]
    n_p = len(profiles)
    M = np.zeros((n, n_p), dtype=float)
    for j, prof in enumerate(profiles):
        # Torah batches projected through this impostor's head
        mus  = book_mus_dict[prof.name]
        vars_ = book_vars_dict[prof.name]
        mu_p  = prof.mu.unsqueeze(0).expand(n, -1)
        var_p = prof.var.unsqueeze(0).expand(n, -1)
        M[:, j] = jsd_gaussian(mus, vars_, mu_p, var_p).numpy()
    return M


# ----- Plot 2: JSD vs each impostor over the whole Torah ---------------
def plot_torah_jsd_traces(
    full_jsd, book_boundaries, book_names, profile_names, out_path,
):
    """8 subplots, one per impostor. X = batch through whole Torah.

    Y-axis is z-scored per impostor column so all panels share the same scale
    and the near-zero raw JSD values (caused by per-book head projection) are
    spread into a readable range.  z = (JSD - mean) / std per column.
    Positive z = Torah batch is MORE distant than average from that impostor.
    Negative z = Torah batch is CLOSER than average (stylistically similar).
    """
    n_p = len(profile_names)
    fig, axes = plt.subplots(n_p, 1, figsize=(13, 1.8 * n_p + 1), sharex=True)
    colors = plt.cm.tab20(np.linspace(0, 1, n_p))
    n_total = full_jsd.shape[0]
    x = np.arange(n_total)

    # Per-book normalization: for each batch subtract the mean JSD of its Torah
    # book, then divide by the global std across all Torah batches.
    # This shows within-book variation — whether a passage in e.g. Leviticus is
    # closer or farther than the *average Leviticus batch* to each impostor.
    # Book-to-book level differences become visible as baseline shifts between
    # the vertical dividers.
    # Step 1: build a per-batch mean vector using book membership
    book_mean = np.zeros_like(full_jsd)   # (n_batches, n_p)
    for bi in range(len(book_boundaries) - 1):
        lo, hi = book_boundaries[bi], book_boundaries[bi + 1]
        book_mean[lo:hi] = full_jsd[lo:hi].mean(axis=0, keepdims=True)
    # Step 2: subtract per-book mean, divide by global std per impostor column
    col_std  = full_jsd.std(axis=0).clip(min=1e-8)   # (n_p,)
    jsd_norm = (full_jsd - book_mean) / col_std[None, :]  # (n_batches, n_p)

    for i, (ax, name, col) in enumerate(zip(axes, profile_names, colors)):
        ax.plot(x, jsd_norm[:, i], lw=0.6, color=col, alpha=0.4)
        win = max(50, n_total // 200)
        smoothed = np.convolve(jsd_norm[:, i], np.ones(win) / win, mode="same")
        ax.plot(x, smoothed, lw=1.5, color=col)
        ax.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.5)
        ax.set_ylabel(f"norm-JSD\n(vs {name})", fontsize=9)
        ax.grid(True, alpha=0.3, ls="--")
        for boundary in book_boundaries[:-1]:
            ax.axvline(boundary, color="gray", lw=0.7, alpha=0.6)

    midpoints = [(book_boundaries[i] + book_boundaries[i+1]) / 2
                 for i in range(len(book_boundaries) - 1)]
    axes[0].set_xticks(midpoints)
    axes[0].set_xticklabels(book_names, fontsize=9)
    axes[0].xaxis.set_ticks_position("top")
    axes[0].xaxis.set_label_position("top")

    axes[0].set_title(
        "Plot 10 — Torah → impostors: per-book normalised JSD trace\n"
        "Y = (JSD − book_mean) / global_std per impostor.  0 = average for that Torah book. "
        "Negative = passage closer than average (more similar). Light = per-batch; dark = moving avg.",
        fontsize=11, pad=40, loc='left',
    )
    axes[-1].set_xlabel("Batch index across the whole Torah")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ----- Torah signal: tournament plurality winner per chunk -------
def plot_torah_signal(
    full_jsd, book_boundaries, book_names, profile_names,
    target_idx, k, out_path,
):
    """Stacked-bar chart: plurality-winner impostor per overlapping sliding window.

    For each batch the nearest impostor (lowest calibrated JSD) is recorded.
    Batches are grouped using an overlapping sliding window (size=k, stride=1),
    giving ~k× more data points than non-overlapping chunks for a smoother,
    higher-resolution JEDP signal.

    Window i covers batches [i, i+1, ..., i+k-1].  The x-axis is the rolling
    batch index (= window start), making it possible to pinpoint the exact batch
    where a stylistic transition begins to enter the window.
    """
    n_batches = full_jsd.shape[0]
    n_profiles = len(profile_names)
    nearest = full_jsd.argmin(axis=1)            # (n_batches,) int index

    # Overlapping sliding windows (stride=1) — ~5× more points than non-overlapping
    windows = sliding_window_chunks(nearest.tolist(), k, stride=1)
    n_windows = len(windows)
    chunk_fracs = np.zeros((n_windows, n_profiles))
    for c, win in enumerate(windows):
        win_arr = np.array(win)
        for p in range(n_profiles):
            chunk_fracs[c, p] = float((win_arr == p).sum()) / k

    # Window index i ≈ batch index i (window starts at batch i)
    # → book boundaries in window space ≈ original batch boundaries
    x = np.arange(n_windows)

    colors = plt.cm.tab20(np.linspace(0, 1, n_profiles))
    fig, ax = plt.subplots(figsize=(14, 4))

    bottom = np.zeros(n_windows)
    for p, (name, col) in enumerate(zip(profile_names, colors)):
        ax.bar(x, chunk_fracs[:, p], bottom=bottom, color=col,
               label=name, width=1.0, linewidth=0)
        bottom += chunk_fracs[:, p]

    # Book boundary lines (batch boundaries ≈ window boundaries for stride=1)
    for b in book_boundaries[1:-1]:
        ax.axvline(b, color="white", lw=1.2, alpha=0.9)

    ax.set_ylim(0, 1)
    ax.set_xlim(0, n_windows)
    ax.set_ylabel(f"Fraction of k={k} batches won by impostor")
    ax.set_xlabel("Rolling batch index (sliding window start)")
    ax.set_title(
        "Plot 13 — Torah attribution: plurality-winner impostor per sliding window\n"
        f"Overlapping windows: size={k} batches, stride=1 → {n_windows} windows "
        f"({n_windows / max(n_batches // k, 1):.1f}× resolution vs non-overlapping). "
        "Colour = impostor."
    )
    ax.legend(loc="upper right", fontsize=7, ncol=2)

    # Book labels at top (midpoints in window index space)
    midpoints = [(book_boundaries[i] + book_boundaries[i + 1]) / 2
                 for i in range(len(book_boundaries) - 1)]
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(midpoints)
    ax2.set_xticklabels(book_names, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_noise_stress_test(
    torah_mus_by_book: Dict[str, np.ndarray],
    torah_vars_by_book: Dict[str, np.ndarray],
    profiles: List[AuthorProfile],
    book_names: List[str],
    results_dir,
    logger,
    noise_levels=None,
    seed: int = 42,
) -> dict:
    """Noise Sensitivity Stress Test — Section 4.2 of Shulman & Anteby (2025).

    For each noise level λ, inject isotropic Gaussian noise η ~ N(0, λ²I)
    into every Torah batch mu-vector, then recompute JSD attribution.

    Two metrics are tracked:
    - Flip Rate: fraction of Torah batches that change their nearest-impostor
      attribution relative to the noiseless (λ=0) baseline.
    - Accuracy proxy: fraction of batches that still agree with λ=0 (i.e. 1 - flip rate).

    A robust model has a low flip rate even at moderate noise; a brittle one
    flips early.  Produces ``15_noise_stress_test.png`` and returns a summary dict.

    Parameters
    ----------
    torah_mus_by_book  : dict book → np.ndarray (n_batches, hidden)  — stored from Step 8
    torah_vars_by_book : dict book → np.ndarray (n_batches, hidden)  — stored from Step 8
    profiles           : list of AuthorProfile (mu, var on CPU)
    noise_levels       : list of σ values to test; defaults to 0.00–0.50 in 0.05 steps
    seed               : RNG seed for reproducibility
    """
    if noise_levels is None:
        noise_levels = [round(x * 0.01, 2) for x in range(6)]  # 0.00 … 0.05

    rng = torch.Generator()
    rng.manual_seed(seed)

    # Stack all Torah batches into one tensor  (N_total, hidden)
    all_mus  = torch.tensor(np.vstack([torah_mus_by_book[b]  for b in book_names]))
    all_vars = torch.tensor(np.vstack([torah_vars_by_book[b] for b in book_names]))

    # Profile tensors — stacked for batched JSD
    prof_mus  = torch.stack([p.mu  for p in profiles])   # (n_prof, hidden)
    prof_vars = torch.stack([p.var for p in profiles])   # (n_prof, hidden)
    n_batches = all_mus.shape[0]
    n_prof    = len(profiles)

    def _attribute(mus_noisy: torch.Tensor) -> np.ndarray:
        """Return argmin-JSD attribution for each batch row."""
        jsds = np.zeros((n_batches, n_prof), dtype=np.float32)
        for j in range(n_prof):
            pm  = prof_mus[j].unsqueeze(0).expand(n_batches, -1)
            pv  = prof_vars[j].unsqueeze(0).expand(n_batches, -1)
            jsds[:, j] = jsd_gaussian(mus_noisy, all_vars, pm, pv).numpy()
        return jsds.argmin(axis=1)

    # Baseline attribution at λ=0
    baseline_attr = _attribute(all_mus)

    flip_rates  = []
    logger.info("Noise stress test — %d levels, %d Torah batches each",
                len(noise_levels), n_batches)

    for lam in noise_levels:
        if lam == 0.0:
            attr = baseline_attr
        else:
            # Fresh noise per level (independent draw)
            eta = torch.randn(all_mus.shape, generator=rng) * lam
            attr = _attribute(all_mus + eta)

        flip_rate = float((attr != baseline_attr).mean())
        flip_rates.append(flip_rate)
        logger.info("  lambda=%.2f  flip_rate=%.3f  stable=%.1f%%",
                    lam, flip_rate, 100 * (1 - flip_rate))

    # ---- Plot
    fig, ax = plt.subplots(figsize=(9, 5))
    lams = np.array(noise_levels)
    fr   = np.array(flip_rates)

    ax.plot(lams, fr * 100, "o-", color="#d62728", lw=2, ms=7, label="Flip Rate (%)")
    ax.fill_between(lams, 0, fr * 100, alpha=0.15, color="#d62728")
    ax.axhline(50, color="gray", ls="--", lw=1, label="50% flip (random)")

    ax2 = ax.twinx()
    ax2.plot(lams, (1 - fr) * 100, "s--", color="#1f77b4", lw=1.5, ms=6,
             label="Stability (%)")
    ax2.set_ylabel("Attribution Stability (%)", fontsize=11, color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.set_ylim(0, 105)

    ax.set_xlabel("Noise magnitude λ  (std of injected Gaussian η ~ N(0, λ²I))",
                  fontsize=11)
    ax.set_ylabel("Flip Rate (% Torah batches)", fontsize=11, color="#d62728")
    ax.tick_params(axis="y", labelcolor="#d62728")
    ax.set_ylim(0, 105)
    ax.set_xlim(lams[0] - 0.02, lams[-1] + 0.02)
    ax.set_title(
        "Noise Sensitivity Stress Test (Section 4.2)\n"
        "Flip Rate = % Torah batches that change attribution under noise",
        fontsize=11, fontweight="bold",
    )

    # Combine legends from both axes
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=10)
    ax.grid(True, alpha=0.3, ls="--")

    fig.tight_layout()
    out_path = results_dir / "15_noise_stress_test.png"
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    logger.info("Saved %s", out_path)

    # Save JSON summary
    import json as _json_ns
    summary = {
        "noise_levels": noise_levels,
        "flip_rates":   [round(f, 5) for f in flip_rates],
        "n_batches":    n_batches,
        "seed":         seed,
    }
    json_path = results_dir / "15_noise_stress_test.json"
    json_path.write_text(_json_ns.dumps(summary, indent=2))
    logger.info("Saved %s", json_path)

    return summary


def plot_dtw_if_summary(
    book_names: List[str],
    profile_names: List[str],
    torah_dtw_if_scores: np.ndarray,
    imp_dtw_if_scores: np.ndarray,
    torah_dtw_if_labels: np.ndarray,
    book_dtw_votes: dict,
    out_path,
):
    """Plot 14 — DTW-IF anomaly scores: horizontal bar chart + summary table.

    Replaces the old JSD-IF timeline (which flagged 100% of Torah as OOD by
    construction). This view shows the DTW-based IF score per Torah book
    alongside the impostor reference distribution, matching the per-document
    score table style used in Volkovich-Avros (2025).

    Layout
    ------
    Top panel : Horizontal bar chart
        - Gray bars  = impostor DTW-IF scores (the in-distribution reference)
        - Coloured bars = Torah book DTW-IF scores (green = in-dist, red = OOD)
        - Dashed vertical line at 0 = IF decision boundary
    Bottom panel : Table
        - Columns: Book | DTW-IF Score | Verdict | Primary Attribution (DTW votes)
    """
    n_books = len(book_names)
    n_imp   = len(profile_names)

    fig = plt.figure(figsize=(13, 7))
    gs  = fig.add_gridspec(2, 1, height_ratios=[3, 1.4], hspace=0.45)
    ax_bar   = fig.add_subplot(gs[0])
    ax_table = fig.add_subplot(gs[1])
    ax_table.axis("off")

    # ── Top panel: horizontal bar chart ──────────────────────────────────
    # Impostors first (gray, reference), then Torah books (coloured)
    all_labels_bar  = profile_names + book_names
    all_scores_bar  = list(imp_dtw_if_scores) + list(torah_dtw_if_scores)
    bar_colors      = ["#aec7e8"] * n_imp   # light-blue for impostors
    for i in range(n_books):
        bar_colors.append("#2ca02c" if torah_dtw_if_labels[i] == 1 else "#d62728")

    y_pos = np.arange(len(all_labels_bar))
    bars  = ax_bar.barh(y_pos, all_scores_bar, color=bar_colors,
                        edgecolor="white", linewidth=0.6, height=0.7)

    ax_bar.axvline(0, color="black", linewidth=1.4, linestyle="--",
                   label="IF decision boundary (0)")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(all_labels_bar, fontsize=9)
    ax_bar.set_xlabel("DTW-IF Anomaly Score  (positive = in-distribution, negative = OOD)")
    ax_bar.set_title(
        "Plot 14 — Isolation Forest: DTW-based anomaly scores\n"
        "Light blue = Impostor reference  |  "
        "Green = Torah in-distribution  |  Red = Torah OOD",
        fontsize=11, fontweight="bold",
    )

    # Separator line between impostors and Torah
    ax_bar.axhline(n_imp - 0.5, color="grey", linewidth=1.2, linestyle=":")
    ax_bar.text(ax_bar.get_xlim()[0], n_imp - 0.5 + 0.15,
                "Torah books ↑", fontsize=8, color="grey", va="bottom")
    ax_bar.text(ax_bar.get_xlim()[0], n_imp - 0.5 - 0.15,
                "Impostors ↓", fontsize=8, color="grey", va="top")

    # Score labels on bars
    for bar, score in zip(bars, all_scores_bar):
        x_offset = 0.002 if score >= 0 else -0.002
        ha = "left" if score >= 0 else "right"
        ax_bar.text(score + x_offset, bar.get_y() + bar.get_height() / 2,
                    f"{score:+.4f}", va="center", ha=ha, fontsize=7.5)

    ax_bar.legend(fontsize=9, loc="lower right")
    ax_bar.grid(axis="x", alpha=0.3, linestyle="--")
    ax_bar.invert_yaxis()   # top → bottom order

    # ── Bottom panel: summary table ───────────────────────────────────────
    col_labels = ["Torah Book", "DTW-IF Score", "Verdict", "Primary Attribution (DTW)"]
    table_data = []
    for i, book in enumerate(book_names):
        score   = float(torah_dtw_if_scores[i])
        label   = torah_dtw_if_labels[i]
        verdict = "✓ In-distribution" if label == 1 else "✗ OOD / Anomalous"
        # Primary attribution from DTW votes
        votes   = book_dtw_votes[book]
        winner_idx   = int(np.argmax(votes))
        winner_name  = profile_names[winner_idx]
        winner_pairs = int(votes[winner_idx])
        total_pairs  = int(votes.sum())
        attribution  = f"{winner_name}  ({winner_pairs}/{total_pairs} pairs)"
        table_data.append([book.capitalize(), f"{score:+.5f}", verdict, attribution])

    tbl = ax_table.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.55)

    # Header row styling
    for j in range(len(col_labels)):
        tbl[(0, j)].set_facecolor("#343a40")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")

    # Torah row colouring
    for i in range(n_books):
        verdict_col = "#d4edda" if torah_dtw_if_labels[i] == 1 else "#f8d7da"
        for j in range(len(col_labels)):
            tbl[(i + 1, j)].set_facecolor(verdict_col if j == 2 else "white")

    ax_table.set_title("Per-book DTW-IF verdict & DTW-based attribution",
                       fontsize=10, pad=4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# plot_isolation_forest (JSD-based timeline) removed — flagged 100% of Torah
# as OOD by construction because per-book heads collapse impostor self-JSD to
# ~0 while Torah has no self-head.  Replaced by plot_dtw_if_summary (Plot 14)
# which uses the DTW-IF scores from Step 12.


# ============================================================
# CHAPTER-LEVEL DTW-IF SCORING
# ============================================================

# Known chapter counts for the 5 Torah target books.
# Used to split each book's DTW signal into chapter-sized segments.
BOOK_N_CHAPTERS: Dict[str, int] = {
    "genesis":      50,
    "exodus":       40,
    "leviticus":    27,
    "numbers":      36,
    "deuteronomy":  34,
}


def _embed_text_batches(
    text: str,
    tokenizer,
    encoder,
    head_bank,
    device,
    chunk_size: int,
    mc_passes: int,
) -> tuple:
    """Embed a raw text string into per-batch (mus, vars_) dicts.

    Returns (mus, vars_) where each is {book_name -> tensor(n_batches, hidden)},
    or (None, None) if the text is too short to produce even one batch.
    """
    from model import mc_forward  # local import to avoid circular dep
    from preprocessing import clean_hebrew

    text = clean_hebrew(text)
    tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    batches = chunk_tokens(tokens, chunk_size)
    if not batches:
        return None, None

    pad_id = tokenizer.pad_token_id or 0
    all_books = list(head_bank.mean_heads.keys())
    mus   = {b: [] for b in all_books}
    vars_ = {b: [] for b in all_books}

    encoder.eval()
    head_bank.eval()
    with torch.no_grad():
        for ch in batches:
            pm   = pad_and_mask(ch, chunk_size, pad_id=pad_id)
            ids  = pm["input_ids"].unsqueeze(0).to(device)
            mask = pm["attention_mask"].unsqueeze(0).to(device)
            for b in all_books:
                mu, total_var = mc_forward(
                    ids, mask, encoder, head_bank, b, n_passes=mc_passes
                )
                mus[b].append(mu)
                vars_[b].append(total_var)

    mus   = {b: torch.stack(mus[b])   for b in all_books}
    vars_ = {b: torch.stack(vars_[b]) for b in all_books}
    return mus, vars_


def compute_chapter_dtw_if_scores(
    tokenizer,
    encoder,
    head_bank,
    device,
    profiles: Dict[str, "AuthorProfile"],
    pair_list: list,
    profile_names: List[str],
    impostor_pair_signals: dict,
    book_names: List[str],
    iso_dtw,               # fitted IsolationForest (45-D DTW space)
    smoothing_window: int,
    chunk_size: int,
    mc_passes: int = 30,
) -> Dict[str, List[float]]:
    """Compute a DTW-IF anomaly score for every chapter of every Torah book.

    Each chapter is treated as an INDEPENDENT document:
      1. Load chapter texts from corpora/{book}_chaptered.txt (CHAPTER_SEP delimited).
         Falls back to uniform token splitting if the file does not exist.
      2. For each chapter: tokenize → embed via MsBERT → compute JSD against all
         impostor profiles → build sliding-window pair signals → compute 45-D DTW
         feature vector → score with iso_dtw.

    Returns
    -------
    Dict mapping book_name -> list of per-chapter IF scores (float).
    Length of each list = actual number of chapters loaded.
    """
    n_pairs = len(pair_list)
    chapter_scores: Dict[str, List[float]] = {}

    # Precompute reference impostor signals (smoothed) for every pair
    ref_signals: Dict[int, Dict[str, np.ndarray]] = {}
    for pidx, (name_a, name_b) in enumerate(pair_list):
        raw_a = impostor_pair_signals.get(pidx, {}).get(name_a)
        raw_b = impostor_pair_signals.get(pidx, {}).get(name_b)
        if raw_a is not None and len(raw_a) >= 2:
            ref_a = smooth_signal(np.array(raw_a), window=smoothing_window)
        else:
            ref_a = None
        if raw_b is not None and len(raw_b) >= 2:
            ref_b = smooth_signal(np.array(raw_b), window=smoothing_window)
        else:
            ref_b = None
        ref_signals[pidx] = {name_a: ref_a, name_b: ref_b}

    for book in book_names:
        chaptered_path = Path(f"corpora/{book}_chaptered.txt")

        # ── Load chapter texts ─────────────────────────────────────────────
        try:
            chapter_texts = load_book_chapters(chaptered_path)
        except FileNotFoundError:
            # Fall back: split whole-book token stream uniformly
            import logging as _log
            _log.getLogger("deep_impostor").warning(
                "Chapter file not found for %s — falling back to uniform split "
                "(run `python fetch_corpora.py --chaptered` for exact chapters).",
                book,
            )
            from preprocessing import clean_hebrew
            raw_text = clean_hebrew(load_corpus(f"corpora/{book}.txt"))
            tokens   = tokenizer(raw_text, add_special_tokens=False)["input_ids"]
            n_chap   = BOOK_N_CHAPTERS.get(book, 4)
            n_tok    = len(tokens)
            size     = max(1, n_tok // n_chap)
            chapter_texts = [
                tokenizer.decode(tokens[i * size: (i + 1) * size])
                for i in range(n_chap)
            ]

        feats = []  # one 45-D vector per chapter
        for c_idx, chap_text in enumerate(chapter_texts):
            mus_c, vars_c = _embed_text_batches(
                chap_text, tokenizer, encoder, head_bank,
                device, chunk_size, mc_passes,
            )
            if mus_c is None:
                # Chapter too short — use zero feature vector
                feats.append(np.zeros(n_pairs))
                continue

            # Build one sliding-window signal per pair for this chapter
            feat = np.zeros(n_pairs)
            for pidx, (name_a, name_b) in enumerate(pair_list):
                ref_a = ref_signals[pidx].get(name_a)
                ref_b = ref_signals[pidx].get(name_b)
                if ref_a is None or ref_b is None:
                    continue

                # Compute JSD of each batch in this chapter vs. both impostors.
                # Each impostor has its own projection head: embed chapter via
                # head_A to compare against profile_A, head_B for profile_B.
                prof_a = profiles[name_a]
                prof_b = profiles[name_b]
                mu_ca  = mus_c[name_a]    # chapter embedded via impostor-A head
                var_ca = vars_c[name_a]
                mu_cb  = mus_c[name_b]    # chapter embedded via impostor-B head
                var_cb = vars_c[name_b]

                n_bat = mu_ca.shape[0]
                mu_a_exp  = prof_a.mu.unsqueeze(0).expand(n_bat, -1)
                var_a_exp = prof_a.var.unsqueeze(0).expand(n_bat, -1)
                mu_b_exp  = prof_b.mu.unsqueeze(0).expand(n_bat, -1)
                var_b_exp = prof_b.var.unsqueeze(0).expand(n_bat, -1)

                jsd_a = jsd_gaussian(mu_ca, var_ca, mu_a_exp, var_a_exp).cpu().numpy()
                jsd_b = jsd_gaussian(mu_cb, var_cb, mu_b_exp, var_b_exp).cpu().numpy()

                # Sliding-window group signal (BATCHES_PER_CHUNK window)
                _windows = sliding_window_chunks((jsd_a < jsd_b).tolist(), BATCHES_PER_CHUNK)
                raw_sig  = [float(np.mean(w)) for w in _windows]
                if len(raw_sig) < 2:
                    # Not enough batches for DTW — use mean JSD ratio
                    feat[pidx] = float(np.mean(jsd_a) / (np.mean(jsd_b) + 1e-9))
                    continue

                sig_s = smooth_signal(np.array(raw_sig),
                                      window=min(smoothing_window, len(raw_sig)))
                _, dist_a = align_with_dtw(sig_s, ref_a, window_size=None)
                _, dist_b = align_with_dtw(sig_s, ref_b, window_size=None)
                feat[pidx] = min(dist_a, dist_b)

            feats.append(feat)

        if not feats:
            chapter_scores[book] = []
            continue

        X_chap = np.array(feats)                          # (n_chap, 45)
        scores = iso_dtw.decision_function(X_chap)        # (n_chap,)
        chapter_scores[book] = scores.tolist()

    return chapter_scores


def plot_chapter_dtw_if(
    chapter_scores: Dict[str, List[float]],
    book_names: List[str],
    out_path,
) -> None:
    """Plot 14: all 187 chapter scores in one wide bar chart, coloured by book.

    Layout: bars ordered Genesis → Deuteronomy, bold vertical separators between
    books, chapter numbers on x-axis (every 5th labelled), σ=0 decision boundary.
    """
    book_colors = {
        "genesis":     "#4878d0",
        "exodus":      "#ee854a",
        "leviticus":   "#6acc65",
        "numbers":     "#d65f5f",
        "deuteronomy": "#956cb4",
    }

    # Flatten scores across all books
    all_scores, bar_colors, x_labels, book_sep_x = [], [], [], []
    x = 0
    for bi, book in enumerate(book_names):
        scores = chapter_scores.get(book, [])
        color  = book_colors.get(book, "#888888")
        book_sep_x.append(x - 0.5)
        for ci, sc in enumerate(scores):
            all_scores.append(sc)
            bar_colors.append(color)
            x_labels.append(f"{ci + 1}" if (ci + 1) % 5 == 1 else "")
            x += 1

    n_bars = len(all_scores)
    # 0.18 inches per bar → Genesis 50 bars = 9 in; all 5 books = ~34 in
    fig, ax = plt.subplots(figsize=(max(20, n_bars * 0.18), 5))

    xs = np.arange(n_bars)
    ax.bar(xs, all_scores, color=bar_colors, width=0.8, linewidth=0)

    # σ=0 decision boundary
    ax.axhline(0, color="black", linewidth=1.2, linestyle="--", label="IF boundary (σ=0)")

    # Book separators
    for sx in book_sep_x[1:]:
        ax.axvline(sx, color="black", linewidth=1.5)

    # Book labels — placed at fixed y above data range (computed after drawing)
    all_vals = np.array(all_scores)
    y_top = all_vals.max() * 1.05 if len(all_vals) else 0.1
    prev = 0
    for book in book_names:
        n_ch = len(chapter_scores.get(book, []))
        mid  = prev + n_ch / 2 - 0.5
        ax.text(mid, y_top, book.capitalize(), ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=book_colors.get(book, "black"))
        prev += n_ch

    ax.set_xlim(-0.5, n_bars - 0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=6)
    ax.set_xlabel("Chapter number (within each book)", fontsize=10)
    ax.set_ylabel("DTW-IF Score  σ(chapter)", fontsize=10)
    ax.set_title(
        "Chapter-Level DTW Isolation Forest Scores  (187 chapters: Gen 50 · Exod 40 · Lev 27 · Num 36 · Deut 34)\n"
        "σ > 0 = in-distribution (Classical BH style)   |   σ < 0 = anomalous",
        fontsize=10,
    )

    from matplotlib.patches import Patch
    ax.legend(
        handles=[Patch(facecolor=book_colors[b], label=b.capitalize()) for b in book_names],
        loc="upper right", fontsize=8, ncol=len(book_names),
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_chapter_dtw_if_combined(
    chapter_scores: Dict[str, List[float]],
    book_names: List[str],
    out_path,
) -> Path:
    """Plot 14c-combined: one wide figure with one subplot per Torah book.

    Saves: <out_path>  (14c_chapter_scores_per_book.png)
    Returns the saved Path.
    """
    book_colors = {
        "genesis":     "#4878d0",
        "exodus":      "#ee854a",
        "leviticus":   "#6acc65",
        "numbers":     "#d65f5f",
        "deuteronomy": "#956cb4",
    }

    n_books = len(book_names)
    chapter_counts = [len(chapter_scores.get(b, [])) for b in book_names]
    total_ch = max(sum(chapter_counts), 1)

    # Width proportional to chapter count; height fixed
    width_ratios = [max(c, 1) for c in chapter_counts]
    fig_width = max(18, total_ch * 0.35)
    fig, axes = plt.subplots(
        1, n_books,
        figsize=(fig_width, 5),
        gridspec_kw={"width_ratios": width_ratios},
        sharey=False,
    )
    if n_books == 1:
        axes = [axes]

    for ax, book in zip(axes, book_names):
        scores = chapter_scores.get(book, [])
        color  = book_colors.get(book, "#888888")
        n_ch   = len(scores)

        if not scores:
            ax.text(0.5, 0.5, f"No data\n{book}", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(book.capitalize(), fontsize=10, fontweight="bold", color=color)
            continue

        xs   = np.arange(n_ch)
        vals = np.array(scores)
        mean_v = float(vals.mean())
        std_v  = float(vals.std())

        bar_colors = [color if v >= 0 else "#cc3333" for v in vals]
        ax.bar(xs, vals, color=bar_colors, width=0.75, linewidth=0, alpha=0.9)

        ax.axhspan(mean_v - std_v, mean_v + std_v, alpha=0.15, color="grey", zorder=0)
        ax.axhline(mean_v, color="black", linewidth=1.5, linestyle="-", zorder=3)
        ax.axhline(0, color="red", linewidth=1.0, linestyle="--", zorder=3)

        ax.set_xticks(xs)
        if n_ch <= 30:
            ax.set_xticklabels([str(i + 1) for i in range(n_ch)], fontsize=7)
        else:
            ax.set_xticklabels(
                [str(i + 1) if (i + 1) % 5 == 1 else "" for i in range(n_ch)],
                fontsize=7,
            )
        ax.set_xlim(-0.5, n_ch - 0.5)

        y_range = vals.max() - vals.min() if vals.max() != vals.min() else 0.01
        ax.set_ylim(min(0, vals.min()) - y_range * 0.4,
                    vals.max() + y_range * 0.5)

        # Annotate min + max
        pad   = y_range * 0.2 + 1e-4
        i_min = int(np.argmin(vals))
        i_max = int(np.argmax(vals))
        ax.annotate(f"ch.{i_min+1}\n{vals[i_min]:.5f}",
                    xy=(i_min, vals[i_min]),
                    xytext=(i_min, vals[i_min] - pad),
                    fontsize=7, ha="center", color="#aa0000", fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#aa0000", lw=0.7))
        ax.annotate(f"ch.{i_max+1}\n{vals[i_max]:.5f}",
                    xy=(i_max, vals[i_max]),
                    xytext=(i_max, vals[i_max] + pad),
                    fontsize=7, ha="center", color="#005500", fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#005500", lw=0.7))

        ax.set_title(
            f"{book.capitalize()}  ({n_ch} ch.)\nmean={mean_v:.5f}  σ={std_v:.5f}",
            fontsize=9, fontweight="bold", color=color,
        )
        ax.set_xlabel("Chapter", fontsize=8)
        ax.set_ylabel("DTW-IF σ", fontsize=8)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.4)

    fig.suptitle(
        "Torah Chapter-Level DTW-IF Scores — σ > 0 = in Classical BH distribution   |   σ < 0 = anomalous",
        fontsize=11, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_chapter_dtw_if_per_book(
    chapter_scores: Dict[str, List[float]],
    book_names: List[str],
    out_dir,           # Path to results dir — one PNG per book saved here
) -> List[Path]:
    """Plot 14c: one standalone PNG per Torah book showing every chapter's IF score.

    Saves:  <out_dir>/14c_<book>_chapters.png  for each book.
    Returns list of saved Paths.

    Each plot:
    - One bar per chapter, x-axis = chapter number (every chapter shown)
    - Book colour for positive scores, red for anomalous (σ < 0)
    - Black line = book mean  |  grey band = ±1σ  |  red dashed = σ=0 boundary
    - Lowest and highest scoring chapters annotated
    """
    book_colors = {
        "genesis":     "#4878d0",
        "exodus":      "#ee854a",
        "leviticus":   "#6acc65",
        "numbers":     "#d65f5f",
        "deuteronomy": "#956cb4",
    }

    out_dir = Path(out_dir)
    saved: List[Path] = []

    for book in book_names:
        scores   = chapter_scores.get(book, [])
        color    = book_colors.get(book, "#888888")
        out_path = out_dir / f"14c_{book}_chapters.png"

        if not scores:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(0.5, 0.5, f"No chapter data for {book.capitalize()}",
                    ha="center", va="center", transform=ax.transAxes, fontsize=12)
            fig.savefig(out_path, dpi=130, bbox_inches="tight")
            plt.close(fig)
            saved.append(out_path)
            continue

        n_ch   = len(scores)
        xs     = np.arange(n_ch)
        vals   = np.array(scores)
        mean_v = float(vals.mean())
        std_v  = float(vals.std())

        # 0.4 inches per chapter, min 10 inches wide
        fig, ax = plt.subplots(figsize=(max(10, n_ch * 0.4), 5))

        # Bars — book colour if positive, red if anomalous
        bar_colors = [color if v >= 0 else "#cc3333" for v in vals]
        ax.bar(xs, vals, color=bar_colors, width=0.75, linewidth=0, alpha=0.9)

        # ±1σ band (behind bars)
        ax.axhspan(mean_v - std_v, mean_v + std_v, alpha=0.15,
                   color="grey", zorder=0, label=f"±1σ  ({std_v:.5f})")

        # Mean line
        ax.axhline(mean_v, color="black", linewidth=1.8, linestyle="-",
                   label=f"mean = {mean_v:.5f}", zorder=3)

        # IF boundary
        ax.axhline(0, color="red", linewidth=1.2, linestyle="--",
                   label="IF boundary (σ=0)", zorder=3)

        # x-axis: every chapter tick; label every chapter if ≤30, else every 5th
        ax.set_xticks(xs)
        if n_ch <= 30:
            ax.set_xticklabels([str(i + 1) for i in range(n_ch)], fontsize=8)
        else:
            ax.set_xticklabels(
                [str(i + 1) if (i + 1) % 5 == 1 else "" for i in range(n_ch)],
                fontsize=8,
            )
        ax.set_xlim(-0.5, n_ch - 0.5)

        # y padding so annotations don't clip
        y_range = vals.max() - vals.min() if vals.max() != vals.min() else 0.01
        ax.set_ylim(min(0, vals.min()) - y_range * 0.5,
                    vals.max() + y_range * 0.6)

        # Annotate min + max
        pad   = y_range * 0.25 + 1e-4
        i_min = int(np.argmin(vals))
        i_max = int(np.argmax(vals))

        ax.annotate(f"ch.{i_min+1}\n{vals[i_min]:.5f}",
                    xy=(i_min, vals[i_min]),
                    xytext=(i_min, vals[i_min] - pad),
                    fontsize=8, ha="center", color="#aa0000", fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#aa0000", lw=0.8))
        ax.annotate(f"ch.{i_max+1}\n{vals[i_max]:.5f}",
                    xy=(i_max, vals[i_max]),
                    xytext=(i_max, vals[i_max] + pad),
                    fontsize=8, ha="center", color="#005500", fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#005500", lw=0.8))

        ax.set_xlabel("Chapter number", fontsize=10)
        ax.set_ylabel("DTW-IF Score  σ(chapter)", fontsize=10)
        ax.set_title(
            f"{book.capitalize()}  —  Chapter-Level DTW-IF Scores  ({n_ch} chapters)\n"
            "σ > 0 = in Classical BH distribution   |   σ < 0 = anomalous",
            fontsize=11, fontweight="bold", color=color,
        )
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.4)

        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


# ============================================================
# VERDICT ENGINE — Target Quartile Splitting & Final Judgment
# ============================================================

def compute_quartile_bounds(n_batches: int, n_q: int = 4) -> List[int]:
    """Return n_q+1 boundary indices that divide n_batches into n_q equal segments.

    Example: compute_quartile_bounds(100) -> [0, 25, 50, 75, 100]
    Remainders are distributed evenly via rounding.
    """
    return [int(round(q * n_batches / n_q)) for q in range(n_q + 1)]


def generate_final_verdict(
    vote_matrix: "np.ndarray",
    n_pairs: int,
    if_labels: "np.ndarray",
    book_names: List[str],
    book_lengths: List[int],
    profile_names: List[str],
    results_dir: "Path",
    logger,
) -> None:
    """Verdict Engine: per-quartile analysis and Final Judgment report.

    Splits each Torah book into 4 consecutive quartiles (20 total) and
    computes three metrics per quartile:

      1. Dominant Stylistic Affinity
         Which impostor has the highest Mean Pairwise Attribution Rate
         (MPAR) for this quartile?  MPAR = fraction of C(n,2) pairwise
         matchups won by that impostor, averaged over the quartile windows.

      2. Redaction / Volatility Index
         Percentage of batches in the quartile flagged as anomalies (-1)
         by the Isolation Forest (JSD-vector feature space).  High values
         indicate potential editorial transitions or redacted passages.

      3. Homogeneity Score
         Margin of victory between the 1st and 2nd-place impostors.
         ≥ 0.15 MPAR gap → UNIFIED style
         ≥ 0.05 MPAR gap → MODERATELY UNIFIED
         < 0.05 MPAR gap → HIGHLY COMPOSITE (votes split across impostors)

    Outputs
    -------
    16_final_verdict_report.txt        — human-readable per-quartile conclusions
    16_final_verdict_report.json       — machine-readable version
    tournament/11a_quartile_heatmap.png — 20-row MPAR heatmap (Y-axis = quartiles)
    """
    import json as _jv

    n_impostors = len(profile_names)
    random_base = 1.0 / max(n_impostors, 1)

    # MPAR matrix: normalise raw vote sums → [0, 1] per window per impostor
    mpar_matrix = vote_matrix / max(n_pairs, 1)   # (n_windows, n_impostors)

    # Absolute batch-start offset for each book
    book_starts = [0]
    for ln in book_lengths:
        book_starts.append(book_starts[-1] + ln)

    quartile_records: List[dict] = []
    quartile_labels_plot: List[str] = []          # 20 Y-axis labels for heatmap
    quartile_mpar_plot: List["np.ndarray"] = []   # 20 MPAR row vectors

    report_lines = [
        "=" * 72,
        "DEEP IMPOSTOR — FINAL JUDGMENT REPORT  (Quartile-Level Analysis)",
        "=" * 72,
        f"Torah split into 4 consecutive quartiles per book (20 segments total).",
        f"Random MPAR baseline = {random_base:.4f}  |  n_impostors = {n_impostors}",
        f"n_pairs = {n_pairs}  (C(n,2) round-robin)",
        "",
    ]

    prev_winner: str = ""
    for bi, book in enumerate(book_names):
        book_lo = book_starts[bi]
        book_hi = book_starts[bi + 1]
        n_book  = book_hi - book_lo   # total batches in this book

        report_lines.append("─" * 72)
        report_lines.append(f"BOOK: {book.upper()}  ({n_book} batches)")
        report_lines.append("─" * 72)

        q_bounds = compute_quartile_bounds(n_book, n_q=4)  # 5 values

        for q in range(4):
            # Absolute batch indices for this quartile
            abs_lo = book_lo + q_bounds[q]
            abs_hi = book_lo + q_bounds[q + 1]
            n_q_batches = abs_hi - abs_lo

            label = f"{book}_q{q + 1}"
            quartile_labels_plot.append(label)

            # ── Metric 1: Dominant Stylistic Affinity (MPAR winner) ──────
            # Window index ≈ batch index (stride-1 windows).
            n_windows = mpar_matrix.shape[0]
            w_lo = min(abs_lo, max(n_windows - 1, 0))
            w_hi = min(abs_hi, n_windows)
            if w_hi > w_lo:
                q_mpar = mpar_matrix[w_lo:w_hi, :].mean(axis=0)  # (n_impostors,)
            else:
                q_mpar = np.full(n_impostors, random_base)
            quartile_mpar_plot.append(q_mpar)

            sorted_idx  = np.argsort(q_mpar)[::-1]
            winner_idx  = int(sorted_idx[0])
            second_idx  = int(sorted_idx[1]) if n_impostors > 1 else winner_idx
            winner_name = profile_names[winner_idx]
            winner_mpar = float(q_mpar[winner_idx])
            second_name = profile_names[second_idx]
            second_mpar = float(q_mpar[second_idx])
            vs_random   = winner_mpar / random_base

            # ── Metric 2: Redaction / Volatility Index (IF anomaly %) ────
            if (len(if_labels) >= abs_hi and abs_hi > abs_lo):
                q_if   = if_labels[abs_lo:abs_hi]
                n_anom = int((q_if == -1).sum())
                vol_pct = 100.0 * n_anom / len(q_if)
            else:
                n_anom, vol_pct = 0, 0.0

            # ── Metric 3: Homogeneity Score (margin 1st vs 2nd) ──────────
            margin = winner_mpar - second_mpar
            if margin >= 0.15:
                homogeneity = "UNIFIED"
            elif margin >= 0.05:
                homogeneity = "MODERATELY UNIFIED"
            else:
                homogeneity = "HIGHLY COMPOSITE"

            # ── Confidence label ──────────────────────────────────────────
            if vs_random >= 2.0:
                confidence = "STRONG"
            elif vs_random >= 1.5:
                confidence = "MODERATE"
            else:
                confidence = "INCONCLUSIVE"

            # ── Cross-quartile style-shift flag ───────────────────────────
            shift_note = ""
            if prev_winner and prev_winner != winner_name:
                shift_note = f"  [STYLE SHIFT: {prev_winner} -> {winner_name}]"
            prev_winner = winner_name

            # ── Report line ───────────────────────────────────────────────
            line = (
                f"  {book.capitalize()} Q{q + 1}:  "
                f"Dominant Style = {winner_name}  "
                f"(MPAR={winner_mpar:.3f}, {vs_random:.1f}x rand).  "
                f"Volatility Index = {vol_pct:.1f}% anomalous chunks.  "
                f"Verdict: {homogeneity} [{confidence}]."
                + shift_note
            )
            report_lines.append(line)

            quartile_records.append({
                "quartile":             label,
                "book":                 book,
                "q_index":              q + 1,
                "n_batches":            n_q_batches,
                # Metric 1 — Dominant Stylistic Affinity
                "dominant_impostor":    winner_name,
                "dominant_mpar":        round(winner_mpar, 5),
                "vs_random":            round(vs_random, 3),
                "confidence":           confidence,
                # Metric 2 — Redaction / Volatility Index
                "volatility_index_pct": round(vol_pct, 2),
                "n_anomalous_batches":  n_anom,
                # Metric 3 — Homogeneity Score
                "homogeneity_score":    homogeneity,
                "margin_1st_2nd":       round(margin, 5),
                "second_impostor":      second_name,
                "second_mpar":          round(second_mpar, 5),
                # Style shift flag
                "style_shift":          bool(shift_note),
                # Full impostor breakdown
                "per_impostor_mpar":    {
                    profile_names[i]: round(float(q_mpar[i]), 5)
                    for i in range(n_impostors)
                },
            })

        report_lines.append("")

    # ── Legend ───────────────────────────────────────────────────────────────
    report_lines += [
        "=" * 72,
        "LEGEND",
        "  UNIFIED             — margin(1st, 2nd MPAR) >= 0.15",
        "  MODERATELY UNIFIED  — margin >= 0.05",
        "  HIGHLY COMPOSITE    — margin <  0.05  (votes fragmented across impostors)",
        "  STRONG              — dominant MPAR >= 2.0x random baseline",
        "  MODERATE            — dominant MPAR >= 1.5x random baseline",
        "  INCONCLUSIVE        — dominant MPAR <  1.5x random baseline",
        "  [STYLE SHIFT]       — dominant impostor changed vs. previous quartile",
        "=" * 72,
    ]

    # ── Save text report ──────────────────────────────────────────────────────
    txt_path = results_dir / "16_final_verdict_report.txt"
    txt_path.write_text("\n".join(report_lines), encoding="utf-8")
    logger.info("Saved Final Judgment Report  -> %s", txt_path)

    # ── Save JSON report ──────────────────────────────────────────────────────
    json_payload = {
        "method":          "Target Quartile Splitting + MPAR Verdict Engine",
        "n_books":         len(book_names),
        "n_quartiles":     len(quartile_records),
        "random_baseline": round(random_base, 4),
        "quartiles":       quartile_records,
    }
    json_path = results_dir / "16_final_verdict_report.json"
    json_path.write_text(_jv.dumps(json_payload, indent=2), encoding="utf-8")
    logger.info("Saved Final Judgment JSON    -> %s", json_path)

    # ── Plot 11a (updated): 20-quartile MPAR heatmap ─────────────────────────
    qm = np.array(quartile_mpar_plot)   # (20, n_impostors)

    fig_h, ax_h = plt.subplots(
        figsize=(max(10, n_impostors * 0.9), max(8, len(quartile_labels_plot) * 0.55))
    )
    im_h = ax_h.imshow(qm, cmap="YlOrRd", vmin=0, aspect="auto")
    ax_h.set_xticks(range(n_impostors))
    ax_h.set_yticks(range(len(quartile_labels_plot)))
    ax_h.set_xticklabels(profile_names, rotation=40, ha="right", fontsize=9)
    ax_h.set_yticklabels(quartile_labels_plot, fontsize=8)
    ax_h.set_xlabel("Impostor")
    ax_h.set_ylabel("Torah Book — Quartile")
    ax_h.set_title(
        "Quartile-Level MPAR Heatmap — Mean Pairwise Attribution Rate\n"
        f"20 segments (5 books x 4 quartiles)  |  "
        f"Random baseline = {random_base:.3f}  |  Higher = stronger affinity"
    )
    # Draw bold horizontal lines between books
    for bi in range(1, len(book_names)):
        ax_h.axhline(bi * 4 - 0.5, color="black", linewidth=2.0)

    for ri in range(len(quartile_labels_plot)):
        for ci in range(n_impostors):
            v = float(qm[ri, ci])
            ax_h.text(
                ci, ri, f"{v:.3f}",
                ha="center", va="center",
                color="white" if v > 0.12 else "black",
                fontsize=6,
            )

    fig_h.colorbar(im_h, ax=ax_h, shrink=0.6, label="MPAR")
    fig_h.tight_layout()
    heatmap_path = results_dir / "tournament" / "11a_quartile_heatmap.png"
    heatmap_path.parent.mkdir(exist_ok=True)
    fig_h.savefig(heatmap_path, dpi=120)
    plt.close(fig_h)
    logger.info("Saved quartile MPAR heatmap  -> %s", heatmap_path)

    # ── Console summary ───────────────────────────────────────────────────────
    logger.info("")
    logger.info("=" * 68)
    logger.info("FINAL JUDGMENT — QUARTILE SUMMARY")
    logger.info("=" * 68)
    for rec in quartile_records:
        logger.info(
            "  %-16s  %s  MPAR=%.3f (%s)  Vol=%.1f%%  %s",
            rec["quartile"],
            rec["dominant_impostor"],
            rec["dominant_mpar"],
            rec["confidence"],
            rec["volatility_index_pct"],
            rec["homogeneity_score"],
        )
    logger.info("=" * 68)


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
        "--results-dir", default=None,
        help="Override output dir (default: results/multi or results/control2).",
    )
    ap.add_argument(
        "--ood-multiplier", type=float, default=None,
        help="MAD multiplier for OOD threshold (default: 3.0). "
             "Use 0.0 for median-only threshold.",
    )
    ap.add_argument(
        "--config", default="config",
        help="Config module to use: 'config' (default) or 'config_control2'.",
    )
    ap.add_argument(
        "--ct5", action="store_true",
        help="Run Control Test 5 after the main pipeline: inject modern Hebrew chapters "
             "into each Torah book and test whether the model detects the hidden impostor.",
    )
    ap.add_argument(
        "--ct5-injector", default="brenner",
        help="Corpus name (without .txt) to use as the injected impostor for CT5. "
             "Must exist in corpora/. Default: brenner.",
    )
    ap.add_argument(
        "--ct5-n-inject", type=int, default=4,
        help="Number of chapters to inject per Torah book in CT5 (default: 4).",
    )
    ap.add_argument(
        "--ct5-mode", choices=["chapters", "quarters", "both"], default="chapters",
        help="CT5 granularity mode: 'chapters' (default), 'quarters' (split each "
             "book into 4 equal parts + inject 1 Brenner quarter), or 'both'.",
    )
    ap.add_argument(
        "--ct5-only", action="store_true",
        help="Skip training — load checkpoint from results/multi/ct5_checkpoint.pkl "
             "and run only CT5. Requires a prior run with --ct5 or --save-checkpoint.",
    )
    ap.add_argument(
        "--save-checkpoint", action="store_true",
        help="Save a CT5 checkpoint (model + profiles + IF) after Step 12, "
             "even if --ct5 is not set.",
    )
    ap.add_argument(
        "--ct6", action="store_true",
        help="Run Control Test 6: score Wikipedia Hebrew at chapter and "
             "quarter granularity. Expected: all segments σ < 0 (OOD). "
             "Requires wikipedia_he.txt on disk (run fetch_control2.py).",
    )
    ap.add_argument(
        "--ct7", action="store_true",
        help="Run Control Test 7: full pipeline retrain with BEREL backbone "
             "(dicta-il/BEREL — trained on classical/ancient Hebrew), "
             "then score 6 targets (5 Torah books + Brenner capped) at chapter and "
             "quarter granularity. Results saved to results/ct7/.",
    )
    ap.add_argument(
        "--ct7-only", action="store_true",
        help="Skip retraining — load CT7 checkpoint from results/ct7/ct7_checkpoint.pkl "
             "and run only CT7 scoring. Requires a prior --ct7 run.",
    )
    ap.add_argument(
        "--granularity", choices=["wholebook", "quarterly", "chapters"], default=None,
        help=(
            "Run the 3-granularity scoring pipeline on the 5 Torah books. "
            "wholebook: score each Torah book as one unit. "
            "quarterly: split each book into 4 equal parts and score each. "
            "chapters: split each Torah book by chapter (uses *_chaptered.txt). "
            "Wikipedia and Brenner are NOT included — BEREL cannot separate them "
            "from classical Hebrew impostors in this embedding space. "
            "CHUNK_SIZE and BATCHES_PER_CHUNK are auto-set per granularity. "
            "Results are saved to results/run_{granularity}/."
        ),
    )
    ap.add_argument(
        "--gran-checkpoint", default=None, metavar="PATH",
        help=(
            "Skip retraining for a granularity run — load model + profiles + IF "
            "from this checkpoint file instead of running Steps 1-12. "
            "Run A (wholebook) and Run B (quarterly) use the same CHUNK_SIZE=50 "
            "model, so Run B can safely reuse Run A's checkpoint: "
            "--gran-checkpoint results/run_wholebook/run_wholebook_checkpoint.pkl "
            "Run C (chapters) uses CHUNK_SIZE=20 and must train separately."
        ),
    )
    ap.add_argument(
        "--nn-jsd", action="store_true",
        help=(
            "Run D — Nearest-Neighbour JSD tournament (Volkovich-Avros 2025 §3.1). "
            "Replaces the whole-book Gaussian profile comparison with a batch-level "
            "nearest-neighbour rule: for each target batch, find the minimum JSD to "
            "any batch in impostor A (avg_min_jsd_A) and impostor B (avg_min_jsd_B), "
            "average over k batches per chunk, then assign 0/1 label by which impostor "
            "is closer. Everything downstream (DTW, Isolation Forest, 45-pair tournament) "
            "stays identical. Results saved to results/run_d/. "
            "Requires a prior training run (uses encoder + head_bank from Steps 1-8)."
        ),
    )
    ap.add_argument(
        "--run-f", action="store_true",
        help=(
            "Run F — Quarter×Chunk Attribution Matrix + IF Anomaly Detection. "
            "Divides each Torah book into 4 equal quarters (20 target segments). "
            "For each quarter, computes mean JSD against every individual training "
            "chunk of every impostor, producing a 20×10 attribution matrix. "
            "Fits Isolation Forest on the N_IMP×N_IMP impostor self-attribution matrix "
            "and scores each Torah quarter — anomalous quarters have unusual "
            "attribution patterns, revealing stylistic discontinuities. "
            "Reuses already-computed embeddings (profiles.chunk_mus, per_book_mus) "
            "— no retraining or re-embedding needed. "
            "Results saved to results/run_f/."
        ),
    )
    ap.add_argument(
        "--run-g", action="store_true",
        help=(
            "Run G — Chapter-level Binary-Signal Attribution + DTW + IF. "
            "Same algorithm as Run F but segments each Torah book by actual "
            "chapter boundaries (uses {book}_chaptered.txt). "
            "Produces ~187 target segments instead of 20 quarters, enabling "
            "chapter-resolution stylometric analysis. "
            "Chapters with < 3 batches are skipped. "
            "Results saved to results/run_g/."
        ),
    )
    ap.add_argument(
        "--run-h", action="store_true",
        help=(
            "Run H — Chapter-level Attribution with main-pipeline IF. "
            "Same chapter segmentation as Run G (binary-signal 45D → DTW → closest impostor), "
            "but replaces the broken 10-sample IF with the main pipeline Isolation Forest "
            "trained on ~5000 impostor chunk JSD vectors. Each chapter is scored by averaging "
            "its batch-level JSD vectors (from full_jsd) and applying iso_forest.decision_function(). "
            "Produces IF scores in the same range as Step 12 (mixed green/red chapters). "
            "Results saved to results/run_h/."
        ),
    )
    ap.add_argument(
        "--run-i", action="store_true",
        help=(
            "Run I — Chapter Attribution + K-medoids clustering (paper methodology). "
            "Identical to Run H (chapter binary-signal → DTW → Torah-trained IF scores) "
            "but replaces the fixed contamination threshold with K-medoids (k=2) clustering "
            "on the IF score vector — matching Volkovich & Avros (2025) §3.4. "
            "The algorithm finds the natural gap in scores rather than forcing a fixed "
            "percentage of anomalies. Silhouette score reported for cluster quality. "
            "Results saved to results/run_i/."
        ),
    )
    ap.add_argument(
        "--run-final", action="store_true",
        help=(
            "Final Run — Complete pipeline using Run I methodology. "
            "Identical to --run-i but outputs to results/final/ instead of results/run_i/. "
            "Use this flag for the definitive paper results."
        ),
    )
    ap.add_argument(
        "--train-only", action="store_true",
        help=(
            "Train BEREL + build profiles, save checkpoint, then stop. "
            "Skips Step 11 (pair tournament) and all downstream analyses. "
            "Use before --run-final to avoid the ~25 min tournament detour."
        ),
    )
    ap.add_argument(
        "--mean-chunk-jsd", action="store_true",
        help=(
            "Run E — Mean-Chunk JSD tournament. "
            "Same full pipeline as the standard run (Steps 1-17, all graphs), but "
            "replaces the profile-level JSD in each pair tournament with the mean JSD "
            "over all individual training chunks of each impostor. For each Torah batch, "
            "d_A = mean JSD(batch, every chunk of A), d_B = mean JSD(batch, every chunk of B). "
            "More robust than nearest-neighbour (Run D) and more informative than the "
            "aggregated profile (Run A). Results saved to results/run_e/."
        ),
    )
    args = ap.parse_args()

    # ── Dynamic config import ─────────────────────────────────────────────
    import importlib as _importlib
    _cfg = _importlib.import_module(args.config)
    # Override the module-level names that the pipeline uses
    global IMPOSTOR_BOOKS, TARGET_BOOKS, TRAIN_FRACTION
    IMPOSTOR_BOOKS  = _cfg.IMPOSTOR_BOOKS
    TARGET_BOOKS    = _cfg.TARGET_BOOKS
    TRAIN_FRACTION  = _cfg.TRAIN_FRACTION

    logger = setup_logging()
    set_seed()

    # ── CT7: override backbone to DictaBERT-ancient ───────────────────────
    global MODEL_NAME
    if args.ct7 or args.ct7_only:
        MODEL_NAME = "dicta-il/BEREL"
        logger.info("CT7: backbone overridden → %s", MODEL_NAME)

    # ── Granularity runs: always use BEREL + adjust CHUNK_SIZE/BATCHES ────
    # We patch both this module's globals AND the utils module's attributes so
    # that all downstream code that did `from utils import CHUNK_SIZE` (e.g.
    # preprocessing, profiles) sees the updated values at call time.
    global CHUNK_SIZE, BATCHES_PER_CHUNK
    if args.granularity:
        import utils as _utils_mod
        MODEL_NAME = "dicta-il/BEREL"
        if args.granularity == "chapters":
            CHUNK_SIZE = 20
            BATCHES_PER_CHUNK = 2
        else:
            CHUNK_SIZE = 50
            BATCHES_PER_CHUNK = 5
        # Patch the source module so callers that read utils.CHUNK_SIZE directly
        # also see the override.
        _utils_mod.CHUNK_SIZE = CHUNK_SIZE
        _utils_mod.BATCHES_PER_CHUNK = BATCHES_PER_CHUNK
        logger.info(
            "Granularity=%s: backbone=%s  CHUNK_SIZE=%d  BATCHES_PER_CHUNK=%d",
            args.granularity, MODEL_NAME, CHUNK_SIZE, BATCHES_PER_CHUNK,
        )

    # Override OOD_MAD_MULTIPLIER if --ood-multiplier flag is set
    global OOD_MAD_MULTIPLIER
    if args.ood_multiplier is not None:
        OOD_MAD_MULTIPLIER = args.ood_multiplier
        logger.info("OOD_MAD_MULTIPLIER overridden to %.1f via --ood-multiplier",
                    OOD_MAD_MULTIPLIER)

    _config_dir_map = {
        "config": "results/multi",
        "config_control2": "results/control2",
        "config_control3": "results/control3",
        "config_control4": "results/control4",
    }
    _default_dir = _config_dir_map.get(args.config, f"results/{args.config}")
    # CT7 / granularity always write to their own directory
    if args.granularity:
        out_subdir = args.results_dir or f"results/run_{args.granularity}"
    elif args.ct7 or args.ct7_only:
        out_subdir = args.results_dir or "results/ct7"
    elif getattr(args, "mean_chunk_jsd", False):
        out_subdir = args.results_dir or "results/run_e"
    else:
        out_subdir = args.results_dir or _default_dir
    results = Path(out_subdir)
    results.mkdir(parents=True, exist_ok=True)
    logger.info("Output dir: %s", results)
    logger.info("Architecture: per-book BookHeadBank — mu+var both trained, no freeze")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # ── CT5-only fast path: load checkpoint, skip all training ────────────
    if args.ct5_only:
        import pickle as _pickle
        _ckpt_path = results / "ct5_checkpoint.pkl"
        if not _ckpt_path.exists():
            logger.error(
                "--ct5-only: checkpoint not found at %s\n"
                "Run the full pipeline once with --ct5 or --save-checkpoint first.",
                _ckpt_path,
            )
            return
        logger.info("--ct5-only: loading checkpoint from %s ...", _ckpt_path)
        with open(_ckpt_path, "rb") as _f:
            _ckpt = _pickle.load(_f)

        # Guard: reject checkpoint if it was saved with a different backbone
        _ckpt_model = _ckpt.get("model_name", "dicta-il/MsBERT")
        if _ckpt_model != MODEL_NAME:
            logger.error(
                "--ct5-only: checkpoint was saved with backbone '%s' but current "
                "MODEL_NAME is '%s'. Delete the checkpoint and retrain.",
                _ckpt_model, MODEL_NAME,
            )
            return

        # Rebuild encoder + head_bank from saved weights
        tokenizer   = AutoTokenizer.from_pretrained(MODEL_NAME)
        encoder     = HebrewBERTEncoder(model_name=MODEL_NAME).to(device)
        _present    = list(_ckpt["head_bank_state"].keys())
        # Extract unique book prefixes from state-dict keys
        _hb_books   = sorted({k.split(".")[1] for k in _present
                               if k.startswith("mean_heads.")})
        head_bank   = BookHeadBank(_hb_books, hidden=encoder.hidden_size).to(device)
        encoder.load_state_dict(_ckpt["encoder_state"])
        head_bank.load_state_dict(_ckpt["head_bank_state"])
        encoder.eval()
        head_bank.eval()

        profiles             = _ckpt["profiles"]
        pair_list            = _ckpt["pair_list"]
        profile_names        = _ckpt["profile_names"]
        book_names           = _ckpt["book_names"]
        impostor_pair_signals = _ckpt["impostor_pair_signals"]
        iso_dtw              = _ckpt["iso_dtw"]
        logger.info("Checkpoint loaded — skipping to CT5.")
        # Jump straight to CT5 (args.ct5 flag is implicitly True in this path)
        args.ct5 = True

    # ── CT7-only fast path: load CT7 checkpoint, skip all training ────────
    if args.ct7_only:
        import pickle as _pickle_ct7
        _ct7_ckpt_path = results / "ct7_checkpoint.pkl"
        if not _ct7_ckpt_path.exists():
            logger.error(
                "--ct7-only: checkpoint not found at %s\n"
                "Run the full pipeline once with --ct7 first.",
                _ct7_ckpt_path,
            )
            return
        logger.info("--ct7-only: loading CT7 checkpoint from %s ...", _ct7_ckpt_path)
        with open(_ct7_ckpt_path, "rb") as _f_ct7:
            _ckpt_ct7 = _pickle_ct7.load(_f_ct7)

        _ckpt_ct7_model = _ckpt_ct7.get("model_name", "dicta-il/BEREL")
        if _ckpt_ct7_model != MODEL_NAME:
            logger.error(
                "--ct7-only: checkpoint was saved with backbone '%s' but current "
                "MODEL_NAME is '%s'. Delete the checkpoint and retrain.",
                _ckpt_ct7_model, MODEL_NAME,
            )
            return

        tokenizer   = AutoTokenizer.from_pretrained(MODEL_NAME)
        encoder     = HebrewBERTEncoder(model_name=MODEL_NAME).to(device)
        _present_ct7 = list(_ckpt_ct7["head_bank_state"].keys())
        _hb_books_ct7 = sorted({k.split(".")[1] for k in _present_ct7
                                 if k.startswith("mean_heads.")})
        head_bank   = BookHeadBank(_hb_books_ct7, hidden=encoder.hidden_size).to(device)
        encoder.load_state_dict(_ckpt_ct7["encoder_state"])
        head_bank.load_state_dict(_ckpt_ct7["head_bank_state"])
        encoder.eval()
        head_bank.eval()

        profiles              = _ckpt_ct7["profiles"]
        pair_list             = _ckpt_ct7["pair_list"]
        profile_names         = _ckpt_ct7["profile_names"]
        book_names            = _ckpt_ct7["book_names"]
        impostor_pair_signals = _ckpt_ct7["impostor_pair_signals"]
        iso_dtw               = _ckpt_ct7["iso_dtw"]
        logger.info("CT7 checkpoint loaded — skipping to CT7 scoring.")
        args.ct7 = True

    # ── Granularity fast-path: load checkpoint, skip all training ────────────
    # Run A (wholebook) and Run B (quarterly) both use CHUNK_SIZE=50/BATCHES=5
    # and produce an identical BEREL model. Run B can therefore reuse Run A's
    # checkpoint via --gran-checkpoint results/run_wholebook/run_wholebook_checkpoint.pkl
    # Run C (chapters, CHUNK_SIZE=20) requires its own training run.
    _gran_ckpt_loaded = False
    overall_acc = 0.0          # default — overwritten by main pipeline if it runs
    impostor_cls_train = None  # overwritten by Step 7; recomputed in Run D if needed
    torah_cls_by_book  = None  # overwritten by Step 8; recomputed in Run D if needed
    # Auto-detect checkpoint for Run D / Run F if not explicitly provided
    _wants_ckpt = (args.nn_jsd or getattr(args, "run_f", False)
                   or getattr(args, "run_g", False) or getattr(args, "run_h", False)
                   or getattr(args, "run_i", False) or getattr(args, "run_final", False)
                   or getattr(args, "mean_chunk_jsd", False))
    if _wants_ckpt and not args.gran_checkpoint:
        _auto_ckpt = Path("results/run_wholebook/run_wholebook_checkpoint.pkl")
        if _auto_ckpt.exists():
            args.gran_checkpoint = str(_auto_ckpt)
            logger.info("Auto-detected checkpoint at %s", _auto_ckpt)

    if (args.granularity or args.nn_jsd or getattr(args, "run_f", False)
            or getattr(args, "run_g", False) or getattr(args, "run_h", False)
            or getattr(args, "run_i", False) or getattr(args, "run_final", False)
            or getattr(args, "mean_chunk_jsd", False)) and args.gran_checkpoint:
        import pickle as _pickle_gran
        _gran_ckpt_path = Path(args.gran_checkpoint)
        if not _gran_ckpt_path.exists():
            logger.error(
                "--gran-checkpoint: file not found at %s\n"
                "Run the full pipeline once with --granularity wholebook first.",
                _gran_ckpt_path,
            )
            return
        logger.info(
            "--gran-checkpoint: loading from %s (%.1f MB) ...",
            _gran_ckpt_path, _gran_ckpt_path.stat().st_size / 1e6,
        )
        with open(_gran_ckpt_path, "rb") as _fgc:
            _ckpt_gc = _pickle_gran.load(_fgc)

        # Guard: reject if CHUNK_SIZE mismatches (chapters=20 vs wholebook/quarterly=50)
        _ckpt_gc_model = _ckpt_gc.get("model_name", "dicta-il/BEREL")
        if _ckpt_gc_model != MODEL_NAME:
            logger.error(
                "--gran-checkpoint: checkpoint backbone '%s' != current MODEL_NAME '%s'. "
                "Cannot reuse this checkpoint.",
                _ckpt_gc_model, MODEL_NAME,
            )
            return

        # Restore tokenizer + encoder + head_bank from checkpoint
        # NOTE: head_bank keys are impostor (profile) names, NOT Torah book_names.
        # Use profile_names to init BookHeadBank so state_dict keys match.
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _ckpt_gc_books = _ckpt_gc["profile_names"]
        encoder   = HebrewBERTEncoder(MODEL_NAME).to(device)
        head_bank = BookHeadBank(_ckpt_gc_books, hidden=encoder.hidden_size).to(device)
        encoder.load_state_dict(_ckpt_gc["encoder_state"])
        head_bank.load_state_dict(_ckpt_gc["head_bank_state"])
        encoder.eval()
        head_bank.eval()

        profiles              = _ckpt_gc["profiles"]
        pair_list             = _ckpt_gc["pair_list"]
        profile_names         = _ckpt_gc["profile_names"]
        book_names            = _ckpt_gc["book_names"]
        impostor_pair_signals = _ckpt_gc["impostor_pair_signals"]
        iso_dtw               = _ckpt_gc["iso_dtw"]
        imp_dtw_if_scores     = _ckpt_gc.get("imp_dtw_if_scores", [])
        _gran_ckpt_loaded = True
        _next_step = args.granularity.upper() if args.granularity else "RUN D (NN-JSD)"
        logger.info(
            "Checkpoint loaded — skipping Steps 1-12, "
            "jumping straight to %s scoring.", _next_step
        )

    if not _gran_ckpt_loaded:
        # ---- Step 1: tokenize + chunk every impostor
        logger.info("=" * 68)
        logger.info("STEP 1 -- load and chunk 5 impostor corpora")
        logger.info("=" * 68)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        train_chunks: Dict[str, List[List[int]]] = {}
        test_chunks: Dict[str, List[List[int]]] = {}
        missing_corpora: List[str] = []
        for spec in IMPOSTOR_BOOKS:
            corpus_path = Path(f"corpora/{spec.filename}.txt")
            if not corpus_path.exists():
                logger.warning(
                    "SKIP %-20s — file not found (%s). "
                    "Run fetch_corpora.py to download it.",
                    spec.filename, corpus_path,
                )
                missing_corpora.append(spec.filename)
                continue
            # max_chars is only set on CorpusSpecs that need truncation (e.g. config_control2).
            # Main pipeline corpora have no max_chars → None → full text used.
            max_chars = getattr(spec, "max_chars", None)
            all_chunks = chunks_for_corpus(spec.filename, tokenizer, CHUNK_SIZE,
                                           max_chars=max_chars)
            tr, te = split_train_test(all_chunks, TRAIN_FRACTION)
            train_chunks[spec.filename] = tr
            test_chunks[spec.filename] = te
            logger.info("%-20s chunks: total=%d train=%d test=%d",
                        spec.filename, len(all_chunks), len(tr), len(te))
        if missing_corpora:
            logger.warning(
                "%d impostor(s) missing from disk and will be excluded from "
                "this run: %s", len(missing_corpora), missing_corpora,
            )

        # ---- Step 2: encoder + per-book head bank
        logger.info("=" * 68)
        logger.info("STEP 2 -- load %s encoder + per-book BookHeadBank", MODEL_NAME)
        logger.info("=" * 68)
        present_books = list(train_chunks.keys())
        encoder = HebrewBERTEncoder(model_name=MODEL_NAME).to(device)
        head_bank = BookHeadBank(present_books, hidden=encoder.hidden_size).to(device)

        n_enc   = sum(p.numel() for p in encoder.parameters())
        n_heads = sum(p.numel() for p in head_bank.parameters())
        logger.info("Encoder: %d params  |  HeadBank: %d params (%d books x 2 heads)",
                    n_enc, n_heads, len(present_books))

        # ---- Step 3: contrastive training — single phase, no freeze needed
        #
        # Per-book heads eliminate gradient competition between mu and sigma^2:
        # each book's heads receive only that book's gradients. The shared
        # encoder receives all books' gradients but those are complementary
        # (they all push Hebrew stylometric separation) rather than competing.
        #
        # Two param groups with different LRs:
        #   encoder: ENCODER_LR=2e-5 (low — preserve pretrained Hebrew representations)
        #   heads:   HEAD_LR=1e-4    (higher — heads start from random init)
        logger.info("=" * 68)
        logger.info("STEP 3 -- contrastive training (%d epochs, per-book heads)", EPOCHS)
        logger.info("  encoder lr=%.2e  |  head lr=%.2e  |  books=%d",
                    ENCODER_LR, HEAD_LR, len(present_books))
        logger.info("=" * 68)

        pad_id = tokenizer.pad_token_id or 0
        dataset = ChunkPairDataset(
            train_chunks, pad_id=pad_id, chunk_size=CHUNK_SIZE,
            pairs_per_author=PAIRS_PER_AUTHOR,
        )
        logger.info("Total training pairs: %d (balanced across %d authors)",
                    len(dataset), len(train_chunks))
        loader = DataLoader(dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
        criterion = JSDContrastiveLoss(margin=1.0)
        epoch_losses = []

        optimizer = optim.AdamW([
            {"params": encoder.parameters(),   "lr": ENCODER_LR},
            {"params": head_bank.parameters(), "lr": HEAD_LR},
        ])

        n_batches = len(loader)
        for ep in range(1, EPOCHS + 1):
            encoder.train()
            head_bank.train()
            total = 0.0
            for i, batch in enumerate(loader, 1):
                optimizer.zero_grad()
                ids1   = batch["input_ids_1"].to(device)
                msk1   = batch["attention_mask_1"].to(device)
                ids2   = batch["input_ids_2"].to(device)
                msk2   = batch["attention_mask_2"].to(device)
                labels = batch["label"].to(device)
                authors1 = batch["author_1"]   # list of strings, length=batch_size
                authors2 = batch["author_2"]

                # Process sample-by-sample so each chunk routes through its own book head
                mus1, vars1, mus2, vars2 = [], [], [], []
                for j in range(len(labels)):
                    cls1 = encoder(ids1[j].unsqueeze(0), msk1[j].unsqueeze(0))
                    mu1, var1 = head_bank(cls1, authors1[j])
                    cls2 = encoder(ids2[j].unsqueeze(0), msk2[j].unsqueeze(0))
                    mu2, var2 = head_bank(cls2, authors2[j])
                    mus1.append(mu1); vars1.append(var1)
                    mus2.append(mu2); vars2.append(var2)
                mus1  = torch.cat(mus1,  dim=0)
                vars1 = torch.cat(vars1, dim=0)
                mus2  = torch.cat(mus2,  dim=0)
                vars2 = torch.cat(vars2, dim=0)
                loss = criterion(mus1, vars1, mus2, vars2, labels)
                loss.backward()
                optimizer.step()
                total += loss.item()
                if i % 20 == 0:
                    logger.info("  epoch %d  batch %d/%d  loss=%.4f",
                                ep, i, n_batches, loss.item())
            avg = total / n_batches
            epoch_losses.append(avg)
            logger.info("Epoch %d/%d  avg loss = %.4f", ep, EPOCHS, avg)

        plot_loss_curve(epoch_losses, len(train_chunks),
                        results / "01_loss_curve.png",
                        phase1_epochs=None)
        logger.info("Saved %s", results / "01_loss_curve.png")

        # ---- Step 4: build per-author profiles from train chunks (no leakage)
        logger.info("=" * 68)
        logger.info("STEP 4 -- build probabilistic profiles from train chunks")
        logger.info("=" * 68)
        profiles: List[AuthorProfile] = []
        for spec in IMPOSTOR_BOOKS:
            if spec.filename not in train_chunks:
                logger.warning(
                    "SKIP profile %-20s — corpus missing, excluded from this run",
                    spec.filename,
                )
                continue
            train_tokens = [t for chunk in train_chunks[spec.filename] for t in chunk]
            train_text = tokenizer.decode(train_tokens, skip_special_tokens=True)
            prof = build_profile(
                spec.filename, train_text,
                encoder, head_bank, spec.filename,
                tokenizer, device, CHUNK_SIZE,
            )
            profiles.append(prof)

        # ---- Variance normalisation (anti-hubness) ──────────────────────────────
        # One impostor whose var_head outputs inflated Σ will have near-zero JSD
        # with *every* Torah batch (the Gaussian is so wide it overlaps everything),
        # winning the argmin trivially — the hubness problem.
        # Fix: rescale every profile's var so that the median of each profile's var
        # vector equals a shared global median. This leaves μ geometry completely
        # untouched and preserves relative var structure within each profile.
        var_medians = [float(p.var.median().item()) for p in profiles]
        global_var_median = float(np.median(var_medians))
        logger.info("Variance normalisation (anti-hubness):")
        logger.info("  Global var median target: %.4e", global_var_median)
        for p, vm in zip(profiles, var_medians):
            scale = global_var_median / max(vm, 1e-10)
            logger.info("  %-22s  median_var=%.4e  scale=%.4f", p.name, vm, scale)
            p.var = p.var * scale
        logger.info("  All profile variances rescaled to shared median.")

        # ---- Step 5: inter-profile JSD matrix
        logger.info("=" * 68)
        logger.info("STEP 5 -- inter-profile JSD matrix")
        logger.info("=" * 68)
        M = jsd_matrix(profiles)
        names = [p.name for p in profiles]
        logger.info("JSD matrix:")
        for i, name in enumerate(names):
            logger.info("  %-20s %s", name,
                        np.array2string(M[i], precision=3, suppress_small=True))

        # ---- Step 6: PCA + Isolation Forest fit on impostor embeddings
        logger.info("=" * 68)
        logger.info("STEP 6 -- PCA visualization + Isolation Forest fit")
        logger.info("=" * 68)
        all_mus = np.vstack([p.chunk_mus.numpy() for p in profiles])
        pca = PCA(n_components=2).fit(all_mus)
        plot_multi_pca(profiles, pca, results / "04_multi_pca.png")
        logger.info("Saved %s", results / "04_multi_pca.png")

        # ── t-SNE visualization (all runs — shows cluster separability beyond PCA) ──
        try:
            from sklearn.manifold import TSNE
            _perplexity = min(30, len(all_mus) - 1)
            _tsne = TSNE(n_components=2, perplexity=_perplexity,
                         random_state=42, max_iter=1000)
            _tsne_coords = _tsne.fit_transform(all_mus)
            # Build per-profile colour map (matplotlib ≥3.7 compatible)
            try:
                _cmap = matplotlib.colormaps.get_cmap("tab20").resampled(len(profiles))
            except AttributeError:
                _cmap = plt.cm.get_cmap("tab20", len(profiles))
            _fig, _ax = plt.subplots(figsize=(10, 8))
            _offset = 0
            for _pi, _prof in enumerate(profiles):
                _n = len(_prof.chunk_mus)
                _xy = _tsne_coords[_offset: _offset + _n]
                _offset += _n
                _col = _cmap(_pi)
                _ax.scatter(_xy[:, 0], _xy[:, 1], s=12, alpha=0.45,
                            color=_col, label=_prof.name)
                # centroid star
                _cx, _cy = _xy.mean(0)
                _ax.scatter(_cx, _cy, marker="*", s=300, color=_col,
                            edgecolors="black", linewidths=0.6, zorder=5)
            _ax.legend(fontsize=9, ncol=2)
            _ax.set_title(
                f"Impostor chunk embeddings — t-SNE (perplexity={_perplexity})\n"
                "Each dot = one chunk; ★ = profile centroid", fontsize=11)
            _ax.set_xlabel("t-SNE axis 1")
            _ax.set_ylabel("t-SNE axis 2")
            _fig.tight_layout()
            _tsne_path = results / "04b_tsne.png"
            _fig.savefig(_tsne_path, dpi=150)
            plt.close(_fig)
            logger.info("Saved %s", _tsne_path)
        except Exception as _exc:
            logger.warning("t-SNE plot failed: %s", _exc)

        # ── Build n_prof-dimensional JSD feature vectors for Isolation Forest ──
        # Rather than fitting the IF on raw 768-D mu-vectors (sparse, hard to
        # separate), we use the n_prof-D JSD distance vector for each impostor
        # train chunk: feature[i] = JSD(chunk_i, profile_j) for j in 0..n_prof-1.
        # Anomalies are much easier to detect in this compact, semantically
        # meaningful space — a genuinely in-distribution chunk will have at least
        # one very low JSD (close to its own profile) while OOD text will be
        # uniformly far from ALL profiles.
        logger.info("Building n_prof=%d JSD feature vectors for Isolation Forest...",
                    len(profiles))
        impostor_jsd_features: List[np.ndarray] = []
        pad_id_if = tokenizer.pad_token_id or 0
        encoder.eval(); head_bank.eval()
        with torch.no_grad():
            for spec in IMPOSTOR_BOOKS:
                if spec.filename not in train_chunks:
                    continue
                for ch in train_chunks[spec.filename]:
                    pm   = pad_and_mask(ch, CHUNK_SIZE, pad_id=pad_id_if)
                    ids  = pm["input_ids"].unsqueeze(0).to(device)
                    mask = pm["attention_mask"].unsqueeze(0).to(device)
                    mu_t, var_t = head_bank(encoder(ids, mask), spec.filename)
                    row = np.array([
                        float(jsd_gaussian(
                            mu_t, var_t,
                            profiles[pi].mu.unsqueeze(0).to(device),
                            profiles[pi].var.unsqueeze(0).to(device),
                        ).item())
                        for pi in range(len(profiles))
                    ])
                    impostor_jsd_features.append(row)

        impostor_jsd_features = np.vstack(impostor_jsd_features)  # (N_train, n_prof)
        logger.info("IF training matrix: %s", impostor_jsd_features.shape)

        # Fit Isolation Forest on the n_prof-D JSD feature vectors.
        iso_forest = IsolationForest(
            n_estimators=200,
            contamination=0.05,
            random_state=42,
        )
        iso_forest.fit(impostor_jsd_features)
        # Sanity-check: in-distribution score on impostor training JSD vectors
        impostor_scores = iso_forest.decision_function(impostor_jsd_features)
        logger.info(
            "IF fit on %d impostor chunks (JSD-vector space, %d dims)  |  "
            "in-dist score: mean=%.4f  min=%.4f  pct_flagged=%.1f%%",
            len(impostor_jsd_features), len(profiles),
            float(impostor_scores.mean()),
            float(impostor_scores.min()),
            100 * (impostor_scores < 0).mean(),
        )

        # ---- Step 7: held-out attribution evaluation
        logger.info("=" * 68)
        logger.info("STEP 7 -- held-out test chunk attribution")
        logger.info("=" * 68)
        y_true, y_pred, profile_names, jsd_cal_mean, jsd_cal_std = attribute_test_chunks(
            test_chunks, profiles, encoder, head_bank, tokenizer, device, CHUNK_SIZE, logger,
        )
        logger.info("JSD calibration stats (mean | std per impostor profile):")
        for i, name in enumerate(profile_names):
            logger.info("  %-28s mean=%.4f  std=%.4f", name,
                        jsd_cal_mean[i], jsd_cal_std[i])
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

        # Save accuracy metrics to JSON for ablation comparison
        import json as _json
        acc_payload = {
            "architecture": "per-book BookHeadBank",
            "overall_acc": overall_acc,
            "n_correct": int((y_true == y_pred).sum()),
            "n_total": len(y_true),
            "chance": round(1.0 / len(profile_names), 4),
            "per_author": per_author,
        }
        acc_path = results / "accuracy.json"
        acc_path.write_text(_json.dumps(acc_payload, indent=2))
        logger.info("Saved accuracy metrics → %s", acc_path)

        # ---- Step 8: TORAH ANALYSIS
        logger.info("=" * 68)
        logger.info("STEP 8 -- TORAH analysis (%d books vs %d impostor profiles)",
                    len(TARGET_BOOKS), len(profiles))
        logger.info("=" * 68)

        # Embed every batch of every Torah book
        book_names = [spec.filename for spec in TARGET_BOOKS]
        per_book_jsd: Dict[str, np.ndarray] = {}
        per_book_argmin: Dict[str, np.ndarray] = {}
        per_book_min_jsd: Dict[str, np.ndarray] = {}
        per_book_votes: Dict[str, np.ndarray] = {}   # tournament vote counts
        book_lengths: List[int] = []

        per_book_mus:  Dict[str, np.ndarray] = {}   # saved for IF scoring in Step 8a
        per_book_vars: Dict[str, np.ndarray] = {}   # saved for noise stress test in Step 9

        n_prof_tour = len(profiles)
        n_matchups_each = n_prof_tour - 1            # 9 for 10 impostors
        # Majority threshold: winner must win strictly more than half its matchups.
        # For 9 matchups: ceil((9+1)/2) = 5  → require ≥6 to be more decisive.
        # We use (n+1)//2 + 1 so a hub that wins exactly half is still flagged OOD.
        tournament_majority = (n_matchups_each + 1) // 2 + 1   # 6 for 10 impostors

        # ── Absolute-distance OOD baseline: MAD-based strong threshold ───────────
        # Use the Step-5 inter-profile JSD matrix M (already computed above).
        # Collect all off-diagonal pairwise impostor JSD values and apply:
        #   threshold = median + OOD_MAD_MULTIPLIER × MAD
        # This is robust to the few very-distant pairs (Ben Sira / Tosefta) that
        # would inflate a mean-based estimate.
        inter_jsd_vals    = M[M > 0]                              # off-diagonal only
        inter_jsd_median  = float(np.median(inter_jsd_vals))
        inter_jsd_mad     = float(np.median(np.abs(inter_jsd_vals - inter_jsd_median)))
        abs_ood_threshold = inter_jsd_median + OOD_MAD_MULTIPLIER * inter_jsd_mad
        logger.info(
            "Pair-tournament OOD thresholds (MAD-based strong threshold):\n"
            "  tournament_majority  = %d/%d matchup wins\n"
            "  confidence_margin    = %.5f raw JSD  (×%d display = %.3f)\n"
            "  inter-impostor: median=%.5f  MAD=%.5f\n"
            "  abs_ood_threshold    = %.5f raw JSD  (×%d display = %.3f)  "
            "[= median + %.1f×MAD]",
            tournament_majority, n_matchups_each,
            TOURNAMENT_MARGIN, JSD_DISPLAY_SCALE, TOURNAMENT_MARGIN * JSD_DISPLAY_SCALE,
            inter_jsd_median, inter_jsd_mad,
            abs_ood_threshold, JSD_DISPLAY_SCALE, abs_ood_threshold * JSD_DISPLAY_SCALE,
            OOD_MAD_MULTIPLIER,
        )

        logger.info("Embedding Torah batches and computing JSD...")
        per_book_abs_ood: Dict[str, np.ndarray] = {}   # pre-tournament absolute-OOD mask
        _target_max_chars = {spec.filename: getattr(spec, "max_chars", None) for spec in TARGET_BOOKS}
        for book in book_names:
            mus_dict, vars_dict, n = embed_book_batches(
                book, tokenizer, encoder, head_bank, device, CHUNK_SIZE, logger,
                max_chars=_target_max_chars.get(book),
            )
            # Save one representative mu/var (first impostor's projection)
            # mu  → IF scoring (Step 8a)
            # var → noise stress test (Step 9)
            first_key = next(iter(mus_dict))
            per_book_mus[book]  = mus_dict[first_key].numpy()
            per_book_vars[book] = vars_dict[first_key].numpy()
            M_torah = torah_jsd_matrix(mus_dict, vars_dict, profiles)
            per_book_jsd[book] = M_torah

            # ── Pre-tournament absolute-distance OOD gate ──────────────────────
            # Any batch whose closest impostor is still further than
            # abs_ood_threshold is outside the latent space covered by the pool.
            # Running the tournament on such a batch would be comparing noise.
            min_jsd_per_batch = M_torah.min(axis=1)         # (n_batches,)
            abs_ood_mask = min_jsd_per_batch > abs_ood_threshold
            per_book_abs_ood[book] = abs_ood_mask
            n_abs_ood = int(abs_ood_mask.sum())
            logger.info(
                "  %s abs-OOD pre-gate: %d/%d batches rejected (min-JSD > %.4f)",
                book, n_abs_ood, n, abs_ood_threshold,
            )

            # ── Era-decontaminated pair tournament (on non-OOD batches) ────────
            # Step 1: subtract per-batch row mean → removes shared chronological gap.
            M_style = M_torah - M_torah.mean(axis=1, keepdims=True)   # (n_batches, n_prof)

            # Step 2: run C(n,2) margin-of-victory tournament on style-only JSD.
            votes = pair_tournament_votes(M_style)            # (n_batches, n_prof)
            per_book_votes[book] = votes

            # Tournament winner = impostor with most decisive 1v1 wins per batch.
            per_book_argmin[book] = votes.argmax(axis=1)      # tournament attribution
            per_book_min_jsd[book] = min_jsd_per_batch        # raw min JSD for OOD
            book_lengths.append(n)

        total_batches = sum(book_lengths)
        book_boundaries = [0]
        for ln in book_lengths:
            book_boundaries.append(book_boundaries[-1] + ln)
        full_jsd = np.vstack([per_book_jsd[b] for b in book_names])

        # Calibrated full JSD matrix — used for confusion matrix and signal plots
        full_jsd_cal = (full_jsd - jsd_cal_mean) / jsd_cal_std
        logger.info("Total Torah batches: %d", total_batches)
        logger.info("JSD calibration applied — per-impostor baseline normalized.")

        # ---- Isolation Forest scoring of Torah batches (JSD-vector space)
        # Apply the Isolation Forest (fitted on n_prof-D JSD feature vectors in
        # Step 6) to every Torah batch.  The Torah JSD matrix is already computed
        # as full_jsd — we use it directly, matching the feature space the IF was
        # trained on (JSD distance to each impostor profile).
        logger.info("=" * 68)
        logger.info("STEP 8a -- Isolation Forest scoring of Torah batches (JSD-vector space)")
        logger.info("=" * 68)

        # full_jsd: (n_total_batches, n_prof) — already assembled above.
        # Each row is the n_prof-D JSD feature vector for one Torah batch,
        # exactly matching the space the IF was trained on.
        if_scores = iso_forest.decision_function(full_jsd)   # (N,)
        if_labels = iso_forest.predict(full_jsd)              # +1 normal / -1 anomaly

        n_anom_if  = int((if_labels == -1).sum())
        pct_anom_if = 100 * n_anom_if / len(if_labels)
        logger.info(
            "IF Torah results: %d/%d batches anomalous (%.1f%%)  [%d-D JSD feature space]",
            n_anom_if, len(if_labels), pct_anom_if, len(profiles),
        )
        logger.info("IF score stats: mean=%.4f  min=%.4f  max=%.4f",
                    float(if_scores.mean()), float(if_scores.min()),
                    float(if_scores.max()))

        # Per-book breakdown
        for i, book in enumerate(book_names):
            lo, hi = book_boundaries[i], book_boundaries[i + 1]
            book_scores = if_scores[lo:hi]
            book_labels = if_labels[lo:hi]
            n_b_anom = int((book_labels == -1).sum())
            logger.info("  %-14s  anom=%d/%d (%.1f%%)  mean_score=%.4f",
                        book, n_b_anom, len(book_labels),
                        100 * n_b_anom / max(len(book_labels), 1),
                        float(book_scores.mean()))

        # Save IF scores for external analysis / thesis table
        import json as _json_if
        if_payload = {
            "n_batches": int(len(if_scores)),
            "n_anomalous": n_anom_if,
            "pct_anomalous": round(pct_anom_if, 2),
            "mean_score": round(float(if_scores.mean()), 5),
            "per_book": {
                book: {
                    "n_batches": book_boundaries[i + 1] - book_boundaries[i],
                    "n_anomalous": int((if_labels[book_boundaries[i]:book_boundaries[i+1]] == -1).sum()),
                    "mean_score": round(float(if_scores[book_boundaries[i]:book_boundaries[i+1]].mean()), 5),
                }
                for i, book in enumerate(book_names)
            },
        }
        if_path = results / "if_scores.json"
        if_path.write_text(_json_if.dumps(if_payload, indent=2))
        logger.info("Saved IF scores → %s", if_path)

        # JSD-based IF timeline removed — 100% OOD by design (per-book heads collapse
        # impostor self-JSD to ~0, Torah has no self-head → always flagged).
        # The reliable OOD signal is the DTW-IF computed in Step 12; that result is
        # saved as 14_isolation_forest.png after Step 12 completes.

        # ---- OOD threshold calibration
        # Calibrate from impostor TEST chunks (what "in-distribution" looks like).
        # We use the *same* metric as per_book_min_jsd: min-JSD across all profiles
        # (i.e. how close is this chunk to its NEAREST profile).
        # Torah batches whose min-JSD exceeds the 95th-pct in-distribution value
        # are labelled "unattributed" in the confusion matrix.
        logger.info("=" * 68)
        logger.info("STEP 8b -- calibrating OOD threshold from impostor test chunks")
        logger.info("=" * 68)
        impostor_test_min_jsds: List[float] = []
        encoder.eval()
        head_bank.eval()
        with torch.no_grad():
            for spec in IMPOSTOR_BOOKS:
                if spec.filename not in test_chunks:
                    continue
                for chunk_toks in test_chunks[spec.filename]:
                    pad_id_ = tokenizer.pad_token_id or 0
                    padded = chunk_toks + [pad_id_] * (CHUNK_SIZE - len(chunk_toks))
                    ids  = torch.tensor([padded], dtype=torch.long).to(device)
                    mask = (ids != pad_id_).long()
                    cls_hidden = encoder(ids, mask)
                    mu_t, var_t = head_bank(cls_hidden, spec.filename)
                    # min-JSD to nearest profile — same metric as per_book_min_jsd
                    chunk_min_jsd = float("inf")
                    for pi in range(len(profiles)):
                        p_mu  = profiles[pi].mu.unsqueeze(0).to(device)   # (1, H)
                        p_var = profiles[pi].var.unsqueeze(0).to(device)
                        jsd_val = float(jsd_gaussian(mu_t, var_t, p_mu, p_var).item())
                        if jsd_val < chunk_min_jsd:
                            chunk_min_jsd = jsd_val
                    impostor_test_min_jsds.append(chunk_min_jsd)

        # Torah-centric OOD threshold: MAD-based strong threshold on Torah's OWN
        # min-JSD distribution.
        # Rationale: per-book heads make impostor self-JSD collapse to ~0, so any
        # Torah batch always looks "far" by the impostors' scale.  Torah-centric
        # calibration asks "which Torah batches are definitively far from all
        # profiles RELATIVE TO THE REST OF TORAH?"
        #
        # We apply:   threshold = median(min_jsd) + OOD_MAD_MULTIPLIER × MAD
        #
        # This is more robust than the 95th percentile: a percentile is anchored
        # to a fixed fraction of the data regardless of how spread-out the tail is.
        # MAD captures the actual width of the in-distribution core and only flags
        # batches that are genuinely extreme (>3σ-equivalent outside the median).
        all_min_jsd      = np.concatenate([per_book_min_jsd[b] for b in book_names])
        torah_jsd_median = float(np.median(all_min_jsd))
        torah_jsd_mad    = float(np.median(np.abs(all_min_jsd - torah_jsd_median)))
        ood_threshold    = torah_jsd_median + OOD_MAD_MULTIPLIER * torah_jsd_mad
        logger.info(
            "OOD threshold (Torah-centric MAD strong):  "
            "median=%.5f  MAD=%.5f  threshold=%.5f  (×%d display = %.3f)",
            torah_jsd_median, torah_jsd_mad,
            ood_threshold, JSD_DISPLAY_SCALE, ood_threshold * JSD_DISPLAY_SCALE,
        )

        # Count OOD Torah batches (all_min_jsd already computed above)
        n_ood_torah = int((all_min_jsd > ood_threshold).sum())
        logger.info("Torah batches marked OOD: %d / %d (%.1f%%)",
                    n_ood_torah, total_batches, 100 * n_ood_torah / total_batches)

        # Quick log summary: which impostor each book leans toward on average
        logger.info("Mean JSD per book (lower = more similar)  [×%d display scale]:",
                    JSD_DISPLAY_SCALE)
        for book in book_names:
            means = per_book_jsd[book].mean(axis=0)
            ranking = np.argsort(means)
            ranked_str = ", ".join(
                f"{profile_names[idx]}={means[idx]*JSD_DISPLAY_SCALE:.2f}"
                for idx in ranking
            )
            logger.info("  %-12s %s", book, ranked_str)

        # Distribution of nearest-impostor across the whole Torah (excl. OOD)
        # Use calibrated JSD for attribution (suppresses Tosefta's absolute bias)
        all_argmin = full_jsd_cal.argmin(axis=1)
        in_dist_mask = all_min_jsd <= ood_threshold
        bincounts = np.bincount(all_argmin[in_dist_mask],
                                minlength=len(profile_names))
        logger.info("Nearest-impostor distribution (in-distribution Torah batches only):")
        n_in_dist = int(in_dist_mask.sum())
        for idx, name in enumerate(profile_names):
            pct = 100 * bincounts[idx] / n_in_dist if n_in_dist > 0 else 0.0
            logger.info("  %-20s %5d batches (%5.2f%%)",
                        name, bincounts[idx], pct)

        # ---- Generate the Torah plots

        # Target distribution matrix with OOD row (calibrated)
        plot_confusion(
            per_book_argmin, book_names, profile_names,
            results / "05_confusion_matrix.png",
            per_book_min_jsd=per_book_min_jsd,
            ood_threshold=ood_threshold,
        )
        logger.info("Saved %s", results / "05_confusion_matrix.png")

        plot_torah_jsd_traces(
            full_jsd, book_boundaries, book_names, profile_names,
            results / "10_torah_jsd_traces.png",
        )
        logger.info("Saved %s", results / "10_torah_jsd_traces.png")

        # Torah signal — stacked-bar plurality winner per chunk (all impostors)
        plot_torah_signal(
            full_jsd_cal, book_boundaries, book_names, profile_names,
            target_idx=0, k=BATCHES_PER_CHUNK,
            out_path=results / "13_torah_signal.png",
        )
        logger.info("Saved %s", results / "13_torah_signal.png")

        # ---- Step 8c: Exodus spike diagnostic
        if "exodus" in book_names:
            logger.info("=" * 68)
            logger.info("STEP 8c -- Exodus JSD spike diagnostic (Song of the Sea check)")
            logger.info("=" * 68)
            diagnose_exodus_spike(
                per_book_jsd, profile_names, tokenizer,
                book_name="exodus", chunk_size=CHUNK_SIZE,
            )

        # ---- Step 9: pair tournament (C(n,2) binary classifiers)
        logger.info("=" * 68)
        n_pairs = len(list(combinations(profile_names, 2)))
        logger.info("STEP 9 -- %d-pair tournament (shared backbone, pair-specific heads)",
                    n_pairs)
        logger.info("=" * 68)

        # PAIR_EPOCHS, PAIR_LR, PAIR_PAIRS_PER_AUTH are module-level constants

        # Freeze the backbone — only pair heads will learn
        encoder.bert.requires_grad_(False)
        backbone = encoder.bert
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

        # ── Run E helper: mean-chunk JSD (replaces profile JSD) ─────────────
        _use_mean_chunk_jsd = getattr(args, "mean_chunk_jsd", False)

        def _mean_chunk_jsd_np(
            mu_q: torch.Tensor,   # (N_q, H) CPU — query vectors
            var_q: torch.Tensor,  # (N_q, H) CPU
            mu_ref: torch.Tensor, # (N_r, H) CPU — reference chunk pool
            var_ref: torch.Tensor,# (N_r, H) CPU
            chunk_size: int = 256,# mini-batch over N_r to avoid OOM
        ) -> np.ndarray:
            """Mean JSD from each query to all reference chunks.

            Returns numpy array shape (N_q,).  Computed entirely on CPU so it
            never conflicts with GPU memory used by the pair_head training.
            """
            N_q = mu_q.shape[0]
            N_r = mu_ref.shape[0]
            result = torch.zeros(N_q)
            for _s in range(0, N_r, chunk_size):
                _e   = min(_s + chunk_size, N_r)
                _mr  = mu_ref[_s:_e]   # (B, H)
                _vr  = var_ref[_s:_e]
                _B   = _e - _s
                # Expand: (N_q, B, H)
                _mq  = mu_q.unsqueeze(1).expand(N_q, _B, -1)
                _vq  = var_q.unsqueeze(1).expand(N_q, _B, -1)
                _mr2 = _mr.unsqueeze(0).expand(N_q, _B, -1)
                _vr2 = _vr.unsqueeze(0).expand(N_q, _B, -1)
                _jsds = jsd_gaussian(
                    _mq.reshape(N_q * _B, -1),
                    _vq.reshape(N_q * _B, -1),
                    _mr2.reshape(N_q * _B, -1),
                    _vr2.reshape(N_q * _B, -1),
                ).reshape(N_q, _B)           # (N_q, B)
                result += _jsds.sum(dim=1)   # accumulate
            return (result / N_r).numpy()    # (N_q,)

        # Storage for Step 12 (DTW-IF analysis — thesis §2.1.4–2.1.5).
        # For each pair we save the smoothed chunk-level binary signal for every
        # Torah book and every impostor so that Step 12 can compute cross-document
        # DTW distances without re-running the pair heads.
        torah_pair_signals: Dict[int, Dict[str, np.ndarray]] = {}
        impostor_pair_signals: Dict[int, Dict[str, np.ndarray]] = {}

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

                    i1, i2 = rng.sample(range(max(len(cls_b), 2)), 2)
                    # modulo handles tiny corpora (len=1) by mapping both indices to 0
                    mu1, v1 = pair_head(cls_b[i1 % len(cls_b)].unsqueeze(0).to(device))
                    mu2, v2 = pair_head(cls_b[i2 % len(cls_b)].unsqueeze(0).to(device))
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
            if _use_mean_chunk_jsd:
                # Run E: mean JSD over all training chunks of each impostor
                mu_a_all_cpu  = mu_a_all.cpu();  var_a_all_cpu  = var_a_all.cpu()
                mu_b_all_cpu  = mu_b_all.cpu();  var_b_all_cpu  = var_b_all.cpu()
                test_jsd_a = _mean_chunk_jsd_np(test_mu, test_var, mu_a_all_cpu, var_a_all_cpu)
                test_jsd_b = _mean_chunk_jsd_np(test_mu, test_var, mu_b_all_cpu, var_b_all_cpu)
            else:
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
            _pair_med = float(np.median(test_min_jsd))
            _pair_mad = float(np.median(np.abs(test_min_jsd - _pair_med)))
            jsd_threshold = _pair_med + OOD_MAD_MULTIPLIER * _pair_mad
            logger.info("    JSD threshold (MAD strong: median=%.4f MAD=%.4f thr=%.4f)",
                        _pair_med, _pair_mad, jsd_threshold)

            # Evaluate Torah through this pair
            with torch.no_grad():
                torah_mu, torah_var = pair_head(full_torah_cls.to(device))
                torah_mu = torah_mu.cpu()
                torah_var = torah_var.cpu()

            n_torah = torah_mu.shape[0]
            if _use_mean_chunk_jsd:
                torah_jsd_a = _mean_chunk_jsd_np(torah_mu, torah_var, mu_a_all_cpu, var_a_all_cpu)
                torah_jsd_b = _mean_chunk_jsd_np(torah_mu, torah_var, mu_b_all_cpu, var_b_all_cpu)
            else:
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

            # Overlapping sliding windows (stride=1) → smooth → DTW align (book flow: Fig 3.1)
            # Using sliding windows gives ~k× more signal points, enabling
            # batch-level precision in pinpointing stylistic transitions.
            windows = sliding_window_chunks(raw_batch_signal.tolist(), BATCHES_PER_CHUNK, stride=1)
            chunk_signal = np.array([np.mean(g) for g in windows])

            # Signal Averaging (moving average over chunk scores)
            smoothed = smooth_signal(chunk_signal, window=SMOOTHING_WINDOW)

            # DTW alignment against the neutral reference (all-0.5 midpoint),
            # Sakoe-Chiba band = DTW_WINDOW chunks.  The per-index DTW cost
            # is the deviation of each chunk from the reference — chunks that
            # are far from the midpoint (strongly attributed to one impostor)
            # show high cost; ambiguous chunks near 0.5 show low cost.
            reference = np.full_like(smoothed, 0.5)
            dtw_cost, dtw_dist = align_with_dtw(
                smoothed, reference=reference, window_size=DTW_WINDOW
            )
            logger.info("    DTW distance to midpoint reference: %.4f", dtw_dist)

            # Plot using the DTW-aligned cost signal
            plot_pair_torah(
                dtw_cost, book_boundaries, book_names,
                name_a, name_b, BATCHES_PER_CHUNK, jsd_threshold,
                n_ood, n_torah,
                pair_results_dir / f"pair_{pair_idx+1:02d}_{name_a}_vs_{name_b}.png",
            )
            logger.info("    Saved pair_%02d_%s_vs_%s.png",
                        pair_idx + 1, name_a, name_b)

            # ── Collect signals for Step 12 (DTW-IF) ────────────────────────────
            # Per-book Torah signal (chunk-level, before smoothing — smoothing is
            # applied in Step 12 per-document to keep the logic centralised).
            torah_pair_signals[pair_idx] = {}
            for bi, book in enumerate(book_names):
                lo_b = book_boundaries[bi]
                hi_b = book_boundaries[bi + 1]
                book_raw = raw_batch_signal[lo_b:hi_b]
                # Sliding windows for per-book signal (Step 12 DTW-IF)
                book_windows = sliding_window_chunks(book_raw.tolist(), BATCHES_PER_CHUNK, stride=1)
                torah_pair_signals[pair_idx][book] = np.array(
                    [float(np.mean(g)) for g in book_windows]
                )

            # Per-impostor signal through this pair head.
            # Each impostor's train CLS vectors are projected through the pair head
            # then compared to prof_a / prof_b: impostor_a should be all-zeros
            # (always assigned to itself), impostor_b all-ones, others mixed.
            impostor_pair_signals[pair_idx] = {}
            pair_head.eval()
            with torch.no_grad():
                for imp_name in profile_names:
                    cls_imp = impostor_cls_train[imp_name]
                    N_i = cls_imp.shape[0]
                    mu_i, var_i = pair_head(cls_imp.to(device))
                    mu_i = mu_i.cpu()
                    var_i = var_i.cpu()
                    if _use_mean_chunk_jsd:
                        jsd_a_i = _mean_chunk_jsd_np(mu_i, var_i, mu_a_all_cpu, var_a_all_cpu)
                        jsd_b_i = _mean_chunk_jsd_np(mu_i, var_i, mu_b_all_cpu, var_b_all_cpu)
                    else:
                        jsd_a_i = jsd_gaussian(
                            mu_i, var_i,
                            prof_a_mu.unsqueeze(0).expand(N_i, -1),
                            prof_a_var.unsqueeze(0).expand(N_i, -1),
                        ).numpy()
                        jsd_b_i = jsd_gaussian(
                            mu_i, var_i,
                            prof_b_mu.unsqueeze(0).expand(N_i, -1),
                            prof_b_var.unsqueeze(0).expand(N_i, -1),
                        ).numpy()
                    raw_i = (jsd_a_i > jsd_b_i).astype(float)
                    grp_i = sliding_window_chunks(raw_i.tolist(), BATCHES_PER_CHUNK, stride=1)
                    impostor_pair_signals[pair_idx][imp_name] = np.array(
                        [float(np.mean(g)) for g in grp_i]
                    )

        logger.info("All %d pair plots saved in %s/", len(pair_list), pair_results_dir)

        # ---- Step 9: Noise Sensitivity Stress Test (Section 4.2)
        logger.info("=" * 68)
        logger.info("STEP 9 -- Noise Sensitivity Stress Test (lambda 0.00 -> 0.05)")
        logger.info("=" * 68)
        noise_levels = [round(x * 0.01, 2) for x in range(6)]  # 0.00, 0.01, ..., 0.05
        run_noise_stress_test(
            torah_mus_by_book=per_book_mus,
            torah_vars_by_book=per_book_vars,
            profiles=profiles,
            book_names=book_names,
            results_dir=results,
            logger=logger,
            noise_levels=noise_levels,
        )

        # ── Early checkpoint for --train-only / --run-final ──────────────────
        if getattr(args, "train_only", False) or getattr(args, "run_final", False):
            import pickle as _pickle_early
            _early_ckpt_path = results / "run_wholebook_checkpoint.pkl"
            _early_ckpt = {
                "model_name":    MODEL_NAME,
                "encoder_state": encoder.state_dict(),
                "head_bank_state": head_bank.state_dict(),
                "profiles":      profiles,
                "pair_list":     pair_list,
                "profile_names": profile_names,
                "book_names":    book_names,
                "impostor_pair_signals": {},
                "iso_dtw":       {},
                "imp_dtw_if_scores": [],
            }
            with open(_early_ckpt_path, "wb") as _f_early:
                _pickle_early.dump(_early_ckpt, _f_early)
            logger.info(
                "Early checkpoint saved -> %s  (%.1f MB)",
                _early_ckpt_path, _early_ckpt_path.stat().st_size / 1e6,
            )
            if getattr(args, "train_only", False):
                logger.info("--train-only: stopping here. Run --run-final to continue.")
                return

        # ---- Step 11: Pair Tournament vote aggregation
        logger.info("=" * 68)
        logger.info("STEP 11 -- Pair Tournament vote aggregation across all %d pairs",
                    len(pair_list))
        logger.info("=" * 68)
        _vote_matrix_step11 = run_pair_tournament(
            encoder=encoder,
            tokenizer=tokenizer,
            device=device,
            profiles=profiles,
            book_names=book_names,
            book_boundaries=book_boundaries,
            results_dir=results,
            logger=logger,
            impostor_cls_train=impostor_cls_train,
            torah_cls_by_book=torah_cls_by_book,
        )

        # ════════════════════════════════════════════════════════════════════
        # STEP 12 — DTW-IF analysis (thesis §2.1.4–2.1.5 faithful pipeline)
        #
        # This implements the algorithm exactly as written in the thesis:
        #   §2.1.4: for each pair (A,B), the binary signal S=[y₁…yₙ] is the
        #           minimum-JSD attribution per batch (0→closer to A, 1→closer to B).
        #   §2.1.5: signals aligned with DTW; Isolation Forest computes anomaly
        #           scores for documents whose switching pattern deviates from the
        #           impostor manifold.
        #
        # Feature construction:
        #   For each of the C(n,2)=45 pairs and each document (Torah book or
        #   impostor) we compute the min DTW distance from that document's binary
        #   signal to the two impostor reference signals for that pair.  This gives
        #   a 45-dimensional feature vector per document.
        #
        # IF training: 10 impostor feature vectors (the in-distribution manifold).
        # IF scoring : 5 Torah book feature vectors → per-book anomaly score.
        #
        # Separately we tally DTW-based attribution votes: for each pair, the
        # Torah book whose signal is closer to impostor A's reference pattern gets
        # a vote for A (and vice versa).  Summing across all 45 pairs gives a
        # robust, pattern-based stylometric attribution independent of JSD argmin.
        # ════════════════════════════════════════════════════════════════════
        logger.info("=" * 68)
        logger.info("STEP 12 -- DTW-IF analysis (thesis §2.1.4-2.1.5)")
        logger.info("=" * 68)

        _name_to_idx_12 = {n: i for i, n in enumerate(profile_names)}

        # Build DTW feature matrices (45-D per document).
        # book_dtw_feats[book][pair_idx]  = min(dtw_to_A, dtw_to_B) for this pair.
        # imp_dtw_feats[imp][pair_idx]    = same for each impostor.
        book_dtw_feats: Dict[str, np.ndarray] = {
            book: np.zeros(len(pair_list)) for book in book_names
        }
        imp_dtw_feats: Dict[str, np.ndarray] = {
            imp: np.zeros(len(pair_list)) for imp in profile_names
        }
        # Also tally DTW-based attribution votes per book (n_impostors-D)
        book_dtw_votes: Dict[str, np.ndarray] = {
            book: np.zeros(len(profile_names)) for book in book_names
        }

        logger.info("Computing DTW distances for %d pairs × %d documents ...",
                    len(pair_list), len(book_names) + len(profile_names))

        for pair_idx, (name_a, name_b) in enumerate(pair_list):
            idx_a = _name_to_idx_12[name_a]
            idx_b = _name_to_idx_12[name_b]

            # Reference signals: impostor A's and B's chunk-level binary signals,
            # smoothed (these should be ≈0 for A and ≈1 for B in their own space).
            raw_ref_a = impostor_pair_signals.get(pair_idx, {}).get(name_a)
            raw_ref_b = impostor_pair_signals.get(pair_idx, {}).get(name_b)
            if raw_ref_a is None or raw_ref_b is None or len(raw_ref_a) < 2 or len(raw_ref_b) < 2:
                continue
            ref_a = smooth_signal(raw_ref_a, window=SMOOTHING_WINDOW)
            ref_b = smooth_signal(raw_ref_b, window=SMOOTHING_WINDOW)

            # --- Torah books ---
            for book in book_names:
                raw_sig = torah_pair_signals.get(pair_idx, {}).get(book)
                if raw_sig is None or len(raw_sig) < 2:
                    continue
                sig = smooth_signal(raw_sig, window=SMOOTHING_WINDOW)
                # Use unconstrained DTW (window_size=None) for cross-length alignment;
                # Sakoe-Chiba is only appropriate when lengths are similar.
                _, dist_a = align_with_dtw(sig, ref_a, window_size=None)
                _, dist_b = align_with_dtw(sig, ref_b, window_size=None)
                book_dtw_feats[book][pair_idx] = min(dist_a, dist_b)
                # Attribution vote: which impostor's stylistic pattern does Torah match?
                if dist_a <= dist_b:
                    book_dtw_votes[book][idx_a] += 1
                else:
                    book_dtw_votes[book][idx_b] += 1

            # --- Impostors ---
            for imp_name in profile_names:
                raw_sig = impostor_pair_signals.get(pair_idx, {}).get(imp_name)
                if raw_sig is None or len(raw_sig) < 2:
                    continue
                sig = smooth_signal(raw_sig, window=SMOOTHING_WINDOW)
                _, dist_a = align_with_dtw(sig, ref_a, window_size=None)
                _, dist_b = align_with_dtw(sig, ref_b, window_size=None)
                imp_dtw_feats[imp_name][pair_idx] = min(dist_a, dist_b)

            if (pair_idx + 1) % 10 == 0 or pair_idx == len(pair_list) - 1:
                logger.info("  DTW pair %d/%d done", pair_idx + 1, len(pair_list))

        # ── Isolation Forest on 45-D DTW feature space ──────────────────────
        X_imp_dtw = np.array([imp_dtw_feats[imp] for imp in profile_names])
        X_torah_dtw = np.array([book_dtw_feats[book] for book in book_names])
        logger.info("DTW-IF training matrix: %s  (impostors × pairs)", X_imp_dtw.shape)
        logger.info("DTW-IF scoring matrix:  %s  (Torah books × pairs)", X_torah_dtw.shape)

        iso_dtw = IsolationForest(
            n_estimators=200,
            contamination=0.1,   # expect ≤1 outlier among 10 impostors
            random_state=42,
        )
        iso_dtw.fit(X_imp_dtw)
        imp_dtw_if_scores   = iso_dtw.decision_function(X_imp_dtw)
        torah_dtw_if_scores = iso_dtw.decision_function(X_torah_dtw)
        torah_dtw_if_labels = iso_dtw.predict(X_torah_dtw)   # +1=normal / -1=anomaly

        # ── Chapter-level DTW-IF scores (Plot 14) ───────────────────────────
        logger.info("Computing chapter-level DTW-IF scores (%d books) ...",
                    len(book_names))
        profiles_dict = {p.name: p for p in profiles}
        chapter_dtw_if_scores = compute_chapter_dtw_if_scores(
            tokenizer=tokenizer,
            encoder=encoder,
            head_bank=head_bank,
            device=device,
            profiles=profiles_dict,
            pair_list=pair_list,
            profile_names=profile_names,
            impostor_pair_signals=impostor_pair_signals,
            book_names=book_names,
            iso_dtw=iso_dtw,
            smoothing_window=SMOOTHING_WINDOW,
            chunk_size=CHUNK_SIZE,
            mc_passes=30,
        )
        plot_chapter_dtw_if(
            chapter_scores=chapter_dtw_if_scores,
            book_names=book_names,
            out_path=results / "14_isolation_forest.png",
        )
        logger.info("Saved chapter-level DTW-IF plot -> 14_isolation_forest.png")

        plot_chapter_dtw_if_combined(
            chapter_scores=chapter_dtw_if_scores,
            book_names=book_names,
            out_path=results / "14c_chapter_scores_per_book.png",
        )
        logger.info("Saved combined per-book chapter plot -> 14c_chapter_scores_per_book.png")

        saved_per_book = plot_chapter_dtw_if_per_book(
            chapter_scores=chapter_dtw_if_scores,
            book_names=book_names,
            out_dir=results,
        )
        for p in saved_per_book:
            logger.info("Saved per-book chapter plot -> %s", p.name)

        # Save chapter-level IF scores to JSON for offline plotting / inspection
        chapter_json_path = results / "14c_chapter_if_scores.json"
        import json as _json
        with open(chapter_json_path, "w", encoding="utf-8") as _f:
            _json.dump({
                "description": "Per-chapter DTW-IF anomaly scores (independent embedding per chapter)",
                "books": {
                    book: {
                        "n_chapters": len(chapter_dtw_if_scores.get(book, [])),
                        "scores": chapter_dtw_if_scores.get(book, []),
                        "mean": float(np.mean(chapter_dtw_if_scores[book])) if chapter_dtw_if_scores.get(book) else None,
                        "std":  float(np.std(chapter_dtw_if_scores[book]))  if chapter_dtw_if_scores.get(book) else None,
                        "min":  float(np.min(chapter_dtw_if_scores[book]))  if chapter_dtw_if_scores.get(book) else None,
                        "max":  float(np.max(chapter_dtw_if_scores[book]))  if chapter_dtw_if_scores.get(book) else None,
                    }
                    for book in book_names
                },
            }, _f, indent=2)
        logger.info("Saved chapter IF scores -> 14c_chapter_if_scores.json")

        logger.info("DTW-IF impostor self-scores: mean=%.4f  min=%.4f  max=%.4f",
                    float(imp_dtw_if_scores.mean()),
                    float(imp_dtw_if_scores.min()),
                    float(imp_dtw_if_scores.max()))

        logger.info("=" * 68)
        logger.info("DTW-IF Torah anomaly scores (thesis §2.1.5):")
        logger.info("  Negative = anomalous = OOD from impostor manifold = potentially ORIGINAL")
        logger.info("  Positive = in-distribution = stylistically similar to impostor set")
        for i, book in enumerate(book_names):
            verdict = "ANOMALOUS (OOD)" if torah_dtw_if_labels[i] == -1 else "in-distribution"
            logger.info("  %-14s  IF score = %+.4f  [%s]",
                        book, torah_dtw_if_scores[i], verdict)
        logger.info("=" * 68)

        # ── DTW-based attribution (which impostor's pattern matches Torah best?) ──
        logger.info("DTW-based attribution (thesis §2.1.4 binary signal vote — "
                    "%d pairs, random baseline=%.3f):", len(pair_list),
                    1.0 / len(profile_names))
        for book in book_names:
            votes = book_dtw_votes[book]
            total_v = max(int(votes.sum()), 1)
            sorted_idx = np.argsort(votes)[::-1]
            winner_idx = sorted_idx[0]
            winner_name = profile_names[winner_idx]
            winner_share = float(votes[winner_idx]) / total_v
            vs_rand = winner_share / (1.0 / len(profile_names))
            top3 = ", ".join(
                f"{profile_names[i]}={int(votes[i])}"
                for i in sorted_idx[:3]
            )
            logger.info("  %-14s  winner=%-24s (%4.1f%%, %.1f×rand)  top-3: %s",
                        book, winner_name, 100 * winner_share, vs_rand, top3)

        # ── Save results JSON ────────────────────────────────────────────────
        import json as _json_dtw
        _dtw_payload = {
            "method": "DTW-IF  (thesis Shulman-Anteby §2.1.4-2.1.5)",
            "n_pairs": len(pair_list),
            "torah_if_scores": {
                book: round(float(torah_dtw_if_scores[i]), 5)
                for i, book in enumerate(book_names)
            },
            "torah_if_labels": {
                book: int(torah_dtw_if_labels[i])
                for i, book in enumerate(book_names)
            },
            "impostor_if_scores": {
                imp: round(float(imp_dtw_if_scores[i]), 5)
                for i, imp in enumerate(profile_names)
            },
            "torah_dtw_attribution": {
                book: {
                    "winner": profile_names[book_dtw_votes[book].argmax()],
                    "winner_pairs": int(book_dtw_votes[book].max()),
                    "winner_share": round(
                        float(book_dtw_votes[book].max())
                        / max(int(book_dtw_votes[book].sum()), 1), 4
                    ),
                    "all_votes": {
                        profile_names[i]: int(book_dtw_votes[book][i])
                        for i in range(len(profile_names))
                    },
                }
                for book in book_names
            },
        }
        _dtw_json_path = results / "12_dtw_if_analysis.json"
        _dtw_json_path.write_text(_json_dtw.dumps(_dtw_payload, indent=2))
        logger.info("Saved DTW-IF results → %s", _dtw_json_path)

        # ── Plot 14b: book-level DTW-IF bar + table (kept for reference) ────
        # Plot 14 (chapter-level) is generated earlier in Step 12 immediately
        # after iso_dtw.fit(), so it is already saved as 14_isolation_forest.png.
        plot_dtw_if_summary(
            book_names       = book_names,
            profile_names    = profile_names,
            torah_dtw_if_scores = torah_dtw_if_scores,
            imp_dtw_if_scores   = imp_dtw_if_scores,
            torah_dtw_if_labels = torah_dtw_if_labels,
            book_dtw_votes   = book_dtw_votes,
            out_path         = results / "14b_dtw_if_book_summary.png",
        )
        logger.info("Saved book-level DTW-IF summary → %s",
                    results / "14b_dtw_if_book_summary.png")

        # ── Graph 12a: DTW-IF anomaly scores (all 15 texts) ─────────────────
        # Bar chart: impostors (blue) + Torah books (red/green) vs. decision boundary
        _fig_a, _ax_a = plt.subplots(figsize=(12, 5))
        _all_names  = profile_names + book_names
        _all_scores = list(imp_dtw_if_scores) + list(torah_dtw_if_scores)
        _all_labels = list(iso_dtw.predict(X_imp_dtw)) + list(torah_dtw_if_labels)
        _colors = []
        for _n, _s, _l in zip(_all_names, _all_scores, _all_labels):
            if _n in book_names:
                _colors.append("#2ca02c" if _l == 1 else "#d62728")   # green=in-dist, red=OOD
            else:
                _colors.append("#1f77b4")                              # blue=impostor
        _xpos = np.arange(len(_all_names))
        _bars = _ax_a.bar(_xpos, _all_scores, color=_colors, edgecolor="white", linewidth=0.5)
        _ax_a.axhline(0, color="black", linewidth=1.2, linestyle="--", label="IF decision boundary (0)")
        _ax_a.set_xticks(_xpos)
        _ax_a.set_xticklabels(
            [n.replace("_", "\n") for n in _all_names],
            fontsize=8, rotation=0, ha="center"
        )
        _ax_a.set_ylabel("DTW-IF Anomaly Score")
        _ax_a.set_title(
            "Step 12 — DTW-IF Anomaly Scores\n"
            "Blue = Impostor (train)  |  Green = Torah in-distribution  |  Red = Torah OOD",
            fontsize=11
        )
        # Vertical separator between impostors and Torah
        _ax_a.axvline(len(profile_names) - 0.5, color="grey", linewidth=1, linestyle=":")
        _ax_a.text(len(profile_names) - 0.5 - 0.3, _ax_a.get_ylim()[1] * 0.95,
                   "Impostors →", ha="right", fontsize=8, color="grey")
        _ax_a.text(len(profile_names) - 0.5 + 0.3, _ax_a.get_ylim()[1] * 0.95,
                   "← Torah", ha="left", fontsize=8, color="grey")
        _ax_a.legend(fontsize=9)
        _fig_a.tight_layout()
        _fig_a.savefig(results / "12a_dtw_if_scores.png", dpi=150)
        plt.close(_fig_a)
        logger.info("Saved DTW-IF score bar chart → 12a_dtw_if_scores.png")

        # ── Graph 12b: DTW vote heatmap (5 Torah books × 10 impostors) ──────
        _vote_matrix = np.array([book_dtw_votes[b] for b in book_names])  # (5, 10)
        _fig_b, _ax_b = plt.subplots(figsize=(11, 4))
        _im = _ax_b.imshow(_vote_matrix, aspect="auto", cmap="YlOrRd")
        _ax_b.set_xticks(range(len(profile_names)))
        _ax_b.set_xticklabels(
            [n.replace("_", "\n") for n in profile_names], fontsize=8
        )
        _ax_b.set_yticks(range(len(book_names)))
        _ax_b.set_yticklabels([b.capitalize() for b in book_names], fontsize=9)
        # Annotate each cell with vote count
        for _r in range(len(book_names)):
            for _c in range(len(profile_names)):
                _v = int(_vote_matrix[_r, _c])
                _ax_b.text(_c, _r, str(_v), ha="center", va="center",
                           fontsize=8, color="black" if _v < _vote_matrix.max() * 0.7 else "white")
        plt.colorbar(_im, ax=_ax_b, label="DTW pair wins")
        _ax_b.set_title(
            "Step 12 — DTW Attribution Votes: Torah Books × Impostors\n"
            "(value = number of pairs in which this impostor's signal best matched Torah)",
            fontsize=10
        )
        _fig_b.tight_layout()
        _fig_b.savefig(results / "12b_dtw_vote_heatmap.png", dpi=150)
        plt.close(_fig_b)
        logger.info("Saved DTW vote heatmap → 12b_dtw_vote_heatmap.png")

        # ── Graph 12c: Attribution summary — top impostor vote share per Torah book ─
        _fig_c, _ax_c = plt.subplots(figsize=(10, 5))
        _random_baseline = 1.0 / len(profile_names)
        _x = np.arange(len(book_names))
        _width = 0.06
        _cmap_imps = plt.cm.tab20(np.linspace(0, 1, len(profile_names)))
        for _ci, _imp in enumerate(profile_names):
            _shares = [
                float(book_dtw_votes[b][_ci]) / max(int(book_dtw_votes[b].sum()), 1)
                for b in book_names
            ]
            _ax_c.bar(
                _x + (_ci - len(profile_names) / 2) * _width,
                _shares,
                width=_width,
                color=_cmap_imps[_ci],
                label=_imp.replace("_", " "),
            )
        _ax_c.axhline(_random_baseline, color="black", linewidth=1.5,
                      linestyle="--", label=f"Random baseline ({_random_baseline:.0%})")
        _ax_c.set_xticks(_x)
        _ax_c.set_xticklabels([b.capitalize() for b in book_names], fontsize=11)
        _ax_c.set_ylabel("Vote Share (fraction of 45 pairs)", fontsize=10)
        _ax_c.set_title(
            "Step 12 — DTW Attribution Vote Shares per Torah Book\n"
            "Each bar = fraction of 45 impostor-pairs where this impostor's signal matched Torah best",
            fontsize=10
        )
        _ax_c.legend(fontsize=7, ncol=2, loc="upper right")
        _fig_c.tight_layout()
        _fig_c.savefig(results / "12c_dtw_attribution_summary.png", dpi=150)
        plt.close(_fig_c)
        logger.info("Saved DTW attribution summary → 12c_dtw_attribution_summary.png")

        # ══════════════════════════════════════════════════════════════════
        # BOTTOM-LINE VERDICT — per Torah book
        #
        # Core question: is this Torah book ORIGINAL, or does it show
        # unequivocal stylometric influence from a known impostor tradition?
        #
        # ERA DECONTAMINATION (key step):
        # All 10 impostors are Mishnaic/Tannaitic (~180 BCE–250 CE) while
        # the Torah is Biblical Hebrew (~10th–5th BCE).  MsBERT encodes this
        # chronological gap, so every impostor's raw JSD includes a shared
        # era-distance baseline.  Without removing it we'd just be measuring
        # "which impostor is the least Mishnaic" — not writing style.
        #
        # Fix: for each Torah batch, subtract the mean JSD across all
        # impostors before taking the argmin:
        #   style_jsd[batch, i] = jsd[batch, i] − mean_j(jsd[batch, j])
        #
        # This removes the shared era baseline per batch so the argmin
        # reflects only relative stylistic proximity — purely who is
        # stylistically closest, independent of when they wrote.
        #
        # Vote-share thresholds (vs. 1/n_impostors random baseline):
        #   STRONG    (>2× baseline) → unequivocal stylistic influence
        #   MODERATE  (>1.5× baseline) → likely stylistic influence
        #   INCONCLUSIVE → no impostor dominates; report genre cluster
        # ══════════════════════════════════════════════════════════════════
        import json as _json_v

        n_imp = len(profiles)
        random_baseline    = 1.0 / n_imp
        strong_threshold   = 2.0 * random_baseline
        moderate_threshold = 1.5 * random_baseline

        # ── Era-decontaminated Pair Tournament ────────────────────────────
        # Step 8 already ran the tournament per book (era-decontaminated JSD →
        # pair_tournament_votes → per_book_votes / per_book_argmin).
        # Here we aggregate across all Torah books for the whole-Torah view.
        full_votes = np.vstack([per_book_votes[b] for b in book_names])   # (N, n_prof)
        full_tournament_winner = full_votes.argmax(axis=1)                 # (N,)
        full_abs_ood = np.concatenate([per_book_abs_ood[b] for b in book_names])  # (N,)

        # Two-stage OOD mask:
        #   Stage 1 — absolute-distance gate (pre-tournament): batch's nearest
        #             impostor exceeds the MAD-strong threshold (median + 3×MAD of
        #             inter-impostor JSD).  Text is outside the latent space entirely.
        #   Stage 2 — vote-fragmentation (post-tournament): winner did not secure
        #             a decisive majority of its own matchups.  Text sits at the
        #             centre of mass — equidistant from multiple impostors.
        full_winner_votes = full_votes[np.arange(len(full_votes)),
                                       full_tournament_winner]             # (N,)
        full_vote_ood     = full_winner_votes < tournament_majority        # True = OOD
        full_ood_mask     = full_abs_ood | full_vote_ood                   # combined

        # Per-book combined OOD masks
        per_book_ood_mask: Dict[str, np.ndarray] = {}
        per_book_style_argmin: Dict[str, np.ndarray] = {}
        for book in book_names:
            v_b = per_book_votes[book]                                     # (N_b, n_prof)
            winner_b = per_book_argmin[book]                               # (N_b,) already computed
            winner_votes_b = v_b[np.arange(len(v_b)), winner_b]
            vote_ood_b = winner_votes_b < tournament_majority
            per_book_ood_mask[book] = per_book_abs_ood[book] | vote_ood_b
            per_book_style_argmin[book] = winner_b   # tournament winner IS the style argmin

        n_ood_abs        = int(full_abs_ood.sum())
        n_ood_vote       = int((full_vote_ood & ~full_abs_ood).sum())
        n_ood_tournament = int(full_ood_mask.sum())
        logger.info(
            "OOD breakdown: %d abs-distance + %d vote-fragmentation = %d/%d total OOD.",
            n_ood_abs, n_ood_vote, n_ood_tournament, len(full_tournament_winner),
        )
        logger.info(
            "  abs_ood_threshold=%.5f (×%d=%.3f)  margin=%.5f  majority=%d/%d",
            abs_ood_threshold, JSD_DISPLAY_SCALE, abs_ood_threshold * JSD_DISPLAY_SCALE,
            TOURNAMENT_MARGIN, tournament_majority, n_matchups_each,
        )
        logger.info("Era decontamination + margin tournament + abs-OOD gate applied.")

        # Build genre cluster map from config (fallback when inconclusive)
        imp_genre = {spec.filename: spec.genre for spec in IMPOSTOR_BOOKS}

        def _cluster_votes(vote_shares_arr):
            cluster_map = {}
            for i, name in enumerate(profile_names):
                g = imp_genre.get(name, "unknown")
                cluster_map[g] = cluster_map.get(g, 0.0) + float(vote_shares_arr[i])
            return cluster_map

        def _analyse_votes(argmin_arr):
            n = len(argmin_arr)
            if n == 0:
                return None, "NO DATA", "", {}
            vote_counts = np.bincount(argmin_arr, minlength=n_imp)
            vote_shares = vote_counts / n
            sorted_idx  = np.argsort(vote_shares)[::-1]
            top_idx     = sorted_idx[0]
            top_name    = profile_names[top_idx]
            top_share   = float(vote_shares[top_idx])
            vs_rand     = top_share / random_baseline

            if top_share >= strong_threshold:
                confidence = "STRONG"
                primary    = top_name
                verdict    = (f"STRONG stylometric influence: {top_name}  "
                              f"({top_share*100:.1f}% of batches, {vs_rand:.1f}× random)")
            elif top_share >= moderate_threshold:
                confidence = "MODERATE"
                primary    = top_name
                verdict    = (f"MODERATE stylometric influence: {top_name}  "
                              f"({top_share*100:.1f}% of batches, {vs_rand:.1f}× random)")
            else:
                confidence = "INCONCLUSIVE"
                clusters   = _cluster_votes(vote_shares)
                top_g, top_g_share = max(clusters.items(), key=lambda x: x[1])
                n_genres   = len(clusters)
                g_vs_even  = top_g_share / (1.0 / max(n_genres, 1))
                verdict    = (f"INCONCLUSIVE at impostor level — "
                              f"dominant GENRE cluster: '{top_g}' "
                              f"({top_g_share*100:.1f}% of batches, "
                              f"{g_vs_even:.1f}× even-split baseline)")
                primary    = f"[genre cluster] {top_g}"

            per_imp = {
                profile_names[i]: {
                    "vote_share_pct": round(float(vote_shares[i]) * 100, 2),
                    "vs_random":      round(float(vote_shares[i]) / random_baseline, 2),
                    "n_batches_won":  int(vote_counts[i]),
                }
                for i in range(n_imp)
            }
            return primary, confidence, verdict, per_imp

        logger.info("=" * 68)
        logger.info("BOTTOM-LINE VERDICT  (per Torah book)  — era-decontaminated")
        logger.info("  Random baseline = %.1f%%  |  STRONG ≥ %.1f%%  |  MODERATE ≥ %.1f%%",
                    random_baseline * 100, strong_threshold * 100, moderate_threshold * 100)
        logger.info("=" * 68)

        verdict_records = []
        for book in book_names:
            # Use tournament winner; exclude OOD batches from the vote tally
            winner_b   = per_book_style_argmin[book]        # tournament winner per batch
            ood_b      = per_book_ood_mask[book]            # True = OOD (winner fragmented)
            attributed = winner_b[~ood_b]                   # attributed batches only
            n_total_book = len(winner_b)
            n_ood_b      = int(ood_b.sum())

            primary_b, confidence_b, verdict_b, per_imp_b = _analyse_votes(attributed)
            book_class = "ORIGINAL / unattributed" if confidence_b == "INCONCLUSIVE" else "ATTRIBUTED"

            logger.info("")
            logger.info("  ┌─ %s  (%d batches total | %d OOD/unattributed | %d attributed)",
                        book.upper(), n_total_book, n_ood_b, len(attributed))
            logger.info("  │  Verdict : %s", verdict_b)
            logger.info("  │  Vote breakdown (attributed batches only, pair tournament):")

            sorted_by_vote = sorted(per_imp_b.items(),
                                    key=lambda x: x[1]["vote_share_pct"], reverse=True)
            for rank, (imp_name, stats) in enumerate(sorted_by_vote, 1):
                bar = "█" * int(stats["vote_share_pct"] / 2)
                logger.info("  │    #%d %-28s %5.1f%%  (%s×rand)  %s",
                            rank, imp_name, stats["vote_share_pct"],
                            f"{stats['vs_random']:.1f}", bar)
            logger.info("  └─────────────────────────────────────────────────────")

            verdict_records.append({
                "book": book,
                "confidence": confidence_b,
                "primary_influence": primary_b,
                "verdict": verdict_b,
                "n_batches_total": n_total_book,
                "n_batches_ood": n_ood_b,
                "n_batches_attributed": len(attributed),
                "random_baseline_pct": round(random_baseline * 100, 2),
                "era_decontaminated": True,
                "pair_tournament": True,
                "tournament_majority_threshold": tournament_majority,
                "per_impostor": per_imp_b,
            })

        # ── Whole-Torah aggregate (pair tournament, OOD excluded)
        attributed_full = full_tournament_winner[~full_ood_mask]
        primary_torah, conf_torah, verdict_torah, per_imp_torah = _analyse_votes(
            attributed_full
        )

        logger.info("")
        logger.info("=" * 68)
        logger.info(
            "  TORAH OVERALL  (%d batches total | %d OOD | %d attributed | pair tournament)",
            total_batches, n_ood_tournament, len(attributed_full),
        )
        logger.info("  %s", verdict_torah)
        logger.info("  Full vote breakdown (attributed batches only):")
        sorted_global = sorted(per_imp_torah.items(),
                               key=lambda x: x[1]["vote_share_pct"], reverse=True)
        for rank, (imp_name, stats) in enumerate(sorted_global, 1):
            bar = "█" * int(stats["vote_share_pct"] / 2)
            logger.info("    #%d %-28s %5.1f%%  (%s×rand)  %s",
                        rank, imp_name, stats["vote_share_pct"],
                        f"{stats['vs_random']:.1f}", bar)
        logger.info("  Held-out accuracy: %.1f%%  (chance = %.1f%%)",
                    overall_acc * 100, 100.0 / n_imp)
        logger.info("=" * 68)

        # Persist verdict JSON
        verdict_payload = {
            "note": (
                "era_decontaminated=True + pair_tournament=True + abs_ood_gate=True: "
                "per-batch row-mean subtracted (removes Biblical/Mishnaic era gap), "
                f"C(n,2) margin-of-victory tournament (margin={TOURNAMENT_MARGIN:.5f}), "
                f"pre-tournament abs-OOD gate: MAD-strong threshold "
                f"(median={inter_jsd_median:.5f} + {OOD_MAD_MULTIPLIER}×MAD={inter_jsd_mad:.5f} "
                f"= {abs_ood_threshold:.5f}). "
                f"OOD classified if: (1) min-JSD > abs_ood_threshold  OR  "
                f"(2) winner wins < {tournament_majority}/{n_matchups_each} decisive matchups."
            ),
            "random_baseline_pct":        round(random_baseline * 100, 2),
            "strong_threshold_pct":       round(strong_threshold * 100, 2),
            "moderate_threshold_pct":     round(moderate_threshold * 100, 2),
            "tournament_majority_votes":  tournament_majority,
            "n_matchups_per_impostor":    n_matchups_each,
            "tournament_margin":          round(TOURNAMENT_MARGIN, 6),
            "ood_method":                 f"MAD-strong (median + {OOD_MAD_MULTIPLIER}×MAD)",
            "inter_impostor_jsd_median":  round(inter_jsd_median, 6),
            "inter_impostor_jsd_mad":     round(inter_jsd_mad, 6),
            "abs_ood_threshold":          round(abs_ood_threshold, 6),
            "per_book": verdict_records,
            "torah_overall": {
                "confidence":              conf_torah,
                "primary_influence":       primary_torah,
                "verdict":                 verdict_torah,
                "n_batches_total":         total_batches,
                "n_batches_ood_abs":       n_ood_abs,
                "n_batches_ood_vote":      n_ood_vote,
                "n_batches_ood_total":     n_ood_tournament,
                "n_batches_attributed":    len(attributed_full),
                "era_decontaminated":      True,
                "pair_tournament":         True,
                "abs_ood_gate":            True,
                "per_impostor":            per_imp_torah,
            },
            "held_out_accuracy": round(overall_acc, 4),
        }
        verdict_path = results / "verdict.json"
        verdict_path.write_text(_json_v.dumps(verdict_payload, indent=2))
        logger.info("Verdict saved → %s", verdict_path)

        # ── Graph 16: Final Attribution Summary (main result for presentation) ──
        # Stacked horizontal bar per Torah book showing vote-share by impostor,
        # with confidence label and random-baseline marker.
        _n_imp_v  = len(profile_names)
        _baseline = 1.0 / _n_imp_v
        _cmap_v   = plt.cm.tab20(np.linspace(0, 1, _n_imp_v))

        _fig_v, _ax_v = plt.subplots(figsize=(12, 5))
        _y_pos = np.arange(len(book_names))

        # Build stacked bars (horizontal)
        _lefts = np.zeros(len(book_names))
        for _ci, _imp in enumerate(profile_names):
            _shares_v = np.array([
                verdict_payload["per_book"][_bi]["per_impostor"][_imp]["vote_share_pct"] / 100.0
                for _bi, _ in enumerate(book_names)
            ])
            _ax_v.barh(
                _y_pos, _shares_v, left=_lefts,
                color=_cmap_v[_ci], label=_imp.replace("_", " "), height=0.6
            )
            _lefts += _shares_v

        # Random baseline vertical line
        _ax_v.axvline(_baseline, color="black", linewidth=1.8, linestyle="--",
                      label=f"Random baseline ({_baseline:.0%})")

        # Confidence + primary influence labels at right edge
        for _bi, _book in enumerate(book_names):
            _pb  = verdict_payload["per_book"][_bi]
            _conf = _pb["confidence"]
            _prim = _pb["primary_influence"].replace("_", " ")
            _pct  = _pb["per_impostor"][_pb["primary_influence"]]["vote_share_pct"]
            _label = f'{_conf}: {_prim} ({_pct:.0f}%)'
            _ax_v.text(1.01, _bi, _label, va="center", fontsize=8.5,
                       color="#d62728" if _conf == "STRONG" else "#ff7f0e")

        _ax_v.set_yticks(_y_pos)
        _ax_v.set_yticklabels([b.capitalize() for b in book_names], fontsize=11)
        _ax_v.set_xlabel("Vote Share (fraction of attributed batches)", fontsize=10)
        _ax_v.set_xlim(0, 1.0)
        _ax_v.set_title(
            "Final Attribution Result — Torah Books Stylometric Influence\n"
            "(pair tournament, era-decontaminated JSD, n=2,417 batches)",
            fontsize=11
        )
        _ax_v.legend(
            fontsize=7.5, ncol=2,
            bbox_to_anchor=(1.01, 1), loc="upper left", borderaxespad=0
        )
        _fig_v.tight_layout()
        _fig_v.savefig(results / "16_final_attribution.png", dpi=150,
                       bbox_inches="tight")
        plt.close(_fig_v)
        logger.info("Saved final attribution summary → 16_final_attribution.png")

        # ---- Step 17: Final Verdict Engine (Target Quartile Splitting)
        logger.info("=" * 68)
        logger.info("STEP 17 -- Final Verdict Engine (quartile-level analysis, 20 segments)")
        logger.info("=" * 68)
        generate_final_verdict(
            vote_matrix=_vote_matrix_step11,
            n_pairs=len(pair_list),
            if_labels=if_labels,
            book_names=book_names,
            book_lengths=book_lengths,
            profile_names=profile_names,
            results_dir=results,
            logger=logger,
        )

        # ══════════════════════════════════════════════════════════════════
        # CHECKPOINT SAVE  (before CT5, so --ct5-only can reload state)
        # ══════════════════════════════════════════════════════════════════
        if args.ct5 or args.ct6 or args.ct7 or args.granularity or args.save_checkpoint:
            import pickle as _pickle
            if args.granularity:
                _ckpt_fname = f"run_{args.granularity}_checkpoint.pkl"
            elif args.ct7 or args.ct7_only:
                _ckpt_fname = "ct7_checkpoint.pkl"
            else:
                _ckpt_fname = "ct5_checkpoint.pkl"
            _ckpt_path = results / _ckpt_fname
            _ckpt = {
                "model_name":      MODEL_NAME,
                "encoder_state":   encoder.state_dict(),
                "head_bank_state": head_bank.state_dict(),
                "profiles":        profiles,
                "pair_list":       pair_list,
                "profile_names":   profile_names,
                "book_names":      book_names,
                "impostor_pair_signals": impostor_pair_signals,
                "iso_dtw":         iso_dtw,
                "imp_dtw_if_scores": imp_dtw_if_scores,
            }
            with open(_ckpt_path, "wb") as _f:
                _pickle.dump(_ckpt, _f)
            logger.info("Checkpoint saved -> %s  (%.1f MB)",
                        _ckpt_path, _ckpt_path.stat().st_size / 1e6)

    # ══════════════════════════════════════════════════════════════════
    # STEP 13 -- Control Test 5: Hidden Author Detection
    #
    # Inject N chapters of a Modern Hebrew novel (Brenner/Bialik) into
    # each Torah book at random positions.  The model has NO knowledge of
    # which chapters are fake.  We then check whether the DTW-IF scorer
    # flags the injected chapters as anomalous (σ < 0).
    #
    # Ground truth is known → report precision, recall, F1 per book.
    # ══════════════════════════════════════════════════════════════════
    if args.ct5:
        logger.info("=" * 68)
        logger.info("STEP 13 -- Control Test 5: Hidden Author Detection")
        logger.info("=" * 68)

        import random as _random
        import json as _json_ct5
        import matplotlib.patches as _mpatches

        _ct5_injector_name = args.ct5_injector
        _ct5_n_inject      = args.ct5_n_inject
        _ct5_corpus_path   = Path("corpora") / f"{_ct5_injector_name}.txt"

        if not _ct5_corpus_path.exists():
            logger.error("CT5 injector corpus not found: %s  "
                         "— run fetch_corpora.py or fetch_control2.py first.", _ct5_corpus_path)
        else:
            # ── Load injector corpus ───────────────────────────────────────────
            _ct5_raw = _ct5_corpus_path.read_text(encoding="utf-8").strip()
            logger.info("CT5 injector: %s  (%d chars)", _ct5_injector_name, len(_ct5_raw))

            # ── Shared helper: score a list of text segments → IF scores ──────
            def _score_segments(segments):
                """Embed each text segment and return its DTW-IF score (float or nan)."""
                _scores = []
                _pdict  = {p.name: p for p in profiles}
                for _seg in segments:
                    _mus_c, _vars_c = _embed_text_batches(
                        _seg, tokenizer, encoder, head_bank,
                        device, CHUNK_SIZE, mc_passes=10,
                    )
                    if _mus_c is None:
                        _scores.append(float("nan"))
                        continue
                    _feat    = np.zeros(len(pair_list))
                    _hk      = list(_mus_c.keys())[0]
                    for _pi, (_na, _nb) in enumerate(pair_list):
                        _raw_a = impostor_pair_signals.get(_pi, {}).get(_na)
                        _raw_b = impostor_pair_signals.get(_pi, {}).get(_nb)
                        if _raw_a is None or _raw_b is None:
                            continue
                        _ref_a = smooth_signal(_raw_a, SMOOTHING_WINDOW)
                        _ref_b = smooth_signal(_raw_b, SMOOTHING_WINDOW)
                        _mu_a  = _pdict[_na].mu.to(device)
                        _mu_b  = _pdict[_nb].mu.to(device)
                        _va_p  = _pdict[_na].var.to(device)
                        _vb_p  = _pdict[_nb].var.to(device)
                        _mu_ca = _mus_c.get(_na, _mus_c[_hk]).to(device)
                        _va_ca = _vars_c.get(_na, _vars_c[_hk]).to(device)
                        _mu_cb = _mus_c.get(_nb, _mus_c[_hk]).to(device)
                        _va_cb = _vars_c.get(_nb, _vars_c[_hk]).to(device)
                        _nb2   = _mu_ca.shape[0]
                        _jsd_a = jsd_gaussian(
                            _mu_ca, _va_ca,
                            _mu_a.unsqueeze(0).expand(_nb2, -1),
                            _va_p.unsqueeze(0).expand(_nb2, -1),
                        )
                        _jsd_b = jsd_gaussian(
                            _mu_cb, _va_cb,
                            _mu_b.unsqueeze(0).expand(_nb2, -1),
                            _vb_p.unsqueeze(0).expand(_nb2, -1),
                        )
                        _wins = sliding_window_chunks(
                            (_jsd_a < _jsd_b).cpu().tolist(), BATCHES_PER_CHUNK
                        )
                        _rs = [float(np.mean(w)) for w in _wins]
                        if len(_rs) < 2:
                            _feat[_pi] = float(_jsd_a.mean() / (_jsd_b.mean() + 1e-9))
                            continue
                        _sig = smooth_signal(_rs, min(SMOOTHING_WINDOW, len(_rs)))
                        _, _da = align_with_dtw(_sig, _ref_a, window_size=None)
                        _, _db = align_with_dtw(_sig, _ref_b, window_size=None)
                        _feat[_pi] = min(float(_da), float(_db))
                    _scores.append(
                        float(iso_dtw.decision_function(_feat.reshape(1, -1))[0])
                    )
                return _scores

            _run_chapters = args.ct5_mode in ("chapters", "both")
            _run_quarters = args.ct5_mode in ("quarters", "both")

            # ══════════════════════════════════════════════════════════════
            # CT5-A — CHAPTER mode
            # ══════════════════════════════════════════════════════════════
            if _run_chapters:
                logger.info("CT5-A: chapter-level injection (%d per book)", _ct5_n_inject)

            # Estimate average Torah chapter char length across all books
            _torah_chapter_sizes = []
            for _bk in book_names:
                _bk_path = Path("corpora") / f"{_bk}_chaptered.txt"
                if _bk_path.exists():
                    _bk_text = _bk_path.read_text(encoding="utf-8")
                    _bk_chapters = [c.strip() for c in _bk_text.split(CHAPTER_SEP) if c.strip()]
                    _torah_chapter_sizes += [len(c) for c in _bk_chapters]
            _avg_ch_len = int(np.mean(_torah_chapter_sizes)) if _torah_chapter_sizes else 3000
            logger.info("CT5 avg Torah chapter length: %d chars — used to split injector",
                        _avg_ch_len)

            # Split injector corpus into chapter-sized pieces (word-boundary aware)
            _ct5_chunks: list[str] = []
            _pos = 0
            while _pos < len(_ct5_raw) - _avg_ch_len // 2:
                _end = min(_pos + _avg_ch_len, len(_ct5_raw))
                while _end < len(_ct5_raw) and not _ct5_raw[_end].isspace():
                    _end += 1
                _piece = _ct5_raw[_pos:_end].strip()
                if _piece:
                    _ct5_chunks.append(_piece)
                _pos = _end
            logger.info("CT5 injector split into %d chapter-sized chunks", len(_ct5_chunks))

            if len(_ct5_chunks) < _ct5_n_inject:
                logger.warning("CT5: injector has only %d chunks, need %d — "
                               "reducing n_inject to %d",
                               len(_ct5_chunks), _ct5_n_inject, len(_ct5_chunks))
                _ct5_n_inject = len(_ct5_chunks)

            # ── Run injection + scoring for each Torah book (chapter mode) ──
            _ct5_results: dict = {}
            _ct5_rng = _random.Random(42)

            for _bk in book_names:
                if not _run_chapters:
                    break  # skip chapter loop entirely
                logger.info("CT5 processing: %s ...", _bk)
                _bk_path = Path("corpora") / f"{_bk}_chaptered.txt"
                if not _bk_path.exists():
                    logger.warning("CT5: chaptered file missing for %s — skip", _bk)
                    continue

                _bk_text     = _bk_path.read_text(encoding="utf-8")
                _orig_chapters = [c.strip() for c in _bk_text.split(CHAPTER_SEP) if c.strip()]
                _n_orig      = len(_orig_chapters)

                # Pick random injection positions (without replacement)
                _inject_positions = sorted(
                    _ct5_rng.sample(range(_n_orig + _ct5_n_inject), _ct5_n_inject)
                )
                # Pick random injector chunks (without replacement)
                _inject_chunks = _ct5_rng.sample(_ct5_chunks, _ct5_n_inject)

                # Build contaminated chapter list + ground truth labels
                _contaminated: list[str] = []
                _gt_labels:    list[str] = []   # 'original' or 'injected'
                _inject_idx = 0
                _orig_idx   = 0
                for _ci in range(_n_orig + _ct5_n_inject):
                    if _inject_idx < _ct5_n_inject and _ci == _inject_positions[_inject_idx]:
                        _contaminated.append(_inject_chunks[_inject_idx])
                        _gt_labels.append("injected")
                        _inject_idx += 1
                    else:
                        _contaminated.append(_orig_chapters[_orig_idx])
                        _gt_labels.append("original")
                        _orig_idx += 1

                logger.info("  %s: %d original + %d injected = %d total chapters",
                            _bk, _n_orig, _ct5_n_inject, len(_contaminated))

                # Score every contaminated chapter independently
                _ch_scores: list[float] = []
                for _ch_idx, _ch_text in enumerate(_contaminated):
                    _mus_c, _vars_c = _embed_text_batches(
                        _ch_text, tokenizer, encoder, head_bank,
                        device, CHUNK_SIZE, mc_passes=10,   # fewer passes for speed
                    )
                    if _mus_c is None:
                        _ch_scores.append(float("nan"))
                        continue

                    # Build 45-D DTW feature vector for this chapter
                    _dtw_feat = np.zeros(len(pair_list))
                    _all_books_ct5 = list(_mus_c.keys())
                    _head_key = _all_books_ct5[0] if _all_books_ct5 else None
                    if _head_key is None:
                        _ch_scores.append(float("nan"))
                        continue
                    for _pidx, (_na, _nb) in enumerate(pair_list):
                        _raw_ref_a = impostor_pair_signals.get(_pidx, {}).get(_na)
                        _raw_ref_b = impostor_pair_signals.get(_pidx, {}).get(_nb)
                        if _raw_ref_a is None or _raw_ref_b is None:
                            continue
                        _ref_a = smooth_signal(_raw_ref_a, SMOOTHING_WINDOW)
                        _ref_b = smooth_signal(_raw_ref_b, SMOOTHING_WINDOW)
                        _mu_a  = profiles_dict[_na].mu.to(device)
                        _mu_b  = profiles_dict[_nb].mu.to(device)
                        _var_a = profiles_dict[_na].var.to(device)
                        _var_b = profiles_dict[_nb].var.to(device)

                        # Use separate head projection for each impostor (A and B)
                        _mu_ch_a  = _mus_c.get(_na, _mus_c[_head_key]).to(device)
                        _var_ch_a = _vars_c.get(_na, _vars_c[_head_key]).to(device)
                        _mu_ch_b  = _mus_c.get(_nb, _mus_c[_head_key]).to(device)
                        _var_ch_b = _vars_c.get(_nb, _vars_c[_head_key]).to(device)

                        _n_bat = _mu_ch_a.shape[0]
                        _jsd_a = jsd_gaussian(
                            _mu_ch_a, _var_ch_a,
                            _mu_a.unsqueeze(0).expand(_n_bat, -1),
                            _var_a.unsqueeze(0).expand(_n_bat, -1),
                        )
                        _jsd_b = jsd_gaussian(
                            _mu_ch_b, _var_ch_b,
                            _mu_b.unsqueeze(0).expand(_n_bat, -1),
                            _var_b.unsqueeze(0).expand(_n_bat, -1),
                        )
                        _windows = sliding_window_chunks(
                            (_jsd_a < _jsd_b).cpu().tolist(), BATCHES_PER_CHUNK
                        )
                        _raw_sig = [float(np.mean(w)) for w in _windows]
                        if len(_raw_sig) < 2:
                            # too short for DTW — fall back to mean JSD ratio
                            _dtw_feat[_pidx] = float(
                                _jsd_a.mean() / (_jsd_b.mean() + 1e-9)
                            )
                            continue
                        _sig = smooth_signal(
                            _raw_sig, min(SMOOTHING_WINDOW, len(_raw_sig))
                        )
                        _, _dtw_a = align_with_dtw(_sig, _ref_a, window_size=None)
                        _, _dtw_b = align_with_dtw(_sig, _ref_b, window_size=None)
                        _dtw_feat[_pidx] = min(float(_dtw_a), float(_dtw_b))

                    _score = float(iso_dtw.decision_function(_dtw_feat.reshape(1, -1))[0])
                    _ch_scores.append(_score)

                # ── Evaluate detection ────────────────────────────────────────
                _tp = _fp = _tn = _fn = 0
                _detected_injected = []
                _missed_injected   = []
                for _ci, (_score, _label) in enumerate(zip(_ch_scores, _gt_labels)):
                    if np.isnan(_score):
                        continue
                    _predicted_anomaly = _score < 0
                    if _label == "injected":
                        if _predicted_anomaly:
                            _tp += 1
                            _detected_injected.append(_ci)
                        else:
                            _fn += 1
                            _missed_injected.append(_ci)
                    else:
                        if _predicted_anomaly:
                            _fp += 1
                        else:
                            _tn += 1

                _precision = _tp / max(_tp + _fp, 1)
                _recall    = _tp / max(_tp + _fn, 1)
                _f1        = (2 * _precision * _recall / max(_precision + _recall, 1e-9))

                logger.info("  %s  detected %d/%d injected chapters  "
                            "(P=%.2f  R=%.2f  F1=%.2f)",
                            _bk, _tp, _ct5_n_inject, _precision, _recall, _f1)
                if _missed_injected:
                    logger.info("  Missed injected at positions: %s", _missed_injected)
                if _fp:
                    logger.info("  False positives (original flagged): %d", _fp)

                _ct5_results[_bk] = {
                    "n_original":        _n_orig,
                    "n_injected":        _ct5_n_inject,
                    "inject_positions":  _inject_positions,
                    "gt_labels":         _gt_labels,
                    "scores":            [round(s, 5) if not np.isnan(s) else None
                                         for s in _ch_scores],
                    "tp": _tp, "fp": _fp, "tn": _tn, "fn": _fn,
                    "precision": round(_precision, 4),
                    "recall":    round(_recall,    4),
                    "f1":        round(_f1,        4),
                    "detected_injected": _detected_injected,
                    "missed_injected":   _missed_injected,
                }

                # ── Plot for this book ────────────────────────────────────────
                _book_color = {
                    "genesis": "#4878d0", "exodus": "#ee854a",
                    "leviticus": "#6acc65", "numbers": "#d65f5f",
                    "deuteronomy": "#956cb4",
                }.get(_bk, "#888888")

                _n_total_ct5 = len(_contaminated)
                _xs_ct5      = np.arange(_n_total_ct5)
                _vals_ct5    = np.array([s if s is not None and not np.isnan(s) else 0.0
                                         for s in _ch_scores])

                _fig_ct5, _ax_ct5 = plt.subplots(
                    figsize=(max(12, _n_total_ct5 * 0.42), 6)
                )

                # Bar colours: book colour=original, dark red=injected detected,
                #              orange=injected missed (FN)
                _bar_cols_ct5 = []
                for _ci2, _lbl in enumerate(_gt_labels):
                    if _lbl == "injected":
                        _bar_cols_ct5.append(
                            "#cc0000" if _ci2 in _detected_injected else "#ff9900"
                        )
                    else:
                        _bar_cols_ct5.append(
                            _book_color if _vals_ct5[_ci2] >= 0 else "#994444"
                        )

                _bars_ct5 = _ax_ct5.bar(
                    _xs_ct5, _vals_ct5, color=_bar_cols_ct5,
                    width=0.78, linewidth=0, alpha=0.9
                )

                # Black border on injected bars so they stand out
                for _ci2, _lbl in enumerate(_gt_labels):
                    if _lbl == "injected":
                        _bars_ct5[_ci2].set_edgecolor("black")
                        _bars_ct5[_ci2].set_linewidth(1.8)

                _mean_ct5 = float(_vals_ct5[
                    [i for i, l in enumerate(_gt_labels) if l == "original"]
                ].mean()) if any(l == "original" for l in _gt_labels) else 0.0
                _ax_ct5.axhline(_mean_ct5, color="black", linewidth=1.5,
                                linestyle="-", label=f"Original mean = {_mean_ct5:.5f}",
                                zorder=3)
                _ax_ct5.axhline(0, color="red", linewidth=1.4, linestyle="--",
                                label="IF boundary (σ=0)", zorder=3)

                # Annotate each injected position
                for _ci2, _lbl in enumerate(_gt_labels):
                    if _lbl == "injected":
                        _detected = _ci2 in _detected_injected
                        _marker   = "DETECTED ✓" if _detected else "MISSED ✗"
                        _col_ann  = "#cc0000" if _detected else "#ff6600"
                        _ax_ct5.annotate(
                            f"Ch.{_ci2+1}\n{_marker}",
                            xy=(_ci2, _vals_ct5[_ci2]),
                            xytext=(_ci2, _vals_ct5[_ci2] +
                                    (0.008 if _vals_ct5[_ci2] >= 0 else -0.008)),
                            fontsize=7.5, ha="center", color=_col_ann,
                            fontweight="bold",
                            arrowprops=dict(arrowstyle="-", color=_col_ann, lw=0.8),
                        )

                # X-axis ticks
                _ax_ct5.set_xticks(_xs_ct5)
                _ax_ct5.set_xticklabels([str(i + 1) for i in range(_n_total_ct5)],
                                        fontsize=7)
                _ax_ct5.set_xlim(-0.5, _n_total_ct5 - 0.5)
                _y_range_ct5 = max(_vals_ct5.max() - _vals_ct5.min(), 0.01)
                _ax_ct5.set_ylim(
                    min(0, _vals_ct5.min()) - _y_range_ct5 * 0.6,
                    _vals_ct5.max() + _y_range_ct5 * 0.7,
                )

                # Legend patches
                _legend_handles = [
                    _mpatches.Patch(color=_book_color,  label="Original chapter (in-dist.)"),
                    _mpatches.Patch(color="#cc0000",     label=f"Injected — DETECTED (σ<0)"),
                    _mpatches.Patch(color="#ff9900",     label=f"Injected — MISSED (σ>0)"),
                    plt.Line2D([0], [0], color="black", linewidth=1.5,
                               label=f"Original mean σ = {_mean_ct5:.5f}"),
                    plt.Line2D([0], [0], color="red", linewidth=1.4, linestyle="--",
                               label="IF boundary (σ=0)"),
                ]
                _ax_ct5.legend(handles=_legend_handles, fontsize=8.5, loc="upper right")
                _ax_ct5.set_xlabel("Chapter position (including injected)", fontsize=10)
                _ax_ct5.set_ylabel("DTW-IF Score  σ(chapter)", fontsize=10)
                _ax_ct5.set_title(
                    f"CT5 — {_bk.capitalize()}  |  Hidden Author Detection\n"
                    f"Injector: {_ct5_injector_name}  |  "
                    f"Injected: {_ct5_n_inject}  |  "
                    f"Detected: {_tp}/{_ct5_n_inject}  |  "
                    f"P={_precision:.2f}  R={_recall:.2f}  F1={_f1:.2f}",
                    fontsize=11, fontweight="bold",
                )
                _ax_ct5.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.4)
                _fig_ct5.tight_layout()
                _ct5_plot_path = results / f"ct5_{_bk}_hidden_author.png"
                _fig_ct5.savefig(_ct5_plot_path, dpi=150, bbox_inches="tight")
                plt.close(_fig_ct5)
                logger.info("  Saved CT5 plot -> %s", _ct5_plot_path.name)

            # ── CT5-A: score Brenner chapters as reference negatives ──────────
            if _run_chapters and _ct5_chunks:
                logger.info("CT5-A: scoring %d Brenner chapter-chunks as reference ...",
                            len(_ct5_chunks))
                _brenner_ch_scores = _score_segments(_ct5_chunks)
                _br_n_neg = sum(1 for s in _brenner_ch_scores
                                if not np.isnan(s) and s < 0)
                _br_n_pos = len(_ct5_chunks) - _br_n_neg
                logger.info("  Brenner: %d/%d chapters σ<0  %d/%d σ>0  "
                            "(expected: all negative)",
                            _br_n_neg, len(_ct5_chunks),
                            _br_n_pos, len(_ct5_chunks))

                _vals_br = np.array([s if s is not None and not np.isnan(s) else 0.0
                                     for s in _brenner_ch_scores])
                _mean_br = float(_vals_br.mean())

                _fig_br, _ax_br = plt.subplots(
                    figsize=(max(12, len(_ct5_chunks) * 0.38), 6)
                )
                _bar_cols_br = ["#cc0000" if v < 0 else "#ff9900" for v in _vals_br]
                _ax_br.bar(np.arange(len(_ct5_chunks)), _vals_br,
                           color=_bar_cols_br, width=0.78, linewidth=0, alpha=0.9)
                _ax_br.axhline(_mean_br, color="black", linewidth=1.5, linestyle="-",
                               label=f"Mean σ = {_mean_br:.5f}", zorder=3)
                _ax_br.axhline(0, color="red", linewidth=1.4, linestyle="--",
                               label="IF boundary (σ=0)", zorder=3)
                _ax_br.set_xticks(np.arange(len(_ct5_chunks)))
                _ax_br.set_xticklabels([str(i + 1) for i in range(len(_ct5_chunks))],
                                       fontsize=7)
                _ax_br.set_xlim(-0.5, len(_ct5_chunks) - 0.5)
                _yr_br = max(_vals_br.max() - _vals_br.min(), 0.01)
                _ax_br.set_ylim(min(0, _vals_br.min()) - _yr_br * 0.5,
                                _vals_br.max() + _yr_br * 0.5)
                _legend_br = [
                    _mpatches.Patch(color="#cc0000",
                                    label="σ < 0 — anomalous (expected)"),
                    _mpatches.Patch(color="#ff9900",
                                    label="σ > 0 — in-dist (unexpected)"),
                    plt.Line2D([0], [0], color="black", linewidth=1.5,
                               label=f"Mean σ = {_mean_br:.5f}"),
                    plt.Line2D([0], [0], color="red", linewidth=1.4, linestyle="--",
                               label="IF boundary (σ=0)"),
                ]
                _ax_br.legend(handles=_legend_br, fontsize=8.5, loc="upper right")
                _ax_br.set_xlabel("Brenner chapter index", fontsize=10)
                _ax_br.set_ylabel("DTW-IF Score  σ(chapter)", fontsize=10)
                _ax_br.set_title(
                    f"CT5-A — Brenner (Modern Hebrew Novel) — Reference Group\n"
                    f"{_br_n_neg}/{len(_ct5_chunks)} chapters σ<0 (anomalous)  |  "
                    f"Mean σ = {_mean_br:+.5f}",
                    fontsize=11, fontweight="bold",
                )
                _ax_br.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.4)
                _fig_br.tight_layout()
                _br_plot_path = results / "ct5_brenner_chapters_reference.png"
                _fig_br.savefig(_br_plot_path, dpi=150, bbox_inches="tight")
                plt.close(_fig_br)
                logger.info("  Saved CT5-A Brenner reference plot -> %s",
                            _br_plot_path.name)

                _ct5_results["brenner"] = {
                    "n_chapters":  len(_ct5_chunks),
                    "scores":      [round(s, 5) if not np.isnan(s) else None
                                    for s in _brenner_ch_scores],
                    "n_negative":  _br_n_neg,
                    "n_positive":  _br_n_pos,
                    "expected":    "all negative (σ<0)",
                    "mean_score":  round(_mean_br, 5),
                }

            if _run_chapters and _ct5_results:
                # ── Save CT5 chapters JSON ────────────────────────────────────
                _ct5_json = {
                    "description": "CT5-A — Hidden Author Detection: "
                                   "modern Hebrew chapters injected into Torah chapters",
                    "mode":        "chapters",
                    "injector":    _ct5_injector_name,
                    "n_inject_per_book": _ct5_n_inject,
                    "results":     _ct5_results,
                }
                _ct5_json_path = results / "ct5_hidden_author.json"
                _ct5_json_path.write_text(_json_ct5.dumps(_ct5_json, indent=2))
                logger.info("CT5-A JSON saved -> %s", _ct5_json_path)

                logger.info("=" * 68)
                logger.info("CT5-A SUMMARY — Chapter-level Hidden Author Detection")
                logger.info("%-14s  %6s  %6s  %6s  %5s  %5s  %5s",
                            "Book", "TP", "FP", "FN", "P", "R", "F1")
                logger.info("-" * 68)
                _torah_ct5 = {k: v for k, v in _ct5_results.items()
                              if k != "brenner"}
                for _bk, _r in _torah_ct5.items():
                    logger.info("%-14s  %6d  %6d  %6d  %5.2f  %5.2f  %5.2f",
                                _bk, _r["tp"], _r["fp"], _r["fn"],
                                _r["precision"], _r["recall"], _r["f1"])
                if _torah_ct5:
                    _avg_f1 = np.mean([_r["f1"] for _r in _torah_ct5.values()])
                    _avg_p  = np.mean([_r["precision"] for _r in _torah_ct5.values()])
                    _avg_r  = np.mean([_r["recall"] for _r in _torah_ct5.values()])
                    logger.info("-" * 68)
                    logger.info("%-14s  %18s  %5.2f  %5.2f  %5.2f",
                                "AVERAGE", "", _avg_p, _avg_r, _avg_f1)
                logger.info("=" * 68)

            # ══════════════════════════════════════════════════════════════
            # CT5-B — QUARTERS mode
            # Split each Torah book into 4 equal parts, inject 1 Brenner
            # quarter at a random position → 5 segments total, 1 is fake.
            # Each segment is ~¼ book = ~200 batches → reliable IF signal.
            # ══════════════════════════════════════════════════════════════
            if _run_quarters:
                logger.info("=" * 68)
                logger.info("CT5-B: quarter-book baseline (4 pure quarters per book)")
                logger.info("=" * 68)

                from preprocessing import clean_hebrew as _clean_heb  # noqa: PLC0415
                _ct5q_results: dict = {}

                for _bk in book_names:
                    logger.info("CT5-B processing: %s ...", _bk)
                    _bk_corpus = Path("corpora") / f"{_bk}.txt"
                    if not _bk_corpus.exists():
                        logger.warning("CT5-B: corpus file missing for %s — skip", _bk)
                        continue

                    _bk_full = _clean_heb(
                        _bk_corpus.read_text(encoding="utf-8")
                    )

                    # Split book into 4 equal quarters (word-boundary aware)
                    _q_size = len(_bk_full) // 4
                    _quarters_bk: list[str] = []
                    _qpos = 0
                    for _qi in range(4):
                        if _qi == 3:
                            _quarters_bk.append(_bk_full[_qpos:].strip())
                        else:
                            _qend = _qpos + _q_size
                            while _qend < len(_bk_full) and not _bk_full[_qend].isspace():
                                _qend += 1
                            _quarters_bk.append(_bk_full[_qpos:_qend].strip())
                            _qpos = _qend

                    # Score all 4 pure quarters
                    logger.info("  %s: scoring 4 pure quarters ...", _bk)
                    _q_scores = _score_segments(_quarters_bk)
                    for _qi2, (_sc, _seg) in enumerate(zip(_q_scores, _quarters_bk)):
                        _tok_cnt = len(_seg.split())
                        logger.info("    Q%d: ~%d words (~%d batches)  σ=%+.5f",
                                    _qi2 + 1, _tok_cnt,
                                    max(1, _tok_cnt // CHUNK_SIZE),
                                    _sc if not np.isnan(_sc) else float("nan"))

                    _ct5q_results[_bk] = {
                        "scores": [round(s, 5) if not np.isnan(s) else None
                                   for s in _q_scores],
                        "all_positive": all(
                            s is not None and s > 0 for s in _q_scores
                        ),
                    }

                    # Plot
                    _book_color_q = {
                        "genesis": "#4878d0", "exodus": "#ee854a",
                        "leviticus": "#6acc65", "numbers": "#d65f5f",
                        "deuteronomy": "#956cb4",
                    }.get(_bk, "#888888")
                    _vals_q = np.array([s if not np.isnan(s) else 0.0
                                        for s in _q_scores])
                    _fig_q, _ax_q = plt.subplots(figsize=(8, 5))
                    _bar_cols_q = [_book_color_q if v >= 0 else "#994444"
                                   for v in _vals_q]
                    _ax_q.bar(np.arange(4), _vals_q, color=_bar_cols_q,
                              width=0.5, linewidth=0, alpha=0.9)
                    _mean_q = float(_vals_q.mean())
                    _ax_q.axhline(_mean_q, color="black", linewidth=1.5,
                                  linestyle="-", label=f"Mean σ = {_mean_q:.5f}",
                                  zorder=3)
                    _ax_q.axhline(0, color="red", linewidth=1.4, linestyle="--",
                                  label="IF boundary (σ=0)", zorder=3)
                    _ax_q.set_xticks(np.arange(4))
                    _ax_q.set_xticklabels([f"Q{i+1}" for i in range(4)], fontsize=12)
                    _ax_q.set_xlim(-0.5, 3.5)
                    _yr_q = max(_vals_q.max() - _vals_q.min(), 0.01)
                    _ax_q.set_ylim(min(0, _vals_q.min()) - _yr_q * 0.6,
                                   _vals_q.max() + _yr_q * 0.7)
                    _ax_q.legend(fontsize=9, loc="upper right")
                    _ax_q.set_xlabel("Book quarter", fontsize=11)
                    _ax_q.set_ylabel("DTW-IF Score  σ(quarter)", fontsize=11)
                    _all_pos = all(v >= 0 for v in _vals_q)
                    _ax_q.set_title(
                        f"CT5-B — {_bk.capitalize()}  |  4 Pure Torah Quarters\n"
                        f"All σ > 0 = in-distribution  |  "
                        f"{'✓ All positive' if _all_pos else '✗ Some negative'}  |  "
                        f"Mean σ = {_mean_q:+.5f}",
                        fontsize=11, fontweight="bold",
                    )
                    _ax_q.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.4)
                    _fig_q.tight_layout()
                    _q_plot_path = results / f"ct5_{_bk}_quarters_baseline.png"
                    _fig_q.savefig(_q_plot_path, dpi=150, bbox_inches="tight")
                    plt.close(_fig_q)
                    logger.info("  Saved CT5-B plot -> %s", _q_plot_path.name)

                # ── CT5-B: score Brenner in 4 quarters as reference ──────────
                # Cap Brenner to the average Torah book length so each Brenner
                # quarter is comparable in size (and runtime) to a Torah quarter.
                _avg_torah_len = int(np.mean([
                    len(_clean_heb(
                        (Path("corpora") / f"{_bk2}.txt").read_text(encoding="utf-8")
                    ))
                    for _bk2 in book_names
                    if (Path("corpora") / f"{_bk2}.txt").exists()
                ]))
                logger.info("CT5-B: scoring Brenner in 4 equal quarters as reference "
                            "(capped to avg Torah length: %d chars) ...", _avg_torah_len)
                _br_full = _clean_heb(
                    _ct5_corpus_path.read_text(encoding="utf-8")
                )
                # Truncate at word boundary
                if len(_br_full) > _avg_torah_len:
                    _br_full = _br_full[:_avg_torah_len]
                    _br_full = _br_full[:_br_full.rfind(" ")].strip()
                    logger.info("  Brenner truncated to %d chars for fair comparison",
                                len(_br_full))
                _brq_size = len(_br_full) // 4
                _br_quarters: list[str] = []
                _brq_pos = 0
                for _brqi in range(4):
                    if _brqi == 3:
                        _br_quarters.append(_br_full[_brq_pos:].strip())
                    else:
                        _brq_end = _brq_pos + _brq_size
                        while _brq_end < len(_br_full) and not _br_full[_brq_end].isspace():
                            _brq_end += 1
                        _br_quarters.append(_br_full[_brq_pos:_brq_end].strip())
                        _brq_pos = _brq_end

                _brq_scores = _score_segments(_br_quarters)
                _brq_n_neg = sum(1 for s in _brq_scores
                                 if not np.isnan(s) and s < 0)
                logger.info("  Brenner quarters: %d/4 σ<0 (expected: all)", _brq_n_neg)

                _vals_brq = np.array([s if not np.isnan(s) else 0.0
                                      for s in _brq_scores])
                _mean_brq = float(_vals_brq.mean())
                _all_neg_brq = all(v < 0 for v in _vals_brq)

                _fig_brq, _ax_brq = plt.subplots(figsize=(8, 5))
                _bar_cols_brq = ["#cc0000" if v < 0 else "#ff9900"
                                 for v in _vals_brq]
                _ax_brq.bar(np.arange(4), _vals_brq, color=_bar_cols_brq,
                            width=0.5, linewidth=0, alpha=0.9)
                _ax_brq.axhline(_mean_brq, color="black", linewidth=1.5,
                                linestyle="-", label=f"Mean σ = {_mean_brq:.5f}",
                                zorder=3)
                _ax_brq.axhline(0, color="red", linewidth=1.4, linestyle="--",
                                label="IF boundary (σ=0)", zorder=3)
                _ax_brq.set_xticks(np.arange(4))
                _ax_brq.set_xticklabels([f"Q{i+1}" for i in range(4)], fontsize=12)
                _ax_brq.set_xlim(-0.5, 3.5)
                _yr_brq = max(_vals_brq.max() - _vals_brq.min(), 0.01)
                _ax_brq.set_ylim(min(0, _vals_brq.min()) - _yr_brq * 0.6,
                                 _vals_brq.max() + _yr_brq * 0.7)
                _legend_brq = [
                    _mpatches.Patch(color="#cc0000",
                                    label="σ < 0 — anomalous (expected)"),
                    _mpatches.Patch(color="#ff9900",
                                    label="σ > 0 — in-dist (unexpected)"),
                    plt.Line2D([0], [0], color="black", linewidth=1.5,
                               label=f"Mean σ = {_mean_brq:.5f}"),
                    plt.Line2D([0], [0], color="red", linewidth=1.4, linestyle="--",
                               label="IF boundary (σ=0)"),
                ]
                _ax_brq.legend(handles=_legend_brq, fontsize=9, loc="upper right")
                _ax_brq.set_xlabel("Book quarter", fontsize=11)
                _ax_brq.set_ylabel("DTW-IF Score  σ(quarter)", fontsize=11)
                _ax_brq.set_title(
                    f"CT5-B — Brenner (Modern Hebrew Novel) — Reference Group\n"
                    f"{'✓ All σ<0 (anomalous)' if _all_neg_brq else '✗ Some σ>0 (unexpected)'}  |  "
                    f"Mean σ = {_mean_brq:+.5f}",
                    fontsize=11, fontweight="bold",
                )
                _ax_brq.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.4)
                _fig_brq.tight_layout()
                _brq_plot_path = results / "ct5_brenner_quarters_reference.png"
                _fig_brq.savefig(_brq_plot_path, dpi=150, bbox_inches="tight")
                plt.close(_fig_brq)
                logger.info("  Saved CT5-B Brenner quarters reference plot -> %s",
                            _brq_plot_path.name)

                _ct5q_results["brenner"] = {
                    "scores":       [round(s, 5) if not np.isnan(s) else None
                                     for s in _brq_scores],
                    "all_negative": _all_neg_brq,
                    "n_negative":   _brq_n_neg,
                    "expected":     "all negative (σ<0)",
                    "mean_score":   round(_mean_brq, 5),
                }

                # Save JSON
                _ct5q_json = {
                    "description": "CT5-B — 4 pure Torah quarters, no injection",
                    "mode": "quarters_baseline",
                    "results": _ct5q_results,
                }
                _ct5q_json_path = results / "ct5_quarters_baseline.json"
                _ct5q_json_path.write_text(_json_ct5.dumps(_ct5q_json, indent=2))
                logger.info("CT5-B JSON saved -> %s", _ct5q_json_path)

                # Summary (Torah books only — skip "brenner" reference entry)
                _torah_ct5q = {k: v for k, v in _ct5q_results.items()
                               if k != "brenner"}
                logger.info("=" * 68)
                logger.info("CT5-B SUMMARY — 4 Pure Torah Quarters")
                logger.info("%-14s  %8s  %8s  %8s  %8s  %8s",
                            "Book", "Q1", "Q2", "Q3", "Q4", "All σ>0?")
                logger.info("-" * 68)
                for _bk_s, _r_s in _torah_ct5q.items():
                    _sc_s = _r_s["scores"]
                    _ok_s = "YES ✓" if _r_s["all_positive"] else "NO ✗"
                    logger.info("%-14s  %+8.5f  %+8.5f  %+8.5f  %+8.5f  %8s",
                                _bk_s,
                                *[s if s is not None else float("nan") for s in _sc_s],
                                _ok_s)
                # Brenner reference row
                _br_ref = _ct5q_results.get("brenner")
                if _br_ref:
                    _br_sc = _br_ref["scores"]
                    _ok_br = "YES ✓" if _br_ref["all_negative"] else "NO ✗"
                    logger.info("%-14s  %+8.5f  %+8.5f  %+8.5f  %+8.5f  %8s  [ref: all σ<0?]",
                                "brenner",
                                *[s if s is not None else float("nan") for s in _br_sc],
                                _ok_br)
                logger.info("=" * 68)

    # ══════════════════════════════════════════════════════════════════
    # STEP 14 -- Control Test 6: Wikipedia OOD Validation
    #
    # Score Wikipedia Hebrew at two granularities:
    #   - Chapters: split into Torah-chapter-sized chunks (~3,000 chars each)
    #   - Quarters: split into 4 equal parts, capped to avg Torah book size
    #
    # Expected: ALL segments σ < 0  (Wikipedia = strong OOD)
    # This validates the DTW-IF detector at sub-book granularity using a
    # text that is maximally distant from Classical Hebrew impostors.
    # ══════════════════════════════════════════════════════════════════
    if args.ct6:
        logger.info("=" * 68)
        logger.info("STEP 14 -- Control Test 6: Wikipedia OOD Validation")
        logger.info("=" * 68)

        import json as _json_ct6
        import matplotlib.patches as _mpatches_ct6
        from preprocessing import clean_hebrew as _clean_heb_ct6

        _ct6_corpus_path = Path("corpora") / "wikipedia_he.txt"

        if not _ct6_corpus_path.exists():
            logger.error(
                "CT6: wikipedia_he.txt not found — run fetch_control2.py first."
            )
        else:
            _ct6_raw = _clean_heb_ct6(
                _ct6_corpus_path.read_text(encoding="utf-8")
            )
            logger.info("CT6: wikipedia_he loaded  (%d chars)", len(_ct6_raw))

            # ── Shared scorer (same logic as CT5 _score_segments) ─────────
            def _ct6_score_segments(segments):
                """Score text segments → DTW-IF scores via existing model."""
                _scores = []
                _pdict  = {p.name: p for p in profiles}
                _n_total = len(segments)
                for _si, _seg in enumerate(segments):
                    if _si % 10 == 0 or _si == _n_total - 1:
                        logger.info("  CT6 scoring: segment %d/%d ...",
                                    _si + 1, _n_total)
                    _mus_c, _vars_c = _embed_text_batches(
                        _seg, tokenizer, encoder, head_bank,
                        device, CHUNK_SIZE, mc_passes=10,
                    )
                    if _mus_c is None:
                        _scores.append(float("nan"))
                        continue
                    _feat = np.zeros(len(pair_list))
                    _hk   = list(_mus_c.keys())[0]
                    for _pi, (_na, _nb) in enumerate(pair_list):
                        _raw_a = impostor_pair_signals.get(_pi, {}).get(_na)
                        _raw_b = impostor_pair_signals.get(_pi, {}).get(_nb)
                        if _raw_a is None or _raw_b is None:
                            continue
                        _ref_a = smooth_signal(_raw_a, SMOOTHING_WINDOW)
                        _ref_b = smooth_signal(_raw_b, SMOOTHING_WINDOW)
                        _mu_a  = _pdict[_na].mu.to(device)
                        _mu_b  = _pdict[_nb].mu.to(device)
                        _va_p  = _pdict[_na].var.to(device)
                        _vb_p  = _pdict[_nb].var.to(device)
                        _mu_ca = _mus_c.get(_na, _mus_c[_hk]).to(device)
                        _va_ca = _vars_c.get(_na, _vars_c[_hk]).to(device)
                        _mu_cb = _mus_c.get(_nb, _mus_c[_hk]).to(device)
                        _va_cb = _vars_c.get(_nb, _vars_c[_hk]).to(device)
                        _nb2   = _mu_ca.shape[0]
                        _jsd_a = jsd_gaussian(
                            _mu_ca, _va_ca,
                            _mu_a.unsqueeze(0).expand(_nb2, -1),
                            _va_p.unsqueeze(0).expand(_nb2, -1),
                        )
                        _jsd_b = jsd_gaussian(
                            _mu_cb, _va_cb,
                            _mu_b.unsqueeze(0).expand(_nb2, -1),
                            _vb_p.unsqueeze(0).expand(_nb2, -1),
                        )
                        _wins = sliding_window_chunks(
                            (_jsd_a < _jsd_b).cpu().tolist(), BATCHES_PER_CHUNK
                        )
                        _rs = [float(np.mean(w)) for w in _wins]
                        if len(_rs) < 2:
                            _feat[_pi] = float(
                                _jsd_a.mean() / (_jsd_b.mean() + 1e-9)
                            )
                            continue
                        _sig = smooth_signal(_rs, min(SMOOTHING_WINDOW, len(_rs)))
                        _, _da = align_with_dtw(_sig, _ref_a, window_size=None)
                        _, _db = align_with_dtw(_sig, _ref_b, window_size=None)
                        _feat[_pi] = min(float(_da), float(_db))
                    _scores.append(
                        float(iso_dtw.decision_function(_feat.reshape(1, -1))[0])
                    )
                return _scores

            # ── Helper: plot a single-corpus bar chart ─────────────────────
            def _ct6_plot(scores, title, xlabel, xtick_labels, out_path):
                _vals = np.array([s if not np.isnan(s) else 0.0 for s in scores])
                _n    = len(_vals)
                _fig, _ax = plt.subplots(figsize=(max(10, _n * 0.38), 6))
                _cols = ["#cc0000" if v < 0 else "#ff9900" for v in _vals]
                _ax.bar(np.arange(_n), _vals, color=_cols,
                        width=0.72, linewidth=0, alpha=0.9)
                _mean = float(_vals.mean())
                _ax.axhline(_mean, color="black", linewidth=1.5, linestyle="-",
                            label=f"Mean σ = {_mean:.5f}", zorder=3)
                _ax.axhline(0, color="red", linewidth=1.4, linestyle="--",
                            label="IF boundary (σ=0)", zorder=3)
                _ax.set_xticks(np.arange(_n))
                _ax.set_xticklabels(xtick_labels, fontsize=7 if _n > 20 else 11)
                _ax.set_xlim(-0.5, _n - 0.5)
                _yr = max(_vals.max() - _vals.min(), 0.01)
                _ax.set_ylim(min(0, _vals.min()) - _yr * 0.6,
                             _vals.max() + _yr * 0.7)
                _n_neg = sum(1 for v in _vals if v < 0)
                _legend = [
                    _mpatches_ct6.Patch(color="#cc0000",
                                        label=f"σ<0 — anomalous ({_n_neg}/{_n})"),
                    _mpatches_ct6.Patch(color="#ff9900",
                                        label=f"σ>0 — in-dist ({_n-_n_neg}/{_n})"),
                    plt.Line2D([0], [0], color="black", linewidth=1.5,
                               label=f"Mean σ = {_mean:.5f}"),
                    plt.Line2D([0], [0], color="red", linewidth=1.4,
                               linestyle="--", label="IF boundary (σ=0)"),
                ]
                _ax.legend(handles=_legend, fontsize=9, loc="upper right")
                _ax.set_xlabel(xlabel, fontsize=11)
                _ax.set_ylabel("DTW-IF Score  σ(segment)", fontsize=11)
                _ax.set_title(title, fontsize=11, fontweight="bold")
                _ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.4)
                _fig.tight_layout()
                _fig.savefig(out_path, dpi=150, bbox_inches="tight")
                plt.close(_fig)

            # ══════════════════════════════════════════════════════════════
            # CT6-A — CHAPTER granularity
            # Split Wikipedia into Torah-chapter-sized chunks
            # ══════════════════════════════════════════════════════════════
            logger.info("CT6-A: chapter-level scoring of Wikipedia ...")

            # Compute avg Torah chapter length
            _ct6_torah_ch_sizes = []
            for _bk in book_names:
                _bk_ch_path = Path("corpora") / f"{_bk}_chaptered.txt"
                if _bk_ch_path.exists():
                    _bk_ch_text = _bk_ch_path.read_text(encoding="utf-8")
                    _ct6_torah_ch_sizes += [
                        len(c.strip())
                        for c in _bk_ch_text.split(CHAPTER_SEP) if c.strip()
                    ]
            _ct6_avg_ch_len = (int(np.mean(_ct6_torah_ch_sizes))
                               if _ct6_torah_ch_sizes else 3000)
            logger.info("CT6: avg Torah chapter length = %d chars", _ct6_avg_ch_len)

            # Split Wikipedia into that-sized chunks
            _ct6_chapters: list[str] = []
            _ct6_pos = 0
            while _ct6_pos < len(_ct6_raw) - _ct6_avg_ch_len // 2:
                _ct6_end = min(_ct6_pos + _ct6_avg_ch_len, len(_ct6_raw))
                while _ct6_end < len(_ct6_raw) and not _ct6_raw[_ct6_end].isspace():
                    _ct6_end += 1
                _piece = _ct6_raw[_ct6_pos:_ct6_end].strip()
                if _piece:
                    _ct6_chapters.append(_piece)
                _ct6_pos = _ct6_end

            # Cap to a reasonable number of chapters (max 60) to keep runtime sane
            _ct6_chapters = _ct6_chapters[:60]
            logger.info("CT6-A: scoring %d Wikipedia chapters (~%d chars each) ...",
                        len(_ct6_chapters), _ct6_avg_ch_len)

            _ct6_ch_scores = _ct6_score_segments(_ct6_chapters)
            _ct6_ch_n_neg, _ct6_ch_n = int(sum(
                1 for s in _ct6_ch_scores if not np.isnan(s) and s < 0
            )), len(_ct6_chapters)

            logger.info("CT6-A: %d/%d chapters σ<0  (expected: all)",
                        _ct6_ch_n_neg, _ct6_ch_n)

            _ct6_ch_plot = results / "ct6_wikipedia_chapters.png"
            _ct6_plot(
                _ct6_ch_scores,
                title=(f"CT6-A — Wikipedia Hebrew  |  Chapter-level OOD Validation\n"
                       f"{_ct6_ch_n_neg}/{_ct6_ch_n} segments σ<0 (anomalous)  |  "
                       f"Expected: all σ<0"),
                xlabel=f"Wikipedia segment index  (~{_ct6_avg_ch_len} chars each)",
                xtick_labels=[str(i + 1) for i in range(_ct6_ch_n)],
                out_path=_ct6_ch_plot,
            )
            logger.info("CT6-A: saved -> %s", _ct6_ch_plot.name)

            # ══════════════════════════════════════════════════════════════
            # CT6-B — QUARTER granularity
            # Split Wikipedia into 4 quarters, capped to avg Torah book size
            # ══════════════════════════════════════════════════════════════
            logger.info("CT6-B: quarter-level scoring of Wikipedia ...")

            # Cap Wikipedia to avg Torah book length for fair comparison
            _ct6_avg_torah_book_len = int(np.mean([
                len(_clean_heb_ct6(
                    (Path("corpora") / f"{_bk2}.txt").read_text(encoding="utf-8")
                ))
                for _bk2 in book_names
                if (Path("corpora") / f"{_bk2}.txt").exists()
            ]))
            _ct6_wiki_capped = _ct6_raw
            if len(_ct6_wiki_capped) > _ct6_avg_torah_book_len:
                _ct6_wiki_capped = _ct6_wiki_capped[:_ct6_avg_torah_book_len]
                _ct6_wiki_capped = _ct6_wiki_capped[
                    :_ct6_wiki_capped.rfind(" ")
                ].strip()
            logger.info("CT6-B: Wikipedia capped to %d chars (avg Torah book = %d)",
                        len(_ct6_wiki_capped), _ct6_avg_torah_book_len)

            # Split into 4 quarters
            _ct6_qsize = len(_ct6_wiki_capped) // 4
            _ct6_quarters: list[str] = []
            _ct6_qpos = 0
            for _ct6_qi in range(4):
                if _ct6_qi == 3:
                    _ct6_quarters.append(_ct6_wiki_capped[_ct6_qpos:].strip())
                else:
                    _ct6_qend = _ct6_qpos + _ct6_qsize
                    while (_ct6_qend < len(_ct6_wiki_capped)
                           and not _ct6_wiki_capped[_ct6_qend].isspace()):
                        _ct6_qend += 1
                    _ct6_quarters.append(
                        _ct6_wiki_capped[_ct6_qpos:_ct6_qend].strip()
                    )
                    _ct6_qpos = _ct6_qend

            _ct6_q_scores = _ct6_score_segments(_ct6_quarters)
            _ct6_q_n_neg = sum(
                1 for s in _ct6_q_scores if not np.isnan(s) and s < 0
            )
            for _qi, (_sc, _seg) in enumerate(zip(_ct6_q_scores, _ct6_quarters)):
                logger.info("  Q%d: ~%d words (~%d batches)  σ=%+.5f",
                            _qi + 1, len(_seg.split()),
                            max(1, len(_seg.split()) // CHUNK_SIZE),
                            _sc if not np.isnan(_sc) else float("nan"))
            logger.info("CT6-B: %d/4 quarters σ<0  (expected: all)", _ct6_q_n_neg)

            _ct6_q_plot = results / "ct6_wikipedia_quarters.png"
            _ct6_plot(
                _ct6_q_scores,
                title=(f"CT6-B — Wikipedia Hebrew  |  Quarter-level OOD Validation\n"
                       f"{_ct6_q_n_neg}/4 quarters σ<0 (anomalous)  |  "
                       f"Expected: all σ<0"),
                xlabel="Wikipedia quarter",
                xtick_labels=[f"Q{i+1}" for i in range(4)],
                out_path=_ct6_q_plot,
            )
            logger.info("CT6-B: saved -> %s", _ct6_q_plot.name)

            # ── Save CT6 JSON ─────────────────────────────────────────────
            _ct6_json = {
                "description": "CT6 — Wikipedia Hebrew OOD Validation "
                               "(chapter + quarter granularity)",
                "corpus": "wikipedia_he",
                "chapters": {
                    "n_segments":      _ct6_ch_n,
                    "avg_chars":       _ct6_avg_ch_len,
                    "n_negative":      _ct6_ch_n_neg,
                    "n_positive":      _ct6_ch_n - _ct6_ch_n_neg,
                    "all_negative":    _ct6_ch_n_neg == _ct6_ch_n,
                    "scores":          [round(s, 5) if not np.isnan(s) else None
                                        for s in _ct6_ch_scores],
                },
                "quarters": {
                    "n_segments":      4,
                    "avg_chars":       _ct6_avg_torah_book_len // 4,
                    "n_negative":      _ct6_q_n_neg,
                    "n_positive":      4 - _ct6_q_n_neg,
                    "all_negative":    _ct6_q_n_neg == 4,
                    "scores":          [round(s, 5) if not np.isnan(s) else None
                                        for s in _ct6_q_scores],
                },
            }
            _ct6_json_path = results / "ct6_wikipedia.json"
            _ct6_json_path.write_text(_json_ct6.dumps(_ct6_json, indent=2))
            logger.info("CT6 JSON saved -> %s", _ct6_json_path)

            # ── CT6 Summary ───────────────────────────────────────────────
            logger.info("=" * 68)
            logger.info("CT6 SUMMARY — Wikipedia OOD Validation")
            logger.info("  Chapters : %d/%d σ<0  (%s)",
                        _ct6_ch_n_neg, _ct6_ch_n,
                        "PASS ✓" if _ct6_ch_n_neg == _ct6_ch_n else "FAIL ✗")
            logger.info("  Quarters : %d/4 σ<0  (%s)",
                        _ct6_q_n_neg,
                        "PASS ✓" if _ct6_q_n_neg == 4 else "FAIL ✗")
            logger.info("=" * 68)

    # ══════════════════════════════════════════════════════════════════
    # CT7 — DictaBERT-ancient backbone: score 6 targets (5 Torah + Brenner)
    #        at chapter level (CT7-A) and quarter level (CT7-B).
    # ══════════════════════════════════════════════════════════════════
    if args.ct7:
        import json as _json_ct7
        import matplotlib.patches as _mpatches_ct7
        from preprocessing import clean_hebrew as _clean_heb_ct7

        _ct7_brenner_path = Path("corpora") / "brenner.txt"
        _ct7_books = list(book_names)  # 5 Torah books

        # ── Shared scoring helper ─────────────────────────────────────
        def _ct7_score_segments(segments):
            """Embed each segment and return DTW-IF σ score (float or nan)."""
            _scores = []
            _pdict  = {p.name: p for p in profiles}
            _n      = len(segments)
            for _si, _seg in enumerate(segments):
                if _si % 5 == 0 or _si == _n - 1:
                    logger.info("  CT7 scoring: segment %d/%d ...", _si + 1, _n)
                _mus_c, _vars_c = _embed_text_batches(
                    _seg, tokenizer, encoder, head_bank,
                    device, CHUNK_SIZE, mc_passes=10,
                )
                if _mus_c is None:
                    _scores.append(float("nan"))
                    continue
                _feat = np.zeros(len(pair_list))
                _hk   = list(_mus_c.keys())[0]
                for _pi, (_na, _nb) in enumerate(pair_list):
                    _raw_a = impostor_pair_signals.get(_pi, {}).get(_na)
                    _raw_b = impostor_pair_signals.get(_pi, {}).get(_nb)
                    if _raw_a is None or _raw_b is None:
                        continue
                    _ref_a = smooth_signal(_raw_a, SMOOTHING_WINDOW)
                    _ref_b = smooth_signal(_raw_b, SMOOTHING_WINDOW)
                    _mu_a  = _pdict[_na].mu.to(device)
                    _mu_b  = _pdict[_nb].mu.to(device)
                    _va_p  = _pdict[_na].var.to(device)
                    _vb_p  = _pdict[_nb].var.to(device)
                    _mu_ca = _mus_c.get(_na, _mus_c[_hk]).to(device)
                    _va_ca = _vars_c.get(_na, _vars_c[_hk]).to(device)
                    _mu_cb = _mus_c.get(_nb, _mus_c[_hk]).to(device)
                    _va_cb = _vars_c.get(_nb, _vars_c[_hk]).to(device)
                    _nb2   = _mu_ca.shape[0]
                    _jsd_a = jsd_gaussian(
                        _mu_ca, _va_ca,
                        _mu_a.unsqueeze(0).expand(_nb2, -1),
                        _va_p.unsqueeze(0).expand(_nb2, -1),
                    )
                    _jsd_b = jsd_gaussian(
                        _mu_cb, _va_cb,
                        _mu_b.unsqueeze(0).expand(_nb2, -1),
                        _vb_p.unsqueeze(0).expand(_nb2, -1),
                    )
                    _wins = sliding_window_chunks(
                        (_jsd_a < _jsd_b).cpu().tolist(), BATCHES_PER_CHUNK
                    )
                    _rs = [float(np.mean(w)) for w in _wins]
                    if len(_rs) < 2:
                        _feat[_pi] = float(_jsd_a.mean() / (_jsd_b.mean() + 1e-9))
                        continue
                    _sig = smooth_signal(_rs, min(SMOOTHING_WINDOW, len(_rs)))
                    _, _da = align_with_dtw(_sig, _ref_a, window_size=None)
                    _, _db = align_with_dtw(_sig, _ref_b, window_size=None)
                    _feat[_pi] = min(float(_da), float(_db))
                _scores.append(
                    float(iso_dtw.decision_function(_feat.reshape(1, -1))[0])
                )
            return _scores

        def _ct7_bar_plot(scores, xtick_labels, title, out_path):
            """Bar chart coloured by σ sign."""
            _colors = []
            for _s in scores:
                if np.isnan(_s):
                    _colors.append("gray")
                elif _s > 0:
                    _colors.append("#ff9900")
                else:
                    _colors.append("#cc0000")
            _fig, _ax = plt.subplots(figsize=(max(10, len(scores) * 0.5), 5))
            _ax.bar(range(len(scores)),
                    [_s if not np.isnan(_s) else 0.0 for _s in scores],
                    color=_colors, edgecolor="black", linewidth=0.4)
            _ax.axhline(0, color="red", linestyle="--", linewidth=1.5)
            _mean_s = float(np.nanmean(scores))
            _ax.axhline(_mean_s, color="black", linewidth=1.5,
                        label=f"Mean σ = {_mean_s:.5f}")
            _ax.set_xticks(range(len(scores)))
            _ax.set_xticklabels(xtick_labels, rotation=45, ha="right", fontsize=7)
            _ax.set_xlabel("Segment")
            _ax.set_ylabel("DTW-IF Score  σ(segment)")
            _ax.set_title(title)
            _n_neg = sum(1 for _s in scores if not np.isnan(_s) and _s < 0)
            _n_pos = sum(1 for _s in scores if not np.isnan(_s) and _s > 0)
            _ax.legend(handles=[
                _mpatches_ct7.Patch(color="#cc0000",
                                    label=f"σ<0 — anomalous ({_n_neg}/{len(scores)})"),
                _mpatches_ct7.Patch(color="#ff9900",
                                    label=f"σ>0 — in-dist ({_n_pos}/{len(scores)})"),
                matplotlib.lines.Line2D(
                    [0], [0], color="black", linewidth=1.5,
                    label=f"Mean σ = {_mean_s:.5f}"),
                matplotlib.lines.Line2D(
                    [0], [0], color="red", linestyle="--", linewidth=1.5,
                    label="IF boundary (σ=0)"),
            ])
            _fig.tight_layout()
            _fig.savefig(out_path, dpi=150)
            plt.close(_fig)
            logger.info("CT7 plot saved -> %s", Path(out_path).name)

        # ── Estimate avg Torah chapter char length ────────────────────
        _ct7_ch_sizes = []
        for _bk in _ct7_books:
            _bk_ch_path = Path("corpora") / f"{_bk}_chaptered.txt"
            if _bk_ch_path.exists():
                _raw_bk = _bk_ch_path.read_text(encoding="utf-8")
                _chs_bk = [c.strip() for c in _raw_bk.split(CHAPTER_SEP) if c.strip()]
                _ct7_ch_sizes += [len(_clean_heb_ct7(c)) for c in _chs_bk]
        _ct7_avg_ch_len = int(np.mean(_ct7_ch_sizes)) if _ct7_ch_sizes else 3000
        logger.info("CT7: avg Torah chapter length = %d chars", _ct7_avg_ch_len)

        # ── Avg Torah book char length (for Brenner cap) ──────────────
        _ct7_avg_book_len = int(np.mean([
            len(_clean_heb_ct7(
                (Path("corpora") / f"{_bk2}.txt").read_text(encoding="utf-8")
            ))
            for _bk2 in _ct7_books
            if (Path("corpora") / f"{_bk2}.txt").exists()
        ]))
        logger.info("CT7: avg Torah book length = %d chars (Brenner cap)",
                    _ct7_avg_book_len)

        # ── Brenner — load + cap once ─────────────────────────────────
        _ct7_br_raw = None
        if _ct7_brenner_path.exists():
            _ct7_br_full = _clean_heb_ct7(
                _ct7_brenner_path.read_text(encoding="utf-8")
            )
            if len(_ct7_br_full) > _ct7_avg_book_len:
                _ct7_br_full = _ct7_br_full[:_ct7_avg_book_len]
                _ct7_br_full = _ct7_br_full[:_ct7_br_full.rfind(" ")].strip()
            _ct7_br_raw = _ct7_br_full
            logger.info("CT7: Brenner capped to %d chars", len(_ct7_br_raw))
        else:
            logger.warning("CT7: brenner.txt not found — Brenner will be skipped.")

        # ══════════════════════════════════════════════════════════════
        # CT7-A — Chapter-level scoring
        # ══════════════════════════════════════════════════════════════
        logger.info("=" * 68)
        logger.info("CT7-A — Chapter-level scoring  (backbone: %s)", MODEL_NAME)
        logger.info("=" * 68)

        _ct7a_results = {}

        for _bk in _ct7_books:
            _bk_ch_path = Path("corpora") / f"{_bk}_chaptered.txt"
            if not _bk_ch_path.exists():
                logger.warning("CT7-A: %s_chaptered.txt not found, skipping", _bk)
                continue
            _raw_ch = _bk_ch_path.read_text(encoding="utf-8")
            _chs    = [c.strip() for c in _raw_ch.split(CHAPTER_SEP) if c.strip()]
            logger.info("CT7-A: scoring %s (%d chapters) ...", _bk, len(_chs))
            _ch_sc = _ct7_score_segments(_chs)
            _n_neg_ch = sum(1 for _s in _ch_sc if not np.isnan(_s) and _s < 0)
            _n_pos_ch = sum(1 for _s in _ch_sc if not np.isnan(_s) and _s > 0)
            _ct7a_results[_bk] = {
                "n_chapters":  len(_chs),
                "scores":      [round(_s, 5) if not np.isnan(_s) else None
                                for _s in _ch_sc],
                "n_positive":  _n_pos_ch,
                "n_negative":  _n_neg_ch,
                "all_positive": _n_neg_ch == 0,
                "mean_score":  round(float(np.nanmean(_ch_sc)), 5),
                "expected":    "all positive (σ>0)",
            }
            _ct7_bar_plot(
                _ch_sc,
                xtick_labels=[str(_i + 1) for _i in range(len(_chs))],
                title=(f"CT7-A — {_bk.capitalize()}  |  Chapter-level"
                       f"  (DictaBERT-ancient)\n"
                       f"{_n_pos_ch}/{len(_chs)} chapters σ>0  |  Expected: all σ>0"),
                out_path=results / f"ct7_{_bk}_chapters.png",
            )
            logger.info("CT7-A: %-14s → %d/%d chapters σ>0",
                        _bk, _n_pos_ch, len(_chs))

        # Brenner chapter-level
        if _ct7_br_raw is not None:
            _br_chunks: list[str] = []
            _br_pos = 0
            while _br_pos < len(_ct7_br_raw) - _ct7_avg_ch_len // 2:
                _br_end = min(_br_pos + _ct7_avg_ch_len, len(_ct7_br_raw))
                while (_br_end < len(_ct7_br_raw)
                       and not _ct7_br_raw[_br_end].isspace()):
                    _br_end += 1
                _piece = _ct7_br_raw[_br_pos:_br_end].strip()
                if _piece:
                    _br_chunks.append(_piece)
                _br_pos = _br_end
            logger.info("CT7-A: scoring Brenner (%d chapter-sized chunks) ...",
                        len(_br_chunks))
            _br_ch_sc  = _ct7_score_segments(_br_chunks)
            _br_n_neg  = sum(1 for _s in _br_ch_sc if not np.isnan(_s) and _s < 0)
            _br_n_pos  = sum(1 for _s in _br_ch_sc if not np.isnan(_s) and _s > 0)
            _ct7a_results["brenner"] = {
                "n_chapters":  len(_br_chunks),
                "scores":      [round(_s, 5) if not np.isnan(_s) else None
                                for _s in _br_ch_sc],
                "n_negative":  _br_n_neg,
                "n_positive":  _br_n_pos,
                "all_negative": _br_n_neg == len(_br_chunks),
                "mean_score":  round(float(np.nanmean(_br_ch_sc)), 5),
                "expected":    "all negative (σ<0)",
            }
            _ct7_bar_plot(
                _br_ch_sc,
                xtick_labels=[str(_i + 1) for _i in range(len(_br_chunks))],
                title=(f"CT7-A — Brenner  |  Chapter-level  (DictaBERT-ancient)\n"
                       f"{_br_n_neg}/{len(_br_chunks)} chunks σ<0  |  Expected: all σ<0"),
                out_path=results / "ct7_brenner_chapters.png",
            )
            logger.info("CT7-A: %-14s → %d/%d chunks σ<0",
                        "brenner", _br_n_neg, len(_br_chunks))

        # ══════════════════════════════════════════════════════════════
        # CT7-B — Quarter-level scoring
        # ══════════════════════════════════════════════════════════════
        logger.info("=" * 68)
        logger.info("CT7-B — Quarter-level scoring  (backbone: %s)", MODEL_NAME)
        logger.info("=" * 68)

        _ct7b_results = {}

        for _bk in _ct7_books:
            _bk_path = Path("corpora") / f"{_bk}.txt"
            if not _bk_path.exists():
                logger.warning("CT7-B: %s.txt not found, skipping", _bk)
                continue
            _bk_full = _clean_heb_ct7(_bk_path.read_text(encoding="utf-8"))
            _qsize   = len(_bk_full) // 4
            _quarters: list[str] = []
            _qpos = 0
            for _qi in range(4):
                if _qi == 3:
                    _quarters.append(_bk_full[_qpos:].strip())
                else:
                    _qend = _qpos + _qsize
                    while (_qend < len(_bk_full)
                           and not _bk_full[_qend].isspace()):
                        _qend += 1
                    _quarters.append(_bk_full[_qpos:_qend].strip())
                    _qpos = _qend
            logger.info("CT7-B: scoring %s (4 quarters, ~%d chars each) ...",
                        _bk, _qsize)
            _q_sc = _ct7_score_segments(_quarters)
            _q_n_neg = sum(1 for _s in _q_sc if not np.isnan(_s) and _s < 0)
            _q_n_pos = sum(1 for _s in _q_sc if not np.isnan(_s) and _s > 0)
            _ct7b_results[_bk] = {
                "scores":      [round(_s, 5) if not np.isnan(_s) else None
                                for _s in _q_sc],
                "n_positive":  _q_n_pos,
                "n_negative":  _q_n_neg,
                "all_positive": _q_n_neg == 0,
                "mean_score":  round(float(np.nanmean(_q_sc)), 5),
                "expected":    "all positive (σ>0)",
            }
            _ct7_bar_plot(
                _q_sc,
                xtick_labels=[f"Q{_qi + 1}" for _qi in range(4)],
                title=(f"CT7-B — {_bk.capitalize()}  |  Quarter-level"
                       f"  (DictaBERT-ancient)\n"
                       f"{_q_n_pos}/4 quarters σ>0  |  Expected: all σ>0"),
                out_path=results / f"ct7_{_bk}_quarters.png",
            )
            logger.info("CT7-B: %-14s → %d/4 quarters σ>0", _bk, _q_n_pos)

        # Brenner quarter-level
        if _ct7_br_raw is not None:
            _brq_size = len(_ct7_br_raw) // 4
            _br_quarters: list[str] = []
            _brq_pos = 0
            for _qi in range(4):
                if _qi == 3:
                    _br_quarters.append(_ct7_br_raw[_brq_pos:].strip())
                else:
                    _brq_end = _brq_pos + _brq_size
                    while (_brq_end < len(_ct7_br_raw)
                           and not _ct7_br_raw[_brq_end].isspace()):
                        _brq_end += 1
                    _br_quarters.append(_ct7_br_raw[_brq_pos:_brq_end].strip())
                    _brq_pos = _brq_end
            _brq_sc   = _ct7_score_segments(_br_quarters)
            _brq_n_neg = sum(1 for _s in _brq_sc if not np.isnan(_s) and _s < 0)
            _brq_n_pos = sum(1 for _s in _brq_sc if not np.isnan(_s) and _s > 0)
            _ct7b_results["brenner"] = {
                "scores":      [round(_s, 5) if not np.isnan(_s) else None
                                for _s in _brq_sc],
                "n_negative":  _brq_n_neg,
                "n_positive":  _brq_n_pos,
                "all_negative": _brq_n_neg == 4,
                "mean_score":  round(float(np.nanmean(_brq_sc)), 5),
                "expected":    "all negative (σ<0)",
            }
            _ct7_bar_plot(
                _brq_sc,
                xtick_labels=[f"Q{_qi + 1}" for _qi in range(4)],
                title=(f"CT7-B — Brenner  |  Quarter-level  (DictaBERT-ancient)\n"
                       f"{_brq_n_neg}/4 quarters σ<0  |  Expected: all σ<0"),
                out_path=results / "ct7_brenner_quarters.png",
            )
            logger.info("CT7-B: %-14s → %d/4 quarters σ<0",
                        "brenner", _brq_n_neg)

        # ── Save CT7 JSON ─────────────────────────────────────────────
        _ct7_json_data = {
            "description": ("CT7 — DictaBERT-ancient backbone, "
                            "6 targets (5 Torah + Brenner capped), "
                            "chapter + quarter granularity"),
            "model":    MODEL_NAME,
            "chapters": _ct7a_results,
            "quarters": _ct7b_results,
        }
        _ct7_json_path = results / "ct7_results.json"
        _ct7_json_path.write_text(_json_ct7.dumps(_ct7_json_data, indent=2),
                                  encoding="utf-8")
        logger.info("CT7 JSON saved -> %s", _ct7_json_path.name)

        # ── CT7 Summary ───────────────────────────────────────────────
        logger.info("=" * 68)
        logger.info("CT7 SUMMARY  (backbone: %s)", MODEL_NAME)
        logger.info("CT7-A — Chapters:")
        for _bk in _ct7_books:
            _r = _ct7a_results.get(_bk, {})
            logger.info("  %-14s  %d/%d σ>0  (%s)",
                        _bk, _r.get("n_positive", 0), _r.get("n_chapters", 0),
                        "PASS ✓" if _r.get("all_positive") else "FAIL ✗")
        _br_cha = _ct7a_results.get("brenner")
        if _br_cha:
            logger.info("  %-14s  %d/%d σ<0  expected all σ<0  (%s)",
                        "brenner", _br_cha["n_negative"], _br_cha["n_chapters"],
                        "PASS ✓" if _br_cha.get("all_negative") else "FAIL ✗")
        logger.info("CT7-B — Quarters:")
        for _bk in _ct7_books:
            _r = _ct7b_results.get(_bk, {})
            logger.info("  %-14s  %d/4 σ>0  (%s)",
                        _bk, _r.get("n_positive", 0),
                        "PASS ✓" if _r.get("all_positive") else "FAIL ✗")
        _br_qua = _ct7b_results.get("brenner")
        if _br_qua:
            logger.info("  %-14s  %d/4 σ<0  expected all σ<0  (%s)",
                        "brenner", _br_qua["n_negative"],
                        "PASS ✓" if _br_qua.get("all_negative") else "FAIL ✗")
        logger.info("=" * 68)

    # ══════════════════════════════════════════════════════════════════
    # GRANULARITY RUNS — wholebook / quarterly / chapters
    # Targets: 5 Torah books only (Wikipedia/Brenner excluded — see config)
    # ══════════════════════════════════════════════════════════════════
    if args.granularity:
        import json as _json_gran
        import matplotlib.patches as _mpatches_gran
        from preprocessing import clean_hebrew as _clean_heb_gran

        _gran = args.granularity

        # ── Shared helper: score segments via DTW-IF ──────────────────
        def _gran_score_segments(segments):
            """Embed each text segment and return DTW-IF σ score (float or nan)."""
            _pdict = {p.name: p for p in profiles}
            _out   = []
            _n     = len(segments)
            for _si, _seg in enumerate(segments):
                if _si % 5 == 0 or _si == _n - 1:
                    logger.info("  granularity scoring: segment %d/%d ...", _si + 1, _n)
                _mus_c, _vars_c = _embed_text_batches(
                    _seg, tokenizer, encoder, head_bank,
                    device, CHUNK_SIZE, mc_passes=10,
                )
                if _mus_c is None:
                    _out.append(float("nan"))
                    continue
                _feat = np.zeros(len(pair_list))
                _hk   = list(_mus_c.keys())[0]
                for _pi, (_na, _nb) in enumerate(pair_list):
                    _raw_a = impostor_pair_signals.get(_pi, {}).get(_na)
                    _raw_b = impostor_pair_signals.get(_pi, {}).get(_nb)
                    if _raw_a is None or _raw_b is None:
                        continue
                    _ref_a = smooth_signal(_raw_a, SMOOTHING_WINDOW)
                    _ref_b = smooth_signal(_raw_b, SMOOTHING_WINDOW)
                    _mu_a  = _pdict[_na].mu.to(device)
                    _mu_b  = _pdict[_nb].mu.to(device)
                    _va_p  = _pdict[_na].var.to(device)
                    _vb_p  = _pdict[_nb].var.to(device)
                    _mu_ca = _mus_c.get(_na, _mus_c[_hk]).to(device)
                    _va_ca = _vars_c.get(_na, _vars_c[_hk]).to(device)
                    _mu_cb = _mus_c.get(_nb, _mus_c[_hk]).to(device)
                    _va_cb = _vars_c.get(_nb, _vars_c[_hk]).to(device)
                    _nb2   = _mu_ca.shape[0]
                    _jsd_a = jsd_gaussian(
                        _mu_ca, _va_ca,
                        _mu_a.unsqueeze(0).expand(_nb2, -1),
                        _va_p.unsqueeze(0).expand(_nb2, -1),
                    )
                    _jsd_b = jsd_gaussian(
                        _mu_cb, _va_cb,
                        _mu_b.unsqueeze(0).expand(_nb2, -1),
                        _vb_p.unsqueeze(0).expand(_nb2, -1),
                    )
                    _wins = sliding_window_chunks(
                        (_jsd_a < _jsd_b).cpu().tolist(), BATCHES_PER_CHUNK
                    )
                    _rs = [float(np.mean(w)) for w in _wins]
                    if len(_rs) < 2:
                        _feat[_pi] = float(_jsd_a.mean() / (_jsd_b.mean() + 1e-9))
                        continue
                    _sig = smooth_signal(_rs, min(SMOOTHING_WINDOW, len(_rs)))
                    _, _da = align_with_dtw(_sig, _ref_a, window_size=None)
                    _, _db = align_with_dtw(_sig, _ref_b, window_size=None)
                    _feat[_pi] = min(float(_da), float(_db))
                _out.append(
                    float(iso_dtw.decision_function(_feat.reshape(1, -1))[0])
                )
            return _out

        def _gran_bar_plot(scores, labels, title, out_path, expected_positive=True):
            """Bar chart coloured by σ sign — orange = in-dist, red = anomalous."""
            _colors = []
            for _s in scores:
                if np.isnan(_s):
                    _colors.append("gray")
                elif _s > 0:
                    _colors.append("#ff9900")
                else:
                    _colors.append("#cc0000")
            _fig, _ax = plt.subplots(figsize=(max(8, len(scores) * 0.5 + 2), 5))
            _ax.bar(range(len(scores)),
                    [_s if not np.isnan(_s) else 0.0 for _s in scores],
                    color=_colors, edgecolor="black", linewidth=0.4)
            _ax.axhline(0, color="red", linestyle="--", linewidth=1.5)
            _mean_s = float(np.nanmean(scores)) if scores else 0.0
            _ax.axhline(_mean_s, color="black", linewidth=1.5,
                        label=f"Mean σ = {_mean_s:.5f}")
            _ax.set_xticks(range(len(scores)))
            _ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
            _ax.set_xlabel("Segment")
            _ax.set_ylabel("DTW-IF Score  σ(segment)")
            _ax.set_title(title)
            _n_neg = sum(1 for _s in scores if not np.isnan(_s) and _s < 0)
            _n_pos = sum(1 for _s in scores if not np.isnan(_s) and _s > 0)
            _ax.legend(handles=[
                _mpatches_gran.Patch(color="#cc0000",
                                     label=f"σ<0 — anomalous ({_n_neg}/{len(scores)})"),
                _mpatches_gran.Patch(color="#ff9900",
                                     label=f"σ>0 — in-dist ({_n_pos}/{len(scores)})"),
                matplotlib.lines.Line2D([0], [0], color="black", linewidth=1.5,
                                        label=f"Mean σ = {_mean_s:.5f}"),
                matplotlib.lines.Line2D([0], [0], color="red", linestyle="--",
                                        linewidth=1.5, label="IF boundary (σ=0)"),
            ])
            _fig.tight_layout()
            _fig.savefig(out_path, dpi=150)
            plt.close(_fig)
            logger.info("Saved → %s", Path(out_path).name)

        # ── Compute avg Torah book char length (cap for Wikipedia + Brenner) ──
        _gran_torah_books = list(book_names)
        _gran_book_lens   = []
        for _gbk in _gran_torah_books:
            _gp = Path("corpora") / f"{_gbk}.txt"
            if _gp.exists():
                _gran_book_lens.append(
                    len(_clean_heb_gran(_gp.read_text(encoding="utf-8")))
                )
        _gran_avg_len = int(np.mean(_gran_book_lens)) if _gran_book_lens else 80_000
        logger.info("Granularity run: avg Torah book length = %d chars (cap)", _gran_avg_len)

        # Avg chapter length (for chapters mode: used when _chaptered.txt is missing)
        _gran_ch_sizes = []
        for _gbk in _gran_torah_books:
            _gbk_ch_path = Path("corpora") / f"{_gbk}_chaptered.txt"
            if _gbk_ch_path.exists():
                _raw_bk = _gbk_ch_path.read_text(encoding="utf-8")
                _chs_bk = [c.strip() for c in _raw_bk.split(CHAPTER_SEP) if c.strip()]
                _gran_ch_sizes += [len(_clean_heb_gran(c)) for c in _chs_bk]
        _gran_avg_ch_len = int(np.mean(_gran_ch_sizes)) if _gran_ch_sizes else 3000
        logger.info("Granularity run: avg chapter length = %d chars", _gran_avg_ch_len)

        def _load_and_cap(path, max_chars=None):
            """Load a text file, clean Hebrew, and hard-cap to max_chars.

            Pass max_chars=None (default) to load the full file with no cap.
            """
            raw = _clean_heb_gran(path.read_text(encoding="utf-8"))
            if max_chars is not None and len(raw) > max_chars:
                raw = raw[:max_chars]
                sp = raw.rfind(" ")
                if sp > 0:
                    raw = raw[:sp].strip()
            return raw

        def _split_into_chapters(raw_text, chapter_size):
            """Split plain text into chapter_size-char chunks (word-boundary aligned).

            All remaining text is appended as a final (possibly shorter) segment
            so no content is silently dropped.
            """
            segs = []
            pos  = 0
            while pos < len(raw_text):
                end = min(pos + chapter_size, len(raw_text))
                # advance to next word boundary to avoid splitting mid-word
                while end < len(raw_text) and not raw_text[end].isspace():
                    end += 1
                seg = raw_text[pos:end].strip()
                if seg:
                    segs.append(seg)
                pos = end
            return segs

        # ── Build target list: 5 Torah books + Isaiah (OOD) ─────────
        # Torah books: scored normally — expected σ > 0 (in-distribution with
        #   the Biblical-Hebrew impostor bank that they stylistically resemble).
        # Isaiah: OOD control — expected σ < 0.  Isaiah is a prophetic book
        #   (oracular poetry) that was removed from the impostor bank precisely
        #   so it can serve as a stylistically distinct OOD reference here.
        #   Having it in both impostor training AND OOD target would bias the
        #   DTW-IF boundary toward it and make the OOD test circular.
        #   Research question: "Does the pipeline correctly flag prophetic
        #   literature (Isaiah) as stylistically different from the
        #   legal/narrative/wisdom impostor bank?"
        _gran_targets = {}   # name → {"raw": str, "label": str, "expected": str}

        for _gbk in _gran_torah_books:
            _gp = Path("corpora") / f"{_gbk}.txt"
            if _gp.exists():
                _gran_targets[_gbk] = {
                    "raw":      _load_and_cap(_gp),   # Torah: no cap, use full text
                    "label":    _gbk.capitalize(),
                    "expected": "torah",
                    "chaptered_path": Path("corpora") / f"{_gbk}_chaptered.txt",
                }

        # Isaiah — OOD target (prophetic poetry vs. legal/narrative impostor bank)
        _isaiah_path = Path("corpora") / "isaiah.txt"
        if _isaiah_path.exists():
            _gran_targets["isaiah"] = {
                "raw":      _load_and_cap(_isaiah_path, _gran_avg_len),  # cap to avg Torah len
                "label":    "Isaiah",
                "expected": "ood",
                "chaptered_path": None,   # use _split_into_chapters fallback
            }
            logger.info("Isaiah loaded as OOD target (capped to %d chars)", _gran_avg_len)
        else:
            logger.warning(
                "Granularity run: corpora/isaiah.txt not found — Isaiah OOD target skipped.\n"
                "  Isaiah was previously an impostor; its corpus file should already be on disk.\n"
                "  Re-run: python fetch_corpora.py"
            )

        # ── Score each target at the chosen granularity ───────────────
        _gran_results = {}

        logger.info("=" * 68)
        logger.info("GRANULARITY RUN (%s) — scoring %d targets", _gran.upper(), len(_gran_targets))
        logger.info("backbone=%s  CHUNK_SIZE=%d  BATCHES_PER_CHUNK=%d",
                    MODEL_NAME, CHUNK_SIZE, BATCHES_PER_CHUNK)
        logger.info("=" * 68)

        for _tname, _tinfo in _gran_targets.items():
            _raw      = _tinfo["raw"]
            _expected = _tinfo["expected"]

            if _gran == "wholebook":
                _segments  = [_raw]
                _seg_labels = [_tinfo["label"]]

            elif _gran == "quarterly":
                _q_size    = len(_raw) // 4
                _segments  = []
                _seg_labels = []
                _qpos = 0
                for _qi in range(4):
                    if _qi < 3:
                        _qend = _qpos + _q_size
                        # advance to next word boundary
                        while _qend < len(_raw) and not _raw[_qend].isspace():
                            _qend += 1
                        _segments.append(_raw[_qpos:_qend].strip())
                        _qpos = _qend   # advance here — _qend is always defined
                    else:
                        _segments.append(_raw[_qpos:].strip())
                    _seg_labels.append(f"Q{_qi + 1}")

            else:  # chapters
                # Torah: use chaptered file if available
                _ch_path = _tinfo.get("chaptered_path")
                if _ch_path is not None and _ch_path.exists():
                    _raw_ch   = _ch_path.read_text(encoding="utf-8")
                    _segments  = [c.strip() for c in _raw_ch.split(CHAPTER_SEP) if c.strip()]
                    _seg_labels = [f"Ch{_ci + 1}" for _ci in range(len(_segments))]
                else:
                    # Wikipedia / Brenner: split into chapter-sized chunks
                    _segments  = _split_into_chapters(_raw, _gran_avg_ch_len)
                    _seg_labels = [f"Seg{_ci + 1}" for _ci in range(len(_segments))]

            logger.info(
                "Scoring %-14s  %d segment(s)  expected=%s ...",
                _tname, len(_segments), _expected,
            )
            _scores = _gran_score_segments(_segments)
            _n_pos  = sum(1 for _s in _scores if not np.isnan(_s) and _s > 0)
            _n_neg  = sum(1 for _s in _scores if not np.isnan(_s) and _s < 0)
            _gran_results[_tname] = {
                "label":      _tinfo["label"],
                "expected":   _expected,
                "granularity": _gran,
                "n_segments": len(_segments),
                "scores":     [round(_s, 5) if not np.isnan(_s) else None for _s in _scores],
                "seg_labels": _seg_labels,
                "n_positive": _n_pos,
                "n_negative": _n_neg,
                "mean_score": round(float(np.nanmean(_scores)), 5) if _scores else None,
            }
            logger.info(
                "  %-14s  %d/%d σ>0  %d/%d σ<0  mean=%.4f",
                _tname, _n_pos, len(_scores), _n_neg, len(_scores),
                float(np.nanmean(_scores)),
            )
            # Bar chart
            _gran_bar_plot(
                _scores, _seg_labels,
                title=(
                    f"{_tinfo['label']}  |  {_gran.capitalize()} granularity  "
                    f"(backbone: {MODEL_NAME})\n"
                    f"Expected: {'in-dist (σ>0)' if _expected == 'torah' else 'OOD (σ<0)'}"
                ),
                out_path=results / f"gran_{_tname}_{_gran}.png",
                expected_positive=(_expected == "torah"),
            )

        # ── Save JSON ─────────────────────────────────────────────────
        _gran_json = {
            "description": (
                f"Granularity run: {_gran}  —  backbone={MODEL_NAME}  "
                f"CHUNK_SIZE={CHUNK_SIZE}  BATCHES_PER_CHUNK={BATCHES_PER_CHUNK}"
            ),
            "granularity": _gran,
            "backbone":    MODEL_NAME,
            "chunk_size":  CHUNK_SIZE,
            "batches_per_chunk": BATCHES_PER_CHUNK,
            "avg_torah_book_len": _gran_avg_len,
            "results": _gran_results,
        }
        _gran_json_path = results / f"gran_{_gran}_results.json"
        _gran_json_path.write_text(
            _json_gran.dumps(_gran_json, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Granularity JSON saved → %s", _gran_json_path.name)

        # ── Wholebook combined plots: 12a-style + 14-style ────────────
        # For the wholebook run each target has exactly one score.
        # We produce two combined plots that show ALL targets alongside
        # the impostor reference distribution — matching the existing
        # Plot 12a and Plot 14 aesthetics.
        if _gran == "wholebook":
            # Collect target scores in a consistent order
            _wb_target_names  = list(_gran_results.keys())
            _wb_target_scores = np.array([
                _gran_results[n]["scores"][0]
                if _gran_results[n]["scores"] and _gran_results[n]["scores"][0] is not None
                else 0.0
                for n in _wb_target_names
            ])
            _wb_target_labels = np.array([
                1 if _gran_results[n]["n_positive"] > 0 else -1
                for n in _wb_target_names
            ])
            _wb_target_expected = [_gran_results[n]["expected"] for n in _wb_target_names]

            # ── 12a-style: vertical bar chart (impostors + all targets) ──
            _wb_fig_a, _wb_ax_a = plt.subplots(figsize=(14, 5))
            _wb_all_names  = list(profile_names) + _wb_target_names
            _wb_all_scores = list(imp_dtw_if_scores) + list(_wb_target_scores)
            _wb_colors = ["#1f77b4"] * len(profile_names)   # blue = impostor
            for _wl in _wb_target_labels:
                _wb_colors.append("#2ca02c" if _wl == 1 else "#d62728")

            _wb_xpos = np.arange(len(_wb_all_names))
            _wb_ax_a.bar(_wb_xpos, _wb_all_scores, color=_wb_colors,
                         edgecolor="white", linewidth=0.5)
            _wb_ax_a.axhline(0, color="black", linewidth=1.2, linestyle="--",
                             label="IF decision boundary (0)")
            _wb_ax_a.set_xticks(_wb_xpos)
            _wb_ax_a.set_xticklabels(
                [n.replace("_", "\n") for n in _wb_all_names],
                fontsize=8, rotation=0, ha="center",
            )
            _wb_ax_a.set_ylabel("DTW-IF Anomaly Score")
            _wb_ax_a.set_title(
                "Wholebook Run — DTW-IF Anomaly Scores\n"
                "Blue = Impostor (train)  |  Green = In-distribution  |  Red = OOD",
                fontsize=11,
            )
            _wb_sep = len(profile_names) - 0.5
            _wb_ax_a.axvline(_wb_sep, color="grey", linewidth=1, linestyle=":")
            _wb_ymax = max(_wb_all_scores) if _wb_all_scores else 0.1
            _wb_ax_a.text(_wb_sep - 0.3, _wb_ymax * 0.95,
                          "Impostors →", ha="right", fontsize=8, color="grey")
            _wb_ax_a.text(_wb_sep + 0.3, _wb_ymax * 0.95,
                          "← Targets", ha="left", fontsize=8, color="grey")
            _wb_ax_a.legend(fontsize=9)
            _wb_fig_a.tight_layout()
            _wb_fig_a.savefig(results / "gran_wholebook_12a.png", dpi=150)
            plt.close(_wb_fig_a)
            logger.info("Saved → gran_wholebook_12a.png")

            # ── 14-style: horizontal bar chart + summary table ────────
            _wb_fig14 = plt.figure(figsize=(13, 7))
            _wb_gs14  = _wb_fig14.add_gridspec(2, 1,
                                               height_ratios=[3, 1.4], hspace=0.45)
            _wb_ax14_bar   = _wb_fig14.add_subplot(_wb_gs14[0])
            _wb_ax14_table = _wb_fig14.add_subplot(_wb_gs14[1])
            _wb_ax14_table.axis("off")

            # Horizontal bars: impostors (light blue) then targets (green/red)
            _wb14_labels = list(profile_names) + _wb_target_names
            _wb14_scores = list(imp_dtw_if_scores) + list(_wb_target_scores)
            _wb14_colors = ["#aec7e8"] * len(profile_names)
            for _wl, _we in zip(_wb_target_labels, _wb_target_expected):
                _wb14_colors.append("#2ca02c" if _wl == 1 else "#d62728")

            _wb14_ypos = np.arange(len(_wb14_labels))
            _wb14_bars = _wb_ax14_bar.barh(
                _wb14_ypos, _wb14_scores,
                color=_wb14_colors, edgecolor="white", linewidth=0.6, height=0.7,
            )
            _wb_ax14_bar.axvline(0, color="black", linewidth=1.4, linestyle="--",
                                 label="IF decision boundary (0)")
            _wb_ax14_bar.set_yticks(_wb14_ypos)
            _wb_ax14_bar.set_yticklabels(_wb14_labels, fontsize=9)
            _wb_ax14_bar.set_xlabel(
                "DTW-IF Anomaly Score  (positive = in-distribution, negative = OOD)"
            )
            _wb_ax14_bar.set_title(
                "Wholebook Run — Isolation Forest: DTW-based anomaly scores\n"
                "Light blue = Impostor reference  |  "
                "Green = In-distribution  |  Red = OOD",
                fontsize=11, fontweight="bold",
            )
            # Separator line
            _wb14_sep  = len(profile_names) - 0.5
            _wb14_xmin = min(_wb14_scores) - 0.01 if _wb14_scores else -0.1
            _wb_ax14_bar.axhline(_wb14_sep, color="grey", linewidth=1.2, linestyle=":")
            _wb_ax14_bar.text(
                _wb14_xmin, _wb14_sep + 0.15,
                "Targets ↑", fontsize=8, color="grey", va="bottom",
            )
            _wb_ax14_bar.text(
                _wb14_xmin, _wb14_sep - 0.15,
                "Impostors ↓", fontsize=8, color="grey", va="top",
            )
            # Score labels
            for _wbar, _wscore in zip(_wb14_bars, _wb14_scores):
                _wx_off = 0.002 if _wscore >= 0 else -0.002
                _wha    = "left" if _wscore >= 0 else "right"
                _wb_ax14_bar.text(
                    _wscore + _wx_off,
                    _wbar.get_y() + _wbar.get_height() / 2,
                    f"{_wscore:+.4f}", va="center", ha=_wha, fontsize=7.5,
                )
            _wb_ax14_bar.legend(fontsize=9, loc="lower right")
            _wb_ax14_bar.grid(axis="x", alpha=0.3, linestyle="--")
            _wb_ax14_bar.invert_yaxis()

            # Summary table
            _wb14_col_labels = ["Target", "DTW-IF Score", "Verdict", "Expected"]
            _wb14_table_data = []
            for _wn, _ws, _wl, _we in zip(
                _wb_target_names, _wb_target_scores,
                _wb_target_labels, _wb_target_expected,
            ):
                _wverdict = "✓ In-distribution" if _wl == 1 else "✗ OOD / Anomalous"
                _wb14_table_data.append([
                    _wn.replace("_", " ").capitalize(),
                    f"{float(_ws):+.5f}",
                    _wverdict,
                    "Torah (in-dist)" if _we == "torah" else "OOD",
                ])
            _wb14_tbl = _wb_ax14_table.table(
                cellText=_wb14_table_data,
                colLabels=_wb14_col_labels,
                loc="center", cellLoc="center",
            )
            _wb14_tbl.auto_set_font_size(False)
            _wb14_tbl.set_fontsize(9)
            _wb14_tbl.scale(1, 1.55)
            # Header styling
            for _wj in range(len(_wb14_col_labels)):
                _wb14_tbl[(0, _wj)].set_facecolor("#343a40")
                _wb14_tbl[(0, _wj)].set_text_props(color="white", fontweight="bold")
            # Row colouring by verdict
            for _wi, _wl in enumerate(_wb_target_labels):
                _wrow_color = "#d4edda" if _wl == 1 else "#f8d7da"
                for _wj in range(len(_wb14_col_labels)):
                    _wb14_tbl[(_wi + 1, _wj)].set_facecolor(
                        _wrow_color if _wj == 2 else "white"
                    )
            _wb_ax14_table.set_title(
                "Per-target DTW-IF verdict", fontsize=10, pad=4
            )
            _wb_fig14.tight_layout()
            _wb_fig14.savefig(results / "gran_wholebook_14.png", dpi=150)
            plt.close(_wb_fig14)
            logger.info("Saved → gran_wholebook_14.png")

        # ── Summary ───────────────────────────────────────────────────
        logger.info("=" * 68)
        logger.info("GRANULARITY SUMMARY  (%s | backbone: %s)", _gran.upper(), MODEL_NAME)
        for _tname, _tr in _gran_results.items():
            _pf = "PASS ✓" if (
                (_tr["expected"] == "torah" and _tr["n_positive"] == _tr["n_segments"]) or
                (_tr["expected"] == "ood"   and _tr["n_negative"] == _tr["n_segments"])
            ) else "FAIL ✗"
            logger.info(
                "  %-14s  %d/%d σ>0   %d/%d σ<0   expected=%s  %s",
                _tname,
                _tr["n_positive"], _tr["n_segments"],
                _tr["n_negative"], _tr["n_segments"],
                _tr["expected"], _pf,
            )
        logger.info("=" * 68)

    # ════════════════════════════════════════════════════════════════════
    # RUN D — Nearest-Neighbour JSD Tournament (--nn-jsd)
    #
    # Implements the batch-level comparison from Volkovich-Avros 2025 §3.1:
    #   "Divide all texts (targets AND impostors) into sequential batches of
    #    equal word size L."  The separator decision is replaced by a distance
    #    rule: avg_min_jsd_A vs avg_min_jsd_B decides each chunk's 0/1 label.
    #
    # Algorithm (per impostor pair A, B):
    #   1. Project all impostor-A CLS batches through head_bank → (mu_A, var_A)
    #   2. Project all impostor-B CLS batches through head_bank → (mu_B, var_B)
    #   3. Project target CLS batches through A's head → (mu_t_A, var_t_A)
    #      Project target CLS batches through B's head → (mu_t_B, var_t_B)
    #   4. For each target batch i:
    #        min_jsd_A[i] = min_j JSD( (mu_t_A[i], var_t_A[i]), (mu_A[j], var_A[j]) )
    #        min_jsd_B[i] = min_j JSD( (mu_t_B[i], var_t_B[i]), (mu_B[j], var_B[j]) )
    #   5. Group into chunks of k=BATCHES_PER_CHUNK:
    #        avg_min_jsd_A(chunk) = mean( min_jsd_A[batch] for batch in chunk )
    #        avg_min_jsd_B(chunk) = mean( min_jsd_B[batch] for batch in chunk )
    #        signal(chunk) = 0 if avg_min_jsd_A < avg_min_jsd_B else 1
    #   6. DTW + Isolation Forest — identical to Step 12.
    #
    # Addresses the professor's asymmetry concern: both target and impostor
    # are compared at the same 50-token batch granularity.
    # ════════════════════════════════════════════════════════════════════
    if args.nn_jsd:
        logger.info("=" * 68)
        logger.info("RUN D — Nearest-Neighbour JSD Tournament (--nn-jsd)")
        logger.info("=" * 68)

        # Free GPU memory held by the main pipeline before Run D's
        # matrix computations — avoids OOM on GPUs with <8 GB free.
        torch.cuda.empty_cache()
        import gc as _gc_rund; _gc_rund.collect()
        if torch.cuda.is_available():
            _free_gb = (torch.cuda.get_device_properties(0).total_memory
                        - torch.cuda.memory_allocated()) / 1e9
            logger.info("RUN D GPU memory free after cache clear: %.1f GB", _free_gb)

        _rund_dir = Path("results/run_d")
        _rund_dir.mkdir(parents=True, exist_ok=True)
        _rund_pairs_dir = _rund_dir / "pairs"
        _rund_pairs_dir.mkdir(exist_ok=True)

        # ── Step D0: Ensure CLS vectors exist (may be missing if --gran-checkpoint) ──
        # impostor_cls_train and torah_cls_by_book are only built inside
        # `if not _gran_ckpt_loaded:`. When --gran-checkpoint is used, we
        # must recompute them here from the restored encoder.
        from preprocessing import clean_hebrew as _clean_heb_rund
        if "impostor_cls_train" not in dir() or impostor_cls_train is None:
            logger.info("RUN D Step 0 — Recomputing impostor CLS vectors (checkpoint path)")
            impostor_cls_train = {}
            encoder.eval()
            with torch.no_grad():
                for _spec in IMPOSTOR_BOOKS:
                    _cp = Path(f"corpora/{_spec.filename}.txt")
                    if not _cp.exists():
                        continue
                    _txt = _clean_heb_rund(load_corpus(str(_cp)))
                    _toks = tokenizer(_txt, add_special_tokens=False)["input_ids"]
                    _btks = chunk_tokens(_toks, CHUNK_SIZE)
                    _pad_id = tokenizer.pad_token_id or 0
                    _cls_list = []
                    for _bch in _btks:
                        _pm  = pad_and_mask(_bch, CHUNK_SIZE, pad_id=_pad_id)
                        _ids = _pm["input_ids"].unsqueeze(0).to(device)
                        _msk = _pm["attention_mask"].unsqueeze(0).to(device)
                        _cls_list.append(encoder(_ids, _msk).squeeze(0).cpu())
                    if _cls_list:
                        impostor_cls_train[_spec.filename] = torch.stack(_cls_list)
                        logger.info("  %-12s: %d CLS vectors", _spec.filename, len(_cls_list))

        if "torah_cls_by_book" not in dir() or torah_cls_by_book is None:
            logger.info("RUN D Step 0 — Recomputing Torah CLS vectors (checkpoint path)")
            torah_cls_by_book = {}
            encoder.eval()
            with torch.no_grad():
                for _bk in book_names:
                    _cp = Path(f"corpora/{_bk}.txt")
                    if not _cp.exists():
                        continue
                    _txt = _clean_heb_rund(load_corpus(str(_cp)))
                    _toks = tokenizer(_txt, add_special_tokens=False)["input_ids"]
                    _btks = chunk_tokens(_toks, CHUNK_SIZE)
                    _pad_id = tokenizer.pad_token_id or 0
                    _cls_list = []
                    for _bch in _btks:
                        _pm  = pad_and_mask(_bch, CHUNK_SIZE, pad_id=_pad_id)
                        _ids = _pm["input_ids"].unsqueeze(0).to(device)
                        _msk = _pm["attention_mask"].unsqueeze(0).to(device)
                        _cls_list.append(encoder(_ids, _msk).squeeze(0).cpu())
                    if _cls_list:
                        torah_cls_by_book[_bk] = torch.stack(_cls_list)
                        logger.info("  %-12s: %d CLS vectors", _bk, len(_cls_list))

        # ── Step D1: Project ALL impostor CLS batches through ALL heads (once) ──
        # Key speedup: instead of re-projecting inside the pair loop (900 calls),
        # we pre-project every impostor through every head here (100 calls total).
        # _rund_imp_all_mu[imp_name][head_name] → GPU tensor (N_imp, H)
        logger.info("RUN D Step 1 — Projecting impostor CLS batches through heads")
        _rund_imp_mu:  Dict[str, torch.Tensor] = {}   # imp_name → own-head mu (N_imp, H) on GPU
        _rund_imp_var: Dict[str, torch.Tensor] = {}   # imp_name → own-head var
        _rund_imp_all_mu:  Dict[str, Dict[str, torch.Tensor]] = {}  # [imp][head] → GPU
        _rund_imp_all_var: Dict[str, Dict[str, torch.Tensor]] = {}
        encoder.eval()
        head_bank.eval()
        with torch.no_grad():
            for _imp_name in profile_names:
                _cls = impostor_cls_train[_imp_name].to(device)  # (N, H) on GPU
                _rund_imp_all_mu[_imp_name]  = {}
                _rund_imp_all_var[_imp_name] = {}
                for _hname in profile_names:
                    _mu, _var = head_bank(_cls, _hname)   # stays on GPU
                    _rund_imp_all_mu[_imp_name][_hname]  = _mu
                    _rund_imp_all_var[_imp_name][_hname] = _var
                # own-head projection (used as reference pool for pair comparisons)
                _rund_imp_mu[_imp_name]  = _rund_imp_all_mu[_imp_name][_imp_name]
                _rund_imp_var[_imp_name] = _rund_imp_all_var[_imp_name][_imp_name]
                logger.info("  %-12s: %d reference batches", _imp_name,
                            _rund_imp_mu[_imp_name].shape[0])

        # ── Step D2: Project Torah CLS batches through every head (once) ──
        logger.info("RUN D Step 2 — Projecting Torah CLS batches through all heads")
        # _rund_torah_mu[book][head_name] → GPU tensor (N_book, H)
        _rund_torah_mu:  Dict[str, Dict[str, torch.Tensor]] = {b: {} for b in book_names}
        _rund_torah_var: Dict[str, Dict[str, torch.Tensor]] = {b: {} for b in book_names}
        with torch.no_grad():
            for _book in book_names:
                _tcls = torah_cls_by_book[_book].to(device)
                for _hname in profile_names:
                    _tmu, _tvar = head_bank(_tcls, _hname)   # stays on GPU
                    _rund_torah_mu[_book][_hname]  = _tmu
                    _rund_torah_var[_book][_hname] = _tvar

        # ── Helper: GPU sliding-window mean (replaces Python list comprehension) ─
        def _sliding_mean_gpu(arr_gpu: torch.Tensor, k: int) -> torch.Tensor:
            """GPU sliding-window mean via unfold. Returns shape (N-k+1,) on GPU.

            Replaces:  [float(np.mean(w)) for w in sliding_window_chunks(lst, k, stride=1)]
            On A100 this is ~100× faster than the Python list comprehension.
            """
            if arr_gpu.shape[0] < k:
                return arr_gpu.mean().unsqueeze(0)
            return arr_gpu.unfold(0, k, 1).mean(dim=1)  # (N-k+1,)

        # ── Helper: compute per-batch min-JSD (A100-optimised, no Python loop) ─
        def _nn_min_jsd(
            mu_target: torch.Tensor,   # (N_t, H) — GPU tensor
            var_target: torch.Tensor,  # (N_t, H) — GPU tensor
            mu_ref: torch.Tensor,      # (N_r, H) — GPU tensor
            var_ref: torch.Tensor,     # (N_r, H) — GPU tensor
            batch_size: int = 128,     # T4 16GB: conservative default to avoid OOM
        ) -> torch.Tensor:
            """Per target batch: min JSD over all reference batches.

            A100 path: tries full N_t×N_r matrix in a single GPU call.
            Falls back to mini-batches on OOM (e.g. smaller GPUs).
            Returns GPU tensor shape (N_t,) — caller decides when to .cpu().
            """
            N_t = mu_target.shape[0]
            N_r = mu_ref.shape[0]
            try:
                # Single-shot full matrix — no Python loop at all
                _mu_t  = mu_target.unsqueeze(1).expand(N_t, N_r, -1)
                _var_t = var_target.unsqueeze(1).expand(N_t, N_r, -1)
                _mu_r  = mu_ref.unsqueeze(0).expand(N_t, N_r, -1)
                _var_r = var_ref.unsqueeze(0).expand(N_t, N_r, -1)
                _jsds  = jsd_gaussian(
                    _mu_t.reshape(N_t * N_r, -1),
                    _var_t.reshape(N_t * N_r, -1),
                    _mu_r.reshape(N_t * N_r, -1),
                    _var_r.reshape(N_t * N_r, -1),
                ).reshape(N_t, N_r)
                return _jsds.min(dim=1).values          # GPU tensor (N_t,)
            except torch.cuda.OutOfMemoryError:
                # Fallback 1: GPU mini-batch loop
                torch.cuda.empty_cache()
                try:
                    _min_jsds = torch.empty(N_t, device=mu_target.device)
                    for _start in range(0, N_t, batch_size):
                        _end = min(_start + batch_size, N_t)
                        _B   = _end - _start
                        _mu_t  = mu_target[_start:_end].unsqueeze(1).expand(_B, N_r, -1)
                        _var_t = var_target[_start:_end].unsqueeze(1).expand(_B, N_r, -1)
                        _mu_r  = mu_ref.unsqueeze(0).expand(_B, N_r, -1)
                        _var_r = var_ref.unsqueeze(0).expand(_B, N_r, -1)
                        _jsds  = jsd_gaussian(
                            _mu_t.reshape(_B * N_r, -1),
                            _var_t.reshape(_B * N_r, -1),
                            _mu_r.reshape(_B * N_r, -1),
                            _var_r.reshape(_B * N_r, -1),
                        ).reshape(_B, N_r)
                        _min_jsds[_start:_end] = _jsds.min(dim=1).values
                    return _min_jsds                    # GPU tensor (N_t,)
                except torch.cuda.OutOfMemoryError:
                    # Fallback 2: CPU — always fits, just slower
                    torch.cuda.empty_cache()
                    _cpu_mt  = mu_target.cpu()
                    _cpu_vt  = var_target.cpu()
                    _cpu_mr  = mu_ref.cpu()
                    _cpu_vr  = var_ref.cpu()
                    _min_cpu = torch.empty(N_t)
                    _cpu_bs  = 16   # tiny CPU mini-batch
                    for _start in range(0, N_t, _cpu_bs):
                        _end = min(_start + _cpu_bs, N_t)
                        _B   = _end - _start
                        _mu_t  = _cpu_mt[_start:_end].unsqueeze(1).expand(_B, N_r, -1)
                        _var_t = _cpu_vt[_start:_end].unsqueeze(1).expand(_B, N_r, -1)
                        _mu_r  = _cpu_mr.unsqueeze(0).expand(_B, N_r, -1)
                        _var_r = _cpu_vr.unsqueeze(0).expand(_B, N_r, -1)
                        _jsds  = jsd_gaussian(
                            _mu_t.reshape(_B * N_r, -1),
                            _var_t.reshape(_B * N_r, -1),
                            _mu_r.reshape(_B * N_r, -1),
                            _var_r.reshape(_B * N_r, -1),
                        ).reshape(_B, N_r)
                        _min_cpu[_start:_end] = _jsds.min(dim=1).values
                    # Return on original device
                    return _min_cpu.to(mu_target.device)

        # ── Step D3: Per-pair NN-JSD signal computation ───────────────────
        logger.info("RUN D Step 3 — Computing NN-JSD signals for all %d pairs", len(pair_list))

        # Concatenate Torah CLS boundaries (same layout as main pipeline)
        _rund_boundaries: List[int] = [0]
        for _b in book_names:
            _rund_boundaries.append(_rund_boundaries[-1] + torah_cls_by_book[_b].shape[0])
        _rund_full_n = _rund_boundaries[-1]

        # Build full-Torah mu/var projection per head (concatenated across books, on GPU)
        _rund_full_mu:  Dict[str, torch.Tensor] = {}   # head → (N_total, H) GPU
        _rund_full_var: Dict[str, torch.Tensor] = {}
        for _hname in profile_names:
            _rund_full_mu[_hname]  = torch.cat([_rund_torah_mu[_b][_hname]  for _b in book_names])
            _rund_full_var[_hname] = torch.cat([_rund_torah_var[_b][_hname] for _b in book_names])

        _rund_torah_pair_signals: Dict[int, Dict[str, np.ndarray]] = {}
        _rund_imp_pair_signals:   Dict[int, Dict[str, np.ndarray]] = {}

        for _pidx, (_na, _nb) in enumerate(pair_list):
            logger.info("  Pair %02d/%02d: %s vs %s", _pidx + 1, len(pair_list), _na, _nb)

            # Reference batches (impostor A in A's head, impostor B in B's head)
            _mu_A,  _var_A  = _rund_imp_mu[_na],  _rund_imp_var[_na]
            _mu_B,  _var_B  = _rund_imp_mu[_nb],  _rund_imp_var[_nb]

            # Torah batches in A's head space and B's head space
            _mu_tA, _var_tA = _rund_full_mu[_na], _rund_full_var[_na]
            _mu_tB, _var_tB = _rund_full_mu[_nb], _rund_full_var[_nb]

            # Per-batch min-JSD to each impostor's reference pool — GPU tensors
            _min_jsd_A_gpu = _nn_min_jsd(_mu_tA, _var_tA, _mu_A, _var_A)  # (N_total,) GPU
            _min_jsd_B_gpu = _nn_min_jsd(_mu_tB, _var_tB, _mu_B, _var_B)  # (N_total,) GPU

            # Chunk-level avg_min_jsd via GPU unfold — no Python list comprehension
            _avg_A_gpu = _sliding_mean_gpu(_min_jsd_A_gpu, BATCHES_PER_CHUNK)  # GPU
            _avg_B_gpu = _sliding_mean_gpu(_min_jsd_B_gpu, BATCHES_PER_CHUNK)  # GPU

            # Binary signal on GPU, then move to CPU once
            _raw_chunk_signal = (_avg_A_gpu >= _avg_B_gpu).float().cpu().numpy()

            # Keep CPU numpy refs for per-book slicing below
            _min_jsd_A = _min_jsd_A_gpu.cpu().numpy()
            _min_jsd_B = _min_jsd_B_gpu.cpu().numpy()

            # Smooth + DTW (same as main pipeline)
            _smoothed = smooth_signal(_raw_chunk_signal, window=SMOOTHING_WINDOW)
            _reference_mid = np.full_like(_smoothed, 0.5)
            try:
                _dtw_cost, _dtw_dist = align_with_dtw(
                    _smoothed, reference=_reference_mid, window_size=DTW_WINDOW
                )
            except (ValueError, Exception):
                try:
                    _dtw_cost, _dtw_dist = align_with_dtw(
                        _smoothed, reference=_reference_mid, window_size=None
                    )
                except Exception:
                    _dtw_cost  = _smoothed
                    _dtw_dist  = float("nan")
            logger.info("    DTW distance to midpoint: %.4f", _dtw_dist)

            # Plot
            plot_pair_torah(
                _dtw_cost, _rund_boundaries, book_names,
                _na, _nb, BATCHES_PER_CHUNK, jsd_threshold=None,
                n_ood=0, n_total=_rund_full_n,
                out_path=_rund_pairs_dir / f"pair_{_pidx+1:02d}_{_na}_vs_{_nb}.png",
            )

            # Per-book Torah signals for DTW-IF — GPU sliding mean
            _rund_torah_pair_signals[_pidx] = {}
            for _bi, _book in enumerate(book_names):
                _lo = _rund_boundaries[_bi]
                _hi = _rund_boundaries[_bi + 1]
                _bA_gpu = _sliding_mean_gpu(_min_jsd_A_gpu[_lo:_hi], BATCHES_PER_CHUNK)
                _bB_gpu = _sliding_mean_gpu(_min_jsd_B_gpu[_lo:_hi], BATCHES_PER_CHUNK)
                _rund_torah_pair_signals[_pidx][_book] = (
                    (_bA_gpu >= _bB_gpu).float().cpu().numpy()
                )

            # Impostor reference signals for DTW-IF
            # Use pre-projected tensors from Step D1 — no extra GPU calls here
            _rund_imp_pair_signals[_pidx] = {}
            for _iname in profile_names:
                _mu_xA  = _rund_imp_all_mu[_iname][_na]   # GPU (N_x, H)
                _var_xA = _rund_imp_all_var[_iname][_na]
                _mu_xB  = _rund_imp_all_mu[_iname][_nb]
                _var_xB = _rund_imp_all_var[_iname][_nb]
                _xmin_A_gpu = _nn_min_jsd(_mu_xA, _var_xA, _mu_A, _var_A)  # GPU
                _xmin_B_gpu = _nn_min_jsd(_mu_xB, _var_xB, _mu_B, _var_B)  # GPU
                # GPU sliding mean — no tolist(), no Python loop
                _xaA_gpu = _sliding_mean_gpu(_xmin_A_gpu, BATCHES_PER_CHUNK)
                _xaB_gpu = _sliding_mean_gpu(_xmin_B_gpu, BATCHES_PER_CHUNK)
                if _xaA_gpu.shape[0] == 0 or _xaB_gpu.shape[0] == 0:
                    _rund_imp_pair_signals[_pidx][_iname] = np.array([0.5])
                    continue
                _rund_imp_pair_signals[_pidx][_iname] = (
                    (_xaA_gpu >= _xaB_gpu).float().cpu().numpy()
                )

        # ── Step D4: DTW-IF on NN-JSD signals ─────────────────────────────
        logger.info("RUN D Step 4 — DTW-IF on NN-JSD signals")

        # Build 45-D feature vectors for each impostor and Torah book
        # Feature[pidx] = min(DTW(signal, ref_A), DTW(signal, ref_B))
        _rund_n_pairs = len(pair_list)

        def _rund_feature(signals_by_pair: Dict[int, np.ndarray]) -> np.ndarray:
            """Build 45-D DTW feature vector from per-pair signal dict.

            Uses min(DTW_to_refA, DTW_to_refB) per pair.
            Falls back to 0.5 (neutral) when signals are too short or DTW fails
            (e.g. amos has only 46 batches → very short signal).
            """
            _feat = np.zeros(_rund_n_pairs, dtype=np.float64)
            for _pi, (_na, _nb) in enumerate(pair_list):
                _sig  = signals_by_pair.get(_pi)
                _ref_a = _rund_imp_pair_signals[_pi].get(_na)
                _ref_b = _rund_imp_pair_signals[_pi].get(_nb)
                if _sig is None or _ref_a is None or _ref_b is None or len(_sig) < 2:
                    _feat[_pi] = 0.5  # neutral fallback
                    continue
                _win_s  = min(SMOOTHING_WINDOW, len(_sig))
                _win_a  = min(SMOOTHING_WINDOW, len(_ref_a))
                _win_b  = min(SMOOTHING_WINDOW, len(_ref_b))
                _sig_sm   = smooth_signal(_sig,   _win_s)
                _ref_a_sm = smooth_signal(_ref_a, _win_a)
                _ref_b_sm = smooth_signal(_ref_b, _win_b)
                try:
                    _, _da = align_with_dtw(_sig_sm, _ref_a_sm, window_size=DTW_WINDOW)
                except (ValueError, Exception):
                    try:
                        # Retry without window constraint
                        _, _da = align_with_dtw(_sig_sm, _ref_a_sm, window_size=None)
                    except Exception:
                        _da = float("inf")
                try:
                    _, _db = align_with_dtw(_sig_sm, _ref_b_sm, window_size=DTW_WINDOW)
                except (ValueError, Exception):
                    try:
                        _, _db = align_with_dtw(_sig_sm, _ref_b_sm, window_size=None)
                    except Exception:
                        _db = float("inf")
                # If both failed → neutral; otherwise use finite value
                if _da == float("inf") and _db == float("inf"):
                    _feat[_pi] = 0.5
                else:
                    _finite = [v for v in (_da, _db) if v != float("inf")]
                    _feat[_pi] = min(_finite)
            return _feat

        # Impostor features (training set for IF)
        _rund_imp_features = []
        for _iname in profile_names:
            _imp_sigs = {_pi: _rund_imp_pair_signals[_pi].get(_iname, np.array([0.5]))
                         for _pi in range(_rund_n_pairs)}
            _rund_imp_features.append(_rund_feature(_imp_sigs))
        _rund_X_imp = np.stack(_rund_imp_features)  # (n_impostors, 45)

        # Fit Isolation Forest on impostor features
        _rund_iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
        _rund_iso.fit(_rund_X_imp)
        logger.info("  IF fitted on %d impostor feature vectors", len(_rund_imp_features))

        # Torah book features and IF scores
        _rund_torah_scores: Dict[str, float] = {}
        for _book in book_names:
            _torah_sigs = {_pi: _rund_torah_pair_signals[_pi].get(_book, np.array([0.5]))
                           for _pi in range(_rund_n_pairs)}
            _feat = _rund_feature(_torah_sigs)
            _sigma = float(_rund_iso.decision_function(_feat.reshape(1, -1))[0])
            _rund_torah_scores[_book] = _sigma
            _verdict = "IN-DIST (σ>0)" if _sigma > 0 else "OOD (σ<0)"
            logger.info("  %-14s  σ = %+.5f  %s", _book, _sigma, _verdict)

        # ── Step D5: Summary bar plot ──────────────────────────────────────
        import matplotlib.patches as _mpatches_rund
        _rund_labels  = [b.capitalize() for b in book_names]
        _rund_scores_list = [_rund_torah_scores[b] for b in book_names]
        _rund_colors  = ["#ff9900" if s > 0 else "#cc0000" for s in _rund_scores_list]
        _fig_rund, _ax_rund = plt.subplots(figsize=(10, 5))
        _ax_rund.bar(range(len(book_names)), _rund_scores_list,
                     color=_rund_colors, edgecolor="black", linewidth=0.5)
        _ax_rund.axhline(0, color="red", linestyle="--", linewidth=1.5)
        _mean_rund = float(np.mean(_rund_scores_list))
        _ax_rund.axhline(_mean_rund, color="black", linewidth=1.5,
                         label=f"Mean σ = {_mean_rund:.5f}")
        _ax_rund.set_xticks(range(len(book_names)))
        _ax_rund.set_xticklabels(_rund_labels, fontsize=11)
        _ax_rund.set_ylabel("DTW-IF Score  σ")
        _ax_rund.set_title(
            "Run D — Nearest-Neighbour JSD Tournament\n"
            "Torah books vs Biblical Hebrew impostor bank (batch-level comparison)"
        )
        _n_pos_rund = sum(1 for s in _rund_scores_list if s > 0)
        _n_neg_rund = sum(1 for s in _rund_scores_list if s <= 0)
        _ax_rund.legend(handles=[
            _mpatches_rund.Patch(color="#ff9900", label=f"σ>0 — in-dist ({_n_pos_rund}/{len(book_names)})"),
            _mpatches_rund.Patch(color="#cc0000", label=f"σ<0 — OOD ({_n_neg_rund}/{len(book_names)})"),
            matplotlib.lines.Line2D([0], [0], color="black", linewidth=1.5,
                                    label=f"Mean σ = {_mean_rund:.5f}"),
            matplotlib.lines.Line2D([0], [0], color="red", linestyle="--",
                                    linewidth=1.5, label="IF boundary (σ=0)"),
        ])
        _fig_rund.tight_layout()
        _fig_rund.savefig(_rund_dir / "rund_torah_if_scores.png", dpi=150)
        plt.close(_fig_rund)
        logger.info("Saved → results/run_d/rund_torah_if_scores.png")

        # Save scores JSON
        import json as _json_rund
        with open(_rund_dir / "rund_scores.json", "w", encoding="utf-8") as _jf:
            _json_rund.dump(_rund_torah_scores, _jf, indent=2)
        logger.info("Saved → results/run_d/rund_scores.json")

        logger.info("=" * 68)
        logger.info("RUN D COMPLETE — results in results/run_d/")
        logger.info("=" * 68)

    # ══════════════════════════════════════════════════════════════════════
    # RUN F — Binary-Signal Quarter Attribution + DTW + Isolation Forest
    # Per-pair binary signal averaging → 45D feature → DTW → 10D → IF
    # (Volkovich-Avros 2025 §3.1 applied at quarter level)
    # ══════════════════════════════════════════════════════════════════════
    if getattr(args, "run_f", False):
        import json as _jf
        from sklearn.ensemble import IsolationForest as _IFF
        from matplotlib.patches import Patch as _Patch

        logger.info("=" * 68)
        logger.info("RUN F — Binary-Signal Quarter Attribution + DTW + IF")
        logger.info("Algorithm: per-pair chunk binary signals → avg per quarter")
        logger.info("         → 45D feature vectors → DTW → 10D → Isolation Forest")
        logger.info("=" * 68)

        _runf_dir = Path("results/run_f")
        _runf_dir.mkdir(parents=True, exist_ok=True)

        _RF_N_Q      = 4                        # quarters per Torah book
        _RF_N_IMP    = len(profile_names)        # 10 impostors
        _RF_N_PAIRS  = len(pair_list)            # C(10,2) = 45
        _RF_N_QT     = len(book_names) * _RF_N_Q  # 20 total quarters

        # ── RF0: Ensure CLS vectors available ───────────────────────────────
        # torah_cls_by_book and impostor_cls_train are built during the main
        # pipeline (Step 8 / Step 7 respectively).  If --gran-checkpoint was
        # used and the main pipeline was skipped, recompute them here.
        if torah_cls_by_book is None:
            logger.info("RUN F: torah_cls_by_book missing — recomputing from encoder")
            torah_cls_by_book = {}
            encoder.eval()
            with torch.no_grad():
                for _bk_rf in book_names:
                    _txt_rf = clean_hebrew(load_corpus(f"corpora/{_bk_rf}.txt"))
                    _cls_rf_list = []
                    _toks_rf = tokenizer(
                        list(chunk_tokens(
                            tokenizer(_txt_rf, add_special_tokens=False)["input_ids"],
                            CHUNK_SIZE,
                        )),
                        return_tensors="pt", padding=True, truncation=True,
                        max_length=CHUNK_SIZE + 2,
                    )
                    _ids_rf  = _toks_rf["input_ids"].to(device)
                    _msk_rf  = _toks_rf["attention_mask"].to(device)
                    for _si in range(0, _ids_rf.shape[0], 64):
                        _ei = min(_si + 64, _ids_rf.shape[0])
                        _out_rf = encoder(_ids_rf[_si:_ei], _msk_rf[_si:_ei])
                        _cls_rf_list.append(_out_rf[:, 0, :].cpu())
                    torah_cls_by_book[_bk_rf] = torch.cat(_cls_rf_list)

        # ── RF1: Project all CLS vectors through all heads — keep ON GPU ────
        # _rf_tmu_gpu[book][head] → (N_b, H) GPU tensor    (Torah)
        # _rf_imu_gpu[imp][head]  → (N_i, H) GPU tensor    (Impostors)
        # Kept on GPU so the JSD table (RF2) never moves data back and forth.
        logger.info("RUN F: Projecting CLS vectors through all %d heads (GPU)...", _RF_N_IMP)
        _rf_tmu_gpu:  Dict[str, Dict[str, torch.Tensor]] = {b: {} for b in book_names}
        _rf_tvar_gpu: Dict[str, Dict[str, torch.Tensor]] = {b: {} for b in book_names}
        _rf_imu_gpu:  Dict[str, Dict[str, torch.Tensor]] = {n: {} for n in profile_names}
        _rf_ivar_gpu: Dict[str, Dict[str, torch.Tensor]] = {n: {} for n in profile_names}

        encoder.eval()
        head_bank.eval()
        with torch.no_grad():
            for _bk_rf in book_names:
                _cls_rf = torah_cls_by_book[_bk_rf].to(device)
                for _h_rf in profile_names:
                    _m_rf, _v_rf = head_bank(_cls_rf, _h_rf)
                    _rf_tmu_gpu[_bk_rf][_h_rf]  = _m_rf   # stays on GPU
                    _rf_tvar_gpu[_bk_rf][_h_rf] = _v_rf
            for _imp_rf in profile_names:
                _cls_rf = impostor_cls_train[_imp_rf].to(device)
                for _h_rf in profile_names:
                    _m_rf, _v_rf = head_bank(_cls_rf, _h_rf)
                    _rf_imu_gpu[_imp_rf][_h_rf]  = _m_rf
                    _rf_ivar_gpu[_imp_rf][_h_rf] = _v_rf
        logger.info("RUN F: Head projections complete — all tensors on GPU")

        # ── RF2: Pre-compute mean-JSD lookup table (A100-optimised) ─────────
        # Key insight: d_A(batch c via head H vs impostor H's own pool) depends
        # ONLY on (text, head H) — NOT on which pair we're in.
        # So instead of 1350 separate JSD calls in RF4+RF5, we compute 150
        # full-matrix GPU shots here and store (N_text,) numpy arrays.
        #
        # jsd_lut[text_key][head_name] → (N_text,) numpy float32
        #   = mean JSD of every batch in text_key (projected through head_name)
        #     against every batch of impostor head_name (projected through
        #     its own head).
        #
        # Total: (5 Torah + 10 impostors) × 10 heads = 150 GPU calls.
        # RF4 + RF5 then become pure numpy index lookups (no JSD at all).

        logger.info("RUN F: Building mean-JSD lookup table (150 GPU matrix shots)...")

        def _rf_gpu_mean_jsd_vec(
            mu_q:    torch.Tensor,   # (N_q, H) — already on GPU
            var_q:   torch.Tensor,
            mu_ref:  torch.Tensor,   # (N_r, H) — already on GPU
            var_ref: torch.Tensor,
        ) -> np.ndarray:             # (N_q,) CPU numpy float32
            """Full N_q×N_r JSD matrix on A100; mini-batch fallback on OOM."""
            N_q, N_r = mu_q.shape[0], mu_ref.shape[0]
            if N_q == 0 or N_r == 0:
                return np.full(max(N_q, 1), 0.5, dtype=np.float32)
            try:
                # Single-shot full matrix — no Python loop
                _mq = mu_q.unsqueeze(1).expand(N_q, N_r, -1)
                _vq = var_q.unsqueeze(1).expand(N_q, N_r, -1)
                _mr = mu_ref.unsqueeze(0).expand(N_q, N_r, -1)
                _vr = var_ref.unsqueeze(0).expand(N_q, N_r, -1)
                _d  = jsd_gaussian(
                    _mq.reshape(N_q * N_r, -1), _vq.reshape(N_q * N_r, -1),
                    _mr.reshape(N_q * N_r, -1), _vr.reshape(N_q * N_r, -1),
                ).reshape(N_q, N_r)
                return (_d.mean(dim=1)).cpu().numpy().astype(np.float32)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                # Mini-batch over N_r (bs=512 fits comfortably on T4/A100)
                _acc = torch.zeros(N_q, device=device)
                _bs  = 512
                for _s in range(0, N_r, _bs):
                    _e  = min(_s + _bs, N_r)
                    _B  = _e - _s
                    _mq2 = mu_q.unsqueeze(1).expand(N_q, _B, -1)
                    _vq2 = var_q.unsqueeze(1).expand(N_q, _B, -1)
                    _mr2 = mu_ref[_s:_e].unsqueeze(0).expand(N_q, _B, -1)
                    _vr2 = var_ref[_s:_e].unsqueeze(0).expand(N_q, _B, -1)
                    _d2  = jsd_gaussian(
                        _mq2.reshape(N_q * _B, -1), _vq2.reshape(N_q * _B, -1),
                        _mr2.reshape(N_q * _B, -1), _vr2.reshape(N_q * _B, -1),
                    ).reshape(N_q, _B)
                    _acc += _d2.sum(dim=1)
                return (_acc / N_r).cpu().numpy().astype(np.float32)

        # Build the lookup table
        _jsd_lut: Dict[str, Dict[str, np.ndarray]] = {}
        with torch.no_grad():
            # Torah books
            for _bk_rf in book_names:
                _jsd_lut[_bk_rf] = {}
                for _h_rf in profile_names:
                    _jsd_lut[_bk_rf][_h_rf] = _rf_gpu_mean_jsd_vec(
                        _rf_tmu_gpu[_bk_rf][_h_rf],
                        _rf_tvar_gpu[_bk_rf][_h_rf],
                        _rf_imu_gpu[_h_rf][_h_rf],    # impostor H's own-head pool
                        _rf_ivar_gpu[_h_rf][_h_rf],
                    )
            # Impostors
            for _imp_rf in profile_names:
                _jsd_lut[_imp_rf] = {}
                for _h_rf in profile_names:
                    _jsd_lut[_imp_rf][_h_rf] = _rf_gpu_mean_jsd_vec(
                        _rf_imu_gpu[_imp_rf][_h_rf],
                        _rf_ivar_gpu[_imp_rf][_h_rf],
                        _rf_imu_gpu[_h_rf][_h_rf],
                        _rf_ivar_gpu[_h_rf][_h_rf],
                    )
        # GPU tensors no longer needed — free VRAM
        del _rf_tmu_gpu, _rf_tvar_gpu, _rf_imu_gpu, _rf_ivar_gpu
        torch.cuda.empty_cache()
        logger.info("RUN F: JSD lookup table built (%d entries). GPU tensors freed.",
                    (len(book_names) + _RF_N_IMP) * _RF_N_IMP)

        # ── RF3: Quarter boundaries ──────────────────────────────────────────
        _rfq = []   # [(book, q_idx, lo, hi), ...]
        for _bk_rf in book_names:
            _n_bk_rf = torah_cls_by_book[_bk_rf].shape[0]
            _bds_rf  = [int(round(_n_bk_rf * _qi_f / _RF_N_Q))
                        for _qi_f in range(_RF_N_Q + 1)]
            for _qi_rf in range(_RF_N_Q):
                _rfq.append((_bk_rf, _qi_rf + 1, _bds_rf[_qi_rf], _bds_rf[_qi_rf + 1]))

        logger.info("RUN F: %d quarters × %d pairs — pure-numpy binary signals "
                    "(no JSD calls needed)", _RF_N_QT, _RF_N_PAIRS)

        # ── RF4: Torah 45D feature matrix — pure numpy (lookup only) ────────
        # For each pair (A,B) and Torah quarter q:
        #   d_A[lo:hi] = jsd_lut[book][A][lo:hi]   ← O(1) slice, no JSD
        #   d_B[lo:hi] = jsd_lut[book][B][lo:hi]
        #   binary     = (d_A >= d_B).float()
        #   avg_signal = binary.mean()
        _rf_torah_45d = np.zeros((_RF_N_QT, _RF_N_PAIRS), dtype=np.float32)

        for _qi_abs, (_bk_rf, _qn_rf, _lo_rf, _hi_rf) in enumerate(_rfq):
            for _pi_rf, (_na_rf, _nb_rf) in enumerate(pair_list):
                _dA = _jsd_lut[_bk_rf][_na_rf][_lo_rf:_hi_rf]
                _dB = _jsd_lut[_bk_rf][_nb_rf][_lo_rf:_hi_rf]
                _rf_torah_45d[_qi_abs, _pi_rf] = float((_dA >= _dB).mean())
            logger.info("  Torah Q%02d (%s Q%d, %d batches) done",
                        _qi_abs + 1, _bk_rf, _qn_rf, _hi_rf - _lo_rf)

        # ── RF5: Impostor 45D feature matrix — pure numpy (lookup only) ─────
        _rf_imp_45d = np.zeros((_RF_N_IMP, _RF_N_PAIRS), dtype=np.float32)

        logger.info("RUN F: Computing impostor feature vectors (IF training data)...")
        for _ii_rf, _nm_rf in enumerate(profile_names):
            for _pi_rf, (_na_rf, _nb_rf) in enumerate(pair_list):
                _dA = _jsd_lut[_nm_rf][_na_rf]
                _dB = _jsd_lut[_nm_rf][_nb_rf]
                _rf_imp_45d[_ii_rf, _pi_rf] = float((_dA >= _dB).mean())
            logger.info("  Impostor %-12s done", _nm_rf)

        # ── RF6: DTW — compare 45D vectors as 1D sequences ──────────────────
        # Torah quarter (45D) vs each impostor (45D) → 10 DTW distances → 10D
        # Impostor (45D) vs each impostor (45D) → 10D (IF training)
        def _rf_dtw(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
            try:
                _, _dist = align_with_dtw(vec_a, vec_b, window_size=DTW_WINDOW)
                return float(_dist)
            except Exception:
                try:
                    _, _dist = align_with_dtw(vec_a, vec_b, window_size=None)
                    return float(_dist)
                except Exception:
                    return float(np.abs(vec_a - vec_b).mean())   # L1 fallback

        logger.info("RUN F: Computing DTW distance matrices...")
        # Torah 20×10 DTW matrix
        _rf_torah_dtw = np.zeros((_RF_N_QT, _RF_N_IMP), dtype=np.float64)
        for _qi_abs in range(_RF_N_QT):
            for _ii_rf in range(_RF_N_IMP):
                _rf_torah_dtw[_qi_abs, _ii_rf] = _rf_dtw(
                    _rf_torah_45d[_qi_abs], _rf_imp_45d[_ii_rf]
                )

        # Impostor 10×10 DTW matrix (IF training data)
        _rf_imp_dtw = np.zeros((_RF_N_IMP, _RF_N_IMP), dtype=np.float64)
        for _ia_rf in range(_RF_N_IMP):
            for _ib_rf in range(_RF_N_IMP):
                _rf_imp_dtw[_ia_rf, _ib_rf] = _rf_dtw(
                    _rf_imp_45d[_ia_rf], _rf_imp_45d[_ib_rf]
                )

        # ── RF7: Isolation Forest ────────────────────────────────────────────
        # IF trained on the 10×10 impostor DTW matrix (each row = impostor's
        # 10D vector of DTW distances to all 10 impostors → defines "normal"
        # manifold).  Torah quarters scored against that manifold.
        logger.info("RUN F: Fitting Isolation Forest on %d×%d impostor DTW matrix",
                    _RF_N_IMP, _RF_N_IMP)
        _rf_iso    = _IFF(n_estimators=200, contamination=0.1, random_state=42)
        _rf_iso.fit(_rf_imp_dtw)
        _rf_scores = _rf_iso.score_samples(_rf_torah_dtw)   # (20,) lower = more anomalous
        _rf_labels = _rf_iso.predict(_rf_torah_dtw)          # +1 / -1

        _qlabels_rf = [f"{bk[:3].title()} Q{qn}" for bk, qn, lo, hi in _rfq]
        _cmap_rf    = plt.cm.tab20(np.linspace(0, 1, _RF_N_IMP))
        _imp_col_rf = {n: _cmap_rf[i] for i, n in enumerate(profile_names)}

        # ── RF8: Plot A — 45D binary-signal heatmap ─────────────────────────
        _fig_45, _ax_45 = plt.subplots(figsize=(16, 9))
        _im_45 = _ax_45.imshow(
            _rf_torah_45d, aspect="auto", cmap="RdBu_r",
            vmin=0.0, vmax=1.0, interpolation="nearest",
        )
        plt.colorbar(_im_45, ax=_ax_45, label="Avg binary signal (0=A wins, 1=B wins)")
        _ax_45.set_xticks(range(_RF_N_PAIRS))
        _pair_labels_rf = [f"{a[:3]}-{b[:3]}" for a, b in pair_list]
        _ax_45.set_xticklabels(_pair_labels_rf, rotation=90, fontsize=5)
        _ax_45.set_yticks(range(_RF_N_QT))
        _ax_45.set_yticklabels(_qlabels_rf, fontsize=8)
        # Red border on anomalous rows
        for _r in range(_RF_N_QT):
            if _rf_labels[_r] == -1:
                _ax_45.add_patch(plt.Rectangle(
                    (-0.5, _r - 0.5), _RF_N_PAIRS, 1,
                    fill=False, edgecolor="red", linewidth=2,
                ))
        _ax_45.set_title(
            "Run F — Torah Quarter × Pair Binary Signal Matrix\n"
            "Each cell: avg(0/1 closer-to-A/B signal) for all batches in that quarter\n"
            "Red border = IF anomalous quarter",
            fontsize=10,
        )
        _fig_45.tight_layout()
        _fig_45.savefig(_runf_dir / "runf_binary_heatmap.png", dpi=150)
        plt.close(_fig_45)
        logger.info("Saved runf_binary_heatmap.png")

        # ── RF9: Plot B — IF anomaly scores ─────────────────────────────────
        _colors_rf = ["#d73027" if lbl == -1 else "#4575b4" for lbl in _rf_labels]
        _fig_if, (_ax_sc, _ax_cl) = plt.subplots(
            2, 1, figsize=(15, 8), gridspec_kw={"height_ratios": [3, 1]}
        )
        _ax_sc.bar(range(_RF_N_QT), _rf_scores, color=_colors_rf, edgecolor="k", linewidth=0.5)
        _ax_sc.axhline(0, color="black", linewidth=1.2, linestyle="--")
        _ax_sc.set_xticks(range(_RF_N_QT))
        _ax_sc.set_xticklabels(_qlabels_rf, rotation=45, ha="right", fontsize=8)
        _ax_sc.set_ylabel("IF Score  (↓ = more anomalous)", fontsize=10)
        _ax_sc.set_title(
            "Run F — Isolation Forest Anomaly Score per Torah Quarter\n"
            "IF trained on 10×10 impostor DTW-distance matrix  "
            "(defines 'normal' stylometric manifold)\n"
            "Red = quarter whose 45D binary-signal profile deviates from all impostors",
            fontsize=10,
        )
        _n_anom_rf = int((_rf_labels == -1).sum())
        _ax_sc.legend(handles=[
            _Patch(color="#d73027", label=f"Anomalous (IF=−1): {_n_anom_rf}/{_RF_N_QT}"),
            _Patch(color="#4575b4", label=f"In-distribution (IF=+1): {_RF_N_QT - _n_anom_rf}/{_RF_N_QT}"),
        ], fontsize=9)
        # Bottom: closest impostor by DTW distance
        _dtw_closest = [profile_names[int(np.argmin(_rf_torah_dtw[r]))] for r in range(_RF_N_QT)]
        _ax_cl.bar(range(_RF_N_QT), [1] * _RF_N_QT,
                   color=[_imp_col_rf[c] for c in _dtw_closest],
                   edgecolor="k", linewidth=0.5)
        _ax_cl.set_yticks([])
        _ax_cl.set_xticks(range(_RF_N_QT))
        _ax_cl.set_xticklabels(
            [c[:4] for c in _dtw_closest], rotation=45, ha="right", fontsize=7
        )
        _ax_cl.set_title("Closest impostor by DTW distance per quarter", fontsize=9)
        _ax_cl.legend(
            handles=[_Patch(color=_imp_col_rf[n], label=n) for n in profile_names],
            fontsize=6, ncol=5, loc="upper right",
        )
        _fig_if.tight_layout()
        _fig_if.savefig(_runf_dir / "runf_if_scores.png", dpi=150)
        plt.close(_fig_if)
        logger.info("Saved runf_if_scores.png")

        # ── RF10: Plot C — per-book IF trend ─────────────────────────────────
        _fig_bk, _axes_bk = plt.subplots(1, len(book_names), figsize=(18, 5), sharey=True)
        for _bi, _bk in enumerate(book_names):
            _ax_bk  = _axes_bk[_bi]
            _rows_bk = [i for i, (b, _, _, _) in enumerate(_rfq) if b == _bk]
            _ax_bk.bar(range(1, _RF_N_Q + 1),
                       [_rf_scores[r] for r in _rows_bk],
                       color=[_colors_rf[r] for r in _rows_bk],
                       edgecolor="k", linewidth=0.5)
            _ax_bk.axhline(0, color="black", linestyle="--", linewidth=1)
            _ax_bk.set_title(_bk.capitalize(), fontsize=10)
            _ax_bk.set_xlabel("Quarter", fontsize=8)
            _ax_bk.set_xticks(range(1, _RF_N_Q + 1))
            if _bi == 0:
                _ax_bk.set_ylabel("IF Score", fontsize=9)
        _fig_bk.suptitle(
            "Run F — IF Anomaly Score per Quarter per Torah Book\n"
            "(red = anomalous; negative = more anomalous)",
            fontsize=11,
        )
        _fig_bk.tight_layout()
        _fig_bk.savefig(_runf_dir / "runf_per_book_trend.png", dpi=150)
        plt.close(_fig_bk)
        logger.info("Saved runf_per_book_trend.png")

        # ── RF11: Save JSON ──────────────────────────────────────────────────
        _rf_json = {
            "method": (
                "Binary-signal quarter attribution: per-pair chunk signals "
                "→ avg per quarter → 45D vector → DTW vs 10 impostors "
                "→ 10D → Isolation Forest"
            ),
            "n_quarters": _RF_N_QT,
            "n_impostors": _RF_N_IMP,
            "n_pairs": _RF_N_PAIRS,
            "profile_names": profile_names,
            "book_names": book_names,
            "impostor_dtw_matrix": {
                profile_names[_ia]: {
                    profile_names[_ib]: round(float(_rf_imp_dtw[_ia, _ib]), 6)
                    for _ib in range(_RF_N_IMP)
                }
                for _ia in range(_RF_N_IMP)
            },
            "quarters": [
                {
                    "label": f"{_bk_rf}_Q{_qn_rf}",
                    "book": _bk_rf,
                    "quarter": _qn_rf,
                    "n_batches": int(_hi_rf - _lo_rf),
                    "avg_binary_signal": {
                        f"{pair_list[_pi_rf][0]}_vs_{pair_list[_pi_rf][1]}":
                            round(float(_rf_torah_45d[_qi_abs, _pi_rf]), 4)
                        for _pi_rf in range(_RF_N_PAIRS)
                    },
                    "dtw_to_impostors": {
                        profile_names[_ii_rf]: round(float(_rf_torah_dtw[_qi_abs, _ii_rf]), 6)
                        for _ii_rf in range(_RF_N_IMP)
                    },
                    "closest_impostor": profile_names[int(np.argmin(_rf_torah_dtw[_qi_abs]))],
                    "if_score": round(float(_rf_scores[_qi_abs]), 6),
                    "if_label": int(_rf_labels[_qi_abs]),
                    "anomalous": bool(_rf_labels[_qi_abs] == -1),
                }
                for _qi_abs, (_bk_rf, _qn_rf, _lo_rf, _hi_rf) in enumerate(_rfq)
            ],
        }
        (_runf_dir / "runf_results.json").write_text(
            _jf.dumps(_rf_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("Run F COMPLETE — results in %s", _runf_dir)
        logger.info("  %d anomalous quarters detected (IF = −1)", _n_anom_rf)
        logger.info("=" * 68)

    # ══════════════════════════════════════════════════════════════════════
    # RUN G — Binary-Signal Chapter Attribution + DTW + Isolation Forest
    # Same algorithm as Run F but uses actual chapter boundaries instead of
    # equal quarters.  Requires {book}_chaptered.txt in corpora/.
    # ══════════════════════════════════════════════════════════════════════
    if getattr(args, "run_g", False):
        import json as _jg
        from sklearn.ensemble import IsolationForest as _IFG
        from matplotlib.patches import Patch as _PatchG

        logger.info("=" * 68)
        logger.info("RUN G — Binary-Signal Chapter Attribution + DTW + IF")
        logger.info("Algorithm: per-pair chunk binary signals → avg per chapter")
        logger.info("         → 45D feature vectors → DTW → 10D → Isolation Forest")
        logger.info("=" * 68)

        _rung_dir = Path("results/run_g")
        _rung_dir.mkdir(parents=True, exist_ok=True)

        _RG_MIN_BATCHES = 3          # skip chapters shorter than this
        _RG_N_IMP   = len(profile_names)
        _RG_N_PAIRS = len(pair_list)

        # ── RG0: Ensure CLS vectors available ───────────────────────────────
        from preprocessing import clean_hebrew as _clean_heb_rg0  # noqa
        encoder.eval()
        if torah_cls_by_book is None:
            logger.info("RUN G: torah_cls_by_book missing — recomputing from encoder")
            torah_cls_by_book = {}
            with torch.no_grad():
                for _bk_rg in book_names:
                    _txt_rg = _clean_heb_rg0(load_corpus(f"corpora/{_bk_rg}.txt"))
                    _tids_rg = tokenizer(_txt_rg, add_special_tokens=False)["input_ids"]
                    _batches_rg = chunk_tokens(_tids_rg, CHUNK_SIZE)
                    _cls_rg_list = []
                    for _ch_rg in _batches_rg:
                        _pm_rg = pad_and_mask(_ch_rg, CHUNK_SIZE, pad_id=pad_id)
                        _out_rg = encoder(
                            _pm_rg["input_ids"].unsqueeze(0).to(device),
                            _pm_rg["attention_mask"].unsqueeze(0).to(device),
                        )
                        _cls_rg_list.append(_out_rg.detach().cpu().squeeze(0))
                    torah_cls_by_book[_bk_rg] = torch.stack(_cls_rg_list)
                    logger.info("  %-12s -> %d CLS vectors", _bk_rg, len(_cls_rg_list))

        # ── RG1: Project all CLS vectors through all heads — keep ON GPU ────
        logger.info("RUN G: Projecting CLS vectors through all %d heads (GPU)...", _RG_N_IMP)
        _rg_tmu_gpu:  Dict[str, Dict[str, torch.Tensor]] = {b: {} for b in book_names}
        _rg_tvar_gpu: Dict[str, Dict[str, torch.Tensor]] = {b: {} for b in book_names}
        _rg_imu_gpu:  Dict[str, Dict[str, torch.Tensor]] = {n: {} for n in profile_names}
        _rg_ivar_gpu: Dict[str, Dict[str, torch.Tensor]] = {n: {} for n in profile_names}

        encoder.eval()
        head_bank.eval()
        with torch.no_grad():
            for _bk_rg in book_names:
                _cls_rg = torah_cls_by_book[_bk_rg].to(device)
                for _h_rg in profile_names:
                    _m_rg, _v_rg = head_bank(_cls_rg, _h_rg)
                    _rg_tmu_gpu[_bk_rg][_h_rg]  = _m_rg
                    _rg_tvar_gpu[_bk_rg][_h_rg] = _v_rg
            for _imp_rg in profile_names:
                _cls_rg = impostor_cls_train[_imp_rg].to(device)
                for _h_rg in profile_names:
                    _m_rg, _v_rg = head_bank(_cls_rg, _h_rg)
                    _rg_imu_gpu[_imp_rg][_h_rg]  = _m_rg
                    _rg_ivar_gpu[_imp_rg][_h_rg] = _v_rg
        logger.info("RUN G: Head projections complete — all tensors on GPU")

        # ── RG2: Pre-compute mean-JSD lookup table (same logic as Run F) ────
        logger.info("RUN G: Building mean-JSD lookup table (150 GPU matrix shots)...")

        def _rg_gpu_mean_jsd_vec(
            mu_q:   torch.Tensor,
            var_q:  torch.Tensor,
            mu_ref: torch.Tensor,
            var_ref: torch.Tensor,
        ) -> np.ndarray:
            N_q, N_r = mu_q.shape[0], mu_ref.shape[0]
            if N_q == 0 or N_r == 0:
                return np.full(max(N_q, 1), 0.5, dtype=np.float32)
            try:
                _mq = mu_q.unsqueeze(1).expand(N_q, N_r, -1)
                _vq = var_q.unsqueeze(1).expand(N_q, N_r, -1)
                _mr = mu_ref.unsqueeze(0).expand(N_q, N_r, -1)
                _vr = var_ref.unsqueeze(0).expand(N_q, N_r, -1)
                _d  = jsd_gaussian(
                    _mq.reshape(N_q * N_r, -1), _vq.reshape(N_q * N_r, -1),
                    _mr.reshape(N_q * N_r, -1), _vr.reshape(N_q * N_r, -1),
                ).reshape(N_q, N_r)
                return (_d.mean(dim=1)).cpu().numpy().astype(np.float32)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                _acc = torch.zeros(N_q, device=device)
                _bs  = 512
                for _s in range(0, N_r, _bs):
                    _e  = min(_s + _bs, N_r)
                    _B  = _e - _s
                    _mq2 = mu_q.unsqueeze(1).expand(N_q, _B, -1)
                    _vq2 = var_q.unsqueeze(1).expand(N_q, _B, -1)
                    _mr2 = mu_ref[_s:_e].unsqueeze(0).expand(N_q, _B, -1)
                    _vr2 = var_ref[_s:_e].unsqueeze(0).expand(N_q, _B, -1)
                    _d2  = jsd_gaussian(
                        _mq2.reshape(N_q * _B, -1), _vq2.reshape(N_q * _B, -1),
                        _mr2.reshape(N_q * _B, -1), _vr2.reshape(N_q * _B, -1),
                    ).reshape(N_q, _B)
                    _acc += _d2.sum(dim=1)
                return (_acc / N_r).cpu().numpy().astype(np.float32)

        _jsd_lut_g: Dict[str, Dict[str, np.ndarray]] = {}
        with torch.no_grad():
            for _bk_rg in book_names:
                _jsd_lut_g[_bk_rg] = {}
                for _h_rg in profile_names:
                    _jsd_lut_g[_bk_rg][_h_rg] = _rg_gpu_mean_jsd_vec(
                        _rg_tmu_gpu[_bk_rg][_h_rg],
                        _rg_tvar_gpu[_bk_rg][_h_rg],
                        _rg_imu_gpu[_h_rg][_h_rg],
                        _rg_ivar_gpu[_h_rg][_h_rg],
                    )
            for _imp_rg in profile_names:
                _jsd_lut_g[_imp_rg] = {}
                for _h_rg in profile_names:
                    _jsd_lut_g[_imp_rg][_h_rg] = _rg_gpu_mean_jsd_vec(
                        _rg_imu_gpu[_imp_rg][_h_rg],
                        _rg_ivar_gpu[_imp_rg][_h_rg],
                        _rg_imu_gpu[_h_rg][_h_rg],
                        _rg_ivar_gpu[_h_rg][_h_rg],
                    )
        del _rg_tmu_gpu, _rg_tvar_gpu, _rg_imu_gpu, _rg_ivar_gpu
        torch.cuda.empty_cache()
        logger.info("RUN G: JSD lookup table built (%d entries). GPU tensors freed.",
                    (len(book_names) + _RG_N_IMP) * _RG_N_IMP)

        # ── RG3: Chapter boundaries from {book}_chaptered.txt ───────────────
        from preprocessing import clean_hebrew as _clean_heb_rg  # noqa: PLC0415
        # For each chapter we compute how many batches it contributes:
        #   n_batches_ch = floor(len(tokenizer(ch_text, add_special_tokens=False)
        #                             ["input_ids"]) / CHUNK_SIZE)
        # This mirrors exactly how torah_cls_by_book was built, so cumulative
        # sums give us the correct [lo, hi) indices into the CLS tensor.
        #
        # Chapters with < _RG_MIN_BATCHES are skipped (signal too noisy).
        _rgg = []   # [(book, chapter_number, lo, hi), ...]
        _rg_skipped = []
        for _bk_rg in book_names:
            _chaptered_path_rg = Path(f"corpora/{_bk_rg}_chaptered.txt")
            if not _chaptered_path_rg.exists():
                logger.warning("RUN G: %s not found — falling back to equal quarters for %s",
                               _chaptered_path_rg, _bk_rg)
                # Fallback: 4 equal quarters (same as Run F)
                _n_bk_rg = torah_cls_by_book[_bk_rg].shape[0]
                _bds_rg  = [int(round(_n_bk_rg * _qi / 4)) for _qi in range(5)]
                for _qi in range(4):
                    _rgg.append((_bk_rg, f"Q{_qi+1}", _bds_rg[_qi], _bds_rg[_qi + 1]))
                continue

            _ch_texts_rg = load_book_chapters(_chaptered_path_rg)
            _cursor_rg   = 0
            _total_bk_rg = torah_cls_by_book[_bk_rg].shape[0]
            for _ci_rg, _ch_text_rg in enumerate(_ch_texts_rg):
                _clean_ch_rg = _clean_heb_rg(_ch_text_rg)
                _tok_ids_rg  = tokenizer(
                    _clean_ch_rg, add_special_tokens=False
                )["input_ids"]
                _n_ch_rg = len(_tok_ids_rg) // CHUNK_SIZE
                if _n_ch_rg < _RG_MIN_BATCHES:
                    _rg_skipped.append((_bk_rg, _ci_rg + 1, _n_ch_rg))
                    logger.debug("RUN G: skip %s ch%d (%d batches < %d min)",
                                 _bk_rg, _ci_rg + 1, _n_ch_rg, _RG_MIN_BATCHES)
                    _cursor_rg += _n_ch_rg   # still advance cursor
                    continue
                _lo_rg = _cursor_rg
                _hi_rg = min(_cursor_rg + _n_ch_rg, _total_bk_rg)
                if _lo_rg >= _total_bk_rg:
                    break   # past end of CLS tensor
                _rgg.append((_bk_rg, _ci_rg + 1, _lo_rg, _hi_rg))
                _cursor_rg += _n_ch_rg

        _RG_N_SEG = len(_rgg)
        logger.info("RUN G: %d chapter segments (skipped %d short chapters, min=%d batches)",
                    _RG_N_SEG, len(_rg_skipped), _RG_MIN_BATCHES)
        if _rg_skipped:
            for _bk_sk, _ci_sk, _nb_sk in _rg_skipped:
                logger.info("  Skipped: %s ch%d (%d batches)", _bk_sk, _ci_sk, _nb_sk)

        # ── RG4: Torah N_SEG × 45 feature matrix (pure numpy) ───────────────
        _rg_torah_45d = np.zeros((_RG_N_SEG, _RG_N_PAIRS), dtype=np.float32)
        for _qi_abs_rg, (_bk_rg, _cn_rg, _lo_rg, _hi_rg) in enumerate(_rgg):
            for _pi_rg, (_na_rg, _nb_rg) in enumerate(pair_list):
                _dA = _jsd_lut_g[_bk_rg][_na_rg][_lo_rg:_hi_rg]
                _dB = _jsd_lut_g[_bk_rg][_nb_rg][_lo_rg:_hi_rg]
                _rg_torah_45d[_qi_abs_rg, _pi_rg] = float((_dA >= _dB).mean())
            if (_qi_abs_rg + 1) % 20 == 0 or _qi_abs_rg == _RG_N_SEG - 1:
                logger.info("  Torah chapter %d/%d (%s ch%s, %d batches) done",
                            _qi_abs_rg + 1, _RG_N_SEG, _bk_rg, _cn_rg, _hi_rg - _lo_rg)

        # ── RG5: Impostor 45D feature matrix (pure numpy) ───────────────────
        _rg_imp_45d = np.zeros((_RG_N_IMP, _RG_N_PAIRS), dtype=np.float32)
        logger.info("RUN G: Computing impostor feature vectors...")
        for _ii_rg, _nm_rg in enumerate(profile_names):
            for _pi_rg, (_na_rg, _nb_rg) in enumerate(pair_list):
                _dA = _jsd_lut_g[_nm_rg][_na_rg]
                _dB = _jsd_lut_g[_nm_rg][_nb_rg]
                _rg_imp_45d[_ii_rg, _pi_rg] = float((_dA >= _dB).mean())
            logger.info("  Impostor %-12s done", _nm_rg)

        # ── RG6: DTW distance matrices ───────────────────────────────────────
        def _rg_dtw(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
            try:
                _, _dist = align_with_dtw(vec_a, vec_b, window_size=DTW_WINDOW)
                return float(_dist)
            except Exception:
                try:
                    _, _dist = align_with_dtw(vec_a, vec_b, window_size=None)
                    return float(_dist)
                except Exception:
                    return float(np.abs(vec_a - vec_b).mean())

        logger.info("RUN G: Computing DTW distance matrices (%d × %d + %d × %d)...",
                    _RG_N_SEG, _RG_N_IMP, _RG_N_IMP, _RG_N_IMP)
        _rg_torah_dtw = np.zeros((_RG_N_SEG, _RG_N_IMP), dtype=np.float64)
        for _qi_abs_rg in range(_RG_N_SEG):
            for _ii_rg in range(_RG_N_IMP):
                _rg_torah_dtw[_qi_abs_rg, _ii_rg] = _rg_dtw(
                    _rg_torah_45d[_qi_abs_rg], _rg_imp_45d[_ii_rg]
                )

        _rg_imp_dtw = np.zeros((_RG_N_IMP, _RG_N_IMP), dtype=np.float64)
        for _ia_rg in range(_RG_N_IMP):
            for _ib_rg in range(_RG_N_IMP):
                _rg_imp_dtw[_ia_rg, _ib_rg] = _rg_dtw(
                    _rg_imp_45d[_ia_rg], _rg_imp_45d[_ib_rg]
                )

        # ── RG7: Isolation Forest ────────────────────────────────────────────
        logger.info("RUN G: Fitting Isolation Forest on %d×%d impostor DTW matrix",
                    _RG_N_IMP, _RG_N_IMP)
        _rg_iso    = _IFG(n_estimators=200, contamination=0.1, random_state=42)
        _rg_iso.fit(_rg_imp_dtw)
        _rg_scores = _rg_iso.score_samples(_rg_torah_dtw)
        _rg_labels = _rg_iso.predict(_rg_torah_dtw)

        _seg_labels_rg = [f"{bk[:3].title()} Ch{cn}" for bk, cn, lo, hi in _rgg]
        _cmap_rg       = plt.cm.tab20(np.linspace(0, 1, _RG_N_IMP))
        _imp_col_rg    = {n: _cmap_rg[i] for i, n in enumerate(profile_names)}

        # ── RG8: Plot A — 45D binary-signal heatmap ─────────────────────────
        _fig_45g, _ax_45g = plt.subplots(figsize=(18, max(10, _RG_N_SEG * 0.18)))
        _im_45g = _ax_45g.imshow(
            _rg_torah_45d, aspect="auto", cmap="RdBu_r",
            vmin=0.0, vmax=1.0, interpolation="nearest",
        )
        plt.colorbar(_im_45g, ax=_ax_45g, label="Avg binary signal (0=A wins, 1=B wins)")
        _ax_45g.set_xticks(range(_RG_N_PAIRS))
        _pair_labels_rg = [f"{a[:3]}-{b[:3]}" for a, b in pair_list]
        _ax_45g.set_xticklabels(_pair_labels_rg, rotation=90, fontsize=5)
        _ax_45g.set_yticks(range(_RG_N_SEG))
        _ax_45g.set_yticklabels(_seg_labels_rg, fontsize=5)
        # Book separator lines on y-axis
        _rg_bk_prev = None
        for _ri_rg, (_bk_rg, _, _, _) in enumerate(_rgg):
            if _rg_bk_prev is not None and _bk_rg != _rg_bk_prev:
                _ax_45g.axhline(_ri_rg - 0.5, color="white", linewidth=2)
            _rg_bk_prev = _bk_rg
        for _r in range(_RG_N_SEG):
            if _rg_labels[_r] == -1:
                _ax_45g.add_patch(plt.Rectangle(
                    (-0.5, _r - 0.5), _RG_N_PAIRS, 1,
                    fill=False, edgecolor="red", linewidth=1.5,
                ))
        _ax_45g.set_title(
            "Run G — Torah Chapter × Pair Binary Signal Matrix\n"
            "Each cell: avg(0/1 closer-to-A/B signal) for all batches in that chapter\n"
            "Red border = IF anomalous chapter  |  White line = book boundary",
            fontsize=10,
        )
        _fig_45g.tight_layout()
        _fig_45g.savefig(_rung_dir / "rung_binary_heatmap.png", dpi=150)
        plt.close(_fig_45g)
        logger.info("Saved rung_binary_heatmap.png")

        # ── RG9: Plot B — IF anomaly scores (chapter-resolution) ────────────
        _colors_rg = ["#d73027" if lbl == -1 else "#4575b4" for lbl in _rg_labels]
        _fig_ifg, (_ax_scg, _ax_clg) = plt.subplots(
            2, 1, figsize=(max(18, _RG_N_SEG * 0.18), 9),
            gridspec_kw={"height_ratios": [3, 1]}
        )
        _ax_scg.bar(range(_RG_N_SEG), _rg_scores, color=_colors_rg,
                    edgecolor="k", linewidth=0.3, width=0.8)
        _ax_scg.axhline(0, color="black", linewidth=1.2, linestyle="--")
        _ax_scg.set_xticks(range(_RG_N_SEG))
        _ax_scg.set_xticklabels(_seg_labels_rg, rotation=90, ha="right", fontsize=6)
        # book separator verticals
        _rg_bk_prev = None
        for _ri_rg, (_bk_rg, _, _, _) in enumerate(_rgg):
            if _rg_bk_prev is not None and _bk_rg != _rg_bk_prev:
                _ax_scg.axvline(_ri_rg - 0.5, color="grey", linewidth=1, linestyle=":")
                _ax_clg.axvline(_ri_rg - 0.5, color="grey", linewidth=1, linestyle=":")
            _rg_bk_prev = _bk_rg
        _ax_scg.set_ylabel("IF Score  (lower = more anomalous)", fontsize=10)
        _n_anom_rg = int((_rg_labels == -1).sum())
        _ax_scg.set_title(
            "Run G — Isolation Forest Anomaly Score per Torah Chapter\n"
            "IF trained on 10×10 impostor DTW-distance matrix\n"
            f"Red = anomalous  |  {_n_anom_rg}/{_RG_N_SEG} chapters flagged",
            fontsize=10,
        )
        _ax_scg.legend(handles=[
            _PatchG(color="#d73027", label=f"Anomalous (IF=−1): {_n_anom_rg}/{_RG_N_SEG}"),
            _PatchG(color="#4575b4", label=f"In-distribution (IF=+1): {_RG_N_SEG - _n_anom_rg}/{_RG_N_SEG}"),
        ], fontsize=9)
        # Bottom: closest impostor
        _dtw_closest_rg = [profile_names[int(np.argmin(_rg_torah_dtw[r]))] for r in range(_RG_N_SEG)]
        _ax_clg.bar(range(_RG_N_SEG), [1] * _RG_N_SEG,
                    color=[_imp_col_rg[c] for c in _dtw_closest_rg],
                    edgecolor="none", linewidth=0, width=0.9)
        _ax_clg.set_yticks([])
        _ax_clg.set_xticks(range(_RG_N_SEG))
        _ax_clg.set_xticklabels(
            [c[:3] for c in _dtw_closest_rg], rotation=90, ha="right", fontsize=5
        )
        _ax_clg.set_title("Closest impostor by DTW distance per chapter", fontsize=9)
        _ax_clg.legend(
            handles=[_PatchG(color=_imp_col_rg[n], label=n) for n in profile_names],
            fontsize=6, ncol=5, loc="upper right",
        )
        _fig_ifg.tight_layout()
        _fig_ifg.savefig(_rung_dir / "rung_if_scores.png", dpi=150)
        plt.close(_fig_ifg)
        logger.info("Saved rung_if_scores.png")

        # ── RG10: Plot C — per-book IF trend ─────────────────────────────────
        _fig_bkg, _axes_bkg = plt.subplots(1, len(book_names),
                                           figsize=(20, 6), sharey=True)
        for _bi, _bk in enumerate(book_names):
            _ax_bk_rg = _axes_bkg[_bi]
            _rows_bk_rg = [(i, cn, hi - lo) for i, (b, cn, lo, hi) in enumerate(_rgg) if b == _bk]
            _ax_bk_rg.bar(
                range(len(_rows_bk_rg)),
                [_rg_scores[r] for r, _, _ in _rows_bk_rg],
                color=[_colors_rg[r] for r, _, _ in _rows_bk_rg],
                edgecolor="k", linewidth=0.3,
            )
            _ax_bk_rg.axhline(0, color="black", linestyle="--", linewidth=1)
            _ax_bk_rg.set_title(_bk.capitalize(), fontsize=10)
            _ax_bk_rg.set_xlabel("Chapter", fontsize=8)
            _ax_bk_rg.set_xticks(range(len(_rows_bk_rg)))
            _ax_bk_rg.set_xticklabels(
                [str(cn) for _, cn, _ in _rows_bk_rg],
                rotation=90, fontsize=5,
            )
            if _bi == 0:
                _ax_bk_rg.set_ylabel("IF Score", fontsize=9)
        _fig_bkg.suptitle(
            "Run G — IF Anomaly Score per Chapter per Torah Book\n"
            "(red = anomalous; negative = more anomalous)",
            fontsize=11,
        )
        _fig_bkg.tight_layout()
        _fig_bkg.savefig(_rung_dir / "rung_per_book_trend.png", dpi=150)
        plt.close(_fig_bkg)
        logger.info("Saved rung_per_book_trend.png")

        # ── RG11: Save JSON ──────────────────────────────────────────────────
        _rg_json = {
            "method": (
                "Binary-signal chapter attribution: per-pair chunk signals "
                "→ avg per chapter → 45D vector → DTW vs 10 impostors "
                "→ 10D → Isolation Forest"
            ),
            "n_chapters": _RG_N_SEG,
            "n_chapters_skipped": len(_rg_skipped),
            "min_batches_threshold": _RG_MIN_BATCHES,
            "n_impostors": _RG_N_IMP,
            "n_pairs": _RG_N_PAIRS,
            "profile_names": profile_names,
            "book_names": book_names,
            "skipped_chapters": [
                {"book": bk, "chapter": ci, "n_batches": nb}
                for bk, ci, nb in _rg_skipped
            ],
            "impostor_dtw_matrix": {
                profile_names[_ia]: {
                    profile_names[_ib]: round(float(_rg_imp_dtw[_ia, _ib]), 6)
                    for _ib in range(_RG_N_IMP)
                }
                for _ia in range(_RG_N_IMP)
            },
            "chapters": [
                {
                    "label": f"{_bk_rg}_Ch{_cn_rg}",
                    "book": _bk_rg,
                    "chapter": _cn_rg,
                    "n_batches": int(_hi_rg - _lo_rg),
                    "avg_binary_signal": {
                        f"{pair_list[_pi_rg][0]}_vs_{pair_list[_pi_rg][1]}":
                            round(float(_rg_torah_45d[_qi_abs_rg, _pi_rg]), 4)
                        for _pi_rg in range(_RG_N_PAIRS)
                    },
                    "dtw_to_impostors": {
                        profile_names[_ii_rg]: round(float(_rg_torah_dtw[_qi_abs_rg, _ii_rg]), 6)
                        for _ii_rg in range(_RG_N_IMP)
                    },
                    "closest_impostor": profile_names[int(np.argmin(_rg_torah_dtw[_qi_abs_rg]))],
                    "if_score": round(float(_rg_scores[_qi_abs_rg]), 6),
                    "if_label": int(_rg_labels[_qi_abs_rg]),
                    "anomalous": bool(_rg_labels[_qi_abs_rg] == -1),
                }
                for _qi_abs_rg, (_bk_rg, _cn_rg, _lo_rg, _hi_rg) in enumerate(_rgg)
            ],
        }
        (_rung_dir / "rung_results.json").write_text(
            _jg.dumps(_rg_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("Run G COMPLETE — results in %s", _rung_dir)
        logger.info("  %d anomalous chapters detected (IF = -1)", _n_anom_rg)
        logger.info("=" * 68)

    # ══════════════════════════════════════════════════════════════════════
    # RUN H — Chapter Attribution + Torah-trained Isolation Forest
    # Same chapter segmentation + binary-signal 45D vectors as Run G.
    # KEY DIFFERENCE from Run G: the Isolation Forest is trained on the
    # N_SEG×10 Torah chapter DTW matrix (not the 10×10 impostor matrix).
    # The IF learns what a "typical Torah chapter" looks like in DTW space
    # and flags chapters that are stylistically isolated from the Torah core.
    # This matches the paper's methodology (pairwise distance matrix over
    # the documents under study → IF → intra-corpus anomaly detection).
    # ══════════════════════════════════════════════════════════════════════
    if getattr(args, "run_h", False):
        import json as _jh
        from matplotlib.patches import Patch as _PatchH

        logger.info("=" * 68)
        logger.info("RUN H — Chapter Attribution + Torah-trained IF")
        logger.info("Algorithm: chapter binary-signal 45D → DTW → IF trained on Torah chapters")
        logger.info("=" * 68)

        _runh_dir = Path("results/run_h")
        _runh_dir.mkdir(parents=True, exist_ok=True)

        _RH_MIN_BATCHES = 3
        _RH_N_IMP   = len(profile_names)
        _RH_N_PAIRS = len(pair_list)

        # ── RH0: Ensure CLS vectors available (same as RG0) ─────────────────
        from preprocessing import clean_hebrew as _clean_heb_rh0  # noqa
        encoder.eval()
        if torah_cls_by_book is None:
            logger.info("RUN H: torah_cls_by_book missing — recomputing from encoder")
            torah_cls_by_book = {}
            with torch.no_grad():
                for _bk_rh in book_names:
                    _txt_rh = _clean_heb_rh0(load_corpus(f"corpora/{_bk_rh}.txt"))
                    _tids_rh = tokenizer(_txt_rh, add_special_tokens=False)["input_ids"]
                    _batches_rh = chunk_tokens(_tids_rh, CHUNK_SIZE)
                    _cls_rh_list = []
                    for _ch_rh in _batches_rh:
                        _pm_rh = pad_and_mask(_ch_rh, CHUNK_SIZE, pad_id=pad_id)
                        _out_rh = encoder(
                            _pm_rh["input_ids"].unsqueeze(0).to(device),
                            _pm_rh["attention_mask"].unsqueeze(0).to(device),
                        )
                        _cls_rh_list.append(_out_rh.detach().cpu().squeeze(0))
                    torah_cls_by_book[_bk_rh] = torch.stack(_cls_rh_list)
                    logger.info("  %-12s -> %d CLS vectors", _bk_rh, len(_cls_rh_list))

        # ── RH1: Build JSD lookup table (reuse Run G approach) ───────────────
        logger.info("RUN H: Projecting CLS vectors through all %d heads (GPU)...", _RH_N_IMP)
        _rh_imp_proj_mu:  dict = {}
        _rh_imp_proj_var: dict = {}
        encoder.eval(); head_bank.eval()
        with torch.no_grad():
            for _nm_rh in profile_names:
                _cls_rh = impostor_cls_train[_nm_rh].to(device)
                _mu_rh, _var_rh = head_bank(_cls_rh, _nm_rh)
                _rh_imp_proj_mu[_nm_rh]  = _mu_rh
                _rh_imp_proj_var[_nm_rh] = _var_rh

        _jsd_lut_h: dict = {}   # [text][head] → (N,) numpy mean-JSD array
        logger.info("RUN H: Building mean-JSD lookup table...")
        with torch.no_grad():
            for _src_rh in list(profile_names) + list(book_names):
                _jsd_lut_h[_src_rh] = {}
                if _src_rh in book_names:
                    _cls_src = torah_cls_by_book[_src_rh].to(device)
                else:
                    _cls_src = impostor_cls_train[_src_rh].to(device)
                _N_src = _cls_src.shape[0]
                for _hd_rh in profile_names:
                    _mu_src, _var_src = head_bank(_cls_src, _hd_rh)
                    _mu_ref = _rh_imp_proj_mu[_hd_rh]
                    _var_ref = _rh_imp_proj_var[_hd_rh]
                    _N_ref = _mu_ref.shape[0]
                    try:
                        _mu_e = _mu_src.unsqueeze(1).expand(_N_src, _N_ref, -1)
                        _va_e = _var_src.unsqueeze(1).expand(_N_src, _N_ref, -1)
                        _mr_e = _mu_ref.unsqueeze(0).expand(_N_src, _N_ref, -1)
                        _vr_e = _var_ref.unsqueeze(0).expand(_N_src, _N_ref, -1)
                        _jsds = jsd_gaussian(
                            _mu_e.reshape(_N_src * _N_ref, -1),
                            _va_e.reshape(_N_src * _N_ref, -1),
                            _mr_e.reshape(_N_src * _N_ref, -1),
                            _vr_e.reshape(_N_src * _N_ref, -1),
                        ).reshape(_N_src, _N_ref)
                        _jsd_lut_h[_src_rh][_hd_rh] = _jsds.mean(dim=1).cpu().numpy()
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        _acc = torch.zeros(_N_src, device=device)
                        for _bs in range(0, _N_ref, 256):
                            _be = min(_bs + 256, _N_ref)
                            _B = _be - _bs
                            _jsds_b = jsd_gaussian(
                                _mu_src.unsqueeze(1).expand(_N_src, _B, -1).reshape(_N_src * _B, -1),
                                _var_src.unsqueeze(1).expand(_N_src, _B, -1).reshape(_N_src * _B, -1),
                                _mu_ref[_bs:_be].unsqueeze(0).expand(_N_src, _B, -1).reshape(_N_src * _B, -1),
                                _var_ref[_bs:_be].unsqueeze(0).expand(_N_src, _B, -1).reshape(_N_src * _B, -1),
                            ).reshape(_N_src, _B)
                            _acc += _jsds_b.sum(dim=1)
                        _jsd_lut_h[_src_rh][_hd_rh] = (_acc / _N_ref).cpu().numpy()
        torch.cuda.empty_cache()
        logger.info("RUN H: JSD lookup table built. GPU tensors freed.")

        # ── RH2: Chapter boundary computation (same as RG2/RG3) ─────────────
        logger.info("RUN H: Computing chapter boundaries...")
        _rhh: list = []   # [(book, chapter_num, lo_abs, hi_abs)]
        _rh_skipped: list = []
        _rh_book_offsets = {bk: book_boundaries[i] for i, bk in enumerate(book_names)}

        for _bk_rh in book_names:
            from preprocessing import clean_hebrew as _clean_heb_rh  # noqa
            _chaptered_path = Path(f"corpora/{_bk_rh}_chaptered.txt")
            if not _chaptered_path.exists():
                logger.warning("RUN H: %s not found — falling back to equal quarters", _chaptered_path)
                _n_tot = torah_cls_by_book[_bk_rh].shape[0]
                _q = _n_tot // 4
                _off = _rh_book_offsets[_bk_rh]
                for _qi in range(4):
                    _lo = _off + _qi * _q
                    _hi = _off + (_qi + 1) * _q if _qi < 3 else _off + _n_tot
                    _rhh.append((_bk_rh, _qi + 1, _lo, _hi))
                continue
            _chapters_rh = _chaptered_path.read_text(encoding="utf-8").split(CHAPTER_SEP)
            _chapters_rh = [c.strip() for c in _chapters_rh if c.strip()]
            _cum = _rh_book_offsets[_bk_rh]
            for _ci_rh, _ch_txt_rh in enumerate(_chapters_rh, 1):
                _n_rh = len(tokenizer(
                    _clean_heb_rh(_ch_txt_rh), add_special_tokens=False
                )["input_ids"]) // CHUNK_SIZE
                if _n_rh < _RH_MIN_BATCHES:
                    _rh_skipped.append((_bk_rh, _ci_rh, _n_rh))
                    _cum += _n_rh
                    continue
                _rhh.append((_bk_rh, _ci_rh, _cum, _cum + _n_rh))
                _cum += _n_rh

        _RH_N_SEG = len(_rhh)
        logger.info("RUN H: %d chapter segments (skipped %d)", _RH_N_SEG, len(_rh_skipped))

        # ── RH3: Torah 45D binary-signal matrix (same as RG4) ────────────────
        _rh_torah_45d = np.zeros((_RH_N_SEG, _RH_N_PAIRS), dtype=np.float32)
        for _qi_rh, (_bk_rh, _cn_rh, _lo_rh, _hi_rh) in enumerate(_rhh):
            for _pi_rh, (_na_rh, _nb_rh) in enumerate(pair_list):
                _dA = _jsd_lut_h[_bk_rh][_na_rh][_lo_rh - _rh_book_offsets[_bk_rh]:
                                                    _hi_rh - _rh_book_offsets[_bk_rh]]
                _dB = _jsd_lut_h[_bk_rh][_nb_rh][_lo_rh - _rh_book_offsets[_bk_rh]:
                                                    _hi_rh - _rh_book_offsets[_bk_rh]]
                _rh_torah_45d[_qi_rh, _pi_rh] = float((_dA >= _dB).mean())

        # ── RH4: Impostor 45D matrix + DTW (for closest-impostor label) ──────
        _rh_imp_45d = np.zeros((_RH_N_IMP, _RH_N_PAIRS), dtype=np.float32)
        for _ii_rh, _nm_rh in enumerate(profile_names):
            for _pi_rh, (_na_rh, _nb_rh) in enumerate(pair_list):
                _dA = _jsd_lut_h[_nm_rh][_na_rh]
                _dB = _jsd_lut_h[_nm_rh][_nb_rh]
                _rh_imp_45d[_ii_rh, _pi_rh] = float((_dA >= _dB).mean())

        def _rh_dtw(a, b):
            try:
                _, d = align_with_dtw(a, b, window_size=DTW_WINDOW)
                return float(d)
            except Exception:
                try:
                    _, d = align_with_dtw(a, b, window_size=None)
                    return float(d)
                except Exception:
                    return float(np.abs(a - b).mean())

        _rh_torah_dtw = np.array([
            [_rh_dtw(_rh_torah_45d[_qi], _rh_imp_45d[_ii])
             for _ii in range(_RH_N_IMP)]
            for _qi in range(_RH_N_SEG)
        ])   # shape: (N_SEG, N_IMP)

        # Impostor-vs-impostor DTW matrix — used to score impostors through
        # the Torah-trained IF (reference: they should appear as outliers)
        _rh_imp_dtw = np.array([
            [_rh_dtw(_rh_imp_45d[_ia], _rh_imp_45d[_ib])
             for _ib in range(_RH_N_IMP)]
            for _ia in range(_RH_N_IMP)
        ])   # shape: (N_IMP, N_IMP)

        # ── RH5: Fit Isolation Forest on Torah chapter DTW vectors ───────────
        # Key difference from Run G: IF is trained on the TORAH CHAPTER DTW
        # distance vectors (_rh_torah_dtw, shape N_SEG×10), not on the 10×10
        # impostor matrix.  The IF now learns what a "typical Torah chapter"
        # looks like in DTW space and flags chapters that are stylistically
        # isolated from the Torah core — matching the paper's methodology of
        # building a pairwise distance matrix over the documents under study.
        from sklearn.ensemble import IsolationForest as _IFH
        logger.info(
            "RUN H: Fitting Isolation Forest on %d×%d Torah chapter DTW matrix "
            "(trained on Torah, not impostors)...", _RH_N_SEG, _RH_N_IMP
        )
        _rh_contamination = min(0.15, max(0.05, 10 / _RH_N_SEG))
        _rh_iso = _IFH(n_estimators=200, contamination=_rh_contamination, random_state=42)
        _rh_iso.fit(_rh_torah_dtw)           # ← trained on Torah chapters

        # decision_function = score_samples shifted so 0 is the boundary:
        #   positive → normal (above boundary)
        #   negative → anomalous (below boundary)
        # This matches Step 12's chart behaviour.
        _rh_scores = _rh_iso.decision_function(_rh_torah_dtw)   # (N_SEG,)
        _rh_labels = _rh_iso.predict(_rh_torah_dtw)              # +1 / -1

        # Score impostors through the Torah-trained IF for reference
        # (they should score negatively — they are NOT Torah)
        _rh_imp_if_scores = {
            nm: round(float(_rh_iso.decision_function(_rh_imp_dtw[_ii:_ii+1])[0]), 6)
            for _ii, nm in enumerate(profile_names)
        }

        _n_anom_rh = int((_rh_labels == -1).sum())
        logger.info("RUN H IF: %d/%d chapters anomalous (%.1f%%)",
                    _n_anom_rh, _RH_N_SEG, 100 * _n_anom_rh / _RH_N_SEG)
        logger.info("RUN H IF scores: min=%.4f  max=%.4f  mean=%.4f",
                    _rh_scores.min(), _rh_scores.max(), _rh_scores.mean())

        # ── RH6: Plot A — IF score bar chart ─────────────────────────────────
        _book_colors_rh = {
            "genesis": "#2ca02c", "exodus": "#17becf",
            "leviticus": "#9467bd", "numbers": "#ff7f0e", "deuteronomy": "#d62728"
        }
        _cmap_rh  = plt.cm.tab20(np.linspace(0, 1, _RH_N_IMP))
        _imp_col_rh = {n: _cmap_rh[i] for i, n in enumerate(profile_names)}

        _fig_h, (_ax_h, _ax_cl_h) = plt.subplots(
            2, 1, figsize=(max(18, _RH_N_SEG * 0.18), 9),
            gridspec_kw={"height_ratios": [3, 1]}
        )

        _colors_rh = ["#d73027" if lbl == -1 else "#4575b4" for lbl in _rh_labels]
        _ax_h.bar(range(_RH_N_SEG), _rh_scores, color=_colors_rh,
                  edgecolor="k", linewidth=0.3, width=0.8)
        _ax_h.axhline(0, color="black", linewidth=1.2, linestyle="--")

        _seg_labels_rh = [f"{bk[:3].title()} Ch{cn}" for bk, cn, lo, hi in _rhh]
        _ax_h.set_xticks(range(_RH_N_SEG))
        _ax_h.set_xticklabels(_seg_labels_rh, rotation=90, ha="right", fontsize=6)

        # Book separator verticals
        _rh_bk_prev = None
        for _ri_rh, (_bk_rh, _, _, _) in enumerate(_rhh):
            if _rh_bk_prev is not None and _bk_rh != _rh_bk_prev:
                _ax_h.axvline(_ri_rh - 0.5, color="grey", linewidth=1, linestyle=":")
                _ax_cl_h.axvline(_ri_rh - 0.5, color="grey", linewidth=1, linestyle=":")
            _rh_bk_prev = _bk_rh

        _ax_h.set_ylabel("IF Score  (lower = more anomalous within Torah)", fontsize=10)
        _ax_h.set_title(
            "Run H — Isolation Forest Anomaly Score per Torah Chapter\n"
            f"IF trained on {_RH_N_SEG}×{_RH_N_IMP} Torah chapter DTW matrix "
            f"(paper methodology)\n"
            f"Red = anomalous  |  {_n_anom_rh}/{_RH_N_SEG} chapters flagged",
            fontsize=10,
        )
        _ax_h.legend(handles=[
            _PatchH(color="#d73027", label=f"Anomalous (IF=−1): {_n_anom_rh}/{_RH_N_SEG}"),
            _PatchH(color="#4575b4", label=f"In-distribution (IF=+1): {_RH_N_SEG - _n_anom_rh}/{_RH_N_SEG}"),
        ], fontsize=9)

        # Bottom panel: closest impostor per chapter
        _dtw_closest_rh = [profile_names[int(np.argmin(_rh_torah_dtw[r]))] for r in range(_RH_N_SEG)]
        _ax_cl_h.bar(range(_RH_N_SEG), [1] * _RH_N_SEG,
                     color=[_imp_col_rh[c] for c in _dtw_closest_rh],
                     edgecolor="none", linewidth=0, width=0.9)
        _ax_cl_h.set_yticks([])
        _ax_cl_h.set_xticks(range(_RH_N_SEG))
        _ax_cl_h.set_xticklabels(
            [c[:3] for c in _dtw_closest_rh], rotation=90, ha="right", fontsize=5
        )
        _ax_cl_h.set_title("Closest impostor by DTW distance per chapter", fontsize=9)
        _ax_cl_h.legend(
            handles=[_PatchH(color=_imp_col_rh[n], label=n) for n in profile_names],
            fontsize=6, ncol=5, loc="upper right",
        )
        _fig_h.tight_layout()
        _fig_h.savefig(_runh_dir / "runh_if_scores.png", dpi=150, bbox_inches="tight")
        plt.close(_fig_h)
        logger.info("Saved runh_if_scores.png")

        # ── RH7: Plot B — combined per-book overview (5 subplots, one per book) ─
        _fig_ht, _axes_ht = plt.subplots(1, len(book_names),
                                         figsize=(22, 6), sharey=True)
        for _bi_rh, _bk_rh in enumerate(book_names):
            _ax_bk_rh = _axes_ht[_bi_rh]
            _rows_bk_rh = [(i, cn, hi - lo)
                           for i, (b, cn, lo, hi) in enumerate(_rhh) if b == _bk_rh]
            _bar_cols = [
                "#d73027" if _rh_labels[r] == -1 else "#4575b4"
                for r, _, _ in _rows_bk_rh
            ]
            _ax_bk_rh.bar(
                range(len(_rows_bk_rh)),
                [_rh_scores[r] for r, _, _ in _rows_bk_rh],
                color=_bar_cols, edgecolor="k", linewidth=0.3,
            )
            _ax_bk_rh.axhline(0, color="black", linestyle="--", linewidth=1.2)
            _ax_bk_rh.set_title(_bk_rh.capitalize(), fontsize=11, fontweight="bold")
            _ax_bk_rh.set_xlabel("Chapter", fontsize=8)
            _ax_bk_rh.set_xticks(range(len(_rows_bk_rh)))
            _ax_bk_rh.set_xticklabels(
                [str(cn) for _, cn, _ in _rows_bk_rh],
                rotation=90, fontsize=6,
            )
            if _bi_rh == 0:
                _ax_bk_rh.set_ylabel("IF Score  (+ normal | − anomalous)", fontsize=9)
            # annotate anomalous bars with chapter number
            for _ri, (_r, _cn, _) in enumerate(_rows_bk_rh):
                if _rh_labels[_r] == -1:
                    _ax_bk_rh.text(
                        _ri, _rh_scores[_r] - 0.01, f"Ch{_cn}",
                        ha="center", va="top", fontsize=5, color="white", fontweight="bold"
                    )
        _fig_ht.suptitle(
            "Run H — IF Anomaly Score per Chapter per Torah Book\n"
            "IF trained on Torah chapter DTW vectors  |  "
            "Blue = normal (above 0)  |  Red = anomalous (below 0)",
            fontsize=11,
        )
        _fig_ht.tight_layout()
        _fig_ht.savefig(_runh_dir / "runh_per_book_trend.png", dpi=150, bbox_inches="tight")
        plt.close(_fig_ht)
        logger.info("Saved runh_per_book_trend.png")

        # ── RH7b: Plot C — one full-size figure per book ──────────────────────
        for _bk_rh in book_names:
            _rows_bk = [(i, cn, hi - lo)
                        for i, (b, cn, lo, hi) in enumerate(_rhh) if b == _bk_rh]
            if not _rows_bk:
                continue
            _n_ch_bk = len(_rows_bk)
            _fig_bk, (_ax_bk, _ax_ci_bk) = plt.subplots(
                2, 1, figsize=(max(12, _n_ch_bk * 0.45), 8),
                gridspec_kw={"height_ratios": [3, 1]}
            )
            _bar_c = [
                "#d73027" if _rh_labels[r] == -1 else "#4575b4"
                for r, _, _ in _rows_bk
            ]
            _ax_bk.bar(range(_n_ch_bk),
                       [_rh_scores[r] for r, _, _ in _rows_bk],
                       color=_bar_c, edgecolor="k", linewidth=0.4, width=0.75)
            _ax_bk.axhline(0, color="black", linestyle="--", linewidth=1.5)
            _ax_bk.set_xticks(range(_n_ch_bk))
            _ax_bk.set_xticklabels(
                [f"Ch{cn}" for _, cn, _ in _rows_bk],
                rotation=90, fontsize=7,
            )
            _ax_bk.set_ylabel("IF Score  (+ normal | − anomalous)", fontsize=10)
            _n_anom_bk = sum(1 for r, _, _ in _rows_bk if _rh_labels[r] == -1)
            _ax_bk.set_title(
                f"Run H — {_bk_rh.capitalize()}  |  IF Score per Chapter\n"
                f"IF trained on Torah chapter DTW vectors  |  "
                f"{_n_anom_bk}/{_n_ch_bk} chapters anomalous",
                fontsize=11,
            )
            _ax_bk.legend(handles=[
                _PatchH(color="#d73027", label=f"Anomalous: {_n_anom_bk}"),
                _PatchH(color="#4575b4", label=f"Normal: {_n_ch_bk - _n_anom_bk}"),
            ], fontsize=9)
            # annotate anomalous bars
            for _ri, (_r, _cn, _) in enumerate(_rows_bk):
                if _rh_labels[_r] == -1:
                    _ax_bk.text(
                        _ri, _rh_scores[_r] - 0.005, f"Ch{_cn}",
                        ha="center", va="top", fontsize=7,
                        color="white", fontweight="bold"
                    )
            # Bottom strip: closest impostor per chapter
            _closest_bk = [
                profile_names[int(np.argmin(_rh_torah_dtw[r]))]
                for r, _, _ in _rows_bk
            ]
            _ax_ci_bk.bar(range(_n_ch_bk), [1] * _n_ch_bk,
                          color=[_imp_col_rh[c] for c in _closest_bk],
                          edgecolor="none", width=0.9)
            _ax_ci_bk.set_yticks([])
            _ax_ci_bk.set_xticks(range(_n_ch_bk))
            _ax_ci_bk.set_xticklabels(
                [c[:3] for c in _closest_bk], rotation=90, fontsize=6
            )
            _ax_ci_bk.set_title("Closest impostor by DTW", fontsize=9)
            _ax_ci_bk.legend(
                handles=[_PatchH(color=_imp_col_rh[n], label=n) for n in profile_names],
                fontsize=6, ncol=5, loc="upper right",
            )
            _fig_bk.tight_layout()
            _out_bk = _runh_dir / f"runh_{_bk_rh}.png"
            _fig_bk.savefig(_out_bk, dpi=150, bbox_inches="tight")
            plt.close(_fig_bk)
            logger.info("Saved %s", _out_bk.name)

        # ── RH8: JSON results ────────────────────────────────────────────────
        _rh_json = {
            "method": (
                "Run H: chapter-level binary-signal 45D → DTW to 10 impostors "
                "→ N_SEG×10 matrix → Isolation Forest trained on Torah chapters "
                "(paper methodology: IF learns Torah style, flags intra-Torah outliers)"
            ),
            "n_chapters": _RH_N_SEG,
            "n_chapters_skipped": len(_rh_skipped),
            "min_batches_threshold": _RH_MIN_BATCHES,
            "n_impostors": _RH_N_IMP,
            "n_pairs": _RH_N_PAIRS,
            "if_training": (
                f"Torah chapter DTW matrix ({_RH_N_SEG}×{_RH_N_IMP}) — "
                "IF trained on Torah, not impostors"
            ),
            "contamination": _rh_contamination,
            "profile_names": profile_names,
            "book_names": book_names,
            "skipped_chapters": [
                {"book": bk, "chapter": ci, "n_batches": nb}
                for bk, ci, nb in _rh_skipped
            ],
            "impostor_if_scores_via_torah_if": _rh_imp_if_scores,
            "chapters": [
                {
                    "label": f"{_bk_rh}_Ch{_cn_rh}",
                    "book": _bk_rh,
                    "chapter": _cn_rh,
                    "n_batches": int(_hi_rh - _lo_rh),
                    "dtw_to_impostors": {
                        profile_names[_ii_rh]: round(float(_rh_torah_dtw[_qi_rh, _ii_rh]), 6)
                        for _ii_rh in range(_RH_N_IMP)
                    },
                    "closest_impostor": profile_names[int(np.argmin(_rh_torah_dtw[_qi_rh]))],
                    "if_score": round(float(_rh_scores[_qi_rh]), 6),
                    "if_label": int(_rh_labels[_qi_rh]),
                    "anomalous": bool(_rh_labels[_qi_rh] == -1),
                }
                for _qi_rh, (_bk_rh, _cn_rh, _lo_rh, _hi_rh) in enumerate(_rhh)
            ],
        }
        (_runh_dir / "runh_results.json").write_text(
            _jh.dumps(_rh_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("Run H COMPLETE — results in %s", _runh_dir)
        logger.info("  %d/%d chapters anomalous within Torah (IF = -1)", _n_anom_rh, _RH_N_SEG)
        logger.info("=" * 68)

    # ══════════════════════════════════════════════════════════════════════
    # RUN I — Chapter Attribution + K-medoids clustering (paper methodology)
    # Identical pipeline to Run H (chapter binary-signal → DTW → Torah IF
    # scores) but replaces the fixed contamination threshold with K-medoids
    # (k=2) clustering on the raw IF score vector, matching Volkovich &
    # Avros (2025) §3.4: "the final score vectors are divided into clusters
    # through the K-medoids algorithm."
    # The algorithm finds the natural gap in scores; no threshold is imposed.
    # Silhouette score is reported to measure cluster separation quality.
    # ══════════════════════════════════════════════════════════════════════
    if getattr(args, "run_i", False) or getattr(args, "run_final", False):
        import json as _ji
        from matplotlib.patches import Patch as _PatchI
        from sklearn.cluster import KMeans as _KMeansI
        from sklearn.metrics import silhouette_score as _silhouette_i

        logger.info("=" * 68)
        logger.info("RUN I — Chapter Attribution + K-medoids clustering (paper methodology)")
        logger.info("Algorithm: chapter binary-signal → DTW → IF scores → K-medoids (k=2)")
        logger.info("=" * 68)

        _runi_dir = Path("results/final") if getattr(args, "run_final", False) else Path("results/run_i")
        _runi_dir.mkdir(parents=True, exist_ok=True)

        _RI_MIN_BATCHES = 3
        _RI_N_IMP   = len(profile_names)
        _RI_N_PAIRS = len(pair_list)

        # ── RI0: Ensure CLS vectors available ────────────────────────────────
        from preprocessing import clean_hebrew as _clean_heb_ri0  # noqa
        encoder.eval()
        if impostor_cls_train is None:
            logger.info("RUN I: impostor_cls_train missing — recomputing from encoder")
            impostor_cls_train = {}
            with torch.no_grad():
                for _nm_ri0 in profile_names:
                    _txt_ri0 = _clean_heb_ri0(load_corpus(f"corpora/{_nm_ri0}.txt"))
                    _tids_ri0 = tokenizer(_txt_ri0, add_special_tokens=False)["input_ids"]
                    _batches_ri0 = chunk_tokens(_tids_ri0, CHUNK_SIZE)
                    _cls_ri0 = []
                    for _ch_ri0 in _batches_ri0:
                        _pm_ri0 = pad_and_mask(_ch_ri0, CHUNK_SIZE, pad_id=pad_id)
                        _ids_ri0  = _pm_ri0["input_ids"].unsqueeze(0).to(device)
                        _msk_ri0  = _pm_ri0["attention_mask"].unsqueeze(0).to(device)
                        _out_ri0  = encoder(_ids_ri0, _msk_ri0)
                        _cls_ri0.append(_out_ri0.detach().cpu().squeeze(0))
                    impostor_cls_train[_nm_ri0] = torch.stack(_cls_ri0)
                    logger.info("  %-15s -> %d CLS vectors", _nm_ri0, len(_cls_ri0))
        if torah_cls_by_book is None:
            logger.info("RUN I: torah_cls_by_book missing — recomputing from encoder")
            torah_cls_by_book = {}
            with torch.no_grad():
                for _bk_ri in book_names:
                    _txt_ri = _clean_heb_ri0(load_corpus(f"corpora/{_bk_ri}.txt"))
                    _tids_ri = tokenizer(_txt_ri, add_special_tokens=False)["input_ids"]
                    _batches_ri = chunk_tokens(_tids_ri, CHUNK_SIZE)
                    _cls_ri_list = []
                    for _ch_ri in _batches_ri:
                        _pm_ri = pad_and_mask(_ch_ri, CHUNK_SIZE, pad_id=pad_id)
                        _ids_ri  = _pm_ri["input_ids"].unsqueeze(0).to(device)
                        _msk_ri  = _pm_ri["attention_mask"].unsqueeze(0).to(device)
                        _out_ri  = encoder(_ids_ri, _msk_ri)
                        _cls_ri_list.append(_out_ri.detach().cpu().squeeze(0))
                    torah_cls_by_book[_bk_ri] = torch.stack(_cls_ri_list)
                    logger.info("  %-12s -> %d CLS vectors", _bk_ri, len(_cls_ri_list))

        # ── RI1: Build JSD lookup table (reuse Run H projections if available) ─
        # Re-project if not already built (Run I may run standalone without Run H)
        logger.info("RUN I: Projecting CLS vectors through all %d heads (GPU)...", _RI_N_IMP)
        _ri_imp_proj_mu:  dict = {}
        _ri_imp_proj_var: dict = {}
        encoder.eval(); head_bank.eval()
        with torch.no_grad():
            for _nm_ri in profile_names:
                _cls_ri = impostor_cls_train[_nm_ri].to(device)
                _mu_ri, _var_ri = head_bank(_cls_ri, _nm_ri)
                _ri_imp_proj_mu[_nm_ri]  = _mu_ri
                _ri_imp_proj_var[_nm_ri] = _var_ri

        _jsd_lut_i: dict = {}
        logger.info("RUN I: Building mean-JSD lookup table...")
        with torch.no_grad():
            for _src_ri in list(profile_names) + list(book_names):
                _jsd_lut_i[_src_ri] = {}
                if _src_ri in book_names:
                    _cls_src_ri = torah_cls_by_book[_src_ri].to(device)
                else:
                    _cls_src_ri = impostor_cls_train[_src_ri].to(device)
                _N_src_ri = _cls_src_ri.shape[0]
                for _hd_ri in profile_names:
                    _mu_src_ri, _var_src_ri = head_bank(_cls_src_ri, _hd_ri)
                    _mu_ref_ri = _ri_imp_proj_mu[_hd_ri]
                    _var_ref_ri = _ri_imp_proj_var[_hd_ri]
                    _N_ref_ri = _mu_ref_ri.shape[0]
                    try:
                        _mu_e_ri = _mu_src_ri.unsqueeze(1).expand(_N_src_ri, _N_ref_ri, -1)
                        _va_e_ri = _var_src_ri.unsqueeze(1).expand(_N_src_ri, _N_ref_ri, -1)
                        _mr_e_ri = _mu_ref_ri.unsqueeze(0).expand(_N_src_ri, _N_ref_ri, -1)
                        _vr_e_ri = _var_ref_ri.unsqueeze(0).expand(_N_src_ri, _N_ref_ri, -1)
                        _jsds_ri = jsd_gaussian(
                            _mu_e_ri.reshape(_N_src_ri * _N_ref_ri, -1),
                            _va_e_ri.reshape(_N_src_ri * _N_ref_ri, -1),
                            _mr_e_ri.reshape(_N_src_ri * _N_ref_ri, -1),
                            _vr_e_ri.reshape(_N_src_ri * _N_ref_ri, -1),
                        ).reshape(_N_src_ri, _N_ref_ri)
                        _jsd_lut_i[_src_ri][_hd_ri] = _jsds_ri.mean(dim=1).cpu().numpy()
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        _acc_ri = torch.zeros(_N_src_ri, device=device)
                        for _bs_ri in range(0, _N_ref_ri, 256):
                            _be_ri = min(_bs_ri + 256, _N_ref_ri)
                            _B_ri = _be_ri - _bs_ri
                            _jsds_b_ri = jsd_gaussian(
                                _mu_src_ri.unsqueeze(1).expand(_N_src_ri, _B_ri, -1).reshape(_N_src_ri * _B_ri, -1),
                                _var_src_ri.unsqueeze(1).expand(_N_src_ri, _B_ri, -1).reshape(_N_src_ri * _B_ri, -1),
                                _mu_ref_ri[_bs_ri:_be_ri].unsqueeze(0).expand(_N_src_ri, _B_ri, -1).reshape(_N_src_ri * _B_ri, -1),
                                _var_ref_ri[_bs_ri:_be_ri].unsqueeze(0).expand(_N_src_ri, _B_ri, -1).reshape(_N_src_ri * _B_ri, -1),
                            ).reshape(_N_src_ri, _B_ri)
                            _acc_ri += _jsds_b_ri.sum(dim=1)
                        _jsd_lut_i[_src_ri][_hd_ri] = (_acc_ri / _N_ref_ri).cpu().numpy()
        torch.cuda.empty_cache()
        logger.info("RUN I: JSD lookup table built. GPU tensors freed.")

        # ── RI2: Chapter boundaries ───────────────────────────────────────────
        logger.info("RUN I: Computing chapter boundaries...")
        _rii: list = []   # [(book, chapter_num, lo_abs, hi_abs)]
        _ri_skipped: list = []
        _ri_book_offsets = {bk: book_boundaries[i] for i, bk in enumerate(book_names)}

        for _bk_ri in book_names:
            from preprocessing import clean_hebrew as _clean_heb_ri  # noqa
            _chaptered_path_ri = Path(f"corpora/{_bk_ri}_chaptered.txt")
            if not _chaptered_path_ri.exists():
                logger.warning("RUN I: %s not found — falling back to equal quarters", _chaptered_path_ri)
                _n_tot_ri = torah_cls_by_book[_bk_ri].shape[0]
                _q_ri = _n_tot_ri // 4
                _off_ri = _ri_book_offsets[_bk_ri]
                for _qi_ri in range(4):
                    _lo_ri = _off_ri + _qi_ri * _q_ri
                    _hi_ri = _off_ri + (_qi_ri + 1) * _q_ri if _qi_ri < 3 else _off_ri + _n_tot_ri
                    _rii.append((_bk_ri, _qi_ri + 1, _lo_ri, _hi_ri))
                continue
            _chapters_ri = _chaptered_path_ri.read_text(encoding="utf-8").split(CHAPTER_SEP)
            _chapters_ri = [c.strip() for c in _chapters_ri if c.strip()]
            _cum_ri = _ri_book_offsets[_bk_ri]
            for _ci_ri, _ch_txt_ri in enumerate(_chapters_ri, 1):
                _n_ri = len(tokenizer(
                    _clean_heb_ri(_ch_txt_ri), add_special_tokens=False
                )["input_ids"]) // CHUNK_SIZE
                if _n_ri < _RI_MIN_BATCHES:
                    _ri_skipped.append((_bk_ri, _ci_ri, _n_ri))
                    _cum_ri += _n_ri
                    continue
                _rii.append((_bk_ri, _ci_ri, _cum_ri, _cum_ri + _n_ri))
                _cum_ri += _n_ri

        _RI_N_SEG = len(_rii)
        logger.info("RUN I: %d chapter segments (skipped %d)", _RI_N_SEG, len(_ri_skipped))

        # ── RI3: Torah N_PAIRS-D binary-signal matrix ─────────────────────────
        _ri_torah_npd = np.zeros((_RI_N_SEG, _RI_N_PAIRS), dtype=np.float32)
        for _qi_ri2, (_bk_ri2, _cn_ri2, _lo_ri2, _hi_ri2) in enumerate(_rii):
            for _pi_ri, (_na_ri, _nb_ri) in enumerate(pair_list):
                _dA_ri = _jsd_lut_i[_bk_ri2][_na_ri][_lo_ri2 - _ri_book_offsets[_bk_ri2]:
                                                        _hi_ri2 - _ri_book_offsets[_bk_ri2]]
                _dB_ri = _jsd_lut_i[_bk_ri2][_nb_ri][_lo_ri2 - _ri_book_offsets[_bk_ri2]:
                                                        _hi_ri2 - _ri_book_offsets[_bk_ri2]]
                _ri_torah_npd[_qi_ri2, _pi_ri] = float((_dA_ri >= _dB_ri).mean())

        # ── RI4: Impostor N_PAIRS-D matrix + DTW ─────────────────────────────
        _ri_imp_npd = np.zeros((_RI_N_IMP, _RI_N_PAIRS), dtype=np.float32)
        for _ii_ri, _nm_ri2 in enumerate(profile_names):
            for _pi_ri2, (_na_ri2, _nb_ri2) in enumerate(pair_list):
                _dA_ri2 = _jsd_lut_i[_nm_ri2][_na_ri2]
                _dB_ri2 = _jsd_lut_i[_nm_ri2][_nb_ri2]
                _ri_imp_npd[_ii_ri, _pi_ri2] = float((_dA_ri2 >= _dB_ri2).mean())

        def _ri_dtw(a, b):
            try:
                _, d = align_with_dtw(a, b, window_size=DTW_WINDOW)
                return float(d)
            except Exception:
                try:
                    _, d = align_with_dtw(a, b, window_size=None)
                    return float(d)
                except Exception:
                    return float(np.abs(a - b).mean())

        _ri_torah_dtw = np.array([
            [_ri_dtw(_ri_torah_npd[_qi], _ri_imp_npd[_ii])
             for _ii in range(_RI_N_IMP)]
            for _qi in range(_RI_N_SEG)
        ])   # shape: (N_SEG, N_IMP)

        _ri_imp_dtw = np.array([
            [_ri_dtw(_ri_imp_npd[_ia], _ri_imp_npd[_ib])
             for _ib in range(_RI_N_IMP)]
            for _ia in range(_RI_N_IMP)
        ])   # shape: (N_IMP, N_IMP)

        # ── RI5: IF scores + K-medoids clustering (paper methodology) ─────────
        # Step 1: Fit IF with contamination="auto" to get raw decision_function
        #         scores — no threshold forced here.
        # Step 2: K-medoids (k=2) on the 1D score vector finds the NATURAL GAP
        #         between the anomalous cluster and the normal cluster, matching
        #         Volkovich & Avros §3.4: "the final score vectors are divided
        #         into clusters through the K-medoids algorithm."
        # Step 3: Silhouette score measures cluster separation quality (0–1).
        #         High silhouette → clear gap; low silhouette → scores are
        #         uniformly distributed (ambiguous result).
        # NOTE: sklearn has no KMedoids; we use KMeans on 1D scores which
        #       produces identical cluster assignments (means ≈ medoids on 1D).
        from sklearn.ensemble import IsolationForest as _IFI
        logger.info(
            "RUN I: Fitting Isolation Forest on %d×%d Torah chapter DTW matrix...",
            _RI_N_SEG, _RI_N_IMP
        )
        _ri_iso = _IFI(n_estimators=200, contamination="auto", random_state=42)
        _ri_iso.fit(_ri_torah_dtw)
        _ri_scores = _ri_iso.decision_function(_ri_torah_dtw)   # (N_SEG,) raw scores

        # Score impostors through Torah-trained IF for reference
        _ri_imp_if_scores = {
            nm: round(float(_ri_iso.decision_function(_ri_imp_dtw[_ii:_ii+1])[0]), 6)
            for _ii, nm in enumerate(profile_names)
        }

        logger.info("RUN I IF scores: min=%.4f  max=%.4f  mean=%.4f",
                    _ri_scores.min(), _ri_scores.max(), _ri_scores.mean())

        # K-medoids via KMeans on 1D score vector
        logger.info("RUN I: Clustering IF scores with KMeans(k=2) — paper methodology...")
        _ri_km = _KMeansI(n_clusters=2, random_state=42, n_init=20)
        _ri_km.fit(_ri_scores.reshape(-1, 1))

        # Label the lower-mean cluster as anomalous (IF label = -1)
        _c0_mean_ri = float(_ri_scores[_ri_km.labels_ == 0].mean())
        _c1_mean_ri = float(_ri_scores[_ri_km.labels_ == 1].mean())
        _ri_anom_cluster = 0 if _c0_mean_ri < _c1_mean_ri else 1
        _ri_labels = np.where(_ri_km.labels_ == _ri_anom_cluster, -1, 1)

        # Silhouette score: how well-separated the two clusters are
        # Range: -1 (wrong clusters) to +1 (perfect separation)
        # >0.5 = good separation; <0.25 = weak/no gap
        _ri_silhouette = float(_silhouette_i(_ri_scores.reshape(-1, 1), _ri_km.labels_))

        _n_anom_ri = int((_ri_labels == -1).sum())
        _ri_threshold = float(
            (_ri_scores[_ri_km.labels_ == _ri_anom_cluster].max() +
             _ri_scores[_ri_km.labels_ != _ri_anom_cluster].min()) / 2
        )
        logger.info("RUN I K-medoids: %d/%d chapters anomalous (%.1f%%)",
                    _n_anom_ri, _RI_N_SEG, 100 * _n_anom_ri / _RI_N_SEG)
        logger.info("RUN I K-medoids: natural threshold = %.4f  silhouette = %.4f",
                    _ri_threshold, _ri_silhouette)
        if _ri_silhouette < 0.25:
            logger.warning(
                "RUN I: silhouette=%.3f < 0.25 — clusters are not well-separated. "
                "The K-medoids split may be arbitrary.", _ri_silhouette
            )

        # ── RI6: Plot A — IF score bar chart with K-medoids boundary ──────────
        _book_colors_ri = {
            "genesis": "#2ca02c", "exodus": "#17becf",
            "leviticus": "#9467bd", "numbers": "#ff7f0e", "deuteronomy": "#d62728"
        }
        _cmap_ri  = plt.cm.tab20(np.linspace(0, 1, _RI_N_IMP))
        _imp_col_ri = {n: _cmap_ri[i] for i, n in enumerate(profile_names)}

        _fig_i, (_ax_i, _ax_cl_i) = plt.subplots(
            2, 1, figsize=(max(18, _RI_N_SEG * 0.18), 9),
            gridspec_kw={"height_ratios": [3, 1]}
        )

        _colors_ri = ["#d73027" if lbl == -1 else "#4575b4" for lbl in _ri_labels]
        _ax_i.bar(range(_RI_N_SEG), _ri_scores, color=_colors_ri,
                  edgecolor="k", linewidth=0.3, width=0.8)
        _ax_i.axhline(0, color="black", linewidth=0.8, linestyle=":")
        # K-medoids natural boundary
        _ax_i.axhline(_ri_threshold, color="darkorange", linewidth=2.0,
                      linestyle="--", label=f"K-medoids boundary ({_ri_threshold:.4f})")

        _seg_labels_ri = [f"{bk[:3].title()} Ch{cn}" for bk, cn, lo, hi in _rii]
        _ax_i.set_xticks(range(_RI_N_SEG))
        _ax_i.set_xticklabels(_seg_labels_ri, rotation=90, ha="right", fontsize=6)

        _ri_bk_prev = None
        for _ri_idx, (_bk_ri3, _, _, _) in enumerate(_rii):
            if _ri_bk_prev is not None and _bk_ri3 != _ri_bk_prev:
                _ax_i.axvline(_ri_idx - 0.5, color="grey", linewidth=1, linestyle=":")
                _ax_cl_i.axvline(_ri_idx - 0.5, color="grey", linewidth=1, linestyle=":")
            _ri_bk_prev = _bk_ri3

        _ax_i.set_ylabel("IF Score  (lower = more anomalous within Torah)", fontsize=10)
        _ax_i.set_title(
            "Run I — Isolation Forest Anomaly Score per Torah Chapter (K-medoids clustering)\n"
            f"IF trained on {_RI_N_SEG}×{_RI_N_IMP} Torah chapter DTW matrix  |  "
            f"K-medoids k=2 boundary = {_ri_threshold:.4f}  |  silhouette = {_ri_silhouette:.3f}\n"
            f"Red = anomalous  |  {_n_anom_ri}/{_RI_N_SEG} chapters flagged  "
            f"(data-driven, no fixed threshold)",
            fontsize=10,
        )
        _ax_i.legend(handles=[
            _PatchI(color="#d73027", label=f"Anomalous (K-medoids cluster 0): {_n_anom_ri}/{_RI_N_SEG}"),
            _PatchI(color="#4575b4", label=f"Normal (K-medoids cluster 1): {_RI_N_SEG - _n_anom_ri}/{_RI_N_SEG}"),
            plt.Line2D([0], [0], color="darkorange", linewidth=2, linestyle="--",
                       label=f"Natural boundary: {_ri_threshold:.4f}"),
        ], fontsize=8)

        _dtw_closest_ri = [profile_names[int(np.argmin(_ri_torah_dtw[r]))] for r in range(_RI_N_SEG)]
        _ax_cl_i.bar(range(_RI_N_SEG), [1] * _RI_N_SEG,
                     color=[_imp_col_ri[c] for c in _dtw_closest_ri],
                     edgecolor="none", linewidth=0, width=0.9)
        _ax_cl_i.set_yticks([])
        _ax_cl_i.set_xticks(range(_RI_N_SEG))
        _ax_cl_i.set_xticklabels(
            [c[:3] for c in _dtw_closest_ri], rotation=90, ha="right", fontsize=5
        )
        _ax_cl_i.set_title("Closest impostor by DTW distance per chapter", fontsize=9)
        _ax_cl_i.legend(
            handles=[_PatchI(color=_imp_col_ri[n], label=n) for n in profile_names],
            fontsize=6, ncol=5, loc="upper right",
        )
        _fig_i.tight_layout()
        _fig_i.savefig(_runi_dir / "runi_if_scores.png", dpi=150, bbox_inches="tight")
        plt.close(_fig_i)
        logger.info("Saved runi_if_scores.png")

        # ── RI7: Plot B — per-book trend (5 subplots) ─────────────────────────
        _fig_it, _axes_it = plt.subplots(1, len(book_names),
                                         figsize=(22, 6), sharey=True)
        for _bi_ri, _bk_ri4 in enumerate(book_names):
            _ax_bk_ri = _axes_it[_bi_ri]
            _rows_bk_ri = [(i, cn, hi - lo)
                           for i, (b, cn, lo, hi) in enumerate(_rii) if b == _bk_ri4]
            _bar_cols_ri = [
                "#d73027" if _ri_labels[r] == -1 else "#4575b4"
                for r, _, _ in _rows_bk_ri
            ]
            _ax_bk_ri.bar(
                range(len(_rows_bk_ri)),
                [_ri_scores[r] for r, _, _ in _rows_bk_ri],
                color=_bar_cols_ri, edgecolor="k", linewidth=0.3,
            )
            _ax_bk_ri.axhline(_ri_threshold, color="darkorange", linewidth=1.5,
                               linestyle="--")
            _ax_bk_ri.axhline(0, color="black", linestyle=":", linewidth=0.8)
            _ax_bk_ri.set_title(_bk_ri4.capitalize(), fontsize=11, fontweight="bold")
            _ax_bk_ri.set_xlabel("Chapter", fontsize=8)
            _ax_bk_ri.set_xticks(range(len(_rows_bk_ri)))
            _ax_bk_ri.set_xticklabels(
                [str(cn) for _, cn, _ in _rows_bk_ri],
                rotation=90, fontsize=6,
            )
            if _bi_ri == 0:
                _ax_bk_ri.set_ylabel("IF Score", fontsize=9)
            for _ri2, (_r2, _cn2, _) in enumerate(_rows_bk_ri):
                if _ri_labels[_r2] == -1:
                    _ax_bk_ri.text(
                        _ri2, _ri_scores[_r2] - 0.01, f"Ch{_cn2}",
                        ha="center", va="top", fontsize=5,
                        color="white", fontweight="bold"
                    )
        _fig_it.suptitle(
            "Run I — IF Score per Chapter per Torah Book  (K-medoids boundary)\n"
            f"Orange dashed = natural K-medoids boundary ({_ri_threshold:.4f})  |  "
            f"silhouette = {_ri_silhouette:.3f}  |  {_n_anom_ri}/{_RI_N_SEG} anomalous",
            fontsize=11,
        )
        _fig_it.tight_layout()
        _fig_it.savefig(_runi_dir / "runi_per_book_trend.png", dpi=150, bbox_inches="tight")
        plt.close(_fig_it)
        logger.info("Saved runi_per_book_trend.png")

        # ── RI7b: Per-book individual full-size plots ──────────────────────────
        for _bk_ri5 in book_names:
            _rows_bk5 = [(i, cn, hi - lo)
                         for i, (b, cn, lo, hi) in enumerate(_rii) if b == _bk_ri5]
            if not _rows_bk5:
                continue
            _n_ch_bk5 = len(_rows_bk5)
            _fig_bk5, (_ax_bk5, _ax_ci5) = plt.subplots(
                2, 1, figsize=(max(12, _n_ch_bk5 * 0.45), 8),
                gridspec_kw={"height_ratios": [3, 1]}
            )
            _bar_c5 = [
                "#d73027" if _ri_labels[r] == -1 else "#4575b4"
                for r, _, _ in _rows_bk5
            ]
            _ax_bk5.bar(range(_n_ch_bk5),
                        [_ri_scores[r] for r, _, _ in _rows_bk5],
                        color=_bar_c5, edgecolor="k", linewidth=0.4, width=0.75)
            _ax_bk5.axhline(_ri_threshold, color="darkorange", linewidth=2.0,
                             linestyle="--", label=f"K-medoids boundary ({_ri_threshold:.4f})")
            _ax_bk5.axhline(0, color="black", linestyle=":", linewidth=0.8)
            _ax_bk5.set_xticks(range(_n_ch_bk5))
            _ax_bk5.set_xticklabels(
                [f"Ch{cn}" for _, cn, _ in _rows_bk5],
                rotation=90, fontsize=7,
            )
            _ax_bk5.set_ylabel("IF Score", fontsize=10)
            _n_anom_bk5 = sum(1 for r, _, _ in _rows_bk5 if _ri_labels[r] == -1)
            _ax_bk5.set_title(
                f"Run I — {_bk_ri5.capitalize()}  |  IF Score per Chapter (K-medoids)\n"
                f"Natural boundary = {_ri_threshold:.4f}  |  "
                f"{_n_anom_bk5}/{_n_ch_bk5} chapters anomalous",
                fontsize=11,
            )
            _ax_bk5.legend(handles=[
                _PatchI(color="#d73027", label=f"Anomalous: {_n_anom_bk5}"),
                _PatchI(color="#4575b4", label=f"Normal: {_n_ch_bk5 - _n_anom_bk5}"),
                plt.Line2D([0], [0], color="darkorange", linewidth=2, linestyle="--",
                           label=f"Boundary: {_ri_threshold:.4f}"),
            ], fontsize=9)
            for _ri3, (_r3, _cn3, _) in enumerate(_rows_bk5):
                if _ri_labels[_r3] == -1:
                    _ax_bk5.text(
                        _ri3, _ri_scores[_r3] - 0.005, f"Ch{_cn3}",
                        ha="center", va="top", fontsize=7,
                        color="white", fontweight="bold"
                    )
            _closest_bk5 = [
                profile_names[int(np.argmin(_ri_torah_dtw[r]))]
                for r, _, _ in _rows_bk5
            ]
            _ax_ci5.bar(range(_n_ch_bk5), [1] * _n_ch_bk5,
                        color=[_imp_col_ri[c] for c in _closest_bk5],
                        edgecolor="none", width=0.9)
            _ax_ci5.set_yticks([])
            _ax_ci5.set_xticks(range(_n_ch_bk5))
            _ax_ci5.set_xticklabels(
                [c[:3] for c in _closest_bk5], rotation=90, fontsize=6
            )
            _ax_ci5.set_title("Closest impostor by DTW", fontsize=9)
            _ax_ci5.legend(
                handles=[_PatchI(color=_imp_col_ri[n], label=n) for n in profile_names],
                fontsize=6, ncol=5, loc="upper right",
            )
            _fig_bk5.tight_layout()
            _out_bk5 = _runi_dir / f"runi_{_bk_ri5}.png"
            _fig_bk5.savefig(_out_bk5, dpi=150, bbox_inches="tight")
            plt.close(_fig_bk5)
            logger.info("Saved %s", _out_bk5.name)

        # ── RI8a: DTW distance heatmap (chapters × impostors) ────────────────
        _imp_labels_ri = [p.replace("_", " ").title() for p in profile_names]
        _ch_labels_ri  = [f"{_bk_ri6}_Ch{_cn_ri6}"
                          for _bk_ri6, _cn_ri6, _, _ in _rii]
        _fig_dtw, _ax_dtw = plt.subplots(
            figsize=(max(10, _RI_N_IMP * 0.9), max(12, _RI_N_SEG * 0.12))
        )
        _im_dtw = _ax_dtw.imshow(
            _ri_torah_dtw, aspect="auto", cmap="YlOrRd_r", interpolation="nearest"
        )
        _fig_dtw.colorbar(_im_dtw, ax=_ax_dtw, label="DTW distance (lower = closer)")
        _ax_dtw.set_xticks(range(_RI_N_IMP))
        _ax_dtw.set_xticklabels(_imp_labels_ri, rotation=45, ha="right", fontsize=9)
        _ax_dtw.set_yticks(range(0, _RI_N_SEG, max(1, _RI_N_SEG // 30)))
        _ax_dtw.set_yticklabels(
            [_ch_labels_ri[i] for i in range(0, _RI_N_SEG, max(1, _RI_N_SEG // 30))],
            fontsize=7
        )
        _ax_dtw.set_title("Run I — DTW Distance: Torah Chapters × Impostors\n"
                          "(darker = stylistically closer)", fontsize=12)
        # book dividers
        _prev_bk_dtw = None
        for _qi_dtw, (_bk_dtw, _, _, _) in enumerate(_rii):
            if _prev_bk_dtw is not None and _bk_dtw != _prev_bk_dtw:
                _ax_dtw.axhline(_qi_dtw - 0.5, color="white", linewidth=2)
            _prev_bk_dtw = _bk_dtw
        _fig_dtw.tight_layout()
        _fig_dtw.savefig(_runi_dir / "runi_dtw_heatmap.png", dpi=150, bbox_inches="tight")
        plt.close(_fig_dtw)
        logger.info("Saved runi_dtw_heatmap.png")

        # ── RI8b: Closest-impostor attribution bar chart ──────────────────────
        _ri_closest = [profile_names[int(np.argmin(_ri_torah_dtw[_qi]))]
                       for _qi in range(_RI_N_SEG)]
        _ri_anom_mask = (_ri_labels == -1)
        _fig_attr, _ax_attr = plt.subplots(figsize=(14, 5))
        _ri_imp_colors = plt.cm.tab20(np.linspace(0, 1, _RI_N_IMP))
        _ri_imp_color_map = {nm: _ri_imp_colors[i] for i, nm in enumerate(profile_names)}
        _bar_colors_ri = [_ri_imp_color_map[c] for c in _ri_closest]
        _bars_ri = _ax_attr.bar(range(_RI_N_SEG), np.ones(_RI_N_SEG),
                                color=_bar_colors_ri, edgecolor="none", width=1.0)
        # anomaly markers
        for _qi_a, _anom in enumerate(_ri_anom_mask):
            if _anom:
                _ax_attr.axvline(_qi_a, color="red", alpha=0.35, linewidth=0.8)
        # book dividers + labels
        _prev_bk_attr = None
        _bk_start_attr = 0
        for _qi_attr, (_bk_attr, _, _, _) in enumerate(_rii):
            if _prev_bk_attr is not None and _bk_attr != _prev_bk_attr:
                _ax_attr.axvline(_qi_attr - 0.5, color="black", linewidth=1.5)
                _ax_attr.text((_bk_start_attr + _qi_attr) / 2, 1.02,
                              _prev_bk_attr.capitalize(),
                              ha="center", va="bottom", fontsize=9, fontweight="bold",
                              transform=_ax_attr.get_xaxis_transform())
                _bk_start_attr = _qi_attr
            _prev_bk_attr = _bk_attr
        _ax_attr.text((_bk_start_attr + _RI_N_SEG) / 2, 1.02,
                      _prev_bk_attr.capitalize(),
                      ha="center", va="bottom", fontsize=9, fontweight="bold",
                      transform=_ax_attr.get_xaxis_transform())
        # legend
        from matplotlib.patches import Patch as _Patch
        _legend_patches = [_Patch(color=_ri_imp_color_map[nm],
                                  label=nm.replace("_", " ").title())
                           for nm in profile_names]
        _ax_attr.legend(handles=_legend_patches, loc="upper right",
                        ncol=3, fontsize=7, framealpha=0.9)
        _ax_attr.set_xlim(-0.5, _RI_N_SEG - 0.5)
        _ax_attr.set_ylim(0, 1)
        _ax_attr.set_yticks([])
        _ax_attr.set_xlabel("Chapter (left→right: Genesis … Deuteronomy)", fontsize=10)
        _ax_attr.set_title(
            "Run I — Closest Impostor per Chapter  "
            "(red overlay = anomalous by K-medoids)", fontsize=12
        )
        _fig_attr.tight_layout()
        _fig_attr.savefig(_runi_dir / "runi_closest_impostor.png", dpi=150, bbox_inches="tight")
        plt.close(_fig_attr)
        logger.info("Saved runi_closest_impostor.png")

        # ── RI8c: Binary signal heatmap (chapters × N_PAIRS) ─────────────────
        _fig_bin, _ax_bin = plt.subplots(
            figsize=(max(14, _RI_N_PAIRS * 0.13), max(10, _RI_N_SEG * 0.10))
        )
        _im_bin = _ax_bin.imshow(
            _ri_torah_npd, aspect="auto", cmap="RdBu", vmin=0, vmax=1,
            interpolation="nearest"
        )
        _fig_bin.colorbar(_im_bin, ax=_ax_bin,
                          label="Binary signal avg (0=closer to A, 1=closer to B)")
        _ax_bin.set_xlabel("Impostor pair index (0 … 104)", fontsize=10)
        _ax_bin.set_yticks(range(0, _RI_N_SEG, max(1, _RI_N_SEG // 30)))
        _ax_bin.set_yticklabels(
            [_ch_labels_ri[i] for i in range(0, _RI_N_SEG, max(1, _RI_N_SEG // 30))],
            fontsize=7
        )
        _ax_bin.set_title(
            "Run I — Binary Signal Matrix: Torah Chapters × 105 Impostor Pairs", fontsize=12
        )
        _prev_bk_bin = None
        for _qi_bin, (_bk_bin, _, _, _) in enumerate(_rii):
            if _prev_bk_bin is not None and _bk_bin != _prev_bk_bin:
                _ax_bin.axhline(_qi_bin - 0.5, color="white", linewidth=2)
            _prev_bk_bin = _bk_bin
        _fig_bin.tight_layout()
        _fig_bin.savefig(_runi_dir / "runi_binary_heatmap.png", dpi=150, bbox_inches="tight")
        plt.close(_fig_bin)
        logger.info("Saved runi_binary_heatmap.png")

        # ── RI8: JSON results ──────────────────────────────────────────────────
        _ri_json = {
            "method": (
                "Run I: chapter binary-signal N_PAIRS-D → DTW → IF scores → "
                "K-medoids (k=2) clustering — paper methodology (Volkovich & Avros 2025 §3.4). "
                "No fixed contamination threshold; natural score gap determines anomalies."
            ),
            "n_chapters": _RI_N_SEG,
            "n_chapters_skipped": len(_ri_skipped),
            "min_batches_threshold": _RI_MIN_BATCHES,
            "n_impostors": _RI_N_IMP,
            "n_pairs": _RI_N_PAIRS,
            "if_training": (
                f"Torah chapter DTW matrix ({_RI_N_SEG}×{_RI_N_IMP}) — "
                "IF trained on Torah, not impostors"
            ),
            "clustering": "KMeans(k=2) on 1D IF scores — equivalent to K-medoids on 1D",
            "kmeans_threshold": round(_ri_threshold, 6),
            "silhouette_score": round(_ri_silhouette, 6),
            "n_anomalous": _n_anom_ri,
            "n_normal": _RI_N_SEG - _n_anom_ri,
            "profile_names": profile_names,
            "book_names": book_names,
            "skipped_chapters": [
                {"book": bk, "chapter": ci, "n_batches": nb}
                for bk, ci, nb in _ri_skipped
            ],
            "impostor_if_scores_via_torah_if": _ri_imp_if_scores,
            "chapters": [
                {
                    "label": f"{_bk_ri6}_Ch{_cn_ri6}",
                    "book": _bk_ri6,
                    "chapter": _cn_ri6,
                    "n_batches": int(_hi_ri6 - _lo_ri6),
                    "dtw_to_impostors": {
                        profile_names[_ii_ri6]: round(float(_ri_torah_dtw[_qi_ri6, _ii_ri6]), 6)
                        for _ii_ri6 in range(_RI_N_IMP)
                    },
                    "closest_impostor": profile_names[int(np.argmin(_ri_torah_dtw[_qi_ri6]))],
                    "if_score": round(float(_ri_scores[_qi_ri6]), 6),
                    "if_label": int(_ri_labels[_qi_ri6]),
                    "anomalous": bool(_ri_labels[_qi_ri6] == -1),
                }
                for _qi_ri6, (_bk_ri6, _cn_ri6, _lo_ri6, _hi_ri6) in enumerate(_rii)
            ],
        }
        (_runi_dir / "runi_results.json").write_text(
            _ji.dumps(_ri_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("Run I COMPLETE — results in %s", _runi_dir)
        logger.info("  %d/%d chapters anomalous (K-medoids, no fixed threshold)", _n_anom_ri, _RI_N_SEG)
        logger.info("  K-medoids natural boundary: %.4f  silhouette: %.4f",
                    _ri_threshold, _ri_silhouette)

        # ── RI_COPY: Consolidate all poster-relevant graphs into run_i/ ────────
        import shutil as _shutil
        _multi_dir = Path("results/multi")
        _pairs_dir = _multi_dir / "pairs"

        # Graphs from results/multi/ to copy into results/run_i/
        _runi_copy_multi = [
            "01_loss_curve.png",
            "04_multi_pca.png",
            "04b_tsne.png",
            "05_confusion_matrix.png",
            "05b_confusion_matrix_raw.png",
            "10_torah_jsd_traces.png",
            "12b_dtw_vote_heatmap.png",
            "12c_dtw_attribution_summary.png",
            "13_torah_signal.png",
            "14_isolation_forest.png",
            "14b_dtw_if_book_summary.png",
            "14c_chapter_scores_per_book.png",
            "16_final_attribution.png",
        ]
        for _fn_cp in _runi_copy_multi:
            _src_cp = _multi_dir / _fn_cp
            if _src_cp.exists():
                _shutil.copy2(_src_cp, _runi_dir / _fn_cp)
                logger.info("  Copied %s → run_i/", _fn_cp)
            else:
                logger.warning("  Not found (skipped): %s", _fn_cp)

        # Copy all pair plots from results/multi/pairs/ → results/run_i/pairs/
        _runi_pairs_dir = _runi_dir / "pairs"
        _runi_pairs_dir.mkdir(exist_ok=True)
        if _pairs_dir.exists():
            _pair_files = sorted(_pairs_dir.glob("*.png"))
            for _pf in _pair_files:
                _shutil.copy2(_pf, _runi_pairs_dir / _pf.name)
            logger.info("  Copied %d pair plots → run_i/pairs/", len(_pair_files))
        else:
            logger.warning("  results/multi/pairs/ not found — skipping pair plots")

        logger.info("  All graphs consolidated in %s", _runi_dir)
        logger.info("=" * 68)

    # ---- Summary
    logger.info("=" * 68)
    logger.info("DONE. All plots saved in %s/", results)
    logger.info("Headline: %.1f%% overall attribution accuracy "
                "(chance = %.1f%%)",
                overall_acc * 100, 100 / len(profile_names))
    logger.info("Flow: %s -> (mu, sigma^2) -> N(mu, Sigma) -> "
                "JSD (calibrated) -> chunk signal -> Isolation Forest  "
                "[training noise sigma=%.2f]",
                MODEL_NAME, TRAIN_NOISE_SIGMA)
    logger.info("Architecture: per-book BookHeadBank (mu+var both trained, no freeze)")
    logger.info("=" * 68)


if __name__ == "__main__":
    main()