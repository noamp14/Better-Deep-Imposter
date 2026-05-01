"""End-to-end pipeline demo — train, embed, detect, and plot.

Runs the full Deep Impostor flow on the two downloaded impostor books
(Ben Sira and Pirkei Avot) and produces five plots in `results/`:

    01_loss_curve.png        — contrastive training convergence
    02_profile_map.png       — PCA chunk cloud with profile centroids
    03_latent_scatter.png    — PCA scatter + logistic decision boundary
    04_anomaly_signal.png    — binary signal + Isolation Forest scores
    05_jsd_per_chunk.png     — NEW: per-chunk JSD to each profile (diagnostic)

Tune the constants at the top for speed vs. quality.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer

from data import load_corpus
from distances import jsd_gaussian
from losses import ImpostorPairDataset, JSDContrastiveLoss
from model import GaussianMsBERT
from preprocessing import chunk_tokens, pad_and_mask
from profiles import build_profile, embed_all_chunks
from utils import CHUNK_SIZE, MODEL_NAME, set_seed, setup_logging


# ==========================
# Tunable demo hyperparameters
# ==========================
EPOCHS = 15
TRAIN_BATCH_SIZE = 8
LEARNING_RATE = 2e-5
MAX_TRAIN_PAIRS = 250
MYSTERY_DOC_CHUNKS = 21
SCATTER_CHUNKS_PER_AUTHOR = 60


# ======
# Plots
# ======
def plot_loss_curve(losses, out_path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(losses) + 1), losses, marker="o",
            color="#d62728", lw=2)
    ax.set_title("Contrastive training -- geometric separator")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("JSD margin loss")
    ax.set_xticks(range(1, len(losses) + 1))
    ax.grid(True, alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    return fig


def plot_profile_map(profile_a, profile_b, pca, out_path):
    """Profiles + chunk clouds in shared PCA space.

    Each author's chunks are projected by the same PCA. Profile centroids
    are drawn as big stars; 1-sigma circles around each centroid use the
    trace of the profile variance as a scalar radius proxy.
    """
    mus_a_2d = pca.transform(profile_a.chunk_mus.numpy())
    mus_b_2d = pca.transform(profile_b.chunk_mus.numpy())
    mu_a_2d = pca.transform(profile_a.mu.numpy().reshape(1, -1))[0]
    mu_b_2d = pca.transform(profile_b.mu.numpy().reshape(1, -1))[0]

    # Scalar spread proxy: sqrt of mean profile variance across projected dims
    r_a = float(np.sqrt(profile_a.var.mean().item()))
    r_b = float(np.sqrt(profile_b.var.mean().item()))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(mus_a_2d[:, 0], mus_a_2d[:, 1], c="#d62728", s=22,
               alpha=0.5, label=f"{profile_a.name} chunks")
    ax.scatter(mus_b_2d[:, 0], mus_b_2d[:, 1], c="#1f77b4", s=22,
               alpha=0.5, label=f"{profile_b.name} chunks")
    ax.plot(*mu_a_2d, "*", color="#d62728", ms=22,
            markeredgecolor="black", markeredgewidth=1.0,
            label=f"{profile_a.name} profile mu")
    ax.plot(*mu_b_2d, "*", color="#1f77b4", ms=22,
            markeredgecolor="black", markeredgewidth=1.0,
            label=f"{profile_b.name} profile mu")
    ax.add_patch(plt.Circle(mu_a_2d, r_a, fill=False,
                            color="#d62728", lw=1.5, ls="--"))
    ax.add_patch(plt.Circle(mu_b_2d, r_b, fill=False,
                            color="#1f77b4", lw=1.5, ls="--"))
    ax.set_title("Probabilistic profiles in PCA space (1-sigma circles)")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    return fig


def plot_latent_scatter(profile_a, profile_b, target_mus, pca, out_path):
    bs_2d = pca.transform(profile_a.chunk_mus.numpy())[:SCATTER_CHUNKS_PER_AUTHOR]
    pa_2d = pca.transform(profile_b.chunk_mus.numpy())[:SCATTER_CHUNKS_PER_AUTHOR]
    tgt_2d = pca.transform(target_mus)

    clf = LogisticRegression().fit(
        np.vstack([bs_2d, pa_2d]),
        np.array([0] * len(bs_2d) + [1] * len(pa_2d)),
    )
    all_2d = np.vstack([bs_2d, pa_2d, tgt_2d])
    x_min, x_max = all_2d[:, 0].min() - 0.5, all_2d[:, 0].max() + 0.5
    y_min, y_max = all_2d[:, 1].min() - 0.5, all_2d[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200),
    )
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.contourf(xx, yy, Z, cmap=plt.cm.RdBu, alpha=0.25)
    ax.scatter(bs_2d[:, 0], bs_2d[:, 1], c="#d62728", s=28,
               label=f"{profile_a.name} chunks", alpha=0.75)
    ax.scatter(pa_2d[:, 0], pa_2d[:, 1], c="#1f77b4", s=28,
               label=f"{profile_b.name} chunks", alpha=0.75)
    ax.scatter(tgt_2d[:, 0], tgt_2d[:, 1], c="black", marker="X", s=120,
               edgecolors="yellow", linewidth=1.5,
               label="Mystery doc chunks")
    ax.set_title("Latent space (PCA) with logistic decision boundary")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    return fig


def plot_anomaly_signal(signal, scores, preds, splice_range, out_path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.step(range(len(signal)), signal, where="mid", lw=2, color="#1f77b4")
    ax1.scatter(range(len(signal)), signal, c="#1f77b4", s=50, zorder=3)
    ax1.axvspan(splice_range[0], splice_range[1], alpha=0.2, color="orange",
                label="Ground-truth splice (Pirkei Avot)")
    ax1.set_ylabel("Attribution\n(0=BS, 1=PA)")
    ax1.set_ylim(-0.2, 1.2)
    ax1.set_title("Deep Impostor signal + Isolation Forest scores")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3, ls="--")

    colors = ["#d62728" if p == -1 else "#2ca02c" for p in preds]
    ax2.bar(range(len(scores)), scores, color=colors)
    ax2.axvspan(splice_range[0], splice_range[1], alpha=0.2, color="orange")
    ax2.set_xlabel("Chunk index")
    ax2.set_ylabel("Anomaly score\n(red = flagged)")
    ax2.axhline(0, color="black", lw=0.5)
    ax2.grid(True, alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    return fig


def plot_jsd_per_chunk(d_to_a, d_to_b, splice_range, name_a, name_b, out_path):
    """Diagnostic: per-chunk JSD to each profile.

    Reading this plot: in the splice region, the line for the *source of the
    splice* should drop below the other. If both lines stay roughly parallel,
    the classifier can't tell the two apart — profiles are too similar.
    """
    n = len(d_to_a)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, d_to_a, marker="o", lw=2, color="#d62728",
            label=f"JSD to {name_a} profile")
    ax.plot(x, d_to_b, marker="s", lw=2, color="#1f77b4",
            label=f"JSD to {name_b} profile")
    ax.axvspan(splice_range[0], splice_range[1], alpha=0.2, color="orange",
               label=f"Ground-truth splice ({name_b})")
    ax.set_xlabel("Chunk index")
    ax.set_ylabel("JSD")
    ax.set_title("Per-chunk divergence to each profile (diagnostic)")
    ax.legend()
    ax.grid(True, alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    return fig


# ==================
# Pipeline helpers
# ==================
def jsd_to_profile(chunk_mus, chunk_vars, profile_mu, profile_var):
    """JSD from each chunk to a single profile. Returns array of shape (N,)."""
    n = chunk_mus.shape[0]
    mu_p = profile_mu.unsqueeze(0).expand(n, -1)
    var_p = profile_var.unsqueeze(0).expand(n, -1)
    return jsd_gaussian(chunk_mus, chunk_vars, mu_p, var_p).numpy()


def detect(signal, contamination=0.3):
    X = np.array(signal).reshape(-1, 1)
    clf = IsolationForest(random_state=42, contamination=contamination)
    preds = clf.fit_predict(X)
    scores = clf.decision_function(X)
    return preds, scores


# =====
# Main
# =====
def main():
    # Force UTF-8 on Windows stdout so Hebrew / math symbols don't crash logger
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except AttributeError:
            pass

    logger = setup_logging()
    set_seed()
    results = Path("results")
    results.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    if device.type == "cpu":
        logger.warning(
            "No CUDA -- training will take ~5-10 minutes. "
            "For faster runs, reduce EPOCHS or MAX_TRAIN_PAIRS at the top of this file."
        )

    # ---- Step 1: load data
    logger.info("=" * 60)
    logger.info("STEP 1 -- loading corpora")
    logger.info("=" * 60)
    try:
        ben_sira = load_corpus("corpora/ben_sira.txt")
        pirkei_avot = load_corpus("corpora/pirkei_avot.txt")
    except FileNotFoundError:
        logger.error("Missing corpora. Run `python fetch_impostors.py corpora` first.")
        sys.exit(1)
    logger.info("Ben Sira: %d chars | Pirkei Avot: %d chars",
                len(ben_sira), len(pirkei_avot))

    # ---- Step 2: model
    logger.info("=" * 60)
    logger.info("STEP 2 -- loading MsBERT")
    logger.info("=" * 60)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = GaussianMsBERT().to(device)
    logger.info("Model loaded: hidden_size=%d", model.hidden_size)

    # ---- Step 3: train geometric separator
    logger.info("=" * 60)
    logger.info("STEP 3 -- training geometric separator (contrastive)")
    logger.info("=" * 60)
    dataset = ImpostorPairDataset(
        {"ben_sira": ben_sira, "pirkei_avot": pirkei_avot},
        tokenizer, chunk_size=CHUNK_SIZE,
    )
    if len(dataset) > MAX_TRAIN_PAIRS:
        dataset = Subset(dataset, range(MAX_TRAIN_PAIRS))
    n_batches = (len(dataset) + TRAIN_BATCH_SIZE - 1) // TRAIN_BATCH_SIZE
    logger.info("Pairs: %d | batches/epoch: %d", len(dataset), n_batches)

    loader = DataLoader(dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = JSDContrastiveLoss(margin=1.0)

    epoch_losses = []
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
            if i % 10 == 0:
                logger.info("  epoch %d batch %d/%d loss=%.4f",
                            ep, i, n_batches, loss.item())
        avg = total / len(loader)
        epoch_losses.append(avg)
        logger.info("Epoch %d/%d complete | avg loss = %.4f", ep, EPOCHS, avg)

    plot_loss_curve(epoch_losses, results / "01_loss_curve.png")
    logger.info("Saved %s", results / "01_loss_curve.png")

    # ---- Step 4: build real profiles (over every chunk of each corpus)
    logger.info("=" * 60)
    logger.info("STEP 4 -- building full-corpus probabilistic profiles")
    logger.info("=" * 60)
    profile_a = build_profile(
        "Ben Sira", ben_sira, model, tokenizer, device, CHUNK_SIZE
    )
    profile_b = build_profile(
        "Pirkei Avot", pirkei_avot, model, tokenizer, device, CHUNK_SIZE
    )

    jsd_ab = jsd_gaussian(
        profile_a.mu.unsqueeze(0), profile_a.var.unsqueeze(0),
        profile_b.mu.unsqueeze(0), profile_b.var.unsqueeze(0),
    ).item()
    logger.info("JSD(Ben Sira || Pirkei Avot) = %.4f", jsd_ab)

    # Fit PCA once on the combined chunk means — Plots 2,3,4 share coordinates
    all_mus = np.vstack([
        profile_a.chunk_mus.numpy(),
        profile_b.chunk_mus.numpy(),
    ])
    pca = PCA(n_components=2).fit(all_mus)

    plot_profile_map(profile_a, profile_b, pca,
                     results / "02_profile_map.png")
    logger.info("Saved %s", results / "02_profile_map.png")

    # ---- Step 5: synthetic mystery document
    logger.info("=" * 60)
    logger.info("STEP 5 -- building synthetic mystery document")
    logger.info("=" * 60)
    bs_tok = tokenizer(ben_sira, add_special_tokens=False)["input_ids"]
    pa_tok = tokenizer(pirkei_avot, add_special_tokens=False)["input_ids"]
    n_per_part = (MYSTERY_DOC_CHUNKS // 3) * CHUNK_SIZE
    bs_start = 1000   # pull from later in BS to avoid overlap with profile head
    bs_a = bs_tok[bs_start: bs_start + n_per_part]
    bs_c = bs_tok[bs_start + n_per_part: bs_start + 2 * n_per_part]
    pa_splice = pa_tok[500: 500 + n_per_part]
    mystery = bs_a + pa_splice + bs_c
    splice_start = MYSTERY_DOC_CHUNKS // 3
    splice_end = 2 * (MYSTERY_DOC_CHUNKS // 3)
    logger.info("Mystery doc: %d chunks; splice ground truth at chunks [%d, %d)",
                MYSTERY_DOC_CHUNKS, splice_start, splice_end)

    # Embed the mystery doc using the same per-chunk function used for profiles
    pad_id = tokenizer.pad_token_id or 0
    mystery_chunks = chunk_tokens(mystery, CHUNK_SIZE)[:MYSTERY_DOC_CHUNKS]
    mus = []
    vars_ = []
    model.eval()
    with torch.no_grad():
        for ch in mystery_chunks:
            pm = pad_and_mask(ch, CHUNK_SIZE, pad_id=pad_id)
            ids = pm["input_ids"].unsqueeze(0).to(device)
            mask = pm["attention_mask"].unsqueeze(0).to(device)
            mu, var = model(ids, mask)
            mus.append(mu.squeeze(0).cpu())
            vars_.append(var.squeeze(0).cpu())
    target_mus = torch.stack(mus)
    target_vars = torch.stack(vars_)

    # ---- Step 6: per-chunk JSD to each profile, signal, anomaly detection
    logger.info("=" * 60)
    logger.info("STEP 6 -- JSD distances, signal, anomaly detection")
    logger.info("=" * 60)
    d_to_a = jsd_to_profile(target_mus, target_vars, profile_a.mu, profile_a.var)
    d_to_b = jsd_to_profile(target_mus, target_vars, profile_b.mu, profile_b.var)
    signal = (d_to_a > d_to_b).astype(int)  # 0 = closer to A, 1 = closer to B
    logger.info("JSD to %-12s: %s",
                profile_a.name, np.array2string(d_to_a, precision=2))
    logger.info("JSD to %-12s: %s",
                profile_b.name, np.array2string(d_to_b, precision=2))
    logger.info("Signal (0=BS, 1=PA): %s", signal.tolist())

    preds, scores = detect(signal, contamination=0.3)
    flagged = [i for i, p in enumerate(preds) if p == -1]
    logger.info("Flagged chunks: %s", flagged)

    # How many of the 7 splice chunks were correctly identified?
    splice_set = set(range(splice_start, splice_end))
    correct_in_splice = sum(1 for i in splice_set if signal[i] == 1)
    logger.info(
        "Splice recovery: %d/%d splice chunks labelled as %s",
        correct_in_splice, len(splice_set), profile_b.name,
    )

    plot_jsd_per_chunk(d_to_a, d_to_b, (splice_start, splice_end),
                       profile_a.name, profile_b.name,
                       results / "05_jsd_per_chunk.png")
    logger.info("Saved %s", results / "05_jsd_per_chunk.png")

    plot_anomaly_signal(signal, scores, preds,
                        (splice_start, splice_end),
                        results / "04_anomaly_signal.png")
    logger.info("Saved %s", results / "04_anomaly_signal.png")

    # ---- Step 7: latent scatter
    logger.info("=" * 60)
    logger.info("STEP 7 -- latent scatter plot")
    logger.info("=" * 60)
    plot_latent_scatter(profile_a, profile_b, target_mus.numpy(), pca,
                        results / "03_latent_scatter.png")
    logger.info("Saved %s", results / "03_latent_scatter.png")

    # ---- Summary
    logger.info("=" * 60)
    logger.info("DONE. Plots saved in %s/", results)
    logger.info("  01_loss_curve.png        -- training convergence")
    logger.info("  02_profile_map.png       -- PCA with profile centroids")
    logger.info("  03_latent_scatter.png    -- PCA decision boundary")
    logger.info("  04_anomaly_signal.png    -- anomaly detection result")
    logger.info("  05_jsd_per_chunk.png     -- per-chunk divergences (diagnostic)")
    logger.info("=" * 60)
    logger.info("Close the plot window(s) to exit.")
    plt.show()


if __name__ == "__main__":
    main()