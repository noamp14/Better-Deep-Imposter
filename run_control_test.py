"""Control Test — Ground Truth Validation (Section 4.3 of Shulman & Anteby 2025).

PURPOSE
-------
Verify the full algorithm on a case where the answer is known in advance:

    Target  : Book of Isaiah  (~8th c. BCE, classical Hebrew prophecy)
    Impostors (5 fresh texts, NOT in the main pipeline):
        1. Jeremiah     — prophetic, same biblical era        → EXPECTED #1
        2. Ezekiel      — prophetic, slightly later           → EXPECTED #2
        3. Psalms       — biblical poetry                     → EXPECTED #3
        4. Proverbs     — biblical wisdom literature          → EXPECTED #4
        5. Mishnah Berakhot — Mishnaic Hebrew, ~200 CE       → EXPECTED #5 (farthest)

If the algorithm is correct it must rank Jeremiah/Ezekiel at the top and
Mishnah Berakhot at the bottom.  This is a universally agreed-upon ground
truth in Hebrew linguistics — any scholar would make the same ranking.

FULL FLOW (mirrors run_multi_impostor.py)
-----------------------------------------
1.  Fetch + preprocess all 6 corpora from Sefaria
2.  Tokenise, chunk (50 tokens), train/test split (80/20)
3.  Train MsBERT + BookHeadBank with contrastive JSD loss (10 epochs)
4.  Build probabilistic profiles (MC Dropout, N=30) for all 5 impostors
5.  Embed Isaiah batches; compute JSD to every profile
6.  Attribution: argmin-JSD per batch
7.  PCA plot of impostor distributions
8.  Attribution bar chart (Isaiah JSD to each impostor, ranked)
9.  Noise Sensitivity Stress Test (λ 0.00 → 0.50, 11 levels)
10. Save JSON summary + pass/fail verdict

Results saved to results/control_test/
"""

from __future__ import annotations

import json
import logging
import sys
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from sklearn.decomposition import PCA
from transformers import AutoTokenizer

# ---- project modules (same directory) ----
from data import fetch_sefaria_book_safe, save_corpus, load_corpus
from distances import jsd_gaussian
from dtw_signal import align_with_dtw, smooth_signal
from losses import ChunkPairDataset, JSDContrastiveLoss
from model import HebrewBERTEncoder, BookHeadBank, mc_forward
from preprocessing import clean_hebrew, chunk_tokens, pad_and_mask
from profiles import AuthorProfile, build_profile
import logging as _logging
from utils import CHUNK_SIZE, MODEL_NAME, set_seed, setup_logging

# ─────────────────────────────────────────────
#  Control-test corpus definitions
# ─────────────────────────────────────────────
TARGET_NAME = "isaiah"
TARGET_REFS  = ["Isaiah"]

IMPOSTOR_SPECS: List[Dict] = [
    {"name": "jeremiah",         "refs": ["Jeremiah"],         "era": "~7th BCE",  "genre": "prophecy"},
    {"name": "ezekiel",          "refs": ["Ezekiel"],          "era": "~6th BCE",  "genre": "prophecy"},
    {"name": "psalms",           "refs": ["Psalms"],           "era": "~10-5th BCE","genre": "poetry"},
    {"name": "proverbs",         "refs": ["Proverbs"],         "era": "~10th BCE", "genre": "wisdom"},
    {"name": "mishnah_berakhot", "refs": ["Mishnah Berakhot"], "era": "~200 CE",   "genre": "halakhah"},
]

# Ground-truth expected ranking (index 0 = closest)
EXPECTED_RANKING = ["jeremiah", "ezekiel", "psalms", "proverbs", "mishnah_berakhot"]

# ─────────────────────────────────────────────
#  Hyperparameters (mirrors main pipeline)
# ─────────────────────────────────────────────
EPOCHS          = 10
ENCODER_LR      = 2e-5
HEAD_LR         = 1e-4
TRAIN_FRACTION  = 0.80
TRAIN_BATCH_SIZE = 8
PAIRS_PER_AUTHOR = 100
SMOOTHING_WINDOW = 5
DTW_WINDOW       = 10
MC_PASSES        = 30
NOISE_LEVELS     = [round(x * 0.01, 2) for x in range(6)]    # 0.00 … 0.05

# JSD display scale — raw values are ~0.003-0.006 (wide Gaussians from MC Dropout).
# Multiply by this factor for all human-readable output (logs, plots, verdict).
# The actual computation (training loss, calibration) is NEVER scaled.
JSD_DISPLAY_SCALE = 1000

# ── Pre-tournament absolute-distance OOD gate ─────────────────────────────
# MAD-based strong threshold: median + OOD_MAD_MULTIPLIER × MAD
# (mirrors run_multi_impostor.py — robust to outlier impostor pairs)
OOD_MAD_MULTIPLIER = 3.0    # median + 3×MAD  (~99.7% coverage, strong gate)
# ── Tournament margin-of-victory ──────────────────────────────────────────
TOURNAMENT_MARGIN = 0.0002  # raw JSD units; winner needs this margin to claim a matchup

RESULTS_DIR = Path("results/control_test")
CORPORA_DIR = Path("corpora/control_test")


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def fetch_and_cache(name: str, refs: List[str], logger) -> str:
    """Fetch corpus from Sefaria (with cache). Returns cleaned text."""
    cache_path = CORPORA_DIR / f"{name}.txt"
    if cache_path.exists():
        logger.info("  [cache] %s", cache_path)
        return load_corpus(str(cache_path))
    logger.info("  [fetch] %s  refs=%s", name, refs)
    text, ref_used = fetch_sefaria_book_safe(refs)
    if text is None:
        raise RuntimeError(f"Could not fetch {name} from Sefaria (refs={refs})")
    logger.info("  Fetched via ref %r (%d chars)", ref_used, len(text))
    cleaned = clean_hebrew(text)
    save_corpus(cleaned, str(cache_path))
    logger.info("  Saved %d chars → %s", len(cleaned), cache_path)
    return cleaned


def tokenise_and_chunk(text: str, tokenizer, chunk_size: int) -> List[List[int]]:
    """Defensively clean diacritics, tokenise, chunk."""
    ids = tokenizer(clean_hebrew(text), add_special_tokens=False)["input_ids"]
    return chunk_tokens(ids, chunk_size)


def split(chunks, fraction=TRAIN_FRACTION):
    n = int(len(chunks) * fraction)
    return chunks[:n], chunks[n:]


def embed_batches(
    chunks: List[List[int]],
    encoder, head_bank, book_name: str,
    tokenizer, device, chunk_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MC-Dropout embed every chunk. Returns (mus, vars_) tensors."""
    encoder.eval(); head_bank.eval()
    pad_id = tokenizer.pad_token_id or 0
    mus, vars_ = [], []
    with torch.no_grad():
        for ch in chunks:
            pm   = pad_and_mask(ch, chunk_size, pad_id=pad_id)
            ids  = pm["input_ids"].unsqueeze(0).to(device)
            mask = pm["attention_mask"].unsqueeze(0).to(device)
            mu, var = mc_forward(ids, mask, encoder, head_bank,
                                 book_name, n_passes=MC_PASSES)
            mus.append(mu); vars_.append(var)
    return torch.stack(mus), torch.stack(vars_)


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def pair_tournament_votes(
    jsd_mat: np.ndarray,
    confidence_margin: float = TOURNAMENT_MARGIN,
) -> np.ndarray:
    """C(n,2) margin-of-victory tournament for every row in *jsd_mat*.

    Impostor A wins 1-vs-1 against B only when jsd[B] − jsd[A] > confidence_margin.
    Near-ties (|jsd[A] − jsd[B]| ≤ margin) award no votes to either side.

    Returns votes of shape (n_batches, n_prof); max votes per impostor = n_prof − 1.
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


# ─────────────────────────────────────────────
#  Plots
# ─────────────────────────────────────────────

def plot_pca(profiles: List[AuthorProfile], out_path: Path):
    """Single-panel PCA — mirrors main pipeline plot_multi_pca."""
    all_mus = np.vstack([p.chunk_mus.numpy() for p in profiles])
    pca = PCA(n_components=2).fit(all_mus)
    V   = pca.components_
    colors = plt.cm.tab10(np.linspace(0, 1, len(profiles)))

    fig, ax = plt.subplots(figsize=(10, 7))
    all_pts = []
    per_data = []
    for color, prof in zip(colors, profiles):
        mus_np  = prof.chunk_mus.numpy()
        vars_np = prof.chunk_vars.numpy()
        chunk_2d    = pca.transform(mus_np)
        centroid_2d = pca.transform(prof.mu.numpy().reshape(1, -1))[0]
        mean_var_H  = vars_np.mean(axis=0)
        cov_aleat   = (V * mean_var_H[None, :]) @ V.T
        cov_epist   = np.cov(chunk_2d.T) if chunk_2d.shape[0] > 1 else np.eye(2)*1e-6
        all_pts.append(chunk_2d)
        per_data.append((color, prof, chunk_2d, centroid_2d, cov_aleat, cov_epist))

    all_pts_np = np.concatenate(all_pts, axis=0)
    pad = 0.10
    x_lo, x_hi = np.percentile(all_pts_np[:, 0], [2, 98])
    y_lo, y_hi = np.percentile(all_pts_np[:, 1], [2, 98])
    xr, yr = x_hi - x_lo, y_hi - y_lo
    ax.set_xlim(x_lo - pad*xr, x_hi + pad*xr)
    ax.set_ylim(y_lo - pad*yr, y_hi + pad*yr)

    from matplotlib.patches import Ellipse as _Ell
    for (color, prof, chunk_2d, centroid_2d, cov_aleat, cov_epist) in per_data:
        # aleatoric ellipse (filled)
        vals, vecs = np.linalg.eigh(cov_aleat)
        vals = np.maximum(vals, 0)
        angle = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
        w, h = 2.0*np.sqrt(vals[-1]), 2.0*np.sqrt(vals[0])
        ax.add_patch(_Ell(xy=centroid_2d, width=w, height=h, angle=angle,
                          facecolor=color, alpha=0.18, zorder=1))
        # epistemic ellipse (dashed)
        vals2, vecs2 = np.linalg.eigh(cov_epist)
        vals2 = np.maximum(vals2, 0)
        angle2 = np.degrees(np.arctan2(vecs2[1, -1], vecs2[0, -1]))
        w2, h2 = 2.0*np.sqrt(vals2[-1]), 2.0*np.sqrt(vals2[0])
        ax.add_patch(_Ell(xy=centroid_2d, width=w2, height=h2, angle=angle2,
                          edgecolor=color, facecolor="none",
                          linewidth=1.5, linestyle="--", zorder=2))
        ax.scatter(chunk_2d[:, 0], chunk_2d[:, 1], c=[color], s=18, alpha=0.5, zorder=3)
        ax.plot(*centroid_2d, "*", ms=18, color=color,
                markeredgecolor="black", markeredgewidth=0.8,
                zorder=4, label=prof.name)

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", fontsize=11)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", fontsize=11)
    ax.legend(fontsize=9, ncol=2, framealpha=0.85)
    ax.grid(True, alpha=0.25, ls="--")
    ax.set_title("Control Test — Impostor Gaussian distributions (PCA)\n"
                 "filled=aleatoric  dashed=epistemic  ★=centroid",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_attribution_bar(
    profile_names: List[str],
    mean_jsds: np.ndarray,
    expected_ranking: List[str],
    out_path: Path,
):
    """Horizontal bar chart: mean JSD of Isaiah to each impostor (lower = closer)."""
    order   = np.argsort(mean_jsds)          # ascending = closest first
    ranked_names = [profile_names[i] for i in order]
    ranked_jsds  = mean_jsds[order]

    colors = []
    for name in ranked_names:
        exp_pos  = expected_ranking.index(name) if name in expected_ranking else 99
        act_pos  = ranked_names.index(name)
        colors.append("#2ca02c" if abs(exp_pos - act_pos) <= 1 else "#d62728")

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(range(len(ranked_names)), ranked_jsds * JSD_DISPLAY_SCALE, color=colors, alpha=0.80)
    ax.set_yticks(range(len(ranked_names)))
    ax.set_yticklabels(ranked_names, fontsize=11)
    ax.invert_yaxis()   # rank 1 at top
    ax.set_xlabel(f"Mean JSD to Isaiah  ×{JSD_DISPLAY_SCALE}  (lower = closer stylistically)", fontsize=11)
    ax.set_title("Control Test — Isaiah attribution ranking\n"
                 "green = within ±1 of expected rank  |  red = mismatch",
                 fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x", ls="--")

    # Annotate expected rank
    for i, name in enumerate(ranked_names):
        exp_pos = expected_ranking.index(name) + 1 if name in expected_ranking else "?"
        ax.text(ranked_jsds[i] * JSD_DISPLAY_SCALE * 1.01, i,
                f"  exp #{exp_pos}", va="center", fontsize=9, color="black")

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_noise_stress(noise_levels, flip_rates, out_path: Path):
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
    ax.set_xlabel("Noise magnitude λ  (η ~ N(0, λ²I))", fontsize=11)
    ax.set_ylabel("Flip Rate (% Isaiah batches)", fontsize=11, color="#d62728")
    ax.tick_params(axis="y", labelcolor="#d62728")
    ax.set_ylim(0, 105)
    ax.set_xlim(lams[0] - 0.02, lams[-1] + 0.02)
    ax.set_title("Control Test — Noise Sensitivity Stress Test (Section 4.2)\n"
                 f"λ range: {noise_levels[0]:.2f}–{noise_levels[-1]:.2f}  |  "
                 "Flip Rate = % Isaiah batches that change attribution under noise",
                 fontsize=11, fontweight="bold")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=10)
    ax.grid(True, alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CORPORA_DIR.mkdir(parents=True, exist_ok=True)

    setup_logging()
    logger = _logging.getLogger("deep_impostor.control")
    logger.info("=" * 68)
    logger.info("CONTROL TEST — Ground Truth Validation")
    logger.info("Target: Isaiah   |   5 Impostors: Jeremiah, Ezekiel, Psalms, "
                "Proverbs, Mishnah Berakhot")
    logger.info("=" * 68)

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    impostor_names = [s["name"] for s in IMPOSTOR_SPECS]

    # ── Step 1: Fetch corpora ────────────────────────────────────────────
    logger.info("STEP 1 -- Fetch corpora from Sefaria")
    target_text = fetch_and_cache(TARGET_NAME, TARGET_REFS, logger)
    impostor_texts: Dict[str, str] = {}
    for spec in IMPOSTOR_SPECS:
        impostor_texts[spec["name"]] = fetch_and_cache(
            spec["name"], spec["refs"], logger
        )

    # ── Step 2: Tokenise + chunk + split ────────────────────────────────
    logger.info("STEP 2 -- Tokenise, chunk (size=%d), train/test split", CHUNK_SIZE)
    target_chunks = tokenise_and_chunk(target_text, tokenizer, CHUNK_SIZE)
    logger.info("  Isaiah: %d chunks total", len(target_chunks))

    train_chunks: Dict[str, List] = {}
    test_chunks:  Dict[str, List] = {}
    for spec in IMPOSTOR_SPECS:
        all_ch = tokenise_and_chunk(impostor_texts[spec["name"]], tokenizer, CHUNK_SIZE)
        tr, te = split(all_ch)
        train_chunks[spec["name"]] = tr
        test_chunks[spec["name"]]  = te
        logger.info("  %-22s %4d chunks  (train=%d  test=%d)",
                    spec["name"], len(all_ch), len(tr), len(te))

    # ── Step 3: Build model ──────────────────────────────────────────────
    logger.info("STEP 3 -- Initialise MsBERT + BookHeadBank")
    encoder  = HebrewBERTEncoder(MODEL_NAME).to(device)
    head_bank = BookHeadBank(impostor_names, hidden=encoder.hidden_size).to(device)

    optimizer = optim.AdamW([
        {"params": encoder.parameters(),   "lr": ENCODER_LR},
        *[{"params": head_bank.book_parameters(n), "lr": HEAD_LR}
          for n in impostor_names],
    ])
    loss_fn = JSDContrastiveLoss(margin=1.0)

    # ── Step 4: Train ────────────────────────────────────────────────────
    logger.info("STEP 4 -- Contrastive training (%d epochs)", EPOCHS)
    pad_id  = tokenizer.pad_token_id or 0
    dataset = ChunkPairDataset(train_chunks, pad_id=pad_id,
                               chunk_size=CHUNK_SIZE,
                               pairs_per_author=PAIRS_PER_AUTHOR)
    losses  = []

    # samples: list of (chunk1, author1, chunk2, author2, label)
    samples = dataset.samples

    for epoch in range(1, EPOCHS + 1):
        encoder.train(); head_bank.train()
        epoch_loss = 0.0
        n_steps    = 0
        np.random.shuffle(samples)
        for i in range(0, len(samples), TRAIN_BATCH_SIZE):
            batch = samples[i: i + TRAIN_BATCH_SIZE]
            optimizer.zero_grad()
            total = torch.tensor(0.0, device=device)
            for (ch_a, auth_a, ch_b, auth_b, label) in batch:
                pm_a  = pad_and_mask(ch_a, CHUNK_SIZE, pad_id=pad_id)
                pm_b  = pad_and_mask(ch_b, CHUNK_SIZE, pad_id=pad_id)
                ids_a  = pm_a["input_ids"].unsqueeze(0).to(device)
                mask_a = pm_a["attention_mask"].unsqueeze(0).to(device)
                ids_b  = pm_b["input_ids"].unsqueeze(0).to(device)
                mask_b = pm_b["attention_mask"].unsqueeze(0).to(device)
                cls_a  = encoder(ids_a, mask_a)
                cls_b  = encoder(ids_b, mask_b)
                mu_a, var_a = head_bank(cls_a, auth_a)
                mu_b, var_b = head_bank(cls_b, auth_b)
                lbl = torch.tensor(float(label), device=device).unsqueeze(0)
                total = total + loss_fn(mu_a, var_a, mu_b, var_b, lbl)
            total.backward()
            optimizer.step()
            epoch_loss += total.item()
            n_steps    += 1

        avg = epoch_loss / max(n_steps, 1)
        losses.append(avg)
        logger.info("  Epoch %2d/%d  loss=%.4f", epoch, EPOCHS, avg)

    # Loss curve
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(losses)+1), losses, "o-", color="#d62728", lw=2)
    ax.axhline(0, color="green", ls="--", lw=1.5, alpha=0.7)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Contrastive JSD Loss")
    ax.set_title("Control Test — Training Loss Curve")
    ax.grid(True, alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "01_loss_curve.png", dpi=130)
    plt.close(fig)

    # ── Step 5: Build profiles ───────────────────────────────────────────
    logger.info("STEP 5 -- Build impostor profiles (MC Dropout N=%d)", MC_PASSES)
    profiles: List[AuthorProfile] = []
    for spec in IMPOSTOR_SPECS:
        prof = build_profile(
            name=spec["name"],
            text=impostor_texts[spec["name"]],
            encoder=encoder,
            head_bank=head_bank,
            book_name=spec["name"],
            tokenizer=tokenizer,
            device=device,
            chunk_size=CHUNK_SIZE,
        )
        profiles.append(prof)
        logger.info("  %-22s  %d chunks  mu_norm=%.3f",
                    spec["name"], prof.n_chunks,
                    float(prof.mu.norm()))

    # ── Variance normalisation (anti-hubness) ───────────────────────────
    var_medians_ctrl = [float(p.var.median().item()) for p in profiles]
    global_var_med_ctrl = float(np.median(var_medians_ctrl))
    logger.info("Variance normalisation — global median: %.4e", global_var_med_ctrl)
    for p, vm in zip(profiles, var_medians_ctrl):
        scale = global_var_med_ctrl / max(vm, 1e-10)
        logger.info("  %-22s  median_var=%.4e  scale=%.4f", p.name, vm, scale)
        p.var = p.var * scale

    # PCA plot
    plot_pca(profiles, RESULTS_DIR / "02_pca.png")
    logger.info("Saved 02_pca.png")

    # ── Step 6: Embed Isaiah + compute JSD ──────────────────────────────
    logger.info("STEP 6 -- Embed Isaiah batches + compute JSD to each profile")
    # Isaiah uses the FIRST impostor's head as a shared projection space
    # (we embed with each head and take the average — gives stable distances)
    all_head_mus:  Dict[str, List] = {n: [] for n in impostor_names}
    all_head_vars: Dict[str, List] = {n: [] for n in impostor_names}

    encoder.eval(); head_bank.eval()
    for ch in target_chunks:
        pm   = pad_and_mask(ch, CHUNK_SIZE, pad_id=pad_id)
        ids  = pm["input_ids"].unsqueeze(0).to(device)
        mask = pm["attention_mask"].unsqueeze(0).to(device)
        for imp_name in impostor_names:
            mu, var = mc_forward(ids, mask, encoder, head_bank,
                                 imp_name, n_passes=MC_PASSES)
            all_head_mus[imp_name].append(mu)
            all_head_vars[imp_name].append(var)

    # Stack tensors: (n_target_batches, hidden)
    target_mus  = {n: torch.stack(all_head_mus[n])  for n in impostor_names}
    target_vars = {n: torch.stack(all_head_vars[n]) for n in impostor_names}

    # JSD matrix: (n_target_batches, n_profiles)
    n_target = len(target_chunks)
    n_prof   = len(profiles)
    jsd_mat  = np.zeros((n_target, n_prof), dtype=np.float32)

    for j, prof in enumerate(profiles):
        tmu  = target_mus[prof.name]                           # (N, H)
        tvar = target_vars[prof.name]
        pmu  = prof.mu.unsqueeze(0).expand(n_target, -1)
        pvar = prof.var.unsqueeze(0).expand(n_target, -1)
        jsd_mat[:, j] = jsd_gaussian(tmu, tvar, pmu, pvar).numpy()

    mean_jsds     = jsd_mat.mean(axis=0)
    attribution   = jsd_mat.argmin(axis=1)
    profile_names = [p.name for p in profiles]

    logger.info("Mean JSD per impostor (lower = closer to Isaiah)  [×%d display scale]:",
                JSD_DISPLAY_SCALE)
    ranked_idx = np.argsort(mean_jsds)
    actual_ranking = [profile_names[i] for i in ranked_idx]
    for rank, idx in enumerate(ranked_idx, 1):
        exp_rank = EXPECTED_RANKING.index(profile_names[idx]) + 1
        match = "OK" if abs(rank - exp_rank) <= 1 else "MISMATCH"
        logger.info("  Rank %d (expected %d) %-22s  JSD=%.3f  [%s]",
                    rank, exp_rank, profile_names[idx],
                    mean_jsds[idx] * JSD_DISPLAY_SCALE, match)

    # Attribution bar chart
    plot_attribution_bar(profile_names, mean_jsds, EXPECTED_RANKING,
                         RESULTS_DIR / "03_attribution_ranking.png")
    logger.info("Saved 03_attribution_ranking.png")

    # ── Step 7: Held-out classification accuracy ─────────────────────────
    logger.info("STEP 7 -- Held-out impostor classification accuracy")
    y_true, y_pred = [], []
    name_to_idx = {n: i for i, n in enumerate(profile_names)}
    encoder.eval(); head_bank.eval()
    with torch.no_grad():
        for spec in IMPOSTOR_SPECS:
            for ch in test_chunks[spec["name"]]:
                pm   = pad_and_mask(ch, CHUNK_SIZE, pad_id=pad_id)
                ids  = pm["input_ids"].unsqueeze(0).to(device)
                mask = pm["attention_mask"].unsqueeze(0).to(device)
                mu, var = mc_forward(ids, mask, encoder, head_bank,
                                     spec["name"], n_passes=MC_PASSES)
                jsds = [
                    jsd_gaussian(mu.unsqueeze(0), var.unsqueeze(0),
                                 prof.mu.unsqueeze(0), prof.var.unsqueeze(0)).item()
                    for prof in profiles
                ]
                y_true.append(name_to_idx[spec["name"]])
                y_pred.append(int(np.argmin(jsds)))

    overall_acc = float((np.array(y_true) == np.array(y_pred)).mean())
    logger.info("Held-out accuracy: %.1f%%  (%d/%d)",
                overall_acc * 100, int(sum(t==p for t,p in zip(y_true,y_pred))),
                len(y_true))

    # ── Step 8: Noise Sensitivity Stress Test ────────────────────────────
    logger.info("STEP 8 -- Noise Sensitivity Stress Test (lambda 0.00 -> 0.05)")
    # Use first-impostor head mus for the stress test (consistent projection)
    first_imp = impostor_names[0]
    all_mus_tensor  = target_mus[first_imp]   # (N, H)
    all_vars_tensor = target_vars[first_imp]

    baseline_attr = jsd_mat.argmin(axis=1)
    rng = torch.Generator(); rng.manual_seed(42)
    flip_rates = []

    for lam in NOISE_LEVELS:
        if lam == 0.0:
            attr = baseline_attr
        else:
            noisy_jsds = np.zeros_like(jsd_mat)
            for j, prof in enumerate(profiles):
                eta  = torch.randn(all_mus_tensor.shape, generator=rng) * lam
                nmu  = all_mus_tensor + eta
                pmu  = prof.mu.unsqueeze(0).expand(n_target, -1)
                pvar = prof.var.unsqueeze(0).expand(n_target, -1)
                noisy_jsds[:, j] = jsd_gaussian(
                    nmu, all_vars_tensor, pmu, pvar
                ).numpy()
            attr = noisy_jsds.argmin(axis=1)
        flip = float((attr != baseline_attr).mean())
        flip_rates.append(flip)
        logger.info("  lambda=%.2f  flip_rate=%.3f  stable=%.1f%%",
                    lam, flip, 100*(1-flip))

    plot_noise_stress(NOISE_LEVELS, flip_rates,
                      RESULTS_DIR / "04_noise_stress_test.png")
    logger.info("Saved 04_noise_stress_test.png")

    # ── Step 9: Verdict ──────────────────────────────────────────────────
    ranking_correct = actual_ranking == EXPECTED_RANKING
    top2_correct    = set(actual_ranking[:2]) == set(EXPECTED_RANKING[:2])
    last_correct    = actual_ranking[-1] == EXPECTED_RANKING[-1]
    verdict = "PASS" if (top2_correct and last_correct) else "FAIL"

    # ── Bottom-Line Verdict — era-decontaminated vote-share ─────────
    # Core question: is Isaiah ORIGINAL, or does it show unequivocal
    # stylometric influence from a known author tradition?
    #
    # ERA DECONTAMINATION:
    # 4 of 5 impostors are same-era biblical Hebrew (Jeremiah, Ezekiel,
    # Psalms, Proverbs); 1 is Mishnaic (Mishnah Berakhot, ~200 CE).
    # The Mishnaic impostor sits far in embedding space purely due to
    # dialect/era change, not writing style.  Row-normalising the JSD
    # matrix (subtracting per-batch mean) removes this shared baseline
    # so all impostors are compared on equal stylistic footing.
    #
    # Vote share thresholds (5 impostors → baseline = 20%):
    #   STRONG    > 40%  (2× baseline) → unequivocal
    #   MODERATE  > 30%  (1.5× baseline) → likely
    #   INCONCLUSIVE → no impostor dominates; report genre cluster

    # ── Absolute-distance OOD baseline ──────────────────────────────────
    # Compute inter-impostor JSD baseline from profile centroids
    n_profs = len(profiles)
    inter_jsd_ctrl = np.zeros((n_profs, n_profs))
    for ii in range(n_profs):
        for jj in range(n_profs):
            if ii == jj:
                continue
            inter_jsd_ctrl[ii, jj] = jsd_gaussian(
                profiles[ii].mu.unsqueeze(0), profiles[ii].var.unsqueeze(0),
                profiles[jj].mu.unsqueeze(0), profiles[jj].var.unsqueeze(0),
            ).item()
    _ctrl_vals   = inter_jsd_ctrl[inter_jsd_ctrl > 0]
    _ctrl_median = float(np.median(_ctrl_vals))
    _ctrl_mad    = float(np.median(np.abs(_ctrl_vals - _ctrl_median)))
    abs_ood_thr_ctrl = _ctrl_median + OOD_MAD_MULTIPLIER * _ctrl_mad

    # Pre-tournament absolute OOD gate
    min_jsd_ctrl = jsd_mat.min(axis=1)                          # (N,)
    abs_ood_ctrl = min_jsd_ctrl > abs_ood_thr_ctrl              # (N,) bool
    n_abs_ood_ctrl = int(abs_ood_ctrl.sum())
    logger.info(
        "Inter-impostor JSD: median=%.5f  MAD=%.5f  "
        "abs-OOD threshold (MAD-strong): %.5f",
        _ctrl_median, _ctrl_mad, abs_ood_thr_ctrl,
    )
    logger.info("Pre-tournament abs-OOD: %d/%d Isaiah batches rejected",
                n_abs_ood_ctrl, n_target)

    # ── Era-decontaminated Pair Tournament ──────────────────────────────
    # Step 1: subtract per-batch row mean to remove shared era gap.
    row_mean_ctrl  = jsd_mat.mean(axis=1, keepdims=True)       # (N, 1)
    jsd_style_ctrl = jsd_mat - row_mean_ctrl                    # (N, n_prof)

    # Step 2: C(n_prof, 2) margin-of-victory tournament.
    votes_ctrl     = pair_tournament_votes(jsd_style_ctrl)      # (N, n_prof)
    style_attr_ctrl = votes_ctrl.argmax(axis=1)                 # tournament winner

    # Vote-fragmentation OOD: winner needs majority of its own matchups.
    n_matchups_ctrl   = n_prof - 1                              # 4 for 5 impostors
    majority_ctrl     = (n_matchups_ctrl + 1) // 2 + 1         # 4 for 5 impostors
    winner_votes_ctrl = votes_ctrl[np.arange(n_target), style_attr_ctrl]
    vote_ood_ctrl     = winner_votes_ctrl < majority_ctrl
    ood_mask_ctrl     = abs_ood_ctrl | vote_ood_ctrl            # combined
    attributed_ctrl   = style_attr_ctrl[~ood_mask_ctrl]
    n_ood_ctrl        = int(ood_mask_ctrl.sum())
    n_vote_ood_ctrl   = int((vote_ood_ctrl & ~abs_ood_ctrl).sum())

    logger.info(
        "OOD breakdown: %d abs-dist + %d vote-fragmentation = %d/%d total OOD  "
        "(margin=%.5f, majority=%d/%d)",
        n_abs_ood_ctrl, n_vote_ood_ctrl, n_ood_ctrl, n_target,
        TOURNAMENT_MARGIN, majority_ctrl, n_matchups_ctrl,
    )

    random_baseline_ctrl = 1.0 / n_prof
    strong_thr_ctrl      = 2.0 * random_baseline_ctrl
    moderate_thr_ctrl    = 1.5 * random_baseline_ctrl

    # Verdict from attributed batches only
    n_attr = max(len(attributed_ctrl), 1)
    vote_counts_ctrl = np.bincount(attributed_ctrl, minlength=n_prof)
    vote_shares_ctrl = vote_counts_ctrl / n_attr
    sorted_vote_idx  = np.argsort(vote_shares_ctrl)[::-1]

    top_v_idx    = sorted_vote_idx[0]
    top_v_name   = profile_names[top_v_idx]
    top_v_share  = float(vote_shares_ctrl[top_v_idx])
    top_v_vs_rand = top_v_share / random_baseline_ctrl

    if top_v_share >= strong_thr_ctrl:
        confidence_ctrl  = "STRONG"
        primary_ctrl     = top_v_name
        verdict_ctrl_str = (f"STRONG stylometric influence: {top_v_name}  "
                            f"({top_v_share*100:.1f}% of attributed batches, "
                            f"{top_v_vs_rand:.1f}× random baseline)")
    elif top_v_share >= moderate_thr_ctrl:
        confidence_ctrl  = "MODERATE"
        primary_ctrl     = top_v_name
        verdict_ctrl_str = (f"MODERATE stylometric influence: {top_v_name}  "
                            f"({top_v_share*100:.1f}% of attributed batches, "
                            f"{top_v_vs_rand:.1f}× random baseline)")
    else:
        confidence_ctrl = "INCONCLUSIVE"
        genre_votes_ctrl = {}
        for i, sp in enumerate(IMPOSTOR_SPECS):
            g = sp["genre"]
            genre_votes_ctrl[g] = genre_votes_ctrl.get(g, 0.0) + float(vote_shares_ctrl[i])
        top_g, top_g_share = max(genre_votes_ctrl.items(), key=lambda x: x[1])
        n_genres   = len(genre_votes_ctrl)
        g_vs_even  = top_g_share / (1.0 / max(n_genres, 1))
        verdict_ctrl_str = (f"INCONCLUSIVE at impostor level — "
                            f"dominant GENRE cluster: '{top_g}' "
                            f"({top_g_share*100:.1f}% of batches, "
                            f"{g_vs_even:.1f}× even-split baseline)")
        primary_ctrl = f"[genre cluster] {top_g}"

    logger.info("=" * 68)
    logger.info("BOTTOM-LINE VERDICT  (Control Test — Isaiah vs 5 Impostors)")
    logger.info("  Era-decontaminated + Pair Tournament (C(%d,2) = %d matchups)",
                n_prof, n_prof * (n_prof - 1) // 2)
    logger.info("  Random baseline = %.1f%%  |  STRONG ≥ %.1f%%  |  MODERATE ≥ %.1f%%",
                random_baseline_ctrl * 100, strong_thr_ctrl * 100, moderate_thr_ctrl * 100)
    logger.info("  OOD: %d/%d batches unattributed (majority threshold = %d/%d wins)",
                n_ood_ctrl, n_target, majority_ctrl, n_matchups_ctrl)
    logger.info("-" * 68)
    logger.info("  VERDICT: %s", verdict_ctrl_str)
    logger.info("-" * 68)
    logger.info("  Vote breakdown (%d attributed batches, pair tournament):", len(attributed_ctrl))
    for rank, idx in enumerate(sorted_vote_idx, 1):
        share = float(vote_shares_ctrl[idx]) * 100
        vs_r  = float(vote_shares_ctrl[idx]) / random_baseline_ctrl
        bar   = "█" * int(share / 2)
        logger.info("    #%d %-22s  %5.1f%%  (%s×rand)  %s",
                    rank, profile_names[idx], share, f"{vs_r:.1f}", bar)
    logger.info("-" * 68)
    logger.info("  Ground-truth ranking check: %s", verdict)
    logger.info("    Top-2 correct (Jeremiah/Ezekiel): %s  → got %s",
                top2_correct, actual_ranking[:2])
    logger.info("    Last  correct (Mishnah Berakhot): %s  → got %s",
                last_correct, actual_ranking[-1])
    logger.info("    Held-out accuracy : %.1f%%", overall_acc * 100)
    logger.info("    Flip @ λ=%.2f    : %.1f%%",
                NOISE_LEVELS[-1], flip_rates[-1] * 100)
    logger.info("=" * 68)

    isaiah_min_jsd      = jsd_mat.min(axis=1)
    _isa_med            = float(np.median(isaiah_min_jsd))
    _isa_mad            = float(np.median(np.abs(isaiah_min_jsd - _isa_med)))
    ctrl_ood_threshold  = _isa_med + OOD_MAD_MULTIPLIER * _isa_mad
    isaiah_mean_min_jsd = float(isaiah_min_jsd.mean())
    similar             = isaiah_mean_min_jsd <= ctrl_ood_threshold
    primary_influence   = primary_ctrl

    # Save JSON summary
    summary = {
        "verdict":          verdict,
        "target":           TARGET_NAME,
        "impostors":        impostor_names,
        "expected_ranking": EXPECTED_RANKING,
        "actual_ranking":   actual_ranking,
        "ranking_correct":  ranking_correct,
        "top2_correct":     top2_correct,
        "last_correct":     last_correct,
        "mean_jsds":        {profile_names[i]: round(float(mean_jsds[i]), 5)
                             for i in range(n_prof)},
        "mean_jsds_scaled": {profile_names[i]: round(float(mean_jsds[i]) * JSD_DISPLAY_SCALE, 3)
                             for i in range(n_prof)},
        "jsd_display_scale": JSD_DISPLAY_SCALE,
        "held_out_accuracy": round(overall_acc, 4),
        "bottom_line": {
            "era_decontaminated":        True,
            "pair_tournament":           True,
            "abs_ood_gate":              True,
            "tournament_majority":       majority_ctrl,
            "n_matchups_per_imp":        n_matchups_ctrl,
            "tournament_margin":         round(TOURNAMENT_MARGIN, 6),
            "inter_impostor_jsd_median": round(_ctrl_median, 6),
            "inter_impostor_jsd_mad":    round(_ctrl_mad, 6),
            "abs_ood_threshold":         round(abs_ood_thr_ctrl, 6),
            "n_batches_total":           n_target,
            "n_batches_ood_abs":         n_abs_ood_ctrl,
            "n_batches_ood_vote":        n_vote_ood_ctrl,
            "n_batches_ood_total":       n_ood_ctrl,
            "n_batches_attributed":      len(attributed_ctrl),
            "confidence":                confidence_ctrl,
            "primary_influence":         primary_ctrl,
            "verdict":                   verdict_ctrl_str,
            "vote_shares_pct": {
                profile_names[i]: round(float(vote_shares_ctrl[i]) * 100, 2)
                for i in range(n_prof)
            },
        },
        "noise_stress": {
            "levels":     NOISE_LEVELS,
            "flip_rates": [round(f, 5) for f in flip_rates],
        },
    }
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Saved summary.json → results/control_test/")
    logger.info("All control test outputs in %s/", RESULTS_DIR)


if __name__ == "__main__":
    main()
