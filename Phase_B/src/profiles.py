"""Probabilistic author profiles aggregated over all chunks.

Phase A calls for a profile = a single (mu, var) per author. The thin
prototype built that from the first ~50 tokens only, which doesn't
represent the corpus at all. This module does it right: tokenize the
entire corpus, chunk it, embed every chunk, and aggregate with the
law of total variance::

    mu_author  = mean_i( mu_i )
    var_author = mean_i( var_i ) + var_i( mu_i )
                 └── aleatoric ──┘   └── style spread ──┘

The second term (variance of chunk means) captures stylistic variation
across the corpus — the thing that actually makes an "author profile"
meaningful.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

import torch

from preprocessing import chunk_tokens, pad_and_mask

logger = logging.getLogger("deep_impostor.profiles")


@dataclass
class AuthorProfile:
    """Aggregated probabilistic profile for one author/corpus.

    Attributes
    ----------
    name :
        Human-readable corpus label (used in plots and logs).
    mu :
        Aggregated mean vector, shape (hidden,).
    var :
        Aggregated variance vector (aleatoric + cross-chunk), shape (hidden,).
    chunk_mus :
        Per-chunk mean vectors, shape (n_chunks, hidden). Kept for plotting
        and re-analysis without recomputing.
    chunk_vars :
        Per-chunk variance vectors, shape (n_chunks, hidden).
    """
    name: str
    mu: torch.Tensor
    var: torch.Tensor
    chunk_mus: torch.Tensor
    chunk_vars: torch.Tensor

    @property
    def n_chunks(self) -> int:
        return self.chunk_mus.shape[0]


def embed_all_chunks(
    text: str,
    encoder,
    head_bank,
    book_name: str,
    tokenizer,
    device: torch.device,
    chunk_size: int,
    max_chunks: int | None = None,
    mc_passes: int = 30,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MC-Dropout per-chunk embedding for an entire corpus.

    Implements Section 1.2.5 of Shulman & Anteby (2025): N=``mc_passes``
    stochastic forward passes with dropout active at inference time.
    Gaussian parameters are derived empirically from the N outputs:

        mu_chunk  = mean_i( mu_i )               — point estimate
        var_chunk = mean_i( var_i )              — aleatoric (var_head)
                  + var_i( mu_i )                — epistemic (MC dropout)

    This gives a richer, uncertainty-decomposed embedding compared to a
    single deterministic pass — brittle embeddings that rely on a single
    activation pattern will show high epistemic variance; stable stylometric
    features will have low epistemic variance.

    Returns (chunk_mus, chunk_vars), each of shape (n_chunks, hidden).
    ``chunk_mus[i]``  = MC mean of the i-th chunk's μ vectors.
    ``chunk_vars[i]`` = aleatoric + epistemic variance for the i-th chunk.
    """
    from model import mc_forward  # local import to avoid circular dependency

    encoder.eval()
    head_bank.eval()
    pad_id = tokenizer.pad_token_id or 0
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    chunks = chunk_tokens(token_ids, chunk_size)
    if max_chunks is not None:
        chunks = chunks[:max_chunks]
    if not chunks:
        raise ValueError(
            f"Corpus produced zero full-size chunks at chunk_size={chunk_size}"
        )

    mus: List[torch.Tensor] = []
    vars_: List[torch.Tensor] = []
    for ch in chunks:
        pm = pad_and_mask(ch, chunk_size, pad_id=pad_id)
        ids  = pm["input_ids"].unsqueeze(0).to(device)
        mask = pm["attention_mask"].unsqueeze(0).to(device)
        mu, total_var = mc_forward(
            ids, mask, encoder, head_bank, book_name, n_passes=mc_passes
        )
        mus.append(mu)
        vars_.append(total_var)

    return torch.stack(mus), torch.stack(vars_)


def build_profile(
    name: str,
    text: str,
    encoder,
    head_bank,
    book_name: str,
    tokenizer,
    device: torch.device,
    chunk_size: int,
    max_chunks: int | None = None,
) -> AuthorProfile:
    """Build an author profile by aggregating over every chunk.

    Uses the law of total variance so the profile variance captures both
    the model's aleatoric estimate (from the variance head) and the
    stylistic spread across chunks (variance of chunk means).
    """
    chunk_mus, chunk_vars = embed_all_chunks(
        text, encoder, head_bank, book_name, tokenizer, device, chunk_size,
        max_chunks=max_chunks,
    )

    mu_profile = chunk_mus.mean(dim=0)
    # aleatoric (mean of per-chunk variances) + cross-chunk spread (style spread).
    # clamp(min=1e-4): if all chunks of a corpus land in a tight cluster
    # (style-spread ≈ 0, e.g. Tosefta's formulaic legal register), the
    # profile var collapses to near-zero → near-delta Gaussian → JSD with any
    # Torah batch that also has small per-batch var drops to near zero (KL
    # between two near-delta functions is dominated by the var ratio, not mu
    # distance). The floor prevents this numerical collapse while preserving
    # the law-of-total-variance semantics for stylistically rich corpora.
    style_spread = chunk_mus.var(dim=0, unbiased=False).clamp(min=1e-4)
    var_profile = chunk_vars.mean(dim=0) + style_spread

    logger.info(
        "Profile %-12s | %3d chunks | total-var mean %.3e | style-spread mean %.3e  [MC dropout]",
        name,
        chunk_mus.shape[0],
        chunk_vars.mean().item(),
        chunk_mus.var(dim=0, unbiased=False).mean().item(),
    )
    return AuthorProfile(
        name=name,
        mu=mu_profile,
        var=var_profile,
        chunk_mus=chunk_mus,
        chunk_vars=chunk_vars,
    )


def embed_target_with_noise(
    chunks: list,
    model,
    tokenizer,
    device: torch.device,
    chunk_size: int,
    noise_sigma: float = 0.1,
    pad_id: int | None = None,
) -> tuple:
    """Embed target chunks and inject noise into the mean vectors.

    Implements the `Target Profile -> Noise Injection` branch of the
    flowchart. Always-on at inference so the JSD comparison sees a
    perturbed mu — robust classifiers are stable under this, brittle
    ones flip. Variance is left untouched: the variance head's output
    is the model's own aleatoric estimate, not a knob to perturb.

    Returns
    -------
    (mus_noisy, vars_)
        Both are torch tensors of shape (n_chunks, hidden) on CPU.
    """
    from model import inject_noise  # local import to avoid cycles

    model.eval()
    if pad_id is None:
        pad_id = tokenizer.pad_token_id or 0

    mus_noisy = []
    vars_ = []
    with torch.no_grad():
        for ch in chunks:
            pm = pad_and_mask(ch, chunk_size, pad_id=pad_id)
            ids = pm["input_ids"].unsqueeze(0).to(device)
            mask = pm["attention_mask"].unsqueeze(0).to(device)
            mu, var = model(ids, mask)
            mu_noisy = inject_noise(mu, noise_sigma=noise_sigma)
            mus_noisy.append(mu_noisy.squeeze(0).cpu())
            vars_.append(var.squeeze(0).cpu())

    return torch.stack(mus_noisy), torch.stack(vars_)