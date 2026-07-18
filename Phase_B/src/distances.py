"""Divergence measures between diagonal Gaussian distributions.

Phase A Section 1.2.7 uses JSD as the primary distance. W2 is included now
(closed-form for Gaussians, cheap) because the Phase 2 plan ablates JSD
against W2 — better to have both ready than to shuffle code later.
"""

from __future__ import annotations

import torch
from torch.distributions import Normal, kl_divergence


def jsd_gaussian(
    mu1: torch.Tensor, var1: torch.Tensor,
    mu2: torch.Tensor, var2: torch.Tensor,
) -> torch.Tensor:
    """Moment-matched Jensen-Shannon divergence between diagonal Gaussians.

    A mixture M = ½P + ½Q of two Gaussians is not itself a Gaussian, so the
    true JSD has no closed form. We approximate M by its moment-matched
    Gaussian::

        μ_M  = ½(μ₁ + μ₂)
        σ²_M = ½(σ²₁ + σ²₂) + ¼(μ₁ − μ₂)²

    Then JSD ≈ ½·KL(P ‖ M) + ½·KL(Q ‖ M), summed over embedding dimensions.
    The approximation is tight when the two Gaussians overlap heavily and
    loosens as they separate — acceptable for our contrastive objective.

    Returns a tensor of shape (batch,) — the per-example divergence.
    """
    std1 = torch.sqrt(var1)
    std2 = torch.sqrt(var2)

    mu_m = 0.5 * (mu1 + mu2)
    var_m = 0.5 * (var1 + var2) + 0.25 * (mu1 - mu2) ** 2
    std_m = torch.sqrt(var_m)

    p = Normal(mu1, std1)
    q = Normal(mu2, std2)
    m = Normal(mu_m, std_m)

    kl_pm = kl_divergence(p, m).sum(dim=-1)
    kl_qm = kl_divergence(q, m).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


def w2_gaussian_diag(
    mu1: torch.Tensor, var1: torch.Tensor,
    mu2: torch.Tensor, var2: torch.Tensor,
) -> torch.Tensor:
    """Squared 2-Wasserstein distance between diagonal Gaussians.

    For diagonal Σ₁, Σ₂::

        W₂²(P, Q) = ‖μ₁ − μ₂‖² + Σᵢ (√σ²₁ᵢ − √σ²₂ᵢ)²

    Symmetric, non-negative, zero iff distributions coincide. Unlike JSD,
    W2 is a true metric (triangle inequality holds) and has no approximation.
    Returns a tensor of shape (batch,).
    """
    mean_part = ((mu1 - mu2) ** 2).sum(dim=-1)
    std_part = ((torch.sqrt(var1) - torch.sqrt(var2)) ** 2).sum(dim=-1)
    return mean_part + std_part
