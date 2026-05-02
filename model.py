"""Gaussian MsBERT: a probabilistic encoder with mean and variance heads.

Phase A Section 1.2.4 (Sen2Pro-style) plus Section 1.2.5 (MC Dropout). The
encoder's [CLS] vector feeds two parallel linear heads for μ and σ². We
also expose `mc_embed`, which decomposes predictive variance into aleatoric
(data) and epistemic (model) components following Kendall & Gal 2017.
"""

from __future__ import annotations

import logging
from typing import Tuple

import torch
import torch.nn as nn
from transformers import AutoModel

from utils import MODEL_NAME

logger = logging.getLogger("deep_impostor.model")

# Floor added to the variance head output to avoid log(0) / division-by-zero
# in downstream distance computations.
VAR_FLOOR: float = 1e-6


class GaussianMsBERT(nn.Module):
    """MsBERT backbone with parallel projection heads for μ and σ².

    The variance head passes through Softplus + a numerical floor so the
    output is strictly positive. Both heads project [CLS] → R^H without
    changing dimensionality; further dimensionality reduction can be added
    in Phase 2.
    """

    def __init__(self, model_name: str = MODEL_NAME):
        super().__init__()
        # Force eager (non-SDPA) attention so the model is compatible with all
        # PyTorch versions. SDPA was introduced in PyTorch 2.0 and enabled by
        # default in transformers >=4.36; its stricter mask format requirements
        # break with our integer attention masks on some Colab environments.
        self.bert = AutoModel.from_pretrained(
            model_name, attn_implementation="eager"
        )
        h = self.bert.config.hidden_size
        self.mean_head = nn.Linear(h, h)
        self.var_head = nn.Linear(h, h)
        self.softplus = nn.Softplus()
        self.hidden_size = h

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (mu, var) each of shape (batch, hidden)."""
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]
        mu = self.mean_head(cls)
        var = self.softplus(self.var_head(cls)) + VAR_FLOOR
        return mu, var


def enable_mc_dropout(model: nn.Module) -> int:
    """Force every Dropout layer to stay active even inside eval() mode.

    Returns the number of dropout modules activated. A return value of 0
    is a red flag — it means MC Dropout will be a no-op and the epistemic
    estimate collapses to zero.
    """
    count = 0
    for m in model.modules():
        if m.__class__.__name__.startswith("Dropout"):
            m.train()
            count += 1
    return count


def mc_embed(
    text: str,
    model: GaussianMsBERT,
    tokenizer,
    device: torch.device,
    num_samples: int = 30,
    max_length: int = 50,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Produce a probabilistic embedding with decomposed uncertainty.

    Runs ``num_samples`` forward passes with dropout active, then returns:

    * ``mu_final``   — mean of the predicted means (the best point estimate)
    * ``aleatoric``  — mean of the predicted variances (intrinsic data noise)
    * ``epistemic``  — variance of the predicted means (model uncertainty)
    * ``total_var``  — aleatoric + epistemic (what to pass to JSD/W2)

    The decomposition follows Kendall & Gal (2017). Total predictive variance
    is the sum; using only aleatoric hides model uncertainty, and using only
    epistemic hides heteroscedastic data noise.
    """
    model.eval()
    n_drop = enable_mc_dropout(model)
    if n_drop == 0:
        logger.warning(
            "enable_mc_dropout found no Dropout layers; epistemic ≈ 0"
        )

    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=max_length,
    ).to(device)

    mus: list[torch.Tensor] = []
    vars_: list[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(num_samples):
            mu, var = model(enc["input_ids"], enc["attention_mask"])
            mus.append(mu)
            vars_.append(var)

    mu_stack = torch.stack(mus)    # (N, B, H)
    var_stack = torch.stack(vars_) # (N, B, H)

    mu_final = mu_stack.mean(dim=0)
    aleatoric = var_stack.mean(dim=0)
    epistemic = mu_stack.var(dim=0)
    total_var = aleatoric + epistemic
    return mu_final, aleatoric, epistemic, total_var


class PairHead(nn.Module):
    """Lightweight pair-specific projection head for the 10-pair tournament.

    Shares the frozen BERT backbone from GaussianMsBERT. Each pair (A, B)
    of impostors gets its own PairHead, which projects the [CLS] hidden
    state into a pair-optimized Gaussian embedding space.

    Architecture: two Linear(768→768) layers + Softplus on the var side.
    Only ~1.2M parameters per head (vs ~110M in the full BERT backbone),
    so training 10 of these is fast (~3 min total on GPU).

    Usage::

        backbone = model.bert  # shared, frozen
        pair_head = PairHead().to(device)
        # ...
        cls = backbone(input_ids, attention_mask).last_hidden_state[:, 0, :]
        mu, var = pair_head(cls)
    """

    def __init__(self, hidden_size: int = 768):
        super().__init__()
        self.mu_head = nn.Linear(hidden_size, hidden_size)
        self.var_head = nn.Linear(hidden_size, hidden_size)
        self.softplus = nn.Softplus()

    def forward(
        self, cls_hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project [CLS] hidden state into (mu, var) pair.

        Parameters
        ----------
        cls_hidden : shape (batch, hidden_size)
            The [CLS] output from the shared BERT backbone.

        Returns
        -------
        (mu, var) each of shape (batch, hidden_size).
        """
        mu = self.mu_head(cls_hidden)
        var = self.softplus(self.var_head(cls_hidden)) + VAR_FLOOR
        return mu, var


def inject_noise(
    mu: torch.Tensor,
    noise_sigma: float = 0.1,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sen2Pro-style noise injection: mu' = mu + eta, eta ~ N(0, sigma^2 I).

    Applied at inference time to every target embedding *before* it is
    compared against the author profiles via JSD. The sigma is a scalar
    isotropic perturbation (same std across all embedding dims) and acts
    as a regulariser of the latent space — a brittle classifier that
    relies on a single dim will flip under perturbation, a robust one
    will not.

    Parameters
    ----------
    mu :
        Batch of mean vectors, shape (batch, hidden) or (hidden,).
    noise_sigma :
        Isotropic std of the injected Gaussian noise. 0 disables noise.
    generator :
        Optional torch Generator for reproducibility in tests/ablations.
        If None, uses the default global RNG (seeded via utils.set_seed).

    Returns
    -------
    mu' of the same shape as `mu`. The variance tensor is NOT modified
    here; callers pass the original `var` straight through to JSD.
    """
    if noise_sigma <= 0.0:
        return mu
    eta = torch.randn(mu.shape, generator=generator, device=mu.device) * noise_sigma
    return mu + eta