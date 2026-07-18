"""Gaussian MsBERT: a probabilistic encoder with per-book head banks.

Architecture (Volkovich-Avros 2025, extended):
  MsBERT backbone  →  [CLS] hidden state (768-dim)
                               ↓
                    BookHeadBank (one head pair per impostor book)
                    ┌─────────────────────────────────────────┐
                    │  book_A: mean_head_A  →  μ_A            │
                    │          var_head_A   →  σ²_A           │
                    │  book_B: mean_head_B  →  μ_B            │
                    │          var_head_B   →  σ²_B           │
                    │  ...                                     │
                    └─────────────────────────────────────────┘

Each book has its OWN (μ, σ²) projection heads so every book lives in its
own stylistic distribution space.  Gradients from book A's loss only update
book A's heads and the shared encoder — they never touch book B's heads.
This eliminates the gradient competition that previously required freezing
var_head; both μ and σ² can now be trained simultaneously from epoch 1.

The shared encoder learns universal Hebrew stylometric features (morphology,
register, syntax) that transfer across all books; the per-book heads project
those shared features into each book's own Gaussian embedding space.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from transformers import AutoModel

from utils import MODEL_NAME

logger = logging.getLogger("deep_impostor.model")

# Floor added to the variance head output to avoid log(0) / division-by-zero
# in downstream distance computations.
VAR_FLOOR: float = 1e-6


class HebrewBERTEncoder(nn.Module):
    """Shared Hebrew BERT backbone — outputs raw [CLS] hidden states only.

    Model-agnostic: loads any HuggingFace BERT-compatible checkpoint via
    model_name (currently dicta-il/BEREL for classical Hebrew).
    Separated from the projection heads so per-book heads can be swapped
    or extended without touching the encoder.
    """

    def __init__(self, model_name: str = MODEL_NAME):
        super().__init__()
        # Try eager attention (avoids SDPA mask issues on some Colab environments).
        # Some older models (e.g. BEREL) do not declare sdpa support and will raise
        # a ValueError if attn_implementation is forced — fall back to default in
        # that case.
        try:
            self.bert = AutoModel.from_pretrained(
                model_name, attn_implementation="eager"
            )
        except (ValueError, NotImplementedError):
            self.bert = AutoModel.from_pretrained(model_name)
        self.hidden_size: int = self.bert.config.hidden_size

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return [CLS] hidden state, shape (batch, hidden)."""
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]


class BookHeadBank(nn.Module):
    """Per-book (μ, σ²) projection head bank.

    Each registered book gets its own independent pair of linear layers:
      mean_head : Linear(H → H)
      var_head  : Linear(H → H) → Softplus + VAR_FLOOR

    Because each book's heads are separate parameters, gradients from
    book A's contrastive loss update only book A's heads (plus the shared
    encoder). Book B's σ² head never receives gradients from book A's loss,
    eliminating the gradient competition that previously required the
    two-phase freeze schedule.

    Parameters
    ----------
    book_names :
        Ordered list of corpus filenames (must match keys in train_chunks).
    hidden :
        Dimensionality of the MsBERT [CLS] vector (default 768).
    """

    def __init__(self, book_names: List[str], hidden: int = 768):
        super().__init__()
        self.hidden = hidden
        self.softplus = nn.Softplus()
        # nn.ModuleDict keys must be valid Python identifiers; corpus filenames
        # use underscores so they are already valid.
        self.mean_heads = nn.ModuleDict(
            {name: nn.Linear(hidden, hidden) for name in book_names}
        )
        self.var_heads = nn.ModuleDict(
            {name: nn.Linear(hidden, hidden) for name in book_names}
        )

    def forward(
        self,
        cls_hidden: torch.Tensor,
        book_name: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project [CLS] into (μ, σ²) for a specific book.

        Parameters
        ----------
        cls_hidden : shape (batch, hidden)
        book_name  : key into the head bank (must have been registered at init)

        Returns
        -------
        (mu, var) each of shape (batch, hidden).
        """
        mu = self.mean_heads[book_name](cls_hidden)
        var = self.softplus(self.var_heads[book_name](cls_hidden)) + VAR_FLOOR
        return mu, var

    def book_parameters(self, book_name: str):
        """Yield parameters belonging to one book's heads (for per-book LR)."""
        yield from self.mean_heads[book_name].parameters()
        yield from self.var_heads[book_name].parameters()


class GaussianMsBERT(nn.Module):
    """Legacy single-head model kept for backward compatibility / ablations.

    New code should use HebrewBERTEncoder + BookHeadBank instead.
    """

    def __init__(self, model_name: str = MODEL_NAME):
        super().__init__()
        try:
            self.bert = AutoModel.from_pretrained(
                model_name, attn_implementation="eager"
            )
        except (ValueError, NotImplementedError):
            self.bert = AutoModel.from_pretrained(model_name)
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


def mc_forward(
    ids: "torch.Tensor",
    mask: "torch.Tensor",
    encoder: "HebrewBERTEncoder",
    head_bank: "BookHeadBank",
    book_name: str,
    n_passes: int = 30,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """MC Dropout forward pass for a single chunk through encoder + BookHeadBank.

    Implements Section 1.2.5 of Shulman & Anteby (2025):
    'We perform N forward passes through the BERT model with dropout enabled.
    We then derive the Gaussian parameters empirically from this set.'

    Uncertainty decomposition (Kendall & Gal, 2017):
        mu_final   = mean_i( mu_i )               — best point estimate
        aleatoric  = mean_i( var_i )              — mean of var_head outputs
        epistemic  = var_i( mu_i )                — variance of mean outputs
        total_var  = aleatoric + epistemic

    **Batched implementation**: instead of N sequential forward passes, we
    tile the single input sequence N times into a batch of size N and run
    ONE forward pass.  Because dropout samples an independent mask per
    batch element, this is statistically identical to N sequential passes
    but ~N× faster on GPU (one kernel launch instead of N).

    Parameters
    ----------
    ids, mask : (1, chunk_size) tensors already on the correct device.
    encoder   : HebrewBERTEncoder in eval() — dropout reactivated here temporarily.
    head_bank : BookHeadBank in eval() — dropout reactivated here temporarily.
    book_name : key for the per-book head to use.
    n_passes  : number of stochastic forward passes (default 30).

    Returns
    -------
    (mu_final, total_var) each of shape (hidden,) on CPU.
    """
    # Temporarily reactivate dropout in both encoder and head_bank
    n_enc  = enable_mc_dropout(encoder)
    n_head = enable_mc_dropout(head_bank)
    if n_enc == 0:
        logger.warning(
            "mc_forward: enable_mc_dropout found 0 layers in encoder — "
            "epistemic variance will be zero (MsBERT has no Dropout)."
        )

    # Tile (1, seq) → (N, seq) so each row gets an independent dropout mask
    ids_n  = ids.expand(n_passes, -1)    # (N, chunk_size)
    mask_n = mask.expand(n_passes, -1)   # (N, chunk_size)

    with torch.no_grad():
        cls_n        = encoder(ids_n, mask_n)          # (N, hidden)
        mu_n, var_n  = head_bank(cls_n, book_name)     # (N, hidden) each

    # Restore eval mode (disable dropout again)
    encoder.eval()
    head_bank.eval()

    mu_n  = mu_n.cpu()   # (N, hidden)
    var_n = var_n.cpu()  # (N, hidden)

    mu_final  = mu_n.mean(dim=0)                    # (hidden,)
    aleatoric = var_n.mean(dim=0)                   # mean of var_head outputs
    epistemic = mu_n.var(dim=0, unbiased=False)     # variance of mean outputs
    total_var = aleatoric + epistemic

    return mu_final, total_var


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