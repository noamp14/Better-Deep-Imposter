"""Project-wide utilities: reproducibility seeding, logging, and constants.

Keeps every other module free of side effects at import time. Anything that
touches global state (seeds, logger config) lives here and is called
explicitly from the entry point.
"""

from __future__ import annotations

import logging
import os
import random
import sys

import numpy as np
import torch


# Project-wide constants
DEFAULT_SEED: int = 42
MODEL_NAME: str = "dicta-il/MsBERT"          # manuscript-pretrained Hebrew BERT
CHUNK_SIZE: int = 50                         # tokens per batch (L in the Shakespeare paper)
MC_SAMPLES: int = 30                         # MC Dropout forward passes per embedding
HIDDEN_SIZE: int = 768                       # MsBERT hidden dim (override if model changes)
HEBREW_DIACRITICS: str = r"[\u0591-\u05C7]"  # Niqqud + Teamim Unicode block

# Shakespeare-paper two-unit structure (Algorithm 2, Vol­kovich-Avros 2025):
# * "batch"  = the atomic tokenizer unit that MsBERT processes      (L tokens)
# * "chunk"  = k consecutive batches averaged into a signal sample  (k * L tokens)
# Training and profile construction use batches (max data volume).
# Signal generation averages k batch scores into one scalar per chunk,
# producing a continuous signal in {0, 1/k, 2/k, ..., 1}.
BATCHES_PER_CHUNK: int = 5                   # k in the Shakespeare paper notation
CHUNK_TOKEN_LEN: int = CHUNK_SIZE * BATCHES_PER_CHUNK  # 250 tokens per signal chunk


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed every RNG the project touches so results are reproducible.

    Covers Python's `random`, NumPy, and PyTorch (CPU and every CUDA device).
    Also requests deterministic cuDNN where possible; this makes some ops
    slower but removes a real source of variance across runs.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure the project's root logger with a consistent line format.

    Idempotent: safe to call from multiple modules. Returns the configured
    `deep_impostor` logger; sub-modules should do
    `logging.getLogger("deep_impostor.<modname>")`.
    """
    logger = logging.getLogger("deep_impostor")
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper()))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    logger.addHandler(handler)
    logger.propagate = False
    return logger