"""Dynamic Time Warping — signal alignment stage of the book's pipeline.

Sits between `Signal Averaging` and `Isolation Forest` in the flowchart.
The raw chunk-level signal S is aligned against a reference pattern
(typically "pure author A" = all zeros, or "pure author B" = all ones)
so that local shifts/stretches in the target don't penalise the signal.

The aligned signal's per-index DTW cost is what Isolation Forest sees as
its 1-D anomaly input — chunks whose aligned cost is far from the bulk
get flagged.

We use `dtw-python` (actively maintained) instead of `fastdtw` (which
broke on Python 3.12 due to a removed `pkgutil.ImpImporter`).
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
from dtw import dtw as _dtw

logger = logging.getLogger("deep_impostor.dtw_signal")


def smooth_signal(signal: np.ndarray, window: int = 5) -> np.ndarray:
    """Moving-average smoothing — the `Signal Averaging` flowchart box.

    A short window preserves transitions; a long window wipes them out.
    Default 5 is small enough to keep splice edges and large enough to
    filter single-chunk noise.

    Returns a `float64` array of the same length as `signal`. The first
    and last (window // 2) entries are averaged against a shorter window
    (edge handling via numpy convolve-mode='same').
    """
    if window <= 1:
        return signal.astype(float)
    kernel = np.ones(window) / window
    return np.convolve(signal.astype(float), kernel, mode="same")


def align_with_dtw(
    signal: np.ndarray,
    reference: np.ndarray | None = None,
    window_size: int | None = 10,
) -> Tuple[np.ndarray, float]:
    """Align `signal` against `reference` via DTW and return per-index cost.

    Parameters
    ----------
    signal :
        Per-chunk scalar signal, e.g. smoothed binary attribution.
    reference :
        Synthetic reference to align against. Defaults to an all-zeros
        array of the same length as signal ("pure author A" template);
        use all-ones for "pure author B". A non-None reference must have
        the same length as signal for the trivial case — DTW will still
        work if it differs but for our use-case it should match.
    window_size :
        Sakoe-Chiba band radius in chunks. Limits how far DTW is allowed
        to warp in time — 10 is permissive enough for legitimate style
        transitions without letting DTW "escape" to trivially perfect
        alignment. Set to None to disable the band (full O(n^2) DTW).

    Returns
    -------
    (per_index_cost, total_distance)
        per_index_cost : np.ndarray of shape (len(signal),)
            |signal[i] - reference[matched_j]| along the DTW path,
            projected back onto the signal axis. Large values indicate
            local disagreement between signal and reference — this is
            what Isolation Forest consumes.
        total_distance : float
            The DTW distance returned by dtw-python. Useful as a global
            anomaly score per document.
    """
    if reference is None:
        reference = np.zeros_like(signal, dtype=float)

    x = signal.astype(float)
    y = reference.astype(float)

    kwargs = {}
    if window_size is not None:
        kwargs["window_type"] = "sakoechiba"
        kwargs["window_args"] = {"window_size": window_size}

    result = _dtw(x, y, keep_internals=True, **kwargs)

    # Project the warp path back onto the signal axis: for each index i
    # in x, gather the matched y indices and take the mean |x_i - y_j|.
    index1 = np.asarray(result.index1)
    index2 = np.asarray(result.index2)
    per_index_cost = np.zeros(len(x), dtype=float)
    counts = np.zeros(len(x), dtype=float)
    for a, b in zip(index1, index2):
        per_index_cost[a] += abs(x[a] - y[b])
        counts[a] += 1
    # Avoid division by zero (every index should be hit at least once)
    counts[counts == 0] = 1.0
    per_index_cost /= counts

    return per_index_cost, float(result.distance)