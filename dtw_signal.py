"""Dynamic Time Warping — signal alignment stage of the book's pipeline.

Sits between `Signal Averaging` and `Isolation Forest` in the flowchart.
The raw chunk-level signal S is aligned against a reference pattern
(typically "pure author A" = all zeros, or "pure author B" = all ones)
so that local shifts/stretches in the target don't penalise the signal.

The aligned signal's per-index DTW cost is what Isolation Forest sees as
its 1-D anomaly input — chunks whose aligned cost is far from the bulk
get flagged.

We use `dtw-python` (actively maintained) when available. If it is not
installed (e.g. on a fresh Colab session before `pip install dtw-python`),
we fall back to a pure-numpy O(n·m) DTW implementation that is
functionally identical for 1-D signals. Install once with:
    pip install dtw-python
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

logger = logging.getLogger("deep_impostor.dtw_signal")

# ---------------------------------------------------------------------------
# Optional fast backend — dtw-python (pip install dtw-python)
# ---------------------------------------------------------------------------
try:
    from dtw import dtw as _dtw_lib
    _HAS_DTW_LIB = True
    logger.debug("dtw-python backend loaded")
except ImportError:
    _HAS_DTW_LIB = False
    logger.warning(
        "dtw-python not found — using pure-numpy DTW fallback. "
        "Install with: pip install dtw-python"
    )


def _dtw_numpy(x: np.ndarray, y: np.ndarray, window_size: int | None = None
               ) -> tuple[np.ndarray, np.ndarray, float]:
    """Pure-numpy O(n*m) DTW for 1-D signals.

    Returns (index1, index2, distance) matching the subset of dtw-python
    output that align_with_dtw() uses.
    """
    n, m = len(x), len(y)
    cost = np.full((n, m), np.inf)
    cost[0, 0] = abs(x[0] - y[0])
    for i in range(1, n):
        j0 = max(0, i - window_size) if window_size else 0
        j1 = min(m, i + window_size + 1) if window_size else m
        for j in range(j0, j1):
            cost[i, j] = abs(x[i] - y[j])
    acc = np.full((n, m), np.inf)
    acc[0, 0] = cost[0, 0]
    for i in range(1, n):
        j0 = max(0, i - window_size) if window_size else 0
        j1 = min(m, i + window_size + 1) if window_size else m
        for j in range(j0, j1):
            candidates = [acc[i - 1, j]]
            if j > 0:
                candidates.append(acc[i, j - 1])
                candidates.append(acc[i - 1, j - 1])
            acc[i, j] = cost[i, j] + min(candidates)
    # Traceback
    i, j = n - 1, m - 1
    path1, path2 = [i], [j]
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            best = min((acc[i - 1, j - 1], i - 1, j - 1),
                       (acc[i - 1, j],     i - 1, j),
                       (acc[i,     j - 1], i,     j - 1))
            i, j = best[1], best[2]
        path1.append(i)
        path2.append(j)
    return (np.array(path1[::-1], dtype=int),
            np.array(path2[::-1], dtype=int),
            float(acc[n - 1, m - 1]))


def smooth_signal(signal: np.ndarray, window: int = 5) -> np.ndarray:
    """Moving-average smoothing — the `Signal Averaging` flowchart box.

    A short window preserves transitions; a long window wipes them out.
    Default 5 is small enough to keep splice edges and large enough to
    filter single-chunk noise.

    Returns a `float64` array of the same length as `signal`. The first
    and last (window // 2) entries are averaged against a shorter window
    (edge handling via numpy convolve-mode='same').
    """
    signal = np.asarray(signal, dtype=float)
    if window <= 1:
        return signal
    kernel = np.ones(window) / window
    return np.convolve(signal, kernel, mode="same")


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

    if _HAS_DTW_LIB:
        kwargs: dict = {}
        if window_size is not None:
            kwargs["window_type"] = "sakoechiba"
            kwargs["window_args"] = {"window_size": window_size}
        result = _dtw_lib(x, y, keep_internals=True, **kwargs)
        index1 = np.asarray(result.index1)
        index2 = np.asarray(result.index2)
        total_distance = float(result.distance)
    else:
        index1, index2, total_distance = _dtw_numpy(x, y, window_size)

    # Project the warp path back onto the signal axis: for each index i
    # in x, gather the matched y indices and take the mean |x_i - y_j|.
    per_index_cost = np.zeros(len(x), dtype=float)
    counts = np.zeros(len(x), dtype=float)
    for a, b in zip(index1, index2):
        per_index_cost[a] += abs(x[a] - y[b])
        counts[a] += 1
    # Avoid division by zero (every index should be hit at least once)
    counts[counts == 0] = 1.0
    per_index_cost /= counts

    return per_index_cost, total_distance