"""Tests for the Sen2Pro noise injection and DTW alignment stages."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dtw_signal import align_with_dtw, smooth_signal
from model import inject_noise


class TestInjectNoise(unittest.TestCase):

    def test_zero_sigma_is_identity(self):
        mu = torch.randn(4, 8)
        out = inject_noise(mu, noise_sigma=0.0)
        self.assertTrue(torch.equal(out, mu))

    def test_negative_sigma_is_identity(self):
        """Defensive: never add noise for a malformed param."""
        mu = torch.randn(4, 8)
        out = inject_noise(mu, noise_sigma=-0.5)
        self.assertTrue(torch.equal(out, mu))

    def test_positive_sigma_changes_mu(self):
        torch.manual_seed(0)
        mu = torch.zeros(4, 16)
        out = inject_noise(mu, noise_sigma=0.1)
        self.assertFalse(torch.equal(out, mu))
        # Empirical std should be close to target (tolerance from small sample)
        self.assertAlmostEqual(out.std().item(), 0.1, delta=0.03)

    def test_shape_preserved(self):
        mu = torch.randn(3, 7)
        out = inject_noise(mu, noise_sigma=0.2)
        self.assertEqual(out.shape, mu.shape)

    def test_deterministic_with_generator(self):
        mu = torch.zeros(4, 8)
        g1 = torch.Generator().manual_seed(42)
        g2 = torch.Generator().manual_seed(42)
        out1 = inject_noise(mu, noise_sigma=0.1, generator=g1)
        out2 = inject_noise(mu, noise_sigma=0.1, generator=g2)
        self.assertTrue(torch.equal(out1, out2))


class TestSmoothSignal(unittest.TestCase):

    def test_window_one_is_identity(self):
        sig = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
        out = smooth_signal(sig, window=1)
        self.assertTrue(np.allclose(out, sig))

    def test_output_length_matches_input(self):
        sig = np.array([0, 1, 0, 1, 0, 1, 0])
        out = smooth_signal(sig, window=3)
        self.assertEqual(len(out), len(sig))

    def test_smoothing_reduces_variance(self):
        rng = np.random.default_rng(0)
        sig = rng.integers(0, 2, size=50).astype(float)
        sm = smooth_signal(sig, window=5)
        self.assertLess(sm.var(), sig.var())

    def test_interior_of_constant_signal_preserved(self):
        """The interior of a flat signal shouldn't shift under smoothing.
        Edges are expected to differ because 'same' mode averages against
        implicit zeros at the boundary.
        """
        sig = np.ones(20)
        out = smooth_signal(sig, window=5)
        # Central region must still be ~1.0
        self.assertTrue(np.allclose(out[5:-5], 1.0))


class TestAlignWithDtw(unittest.TestCase):

    def test_identical_signals_zero_distance(self):
        sig = np.array([0.0, 0.0, 1.0, 1.0, 0.0])
        per_idx, total = align_with_dtw(sig, reference=sig, window_size=None)
        self.assertAlmostEqual(total, 0.0, places=6)
        self.assertTrue(np.allclose(per_idx, 0.0))

    def test_default_reference_is_zeros(self):
        """Calling with no reference should align vs. all-zeros."""
        sig = np.array([1.0, 1.0, 1.0])
        per_idx, _ = align_with_dtw(sig, reference=None, window_size=None)
        # All zeros means per-index cost == sig itself
        self.assertTrue(np.allclose(per_idx, sig))

    def test_per_index_length_matches_signal(self):
        sig = np.random.default_rng(0).random(17)
        per_idx, _ = align_with_dtw(sig, reference=None)
        self.assertEqual(per_idx.shape, (17,))

    def test_splice_localizes_cost(self):
        """A splice in the middle should produce cost concentrated there.

        signal = all zeros except a spike in the middle; reference all zeros.
        Expected: per-index cost is zero except at the spike.
        """
        sig = np.zeros(20)
        sig[8:12] = 1.0
        per_idx, total = align_with_dtw(sig, reference=np.zeros(20), window_size=5)
        # The cost inside the spike region should dominate
        spike_cost = per_idx[8:12].sum()
        outside_cost = per_idx[:8].sum() + per_idx[12:].sum()
        self.assertGreater(spike_cost, outside_cost)
        self.assertGreater(total, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)