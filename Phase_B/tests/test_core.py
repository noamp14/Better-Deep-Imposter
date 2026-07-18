"""Unit tests for the Phase 0 hardened pipeline.

Covers the pure-Python pieces (preprocessing, chunking, distances, seeding).
Model tests that require downloading MsBERT are in tests/test_integration.py
and only run when explicitly requested (they need network + ~500 MB).

Run with:
    python -m unittest tests.test_core -v
Or from the phase_b/ dir:
    python -m unittest discover tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

# Allow running tests from the phase_b/ dir without pip install
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing import clean_hebrew, chunk_tokens, pad_and_mask
from distances import jsd_gaussian, w2_gaussian_diag
from utils import set_seed, HEBREW_DIACRITICS
import re


class TestHebrewPreprocessing(unittest.TestCase):
    """Section 3.1.1 preprocessing must strip exactly the Niqqud+Teamim block."""

    def test_strips_niqqud_from_bereshit(self):
        # Full-vocalized first word of Genesis → consonantal
        raw = "בְּרֵאשִׁית"
        self.assertEqual(clean_hebrew(raw), "בראשית")

    def test_strips_teamim(self):
        # Cantillation marks must go
        raw = "וַיֹּ֥אמֶר אֱלֹהִ֖ים"
        cleaned = clean_hebrew(raw)
        self.assertIsNone(re.search(HEBREW_DIACRITICS, cleaned))

    def test_preserves_consonants(self):
        raw = "בְּרֵאשִׁ֖ית בָּרָ֣א אֱלֹהִ֑ים"
        cleaned = clean_hebrew(raw)
        for expected in ["בראשית", "ברא", "אלהים"]:
            self.assertIn(expected, cleaned)

    def test_exhaustive_diacritic_removal(self):
        """Every codepoint in U+0591..U+05C7 must be stripped."""
        diacritics = "".join(chr(c) for c in range(0x0591, 0x05C8))
        raw = diacritics + "בגד" + diacritics
        self.assertEqual(clean_hebrew(raw), "בגד")

    def test_preserves_whitespace_between_words(self):
        raw = "אלף בית גימל"
        self.assertEqual(clean_hebrew(raw), "אלף בית גימל")

    def test_handles_mixed_content(self):
        # Niqqud mixed with ASCII and spaces
        raw = "  בְּרֵאשִׁית 1:1  "
        self.assertEqual(clean_hebrew(raw), "בראשית 1:1")


class TestChunking(unittest.TestCase):

    def test_all_chunks_are_full_size(self):
        tokens = list(range(100))
        chunks = chunk_tokens(tokens, chunk_size=25)
        self.assertEqual(len(chunks), 4)
        self.assertTrue(all(len(c) == 25 for c in chunks))

    def test_drops_trailing_partial_chunk(self):
        tokens = list(range(103))  # 4 full + 3 leftover
        chunks = chunk_tokens(tokens, chunk_size=25)
        self.assertEqual(len(chunks), 4)
        # Last full chunk ends at index 99, nothing from 100..102
        self.assertEqual(chunks[-1][-1], 99)

    def test_empty_input(self):
        self.assertEqual(chunk_tokens([], chunk_size=10), [])

    def test_input_shorter_than_chunk(self):
        self.assertEqual(chunk_tokens([1, 2, 3], chunk_size=10), [])

    def test_pad_and_mask_shapes(self):
        chunk = [1, 2, 3]
        result = pad_and_mask(chunk, chunk_size=10, pad_id=0)
        self.assertEqual(result["input_ids"].shape, (10,))
        self.assertEqual(result["attention_mask"].shape, (10,))
        self.assertEqual(result["attention_mask"].sum().item(), 3)

    def test_pad_and_mask_rejects_overlong_chunk(self):
        with self.assertRaises(ValueError):
            pad_and_mask([1, 2, 3, 4, 5], chunk_size=3)


class TestJSD(unittest.TestCase):
    """Section 1.2.7 moment-matched JSD must satisfy identity and symmetry."""

    def test_self_distance_is_zero(self):
        torch.manual_seed(0)
        mu = torch.randn(1, 16)
        var = torch.rand(1, 16) + 0.1
        self.assertAlmostEqual(
            jsd_gaussian(mu, var, mu, var).item(), 0.0, places=4
        )

    def test_symmetry(self):
        torch.manual_seed(0)
        mu1, mu2 = torch.randn(1, 16), torch.randn(1, 16)
        var1 = torch.rand(1, 16) + 0.1
        var2 = torch.rand(1, 16) + 0.1
        d12 = jsd_gaussian(mu1, var1, mu2, var2).item()
        d21 = jsd_gaussian(mu2, var2, mu1, var1).item()
        self.assertAlmostEqual(d12, d21, places=5)

    def test_non_negative(self):
        torch.manual_seed(1)
        mu1, mu2 = torch.randn(1, 16), torch.randn(1, 16)
        var1 = torch.rand(1, 16) + 0.1
        var2 = torch.rand(1, 16) + 0.1
        self.assertGreaterEqual(
            jsd_gaussian(mu1, var1, mu2, var2).item(), 0.0
        )

    def test_monotonicity_in_mean_separation(self):
        """As means separate, JSD should (mostly) grow."""
        mu1 = torch.zeros(1, 16)
        var1 = torch.ones(1, 16)
        var2 = torch.ones(1, 16)
        near = jsd_gaussian(
            mu1, var1, torch.full((1, 16), 0.5), var2
        ).item()
        far = jsd_gaussian(
            mu1, var1, torch.full((1, 16), 5.0), var2
        ).item()
        self.assertLess(near, far)

    def test_batch_shape(self):
        """JSD should return one scalar per batch element."""
        torch.manual_seed(2)
        B = 8
        mu1, mu2 = torch.randn(B, 16), torch.randn(B, 16)
        var1 = torch.rand(B, 16) + 0.1
        var2 = torch.rand(B, 16) + 0.1
        out = jsd_gaussian(mu1, var1, mu2, var2)
        self.assertEqual(out.shape, (B,))


class TestW2(unittest.TestCase):

    def test_self_distance_is_zero(self):
        torch.manual_seed(0)
        mu = torch.randn(1, 16)
        var = torch.rand(1, 16) + 0.1
        self.assertAlmostEqual(
            w2_gaussian_diag(mu, var, mu, var).item(), 0.0, places=5
        )

    def test_symmetry(self):
        torch.manual_seed(0)
        mu1, mu2 = torch.randn(1, 16), torch.randn(1, 16)
        var1 = torch.rand(1, 16) + 0.1
        var2 = torch.rand(1, 16) + 0.1
        d12 = w2_gaussian_diag(mu1, var1, mu2, var2).item()
        d21 = w2_gaussian_diag(mu2, var2, mu1, var1).item()
        self.assertAlmostEqual(d12, d21, places=5)

    def test_non_negative(self):
        torch.manual_seed(3)
        mu1, mu2 = torch.randn(1, 16), torch.randn(1, 16)
        var1 = torch.rand(1, 16) + 0.1
        var2 = torch.rand(1, 16) + 0.1
        self.assertGreaterEqual(
            w2_gaussian_diag(mu1, var1, mu2, var2).item(), 0.0
        )


class TestVarianceHead(unittest.TestCase):
    """Phase 1 spec §3.2.3 — variance head output must be strictly positive."""

    def test_softplus_floor_is_positive(self):
        """Softplus + 1e-6 floor must be > 0 for any input including large negatives."""
        import torch.nn as nn
        softplus = nn.Softplus()
        floor = 1e-6
        extreme_negative = torch.full((4, 768), -1e6)
        out = softplus(extreme_negative) + floor
        self.assertTrue((out > 0).all().item())

    def test_softplus_floor_for_random_inputs(self):
        """Variance must be positive for random (possibly negative) pre-activations."""
        import torch.nn as nn
        softplus = nn.Softplus()
        floor = 1e-6
        torch.manual_seed(0)
        pre_activation = torch.randn(16, 768) * 10  # large range
        out = softplus(pre_activation) + floor
        self.assertTrue((out > 0).all().item())

    def test_softplus_is_not_relu(self):
        """Softplus must be smooth — output for small negatives must be > 0 (unlike ReLU)."""
        import torch.nn as nn
        softplus = nn.Softplus()
        slightly_negative = torch.tensor([[-0.01]])
        self.assertGreater(softplus(slightly_negative).item(), 0.0)


class TestIsolationForestThreshold(unittest.TestCase):
    """Phase 1 spec §3.2.5 — IF must correctly separate anomalies from normals."""

    def test_synthetic_anomalies_labeled_minus_one(self):
        """Points far from the normal cluster must be flagged as -1."""
        from sklearn.ensemble import IsolationForest
        import numpy as np
        rng = np.random.default_rng(42)
        # Normal cluster tightly around 0
        normal = rng.normal(loc=0.0, scale=0.1, size=(100, 1))
        # Clear anomalies far away
        anomalies = rng.normal(loc=10.0, scale=0.1, size=(5, 1))
        X_train = normal
        X_test = np.vstack([normal[:10], anomalies])
        clf = IsolationForest(contamination=0.1, random_state=42)
        clf.fit(X_train)
        preds = clf.predict(X_test)
        # All 5 injected anomalies should be flagged
        anomaly_preds = preds[10:]
        self.assertTrue(all(p == -1 for p in anomaly_preds),
                        f"Expected all -1, got {anomaly_preds}")

    def test_normal_points_labeled_plus_one(self):
        """Points inside the normal cluster must NOT be flagged."""
        from sklearn.ensemble import IsolationForest
        import numpy as np
        rng = np.random.default_rng(0)
        normal = rng.normal(loc=0.0, scale=0.1, size=(200, 1))
        clf = IsolationForest(contamination=0.05, random_state=0)
        clf.fit(normal)
        # Points exactly at cluster centre must be +1
        centre_points = np.zeros((10, 1))
        preds = clf.predict(centre_points)
        self.assertTrue(all(p == 1 for p in preds),
                        f"Expected all +1, got {preds}")

    def test_decision_function_ordering(self):
        """IF decision_function score must be lower for anomalies than for normals."""
        from sklearn.ensemble import IsolationForest
        import numpy as np
        rng = np.random.default_rng(1)
        normal = rng.normal(0, 0.1, (200, 1))
        clf = IsolationForest(contamination="auto", random_state=1)
        clf.fit(normal)
        score_normal = clf.decision_function(np.zeros((1, 1)))[0]
        score_anomaly = clf.decision_function(np.array([[10.0]]))[0]
        self.assertGreater(score_normal, score_anomaly)


class TestReproducibility(unittest.TestCase):

    def test_set_seed_reproduces_torch(self):
        set_seed(42)
        a = torch.randn(10)
        set_seed(42)
        b = torch.randn(10)
        self.assertTrue(torch.allclose(a, b))

    def test_set_seed_reproduces_numpy(self):
        import numpy as np
        set_seed(7)
        a = np.random.rand(10)
        set_seed(7)
        b = np.random.rand(10)
        self.assertTrue(np.allclose(a, b))

    def test_set_seed_reproduces_random(self):
        import random
        set_seed(7)
        a = [random.random() for _ in range(5)]
        set_seed(7)
        b = [random.random() for _ in range(5)]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
