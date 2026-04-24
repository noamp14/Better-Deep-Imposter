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
