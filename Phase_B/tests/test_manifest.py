"""Tests for the manifest splitter.

Locks in the invariants documented in manifest.py:
- target corpora are 100% test
- contiguous split puts first 80% in train, last 20% in test
- random split honors train_fraction and is seed-deterministic
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manifest import assign_splits


class TestAssignSplits(unittest.TestCase):

    def test_target_all_test(self):
        splits = assign_splits(n_chunks=50, role="target")
        self.assertEqual(len(splits), 50)
        self.assertTrue(all(s == "test" for s in splits))

    def test_empty_corpus(self):
        self.assertEqual(assign_splits(n_chunks=0, role="impostor"), [])
        self.assertEqual(assign_splits(n_chunks=0, role="target"), [])

    def test_contiguous_split_ratios(self):
        splits = assign_splits(
            n_chunks=100, role="impostor",
            strategy="contiguous", train_fraction=0.8,
        )
        self.assertEqual(splits.count("train"), 80)
        self.assertEqual(splits.count("test"), 20)

    def test_contiguous_order_is_train_then_test(self):
        """All train chunks must come before any test chunk."""
        splits = assign_splits(
            n_chunks=100, role="impostor",
            strategy="contiguous", train_fraction=0.8,
        )
        self.assertTrue(all(s == "train" for s in splits[:80]))
        self.assertTrue(all(s == "test" for s in splits[80:]))

    def test_random_split_ratios(self):
        splits = assign_splits(
            n_chunks=100, role="impostor",
            strategy="random", train_fraction=0.8, seed=42,
        )
        self.assertEqual(splits.count("train"), 80)
        self.assertEqual(splits.count("test"), 20)

    def test_random_split_is_deterministic_with_seed(self):
        a = assign_splits(100, "impostor", strategy="random", seed=7)
        b = assign_splits(100, "impostor", strategy="random", seed=7)
        self.assertEqual(a, b)

    def test_random_split_differs_by_seed(self):
        a = assign_splits(100, "impostor", strategy="random", seed=1)
        b = assign_splits(100, "impostor", strategy="random", seed=2)
        self.assertNotEqual(a, b)

    def test_unknown_strategy_raises(self):
        with self.assertRaises(ValueError):
            assign_splits(10, "impostor", strategy="bogus")


if __name__ == "__main__":
    unittest.main(verbosity=2)