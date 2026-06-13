"""Tests for ChunkPairDataset balanced sampling."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from losses import ChunkPairDataset


def _fake_chunks(n_chunks, chunk_size=10, start_token=1):
    """Generate n distinct fake token-list chunks for tests."""
    return [[start_token + i] * chunk_size for i in range(n_chunks)]


class TestChunkPairDataset(unittest.TestCase):

    def test_balanced_pairs_per_author(self):
        """Every author should contribute the same # of pairs."""
        chunks = {
            "big": _fake_chunks(50, start_token=100),
            "mid": _fake_chunks(20, start_token=200),
            "tiny": _fake_chunks(5, start_token=300),
        }
        ds = ChunkPairDataset(chunks, pairs_per_author=10, chunk_size=10)
        # 3 authors * 10 pos + 10 neg = 60 samples
        self.assertEqual(len(ds), 60)

    def test_defaults_to_biggest_author(self):
        chunks = {"big": _fake_chunks(30), "tiny": _fake_chunks(5)}
        ds = ChunkPairDataset(chunks, chunk_size=10)
        # Default k = max(30, 5) = 30; 2 authors * 2 * 30 = 120
        self.assertEqual(len(ds), 120)

    def test_positive_and_negative_split_is_even(self):
        """Same number of labels 0 and 1 per author by construction."""
        chunks = {"a": _fake_chunks(20), "b": _fake_chunks(20)}
        ds = ChunkPairDataset(chunks, pairs_per_author=15, chunk_size=10)
        labels = [float(ds.samples[i][2]) for i in range(len(ds))]
        self.assertEqual(labels.count(1.0), 30)  # 2 authors * 15 positives
        self.assertEqual(labels.count(0.0), 30)

    def test_deterministic_with_seed(self):
        chunks = {"a": _fake_chunks(20), "b": _fake_chunks(20)}
        ds1 = ChunkPairDataset(chunks, pairs_per_author=10, seed=7, chunk_size=10)
        ds2 = ChunkPairDataset(chunks, pairs_per_author=10, seed=7, chunk_size=10)
        self.assertEqual(ds1.samples, ds2.samples)

    def test_different_seeds_differ(self):
        chunks = {"a": _fake_chunks(20), "b": _fake_chunks(20)}
        ds1 = ChunkPairDataset(chunks, pairs_per_author=10, seed=1, chunk_size=10)
        ds2 = ChunkPairDataset(chunks, pairs_per_author=10, seed=2, chunk_size=10)
        self.assertNotEqual(ds1.samples, ds2.samples)

    def test_rejects_single_author(self):
        with self.assertRaises(ValueError):
            ChunkPairDataset({"only_one": _fake_chunks(10)}, chunk_size=10)

    def test_rejects_author_with_one_chunk(self):
        with self.assertRaises(ValueError):
            ChunkPairDataset(
                {"a": _fake_chunks(1), "b": _fake_chunks(10)},
                pairs_per_author=5, chunk_size=10,
            )

    def test_getitem_returns_correct_shape(self):
        chunks = {"a": _fake_chunks(10), "b": _fake_chunks(10)}
        ds = ChunkPairDataset(chunks, pairs_per_author=3, chunk_size=10)
        item = ds[0]
        self.assertEqual(item["input_ids_1"].shape, (10,))
        self.assertEqual(item["attention_mask_1"].shape, (10,))
        self.assertIn(item["label"].item(), [0.0, 1.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)