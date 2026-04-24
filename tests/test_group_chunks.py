"""Tests for group_batches_to_chunks — the k-batch signal grouping helper."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing import group_batches_to_chunks


class TestGroupBatchesToChunks(unittest.TestCase):

    def test_exact_division(self):
        """10 batches, k=5 -> 2 chunks of 5."""
        out = group_batches_to_chunks(list(range(10)), k=5)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0], [0, 1, 2, 3, 4])
        self.assertEqual(out[1], [5, 6, 7, 8, 9])

    def test_trailing_partial_dropped(self):
        """11 batches, k=5 -> still 2 chunks (last partial dropped)."""
        out = group_batches_to_chunks(list(range(11)), k=5)
        self.assertEqual(len(out), 2)
        # Final batch (10) is not in any chunk
        flat = [x for chunk in out for x in chunk]
        self.assertNotIn(10, flat)

    def test_shorter_than_k(self):
        """Fewer than k items -> empty result."""
        self.assertEqual(group_batches_to_chunks([1, 2, 3], k=5), [])

    def test_empty_input(self):
        self.assertEqual(group_batches_to_chunks([], k=5), [])

    def test_k_one_is_identity_per_item(self):
        """k=1 wraps each item in its own singleton chunk."""
        out = group_batches_to_chunks([10, 20, 30], k=1)
        self.assertEqual(out, [[10], [20], [30]])

    def test_preserves_order(self):
        """Grouping should be contiguous, not rearrange items."""
        items = ["a", "b", "c", "d", "e", "f"]
        out = group_batches_to_chunks(items, k=2)
        self.assertEqual(out, [["a", "b"], ["c", "d"], ["e", "f"]])

    def test_type_agnostic(self):
        """Should work on floats, tuples, whatever."""
        out = group_batches_to_chunks([0.1, 0.2, 0.3, 0.4], k=2)
        self.assertEqual(out, [[0.1, 0.2], [0.3, 0.4]])

    def test_zero_k_raises(self):
        with self.assertRaises(ValueError):
            group_batches_to_chunks([1, 2, 3], k=0)

    def test_negative_k_raises(self):
        with self.assertRaises(ValueError):
            group_batches_to_chunks([1, 2, 3], k=-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)