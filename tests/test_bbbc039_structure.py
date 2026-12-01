"""Small independent checks of the heterogeneous-radius structural audit."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from analyze_bbbc039_structure import analyze_field, best_scalar_cutoff_mismatch


class BBBC039StructureTests(unittest.TestCase):
    def test_scalar_optimum_matches_explicit_cutoff_enumeration(self):
        positions = np.array([[0., 0.], [3., 0.], [7., 0.], [8., 2.]])
        radii = np.array([1., 1.5, .6, 2.])
        target = np.array([[0, 1], [1, 2], [2, 3]])
        result = best_scalar_cutoff_mismatch(positions, radii, target)
        target_set = {tuple(pair) for pair in target.tolist()}
        gaps = [
            (float(np.linalg.norm(positions[i] - positions[j]) - radii[i] - radii[j]), i, j)
            for i in range(4) for j in range(i + 1, 4)
        ]
        expected = min(
            len(target_set.symmetric_difference(
                {(i, j) for gap, i, j in gaps if gap <= cutoff}
            ))
            for cutoff in [float("-inf"), *sorted({row[0] for row in gaps})]
        )
        self.assertEqual(result["mismatch"], expected)

    def test_cross_component_ambiguity_counts_mergers(self):
        positions = np.array([[0., 0.], [2.15, 0.], [4.3, 0.]])
        radii = np.ones(3)
        result = analyze_field(positions, radii, 0.)
        self.assertEqual(result["guaranteed_components"], 3)
        self.assertEqual(result["possible_components"], 1)
        self.assertEqual(result["ambiguous_edges"], 2)
        self.assertEqual(result["ambiguous_cross_guaranteed_component"], 2)
        self.assertEqual(result["component_mergers"], 2)
        self.assertEqual(result["guaranteed_isolated_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
