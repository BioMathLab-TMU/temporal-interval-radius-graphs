"""Analytic graph examples for exact independent/shared edge-count moments."""
from __future__ import annotations

import sys
import json
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from exact_endpoint_edge_moments import (  # noqa: E402
    exact_edge_moments,
    frame_geometry,
    incident_covariance_sweep,
    uniform_integral_of_product,
)


class ExactMomentTests(unittest.TestCase):
    def test_archived_moment_records_match_report_scope(self):
        derived = ROOT / "data" / "derived"
        for tag, width in (("0p05", 0.05), ("0p10", 0.10)):
            report = json.loads((derived / f"exact_endpoint_edge_moments_{tag}.json").read_text())
            self.assertEqual(report["width"], width)
            self.assertTrue(report["source_hashes_checked"])
            self.assertEqual(len(report["archive"]), 15)
            self.assertEqual(len(report["synthetic"]), 9)
            for record in report["archive"]:
                for law in ("independent_uniform", "common_uniform"):
                    self.assertGreaterEqual(record[law]["variance_edges"], 0)
    def test_one_symmetric_uncertain_edge(self):
        positions = np.array([[0.0, 0.0], [2.0, 0.0]])
        radii = np.ones(2)
        geometry = frame_geometry(positions, radii, np.ones(2, dtype=bool), 0.2, 0.0)
        result = exact_edge_moments(geometry, 0.2)
        self.assertEqual(result["uncertain_edges"], 1)
        for law in ("independent_uniform", "common_uniform"):
            self.assertAlmostEqual(result[law]["mean_edges"], 0.5, places=12)
            self.assertAlmostEqual(result[law]["variance_edges"], 0.25, places=12)

    def test_two_edges_sharing_one_varied_node(self):
        positions = np.array([[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]])
        radii = np.ones(3)
        varied = np.array([False, True, False])
        geometry = frame_geometry(positions, radii, varied, 0.2, 0.0)
        result = exact_edge_moments(geometry, 0.2)
        self.assertEqual(result["uncertain_edges"], 2)
        self.assertEqual(result["independent_uniform"]["covariance_pairs"], 1)
        for law in ("independent_uniform", "common_uniform"):
            self.assertAlmostEqual(result[law]["mean_edges"], 1.0, places=12)
            self.assertAlmostEqual(result[law]["variance_edges"], 1.0, places=12)

    def test_disjoint_uncertain_edges(self):
        positions = np.array([[0.0, 0.0], [2.0, 0.0], [100.0, 0.0], [102.0, 0.0]])
        radii = np.ones(4)
        varied = np.array([True, False, True, False])
        geometry = frame_geometry(positions, radii, varied, 0.2, 0.0)
        result = exact_edge_moments(geometry, 0.2)
        self.assertEqual(result["uncertain_edges"], 2)
        self.assertEqual(result["independent_uniform"]["covariance_pairs"], 0)
        self.assertAlmostEqual(result["independent_uniform"]["mean_edges"], 1.0, places=12)
        self.assertAlmostEqual(result["independent_uniform"]["variance_edges"], 0.5, places=12)
        self.assertAlmostEqual(result["common_uniform"]["variance_edges"], 1.0, places=12)

    def test_shared_variable_with_two_random_neighbours(self):
        positions = np.array([[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]])
        radii = np.ones(3)
        geometry = frame_geometry(positions, radii, np.ones(3, dtype=bool), 0.2, 0.0)
        result = exact_edge_moments(geometry, 0.2)
        self.assertEqual(result["uncertain_edges"], 2)
        self.assertAlmostEqual(result["independent_uniform"]["mean_edges"], 1.0, places=12)
        # Each edge has variance 1/4. Conditional on the shared middle-node
        # radius, E[p(U)^2]=1/3, so the covariance is 1/12.
        self.assertAlmostEqual(result["independent_uniform"]["variance_edges"], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(result["common_uniform"]["variance_edges"], 1.0, places=12)

    def test_sweep_matches_pairwise_integrals_with_steps_and_ramps(self):
        rng = np.random.default_rng(1407)
        for degree in (2, 5, 20):
            for _ in range(12):
                center = float(rng.uniform(0.1, 0.8))
                specs = []
                for edge in range(degree):
                    other = 0.0 if edge % 3 == 0 else float(rng.uniform(0.05, 0.7))
                    threshold = float(rng.uniform(-(center + other), center + other))
                    specs.append((center, other, threshold))
                probabilities = [uniform_integral_of_product(spec) for spec in specs]
                pairwise_twice = 2.0 * sum(
                    uniform_integral_of_product(specs[e], specs[f])
                    - probabilities[e] * probabilities[f]
                    for e in range(degree) for f in range(e + 1, degree)
                )
                self.assertAlmostEqual(
                    incident_covariance_sweep(specs, probabilities),
                    pairwise_twice,
                    delta=1e-9 * max(1.0, abs(pairwise_twice)),
                )


if __name__ == "__main__":
    unittest.main()
