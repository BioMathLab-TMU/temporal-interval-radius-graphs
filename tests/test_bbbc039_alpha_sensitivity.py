"""Check the new width audit against the independently archived 10% analysis."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class BBBCWidthAuditTest(unittest.TestCase):
    def test_archived_endpoint_agreement_and_nesting(self):
        new = json.loads((ROOT / "data/derived/bbbc039_alpha_sensitivity.json").read_text())
        previous = json.loads((ROOT / "data/derived/bbbc039_radius_graph.json").read_text())
        old = {
            (row["mask"], item["threshold_px"]): item
            for row in previous["records"] for item in row["thresholds"]
        }
        grouped = {}
        for row in new["records"]:
            grouped.setdefault((row["field"], row["surface_gap_px"]), []).append(row)
        self.assertEqual(len(grouped), 394)
        for key, rows in grouped.items():
            rows.sort(key=lambda r: r["alpha"])
            self.assertEqual([r["alpha"] for r in rows], [0, .025, .05, .1])
            self.assertEqual(rows[0]["guaranteed_edges"], rows[0]["possible_edges"])
            self.assertEqual(rows[0]["guaranteed_components"], rows[0]["possible_components"])
            self.assertEqual(
                [r["guaranteed_edges"] for r in rows],
                sorted((r["guaranteed_edges"] for r in rows), reverse=True),
            )
            self.assertEqual(
                [r["possible_edges"] for r in rows],
                sorted(r["possible_edges"] for r in rows),
            )
            final, archived = rows[-1], old[key]
            for column in ("guaranteed_edges", "possible_edges", "guaranteed_components", "possible_components"):
                self.assertEqual(final[column], archived[column])


if __name__ == "__main__":
    unittest.main()
