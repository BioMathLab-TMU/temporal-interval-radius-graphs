#!/usr/bin/env python3
"""Audit structural radius ambiguity on heterogeneous BBBC039 mask objects.

The radius interval is a declared sensitivity scenario, not an empirically
measured segmentation error. One optimally chosen scalar gap cutoff per field
and endpoint is a descriptive comparator, not an admissible radius assignment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from analyze_bbbc039_masks import SOURCE_SHA256, objects_from_mask

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
from interval_radius_graph import build_interval_radius_graph  # noqa: E402


def best_scalar_cutoff_mismatch(
    positions: np.ndarray, nominal_radii: np.ndarray, target_pairs: np.ndarray
) -> dict:
    """Minimize edge-set symmetric difference over all common gap cutoffs.

    All tied nominal gaps enter together because the edge rule is <= cutoff.
    This full-pair calculation also permits the empty graph as a baseline.
    """
    n = len(nominal_radii)
    if n < 2:
        return {"mismatch": 0, "cutoff_px": None, "target_edges": 0}
    i, j = np.triu_indices(n, 1)
    gap = np.linalg.norm(positions[i] - positions[j], axis=1) - nominal_radii[i] - nominal_radii[j]
    target = np.zeros(len(gap), dtype=np.int8)
    if len(target_pairs):
        # Condensed-matrix index for an unordered pair (i,j), i<j.
        a, b = target_pairs[:, 0], target_pairs[:, 1]
        index = n * a - a * (a + 1) // 2 + (b - a - 1)
        target[index] = 1
    order = np.argsort(gap, kind="stable")
    sorted_gap, sorted_target = gap[order], target[order]
    values, starts, counts = np.unique(
        sorted_gap, return_index=True, return_counts=True
    )
    ends = starts + counts
    positive_prefix = np.cumsum(sorted_target, dtype=np.int64)
    included_positive = positive_prefix[ends - 1]
    total_positive = int(positive_prefix[-1])
    errors = ends + total_positive - 2 * included_positive
    best = int(np.argmin(np.r_[total_positive, errors]))
    return {
        "mismatch": int(total_positive if best == 0 else errors[best - 1]),
        "cutoff_px": None if best == 0 else float(values[best - 1]),
        "target_edges": total_positive,
    }


def analyze_field(positions: np.ndarray, radii: np.ndarray, threshold: float) -> dict:
    graph = build_interval_radius_graph(positions, .9 * radii, 1.1 * radii, threshold)
    ambiguous = graph.radius_dependent_pairs
    labels = graph.guaranteed_summary["labels"]
    cross_count = int(np.count_nonzero(
        labels[ambiguous[:, 0]] != labels[ambiguous[:, 1]]
    )) if len(ambiguous) else 0
    lower_components = int(graph.guaranteed_summary["n_components"])
    upper_components = int(graph.possible_summary["n_components"])
    return {
        "threshold_px": threshold,
        "n_objects": len(radii),
        "nominal_radius_min_px": float(np.min(radii)),
        "nominal_radius_max_px": float(np.max(radii)),
        "guaranteed_edges": len(graph.guaranteed_pairs),
        "possible_edges": len(graph.possible_pairs),
        "ambiguous_edges": len(ambiguous),
        "ambiguous_within_guaranteed_component": len(ambiguous) - cross_count,
        "ambiguous_cross_guaranteed_component": cross_count,
        "component_mergers": lower_components - upper_components,
        "guaranteed_components": lower_components,
        "possible_components": upper_components,
        "guaranteed_lcc": graph.guaranteed_summary["largest_component_fraction"],
        "possible_lcc": graph.possible_summary["largest_component_fraction"],
        "guaranteed_isolated_fraction": graph.guaranteed_summary["isolated_fraction"],
        "best_scalar_guaranteed": best_scalar_cutoff_mismatch(
            positions, radii, graph.guaranteed_pairs
        ),
        "best_scalar_possible": best_scalar_cutoff_mismatch(
            positions, radii, graph.possible_pairs
        ),
    }


def analyze(source: Path) -> dict:
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("BBBC039 source archive checksum mismatch")
    records = []
    with zipfile.ZipFile(source) as archive:
        names = sorted(n for n in archive.namelist()
                       if n.startswith("masks/") and n.lower().endswith(".png"))
        if len(names) != 200:
            raise ValueError(f"expected 200 masks; found {len(names)}")
        for name in names:
            positions, radii = objects_from_mask(archive.read(name))
            records.append({"mask": name, "n_objects": len(radii),
                            "thresholds": [analyze_field(positions, radii, tau)
                                           for tau in (0.0, 2.0)] if len(radii) >= 2 else []})
    return {"schema": "bbbc039-structural-ambiguity-1",
            "source_sha256": digest, "radius_scenario": "nominal +/- 10 percent",
            "radius_interval_calibrated": False,
            "scalar_baseline": "per-field optimum over every tied nominal surface gap",
            "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.masks_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(f"BBBC039_STRUCTURE_OK fields={len(result['records'])}")
