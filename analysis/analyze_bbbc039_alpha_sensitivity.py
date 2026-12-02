"""Reproducible interval-width audit for the public BBBC039 masks."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "src"))
from analyze_bbbc039_masks import SOURCE_SHA256, objects_from_mask
from interval_radius_graph import build_interval_radius_graph

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--masks-zip", type=Path, required=True)
parser.add_argument("--output", type=Path, default=ROOT / "data/derived/bbbc039_alpha_sensitivity.json")
args = parser.parse_args()
digest = hashlib.sha256(args.masks_zip.read_bytes()).hexdigest()
assert digest == SOURCE_SHA256

records = []
with zipfile.ZipFile(args.masks_zip) as archive:
    names = sorted(n for n in archive.namelist() if n.startswith("masks/") and n.lower().endswith(".png"))
    assert len(names) == 200
    for name in names:
        xy, rad = objects_from_mask(archive.read(name))
        if len(rad) < 2:
            continue
        for alpha in (0.0, 0.025, 0.05, 0.10):
            for gap in (0.0, 2.0):
                g = build_interval_radius_graph(xy, (1-alpha)*rad, (1+alpha)*rad, gap)
                records.append({
                    "field": name, "n_objects": len(rad), "alpha": alpha,
                    "surface_gap_px": gap,
                    "guaranteed_edges": len(g.guaranteed_pairs),
                    "possible_edges": len(g.possible_pairs),
                    "dependent_edges": len(g.radius_dependent_pairs),
                    "guaranteed_components": g.guaranteed_summary["n_components"],
                    "possible_components": g.possible_summary["n_components"],
                    "guaranteed_lcc_fraction": g.guaranteed_summary["largest_component_fraction"],
                    "possible_lcc_fraction": g.possible_summary["largest_component_fraction"],
                })

out = {
    "schema": "bbbc039-alpha-audit-1",
    "source_sha256": digest,
    "radius_definition": "sqrt(area_pixels/pi)",
    "interval_half_widths": [0, .025, .05, .1],
    "surface_gaps_px": [0, 2],
    "records": records,
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
for gap in (0.0, 2.0):
    for a in (0.0, .025, .05, .1):
        rows = [r for r in records if r["alpha"] == a and r["surface_gap_px"] == gap]
        p = [r["dependent_edges"]/r["possible_edges"] if r["possible_edges"] else 0 for r in rows]
        c = [r["guaranteed_components"]-r["possible_components"] for r in rows]
        l = [r["possible_lcc_fraction"]-r["guaranteed_lcc_fraction"] for r in rows]
        print(f"gap={gap:g} alpha={a:g} fields={len(rows)} dep_frac_med={np.median(p):.6f} comp_width_med={np.median(c):g} lcc_width_med={np.median(l):.6f}")
