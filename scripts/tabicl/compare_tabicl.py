#!/usr/bin/env python3
"""Compare a fresh four-fold summary with expected_results/tabicl/four_fold_summary.json.

TabICL inference on a GPU is not bit-reproducible across hardware and driver versions, so the
default tolerance is loose (0.01 absolute on every per-fold metric); scoring alone is exact.
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("fresh", type=Path)
ap.add_argument("--reference", type=Path, default=Path("expected_results/tabicl/four_fold_summary.json"))
ap.add_argument("--tol", type=float, default=0.01)
a = ap.parse_args()
fresh, ref = json.loads(a.fresh.read_text()), json.loads(a.reference.read_text())
worst, bad = 0.0, []
for s in ref:
    for m in ref[s]:
        for f, v in ref[s][m]["per_fold"].items():
            d = abs(fresh[s][m]["per_fold"][f] - v)
            worst = max(worst, d)
            if d > a.tol:
                bad.append((s, m, f, v, fresh[s][m]["per_fold"][f]))
print(f"largest per-fold difference: {worst:.5f} (tolerance {a.tol})")
for row in bad:
    print("OUTSIDE TOLERANCE", row)
raise SystemExit(1 if bad else 0)
