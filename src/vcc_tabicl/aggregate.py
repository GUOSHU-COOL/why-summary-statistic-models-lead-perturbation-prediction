"""Equal-weight four-fold mean and sample standard deviation of per-fold score files."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

FOLDS = ("k562", "hepg2", "jurkat", "rpe1")


def aggregate(scores_dir: Path) -> dict:
    rows = {f: json.loads((scores_dir / f"{f}_scored.json").read_text()) for f in FOLDS}
    out = {}
    for setting in rows[FOLDS[0]]:
        out[setting] = {}
        for metric in rows[FOLDS[0]][setting]:
            v = [rows[f][setting][metric] for f in FOLDS]
            out[setting][metric] = {"mean": statistics.mean(v), "sample_std": statistics.stdev(v),
                                    "per_fold": dict(zip(FOLDS, v))}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scores_dir", type=Path, help="directory holding {k562,hepg2,jurkat,rpe1}_scored.json")
    ap.add_argument("--output", type=Path, required=True, help="writes <output>.json and <output>.csv")
    args = ap.parse_args(argv)
    result = aggregate(args.scores_dir)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    with args.output.with_suffix(".csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "metric", "mean", "sample_std", *FOLDS])
        for s, ms in result.items():
            for m, v in ms.items():
                w.writerow([s, m, f"{v['mean']:.6f}", f"{v['sample_std']:.6f}", *[f"{v['per_fold'][f]:.6f}" for f in FOLDS]])
    print(args.output.with_suffix(".csv").read_text())


if __name__ == "__main__":
    main()
