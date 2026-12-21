"""Score a fold's predictions with this repository's own PIE metric implementation.

Per setting, the six PIE metrics are computed for every cell line in the query set and
averaged equally over cell lines (for `unseen_ctx` that is the single held-out line).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vcc_core.metrics import PIE_KEYS, pie_metrics

from .adapter import load_responses, rows_from_split


def score_fold(responses: Path, pred_file: Path, splits: Path | None = None, fold: str | None = None) -> dict:
    d = load_responses(responses)
    genes = list(d["meta"]["genes"])
    z = np.load(pred_file, allow_pickle=False)
    query = z["rows"]
    q0 = np.nextafter(np.float32(0.05), np.float32(0))
    p_de = (q0 / (z["q_pred"] + q0)).astype(np.float32)
    if "setting_names" in z.files:
        setting_rows = {str(s): z[f"rows_{s}"] for s in z["setting_names"]}
    else:  # predictions written before the rows were stored: rebuild them from the splits
        assert splits is not None and fold is not None, "pass --splits and --fold for this predictions file"
        setting_rows = {s: rows_from_split(splits / s / fold / "test.json", d["contexts"], d["perts"])
                        for s in ("unseen_ctx", "unseen_pert", "unseen_ctx_pert")}
    out = {}
    for setting, rows in setting_rows.items():
        pos = np.searchsorted(query, rows)
        assert np.array_equal(query[pos], rows)
        per_context = []
        for ctx in sorted(set(d["contexts"][rows])):
            sel = np.flatnonzero(d["contexts"][rows] == ctx)
            idx, p = rows[sel], pos[sel]
            tested = np.asarray(d["tested"][idx], dtype=bool)
            per_context.append(pie_metrics(
                pred={"prob": p_de[p], "lfc": z["lfc_pred"][p], "delta": z["delta_pred"][p]},
                truth={"lfc": np.asarray(d["lfc"][idx]), "delta": np.asarray(d["delta"][idx]),
                       "tested": tested, "de": (np.asarray(d["fdr"][idx]) < 0.05) & tested},
                genes=genes, perts=list(d["perts"][idx]), ctrl=d["control"][d["ci"][idx]],
            ))
        out[setting] = {k: float(np.mean([m[k] for m in per_context])) for k in PIE_KEYS}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True, help="a fold's predictions.npz")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--splits", type=Path, help="only for older predictions.npz without stored rows")
    ap.add_argument("--fold", help="only for older predictions.npz without stored rows")
    args = ap.parse_args(argv)
    metrics = score_fold(args.responses, args.predictions, args.splits, args.fold)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
