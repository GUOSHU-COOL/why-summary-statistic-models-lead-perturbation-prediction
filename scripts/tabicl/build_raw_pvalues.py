#!/usr/bin/env python3
"""Rebuild the raw DE p-value matrix from the public PIE `de/*.parquet` files.

Output: float32 array aligned row-for-row with `preprocessed/lfc_true.npy`
(shape 5459 x 6642). Rows/genes without a reported p-value, and untested entries, are 1.
Needs the `de/` folder of arcinstitute/PIE_replogle_nadig_essential (about 1.2 GB):
    python scripts/tabicl/download_data.py --with-de
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--dataset-dir", type=Path, default=Path("data/responses"), help="folder containing preprocessed/ and de/")
ap.add_argument("--output", type=Path, default=Path("data/raw_pvalues_pie_20c9fae.npy"))
args = ap.parse_args()
pre = args.dataset_dir / "preprocessed"
meta = json.loads((pre / "meta.json").read_text())
ci, pi = np.load(pre / "ctx_ids.npy"), np.load(pre / "pert_ids.npy")
tested = np.load(pre / "tested.npy", mmap_mode="r")
shape = np.load(pre / "lfc_true.npy", mmap_mode="r").shape
pert_name = {v: k for k, v in meta["pert_to_id"].items()}
row_lookup = np.full((meta["num_contexts"], meta["num_perts"]), -1, dtype=np.int64)
row_lookup[ci, pi] = np.arange(len(ci))
out = np.ones(shape, dtype=np.float32)
gene_vocab = pd.Index(meta["genes"])
pert_vocab = pd.Index([pert_name[i] for i in range(meta["num_perts"])])
for context, cid in meta["context_to_id"].items():
    name = {"k562": "K562", "rpe1": "RPE1"}.get(context, context)
    for batch in pq.ParquetFile(args.dataset_dir / "de" / f"{name}.parquet").iter_batches(
            batch_size=262144, columns=["target", "feature", "p_value"]):
        frame = batch.to_pandas()
        pids = pert_vocab.get_indexer(frame["target"])
        gids = gene_vocab.get_indexer(frame["feature"])
        valid = (pids >= 0) & (gids >= 0)
        pids, gids = pids[valid], gids[valid]
        ridx = row_lookup[cid, pids]
        vals = frame["p_value"].to_numpy()[valid]
        keep = (ridx >= 0) & np.isfinite(vals)
        out[ridx[keep], gids[keep]] = vals[keep]
    print("loaded", context, flush=True)
out[~np.asarray(tested)] = 1
args.output.parent.mkdir(parents=True, exist_ok=True)
np.save(args.output, out)
print("wrote", args.output, out.shape, "finite:", bool(np.isfinite(out).all()))
