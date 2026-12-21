#!/usr/bin/env python3
"""Download the pinned public inputs of the TabICL experiment into data/.

Writes data/{responses,splits,sources}. The revisions come from configs/tabicl/five_source.json.
The TabICL checkpoint is NOT downloaded here; see docs/TABICL.md.
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--config", type=Path, default=Path("configs/tabicl/five_source.json"))
ap.add_argument("--data-dir", type=Path, default=Path("data"))
ap.add_argument("--with-de", action="store_true", help="also fetch de/*.parquet (~1.2 GB) for build_raw_pvalues.py")
args = ap.parse_args()
cfg = json.loads(args.config.read_text())
src = cfg["sources"]
jobs = {
    "responses": ("arcinstitute/PIE_replogle_nadig_essential", cfg["data_revision"],
                  ["preprocessed/*"] + (["de/*"] if args.with_de else [])),
    "splits": ("arcinstitute/PIE_splits", cfg["split_revision"],
               [f"replogle_wdataset/{s}/*/*.json" for s in cfg["settings"]]),
    "sources": ("arcinstitute/PIE_sources", cfg["sources_revision"], [f"{s}/*" for s in src]),
}
for name, (repo, revision, patterns) in jobs.items():
    target = args.data_dir / name
    snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, allow_patterns=patterns, local_dir=target)
    print(name, "->", target)
