#!/usr/bin/env bash
# Train + predict the four held-out folds, then score and aggregate.
# Usage: scripts/tabicl/run_tabicl.sh <checkpoint.ckpt> data/raw_pvalues_pie_20c9fae.npy [extra adapter args, e.g. --folds k562]
set -euo pipefail
CKPT="$1"; RAWP="$2"; shift 2
DATA="${DATA_DIR:-data}"; OUT="${OUT_DIR:-results/tabicl}"
python -m vcc_tabicl.adapter \
  --responses "$DATA/responses/preprocessed" \
  --splits "$DATA/splits/replogle_wdataset" \
  --sources "$DATA/sources" \
  --raw-pvalues "$RAWP" --checkpoint "$CKPT" --out "$OUT/runs" "$@"
mkdir -p "$OUT/scores"
for fold in k562 hepg2 jurkat rpe1; do
  [ -f "$OUT/runs/tabicl_five_source_$fold/predictions.npz" ] || continue
  python -m vcc_tabicl.score --responses "$DATA/responses/preprocessed" \
    --predictions "$OUT/runs/tabicl_five_source_$fold/predictions.npz" \
    --output "$OUT/scores/${fold}_scored.json"
done
python -m vcc_tabicl.aggregate "$OUT/scores" --output "$OUT/four_fold_summary"
