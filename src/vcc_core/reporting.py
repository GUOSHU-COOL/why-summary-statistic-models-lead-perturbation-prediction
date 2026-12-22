from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import SOURCES, package_root
from .metrics import CANONICAL_13


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def write_report(output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    transfer = _load(output_dir / "transfer/summary.json")
    # Published set: the one with a reference value. Transfer set: the one where
    # the eight-parameter model has predictions. They are different perturbations
    # and their numbers must never be put in the same column.
    shared_baseline = _load(output_dir / "shared_specific/baseline_other3_mean/summary.json")
    shared_transfer = _load(output_dir / "shared_specific/eight_parameter_transfer/summary.json")
    transfer_split_baseline_path = (
        output_dir / f"shared_specific/baseline_other3_mean_{shared_transfer.get('setting', '')}/summary.json"
    )
    shared_baseline_transfer_split = (
        _load(transfer_split_baseline_path) if transfer_split_baseline_path.exists() else None
    )
    published_shared = _load(package_root() / "configs/published_reference.json")["shared_specific"]
    verification = _load(output_dir / "verification.json")

    weights = pd.DataFrame(
        [{ "target": target, **record["parameters"]["weights"], "temperature": record["parameters"]["temperature"]}
         for target, record in transfer["targets"].items()]
    )
    weights.to_csv(output_dir / "learned_parameters.csv", index=False)
    fig, axis = plt.subplots(figsize=(9, 4.5))
    bottom = np.zeros(len(weights))
    for source in SOURCES:
        values = weights[source].to_numpy()
        axis.bar(weights["target"], values, bottom=bottom, label=source)
        bottom += values
    axis.set_ylabel("Weight")
    axis.set_title("Seven similarity weights; one temperature is learned in addition")
    axis.legend(ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "learned_weights.png", dpi=180)
    plt.close(fig)

    summary_sources = [("other-three-line mean", shared_baseline), ("eight-parameter transfer", shared_transfer)]
    if shared_baseline_transfer_split is not None:
        summary_sources.insert(1, ("other-three-line mean", shared_baseline_transfer_split))
    metric_rows = [
        {"model": model, "setting": row.get("setting"), **row["fold_mean"]} for model, row in summary_sources
    ]
    pd.DataFrame(metric_rows).to_csv(output_dir / "shared_specific_summary.csv", index=False)

    lines = [
        "# VCC core reproduction report",
        "",
        "This report contains values computed in this run. The PIE/Rhaister/TabICL comparison table below is published context and is not recomputed by this command.",
        "",
        f"Automatic verification: **{'pass' if verification['passed'] else 'fail'}** ({sum(check['passed'] for check in verification['checks'])}/{len(verification['checks'])} checks). Details are in `verification.json`.",
        "",
        "## Eight-parameter response transfer",
        "",
        "Each fold fits seven similarity weights and one temperature on donor training genes only. Target labels are read after prediction to compute metrics.",
        "",
        "| Target | Donor | " + " | ".join(CANONICAL_13) + " |",
        "|---|---|" + "---:|" * len(CANONICAL_13),
    ]
    for target, record in transfer["targets"].items():
        lines.append(
            f"| {target} | {record['donor']} | " + " | ".join(f"{record['metrics'][key]:.4f}" for key in CANONICAL_13) + " |"
        )
    lines += [
        "",
        "Learned parameters are saved in `learned_parameters.csv` and `transfer/summary.json`.",
        "",
        "## Shared and cell-line-specific responses",
        "",
        "The common response is the mean delta in the other three lines. Specificity is the partial Pearson correlation with truth given this common response.",
        "",
        f"**Published perturbation set** (`{published_shared['setting']}`: the seen-perturbation query of each fold, "
        "restricted to the perturbations measured in all four lines). This is the set the published figure is "
        "defined on, and the row below is recomputed from the data rather than quoted.",
        "",
        "| Model | Pairs per fold | Total Pearson | Common Pearson | Specific partial Pearson | Published total |",
        "|---|---|---:|---:|---:|---:|",
    ]

    def _row(name, source, published=None):
        fold_mean = source["fold_mean"]
        value = fold_mean["specific_partial_pearson"]
        counts = "/".join(str(fold["n_perturbations"]) for fold in source["folds"])
        tail = f" {published:.4f} |" if published is not None else " n/a |"
        return (
            f"| {name} | {counts} | {fold_mean['total_pearson']:.4f} | {fold_mean['common_pearson']:.3f} | "
            f"{'undefined' if value is None else f'{value:.3f}'} |{tail}"
        )

    lines.append(_row("Other-three-line mean", shared_baseline, published_shared["baseline_other3_mean"]["total_pearson"]))
    lines += [
        "",
        f"**Transfer perturbation set** (`{shared_transfer.get('setting')}`: the unseen-perturbation query of each "
        "fold, where this package's transfer model predicts). The published figure has no row on this set, so the "
        "numbers below are internally comparable only and must not be read against the published values.",
        "",
        "| Model | Pairs per fold | Total Pearson | Common Pearson | Specific partial Pearson | Published total |",
        "|---|---|---:|---:|---:|---:|",
    ]
    if shared_baseline_transfer_split is not None:
        lines.append(_row("Other-three-line mean", shared_baseline_transfer_split))
    lines.append(_row("Eight-parameter transfer", shared_transfer))
    lines += [
        "",
        "Published comparison values on the published set (four-fold means; not recomputed here, because they need "
        "the competitors' prediction files):",
        "",
        "| Published model | Total | Common | Specific partial |",
        "|---|---:|---:|---:|",
        *(
            f"| {name.replace('_', ' ')} | {row['total_pearson']:.3f} | {row['common_pearson']:.3f} "
            f"| {row['specific_partial_pearson']:.3f} |"
            for name, row in published_shared["models"].items()
        ),
        "",
        "To recompute another model, provide four `<target>.npz` files containing `perturbations` and a full-gene-axis `delta` array; see docs/PREDICTIONS.md.",
    ]
    report_markdown = "\n".join(lines) + "\n"
    (output_dir / "report.md").write_text(report_markdown)
    try:
        import markdown

        body = markdown.markdown(report_markdown, extensions=["tables"])
    except ImportError:
        from html import escape

        body = f"<pre>{escape(report_markdown)}</pre>"
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>VCC core report</title><style>body{{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 24px}}table{{border-collapse:collapse}}td,th{{border:1px solid #bbb;padding:6px 9px}}img{{max-width:100%}}</style></head><body>{body}<img src='learned_weights.png' alt='Learned weights'></body></html>"
    (output_dir / "report.html").write_text(html)
