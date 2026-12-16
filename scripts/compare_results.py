#!/usr/bin/env python3
"""Compare a fresh run in ``results/`` against the reference run in ``expected_results/``.

``vcc-core reproduce`` and ``scripts/reproduce_private.py`` already fail loudly when a
published anchor drifts.  This script answers the other question: did *this* machine
produce the same numbers as the run that is committed to the repository?  It compares
every learned scalar, every one of the 13 metrics per fold and in the four-fold mean,
and every shared/specific row, and prints the largest disagreement it found.

Usage:
    python scripts/compare_results.py [--results results] [--expected expected_results]
                                      [--tolerance 1e-06]

Exit status is 0 when every value agrees within the tolerance and 1 otherwise, so the
script is usable as a check in its own right.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Reported separately: these carry the published anchors, so a mismatch here means the
# run disagrees with the paper, not merely with this machine.
ANCHOR_CHECKS = ("against published",)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _as_float(value: str | float | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number


class Comparison:
    """Collects per-value differences and remembers the worst one."""

    def __init__(self, tolerance: float) -> None:
        self.tolerance = tolerance
        self.compared = 0
        self.skipped: list[str] = []
        self.failures: list[tuple[str, float, float, float]] = []
        self.worst: tuple[str, float] = ("", 0.0)

    def number(self, label: str, actual: float | None, expected: float | None) -> None:
        if expected is None and actual is None:
            self.compared += 1
            return
        if expected is None or actual is None:
            self.failures.append((f"{label}: one side is missing", float("nan"), float("nan"), float("nan")))
            return
        if math.isnan(expected) and math.isnan(actual):
            self.compared += 1
            return
        difference = abs(actual - expected)
        self.compared += 1
        if difference > abs(self.worst[1]):
            self.worst = (label, difference)
        if difference > self.tolerance:
            self.failures.append((label, actual, expected, difference))

    def exact(self, label: str, actual: object, expected: object) -> None:
        self.compared += 1
        if actual != expected:
            self.failures.append((f"{label}: {actual!r} vs {expected!r}", float("nan"), float("nan"), float("nan")))

    def table(self, label: str, actual_rows: list[dict], expected_rows: list[dict], key: str) -> None:
        actual_by_key = {row[key]: row for row in actual_rows}
        expected_by_key = {row[key]: row for row in expected_rows}
        if set(actual_by_key) != set(expected_by_key):
            self.failures.append(
                (f"{label}: rows {sorted(actual_by_key)} vs {sorted(expected_by_key)}", *(float("nan"),) * 3)
            )
            return
        for name, expected_row in expected_by_key.items():
            for column, expected_value in expected_row.items():
                if column == key:
                    continue
                expected_number = _as_float(expected_value)
                actual_value = actual_by_key[name].get(column)
                if expected_number is None:
                    # Text columns such as `setting` and empty cells such as an
                    # undefined specific correlation must match exactly.
                    self.exact(f"{label}[{name}].{column}", actual_value, expected_value)
                else:
                    self.number(f"{label}[{name}].{column}", _as_float(actual_value), expected_number)


def compare(results: Path, expected: Path, tolerance: float) -> Comparison:
    comparison = Comparison(tolerance)

    pairs = [
        ("transfer metrics by fold", results / "transfer/metrics_by_target.csv",
         expected / "transfer_metrics_by_target.csv", "target"),
        ("learned parameters", results / "learned_parameters.csv",
         expected / "learned_parameters.csv", "target"),
    ]
    for label, actual_path, expected_path, key in pairs:
        if not actual_path.exists():
            comparison.skipped.append(f"{label} ({actual_path} is missing)")
            continue
        comparison.table(label, _read_csv(actual_path), _read_csv(expected_path), key)

    # The shared/specific summary is keyed by model *and* setting: the same model on a
    # different perturbation set is a different row and must never be matched to it.
    summary_actual = results / "shared_specific_summary.csv"
    if summary_actual.exists():
        def keyed(rows: list[dict]) -> list[dict]:
            return [{**row, "model+setting": f"{row['model']} @ {row.get('setting')}"} for row in rows]

        comparison.table(
            "shared/specific summary",
            keyed(_read_csv(summary_actual)),
            keyed(_read_csv(expected / "shared_specific_summary.csv")),
            "model+setting",
        )
    else:
        comparison.skipped.append(f"shared/specific summary ({summary_actual} is missing)")

    for expected_path in sorted((expected / "shared_specific").glob("*.per_fold.csv")):
        model = expected_path.name[: -len(".per_fold.csv")]
        actual_path = results / "shared_specific" / model / "per_fold.csv"
        if not actual_path.exists():
            comparison.skipped.append(f"shared/specific {model} ({actual_path} is missing)")
            continue
        comparison.table(f"shared/specific {model}", _read_csv(actual_path), _read_csv(expected_path), "fold")

    mean_actual = results / "transfer/summary.json"
    if mean_actual.exists():
        actual_mean = json.loads(mean_actual.read_text())["mean_metrics"]
        expected_mean = json.loads((expected / "transfer_mean_metrics.json").read_text())
        for metric, value in expected_mean.items():
            comparison.number(f"transfer four-fold mean.{metric}", actual_mean.get(metric), value)
    else:
        comparison.skipped.append(f"transfer four-fold means ({mean_actual} is missing)")

    verification_actual = results / "verification.json"
    if verification_actual.exists():
        actual_checks = json.loads(verification_actual.read_text())["checks"]
        expected_checks = json.loads((expected / "verification.json").read_text())["checks"]
        comparison.exact(
            "verification check count", len(actual_checks), len(expected_checks)
        )
        actual_by_name = {check["name"]: check for check in actual_checks}
        for check in expected_checks:
            current = actual_by_name.get(check["name"])
            if current is None:
                comparison.failures.append((f"verification: missing check {check['name']!r}", *(float("nan"),) * 3))
                continue
            comparison.exact(f"verification[{check['name']}].passed", current["passed"], True)
            if "reference" in check:
                comparison.number(f"verification[{check['name']}].actual", current["actual"], check["actual"])
    else:
        comparison.skipped.append(f"verification ({verification_actual} is missing)")

    return comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--expected", type=Path, default=REPO_ROOT / "expected_results")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-6,
        help="Largest absolute difference treated as agreement (default 1e-06).",
    )
    args = parser.parse_args(argv)

    if not args.results.exists():
        print(f"No run to compare: {args.results} does not exist. Run the reproduction first.", file=sys.stderr)
        return 2

    comparison = compare(args.results, args.expected, args.tolerance)

    for note in comparison.skipped:
        print(f"skipped  {note}")
    if comparison.failures:
        print(f"\n{len(comparison.failures)} value(s) differ by more than {args.tolerance:g}:\n")
        for label, actual, expected_value, difference in comparison.failures:
            if math.isnan(difference):
                print(f"  {label}")
            else:
                print(f"  {label}: got {actual!r}, expected {expected_value!r} (difference {difference:.3e})")
        print(f"\nFAIL — {comparison.compared} values compared.")
        return 1

    label, difference = comparison.worst
    print(f"\nOK — {comparison.compared} values agree within {args.tolerance:g}.")
    if label:
        print(f"Largest difference: {difference:.3e} at {label}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
