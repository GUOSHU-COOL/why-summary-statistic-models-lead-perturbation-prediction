"""Small, explicit checks that make `vcc-core reproduce` fail loudly."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .config import package_root
from .transfer import DONOR_BY_TARGET


def _published() -> dict:
    return json.loads((package_root() / "configs/published_reference.json").read_text())


def transfer_checks(output_dir: Path) -> list[dict[str, object]]:
    """Experiment 2 (unseen perturbations): the transfer model against its published anchors."""
    transfer = json.loads((output_dir / "transfer/summary.json").read_text())
    reference = _published()["transfer"]
    checks: list[dict[str, object]] = []

    for target, expected in reference["spearman_lfc_by_target"].items():
        record = transfer["targets"][target]
        actual = record["metrics"]["spearman_lfc"]
        difference = abs(actual - expected)
        checks.append(
            {
                "name": f"{target}: Spearman LFC against published three-decimal anchor",
                "actual": actual,
                "reference": expected,
                "absolute_difference": difference,
                "tolerance": 0.005,
                "passed": difference <= 0.005,
            }
        )
        checks.append(
            {
                "name": f"{target}: nearest control-expression donor",
                "actual": record["donor"],
                "expected": DONOR_BY_TARGET[target],
                "passed": record["donor"] == DONOR_BY_TARGET[target],
            }
        )
        checks.append(
            {
                "name": f"{target}: exactly seven weights and one temperature",
                "actual": record["parameters"]["n_learned_scalars"],
                "expected": 8,
                "passed": record["parameters"]["n_learned_scalars"] == 8,
            }
        )

    return checks


def shared_specific_checks(output_dir: Path) -> list[dict[str, object]]:
    """Experiment 1 (seen perturbations): the other-three-line baseline against the published row."""
    published = _published()
    baseline = json.loads((output_dir / "shared_specific/baseline_other3_mean/summary.json").read_text())
    checks: list[dict[str, object]] = []
    # The one published shared/specific row this package recomputes end to end.
    # It is also the guard that the decomposition is still running on the
    # perturbation set the published figure is defined on: scoring the same
    # definition on the unseen-perturbation task gives a visibly different number.
    anchor = published["shared_specific"]["baseline_other3_mean"]
    baseline_mean = baseline["fold_mean"]
    actual_total = baseline_mean["total_pearson"]
    difference = abs(actual_total - anchor["total_pearson"])
    checks.append(
        {
            "name": "other-three-line baseline: total Pearson against the published shared/specific value",
            "setting": baseline.get("setting"),
            "actual": actual_total,
            "reference": anchor["total_pearson"],
            "absolute_difference": difference,
            "tolerance": 1e-5,
            "passed": difference <= 1e-5,
        }
    )
    counts = {fold["fold"]: fold["n_perturbations"] for fold in baseline["folds"]}
    checks.append(
        {
            "name": "shared/specific perturbation counts match the published four folds",
            "actual": counts,
            "expected": anchor["n_perturbations_by_target"],
            "passed": counts == anchor["n_perturbations_by_target"],
        }
    )

    # Structural invariants, not reproductions: both hold by construction for a
    # prediction that *is* the shared component, so they cannot catch a wrong
    # perturbation set or a wrong definition. They only catch a broken evaluator.
    for metric in ("common_pearson",):
        checks.append(
            {
                "name": f"evaluator invariant: other-three-line baseline {metric} is one",
                "actual": baseline_mean[metric],
                "expected": 1.0,
                "tolerance": 1e-6,
                "passed": math.isclose(baseline_mean[metric], 1.0, abs_tol=1e-6),
            }
        )
    checks.append(
        {
            "name": "evaluator invariant: other-three-line baseline has undefined specific partial correlation",
            "actual": baseline_mean["specific_partial_pearson"],
            "expected": None,
            "passed": baseline_mean["specific_partial_pearson"] is None,
        }
    )
    return checks


def _finish(output_dir: Path, name: str, scope: str, checks: list[dict[str, object]]) -> dict[str, object]:
    result = {
        "scope": scope,
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
    }
    (output_dir / name).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    failed = [check["name"] for check in checks if not check["passed"]]
    if failed:
        raise RuntimeError("reproduction verification failed: " + "; ".join(failed))
    return result


def verify_transfer(output_dir: str | Path) -> dict[str, object]:
    output_dir = Path(output_dir)
    return _finish(output_dir, "verification_transfer.json",
                   "published anchors for the transfer metrics", transfer_checks(output_dir))


def verify_shared_specific(output_dir: str | Path) -> dict[str, object]:
    output_dir = Path(output_dir)
    return _finish(output_dir, "verification_shared_specific.json",
                   "published anchor for the other-three-line shared/specific row plus evaluator invariants",
                   shared_specific_checks(output_dir))


def verify_run(output_dir: str | Path) -> dict[str, object]:
    output_dir = Path(output_dir)
    checks = transfer_checks(output_dir) + shared_specific_checks(output_dir)
    result = {
        "scope": (
            "published anchors for the transfer metrics and for the other-three-line shared/specific row, "
            "plus evaluator invariants; competitor predictions are not reconstructed"
        ),
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
    }
    (output_dir / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    failed = [check["name"] for check in checks if not check["passed"]]
    if failed:
        raise RuntimeError("reproduction verification failed: " + "; ".join(failed))
    return result
