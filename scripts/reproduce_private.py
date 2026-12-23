#!/usr/bin/env python3
"""Recompute the VCC core results from files committed beside this script.

The repository path is derived from this file, so the command works from the
repository root or any other working directory after a private GitHub clone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PARTS_DIR = REPO_ROOT / "private_runtime"
DEFAULT_WORK_DIR = REPO_ROOT / ".vcc_core_private"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_parts_manifest() -> dict:
    path = PARTS_DIR / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing the runtime-input manifest: {path}. Clone the whole repository rather than the scripts alone."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def assemble_bundle(work_dir: Path, release: dict) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    bundle = work_dir / release["bundle"]["name"]
    expected = release["bundle"]["sha256"]
    if bundle.exists() and sha256(bundle) == expected:
        print(f"Runtime bundle already present: {bundle}", flush=True)
        return bundle

    temporary = bundle.with_suffix(bundle.suffix + ".tmp")
    print(f"Reassembling {len(release['parts'])} committed parts ...", flush=True)
    with temporary.open("wb") as output:
        for item in release["parts"]:
            part = PARTS_DIR / item["name"]
            if not part.exists():
                temporary.unlink(missing_ok=True)
                raise FileNotFoundError(f"Missing part: {part}")
            if part.stat().st_size != item["bytes"] or sha256(part) != item["sha256"]:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"Checksum mismatch for part: {part}")
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, length=1024 * 1024)
    actual = sha256(temporary)
    if actual != expected:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for the bundle: expected {expected}, got {actual}")
    temporary.replace(bundle)
    print(f"Bundle checksum verified: {expected}", flush=True)
    return bundle


def extract_inputs(bundle: Path, work_dir: Path, expected_snapshot: dict) -> Path:
    runtime = work_dir / "runtime"
    snapshot = runtime / expected_snapshot["path"]
    if (
        snapshot.exists()
        and snapshot.stat().st_size == expected_snapshot["bytes"]
        and sha256(snapshot) == expected_snapshot["sha256"]
    ):
        print(f"Verified statistics snapshot already present: {snapshot}", flush=True)
        return runtime

    print("Unpacking the read-only inputs, compact priors and documentation ...", flush=True)
    runtime.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        for name in archive.namelist():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise RuntimeError(f"Unsafe archive path: {name}")
        archive.extractall(runtime)
    if (
        not snapshot.exists()
        or snapshot.stat().st_size != expected_snapshot["bytes"]
        or sha256(snapshot) != expected_snapshot["sha256"]
    ):
        raise RuntimeError("Checksum mismatch for the unpacked PIE statistics snapshot")
    return runtime


def check_release_assets(package: Path) -> dict[str, dict[str, object]]:
    from vcc_core.data import sha256 as digest

    expected: dict[str, str] = {}
    for line in (package / "assets/SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            checksum, relative = line.split(maxsplit=1)
            expected[relative.lstrip("*")] = checksum
    checked: dict[str, dict[str, object]] = {}
    for relative in (
        "configs/manifest.json",
        "assets/priors/embeddings.npz",
        "assets/hgnc/gene_groups.tsv",
        "assets/string/string_edges_perts_ge400.tsv",
    ):
        path = package / relative
        actual = digest(path)
        if actual != expected.get(relative):
            raise RuntimeError(f"Checksum mismatch for a bundled asset: {relative}")
        checked[relative] = {"sha256": actual, "bytes": path.stat().st_size}
    return checked


def reproduce(output_dir: Path, work_dir: Path, steps: int, prepare_only: bool, experiment: str) -> None:
    """experiment: shared_specific (1) | transfer (2) | report (combine both) | all."""
    release = read_parts_manifest()
    bundle = assemble_bundle(work_dir, release)
    runtime = extract_inputs(bundle, work_dir, release["snapshot"])
    if prepare_only:
        print(f"Inputs ready: {runtime}", flush=True)
        return

    source = REPO_ROOT / "src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    os.environ.setdefault("MPLCONFIGDIR", str(work_dir / "matplotlib"))

    from vcc_core.config import manifest, package_root
    from vcc_core.data import sha256 as digest
    from vcc_core.reporting import write_report
    from vcc_core.shared_specific import TRANSFER_SETTING, evaluate_baseline, evaluate_model
    from vcc_core.transfer import run_transfer
    from vcc_core.verification import verify_run, verify_shared_specific, verify_transfer

    package = package_root()
    checked_files = check_release_assets(package)
    data_dir = runtime / "data"
    snapshot = runtime / release["snapshot"]["path"]
    output_dir.mkdir(parents=True, exist_ok=True)
    do_1 = experiment in ("shared_specific", "all")
    do_2 = experiment in ("transfer", "all")

    if do_1:
        print("Experiment 1 (unseen cell line, seen perturbations): shared/specific decomposition, other-three-line mean baseline ...", flush=True)
        evaluate_baseline(data_dir, output_dir / "shared_specific")
        if experiment == "shared_specific":
            verify_shared_specific(output_dir)
    if do_2:
        print("Experiment 2 (unseen cell line, unseen perturbations): fitting the eight-parameter model on donor responses for four folds and computing the 13 metrics ...", flush=True)
        run_transfer(data_dir, output_dir, steps=steps)
        evaluate_baseline(data_dir, output_dir / "shared_specific", setting=TRANSFER_SETTING)
        evaluate_model(
            data_dir,
            output_dir / "transfer",
            output_dir / "shared_specific",
            model="eight_parameter_transfer",
        )
        if experiment == "transfer":
            verify_transfer(output_dir)

    manifest_payload = {
        "datasets": manifest()["datasets"],
        "data_dir": str(data_dir.resolve()),
        "files": checked_files,
        "downloaded_files": {
            str(snapshot.relative_to(data_dir)): {"sha256": digest(snapshot), "bytes": snapshot.stat().st_size}
        },
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    if experiment in ("shared_specific", "transfer"):
        print(f"Done: every automatic check of experiment {'1' if do_1 else '2'} passed (verification_{experiment}.json).", flush=True)
        print("Once both experiments have run, use --experiment report to combine the checks and write the report.", flush=True)
        return
    print("Running the automatic checks and writing the report ...", flush=True)
    verified = verify_run(output_dir)
    write_report(output_dir)
    print(f"Done: all {len(verified['checks'])} automatic checks passed.", flush=True)
    print(f"Report: {output_dir / 'report.html'}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument(
        "--experiment",
        choices=("shared_specific", "transfer", "report", "all"),
        default="all",
        help="shared_specific = experiment 1 (seen perturbations); transfer = experiment 2 (unseen perturbations); "
        "report = combine both existing results into the verification and report; all = run 1, 2 and report.",
    )
    parser.add_argument("--prepare-only", action="store_true", help="Only verify and restore the committed inputs.")
    args = parser.parse_args(argv)
    reproduce(args.output_dir.resolve(), args.work_dir.resolve(), args.steps, args.prepare_only, args.experiment)


if __name__ == "__main__":
    main()
