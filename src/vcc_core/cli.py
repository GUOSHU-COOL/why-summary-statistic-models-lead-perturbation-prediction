from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import CONTEXTS
from .data import build_compact_priors, download_responses, sha256
from .reporting import write_report
from .shared_specific import PUBLISHED_SETTING, TRANSFER_SETTING, evaluate_baseline, evaluate_model
from .snapshot import STATS_FILENAME, build_snapshot, default_snapshot, install_snapshot
from .transfer import run_transfer
from .verification import verify_run


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vcc-core", description="Reproduce shared/specific evaluation and eight-parameter response transfer."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="Download the compact PIE response snapshot.")
    download.add_argument("--data-dir", type=Path, default=Path(".vcc_core/data"))
    download.add_argument("--snapshot", default=None, help="Snapshot URL or local path (defaults to the pinned release).")
    download.add_argument("--snapshot-sha256", default=None)
    download.add_argument("--full-pie", action="store_true", help="Download the full PIE preprocessed tables instead.")

    snapshot = commands.add_parser("build-snapshot", help="Build the compact statistics snapshot from full PIE files.")
    snapshot.add_argument("--source-data-dir", type=Path, required=True)
    snapshot.add_argument("--output", type=Path, required=True)

    priors = commands.add_parser("build-priors", help="Rebuild compact embedding priors from pinned PIE sources.")
    priors.add_argument("--data-dir", type=Path, default=Path(".vcc_core/data"))
    priors.add_argument("--output", type=Path, default=None)

    transfer = commands.add_parser("transfer", help="Fit and evaluate the eight-parameter transfer model.")
    transfer.add_argument("--data-dir", type=Path, default=Path(".vcc_core/data"))
    transfer.add_argument("--output-dir", type=Path, default=Path("results"))
    transfer.add_argument("--targets", nargs="+", choices=CONTEXTS, default=list(CONTEXTS))
    transfer.add_argument("--steps", type=int, default=400)

    shared = commands.add_parser("shared-specific", help="Evaluate shared and specific responses.")
    shared.add_argument("--data-dir", type=Path, default=Path(".vcc_core/data"))
    shared.add_argument("--output-dir", type=Path, default=Path("results/shared_specific"))
    shared.add_argument("--predictions", type=Path, default=None, help="Directory containing <target>.npz prediction files.")
    shared.add_argument("--model", default=None, help="Model name to score and use for the output directory.")
    shared.add_argument(
        "--setting",
        default=None,
        choices=[PUBLISHED_SETTING, TRANSFER_SETTING],
        help=(
            f"Perturbation set. Defaults to {PUBLISHED_SETTING} for the baseline, which reproduces the "
            f"published figure, and to {TRANSFER_SETTING} for predictions, which is where this package's "
            "transfer model predicts."
        ),
    )

    reproduce = commands.add_parser("reproduce", help="Download data, run both analyses, and write the report.")
    reproduce.add_argument("--data-dir", type=Path, default=Path(".vcc_core/data"))
    reproduce.add_argument("--output-dir", type=Path, default=Path("results"))
    reproduce.add_argument("--steps", type=int, default=400)
    reproduce.add_argument("--snapshot", default=None, help="Snapshot URL or local path (defaults to the pinned release).")
    reproduce.add_argument("--snapshot-sha256", default=None)
    reproduce.add_argument("--full-pie", action="store_true", help="Use the full official PIE tables instead of the snapshot.")
    return parser


def _download(
    data_dir: Path,
    *,
    snapshot: str | None = None,
    full_pie: bool = False,
    snapshot_sha256: str | None = None,
) -> None:
    if full_pie:
        responses, splits = download_responses(data_dir)
        print(f"Pinned full PIE data ready: {responses.parent} and {splits.parent}", flush=True)
        return
    source, pinned_sha = default_snapshot()
    if snapshot is not None:
        source, pinned_sha = snapshot, snapshot_sha256
    elif snapshot_sha256 is not None:
        pinned_sha = snapshot_sha256
    try:
        destination, digest = install_snapshot(source, data_dir, expected_sha256=pinned_sha)
    except Exception as error:
        # A public source checkout must remain runnable while its optional
        # release asset is being prepared. Integrity mismatches still fail hard.
        from requests import RequestException

        if snapshot is None and isinstance(error, RequestException):
            print(f"Snapshot unavailable ({error}); falling back to pinned full PIE files.", flush=True)
            responses, splits = download_responses(data_dir)
            print(f"Pinned full PIE data ready: {responses.parent} and {splits.parent}", flush=True)
            return
        raise
    print(f"PIE response snapshot ready: {destination} (sha256 {digest})", flush=True)


def _run_manifest(data_dir: Path, output_dir: Path) -> None:
    from .config import manifest, package_root

    expected_hashes = {}
    checksums = package_root() / "assets/SHA256SUMS"
    for line in checksums.read_text().splitlines():
        if line.strip():
            digest, relative = line.split(maxsplit=1)
            expected_hashes[relative.lstrip("*")] = digest
    files = {}
    for relative in ("configs/manifest.json", "assets/priors/embeddings.npz", "assets/hgnc/gene_groups.tsv", "assets/string/string_edges_perts_ge400.tsv"):
        path = package_root() / relative
        actual = sha256(path)
        expected = expected_hashes.get(relative)
        if expected is None or actual != expected:
            raise RuntimeError(f"release asset checksum failed for {relative}: expected {expected}, got {actual}")
        files[relative] = {"sha256": actual, "bytes": path.stat().st_size}
    downloaded = {}
    for relative in ("responses/preprocessed", "splits/replogle_wdataset/unseen_ctx_pert", "splits/replogle_wdataset/unseen_ctx"):
        root = data_dir / relative
        if root.exists():
            for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file() and candidate.suffix in {".npy", ".json"}):
                downloaded[str(path.relative_to(data_dir))] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    compact = data_dir / "responses/preprocessed" / STATS_FILENAME
    if compact.exists():
        downloaded[str(compact.relative_to(data_dir))] = {"sha256": sha256(compact), "bytes": compact.stat().st_size}
    payload = {"datasets": manifest()["datasets"], "data_dir": str(data_dir.resolve()), "files": files, "downloaded_files": downloaded}
    (output_dir / "run_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "download":
        _download(
            args.data_dir,
            snapshot=args.snapshot,
            full_pie=args.full_pie,
            snapshot_sha256=args.snapshot_sha256,
        )
    elif args.command == "build-snapshot":
        output = build_snapshot(args.source_data_dir, args.output)
        print(f"Snapshot built: {output} ({output.stat().st_size} bytes, sha256 {sha256(output)})", flush=True)
    elif args.command == "build-priors":
        print(build_compact_priors(args.data_dir, args.output), flush=True)
    elif args.command == "transfer":
        summary = run_transfer(args.data_dir, args.output_dir, args.targets, steps=args.steps)
        print(json.dumps(summary["mean_metrics"], indent=2), flush=True)
    elif args.command == "shared-specific":
        if args.predictions:
            summary = evaluate_model(
                args.data_dir,
                args.predictions,
                args.output_dir,
                model=args.model,
                setting=args.setting or TRANSFER_SETTING,
            )
        else:
            summary = evaluate_baseline(args.data_dir, args.output_dir, setting=args.setting or PUBLISHED_SETTING)
        print(json.dumps(summary["fold_mean"], indent=2), flush=True)
    else:
        _download(
            args.data_dir,
            snapshot=args.snapshot,
            full_pie=args.full_pie,
            snapshot_sha256=args.snapshot_sha256,
        )
        run_transfer(args.data_dir, args.output_dir, steps=args.steps)
        # Published perturbation set: this is the run with a reference value to hit.
        evaluate_baseline(args.data_dir, args.output_dir / "shared_specific")
        # Transfer perturbation set: the only one where the model has predictions,
        # scored with its own baseline so the two rows are comparable.
        evaluate_baseline(args.data_dir, args.output_dir / "shared_specific", setting=TRANSFER_SETTING)
        evaluate_model(
            args.data_dir,
            args.output_dir / "transfer",
            args.output_dir / "shared_specific",
            model="eight_parameter_transfer",
        )
        _run_manifest(args.data_dir, args.output_dir)
        verified = verify_run(args.output_dir)
        write_report(args.output_dir)
        print(f"Finished ({len(verified['checks'])} checks passed). Open {args.output_dir / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
