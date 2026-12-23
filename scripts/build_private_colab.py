"""Build the private Colab notebook and its single Drive data bundle."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src/vcc_core"
MODULES = (
    "__init__.py",
    "config.py",
    "data.py",
    "metrics.py",
    "shared_specific.py",
    "transfer.py",
    "verification.py",
    "reporting.py",
)
CHUNK_BYTES = 95_500_000
# The snapshot the bundle ships. Its size and checksum are read from the file so
# that rebuilding after a snapshot change cannot leave a stale value behind.
RELEASE_SNAPSHOT = REPO / "dist/release/pie_core_stats_v2.npz"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _add_file(archive: zipfile.ZipFile, source: Path, name: str) -> None:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o600 << 16
    info.compress_type = zipfile.ZIP_STORED if source.suffix == ".npz" else zipfile.ZIP_DEFLATED
    with source.open("rb") as input_file, archive.open(info, "w", force_zip64=True) as output_file:
        shutil.copyfileobj(input_file, output_file, length=1024 * 1024)


def build_bundle(target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    files = {
        RELEASE_SNAPSHOT: "data/responses/preprocessed/pie_core_stats.npz",
        PACKAGE / "assets/SHA256SUMS": "src/vcc_core/assets/SHA256SUMS",
        PACKAGE / "assets/priors/embeddings.npz": "src/vcc_core/assets/priors/embeddings.npz",
        PACKAGE / "assets/priors/PROVENANCE.md": "src/vcc_core/assets/priors/PROVENANCE.md",
        PACKAGE / "assets/hgnc/gene_groups.tsv": "src/vcc_core/assets/hgnc/gene_groups.tsv",
        PACKAGE / "assets/string/string_edges_perts_ge400.tsv": "src/vcc_core/assets/string/string_edges_perts_ge400.tsv",
        PACKAGE / "configs/manifest.json": "src/vcc_core/configs/manifest.json",
        PACKAGE / "configs/published_reference.json": "src/vcc_core/configs/published_reference.json",
        REPO / "docs/METHOD.md": "docs/METHOD.md",
        REPO / "docs/METRICS.md": "docs/METRICS.md",
        REPO / "docs/PREDICTIONS.md": "docs/PREDICTIONS.md",
        REPO / "THIRD_PARTY_NOTICES.md": "THIRD_PARTY_NOTICES.md",
    }
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
        for source, name in files.items():
            if not source.exists():
                raise FileNotFoundError(source)
            _add_file(archive, source, name)
        readme_info = zipfile.ZipInfo("README_PRIVATE.txt", date_time=(1980, 1, 1, 0, 0, 0))
        readme_info.create_system = 3
        readme_info.external_attr = 0o600 << 16
        readme_info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(
            readme_info,
            "VCC core private Colab runtime. Includes the checksum-pinned PIE statistics snapshot, "
            "compact model priors, metric reference values, and method documents.\n",
        )
    temporary.replace(target)
    return _sha256(target)


def write_repository_parts(bundle: Path, bundle_sha256: str, target_dir: Path) -> None:
    """Split the bundle into ordinary GitHub-safe files with no Git LFS dependency."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for old in target_dir.glob("vcc_core_private_bundle.zip.part-*"):
        old.unlink()
    parts = []
    with bundle.open("rb") as source:
        index = 0
        while block := source.read(CHUNK_BYTES):
            name = f"vcc_core_private_bundle.zip.part-{index:02d}"
            path = target_dir / name
            path.write_bytes(block)
            parts.append({"name": name, "bytes": len(block), "sha256": _sha256(path)})
            index += 1
    manifest = {
        "format": "vcc-core-private-runtime-parts-v1",
        "bundle": {"name": bundle.name, "bytes": bundle.stat().st_size, "sha256": bundle_sha256},
        "chunk_bytes": CHUNK_BYTES,
        "parts": parts,
        "snapshot": {
            "path": "data/responses/preprocessed/pie_core_stats.npz",
            "bytes": RELEASE_SNAPSHOT.stat().st_size,
            "sha256": _sha256(RELEASE_SNAPSHOT),
        },
        "github_note": "Each part is below GitHub's 100 MiB ordinary-file limit; Git LFS is not required.",
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _cell(kind: str, text: str) -> dict:
    cell = {
        "cell_type": kind,
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build_notebook(bundle_sha256: str, target: Path) -> None:
    embedded = {}
    for filename in MODULES:
        source = (PACKAGE / filename).read_text(encoding="utf-8")
        if "'''" in source:
            raise ValueError(f"cannot embed triple-single-quoted source: {filename}")
        embedded[filename] = source

    source_cell = "# The whole implementation is embedded in this notebook; the first run writes it back out as importable modules.\n"
    source_cell += "from pathlib import Path\n\n"
    source_cell += 'SOURCE_DIR = RUNTIME_ROOT / "src" / "vcc_core"\n'
    source_cell += "SOURCE_DIR.mkdir(parents=True, exist_ok=True)\n"
    source_cell += "EMBEDDED_SOURCES = {\n"
    for filename, source in embedded.items():
        source_cell += f"    {filename!r}: r'''{source}''',\n"
    source_cell += "}\n\n"
    source_cell += "for filename, source in EMBEDDED_SOURCES.items():\n"
    source_cell += '    (SOURCE_DIR / filename).write_text(source, encoding="utf-8")\n'
    source_cell += 'print(f"Wrote {len(EMBEDDED_SOURCES)} implementation modules to {SOURCE_DIR}")\n'

    cells = [
        _cell(
            "markdown",
            """# The paper's core results, reproduced in a self-contained Colab

This notebook reaches neither GitHub nor Hugging Face. The eight-parameter transfer, the 13
metrics, the shared/specific evaluation, the checks and the report are all embedded in the
notebook itself.

A reader needs read access to one Google Drive folder holding both this notebook and
`vcc_core_private_bundle.zip`. By default the runtime input is read from
`MyDrive/VCC/vcc_core_private_bundle.zip`. If it is not found on the first run, the cell
below offers a one-off upload button and can keep a copy on Drive for next time.

An ordinary CPU runtime is enough; the full computation takes a few minutes. The tables,
the figure and the HTML report are displayed at the end, and every file is written to
`/content/vcc_core_private/results` in this session.
""",
        ),
        _cell(
            "code",
            """# Drive mode; you can instead run the cells below and upload a local bundle.
import os
import shutil
import sys
from pathlib import Path

try:
    from google.colab import drive, files
    IN_COLAB = True
except ImportError:
    drive = files = None
    IN_COLAB = False

RUNTIME_ROOT = Path(os.environ.get("VCC_CORE_RUNTIME", "/content/vcc_core_private"))
DRIVE_FOLDER = Path("/content/drive/MyDrive/VCC")
DRIVE_BUNDLE = DRIVE_FOLDER / "vcc_core_private_bundle.zip"
LOCAL_BUNDLE = Path("/content/vcc_core_private_bundle.zip")
REPO_BUNDLE = Path.cwd() / "dist/private/vcc_core_private_bundle.zip"
RESULT_ROOT = Path(os.environ.get("VCC_CORE_RESULTS", str(RUNTIME_ROOT / "results")))

if IN_COLAB:
    drive.mount("/content/drive", force_remount=False)
print("Colab:", IN_COLAB, "| runtime:", RUNTIME_ROOT)
""",
        ),
        _cell(
            "code",
            f"""# Resolve and install the runtime bundle. It holds input data and documentation only, never this run's answers.
import hashlib
import os
from pathlib import Path
from zipfile import ZipFile

EXPECTED_BUNDLE_SHA256 = {bundle_sha256!r}
candidates = []
if os.environ.get("VCC_CORE_PRIVATE_BUNDLE"):
    candidates.append(Path(os.environ["VCC_CORE_PRIVATE_BUNDLE"]))
candidates.extend([DRIVE_BUNDLE, LOCAL_BUNDLE, REPO_BUNDLE])
bundle = next((path for path in candidates if path.exists()), None)

if bundle is None and IN_COLAB:
    print("No bundle found on Drive. Choose a local vcc_core_private_bundle.zip; one upload is enough.")
    uploaded = files.upload()
    if not uploaded:
        raise RuntimeError("No runtime bundle was received")
    uploaded_name = next(iter(uploaded))
    bundle = Path("/content") / uploaded_name
    if DRIVE_FOLDER.exists() and not DRIVE_BUNDLE.exists():
        shutil.copy2(bundle, DRIVE_BUNDLE)
        print("Also saved to Drive:", DRIVE_BUNDLE)

if bundle is None or not bundle.exists():
    raise FileNotFoundError("Set VCC_CORE_PRIVATE_BUNDLE, or put vcc_core_private_bundle.zip in the VCC folder of your Drive")

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

actual = sha256_file(bundle)
if actual != EXPECTED_BUNDLE_SHA256:
    raise RuntimeError(f"Bundle checksum mismatch: expected {{EXPECTED_BUNDLE_SHA256}}, got {{actual}}")
print("Bundle:", bundle)
print("SHA-256:", actual)
RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
with ZipFile(bundle) as archive:
    for name in archive.namelist():
        if name.startswith("/") or ".." in Path(name).parts:
            raise RuntimeError(f"Unsafe archive path: {{name}}")
    archive.extractall(RUNTIME_ROOT)
print("Inputs unpacked to:", RUNTIME_ROOT)
""",
        ),
        _cell("code", source_cell),
        _cell(
            "code",
            """# Refit, compute the metrics, run the checks and write the report from the embedded inputs; nothing is downloaded.
import hashlib
import json
from pathlib import Path

SRC = str(RUNTIME_ROOT / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from vcc_core.config import manifest, package_root
from vcc_core.data import sha256
from vcc_core.reporting import write_report
from vcc_core.shared_specific import evaluate_baseline, evaluate_model
from vcc_core.transfer import run_transfer
from vcc_core.verification import verify_run

data_dir = RUNTIME_ROOT / "data"
snapshot = data_dir / "responses" / "preprocessed" / "pie_core_stats.npz"
if not snapshot.exists():
    raise FileNotFoundError(snapshot)

package = package_root()
expected = {}
for line in (package / "assets/SHA256SUMS").read_text().splitlines():
    digest, relative = line.split(maxsplit=1)
    expected[relative.lstrip("*")] = digest
checked_files = {}
for relative in (
    "configs/manifest.json",
    "assets/priors/embeddings.npz",
    "assets/hgnc/gene_groups.tsv",
    "assets/string/string_edges_perts_ge400.tsv",
):
    path = package / relative
    digest = sha256(path)
    if digest != expected.get(relative):
        raise RuntimeError(f"Checksum mismatch for a bundled asset: {relative}")
    checked_files[relative] = {"sha256": digest, "bytes": path.stat().st_size}

RESULT_ROOT.mkdir(parents=True, exist_ok=True)
print("Step 1: refitting the eight-parameter model on donor responses for four folds and computing the 13 metrics ...", flush=True)
run_transfer(data_dir, RESULT_ROOT, steps=400)
print("Step 2: computing the shared/specific decomposition and the other-three-line mean baseline ...", flush=True)
evaluate_baseline(data_dir, RESULT_ROOT / "shared_specific")
evaluate_model(
    data_dir,
    RESULT_ROOT / "transfer",
    RESULT_ROOT / "shared_specific",
    model="eight_parameter_transfer",
)

snapshot_manifest = {
    str(snapshot.relative_to(data_dir)): {"sha256": sha256(snapshot), "bytes": snapshot.stat().st_size}
}
manifest_payload = {
    "datasets": manifest()["datasets"],
    "data_dir": str(data_dir.resolve()),
    "files": checked_files,
    "downloaded_files": snapshot_manifest,
}
(RESULT_ROOT / "run_manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\\n")
verified = verify_run(RESULT_ROOT)
write_report(RESULT_ROOT)
print(f"Done: all {len(verified['checks'])} automatic checks passed. Results in {RESULT_ROOT}")
""",
        ),
        _cell(
            "code",
            """# Show the eight parameters, the shared/specific results and the weight figure.
import pandas as pd
from IPython.display import Image, Markdown, display

weights = pd.read_csv(RESULT_ROOT / "learned_parameters.csv")
display(weights)
report = (RESULT_ROOT / "report.md").read_text(encoding="utf-8")
display(Markdown(report))
display(Image(filename=str(RESULT_ROOT / "learned_weights.png")))
print("Full HTML:", RESULT_ROOT / "report.html")
""",
        ),
        _cell(
            "markdown",
            """## Sharing this notebook

1. Put `vcc_core_private_bundle.zip` in one Drive folder, `My Drive/VCC/`. A reader needs
   read access to that folder; write access only if they are to save new results back to it.
2. Keep this notebook in the same folder and share it from Colab. Sharing the notebook does
   not share the bundle: the data and the notebook each have to sit where the reader has
   access.
3. Every run restores the inputs from the bundle and refits from scratch. Nothing depends on
   GitHub, on a public release, or on a cached previous run.

For a different location, set the `VCC_CORE_PRIVATE_BUNDLE` environment variable, or change
`DRIVE_BUNDLE` in the first configuration cell.
""",
        ),
    ]
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "vcc_core": {"bundle_sha256": bundle_sha256, "visibility": "private"},
        },
        "cells": cells,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    bundle = REPO / "dist/private/vcc_core_private_bundle.zip"
    notebook = REPO / "notebooks/VCC_Core_Private_Colab.ipynb"
    digest = build_bundle(bundle)
    write_repository_parts(bundle, digest, REPO / "private_runtime")
    build_notebook(digest, notebook)
    print(f"Bundle: {bundle} ({bundle.stat().st_size} bytes, sha256 {digest})")
    print(f"Notebook: {notebook} ({notebook.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
