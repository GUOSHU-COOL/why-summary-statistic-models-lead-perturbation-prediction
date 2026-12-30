"""Rebuild the committed runtime input: one bundle, split into GitHub-safe parts.

The bundle is the input of ``scripts/reproduce.py``. Rebuilding it needs the release
snapshot under ``dist/release/``, which is not committed; a clone only ever reads the
parts under ``runtime_input/``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src/vcc_core"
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
        readme_info = zipfile.ZipInfo("README.txt", date_time=(1980, 1, 1, 0, 0, 0))
        readme_info.create_system = 3
        readme_info.external_attr = 0o600 << 16
        readme_info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(
            readme_info,
            "VCC core runtime input. Includes the checksum-pinned PIE statistics snapshot, "
            "compact model priors, metric reference values, and method documents.\n",
        )
    temporary.replace(target)
    return _sha256(target)


def write_repository_parts(bundle: Path, bundle_sha256: str, target_dir: Path) -> None:
    """Split the bundle into ordinary GitHub-safe files with no Git LFS dependency."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for old in target_dir.glob("vcc_core_runtime_bundle.zip.part-*"):
        old.unlink()
    parts = []
    with bundle.open("rb") as source:
        index = 0
        while block := source.read(CHUNK_BYTES):
            name = f"vcc_core_runtime_bundle.zip.part-{index:02d}"
            path = target_dir / name
            path.write_bytes(block)
            parts.append({"name": name, "bytes": len(block), "sha256": _sha256(path)})
            index += 1
    manifest = {
        "format": "vcc-core-runtime-input-parts-v1",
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


def main() -> None:
    bundle = REPO / "dist/release/vcc_core_runtime_bundle.zip"
    digest = build_bundle(bundle)
    write_repository_parts(bundle, digest, REPO / "runtime_input")
    print(f"Bundle: {bundle} ({bundle.stat().st_size} bytes, sha256 {digest})")
    print(f"Parts and manifest: {REPO / 'runtime_input'}")


if __name__ == "__main__":
    main()
