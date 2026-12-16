from __future__ import annotations

import json
from pathlib import Path

CONTEXTS = ("hepg2", "jurkat", "k562", "rpe1")
SOURCES = (
    "esm2",
    "string_space",
    "depmap_gene_effect",
    "ncbi_text",
    "perturbation_text",
    "hgnc_family",
    "string_network",
)


def package_root() -> Path:
    """Directory that contains both code and installed package data."""
    return Path(__file__).resolve().parent


def manifest() -> dict:
    return json.loads((package_root() / "configs" / "manifest.json").read_text())


def default_assets(data_dir: str | Path | None = None) -> tuple[Path, Path]:
    root = Path(data_dir) if data_dir else Path.cwd() / ".vcc_core"
    return root, package_root() / "assets"
