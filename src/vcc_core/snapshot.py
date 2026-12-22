"""Build, download, install, and verify the compact PIE statistics snapshot."""

from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests

from .config import CONTEXTS, manifest
from .data import PIEResponses, sha256

STATS_FILENAME = "pie_core_stats.npz"
STATS_FORMAT = "vcc-core-pie-core-stats-v1"
# Only a fallback; configs/manifest.json holds the pinned URL and checksum.
DEFAULT_URL = (
    "https://github.com/GUOSHU-COOL/why-summary-statistic-models-lead-perturbation-prediction/releases/download/"
    "v0.1.0/pie_core_stats_v2.npz"
)


def _key(responses: PIEResponses, context: str, perturbation: str) -> int:
    return responses.context_to_id[context] * len(responses.pert_to_id) + responses.pert_to_id[perturbation]


def build_snapshot(source_data: str | Path, output: str | Path) -> Path:
    """Extract all rows read by the canonical four-fold analyses into one NPZ."""
    from .shared_specific import PUBLISHED_SETTING, TRANSFER_SETTING, shared_perturbations
    from .transfer import DONOR_BY_TARGET

    source = Path(source_data).resolve()
    responses = PIEResponses(source / "responses/preprocessed")
    split_root = source / "splits/replogle_wdataset"
    width = len(responses.pert_to_id)
    original: dict[int, int] = {}
    primary: set[int] = set()
    truth: set[int] = set()
    delta: set[int] = set()
    # Both evaluation settings are stored: the transfer model predicts on
    # unseen_ctx_pert, while the published shared/specific decomposition is
    # defined on unseen_ctx.  Shipping only one of them silently changes which
    # perturbations a downstream analysis scores.
    settings = (TRANSFER_SETTING, PUBLISHED_SETTING)
    splits: dict[str, dict[str, dict[str, list[str]]]] = {setting: {} for setting in settings}

    for target in CONTEXTS:
        donor = DONOR_BY_TARGET[target]
        for setting in settings:
            folder = split_root / setting / target
            splits[setting][target] = {
                "train": json.loads((folder / "train.json").read_text()),
                "test": json.loads((folder / "test.json").read_text()),
            }
        train = splits[TRANSFER_SETTING][target]["train"]
        test = splits[TRANSFER_SETTING][target]["test"][f"replogle.{target}"]
        donor_genes = sorted(set(train[f"replogle.{donor}"]))
        for context, genes in ((donor, donor_genes), (target, test)):
            for gene in genes:
                key = _key(responses, context, gene)
                original[key] = responses.row(context, gene)
                primary.add(key)
                delta.add(key)
                if context == target:
                    truth.add(key)

        for setting in settings:
            for perturbation in shared_perturbations(responses, split_root, target, setting):
                for context in CONTEXTS:
                    key = _key(responses, context, perturbation)
                    original[key] = responses.row(context, perturbation)
                    delta.add(key)

    primary_keys = sorted(primary)
    # Primary rows come first and use identical positions in delta and lfc.
    delta_keys = primary_keys + sorted(delta - primary)
    fdr_keys = sorted(truth)
    primary_rows = np.asarray([original[key] for key in primary_keys], dtype=np.int64)
    delta_rows = np.asarray([original[key] for key in delta_keys], dtype=np.int64)
    fdr_rows = np.asarray([original[key] for key in fdr_keys], dtype=np.int64)

    metadata = {
        "format": STATS_FORMAT,
        "genes": responses.genes,
        "context_to_id": responses.context_to_id,
        "pert_to_id": responses.pert_to_id,
        "primary_keys": primary_keys,
        "delta_keys": delta_keys,
        "fdr_keys": fdr_keys,
        "splits": splits,
        "source_revisions": {
            name: manifest()["datasets"][name]["revision"] for name in ("responses", "splits")
        },
        "precision": {"delta": "float32", "lfc": "float32", "fdr": "float32", "tested": "bool"},
        "scope": "all rows read by the canonical four-fold transfer and shared/specific analyses; full response-gene axis",
    }
    arrays = {
        "delta": np.asarray(responses.delta[delta_rows], dtype=np.float32),
        "lfc": np.asarray(responses.lfc[primary_rows], dtype=np.float32),
        "fdr": np.asarray(responses.fdr[fdr_rows], dtype=np.float32),
        "tested": np.asarray(responses.tested[fdr_rows], dtype=bool),
        "significant": (
            (np.asarray(responses.fdr[primary_rows]) < 0.05) & np.asarray(responses.tested[primary_rows])
        ),
        "ctrl": np.asarray(responses.ctrl, dtype=np.float64),
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True, separators=(",", ":"))),
    }

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    # Fixed ZIP timestamps make rebuilding the same source revision reproducible.
    with zipfile.ZipFile(
        temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True
    ) as archive:
        for name, values in arrays.items():
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            with archive.open(info, "w", force_zip64=True) as handle:
                np.lib.format.write_array(handle, np.asarray(values), allow_pickle=False)
    os.replace(temporary, output)
    return output


def install_snapshot(
    source: str | Path,
    data_dir: str | Path,
    *,
    expected_sha256: str | None = None,
) -> tuple[Path, str]:
    """Download or copy a snapshot atomically, then verify its SHA-256."""
    destination = Path(data_dir).resolve() / "responses/preprocessed" / STATS_FILENAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")

    if destination.exists() and expected_sha256 and sha256(destination) == expected_sha256:
        return destination, expected_sha256

    source_text = str(source)
    try:
        if urlparse(source_text).scheme in {"http", "https"}:
            with requests.get(source_text, stream=True, timeout=(30, 300)) as response:
                response.raise_for_status()
                with temporary.open("wb") as handle:
                    for block in response.iter_content(1024 * 1024):
                        if block:
                            handle.write(block)
        else:
            shutil.copyfile(Path(source).expanduser().resolve(), temporary)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    actual = sha256(temporary)
    if expected_sha256 and actual != expected_sha256:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"snapshot checksum mismatch: expected {expected_sha256}, got {actual}")
    os.replace(temporary, destination)
    return destination, actual


def default_snapshot() -> tuple[str, str | None]:
    release = manifest().get("snapshot", {})
    return release.get("url", DEFAULT_URL), release.get("sha256")
