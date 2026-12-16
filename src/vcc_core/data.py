from __future__ import annotations

import ast
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests

from .config import CONTEXTS, manifest, package_root

DENSE_SOURCES = (
    "esm2",
    "string_space",
    "depmap_gene_effect",
    "perturbation_text",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(spec: dict, target: Path) -> Path:
    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=spec["repo"],
        repo_type="dataset",
        revision=spec["revision"],
        allow_patterns=spec["patterns"],
        local_dir=target,
        force_download=False,
    )
    return target


def download_responses(data_dir: str | Path) -> tuple[Path, Path]:
    """Download the public response table and both four-fold evaluation splits."""
    root = Path(data_dir).resolve()
    specs = manifest()["datasets"]
    responses = _download(specs["responses"], root / "responses")
    splits = _download(specs["splits"], root / "splits")
    return responses / "preprocessed", splits / "replogle_wdataset"


def download_source_metadata(data_dir: str | Path) -> Path:
    """Download small source metadata and offsets for rebuilding compact priors."""
    root = Path(data_dir).resolve()
    spec = dict(manifest()["datasets"]["sources"])
    spec["patterns"] = ["*/meta.json", "ncbi_text/offsets.npy"]
    _download(spec, root / "sources")
    return root / "sources"


def _parse_npy_header(prefix: bytes) -> tuple[np.dtype, tuple[int, ...], int]:
    if prefix[:6] != b"\x93NUMPY":
        raise ValueError("remote file is not a NumPy .npy file")
    major = prefix[6]
    if major == 1:
        length, start = int.from_bytes(prefix[8:10], "little"), 10
    else:
        length, start = int.from_bytes(prefix[8:12], "little"), 12
    header = ast.literal_eval(prefix[start : start + length].decode("latin1"))
    if header.get("fortran_order"):
        raise ValueError("Fortran-order source arrays are not supported")
    return np.dtype(header["descr"]), tuple(header["shape"]), start + length


def _range_bytes(session: requests.Session, url: str, first: int, last: int) -> bytes:
    error: Exception | None = None
    for attempt in range(10):
        try:
            response = session.get(url, headers={"Range": f"bytes={first}-{last}"}, timeout=120)
            response.raise_for_status()
            if response.status_code != 206 or len(response.content) != last - first + 1:
                raise RuntimeError(f"server ignored byte range {first}-{last}")
            return response.content
        except Exception as exc:  # noqa: BLE001
            error = exc
            session.close()
            time.sleep(min(2**attempt, 15))
    raise RuntimeError(f"failed to read byte range {first}-{last}") from error


def _resolved_download_url(session: requests.Session, huggingface_url: str) -> str:
    """Resolve one signed CDN URL so thousands of ranges use one rate-limit token."""
    response = session.head(huggingface_url, allow_redirects=False, timeout=60)
    response.raise_for_status()
    location = response.headers.get("location")
    if not location:
        raise RuntimeError(f"Hugging Face did not redirect the download for {huggingface_url}")
    return location


def prepare_ncbi_means(data_dir: str | Path, workers: int = 32) -> Path:
    """Read only NCBI rows for the perturbation genes and save their mean embeddings.

    The published NCBI file is about 41 GiB. This routine uses HTTP byte ranges and
    avoids downloading rows for genes outside the PIE perturbation vocabulary.
    """
    root = Path(data_dir).resolve()
    source_root = download_source_metadata(root)
    pre = root / "responses" / "preprocessed"
    if not (pre / "meta.json").exists():
        download_responses(root)
    needed = sorted(json.loads((pre / "meta.json").read_text())["pert_to_id"])
    out = source_root / "ncbi_text" / "selected_means.npz"
    if out.exists():
        return out

    ncbi = source_root / "ncbi_text"
    meta = json.loads((ncbi / "meta.json").read_text())
    offsets = np.load(ncbi / "offsets.npy")
    key_to_row = {key: i for i, key in enumerate(meta["keys"])}
    present = [key for key in needed if key in key_to_row]
    spec = manifest()["datasets"]["sources"]
    url = (
        f"https://huggingface.co/datasets/{spec['repo']}/resolve/"
        f"{spec['revision']}/ncbi_text/embeddings.npy"
    )
    url = _resolved_download_url(requests.Session(), url)

    dtype, shape, data_offset = _parse_npy_header(_range_bytes(requests.Session(), url, 0, 1023))
    if len(shape) != 2 or dtype.kind != "f":
        raise ValueError(f"unexpected NCBI embedding shape/dtype: {shape}, {dtype}")
    row_bytes = shape[1] * dtype.itemsize

    local = threading.local()

    def worker_session() -> requests.Session:
        if not hasattr(local, "session"):
            local.session = requests.Session()
        return local.session

    cache = ncbi / "gene_means_cache"
    cache.mkdir(exist_ok=True)

    def one(key: str) -> tuple[str, np.ndarray]:
        cached = cache / (hashlib.sha256(key.encode()).hexdigest() + ".npy")
        if cached.exists():
            return key, np.load(cached)
        i = key_to_row[key]
        first_row, last_row = int(offsets[i]), int(offsets[i + 1])
        first = data_offset + first_row * row_bytes
        last = data_offset + last_row * row_bytes - 1
        raw = _range_bytes(worker_session(), url, first, last)
        values = np.frombuffer(raw, dtype=dtype).reshape(last_row - first_row, shape[1])
        mean = values.astype(np.float32).mean(axis=0)
        temporary = cached.with_suffix(".tmp.npy")
        np.save(temporary, mean)
        os.replace(temporary, cached)
        return key, mean

    means: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, key) for key in present]
        for done, future in enumerate(as_completed(futures), 1):
            key, value = future.result()
            means[key] = value
            if done % 100 == 0 or done == len(futures):
                print(f"NCBI selected embeddings: {done}/{len(futures)}", flush=True)

    ordered = np.stack([means[key] for key in present])
    temporary = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(temporary, genes=np.asarray(present, dtype="U"), embeddings=ordered)
    os.replace(temporary, out)
    return out


def prepare_dense_rows(data_dir: str | Path, workers: int = 32) -> Path:
    """Extract only response-vocabulary rows from dense PIE embedding sources."""
    root = Path(data_dir).resolve()
    source_root = download_source_metadata(root)
    response_meta = root / "responses/preprocessed/meta.json"
    if not response_meta.exists():
        download_responses(root)
    needed = sorted(json.loads(response_meta.read_text())["pert_to_id"])
    spec = manifest()["datasets"]["sources"]
    local = threading.local()

    def worker_session() -> requests.Session:
        if not hasattr(local, "session"):
            local.session = requests.Session()
        return local.session

    for source_name in DENSE_SOURCES:
        folder = source_root / source_name
        output = folder / "selected_rows.npz"
        if output.exists():
            continue
        meta = json.loads((folder / "meta.json").read_text())
        row_of = {gene: index for index, gene in enumerate(meta["keys"])}
        present = [gene for gene in needed if gene in row_of]
        full_file = folder / "embeddings.npy"
        if full_file.exists():
            matrix = np.load(full_file, mmap_mode="r")
            values = np.asarray(matrix[[row_of[gene] for gene in present]], dtype=np.float32)
        else:
            url = (
                f"https://huggingface.co/datasets/{spec['repo']}/resolve/"
                f"{spec['revision']}/{source_name}/embeddings.npy"
            )
            url = _resolved_download_url(requests.Session(), url)
            dtype, shape, data_offset = _parse_npy_header(_range_bytes(requests.Session(), url, 0, 1023))
            if len(shape) != 2 or dtype.kind != "f":
                raise ValueError(f"unexpected {source_name} shape/dtype: {shape}, {dtype}")
            row_bytes = shape[1] * dtype.itemsize

            def one(gene: str) -> tuple[str, np.ndarray]:
                first = data_offset + row_of[gene] * row_bytes
                raw = _range_bytes(worker_session(), url, first, first + row_bytes - 1)
                return gene, np.frombuffer(raw, dtype=dtype).astype(np.float32)

            extracted: dict[str, np.ndarray] = {}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(one, gene) for gene in present]
                for done, future in enumerate(as_completed(futures), 1):
                    gene, value = future.result()
                    extracted[gene] = value
                    if done % 500 == 0 or done == len(futures):
                        print(f"{source_name} selected rows: {done}/{len(futures)}", flush=True)
            values = np.stack([extracted[gene] for gene in present])
        temporary = output.with_name(output.stem + ".tmp.npz")
        np.savez_compressed(temporary, genes=np.asarray(present, dtype="U"), embeddings=values)
        os.replace(temporary, output)
    return source_root


def build_compact_priors(data_dir: str | Path, output: str | Path | None = None) -> Path:
    """Extract the perturbation-gene embeddings used by the four transfer folds."""
    root = Path(data_dir).resolve()
    if not (root / "responses" / "preprocessed" / "meta.json").exists():
        download_responses(root)
    source_root = root / "sources"
    ncbi_means = prepare_ncbi_means(root)
    prepare_dense_rows(root)

    needed = sorted(json.loads((root / "responses" / "preprocessed" / "meta.json").read_text())["pert_to_id"])
    arrays: dict[str, np.ndarray] = {"genes": np.asarray(needed, dtype="U")}
    for name in DENSE_SOURCES:
        selected = np.load(source_root / name / "selected_rows.npz")
        selected_genes, selected_embeddings = selected["genes"], selected["embeddings"]
        row_of = {str(gene): index for index, gene in enumerate(selected_genes)}
        values = np.zeros((len(needed), selected_embeddings.shape[1]), dtype=np.float32)
        have = np.zeros(len(needed), dtype=bool)
        for i, gene in enumerate(needed):
            if gene in row_of:
                values[i] = selected_embeddings[row_of[gene]]
                have[i] = True
        arrays[name] = values
        arrays[f"{name}__have"] = have

    compressed = np.load(ncbi_means)
    compressed_genes, compressed_embeddings = compressed["genes"], compressed["embeddings"]
    ncbi_rows = {key: i for i, key in enumerate(compressed_genes)}
    ncbi_dim = compressed_embeddings.shape[1]
    values = np.zeros((len(needed), ncbi_dim), dtype=np.float32)
    have = np.zeros(len(needed), dtype=bool)
    for i, gene in enumerate(needed):
        if gene in ncbi_rows:
            values[i] = compressed_embeddings[ncbi_rows[gene]]
            have[i] = True
    arrays["ncbi_text"] = values
    arrays["ncbi_text__have"] = have

    target = Path(output) if output else package_root() / "assets" / "priors" / "embeddings.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, target)
    return target


def load_dense_priors(asset_dir: Path | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    asset = (asset_dir or package_root() / "assets") / "priors" / "embeddings.npz"
    if not asset.exists():
        raise FileNotFoundError(f"missing compact priors: {asset}")
    z = np.load(asset)
    genes = [str(g) for g in z["genes"]]
    return {
        name: (np.asarray(z[name], dtype=np.float32), np.asarray(z[f"{name}__have"], dtype=bool))
        for name in (*DENSE_SOURCES, "ncbi_text")
    }


class PIEResponses:
    """PIE response table, backed by the official files or a core snapshot.

    A release snapshot stores only the rows visited by the four transfer folds
    and the shared/specific analyses.  It keeps the full response-gene axis so
    every metric is recomputed from response vectors.  The accessors below make
    the compact and full layouts behave identically for the analysis modules.
    """

    def __init__(self, preprocessed: str | Path):
        self.path = Path(preprocessed)
        snapshot = self.path / "pie_core_stats.npz"
        self.compact = snapshot.exists()
        if self.compact:
            self._load_snapshot(snapshot)
            return
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.genes = list(self.meta["genes"])
        self.gene_index = {gene: i for i, gene in enumerate(self.genes)}
        self.context_to_id = self.meta["context_to_id"]
        self.pert_to_id = self.meta["pert_to_id"]
        self.id_to_pert = {value: key for key, value in self.pert_to_id.items()}
        self.ctx_ids = np.load(self.path / "ctx_ids.npy")
        self.pert_ids = np.load(self.path / "pert_ids.npy")
        self.delta = np.load(self.path / "delta_p.npy", mmap_mode="r")
        self.lfc = np.load(self.path / "lfc_true.npy", mmap_mode="r")
        self.fdr = np.load(self.path / "fdr.npy", mmap_mode="r")
        self.tested = np.load(self.path / "tested.npy", mmap_mode="r")
        self.ctrl = np.load(self.path / "ctrl_means.npy")
        self.lookup = np.full((len(CONTEXTS), len(self.pert_to_id)), -1, dtype=np.int64)
        self.lookup[self.ctx_ids, self.pert_ids] = np.arange(len(self.ctx_ids))
        self.delta_lookup = self.lookup

    def _load_snapshot(self, snapshot: Path) -> None:
        with np.load(snapshot, allow_pickle=False) as archive:
            self.meta = json.loads(str(archive["metadata_json"].item()))
            self.genes = list(self.meta["genes"])
            self.gene_index = {gene: i for i, gene in enumerate(self.genes)}
            self.context_to_id = self.meta["context_to_id"]
            self.pert_to_id = self.meta["pert_to_id"]
            self.id_to_pert = {value: key for key, value in self.pert_to_id.items()}
            self.ctrl = np.asarray(archive["ctrl"])
            self.delta = np.asarray(archive["delta"])
            self.lfc = np.asarray(archive["lfc"])
            self._fdr = np.asarray(archive["fdr"])
            self._tested = np.asarray(archive["tested"])
            self.significant = np.asarray(archive["significant"])

        width = len(self.pert_to_id)
        self.lookup = np.full((len(CONTEXTS), width), -1, dtype=np.int64)
        for position, key in enumerate(self.meta["primary_keys"]):
            self.lookup[int(key) // width, int(key) % width] = position
        self.delta_lookup = np.full((len(CONTEXTS), width), -1, dtype=np.int64)
        self.delta_lookup.flat[np.asarray(self.meta["delta_keys"], dtype=np.int64)] = np.arange(
            len(self.meta["delta_keys"],), dtype=np.int64
        )
        self._fdr_position = {int(key): position for position, key in enumerate(self.meta["fdr_keys"])}

    def row(self, context: str, perturbation: str) -> int:
        value = int(self.lookup[self.context_to_id[context], self.pert_to_id[perturbation]])
        if value < 0:
            raise KeyError((context, perturbation))
        return value

    def delta_row(self, context: str, perturbation: str) -> int:
        value = int(self.delta_lookup[self.context_to_id[context], self.pert_to_id[perturbation]])
        if value < 0:
            raise KeyError((context, perturbation))
        return value

    def has_delta(self, context: str, perturbation: str) -> bool:
        return (
            context in self.context_to_id
            and perturbation in self.pert_to_id
            and int(self.delta_lookup[self.context_to_id[context], self.pert_to_id[perturbation]]) >= 0
        )

    def delta_for_rows(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.delta[rows], dtype=np.float32)

    def significant_for_rows(self, rows: np.ndarray) -> np.ndarray:
        if self.compact:
            return np.asarray(self.significant[rows], dtype=bool)
        return (np.asarray(self.fdr[rows]) < 0.05) & np.asarray(self.tested[rows])

    def full_stats(self, context: str, perturbations: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return FDR and tested values for perturbations with full truth statistics."""
        rows = np.asarray([self.row(context, perturbation) for perturbation in perturbations], dtype=np.int64)
        if not self.compact:
            return np.asarray(self.fdr[rows]), np.asarray(self.tested[rows])
        width = len(self.pert_to_id)
        primary = self.meta["primary_keys"]
        positions = []
        for row in rows:
            key = int(primary[int(row)])
            position = self._fdr_position.get(key)
            if position is None:
                raise KeyError(f"snapshot lacks full truth statistics for {context}/{self.id_to_pert[key % width]}")
            positions.append(position)
        return np.asarray(self._fdr[positions]), np.asarray(self._tested[positions])

    def read_split(self, split_root: Path, target: str, setting: str) -> tuple[list[str], list[str]]:
        if self.compact:
            split = self.meta["splits"][setting][target]
            return split["train"], split["test"][f"replogle.{target}"]
        folder = split_root / setting / target
        train = json.loads((folder / "train.json").read_text())
        test = json.loads((folder / "test.json").read_text())[f"replogle.{target}"]
        return train, test
