"""Train the five-source TabICL adapter on one held-out cell line and write predictions.

For held-out fold F the model is fitted on the other three cell lines only
(`unseen_ctx/<F>/train.json`) and predicts every query row of the three PIE settings.
Features per (cell line, perturbation) row:
    5 knowledge sources, each standardised and reduced to 128 PCs on training
    perturbations  +  basal-expression PCA of the training cell lines
    +  one missing-source flag per source.
TabICL is a frozen foundation model: `fit` only stores the support set. One regressor is
run per output principal component, for three response views (lfc, delta, -log10 p).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import SEED
from .bh import bh_fdr_rows


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_responses(responses: Path) -> dict:
    meta = json.loads((responses / "meta.json").read_text())
    ci, pi = np.load(responses / "ctx_ids.npy"), np.load(responses / "pert_ids.npy")
    ctx_name = {v: k for k, v in meta["context_to_id"].items()}
    pert_name = {v: k for k, v in meta["pert_to_id"].items()}
    return {
        "meta": meta, "ci": ci, "pi": pi, "pert_name": pert_name,
        "contexts": np.array([ctx_name[int(i)] for i in ci]),
        "perts": np.array([pert_name[int(i)] for i in pi]),
        "lfc": np.load(responses / "lfc_true.npy", mmap_mode="r"),
        "delta": np.load(responses / "delta_p.npy", mmap_mode="r"),
        "fdr": np.load(responses / "fdr.npy", mmap_mode="r"),
        "tested": np.load(responses / "tested.npy", mmap_mode="r"),
        "control": np.load(responses / "ctrl_means.npy"),
    }


def load_source(sources: Path, name: str, pert_name: dict, n_perts: int):
    """One (n_perts, dim) matrix per knowledge source plus a 1/0 'missing' vector.

    `token` layout sources (ncbi_text) store variable-length token matrices; they are
    mean-pooled over tokens. Perturbations absent from a source get zeros and flag 1.
    """
    sm = json.loads((sources / name / "meta.json").read_text())
    lookup = {g: i for i, g in enumerate(sm["keys"])}
    data = np.load(sources / name / "embeddings.npy", mmap_mode="r")
    offsets = np.load(sources / name / "offsets.npy") if sm["layout"] == "token" else None
    emb = np.zeros((n_perts, data.shape[1]), dtype=np.float32)
    missing = np.zeros(n_perts, dtype=np.float32)
    for i, pert in pert_name.items():
        j = lookup.get(pert)
        if j is None:
            missing[i] = 1
        elif offsets is not None:
            emb[i] = np.asarray(data[offsets[j]:offsets[j + 1]], dtype=np.float32).mean(axis=0)
        else:
            emb[i] = np.asarray(data[j], dtype=np.float32)
    return emb, missing


def rows_from_split(path: Path, contexts, perts) -> np.ndarray:
    split = json.loads(path.read_text())
    sets = {k: set(v) for k, v in split.items()}
    return np.array([i for i, (c, p) in enumerate(zip(contexts, perts))
                     if p in sets.get("replogle." + c, set())], dtype=np.int64)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/tabicl/five_source.json"))
    ap.add_argument("--responses", type=Path, required=True, help="PIE preprocessed/ directory")
    ap.add_argument("--splits", type=Path, required=True, help="PIE_splits/replogle_wdataset directory")
    ap.add_argument("--sources", type=Path, required=True, help="PIE_sources directory")
    ap.add_argument("--raw-pvalues", type=Path, required=True, help="raw_pvalues_pie_20c9fae.npy (build with scripts/tabicl/build_raw_pvalues.py)")
    ap.add_argument("--checkpoint", type=Path, required=True, help="tabicl-regressor-v2-20260212.ckpt")
    ap.add_argument("--out", type=Path, required=True, help="output root; one sub-directory per fold")
    ap.add_argument("--folds", nargs="+", help="override the folds in the config")
    ap.add_argument("--components", type=int, help="override output_components (smoke tests only)")
    ap.add_argument("--estimators", type=int, help="override n_estimators (smoke tests only)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)

    import torch
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from tabicl import TabICLRegressor

    cfg = json.loads(args.config.read_text())
    folds = args.folds or cfg["folds"]
    n_comp = args.components or cfg["output_components"]
    n_est = args.estimators or cfg["n_estimators"]
    sources = cfg["sources"]
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if sha256(args.checkpoint) != cfg["foundation_checkpoint_sha256"]:
        raise SystemExit("checkpoint sha256 does not match configs/tabicl/five_source.json")

    d = load_responses(args.responses)
    meta, ci, pi, contexts, perts = d["meta"], d["ci"], d["pi"], d["contexts"], d["perts"]
    raw_p = np.load(args.raw_pvalues, mmap_mode="r")
    emb, miss = {}, {}
    for name in sources:
        emb[name], miss[name] = load_source(args.sources, name, d["pert_name"], meta["num_perts"])
        print("source", name, "dim", emb[name].shape[1], "missing perts", int(miss[name].sum()), flush=True)

    for fold in folds:
        root = args.out / f"{cfg['name']}_{fold}"
        root.mkdir(parents=True, exist_ok=True)
        if (root / "config.json").exists():
            print("SKIP_COMPLETED", fold, flush=True)
            continue
        t0 = time.time()
        train_path = args.splits / "unseen_ctx" / fold / "train.json"
        train = rows_from_split(train_path, contexts, perts)
        setting_rows = {s: rows_from_split(args.splits / s / fold / "test.json", contexts, perts)
                        for s in cfg["settings"]}
        query = np.unique(np.concatenate(list(setting_rows.values())))
        assert not set(train) & set(query), "train and query rows overlap"
        assert fold not in set(contexts[train]), "held-out cell line leaked into training"

        # ---- features: every scaler / PCA is fitted on training rows only -------------
        train_perts = np.unique(pi[train])
        blocks, flags = [], []
        for name in sources:
            present = train_perts[miss[name][train_perts] == 0]
            sx = StandardScaler().fit(emb[name][present])
            px = PCA(n_components=min(cfg["source_pca_components"], len(present) - 1),
                     svd_solver="randomized", random_state=SEED).fit(sx.transform(emb[name][present]))
            z = px.transform(sx.transform(emb[name])).astype(np.float32)
            z[miss[name] == 1] = 0
            blocks.append(z[pi])
            flags.append(miss[name][pi, None])
        train_ctx = np.unique(ci[train])
        sc = StandardScaler().fit(d["control"][train_ctx])
        pc = PCA(n_components=len(train_ctx) - 1, svd_solver="full").fit(sc.transform(d["control"][train_ctx]))
        xc = pc.transform(sc.transform(d["control"]))
        x = np.concatenate(blocks + [xc[ci]] + flags, axis=1).astype(np.float32)

        # ---- one TabICL regressor per output PC, three response views ------------------
        predictions = {}
        for view, values in [("lfc", d["lfc"]), ("delta", d["delta"]), ("neglogp", raw_p)]:
            y = np.nan_to_num(np.asarray(values[train], dtype=np.float32), nan=0)
            if view == "neglogp":
                y = -np.log10(np.clip(y, 1e-30, 1))
            sy = StandardScaler().fit(y)
            py = PCA(n_components=n_comp, svd_solver="randomized", random_state=SEED).fit(sy.transform(y))
            latent = py.transform(sy.transform(y)).astype(np.float32)
            comp_dir = root / "components"
            comp_dir.mkdir(exist_ok=True)
            lat_pred = np.empty((len(query), n_comp), dtype=np.float32)
            for k in range(n_comp):
                f = comp_dir / f"{view}_{k:03d}.npy"  # resumable: finished components are reused
                if f.is_file():
                    pred = np.load(f)
                else:
                    reg = TabICLRegressor(n_estimators=n_est, model_path=args.checkpoint,
                                          allow_auto_download=False, device=args.device, use_amp=False,
                                          use_fa3=False, batch_size=1, n_jobs=1, random_state=SEED)
                    reg.fit(x[train], latent[:, k])
                    pred = np.asarray(reg.predict(x[query]), dtype=np.float32)
                    np.save(f, pred)
                    del reg
                assert pred.shape == (len(query),) and np.isfinite(pred).all()
                lat_pred[:, k] = pred
                print(f"{fold} {view} component {k + 1}/{n_comp}", flush=True)
            predictions[view] = sy.inverse_transform(py.inverse_transform(lat_pred)).astype(np.float32)

        # BH q-value per row of the predicted p-values; scored as p_de = q0 / (q + q0)
        q_pred = bh_fdr_rows(np.power(10.0, -np.clip(predictions["neglogp"], 0, 30)))
        np.savez_compressed(root / "predictions.npz", rows=query, lfc_pred=predictions["lfc"],
                            delta_pred=predictions["delta"], q_pred=q_pred, genes=np.array(meta["genes"]),
                            setting_names=np.array(list(setting_rows)),
                            **{f"rows_{s}": r for s, r in setting_rows.items()})
        (root / "config.json").write_text(json.dumps({
            **cfg, "fold": fold, "output_components": n_comp, "n_estimators": n_est,
            "n_training_rows": int(len(train)), "n_query_rows": int(len(query)),
            "train_split_sha256": sha256(train_path), "elapsed_seconds": time.time() - t0,
        }, indent=2) + "\n")
        print("PREDICTED", fold, flush=True)


if __name__ == "__main__":
    main()
