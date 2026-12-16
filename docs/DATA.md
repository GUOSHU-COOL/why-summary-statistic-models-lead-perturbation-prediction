# Data and provenance

The source data use public, ungated Hugging Face datasets at fixed revisions:

| Role | Dataset | Revision |
|---|---|---|
| PIE responses | `arcinstitute/PIE_replogle_nadig_essential` | `20c9faef76fc96fdc809871340bd93499413dfe7` |
| Four-fold splits | `arcinstitute/PIE_splits` | `396ab9563175ee887750c9eed7ccaea6f5fdbf50` |
| Source embeddings and offsets | `arcinstitute/PIE_sources` | `fb624a5158a7f37dfa13a015cdacadb985549d26` |

## Default statistics snapshot

`vcc-core reproduce` downloads `pie_core_stats_v2.npz` from the fixed GitHub Release URL recorded in `configs/manifest.json`. It verifies the SHA-256 before installing the file. The artifact is 244,163,214 bytes; its SHA-256 is `c93baaf055952c950300a9ea362f9ca170db8fe3d0edbf5a1f5a196db4aafdcd`.

The full PIE `preprocessed` directory is about 588 MB and also requires a separate splits download. The snapshot retains only rows read by the canonical code:

- 4,057 primary rows for donor fitting, target truth, and transfer predictions;
- 679 additional delta rows used when decomposing each target against the mean of the other three lines;
- all 6,642 response genes, so the 13 metrics and shared/specific correlations are recalculated from response vectors;
- the canonical four-fold train/test membership for **both** evaluation settings — `unseen_ctx_pert`, where the transfer model predicts, and `unseen_ctx`, which the published shared/specific decomposition is defined on — plus control means, FDR values, and tested masks needed by those calculations.

Both splits are required. Shipping only `unseen_ctx_pert` does not make the shared/specific analysis fail; it silently scores the same definition on a different set of perturbations and lands 0.014 away from the published value. `docs/METHOD.md` sets out which analysis uses which.

The snapshot contains no learned parameters, predictions, or final metric values. Learning rates, Adam settings, folds, donors, and metric definitions remain in the package. `lfc`, `delta`, and `fdr` use float32 in the snapshot; the full PIE path remains available with `--full-pie` and preserves its original on-disk dtypes.

The release URL is the fast path. If its attachment is not available, the default command falls back to downloading the pinned full PIE response and split files from Hugging Face. Passing an explicit `--snapshot` file or URL disables that fallback. To regenerate the single file from a full download:

```bash
vcc-core download --full-pie --data-dir work/full-pie
vcc-core build-snapshot --source-data-dir work/full-pie --output dist/release/pie_core_stats_v2.npz
```

## Compact embedding priors

The PIE source dataset contains a 41 GiB NCBI matrix. Downloading it for every reproduction would make the quick path impractical, so the package stores the mean vector for each perturbation-gene row as a compact derived asset. No response labels are stored in that asset.

`vcc-core build-priors` recreates the compact file. It downloads the small source metadata, reads only the needed rows of each dense `.npy` matrix using HTTP range requests, and reads the selected NCBI row ranges and averages each gene's rows. The resulting asset can be checked against `assets/priors/PROVENANCE.md`.

The bundled STRING table is the original undirected gene-pair table filtered to combined scores at least 400, from STRING v12. The HGNC table retains only symbol, alias, previous symbol, and gene-family identifiers needed to recreate family Jaccard similarity.
