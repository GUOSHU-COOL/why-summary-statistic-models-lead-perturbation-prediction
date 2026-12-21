# data/

Nothing in this folder is committed (see `.gitignore`). Fill it with

```bash
python scripts/tabicl/download_data.py          # public Hugging Face datasets, pinned revisions
```

which creates

```text
data/responses/preprocessed/   arcinstitute/PIE_replogle_nadig_essential @ 20c9faef76fc
data/splits/replogle_wdataset/ arcinstitute/PIE_splits                   @ 396ab9563175
data/sources/                  arcinstitute/PIE_sources (5 of its sources) @ fb624a5158a7
```

Two inputs are **not** public downloads and must be supplied separately; see
[docs/TABICL.md](../docs/TABICL.md#inputs-that-are-not-public):

- `tabicl-regressor-v2-20260212.ckpt` (SHA-256 `0db9cb53…ae7a`, 114 MB)
- `raw_pvalues_pie_20c9fae.npy` (5459 × 6642, 145 MB)
