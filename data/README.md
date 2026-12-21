# data/

Nothing in this folder is committed (see `.gitignore`). Fill it with

```bash
python scripts/tabicl/download_data.py --with-de # public Hugging Face datasets, pinned revisions (--with-de adds de/*.parquet, ~1.2 GB)
python scripts/tabicl/build_raw_pvalues.py       # -> data/raw_pvalues_pie_20c9fae.npy
```

which creates

```text
data/responses/preprocessed/   arcinstitute/PIE_replogle_nadig_essential @ 20c9faef76fc
data/splits/replogle_wdataset/ arcinstitute/PIE_splits                   @ 396ab9563175
data/sources/                  arcinstitute/PIE_sources (5 of its sources) @ fb624a5158a7
```

The TabICL checkpoint is cited, not copied: `jingang/TabICL` on Hugging Face, file `tabicl-regressor-v2-20260212.ckpt` (SHA-256 `0db9cb53…ae7a`). Download command in [docs/TABICL.md](../docs/TABICL.md).
