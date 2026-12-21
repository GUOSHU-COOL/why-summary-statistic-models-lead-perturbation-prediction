# Third-party material and provenance

The core implementation in `src/vcc_core/` is maintained by this project. It does not import the PIE package, model code, or private server code.

`tests/fixtures/pie_metric_oracle.json` is a compatibility fixture copied from the public PIE repository at commit `e6eae9f78a05961edd6e090183e3bccb15950e8c`. That upstream repository carries Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`); the fixture remains under those upstream terms and is used only to check metric compatibility. The fixture does not ship in the Python wheel.

The default scientific inputs are the public Hugging Face datasets `arcinstitute/PIE_replogle_nadig_essential`, `arcinstitute/PIE_splits`, and `arcinstitute/PIE_sources`, fixed to the revisions in `src/vcc_core/configs/manifest.json`. At the time this package was assembled, their dataset cards did not declare a license. Credit belongs to the dataset authors, and downstream users remain responsible for the source datasets' terms.

`src/vcc_core/assets/hgnc/gene_groups.tsv` is a reduced table from the HGNC complete set snapshot described in its adjacent `README.md`. `src/vcc_core/assets/string/string_edges_perts_ge400.tsv` is a filtered gene-pair table derived from STRING v12. These files are redistributed with their provenance recorded beside them. The compact prior vectors are numerical derivatives of the pinned PIE sources; `src/vcc_core/assets/priors/PROVENANCE.md` records the exact inputs and output hash.

The release attachment `pie_core_stats_v1.npz` is a row-wise subset of the pinned `arcinstitute/PIE_replogle_nadig_essential` preprocessed response arrays and canonical splits from `arcinstitute/PIE_splits`. It contains no additional annotations. Its source revisions, checksum, and the exact row-selection rule are recorded in `configs/manifest.json` and `src/vcc_core/snapshot.py`.

The code in this repository is released under the MIT License (`LICENSE`). That license covers only the code written for this project; it does not relax the terms of the PIE fixture (CC BY-NC-SA 4.0), the source datasets, or the TabICL checkpoint and package (BSD-3-Clause, https://huggingface.co/jingang/TabICL), which keep their own terms.
