# Published values kept as comparison context

The machine-readable transcription is in `src/vcc_core/configs/published_reference.json`. These values are never used to train, normalize, select, or alter a computed result.

For the eight-parameter transfer model, the original four-target report gives Spearman LFC values of 0.494 (HepG2 ← RPE1), 0.344 (Jurkat ← K562), 0.304 (K562 ← Jurkat), and 0.531 (RPE1 ← HepG2). In the original 13-metric comparison, the transfer model's mean rank was 1.92 and PIE's was 2.08. Recomputing those ranks requires the other methods' prediction files. This package reports its own full metric table and learned parameters without copying those ranks as if they were newly calculated.

For the continuous shared/specific analysis, the original report gives four-fold means of total, common, and specific partial Pearson of 0.315 / 0.531 / 0.155 for PIE, 0.315 / 0.951 / 0.027 for Rhaister-O, and 0.323 / 0.521 / 0.167 for TabICL y128e8. The public PIE response folders do not contain these models' predictions, so these three rows stay quoted. Supplying prediction files through `docs/PREDICTIONS.md` recomputes any other model's values from data.

One published row in that table is recomputed here end to end: the other-three-line mean, whose total Pearson is 0.32423593197524836 in the original source table. The default run reaches 0.3242360, a difference of 4.2e-08, and the automatic verification fails if it drifts by more than 1e-05.

That anchor also pins the perturbation set, which is the part of this analysis that is easy to get wrong. The published decomposition is defined on the `unseen_ctx` (seen-perturbation) query of each fold restricted to the perturbations measured in all four cell lines — 461, 452, 448 and 463 pairs — and the verification checks those four counts as well. The same definition applied to the `unseen_ctx_pert` (unseen-perturbation) query gives 177, 186, 190 and 175 pairs and a baseline total of 0.31042, which is not comparable with anything in the published table. The package computes both and labels every row with its setting; only the `unseen_ctx` row should ever be held against the values above.

Note what the two remaining shared/specific checks are and are not. "common Pearson is one" and "the specific partial correlation is undefined" hold by construction for a prediction that *is* the shared component, so they would pass even on the wrong perturbation set. They are evaluator invariants, labelled as such in `verification.json`, and the anchor above is the check that actually tests the reproduction.
