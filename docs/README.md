# Documentation index

Read in this order if you are new to the package.

| Document | Question it answers |
|---|---|
| [REPRODUCING.md](REPRODUCING.md) | How do I run it, and how do I tell whether my run matches? |
| [DATA.md](DATA.md) | What data goes in, where it is pinned, and what the snapshot contains |
| [METHOD.md](METHOD.md) | What the shared/specific decomposition and the eight-parameter model actually compute |
| [METRICS.md](METRICS.md) | How each of the 13 metrics is defined, edge cases included |
| [REFERENCE_RESULTS.md](REFERENCE_RESULTS.md) | Which published values are recomputed here and which are only quoted |
| [TABICL.md](TABICL.md) | The five-source TabICL adapter: what it computes, how to run it, what was checked |
| [PREDICTIONS.md](PREDICTIONS.md) | How to score another model's predictions with the same evaluator |

The shared/specific decomposition is also written out on its own, with the definition in
twenty lines and nothing else, in [`examples/shared_specific_minimal.py`](../examples/shared_specific_minimal.py).
Run it to see the definition applied to one fold of real data.

Two points are easy to miss and both are covered in METHOD.md:

- The two analyses run on **different perturbation sets**. Only the `unseen_ctx` row of
  the shared/specific table may be compared with the published table.
- Most published values here are quoted, not recomputed. Exactly two are recomputed end
  to end and checked automatically: the four per-fold Spearman LFC anchors of the
  transfer model, and the other-three-line baseline's shared/specific total.
