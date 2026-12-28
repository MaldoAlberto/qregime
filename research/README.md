# Research archive

This folder is the raw research log behind the paper and the `qregime`
package: every experiment script, dataset and intermediate result, exactly
as it was run. It is **not** part of the installable package and its code is
not maintained as a library -- it is here so that every number in the paper
can be traced back to the code that produced it.

The research was done in Spanish and translated to English afterwards; the
code, numbers and conclusions were not changed. The main log is
`RESEARCH_LOG.md`; the decision-layer log with the full history of findings,
corrections and retractions is `decision-layer/README.md`.

| Folder | Contents |
|---|---|
| `techniques/` | one folder per circuit-reduction technique, with its own scope and limits |
| `qec/` | from-scratch rotated surface-code simulation (Stim + PyMatching) and threshold fit |
| `decision-layer/` | the research versions of the advisor, estimators, stress tests and ML experiments |
| `benchmarks/` | the 98-instance, 9-family circuit dataset with measured ZX-calculus gain |
| `educational/` | an earlier explanatory write-up and a pipeline diagram |

The figures are redrawn from the stored JSON results with
`python research/make_figures.py` (needs `matplotlib`); no experiment is re-run.
