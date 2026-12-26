# Technique Validation Guide: QEM, QEC and FTQC

This is an experimental study (not a finished product) that measures, with
real code and real data, where seven quantum circuit reduction/optimization
techniques stand today, and how they can be combined with a QEM-vs-FTQC
decision layer under a qubit budget.

The inspiration is Unitary Foundation's open benchmarking work (Metriq): a
place where one can see, by technique and by type of problem, how well a
method works -- but here the numbers come from our own experiments, run and
checked in this project, not from results collected from the community. It is
a starting point, not a replacement for Metriq.

## How it is organized

- **`techniques/`** -- one folder per reduction/optimization technique
  (ZX-calculus, RZZ teleportation, AND gate + measurement-based
  uncomputation, bounded QCP + RQAOA-style extension, circuit cutting,
  reproduction of the RQAOA correlation, SwapStrategy vs SabreSwap routing).
  Each with its code and its own README on scope and limits.
- **`qec/`** -- actual simulation of a rotated surface code (Stim +
  PyMatching), with the threshold curve measured by Monte Carlo. This is
  DIFFERENT from using Azure QRE as a resource estimator: here a real
  error-correcting code is generated and decoded.
- **`decision-layer/`** -- `technique_advisor.py` (recommends which technique
  to use from the circuit profile) and `pipeline_v2.py` (decides QEM vs FTQC
  from the real time of a backend and qubit feasibility through Azure QRE).
- **`benchmarks/`** -- the validation guide itself: table and heatmap of
  technique x circuit family x measured metric x confidence, with the honest
  test method (leave-one-family-out, not CV with leakage).
- **`papers/`** -- the published references each finding was compared with,
  and what they confirm or do not confirm.
- **`educational/`** -- the paper (PDF/LaTeX) and an interactive diagram of
  the complete pipeline.

## What to declare honestly about the scope

- The accuracy figures reported are **leave-one-family-out**, the only
  validation method considered reliable in this project (an initial random CV
  gave figures inflated by data leakage between variants of the same family --
  corrected and documented, not hidden).
- **Important correction**: an earlier version of this repository reported
  82.9% LOFO accuracy for `spectral_sparsifiability`. A clean re-check with the
  full dataset (98 instances) gave 70.4% -- identical to a trivial baseline
  ("assume it DOES help by default"). No feature tried (spectral, tensor
  contraction cost, angle ratio, combinations) honestly beats that baseline.
  See `benchmarks/README.md` for the full table.
- There is **an unsolved structural case**: QAOA-type circuits (independent
  ZZ rotations on a problem graph) give 0% actual ZX-calculus gain on the 24
  instances tried, and no predictor tried (hand-written rule, Random Forest,
  spectral sparsity, tensor contraction cost) separates it well. In addition,
  optimized QAOA p=1/2/3 NEVER beats a simple classical simulated annealing on
  the 27 graphs tried (`techniques/qaoa_ising_ground_state/`). It is documented
  as a known limit, not hidden.
- The QEC part is an **exact classical simulation of a stabilizer code** (Stim
  + PyMatching), with a uniform depolarizing noise model -- already connected
  to `decision-layer/pipeline_v2.py` as a cross-validation of Azure QRE's
  analytic model (see `decision-layer/README.md`), although with limited
  statistical resolution for very low logical error rates.
