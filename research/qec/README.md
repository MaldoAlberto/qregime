# Actual QEC: surface code + decoder (Stim + PyMatching)

Closes a declared gap of the project: until this point, everything related to
"FTQC" went through Azure QRE as a resource estimator (physical qubits,
runtime) starting from an assumed error model. Here the syndrome circuit of a
rotated surface code IS built (`stim.Circuit.generated`) and decoded with real
Minimum Weight Perfect Matching
(`pymatching.Matching.from_detector_error_model`), measuring the observed, not
assumed, logical error rate.

## Measured result (20000 shots per point, 27 points)

Sweep of code distance `d in {3,5,7}` x physical error rate
`p in [0.001, 0.10]`. Expected signature of a working code: below threshold,
more distance = less logical error; above it, the opposite.

**Observed**: the crossing happens between p=0.005 and p=0.008 -- that is, an
approximate threshold of **~0.8%-1.0%**, consistent with the published
threshold of the surface code (~1% for depolarizing noise, Fowler et al. 2012).
See `qec_threshold_plot.png` and the full 27 points in
`qec_surface_code_results.json`.

## Check of the shipped fits with Stim alone

`crosscheck_stim.py` adds the `sd6`, `si1000` and `toy` noise to Stim's own
circuit, without any Deltakit code, and compares with the fits qregime uses.
At 18 points outside the fitting grid (d = 5 to 13), fit / simulated is between
0.80 and 1.33. The largest gaps are at d = 13, beyond the fitted range, where
the fit is about 30% pessimistic for `si1000` and `toy`. Statistical errors are
5% to 11%. Results: `crosscheck_stim_results.json`.

The circuits have the same noise channels as the Deltakit ones, except that for
`si1000` and `toy` at d >= 5 Deltakit adds one more layer of H gates per round
(error p/10), which this script leaves out.

Do not compare `toy` with `stim.Circuit.generated` and all four of its noise
arguments set to p: that circuit puts an error p, not p/10, on every data qubit
in every round, and its logical error rate is up to 2.3 times the `toy` fit.

## Declared limits

- Uniform depolarizing noise (not the noise profile of a specific real backend
  -- that is what the QEM part of this project does use, through
  `real_two_qubit_error_rate` on FakeTorino).
- Exact classical simulation of a purely Clifford circuit (Stim is exact for
  this, not an approximation) -- it is not execution on real hardware.
- **Update**: this simulation is already connected to
  `../decision-layer/pipeline_v2.py` (`cross_validate_logical_error_rate`) as a
  cross-validation of Azure QRE's analytic model -- along the way a real bug was
  found and fixed: the function that calls Azure QRE received `p_phys` (the
  real measured error rate of the backend) but never used it; it always ran with
  a fixed generic qubit profile. Already fixed. The cross-validation itself has
  limited statistical resolution: with 5000 shots, logical error rates as low as
  those Azure QRE predicts (e.g. 3e-7) cannot be measured, so for now it only
  confirms that both are in the same order of magnitude when the expected rate
  is measurable, not an exact numerical confirmation.

## Reproduce

```
pip install stim pymatching
python3 qec_surface_code_experiment.py
```
