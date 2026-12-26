# RZZ gate teleportation

Code: `case_study.py`. Measures the expected time to a reliable answer under QEM
(shot_time x 1/fidelity^2) against a real backend, using the real two-qubit error
rates of the transpiled circuit.

**Threshold calibrated with this project's data**: average degree of the
interaction graph < 15 -> helps in 25/27 runs tried; the only known real negative
case (MANN-a9) has degree ~40. It is not a generic threshold from the literature,
and it is declared as such.
