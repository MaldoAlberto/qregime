# Error suppression on five processors

Lambda is the factor by which the logical error per round falls when the
distance grows by two. Each prediction uses only the two-qubit error, as a
depolarizing probability p. Script: `published_lambda_2026.py`.

| Processor | p | Measured | 1% threshold (Azure, Qualtran) | SI1000 fit, p_th/p | SI1000 simulated |
|---|---|---|---|---|---|
| Google Sycamore, 2022 | 0.61% | 1.04 | 1.65 | 0.67 | 1.06 |
| Google Willow, 2024 | 0.41% | 2.14 | 2.42 | 0.98 | 1.35 |
| USTC Zuchongzhi 3.2, 2025 | 0.68% | 1.40 | 1.47 | 0.60 | 1.01 |
| Harvard neutral atoms, 2025 | 0.63% | 2.14 | 1.60 | 0.65 | 1.01 |
| IBM Nighthawk, 2026 | 0.20% | 1.76 | 5.00 | 2.02 | 2.63 |

Sources: arXiv:2207.06431, arXiv:2408.13687 and the Willow spec sheet,
PRL 135, 260601, arXiv:2506.20661, arXiv:2610.23840.

- **No single threshold fits.** The 1% threshold is between 0.75 and 1.6 times the
  measurement on four processors and 2.8 times on Nighthawk. The SI1000 fit is
  close only on Nighthawk.
- **qregime is too pessimistic near 0.4%.** Its fit puts Willow just above
  threshold, so it finds no code. With the measured suppression, extrapolated
  from d = 7, the Shor-like circuit needs d = 49 and 182,476 qubits for a 50%
  success, or d = 67 and 1,822,534 qubits for the 1% budget. The first is inside
  the tool's search limit: a GAP that the measurement turns into partial QEC.
  `decide_regime(..., measured_memory=...)` now accepts the measurement.
- **USTC:** 50% success needs d = 129 and 6.8 million qubits, so GAP stands for
  budgets up to one million.
- A lower two-qubit error does not imply a larger Lambda: Nighthawk has the lowest
  error and not the best suppression. Readout, idling, leakage and the decoder
  matter, and the profile's single error rate does not contain them.

## Limits

- Five processors, distances 3 to 7. Costs extrapolate far beyond them.
- The decoders differ and matter: Willow's data give 1.56 with uncorrelated
  matching (arXiv:2610.03869) and 2.14 with a neural network. The simulations use
  uncorrelated matching.
- The values of p are not uniform: means for Google and USTC, the median for
  Nighthawk, a best-case fidelity for the atoms. USTC does not say in the
  letter whether its 0.543% is an average infidelity; we assume it is.
- The atoms' Lambda uses atom-loss information. Without it, 1.24 to 1.51.
- Nighthawk's distances are 3 and 6 in one direction with the other fixed at 3.
- Left out: Quantinuum Helios (Lambda about 12, but a color code,
  arXiv:2610.24077) and IBM Miami (1.11 and 2.17, one patch with a coupler of
  about 15% error, arXiv:2607.01887).
