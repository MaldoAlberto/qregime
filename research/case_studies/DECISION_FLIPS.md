# How often a measured error suppression changes the decision

75 QASMBench circuits with T gates (32 families), five processors, budgets of
10,000, 100,000 and 1,000,000 physical qubits. Only the logical error model
changes. Scripts: `benchmark_counts.py`, `decision_flips_2026.py`,
`decoder_effect_2026.py`.

Of 137 directories, 100 could be read (37 left out: mid-circuit measurement or
reset, invalid files, over 20 MB, or no OpenQASM 2 file; reasons in
`benchmark_counts.json`). The 25 without T gates were dropped, since Clifford
circuits are classically easy.

## Decisions that change when the measured suppression is used

Circuits that unencoded execution cannot solve, budget of 1,000,000 qubits:

| Processor | Circuits | Changed from qregime's fit | Changed from a 1% threshold |
|---|---|---|---|
| Google Willow | 38 | 24, GAP to partial QEC | 3, partial QEC to GAP |
| IBM Nighthawk | 27 | 13, partial QEC to GAP | 26, partial QEC to GAP |
| USTC Zuchongzhi 3.2 | 46 | 0 | 5, partial QEC to GAP |
| Google Sycamore | 46 | 0 | 19, partial QEC to GAP |
| Harvard neutral atoms | 46 | 29, GAP to partial QEC | 18, GAP to partial QEC |

- **The error goes both ways.** The same fit is too pessimistic on Willow and
  the atoms and too optimistic on Nighthawk. No choice of threshold fixes both.
- **The budget decides whether it matters.** At 100,000 qubits the fit changes 2
  decisions on Willow, 1 on Nighthawk, 3 on the atoms and none on the others. At
  10,000 it changes none.
- Over all 1,125 decisions the change is 72 (6.4%) from the fit and 96 (8.5%)
  from the 1% threshold.
- **The measurement's own interval matters little on the superconducting chips:**
  its ends change 2 and 4 of their 900 decisions. On the atoms (2.14 +/- 0.13) they
  change 23 and 6 of 225.
- On Nighthawk, partial QEC with the fit costs a median 0.40 times the measured
  cost, and 0.06 times with the 1% threshold (27 circuits where all are feasible).

## The decoder alone can change the decision

Budget of 1,000,000 qubits. Sycamore and the first two rows of the atoms are
recomputed from open raw data; the other rows use published values:

| Experiment | Decoder | Lambda | Partial QEC | GAP |
|---|---|---|---|---|
| Harvard atoms | most likely error | 1.24 | 0 | 46 |
| Harvard atoms | most likely error, with atom loss | 1.68 | 2 | 44 |
| Harvard atoms | neural hybrid, with atom loss (published values) | 2.15 | 29 | 17 |
| Google Willow | uncorrelated matching (published, arXiv:2610.03869) | 1.56 | 0 | 38 |
| Google Willow | ensembled matching synthesis (published, arXiv:2408.13687) | 2.04 | 19 | 19 |
| Google Willow | neural network (published, arXiv:2408.13687) | 2.14 | 24 | 14 |
| Google Sycamore | matching, correlated matching, belief matching, tensor network | 0.92, 0.97, 1.02, 1.04 | 0 | 46 |

The atoms' runs and hardware are the same in the three rows. The recomputed
values match the published ones: 1.24(5) and 1.69(8) for the atoms, 3.028% and
2.914% per cycle for Sycamore's tensor network.

## Checks

- The study's rule agrees with `decide_regime` in 120 of 120 cases (10 circuits,
  Willow, both models, three budgets, with and without a viable QEM).
- Without QEM as an option, at 1,000,000 qubits the fit changes 61, 35 and 2 of
  75 decisions. The QEM estimate therefore lowers the counts above.
- On Willow, searching up to d = 151 gives 25 changes instead of 24, and a 90%
  success target 32.

## Limits

- Five processors, two technologies. The atoms have no profile in qregime and are
  compared with the SI1000 fit, made for superconducting chips; the other two fits
  also give GAP for the 46 circuits. Their error, 0.5%, is a best-case fidelity.
  Lambda is extrapolated from distances up to 7 (6 on
  Nighthawk) to 51.
- Circuits of one family are not independent: the 24 changes on Willow come from
  12 families, the 13 on Nighthawk from 9 and the 29 on the atoms from 15.
- QEM's reliability is (1 - p)^(two-qubit gates), without routing, idling or
  readout, so it is optimistic.
- Counts come from the files as written, without T-count optimization.
- The circuits are treated as if they fit the chip. No device today has 100,000
  qubits: this is a question about scaling up at today's quality.
