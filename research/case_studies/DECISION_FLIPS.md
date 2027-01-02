# How often a measured error suppression changes the decision

75 QASMBench circuits with T gates (32 families), five processors, budgets of
10,000, 100,000 and 1,000,000 physical qubits. Only the logical error model
changes. Scripts: `benchmark_counts.py`, `decision_flips_2026.py`,
`decoder_effect_2026.py`.

Of 137 directories, 100 could be read (37 left out: mid-circuit measurement or
reset, invalid files, over 20 MB, or no OpenQASM 2 file; reasons in
`benchmark_counts.json`). The 25 without T gates were dropped, since Clifford
circuits are classically easy.

The first version of this study searched code distances up to 51 only. On
Nighthawk and Zuchongzhi that limit, not the qubit budget, decided the answer:
it gave 13 and 0 changes from the fit instead of 5 and 9. The search now goes to
d = 501, where the smallest layout with T gates takes 8 million qubits.

## Decisions that change when the measured suppression is used

Circuits that unencoded execution cannot solve, budget of 1,000,000 qubits:

| Processor | Circuits | Changed from qregime's fit | Changed from a 1% threshold |
|---|---|---|---|
| Google Willow | 38 | 25, GAP to partial QEC | 2, partial QEC to GAP |
| IBM Nighthawk | 27 | 5, partial QEC to GAP | 17, partial QEC to GAP |
| USTC Zuchongzhi 3.2 | 46 | 9, GAP to partial QEC | 11, partial QEC to GAP |
| Google Sycamore | 46 | 0 | 27, partial QEC to GAP |
| Harvard neutral atoms | 46 | 31, GAP to partial QEC | 4, GAP to partial QEC |

- **The error goes both ways.** The same fit is too pessimistic on Willow,
  Zuchongzhi and the atoms and too optimistic on Nighthawk. No choice of threshold fixes both.
- **The budget decides whether it matters.** At 100,000 qubits the fit changes 2
  decisions on Willow, 1 on Nighthawk, 3 on the atoms and none on the others. At
  10,000 it changes none.
- Over all 1,125 decisions the change is 76 (6.8%) from the fit and 86 (7.6%)
  from the 1% threshold.
- **The measurement's own interval:** its ends change 9 and 9 of the 900
  decisions on the superconducting chips, 6 and 6 of them on Zuchongzhi, where 3
  to 15 circuits are solved. On the atoms (2.14 +/- 0.13) they change 7 and 4 of 225.
- On Nighthawk, partial QEC with the fit costs a median 0.44 times the measured
  cost, and 0.07 times with the 1% threshold (75 circuits, without a budget).
- **The target matters.** Changes from the fit at 1,000,000 qubits, of 375: 27
  for a 10% target, 70 for 50% and 92 for 90%. The direction on each chip is the same.

## The decoder alone can change the decision

Budget of 1,000,000 qubits. Sycamore and the first two rows of the atoms are
recomputed from open raw data; the other rows use published values:

| Experiment | Decoder | Lambda | Partial QEC | GAP |
|---|---|---|---|---|
| Harvard atoms | most likely error | 1.24 | 0 | 46 |
| Harvard atoms | most likely error, with atom loss | 1.68 | 20 | 26 |
| Harvard atoms | neural hybrid, with atom loss (published values) | 2.15 | 31 | 15 |
| Google Willow | uncorrelated matching (published, arXiv:2610.03869) | 1.56 | 13 | 25 |
| Google Willow | ensembled matching synthesis (published, arXiv:2408.13687) | 2.04 | 22 | 16 |
| Google Willow | neural network (published, arXiv:2408.13687) | 2.14 | 25 | 13 |
| Google Sycamore | matching, correlated matching, belief matching, tensor network | 0.92, 0.97, 1.02, 1.04 | 0 | 46 |

The atoms' runs and hardware are the same in the three rows. The recomputed
values match the published ones: 1.24(5) and 1.69(8) for the atoms, 3.028% and
2.914% per cycle for Sycamore's tensor network.

## Checks

- The study's rule agrees with `decide_regime` in 120 of 120 cases (10 circuits,
  Willow, both models, three budgets, with and without a viable QEM).
- Without QEM as an option, at 1,000,000 qubits the fit changes 62 of 75
  decisions on Willow, 60 on the atoms, 33 on Zuchongzhi and 7 on Nighthawk. The QEM estimate therefore lowers the counts above.

## Limits

- Five processors, two technologies. The atoms have no profile in qregime and are
  compared with the SI1000 fit, made for superconducting chips; of the other
  two fits, SD6 gives GAP for the 46 circuits and the trapped-ion one solves 14. Their error, 0.5%, is a best-case fidelity.
  Lambda is extrapolated from distances up to 7 (6 on
  Nighthawk) to 33-59 on Willow and the atoms, 49-77 on Nighthawk and 77-109 on Zuchongzhi.
- Circuits of one family are not independent: the 25 changes on Willow come from
  12 families, the 5 on Nighthawk from 5, the 9 on Zuchongzhi from 9 and the 31 on the atoms from 15.
- QEM's reliability is (1 - p)^(two-qubit gates), without routing, idling or
  readout, so it is optimistic.
- Counts come from the files as written, without T-count optimization.
- The circuits are treated as if they fit the chip. No device today has 100,000
  qubits: this is a question about scaling up at today's quality.
