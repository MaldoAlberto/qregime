# How often a measured error suppression changes the decision

75 QASMBench circuits with T gates (32 families), three processors, budgets of
10,000, 100,000 and 1,000,000 physical qubits. Only the logical error model
changes. Scripts: `benchmark_counts.py`, `decision_flips_2026.py`.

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

- **The error goes both ways.** The same fit is too pessimistic on Willow and too
  optimistic on Nighthawk. No choice of threshold fixes both.
- **The budget decides whether it matters.** At 100,000 qubits the fit changes 2,
  1 and 0 decisions. At 10,000 it changes none.
- Over all 675 decisions the change is 40 (5.9%) from the fit and 53 (7.9%) from
  the 1% threshold.
- **The measurement's own interval matters little:** its ends change 2 and 4 of
  the 675 decisions.
- On Nighthawk, partial QEC with the fit costs a median 0.40 times the measured
  cost, and 0.06 times with the 1% threshold (27 circuits where all are feasible).

## Checks

- The study's rule agrees with `decide_regime` in 120 of 120 cases (10 circuits,
  Willow, both models, three budgets, with and without a viable QEM).
- Without QEM as an option, at 1,000,000 qubits the fit changes 61, 35 and 2 of
  75 decisions. The QEM estimate therefore lowers the counts above.
- On Willow, searching up to d = 151 gives 25 changes instead of 24, and a 90%
  success target 32.

## Limits

- Three processors. Lambda is extrapolated from distances up to 7 (6 on
  Nighthawk) to 51.
- Circuits of one family are not independent: the 24 changes on Willow come from
  12 families and the 13 on Nighthawk from 9.
- QEM's reliability is (1 - p)^(two-qubit gates), without routing, idling or
  readout, so it is optimistic.
- Counts come from the files as written, without T-count optimization.
- The circuits are treated as if they fit the chip. No device today has 100,000
  qubits: this is a question about scaling up at today's quality.
