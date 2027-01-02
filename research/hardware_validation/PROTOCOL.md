# Protocol: predicted against measured reliability on a real processor

**Status: run on two processors.** The small circuits meet the criteria on
`ibm_kingston` and `ibm_fez`; the large ones only on `ibm_kingston`
([RESULTS.md](RESULTS.md)). This protocol fixed the question and the pass
criteria before any data existed.

## Question

`decide_regime` says QEM when a circuit reaches a reliability of 0.5 without
error correction. Does the predicted reliability match the measured one, and
does the prediction put the circuit on the right side of 0.5?

This tests the unencoded reliability only: not error mitigation, and not
partial QEC or FTQC, which need processors that do not exist.

## Design

- **Circuits:** 17 of 3 to 12 qubits, predicted by simulation, and 16 of 24 to 100
  qubits, predicted by `calibration.error_budget`. The ideal output of each is known
  exactly. Echo circuits (a circuit and its inverse) can cancel coherent errors, so
  the result without them is reported too.
- **Same circuit in both places:** qregime compiles each circuit to physical
  qubits, and that exact circuit is what runs, in `cz`, `sx` and `rz`. Dynamical
  decoupling and twirling are off, because the prediction does not include them.
- **Measure:** `simulate.distribution_quality` of the counts, 2,048 shots, twice, in
  a random order fixed in advance.
- **Calibration:** the processor's own, read at most 12 hours before the job.
- **Sentinel:** a circuit with an asymmetric output. If it is wrong, the bit order
  is wrong and the analysis stops.

## Pass criteria, for each group of circuits

All must hold:

1. At least 80% of the circuits are on the predicted side of 0.5.
2. That is more than the best constant answer ("all run" or "none runs") gets.
3. The mean absolute error is at most 0.10 (small) or 0.15 (large).
4. The mean absolute error is below that of the two-qubit proxy.

One processor on one day is one sample. The claim "validated on hardware" needs
the criteria to hold on two processors or more. A failure is published as well.

## Rules

- The calibration, the predictions and the programs are committed before the job
  is sent; `submit` refuses otherwise. Push the commit too, so that others can
  check the date.
- No circuit is removed after seeing the counts. If a job fails, it is a new run.
- If a criterion changes, this file says so, with the reason and the date.

## Steps

```
python research/hardware_validation/study.py rehearse        # offline, no account
python research/hardware_validation/study.py backends        # names and usage
python research/hardware_validation/study.py calibrate --backend NAME
python research/hardware_validation/study.py predict RUN
git add RUN && git commit && git push
python research/hardware_validation/study.py submit RUN      # shows the job, sends nothing
python research/hardware_validation/study.py submit RUN --yes
python research/hardware_validation/study.py fetch RUN
python research/hardware_validation/study.py analyze RUN
```

The account comes from `IBM_QUANTUM_TOKEN` and `IBM_QUANTUM_CRN`, or from a saved
Qiskit account with `--saved-account`. One job may use 150 s of QPU time at most.
The processor must have `cz` gates and at least 100 qubits (Heron or Nighthawk).

The rehearsal draws its counts from the predictions, so its agreement tests the
code and says nothing about hardware. `fetch` saves the raw answer of IBM before it
interprets it.

## Log

- 2026-12-31: the runs `ibm_kingston-20261231T0132` and `ibm_fez-20261231T0132`
  passed the 12 hour limit before any job was sent. They have no data and are kept
  as registered. `ibm_kingston-20261231T1537` replaces the first, with the same
  circuits and criteria and a newer calibration.
- 2026-12-31: `ibm_fez-20261231T1548` replaces the expired `ibm_fez` run, with the same
  circuits, criteria, model and script as the `ibm_kingston` run.
- 2026-12-31: `ibm_fez-20261231T2007` is a diagnostic ([DIAGNOSTIC.md](DIAGNOSTIC.md)), not a
  validation run. These criteria do not apply to it.
