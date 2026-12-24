# Changelog

Changes for each qregime version are listed here.

## 0.2.0 (2026-12-23)

### Upgrading from 0.1.0

- Results change a lot. In a check of three circuits, full fault tolerance costs 2.5 to 10 times more physical qubits than in 0.1.0 at two-qubit errors of 0.10% and 0.13%, and is no longer feasible at 0.32%. `decide_regime` now often returns partial QEC where it returned FTQC. Do not compare numbers across the two versions.
- Qiskit is no longer installed by default. Install the `qiskit` extra for `safe_qasm2_dumps` and for Qiskit Aer simulations.
- The functions and report fields of 0.1.0 are still there; the new arguments are optional.

### Added

- Synthesis-aware Clifford+T cost estimates for arbitrary-angle rotations, with an optional exact gridsynth method.
- Error-budget accounting for synthesis in partial-QEC and FTQC estimates.
- Calibrated simulation with quantum trajectories through 20 qubits and a mirror estimate for broad output distributions.
- Circuit and research examples for synthesis validation and vendor comparisons.
- Device calibrations for IBM, Google, IQM, IonQ and Quantinuum, and seven new hardware profiles. `--calibration` loads another one and `--no-calibration` turns them off.
- Surface-code thresholds fitted per noise model (`sd6`, `si1000`, `toy`), and `estimate_ftqc_band` to compare them.
- `estimate_zne_cost` and the `--zne` option for the shots and simulated effect of zero-noise extrapolation.
- A draft JSON contract for a future decision planner (`docs/decision-planner-contract.md`). The planner itself is not implemented.
- Case studies of 2026 results on IBM Nighthawk and Google Willow (`research/case_studies/`).
- A new paper on the current cost model, its validation and its limits (`paper/v2/`). The first paper keeps its September 2026 figures.

### Changed

- Noisy simulations are much faster: gates and noise channels are fused into blocks of a few qubits. Results are unchanged, including the trajectories drawn for a given seed.

### Fixed

- QEM is no longer chosen when the circuit has more qubits than the budget. The gap report gives the excess as `qem_qubit_overrun`.
- The mirror estimate for broad outputs counts both readout errors, weighted by the circuit's ideal output. It used only the error of reading a 0 as 1, the one that matters for the mirror run itself.
- `analyze` reports the FTQC runtime from the device's gate duration, or `None` when it is unknown, as `decide_regime` does.
- Circuits with multi-qubit gates that the Qiskit Aer noise model does not cover use trajectories instead of running those gates without noise.
- The command line reports invalid input in one line and exits with code 2 instead of a traceback.
- Automatic layouts and routing avoid couplers and qubits that the calibration reports as broken (error 1.0). A circuit needing SWAPs could be routed through one, which made its simulated reliability close to random. Layouts passed by the user are not changed.
- `decide_regime` always evaluates partial QEC and reports it under `partial_qec`. It was only tried when neither QEM nor FTQC was feasible, so FTQC was chosen even when a smaller code met the target with fewer qubits.
- The depolarizing model applies noise to every multi-qubit gate. `swap`, `crz`, `cu1`, `cy`, `ccx` and user-defined gates were noiseless; they now get one error event per CX of their decomposition.
- FTQC and partial-QEC estimates count logical errors in both bases. They used the fitted Z-memory rate alone, about half the total, so reliabilities were too high and some code distances too small. Independent Stim memories for d = 3-11 agree with the corrected rate (`research/qec/validate_partial_qec.py`).
- FTQC and partial-QEC estimates now charge the residual error of distilled magic states to the error budget, and use two-level 225-to-1 distillation (Litinski 2019) when 15-to-1 is not enough. Large T-counts were previously reported as feasible with states too noisy to meet the budget.
- `decide_regime` reports an FTQC runtime based on the device's two-qubit gate duration, or `None` when the calibration has none in seconds, instead of assuming 50 ns for trapped ions.
- CLI budget reliability now includes the synthesis error bound.
- Mirror readout reliability now handles per-qubit calibration rates correctly.
- OpenQASM input validation rejects non-finite gate parameters.
- Calibration loading rejects invalid probabilities, durations, qubit indices, and time constants.

- Proposition 1 was stated too broadly. It holds for phase-gadget fusion on ZZ rotations over distinct pairs with non-Clifford angles, not for every ZX-calculus method. The first paper keeps the old statement.

### Limitations

- Partial-QEC estimates are checked against single-patch memories only. Lattice surgery, magic-state factories and correlated errors between patches are not simulated.
- The error suppression measured on IBM Nighthawk is well below what the built-in models predict, so QEC costs for real devices can be far too low (`research/case_studies/README.md`).
- Calibrated trajectories approximate relaxation by Pauli twirling, and mirror estimates depend on assumptions documented in `docs/calibrations.md`.
