# Changelog

Changes for each qregime version are listed here.

## 0.2.0 (in preparation)

### Added

- Synthesis-aware Clifford+T cost estimates for arbitrary-angle rotations, with an optional exact gridsynth method.
- Error-budget accounting for synthesis in partial-QEC and FTQC estimates.
- Calibrated simulation with quantum trajectories through 20 qubits and a mirror estimate for broad output distributions.
- Circuit and research examples for synthesis validation and vendor comparisons.

### Fixed

- CLI budget reliability now includes the synthesis error bound.
- Mirror readout reliability now handles per-qubit calibration rates correctly.
- OpenQASM input validation rejects non-finite gate parameters.
- Calibration loading rejects invalid probabilities, durations, qubit indices, and time constants.

### Limitations

- Partial-QEC estimates at small code distances still extrapolate a threshold model and do not validate a concrete partial-QEC implementation.
- Calibrated trajectories approximate relaxation by Pauli twirling, and mirror estimates depend on assumptions documented in `docs/calibrations.md`.
