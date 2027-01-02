# Changelog

Changes for each qregime version are listed here.

## 0.4.0 (2027-01-02)

Some circuits get a different decision than in 0.3.1, mainly those above 20
qubits and those on the `superconductor_google_willow` profile. See *Changed*.

### Fixed

- The same circuit gives the same layout in every run. When a circuit needs
  routing and several qubits have the same cost, the choice followed the order
  of `rustworkx`, which changes. On the IQM Emerald calibration, the reliability
  of `qaoa_farm` went from 0.1% to 6% between runs.
- Circuits with a `reset` that does nothing (before the first gate or after the
  last one) and no measurement no longer fail with
  `unsupported gate type: Reset`.
- Very long or deeply nested gate parameters give a clear error instead of
  `RecursionError`. The limits are 500 tokens and 32 levels.
- OpenQASM files are read as UTF-8 whatever the system locale, with or without
  a byte order mark. A file in another encoding gives an error that names it.
- Calibration JSON files are read the same way.
- A calibration passed to `decide_regime` now also sets the two-qubit error of
  the QEC and FTQC estimates and of the proxy. Before, they kept the hardware
  profile's error. `p_2q_source` in the report says which one was used.
- `analyze` no longer fails on a circuit without gates.
- The `superconductor_ibm` profile now says where its 0.32% comes from: one
  transpiled circuit, not the device median (0.42%). The value is unchanged.
- The search for a layout on a calibrated device is bounded. A circuit whose
  couplings do not fit, such as a ring of 15 qubits on a square lattice, could
  run without end.

### Changed

- **Code distances up to 501 are searched, not 51.** The old limit, instead of
  the qubit budget, could decide the answer: some circuits got GAP although a
  larger code fitted the budget. It also changed results of the paper in
  `paper/v2`, which are recomputed: on Nighthawk the measured suppression changes
  5 decisions instead of 13, and on Zuchongzhi 9 instead of none. The paper
  now shows the effect of the target reliability too.
- **`superconductor_google_willow` uses the memory measured on Willow** (Lambda
  2.14 at distance 7, neural-network decoder) instead of the `si1000` fit. Many
  decisions change from GAP to partial QEC, because the fit puts the chip above
  threshold and the experiment does not. Use `noise_model="si1000"` for the
  results of 0.3.1. The Nighthawk profile keeps the fit: its memory reaches
  distance 5 only and varies between patches of the chip.
- **QEM reliability above 20 qubits.** With a device calibration it is now the
  probability that no gate, idle or readout error happens in the compiled
  circuit (`calibration.error_budget`), instead of `(1-p_2q)^two_qubit_count`.
  It is lower, so some decisions change from QEM to another regime. Against the
  simulation on 40 smaller cases its mean error is 0.05 and it never exceeds the
  simulated value; the old proxy has 0.16 and always exceeds it
  (`research/calibrations/validate_error_budget.py`). The proxy stays for
  profiles without calibration and circuits that do not fit on the device.

### Added

- A demo page (`examples/demos`) and three notebooks (`examples/notebooks`): the
  same circuit on six machines, predictions against hardware results, and a
  notebook to try your own circuit.
- `calibration.clifford_success`: reliability of Clifford circuits of any width,
  counting only the errors that change the output, with gates as early or as
  late as possible (`late=True`). It corrects two approximations that make
  `error_budget` too low on wide GHZ circuits. `decide_regime` does not use it
  yet: the noise model is too optimistic on hardware, and correcting only the
  pessimistic part does not improve the decisions on large circuits.
- A short job that measures the error of every cz of a processor and writes a
  calibration (`research/hardware_validation/SELFCAL.md`). Rehearsed offline,
  not run on hardware.
- A registered protocol to compare the predicted reliability with a real
  processor (`research/hardware_validation`), with runs on `ibm_kingston` and `ibm_fez`. The
  circuits of 3 to 12 qubits meet the criteria on both processors; those of 24 to
  100 qubits do not on `ibm_fez`.
- `robustness` in the `decide_regime` report: the regime under every fitted
  noise model, the 1% threshold of Azure and Qualtran, and the memory published
  for the processor, and whether they all agree. The CLI prints it.
- `PUBLISHED_MEMORIES`: error suppression measured on five processors, with
  sources. `measured_memory` accepts their names, also as `--measured-memory`.
  `MeasuredMemory` has an optional `suppression_interval`.
- `noise_model` in `decide_regime` and `--noise-model` in the CLI.
- `warnings` in the `decide_regime` report: a circuit wider than the calibrated
  device, two-qubit gates that the QEC cost leaves out, and a noise model or
  two-qubit error that does not come from the given calibration.

## 0.3.1 (2026-12-28)

### Added

- Dynamic circuits: `profile` and `decide_regime` accept mid-circuit
  measurement, `reset` and `if(c==k)`. On a calibrated device, small circuits
  are simulated exactly, one density matrix per classical outcome. For error
  correction, each mid-circuit measurement or reset takes the time of a T gate
  (`mid_circuit_measurements`). `readout.duration` is a new optional
  calibration field.
- `t_supply="best"` (`--t-supply best`): partial QEC and FTQC can use several
  distillation factories and magic state cultivation, alone or feeding 15-to-1
  distillation. Cultivation costs are the simulated ones of arXiv:2611.41716 at
  p = 1e-3 and are not used above that error rate. For 100 logical qubits and a
  million T gates at p = 1e-3 (`sd6`) the estimate falls from 479,682 to 207,500
  physical qubits. The default does not change.
- `qregime --version`.
- `research/qec/crosscheck_stim.py`: the surface-code fits checked against
  circuits built with Stim alone. At 18 points outside the fitting grid, the
  fits are between 0.80 and 1.33 times the simulated logical error rate.
- The report names the parts a calibration leaves out (for example the
  two-qubit error), which the simulation takes as ideal. Before, it did so
  without saying it.

### Changed

- Large OpenQASM files are read faster: plain gate calls no longer go through
  the general parser.
- Releases are uploaded to PyPI only if the repository variable
  `PUBLISH_TO_PYPI` is `true`. It is not set yet.

### Fixed

- Circuits of more than 100,000 basic operations are accepted again. A limit
  against small files that expand without bound, added in 0.2.0,
  also rejected large files. It now grows with the size of the file.
- Circuits with angles in scientific notation or with functions
  (`rz(1e-3)`, `rz(sin(0.5))`), and with the `qelib1.inc` gates `c3x`, `c4x`,
  `c3sqrtx`, `rccx`, `rc3x` and `u0`, no longer fail with a `TypeError`.
  This affected files exported by Qiskit, such as a 16-qubit QFT.
- A circuit without qubits gives a clear error instead of `IndexError` or
  `ZeroDivisionError`.
- Rotations below about 1.5e-6 rad are counted. pyzx rounded them to zero, so
  they disappeared from the T-count.
- The report also says when a calibration has no value for some qubits
  (`null` in a per-qubit list).
- Installation commands with extras point to GitHub; qregime is not on PyPI.
- A calibration file that is not valid JSON gives an error that names the file.

## 0.3.0 (2026-12-28)

### Added

- `examples/use_cases.py`: five small problems checked against exact answers on
  calibrated noise models, and four problems of useful size priced with the
  surface-code estimator. The README now says what a `QEM` answer guarantees.
- **Measured error suppression.** `decide_regime(..., measured_memory=...)`,
  `estimate_ftqc(..., noise_model=...)` and `best_within_budget(...,
  noise_model=...)` accept a `MeasuredMemory`: the suppression factor of a
  surface-code memory measured on the device, with its logical error at one
  distance. It replaces the fitted noise model. In the CLI: `--suppression`,
  `--logical-error` and `--logical-error-distance`.

### Changed

- GitHub releases are published to PyPI (`.github/workflows/publish.yml`).
- README links are absolute, so they work on the PyPI page.
- The author email is no longer in the package metadata.
- The research scripts, logs and figures under `research/` are now in English.
  `README_research_log_es.md` is now `RESEARCH_LOG.md`, and
  `research/make_figures.py` redraws the figures from the stored results.
- **English only.** The recommendation `reason` strings, printed messages, code
  comments and docstrings of the package are now in English, and the Spanish
  README is gone.
- Internal names changed with them: `advisor.recommend_techniques` uses the keys
  of the public `recommend` (`recommended`, `reason`), `regime` returns
  `PARTIAL_QEC` and `GAP`, and `resources.uncertainty_band` uses `optimistic` and
  `pessimistic`. Names returned by the public API did not change.

### Fixed

- The CLI's "best reachable within budget" line used the average gate infidelity
  instead of the depolarizing probability, so it was too optimistic. The
  decision itself was not affected.

## 0.2.1 (2026-12-23)

Corrects three errors in the model of 0.2.0, found in an audit of its
mathematics. **Error-correction costs from 0.2.0 are too low; do not use them.**

### Fixed

- **Waiting and routing.** Logical errors were charged to bare patches for `d`
  rounds per T gate, although one 15-to-1 factory needs `11 d` rounds per state
  and the reported runtime already included them. All tiles, routing and
  factories included, are now charged for the whole schedule (Litinski 2019,
  Eq. 11), with the cheapest of Litinski's three data blocks. The time per
  state includes discarded distillation attempts. Shor-like example at 0.1% on
  trapped ions, with the next item: partial QEC 6,534 to 17,100 qubits, full
  fault tolerance 12,150 to 33,516.
- **Error-rate convention.** Published error rates are usually average gate
  infidelities; the threshold fits use a depolarizing probability, 1.25 times
  larger. Profiles now convert (`HardwareProfile.error_metric`,
  `p_depolarizing`). IonQ Forte's published value is a process infidelity: its
  profile is not scaled, and its calibration file is now stored as average
  infidelity.
- **Reliability without encoding.** For concentrated outputs the metric was the
  chance of landing on an allowed bitstring, which noise inside a large support
  does not lower: a scrambled 5-qubit circuit scored 0.99. It is now
  `simulate.distribution_quality`. The old number is still reported as
  `output_support_probability`.
- ZNE shot estimates account for the success probability of random bitstrings.

### Changed

- `estimate_ftqc` and `best_within_budget` take `p_phys` as a depolarizing
  probability. Multiply an average gate infidelity by 1.25, or use
  `resources.stim_error_rate`.
- Results gain `dataBlock`, `tile_cycles` and `failure_bound`. The metric name
  `output_support` is now `output_distribution`, and
  `ideal_output_support_hit_fraction` is `output_distribution_quality`.
- `paper/v2`, the case studies, the figures and the READMEs use the corrected
  model.

### Added

- `research/qec/validate_large_distance.py`: 44 simulated memories at distances
  13 to 21, outside the fits. The fitted model is close, and pessimistic as the
  distance grows.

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
