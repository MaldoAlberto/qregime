# qregime

**QEM, QEC or FTQC? A validated, open decision layer for quantum circuits.**

[![CI](https://github.com/MaldoAlberto/qregime/actions/workflows/ci.yml/badge.svg)](https://github.com/MaldoAlberto/qregime/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/MaldoAlberto/qregime/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://github.com/MaldoAlberto/qregime/blob/main/pyproject.toml)
[![Paper](https://img.shields.io/badge/paper-PDF-lightgrey.svg)](https://github.com/MaldoAlberto/qregime/blob/main/paper/v2/qregime_v2.pdf)

Before you run a quantum circuit, someone has to decide how errors will be
handled: **mitigate** them on raw physical qubits (QEM), **correct** them with a
small code (partial QEC), or pay for **full fault tolerance** (FTQC). That choice
decides whether you need 16 physical qubits or 30,000, and in practice it is
usually made by rule of thumb.

`qregime` makes it explicit. Give it an OpenQASM 2 circuit and a hardware
profile, and it tells you:

- which **circuit-reduction techniques** are worth trying first (and when one
  is not expected to help);
- what **full fault tolerance** would cost, in physical qubits and runtime;
- the **best reliability reachable with the qubits you actually have**, as a
  confidence quartile instead of a pass/fail bit;
- which **regime** is the cheapest that meets your reliability target -- or, if
  none does, **how large the gap is**.

```console
$ qregime decide examples/circuits/shor_like_sequential.qasm

Circuit   examples/circuits/shor_like_sequential.qasm
          16 qubits, 28618 gates, T-count 3930
          1008 rotations + 2922 exact T gates -> estimated 66,313 T (9.9e-07 per rotation)
Hardware  Superconducting (IBM heavy-hex)  (p_2q = 0.0032, noise model si1000)
Budget    1,121 physical qubits, reliability target 50%

Techniques worth trying:
  [yes ] rzz_gate_teleportation
  [yes ] zx_calculus_tcount_reduction
  [yes ] measurement_based_uncomputation
  [no  ] bounded_qcp_mid_circuit_measurement
  [WARN] possible_classical_shortcut

Regime comparison:
  QEM           16 qubits   reliability 0.0%   (calibrated_simulation (ibm_torino: native gates, idle and readout errors; output distribution; 16 trajectories, +/-0.000))
  pQEC  does not meet the target within the budget
  FTQC  not feasible: no code distance up to d=501 meets the logical error budget (p_2q is too close to the fitted threshold)

=> Regime: GAP
   QEM falls short by 50.0% reliability; FTQC is not feasible.
   Best reachable within budget: d=3, reliability 0.0% (quartile 1, low).
   FTQC across noise models: sd6 infeasible, si1000 infeasible, toy infeasible.
   Warning: p_2q is above half of at least one fitted threshold; the noise model, not the fit, dominates the uncertainty.
   Advisory: low treewidth and low entanglement -- check for a classical tensor-network shortcut before spending quantum resources.
```

"GAP" is a real answer, not an error. Under realistic superconducting noise
(SI1000), a two-qubit error rate of 0.32% sits at the threshold, so no
surface-code distance helps this circuit. How much better
would the hardware have to be? Sweeping the error rate answers that:

![Physical qubits needed vs. two-qubit error rate](https://raw.githubusercontent.com/MaldoAlberto/qregime/main/docs/error_rate_sweep.png)

Partial QEC starts to work below ~0.18%, full fault tolerance below ~0.14%, and
they get affordable (under 20,000 qubits) only below ~0.05% and ~0.03%.

On trapped-ion hardware at 0.1% the same circuit is within reach, and sweeping
the qubit budget shows what each extra qubit buys:

![Best reachable reliability vs. physical-qubit budget](https://raw.githubusercontent.com/MaldoAlberto/qregime/main/docs/budget_staircase.png)

Partial error correction reaches 58% reliability at 17,100 physical qubits (d=15),
51% of the cost of full fault tolerance (33,516 at d=21). Both include the routing
space and the errors that build up while the data waits for T states; version 0.2.0
left those out and gave 6,534 and 12,150.

These estimates use a fitted mean T cost for synthesizing the circuit's 1,008
arbitrary-angle rotations into Clifford+T (estimated 66,313 T at total
synthesis error 1e-3), not one T per rotation as pyzx's count does (3,930).
The formula is an estimate; `--synthesis-method gridsynth` counts each angle
directly. See
`qregime.synthesis` and `research/case_studies/synthesis_tcount_2026.py`. The
first paper's figures predate this correction and use 3,930; they also count logical
errors in one basis only, about half the rate used here (checked with Stim in
`research/qec/validate_partial_qec.py`). On 99.99%-fidelity
hardware the same circuit needs no error correction at all (see the
[tutorial](https://github.com/MaldoAlberto/qregime/blob/main/tutorial/qregime_tutorial_v2.ipynb)).

## Quickstart

```bash
pip install git+https://github.com/MaldoAlberto/qregime.git
qregime hardware                                  # list hardware profiles
qregime decide my_circuit.qasm --hardware trapped_ion_quantinuum_h2 --budget 5000
```

```python
import qregime

r = qregime.decide_regime("my_circuit.qasm", hardware="superconductor_ibm",
                          physical_qubit_budget=1121, reliability_target=0.5)
print(r["regime"], r["cost_physical_qubits"])
# up to 20 qubits, the QEM reliability comes from a simulation on the
# profile's device calibration (IBM Heron and Nighthawk 2026, Google Willow,
# IQM Garnet and Emerald, Quantinuum Helios and H2-2, IonQ Forte) or your own
# JSON file: exact up to 10 qubits, quantum trajectories above. Broad outputs
# (VQE, QAOA) use a mirror estimate. See docs/calibrations.md.
# use_calibration=False keeps the depolarizing model.
print(r["qem"]["mitigation"]["total_shots"])         # shots ZNE needs for +/-0.01
qregime.decide_regime("small.qasm", calibration="my_device.json")
# ZNE bias on the device calibration (<= 10 qubits, concentrated output)
qregime.decide_regime("small.qasm", simulate_mitigation=True)["qem"]["mitigation"]["simulated"]

qregime.recommend("my_circuit.qasm")                 # which reductions to try
qregime.estimate_ftqc(16, tcount=66_313, p_phys=0.001,  # synthesized T-count
                      noise_model="toy")
qregime.estimate_ftqc(100, 10**6, 0.001, noise_model="sd6",
                      t_supply="best")               # also parallel factories and cultivation
qregime.estimate_ftqc_band(16, 66_313, 0.001)        # same, under every noise model
qregime.best_within_budget(16, 66_313, 0.001, 5_000, # best point under a hard budget
                           noise_model="toy")
qregime.estimate_zne_cost(0.5, precision=0.01)       # ZNE shots from unmitigated reliability
```

If a surface-code memory was measured on your device, pass it. The two-qubit
error alone does not predict error suppression well: on five published
processors no single threshold fits
([details](https://github.com/MaldoAlberto/qregime/blob/main/research/case_studies/PUBLISHED_LAMBDA.md)).

```python
memory = qregime.MeasuredMemory(suppression=2.14,               # Lambda, per distance step of 2
                                logical_error_per_round=1.43e-3, distance=7)
qregime.decide_regime("my_circuit.qasm", measured_memory=memory,
                      physical_qubit_budget=1_000_000)
```

Five published measurements are included, with their sources, in
`qregime.PUBLISHED_MEMORIES`: `measured_memory="google_willow"`, or
`--measured-memory google_willow` in the CLI. The `superconductor_google_willow`
profile uses its own by default; `noise_model="si1000"` (`--noise-model si1000`)
goes back to the fitted model.

The result extrapolates the measured suppression to larger distances and
assumes that both logical bases fail equally. Pass the uncertainty as
`suppression_interval=(low, high)` to check the decision at both ends.

`report["robustness"]` says whether the regime depends on the error model. It
repeats the decision with every fitted noise model, with the 1% threshold that
Azure and Qualtran use, and with the memory published for the processor, if
any. Agreement does not prove the decision right: all of them are models, and
the QEM reliability is the same in each.

`qem.reliability_metric` identifies what the returned QEM fraction measures;
for example, `output_distribution_quality` compares output distributions (1 =
ideal, 0 = random bitstrings) and is not a task-specific success probability. FTQC runtime is a conservative serial
schedule. `decide_regime` takes the two-qubit duration from the device
calibration and reports no runtime when there is none in seconds (Quantinuum);
`estimate_ftqc` defaults to a generic 50 ns. Pass `two_qubit_gate_time_s=` to
either to set it. Magic-state distillation errors are charged to the error
budget, with a second distillation level when one is not enough. Layout,
feed-forward, measurement time and ion transport are still excluded.

**What a `QEM` answer means.** Enough of the ideal signal survives the noise to
meet the reliability target within the budget. It does not promise that the
final answer is accurate enough for your problem. In
`examples/use_cases.py`, nine of ten small runs get `QEM` with the default 50%
target, but only five of those nine meet the tolerance of their problem. Check
your own tolerance, or raise `reliability_target`.

Then work through **[the updated tutorial](https://github.com/MaldoAlberto/qregime/blob/main/tutorial/qregime_tutorial_v2.ipynb)**
for the full analysis with current synthesis estimates, or run
`python examples/demo.py` for a one-screen comparison of six circuits.
The examples that draw figures (`budget_staircase.py`, `error_rate_sweep.py`,
`zne_calibrated.py`) also need `pip install matplotlib`.
`python examples/use_cases.py` checks finance, materials, chemistry, pricing and search
demos against exact answers, and prices four problems of useful size.

## What is behind the numbers

Every number the tool reports comes from code in this repository that you can
rerun, not from a vendor service.

| Result | Evidence |
|---|---|
| Surface-code threshold fitted per noise model from our own simulations: 0.40% (SI1000, superconducting), 0.85% (cheap idles, trapped ion), 0.65% (SD6, native CX) | Deltakit rotated planar code + PyMatching, `research/qec/fit_threshold_deltakit.py`; cross-checked against Stim in `examples/deltakit_crosscheck.py` |
| **Proposition 1 (corrected December 2026):** phase-gadget fusion, the step pyzx's `full_reduce` uses to lower T-count, removes nothing from one layer of $Z_aZ_b$ rotations on distinct pairs with non-Clifford angles (QAOA cost layers, Ising Trotter steps) | Fusion needs two gadgets on the same parity, and distinct pairs have distinct parities. `full_reduce` left the count unchanged on 24/24 QAOA instances, a circuit derived from IBM's 2023 utility experiment, and the random layers in `tests/test_proposition1.py`. The first paper omits the angle condition. This is not a limit on every method: with T angles on all pairs of 5 qubits, 10 T gates can be replaced by 5 |
| **Proposition 3 (proved):** the best reliability reachable under a budget can never decrease as the budget grows, so the sweep above is provably optimal | Proof in both papers; checked numerically in `tests/test_proposition3.py` |
| Partial QEC reaches the same reliability bar at ~51% of the qubits of full fault tolerance on the flagship circuit (trapped ion, 0.1%) | 17,100 vs 33,516 physical qubits, with the synthesis-aware T-count and routing space (`paper/v2/make_results.py`) |
| Synthesis-aware T-count: each arbitrary rotation costs its gridsynth T-count, `3.037 log2(1/eps) + 2.32`, not one T | Fit on pygridsynth, `research/synthesis/fit_gridsynth.py` (max residual 0.7 T, eps 1e-2 to 1e-12); within 0.6-3.9% of running gridsynth per angle on all 7 example circuits |
| On superconducting noise at 0.32%, no surface code helps the flagship circuit; partial QEC needs p_2q below ~0.18% and full fault tolerance below ~0.14% | `examples/error_rate_sweep.py` |
| Audit against theory and literature: 7 theory checks (closed-form distance, Lambda = p_th/p, monotonicity, Proposition 1, ...) and 7 literature checks (Fowler 2012, Gidney et al. 2021, Google Willow 2024, Litinski 2019) | `research/audit/literature_audit.py`: 14 PASS, 0 WARN, 0 FAIL |
| The technique recommender generalizes to circuits larger than it was calibrated on: 73.7% accuracy vs a 57.9% baseline on 19 unseen circuits of up to 32 qubits | `research/decision-layer/large_scale_*` |
| Cheap enough to run before dispatch: profiling + recommendations take 0.06-1 s on most reference circuits, 11.6 s on the heaviest | after fixing three scaling bugs found by our own stress test (44 s before) |

**And what did not work**, reported just as prominently:

- No structural predictor of "will ZX-calculus help?" beats the majority
  baseline on *unseen circuit families*. An 82.9% figure we first reported
  dropped to 70.4% (= baseline) under leave-one-family-out validation and was
  retracted; logistic regression and decision trees on eight features score
  62.2% and 52.0%. The same models score 94.7% on unseen *sizes* of known
  families: they generalize across scale, not across structure.
- Optimized QAOA at depth 1-3 never beat classical simulated annealing on any
  of 27 MaxCut instances.
- Dynamic circuits (mid-circuit measurement, reset, `if(c==k)`) work in
  `profile` and `decide_regime` only. Every conditional gate is counted as
  executed. Reliability is simulated exactly up to 10 qubits and 10 classical
  bits measured before the end (fewer for the largest circuits); beyond that
  it is a proxy. The reduction techniques and simulated ZNE do not cover them,
  and feed-forward and decoder latency are not modeled.

The current cost model, its validation and its limits are in **[the new paper](https://github.com/MaldoAlberto/qregime/blob/main/paper/v2/qregime_v2.pdf)**.
The [first paper](https://github.com/MaldoAlberto/qregime/blob/main/paper/paper_en.pdf) covers the reduction experiments and every
correction up to September 2026. Its QEC costs predate the corrected model.

## Why this is open source

1. **Decisions this expensive should be auditable.** Choosing a regime decides
   how much hardware to build, rent or wait for. Other open
   estimators exist, such as Azure's and Qualtran, and we
   [compare against them](https://github.com/MaldoAlberto/qregime/blob/main/research/comparison/EXTERNAL_ESTIMATORS.md). Here
   every threshold, formula and assumption is in the code, with its source,
   and can be challenged.
2. **Our main result is only credible if you can rerun it.** This project
   retracted its own numbers more than once after stricter validation. That
   discipline means nothing unless anyone can repeat the checks, on the same
   data, with the same code.
3. **Negative results save other people time.** "No cheap structural predictor
   generalizes to new circuit families" and "phase-gadget fusion does not
   help on diagonal cost layers" are rarely published, and they are exactly what
   the next person trying the same thing needs to know.
4. **Hardware-agnostic means anyone can plug in their device.** A hardware
   profile is three numbers. Open code lets every hardware team, lab or
   student evaluate their own device without asking permission.
5. **One independent researcher cannot finish this alone.** The limitations
   above are concrete, scoped problems. Open source is how they get solved.
6. **It stands on open source.** Qiskit, PyZX, Stim, PyMatching and NetworkX
   made it possible; this is our contribution back. qregime itself needs no
   quantum SDK: it reads OpenQASM 2 and simulates with numpy. Qiskit and
   Qiskit Aer are optional (`pip install "qregime[qiskit] @ git+https://github.com/MaldoAlberto/qregime.git"`) and only speed
   up noisy simulation of 11-20 qubit circuits.

## Contributing

Contributions of any size are welcome, from a typo to a new hardware profile.
Good places to start (details in [CONTRIBUTING.md](https://github.com/MaldoAlberto/qregime/blob/main/CONTRIBUTING.md)):

- add a hardware profile for a device you know, with its published source;
- a mechanism-based ZX-calculus predictor from phase-polynomial parities (the idea is in the first paper's discussion);
- validate partial QEC beyond single-patch memories: lattice surgery, factories, correlated errors;
- reduction techniques and error mitigation for dynamic circuits.

## Citing

If you use `qregime` or its results, please cite the [new paper](https://github.com/MaldoAlberto/qregime/blob/main/paper/v2/qregime_v2.pdf); GitHub's "Cite this
repository" button uses [CITATION.cff](https://github.com/MaldoAlberto/qregime/blob/main/CITATION.cff).

## Repository layout

```
src/qregime/     the installable package (public API in api.py, CLI in cli.py)
tutorial/        executed Jupyter tutorial
examples/        demo scripts and the reference QASM circuits
tests/           unit and regression tests, including the paper's numbers
paper/           the first paper; paper/v2/ has the current one and its script
research/        the raw research archive behind every number in the paper
docs/            figures and the dissemination kit
```

## License

[Apache 2.0](https://github.com/MaldoAlberto/qregime/blob/main/LICENSE), the same license as Qiskit, PyZX and Stim.
