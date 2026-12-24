# qregime next to Haiqu and Q-CTRL's December 2026 tools

In the first week of December 2026 two middleware vendors released tools that
touch the same question qregime answers, *what does this circuit need to run
reliably?*:

- **Haiqu** (2026-12-01/02): the **Orqid** toolkit for early fault-tolerant
  applications, the open **QECX** code-exchange format, and, in `haiqu-sdk`
  1.8.2 (2026-11-27), `clifford_t_synthesis`, `qec_compile` and `qec_run`.
- **Q-CTRL** (2026-12-01): **Fire Opal FTQC**, whose first module is a
  Clifford+T synthesizer for Qiskit and CUDA-Q (claimed 3x fewer T gates than
  RSGridSynth); resource estimation, decoding and scheduling modules are
  announced for later. Boulder Opal (calibration) and Fire Opal (execution)
  were also unified into one workflow, live on Elevate Quantum's Q-PAC and on
  the cloud in December 2026.

This note compares what each does, says where they fit in a qregime workflow,
and reports the one change they prompted in qregime: a synthesis-aware T-count.

Sources: the vendors' announcements, and the public `haiqu-sdk` 1.8.2,
`fire-opal` 13.1.1 and `qecx` 0.0.2 packages on PyPI, read without being run.
No vendor service was called: both need an account and an API key. Vendor
performance claims below are the vendors' own and are not reproduced here.

## What each tool does

| | qregime | Haiqu (SDK 1.8.2, Orqid) | Q-CTRL (Fire Opal, Fire Opal FTQC) |
|---|---|---|---|
| Question answered | Which regime (QEM, partial QEC, FTQC) is cheapest for this circuit, on this hardware, at this budget? Or how large the gap is | How do I run this circuit better: data loading, compression, mitigation, QEC compilation and simulation | How do I run this circuit better: error suppression on today's devices; compilation to fault-tolerant gate sets |
| Where it runs | Locally, open source (Apache-2.0) | Haiqu cloud; every job, including `aer_simulator`, dispatches there | Q-CTRL cloud |
| Clifford+T synthesis | **T-count only** (new): gridsynth cost per rotation, fitted closed form or pygridsynth per angle | `clifford_t_synthesis`: GridSynth (precision target) or TRASYN (tensor-network U3 synthesis, arXiv:2503.15843, small T budgets); returns the circuit, T-count, T-depth, error bound | Fire Opal FTQC synthesizer (Qiskit, CUDA-Q); not exposed in the public `fire-opal` 13.1.1 client |
| QEC codes | Rotated surface code only, thresholds fitted per noise model with Deltakit | Code library (e.g. `color_488_d3`) plus custom codes as QECX files; `qec_compile` inserts EC cycles | Announced (architecture design, decoding), not released |
| Logical error rate | Closed-form surface-code model on fitted thresholds; Deltakit/Stim cross-checks in `research/` | `qec_run`: Stim sampling under a `p1q/p2q/p_meas` noise model, decoders pymatching, tesseract, bposd, chromobius | Announced (decoding, simulation) |
| Resource estimate (physical qubits, runtime, factories) | Yes: code distance, Litinski factories, partial-QEC sweep, budget staircase | No FTQC resource estimate in the SDK (only gate estimates for data loading) | Announced, not released |
| Error mitigation | Cost model (ZNE shots) and simulated ZNE bias on vendor calibrations | Runs mitigation on hardware (`haiqu.run(..., use_mitigation=True)`) | Runs error suppression on hardware (Fire Opal `execute`) |
| Hardware calibrations | 12 vendor-neutral calibration files (IBM, Google, Quantinuum, IQM, IonQ) | Device objects for IBM, IQM, AWS backends | Boulder Opal characterizes and recalibrates the device itself |

The overlap is small. Haiqu and Q-CTRL *execute*: they change the circuit or
the device so it runs better. qregime *decides*: it says which regime to
pay for before anything runs, and it does not execute anything. Each vendor
tool is a candidate implementation of one of the regimes qregime chooses
between.

## Where they fit in the workflow

```
            circuit (QASM)
                 |
        qregime decide  -----------------------------  GAP: report how far short,
                 |                                      stop before spending QPU time
     +-----------+------------------+
     |           |                  |
    QEM     partial QEC            FTQC
     |           |                  |
 Fire Opal    Haiqu qec_compile   Haiqu clifford_t_synthesis
 execute /    + qec_run (QECX     or Fire Opal FTQC synthesizer
 Haiqu run    code, Stim noise)   -> T-count back into qregime
 mitigation   -> logical error    -> regime check with the real T-count
     |           rate back into
     |           qregime
     +-----------+------------------+
                 |
       measured reliability --> qregime decide --qem-success-fraction
```

Three hand-offs make the loop concrete:

1. **qregime -> Fire Opal / Haiqu (QEM branch).** When qregime picks QEM,
   it also reports the ZNE shot cost. Running the same circuit through Fire
   Opal or Haiqu mitigation and passing the measured success fraction back
   (`qem_success_fraction=`) replaces qregime's simulated reliability with a
   measured one.
2. **Synthesizer -> qregime (FTQC branch).** qregime's FTQC estimate scales
   with the T-count. A vendor synthesizer gives the T-count the machine would
   actually execute; qregime turns it into code distance, qubits, runtime and
   a regime. `research/case_studies/vendor_synthesis_2026.py` does this for
   Haiqu once an API key is set.
3. **Haiqu `qec_run` -> qregime (partial QEC branch).** qregime's partial-QEC
   sweep rests on a surface-code model. `qec_run` simulates the compiled
   logical circuit itself, with other codes (color, custom QECX), and returns
   a logical error rate to test that model against.

## The change this prompted: synthesis-aware T-count

Reading Haiqu's `clifford_t_synthesis` made a qregime gap obvious. qregime
took its T-count from pyzx, which counts every non-Clifford phase as one T
gate. An arbitrary rotation such as `rz(0.3)` is not a T gate: gridsynth
needs `3.037 log2(1/eps) + 2.32` T gates for it (fitted on pygridsynth,
`research/synthesis/fit_gridsynth.py`; 32 at eps = 1e-3, 104 at 1e-10).
Every FTQC estimate for a circuit with rotations was too low.

`qregime.synthesis` now splits exact T gates from rotations. It charges
each rotation its gridsynth T-count, with a total synthesis error (default
1e-3) split evenly across rotations, the same convention as Haiqu's
`total_precision_tolerance`. `decide_regime` uses this T-count for the FTQC
and partial-QEC estimates and reports the breakdown under
`report["synthesis"]`. `synthesis_error=None` restores the old count. The
technique recommender keeps pyzx's count, which its rules were calibrated
on.

Results on the 7 example circuits (`research/case_studies/synthesis_tcount_2026.py`,
total synthesis error 1e-3; FTQC estimate with each profile's noise fit):

| Circuit | Rotations | Exact T | T (pyzx) | T (synthesis) | T (gridsynth per angle) | Helios d, qubits | Heron d, qubits |
|---|---|---|---|---|---|---|---|
| `adder8.qasm` | 0 | 112 | 112 | 112 | 112 | 13→13, 13,858→13,858 | 29→29, 68,962→68,962 |
| `grover.qasm` | 84 | 88 | 172 | 4,456 | 4,288 | 11→15, 5,324→9,900 | 29→37, 37,004→60,236 |
| `kicked_ising_analog_16q.qasm` | 124 | 0 | 124 | 6,660 | 6,440 | 13→15, 12,844→17,100 | 29→39, 63,916→115,596 |
| `qaoa_farm.qasm` | 56 | 0 | 56 | 2,813 | 2,800 | 11→15, 9,680→18,000 | 27→37, 58,320→109,520 |
| `qft10.qasm` | 108 | 27 | 135 | 5,762 | 5,691 | 11→15, 7,018→13,050 | 29→37, 48,778→79,402 |
| `shor_like_sequential.qasm` | 1,008 | 2,922 | 3,930 | 66,313 | 65,418 | 15→19, 17,100→27,436 | 37→47, 104,044→896,854 |
| `vqe_ansatz.qasm` | 48 | 0 | 48 | 2,379 | 2,394 | 11→15, 6,292→11,700 | 27→35, 37,908→63,700 |

What it shows:

- T-counts grow 17-54x on every circuit with rotations; the closed form is
  within 0.6-3.9% of running gridsynth on each angle.
- Code distance grows by 2-8 and physical qubits by 1.4-2.6x; runtime grows
  with the T-count.
- **The regime decision does not change on these circuits at budgets of
  10^4-10^6 qubits.** Six of seven meet the 50% reliability target with QEM,
  so FTQC cost never decides. The seventh, the flagship
  `shor_like_sequential`, needs error correction: its minimum FTQC budget
  moves from 6,534 to 9,126 qubits on Helios and from 28,566 to 39,366 on
  Heron. Any budget in between now gets a different answer.
- On the flagship at 0.1% (trapped ion), partial QEC costs 6,534 qubits
  (d=11, 89% reliability) against 12,150 for full fault tolerance (d=15),
  not 2,646 against 6,534.

## Limits of this comparison

- No vendor service was run. The Haiqu adapter
  (`research/case_studies/vendor_synthesis_2026.py`) is written from the SDK
  1.8.2 docstrings and is untested against the live service. Q-CTRL's
  synthesizer has no public client API yet.
- qregime's synthesis cost is per-rotation gridsynth. TRASYN and Q-CTRL's
  synthesizer report fewer T gates per rotation; with them qregime's FTQC
  estimate is conservative, by up to the vendor's claimed factor.
- The FTQC runtime uses a 50 ns two-qubit gate time for every profile
  (`resources.py`), so trapped-ion runtimes are too short by about three
  orders of magnitude. The physical-qubit counts do not depend on it.
- `qecx` 0.0.2 on PyPI is a pre-alpha placeholder (132 lines, one example
  component). The QECX format is in use inside `haiqu-sdk` (`qec_compile`
  accepts `.qecx` files), but no public spec or reader was found to export
  qregime's surface code to it.

## Next steps

1. With a Haiqu API key: run `vendor_synthesis_2026.py`, and add the TRASYN
   T-counts as a `synthesis_method` if they are consistently lower.
2. With Haiqu `qec_run`: simulate the flagship circuit compiled to a
   surface code at d = 3-7 and compare its logical error rate with
   qregime's partial-QEC model.
3. When Q-CTRL publishes the synthesizer's client API, add it to the same
   script.
4. Regenerate the paper figures and the 2026 case-study projections, which
   still use pyzx's 3,930.
