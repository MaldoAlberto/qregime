# Case studies: 2026 hardware results through qregime and Deltakit

Two experiments published in October 2026, rebuilt with Deltakit and fed
into qregime's regime decision:

1. **IBM Nighthawk r2 surface-code memory** (Kan et al., [arXiv:2610.23840](https://arxiv.org/abs/2610.23840)).
2. **Magic state cultivation on Google Willow** (Rosenfeld, Gidney, Satzinger et al.,
   [arXiv:2512.13908](https://arxiv.org/abs/2512.13908); *Science*, 15 Oct 2026).

Neither paper releases its circuits or raw data. Both are rebuilt here from
the numbers the papers state; each input below says where it comes from.

| Script | Writes |
|---|---|
| [`ibm_nighthawk_2026.py`](ibm_nighthawk_2026.py) | `ibm_nighthawk_2026_results.json` (Deltakit memories, about 6 min) |
| [`ibm_nighthawk_2026_projection.py`](ibm_nighthawk_2026_projection.py) | `ibm_nighthawk_2026_projection.json` (qregime, seconds) |
| [`google_cultivation_2026.py`](google_cultivation_2026.py) | `google_cultivation_2026_results.json` (qregime + Deltakit, under 1 min) |
| [`published_lambda_2026.py`](published_lambda_2026.py) | `published_lambda_2026_results.json` (five processors, about 15 s; see [`PUBLISHED_LAMBDA.md`](PUBLISHED_LAMBDA.md)) |
| [`benchmark_counts.py`](benchmark_counts.py), [`decision_flips_2026.py`](decision_flips_2026.py) | `benchmark_counts.json`, `decision_flips_2026_results.json` (75 QASMBench circuits; see [`DECISION_FLIPS.md`](DECISION_FLIPS.md)) |
| [`decoder_effect_2026.py`](decoder_effect_2026.py) | `decoder_effect_2026_results.json` (Sycamore and Harvard raw data, not included; seconds) |
| [`calibrated_qec.py`](calibrated_qec.py) | `calibrated_qec_results.json` (Deltakit + Stim + PyMatching on qregime calibrations, about 14 min) |
| [`synthesis_tcount_2026.py`](synthesis_tcount_2026.py) | `synthesis_tcount_2026_results.json` (pyzx vs synthesis-aware T-count on the example circuits, about 3 min) |
| [`vendor_synthesis_2026.py`](vendor_synthesis_2026.py) | `vendor_synthesis_2026_results.json` (Haiqu `clifford_t_synthesis`; needs `HAIQU_API_KEY`, not yet run) |

The circuit used for the projections is qregime's flagship circuit:
16 logical qubits, 1% error budget. Its T-count is an estimated 66,313 once
its 1,008 rotations are synthesized (total error 1e-3, fitted mean cost).
Results for 3,930, pyzx's count with one T per rotation, are kept only to
compare with older figures. The projections use the fitted estimate; exact
per-angle counts need `--synthesis-method gridsynth`. Reliabilities do not
include the synthesis error. See
[`../comparison/VENDOR_TOOLS_2026.md`](../comparison/VENDOR_TOOLS_2026.md).

Both projections were recalculated in December 2026 with the corrected model:
logical errors in both bases, and distillation errors charged to the budget.

## 1. IBM Nighthawk r2: the model does not reproduce the hardware

### What the paper measured

Rotated surface-code memories on `ibm_phoenix` (120 qubits, square lattice),
other distance fixed at 3, fit over 3-13 rounds, exact maximum-likelihood
decoding:

| | d=3 | d=6 | Λ |
|---|---|---|---|
| Z memory, error per round | 0.526% | 0.244% | 1.68 [1.57, 1.81] |
| X memory, error per round | 0.523% | 0.220% | 1.85 [1.71, 2.00] |

### The rebuilt experiment

Deltakit `PhysicalNoise` with the paper's median calibration for the
distance-scaling day (Appendix B1, Table 1): CZ error 1.6×10⁻³, √X error
2.1×10⁻⁴, `measure_2` error 0.46%, T1 = 184 µs, T2 = 162 µs. The paper's
timings (Methods .1) are used: CZ 68 ns, 1q gates 40 ns, readout 1.14 µs
with fused reset. Gate noise is depolarizing, matched to the average gate
error. Idles get Pauli-twirled T1/T2 noise. The same rounds (3, 5, 9, 13)
and the same per-round fit are used. Decoding is MWPM (PyMatching).

| | d=3 | d=6 | Λ |
|---|---|---|---|
| Simulated Z memory, echo | 0.266% | 0.0142% | 7.1 |
| Simulated X memory, echo | 0.291% | 0.0170% | 6.6 |
| **Measured, Z** | **0.526%** | **0.244%** | **1.68** |

The calibration-derived model is about 2 times too optimistic at d=3 and
about 4 times too optimistic in Λ.

### No uniformly worse device explains it

Every error probability is scaled by k, and T1 and T2 are divided by k
(Z memory, echo):

| k | ε, d=3 | ε, d=6 | Λ |
|---|---|---|---|
| 1.0 | 0.256% | 0.0134% | 7.13 |
| 1.5 | 0.583% | 0.0548% | 4.84 |
| 2.0 | 0.960% | 0.142% | 3.58 |
| 2.5 | 1.443% | 0.287% | 2.94 |
| 3.0 | 1.949% | 0.501% | 2.47 |
| **measured** | **0.526%** | **0.244%** | **1.68** |

- Matching the measured d=3 error takes k ≈ 1.45, which still predicts Λ ≈ 5.
- Bringing Λ down toward 1.7 takes k > 3, which predicts a d=3 error about
  4 times higher than measured.
- Both cannot hold at once, so the gap is not a worse average device. It is
  errors that do not shrink with distance: correlated errors, leakage,
  drift, or a few bad qubits. The paper reports detector correlations that
  build up over long memories and calibration tails up to 9.4% CZ error.
- The paper decodes with exact ML, this study with MWPM. The paper reports
  ML failing 0.69-0.86 times as often as MWPM. Correcting for that moves
  the measured d=3 point to about 0.61-0.76%, and the conclusion stands.

### What it means for a real circuit

Flagship circuit at p = 1.6×10⁻³ (`ibm_nighthawk_2026_projection.py`). "Best
within 1M qubits" is the reliability of the best partial-QEC point:

| Model | Full fault tolerance, T = 66,313 | Best within 1M qubits | Same, T = 3,930 |
|---|---|---|---|
| qregime SI1000 (default superconducting model) | infeasible up to d=51; needs d=55 | 0.94 (d=51) | d=49, 182,476 qubits; 1.00 |
| Deltakit, median calibration | d=27, 295,974 qubits | 1.00 | d=21, 33,516 qubits; 1.00 |
| **Measured Λ (ML decoding)** | **infeasible up to d=51; needs d=85** | **5×10⁻¹⁵ (d=51)** | infeasible, needs d=73; 0.14 |
| Measured Λ, low end of both intervals | infeasible up to d=51; needs d=97 | 2×10⁻⁷⁵ (d=51) | infeasible, needs d=85; 4×10⁻⁵ |
| Measured Λ, high end of both intervals | infeasible up to d=51; needs d=75 | 0.004 (d=51) | infeasible, needs d=65; 0.72 |

"Needs d" is the distance at which logical errors alone fit the 1% budget. At
d=85 the data block takes 390,150 qubits, before any factory. All rows count
routing space and the errors during the wait for T states, and read the
published 0.16% as average gate infidelity (0.2% depolarizing). Version 0.2.0
did neither, and gave 0.29 for the measured Λ within 1M qubits.

- With T = 66,313 the measured Λ misses the 50% target at every point of its
  published interval. With T = 3,930 the interval runs from 4×10⁻⁵ to 0.72,
  across the target. No single number should be quoted without that range.
- The measured rows use the measured Z and X memories directly. The earlier
  version fitted the Z memory to a threshold formula, which was off by up to
  2.3 times, and ignored X.
- These rows extrapolate from d = 3-6 to d = 51 with the other distance fixed
  at 3. At other distance 5 the paper reports only Λ = 1.37 (Z) and 1.03 (X),
  and the distance advantage weakens over memories of up to 150 rounds. Even
  the low row is therefore optimistic. With Λ = 1.03, more distance barely
  helps.
- **Lesson for qregime:** a threshold fitted to a standard noise model
  (SI1000) or to median calibration can understate the cost on real
  hardware severely. Where a measured Λ exists, it should drive the estimate,
  with its interval.

## 2. Google Willow: cultivated T states for a real circuit

### What the paper measured

A |T⟩ state grown in a distance-3 color code on Willow, using 12-14 qubits:

| Quantity | Value |
|---|---|
| T-state error, with cultivation | 1(1)×10⁻⁴ (upper bound) |
| Injection only, no cultivation | 4.4(2)×10⁻³ |
| Attempts kept | 8% |
| Simulation noise in the paper | SI1000, p = 2.3×10⁻³ |
| Expected scaling | error ∝ p³ |

### Is 10⁻⁴ enough for the flagship circuit?

| Question | T = 66,313 | T = 3,930 |
|---|---|---|
| T error needed (1% budget, all spent on T states) | 1.5×10⁻⁷, 663 times below the measured bound | 2.5×10⁻⁶, 39 times below |
| Circuit success from T errors alone at 10⁻⁴ | **0.13%**: fails the 50% target | 67.5% |
| p for cultivation alone to reach the needed error (p³ scaling) | 2.6×10⁻⁴, 8.7 times below today's 2.3×10⁻³ | 6.8×10⁻⁴, 3.4 times below |
| One 15-to-1 round on cultivated inputs (35 ε³) | 3.5×10⁻¹¹, far below the need | same |
| Expected attempts per accepted state | 12.5 | same |
| qregime FTQC at p = 2.3×10⁻³ (SI1000 fit) | **infeasible up to d=51**; needs d=69 | **infeasible up to d=51**; needs d=59 |

- With T = 3,930, T errors alone would let today's cultivated states pass the
  50% target without distillation. With T = 66,313 they do not.
- At p = 2.3×10⁻³ the surface code itself is also a bottleneck
  (p/p_th = 0.57): the data block alone would take 257,094 qubits at d=69.
- Cultivation followed by one distillation round meets the T requirement, if
  the distillation circuit itself adds no error.

### Can cultivation replace the factory?

At p = 10⁻³ there are published simulations of cultivation grown to a full
surface code: error 2.66×10⁻⁶ at 10⁴ qubit-rounds per state under SI1000
([arXiv:2611.41716](https://arxiv.org/abs/2611.41716), Appendix F). Cheapest
partial QEC for the flagship circuit with one source of T states, SI1000 fit,
with qregime's own schedule and layouts:

| T-state source | 50% target, T = 66,313 | 99% target, T = 66,313 | 50% target, T = 3,930 |
|---|---|---|---|
| 15-to-1 (11 tiles) | d=23, 40,204 qubits | d=29, 63,916 qubits | d=17, 21,964 qubits |
| Cultivation (1 patch) | **d=21, 24,696 qubits** | not reachable | d=17, 16,184 qubits |

- At the 50% target, one cultivation patch in place of the factory saves 39%
  of the qubits. T errors alone then cap the reliability at 84%, so
  cultivation at this error cannot reach 99%.
- One state takes 10⁴ qubit-rounds, retries included, or about 1.5 d rounds on
  one d=15 patch, against 11 d for 15-to-1. The data block then sets the pace:
  its compact layout needs up to 9 d per T state.
- Under uniform depolarizing noise at the same p, fault distance 5 reaches
  2×10⁻⁹ while discarding 99% of attempts
  ([arXiv:2409.17595](https://arxiv.org/abs/2409.17595)), enough for the 99%
  target. It is not in the table because its noise model differs from the
  SI1000 fit.
- None of this applies at today's p = 2.3×10⁻³. The same paper reports that
  cultivation is extremely sensitive to p: at 2×10⁻³, fault distance 5 needs
  1,000 attempts per state to match fault distance 3 with 20.
- Not modeled: variation in the time per state and the space to store states.
  qregime itself still charges 15-to-1 or 225-to-1; cultivation exists only in
  this case study.

### Deltakit: how much can leakage cost?

Distance-5 surface-code memory, 5 rounds, Deltakit `SI1000Noise` at the
paper's p = 2.3×10⁻³, with the leakage parameter `pL`:

| pL | P_L (5 rounds) | Factor vs. no leakage |
|---|---|---|
| 0 | 1.09% | 1.0 |
| 1×10⁻⁴ | 1.42% | 1.3 |
| 3×10⁻⁴ | 2.04% | 1.9 |
| 1×10⁻³ | 4.49% | 4.1 |
| 2.3×10⁻³ | 10.31% | 9.5 |

The paper says the distance-5 graft performed worse than simulated and that
leakage, absent from its model, may explain it. Its supplement puts the
logical error rate of the grafted memory at about seven times the simulated
one, and names population leakage as the likely main cause. In
Deltakit, a leakage rate of about 1.5×10⁻³, comparable to p, produces a
factor of that size. Leakage is a plausible cause, not a demonstrated one.

## 3. Are qregime's per-qubit calibrations realistic for QEC?

qregime's device calibrations agree with each vendor's own noise simulator
within 0.005 on small circuits (`docs/calibrations.md`). Section 1 showed
that a *median* calibration is about 4 times too optimistic in Lambda.
[`calibrated_qec.py`](calibrated_qec.py) asks whether per-qubit data
closes that gap. It builds Z-memory surface codes with Deltakit, places
them on the device's real qubits with qregime's noise-aware layout, adds
circuit noise qubit by qubit from the calibration (gate depolarizing
matched to each gate's average error, readout flips, Pauli-twirled T1/T2
idling for each layer's duration), and decodes with MWPM over 3, 5, 9 and
13 rounds.

| Device (calibration) | Median model | Per-qubit | Per-qubit + coherent CZ error | Measured |
|---|---|---|---|---|
| Google Willow (`google_willow`, 2024-08-16), d = 3, 5, 7 | 2.24 | 1.78 | 1.47 | 2.14 ± 0.02 (spec sheet, neural-network decoder) |
| IBM Nighthawk (`ibm_miami`, 2026-04-17), d = 3, 6 | 4.09 | 3.03 | n/a | 1.68 (ibm_phoenix, exact ML decoder) |

Error per round (per-qubit model): Willow 0.57%, 0.38%, 0.18% at d = 3,
5, 7; Nighthawk 0.62% and 0.12% at d = 3 and 6.

What this shows:

- **IBM: per-qubit data moves the prediction the right way but not far
  enough.** Lambda falls from 4.1 to 3.0; the measured 1.68 is still well
  below. In log terms the per-qubit tails explain about a third of the gap
  between the median model and the measurement. The rest is what section 1
  pointed to: leakage, correlated errors, drift. Caveat: `ibm_miami` is
  another Nighthawk than the measured `ibm_phoenix` (no public snapshot),
  with a worse median CZ error (3.0e-3 vs 1.6e-3).
- **Google: the per-qubit model is pessimistic, not optimistic.** It gives
  1.78 against a measured 2.14, and adding Google's coherent CZ error as
  Pauli noise lowers it to 1.47. Likely reasons: the 2024-08-16 snapshot
  may not be the chip or day of the measured experiment; d = 7 uses 97 of
  the 105 qubits, so bad qubits cannot be avoided; MWPM decodes worse than
  Google's neural-network decoder; no dynamical decoupling during
  measurement; Pauli-twirling a coherent error that the hardware partly
  calibrates away. The median model's 2.24 matches the measurement, but
  for the wrong reasons.
- **So for QEC the calibrations give Lambda within a factor of about 2 of
  the measurement, in either direction.** That is useful for choosing
  between devices and for an order-of-magnitude cost, not as a bound. For
  QEC cost, a measured Lambda should replace the calibration-derived one
  whenever one exists (as section 1 does).

## Caveats

- Both experiments are rebuilt from published numbers, not from released
  circuits. The IBM schedule follows the paper's description, but the exact
  gate order is only in a figure that was not read.
- IBM calibration values are medians. The device has wide per-qubit tails,
  and a uniform noise model cannot represent them.
- Deltakit sampling is unseeded; reruns agree within the sampling error.
- The Google numbers are upper bounds with large relative uncertainty
  (1(1)×10⁻⁴).

## Sources

- S. Kan et al., "Demonstration of Logical Error Suppression in a Surface Code Memory on a Cloud-Accessible IBM Superconducting Processor", [arXiv:2610.23840](https://arxiv.org/abs/2610.23840) (16 Oct 2026).
- Rosenfeld, Gidney, Satzinger et al., "Magic state cultivation on a superconducting quantum processor", [arXiv:2512.13908](https://arxiv.org/abs/2512.13908); *Science* (15 Oct 2026).
- C. Gidney, N. Shutty, C. Jones, "Magic state cultivation: growing T states as cheap as CNOT gates", [arXiv:2409.17595](https://arxiv.org/abs/2409.17595).
- "Quantum computing at the MegaQuOp scale: lattice surgery resource estimates for a condensed matter application", [arXiv:2611.41716](https://arxiv.org/abs/2611.41716).
- D. Litinski, "A Game of Surface Codes", [arXiv:1808.02892](https://arxiv.org/abs/1808.02892) (15-to-1 factory cost).
- Deltakit leakage model: [arXiv:2411.10343](https://arxiv.org/abs/2411.10343).
