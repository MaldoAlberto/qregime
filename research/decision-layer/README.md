# Decision layer: technique_advisor + pipeline_v2 (decide_regime)

- **`technique_advisor.py`**: profiles a circuit (interaction-graph degree,
  tcount_frac, candidate ancillas, trackable QCP fraction,
  spectral_sparsifiability) and recommends YES/NO/WARNING per technique.
  Current ZX-calculus rule (updated and corrected): exact filter tcount_frac==0
  -> NO; QAOA pattern (high maximum degree + moderate-to-high spectral
  sparsity) -> low-confidence WARNING; any other case -> YES by default. Honest
  accuracy (LOFO, 98 instances): 70.4%, identical to the trivial baseline --
  see `../benchmarks/README.md` for the full correction (an earlier version of
  this document quoted 82.9%, which was not reproduced).
- **`pipeline_v2.py`**: decides QEM vs FTQC by comparing the real QEM time
  (shot_time x 1/fidelity^2, with real error rates of a backend) with Azure
  QRE's runtime + qubit feasibility (FTQC). It already uses real hardware
  calibration -- it is not a pending gap. **New: STAGE 0**, see
  `layout_noise_search.py` below.
- **`ftqc_advisor.py` / `ftqc_resource_estimator.py`**: earlier / auxiliary
  version, kept for reference.

**Gap declared and already resolved in `../qec/`**: until now, everything about
FTQC went through Azure QRE as a resource estimator, never through an actual
simulation of an error-correcting code. That now exists in
`../qec/qec_surface_code_experiment.py`, and is already connected to
`pipeline_v2.py` (`cross_validate_logical_error_rate`).

## New: a fully own FTQC estimator, without depending on Azure QRE or NVIDIA

The question that motivated this: what can we do to create and evaluate
techniques without depending on a vendor's "expectations" (estimates) -- Azure
QRE is a semi-closed-box analytic model, not auditable in detail?

- **`fit_own_threshold_model.py`**: fits the STANDARD, public threshold model
  of surface codes (Fowler et al. 2012, `p_L(d) = A *
  (p_physical/p_th)^((d+1)/2)`) directly to our own 27 points measured with
  Stim+PyMatching (`../qec/qec_surface_code_results.json`) -- the FORMULA is
  public, the CONSTANTS (A, p_th) are ours, not copied from any paper or
  vendor. Honest finding during the fit: a first attempt on the full 27 points
  gave R^2=0.28 (bad) because for p_physical>=2% the logical error saturates at
  ~0.50 regardless of the distance (the "coin toss" regime, outside the scope
  of the model). Restricting the fit to p_physical<=1% (15 of 27 points,
  weighted by the binomial standard error of each point), the fit gives
  **p_th=0.740% +/- 0.009pp, A=0.0348, R^2=0.964** -- our own, reproducible,
  with its own uncertainty declared.
- **`open_resource_estimator.py`**: uses that fit + the EXACT count of physical
  qubits per logical qubit that our own Stim simulation already uses (empirical
  formula `2d^2+3d-1`, checked against `stim.Circuit.generated(...).num_qubits`
  for d=3,5,7,9,11) + a simplified, declared runtime model (T gates consumed
  sequentially, without optimizing magic-state factories as Litinski 2019
  does). Zero calls to Azure QRE or to any external service.
- **`cross_validate_three_way.py`**: compares, on the 4 reference circuits,
  THREE routes -- Azure QRE / our own estimator / actual Monte Carlo
  measurement at the distance each one chose. **Real finding, reported without
  softening**: the runtime agrees reasonably between Azure and our estimator
  (1.1x-2.1x on the 4 circuits tried), but the PHYSICAL QUBIT count differs
  strongly (24x-46x, Azure always larger). The most likely cause, declared
  explicitly: our estimator does NOT model magic-state distillation factories
  (which Azure QRE does include), so it systematically underestimates qubits --
  our estimator serves as an order-of-magnitude check of TIME, not as a
  replacement for Azure's qubit count, and the qubit-feasibility decision in
  `evaluate_circuit.py` still comes from Azure QRE for this reason, declared,
  not hidden.
- **`evaluate_circuit.py`**: the end-to-end tool -- somebody with a `.qasm`
  circuit passes it through here and gets (1) which reduction techniques are
  recommended, with their honest confidence, (2) the QEM vs FTQC decision with
  Azure QRE, (3) the three-way cross-check of our own estimator as an
  independent check, and (4) an explicit verdict of **"advantage with a real
  signal" vs "within estimation noise"**, with a simple, declared rule: if the
  QEM-vs-FTQC separation (>10x) is larger than the disagreement already
  measured between estimators (typically 1-3x in runtime), the regime
  conclusion survives that uncertainty; if not, it is honestly marked as noise,
  not as a finding. Tried on the 4 reference circuits with the real
  `p_physical` measured on FakeTorino: in all 4 cases, Azure QRE reports that
  FTQC **is not feasible in qubits** with a budget of `50 x backend_qubits` --
  the verdict in all 4 is "NO FTQC ADVANTAGE POSSIBLE TODAY", not because of a
  time difference but because of insufficient physical qubits with the
  reference hardware used.

## New: at what point CAN FTQC be applied? (`ftqc_crossover_sweep.py`)

The 4 reference circuits (T-count 56-135) never win with FTQC, not even with
perfect hardware -- but that does not answer the real question, which is AT
WHAT POINT this stops being so. A three-variable sweep was run on the same 4
real archetypes, scaled (same type of circuit, real T-count x10/x100/x1000, an
honest proxy for "a larger instance of the same algorithm"): hardware quality
(p_physical from 1e-3 to 1e-6), physical qubit budget (1,000 to 1,000,000), and
problem scale.

**Main, non-intuitive finding**: the crossing to a clear FTQC advantage
(feasible + >10x faster than QEM) appears consistently between T-count ~1,000
and ~15,000 -- and in ALL the archetypes tried it already happens at TODAY's
p_physical (<=0.1%, the same one we measured on FakeTorino), not with a
hypothetical future hardware improvement. The only thing missing at that point
is qubit budget (typically 75,000-260,000 physical qubits). That is: **at the
hardware quality that already exists, the bottleneck for applying FTQC is
INTEGRATION SCALE (number of physical qubits), not gate quality** -- a more
specific and actionable conclusion than "it depends on the hardware". Checked
explicitly in the limiting case: at the scale of our real test circuits, even
with p_physical=1e-6 and a budget of 1,000,000 qubits, FTQC is feasible but
**8x SLOWER** than QEM (QFT10: 1.74e-4s FTQC vs 2.08e-5s QEM) -- the fixed
overhead of FTQC (code rounds) is simply not amortized in such a small circuit,
however good the hardware is.

See `ftqc_crossover_heatmap.png`: a heatmap of infeasible /
feasible-without-advantage / clear-advantage, by archetype, problem scale and
qubit budget, with p_physical fixed at the real value measured today.

## New: the choice of CODE FAMILY also matters (`code_family_comparison.py`)

Everything above (Stim, Azure QRE, our own estimator) assumes the surface code
-- the only realistic option for superconducting qubits with local
connectivity, and one of only two the Azure QRE library offers (`surface_code`,
`floquet_code`; checked in the code -- there is no Steane option). A real,
recent paper (Perlin et al., "Fault-tolerant execution of error-corrected
quantum algorithms", arXiv:2603.04584, 2026) ran QAOA for real (not simulated)
on trapped-ion hardware (Quantinuum H2/Helios) using the Steane code [[7,1,3]],
which does have all-to-all connectivity available on that architecture: **12
logical qubits with only 97 physical qubits (8.1x)**, with a logical T gate of
measured infidelity 2.6(4)e-3.

That REAL figure was compared with what our pipeline (surface code) would
estimate for a comparable circuit (12 logical qubits, with an EXTRAPOLATED
T-count -- not reported by them -- from the T-count/two-qubit-gate ratio of our
own reference QAOA circuit, declared as an extrapolation, not as their real
figure):

| p_physical | Azure QRE (surface) | Our estimator (surface) | Real Steane (Quantinuum) |
| --- | --- | --- | --- |
| 1e-3 | 79,750 qubits (d=11) | 2,256 qubits (d=9) | **97 qubits** |
| 1e-4 | 14,750 qubits (d=5)  | 312 qubits (d=3)   | **97 qubits** |

**Honest conclusion**: even with our MOST CONSERVATIVE estimator (which
underestimates qubits because it does not model distillation factories), a
circuit of this size would need 3x to 822x more physical qubits under the
surface-code assumption than what was demonstrated with Steane on trapped ions.
This does NOT say the surface code is "worse" in general -- Steane requires
connectivity that superconducting qubits (where Azure QRE and this pipeline
assume it runs) do not have -- it says that **the choice of CODE FAMILY, not
only the circuit-reduction technique, is a variable this project had not
explored and that substantially changes the conclusions of the FTQC crossover
sweep**. It is declared here as a real scope limitation (the whole project
assumes surface codes) and as a natural extension: building the same kind of
own, auditable estimator already made for the surface code, but for
concatenated Steane-type codes, as soon as there is more than one published
measured point to fit a real curve (today there is only one).

## New: STAGE 0 -- find the LOWEST-noise layout/routing before estimating (`layout_noise_search.py`)

Trying a larger real circuit (16 qubits, T-count~3930, Shor type), it was found
that the effective physical error depends A LOT on which backend links the
circuit ends up using after transpiling: on FakeTorino, the ratio between the
worst and the best calibrated two-qubit link is **669x** (0.15% to 100% error,
over 300 links). With the transpiler configuration this pipeline used before (a
single seed, `optimization_level=1`), the same circuit gave p_physical=0.517%
-- very close to our fitted threshold (0.740%), which blows up the code
distance needed: **4,425,210 physical qubits** according to Azure QRE.

**First attempt, which honestly failed**: picking by hand the 16-qubit region
with the lowest AVERAGE link error (40 random connected regions were tried,
with a spread of 0.40% to 21.7% average internal error) and forcing it as
`initial_layout`. Result: **worse**, not better (2,071,530 qubits) -- a region
that is well calibrated on average can have a topology that does not match the
circuit's interaction graph, forcing more SWAPs, and those extra SWAPs outweigh
the calibration gain. The calibration of a region does NOT predict the real
error once the circuit is routed there.

**What does work**: `layout_noise_search.py` tries, with the REAL transpiler
(`optimization_level=3`, which already enables SabreLayout with iterative
refinement), N different seeds (20 by default, ~7 seconds of total cost) and
measures the effective physical error of EACH one with
`real_two_qubit_error_rate` (the same function the rest of the project already
uses) -- keeping the best. For the test circuit, this lowered the physical
error from 0.517% to 0.320%, and combined with the real T-count reduction of
ZX-calculus (39.2%, see below), the final result was **470,970 physical qubits
-- a 9.4x reduction** without any new circuit-reduction technique, only by
trying several real layout+routing configurations and keeping the best measured
one.

Already integrated as **STAGE 0** of `pipeline_v2.run_pipeline_v2()` (before
profiling the circuit) and in `evaluate_circuit.py` (it replaces the
transpilation with a single fixed configuration used before to measure
p_physical, both for Azure QRE and for our own estimator).

## New: `technique_advisor` gave a real false positive (declared, not fixed yet)

On the same Shor-type circuit (maximum degree=10, spectral sparsity=0.082, both
above the rule's threshold), the ZX-calculus rule issued a "QAOA-like pattern"
WARNING. The real `full_reduce()` was run to check (as the warning itself
recommends) -- **the T-count DID drop, by 39.2%** (3930->2388), very far from
the 0% the warning suggested. It is a real false positive of the QAOA-pattern
detection heuristic (high degree + moderate spectral sparsity also appears in
circuits that are not QAOA), documented here instead of adjusting the rule
without more evidence -- more instances of this type of circuit are needed to
know whether this is an isolated case or a pattern.

## New: circuit cutting CAN fail by numerical overflow, not only by high overhead

Running `find_cuts` on the same Shor-type circuit (average degree 9.1 on 16
qubits, fairly dense), the cut finder literally overflowed a float while
computing the sampling overhead (`OverflowError: cannot convert float infinity
to integer`) -- consistent with what was already seen in QAOA/dense (overhead
of 10^17-10^44x), but this time the overhead was so extreme that it could not
even be represented as a number. It is reported as the same qualitative finding
(dense circuits are not separable) with a different technical manifestation.

## New: the layout strategy of the QGSS 2025 notebook (lab-2) was tried on our circuits

After reviewing github.com/qiskit-community/qgss-2025 (lab-2, which searches
for EXACT layouts through subgraph isomorphism + calibration error, before
sweeping transpiler seeds), that same strategy was implemented in generalized
form in `graph_layout_search.py` and tried on the project's 9 reference
circuits. Honest result:

- That strategy is ONLY applicable when the maximum degree of the circuit's
  interaction graph is <= the maximum degree of the physical coupling map (3,
  on heavy-hex). Of our 9 circuits, **8 of 9 are structurally infeasible** for
  that strategy -- including our own QAOA benchmark (maximum degree 10). This
  shows, with an exact structural test (VF2), why the joint layout+routing
  search (STAGE 0) is necessary: it is not that the layout is badly chosen, it
  is that the circuit does not fit without SWAPs whatever the layout.
- On the only circuit where it DOES apply (`vqe_ansatz.qasm`, degree 2), the
  direct comparison was run: the VF2 candidates gave avg_error=0.00349, against
  **0.00302 for our 20-seed search** -- ours still wins, because the ranking by
  accumulated calibration error does not capture readout or one-qubit errors,
  which do enter the real post-transpilation measurement.

## New: the EM stack of the same notebook was tried (twirling/DD/ZNE through IBM Runtime) -- it cannot be validated without real hardware

The notebook applies `EstimatorOptions.resilience` (ZNE, TREX) and
`options.twirling` of `qiskit_ibm_runtime` against real hardware in the cloud.
Calling exactly those same options against a local FakeBackend (no token, no
cloud) was tried, and Qiskit warns explicitly: *"Options ... have no effect in
local testing mode"* -- the returned result is identical to the case without
mitigation. Checked directly, not assumed.

A fully own, local version of two of those techniques was then implemented in
`manual_em_stack.py`: Pauli twirling (with the correction matrix computed by
exact conjugation of the gate, not copied from a table) and dynamical
decoupling (with the real pass `PadDynamicalDecoupling` of Qiskit's transpiler,
which runs locally). Running it on `grover.qasm` with real noise derived from
FakeTorino:

- **The result WITHOUT mitigation was the BEST of the three** (TVD=0.4266 vs.
  the ideal distribution). Dynamical decoupling made it worse (TVD=0.4711), and
  twirling+DD made it even worse (TVD=0.5077).
- Root cause, checked (it is not a bug): Qiskit Aer's
  `NoiseModel.from_backend(...)` does NOT include any `"delay"` instruction in
  its noise channels -- idle time has no associated error in this model, so DD
  (which exists to suppress decoherence during idle time) cannot show any
  benefit in this simulation: each extra pulse only adds its own gate error,
  without any avoided cost.
- In addition, the noise derived from calibrations is already
  Pauli/depolarizing by construction (not coherent), so Pauli twirling -- which
  serves to turn coherent noise into stochastic noise -- has nothing to convert
  here.

**Honest conclusion:** neither the IBM Runtime production stack nor our own
local reimplementation of DD/twirling can be validated without real hardware --
both act on physics (time decoherence, coherent noise) that no simulation based
on backend calibrations represents. The only technique of this project that
COULD be validated honestly in a fully local way was the layout/routing search
(STAGE 0), because gate error -- the only thing the simulated noise model does
penalize -- is exactly what that search optimizes.

## Resolved: the `technique_advisor` false positive on the Shor-like circuit

The earlier finding (QAOA-like WARNING triggered by `shor_like_sequential.qasm`
even though the real `full_reduce()` gave a 39.2% reduction) was left open for
lack of data. The root cause was investigated instead of waiting for more
instances:

- The original rule (`max_degree>=4.5` and `spectral_sparsifiability>=0.08`)
  only looks at the SHAPE of the interaction graph -- it never checks the real
  mechanism that distinguishes a QAOA cost operator: that its two-qubit gates
  are PARAMETERIZED rotations (`exp(-i*gamma*Z_aZ_b)`) with the SAME angle
  `gamma` repeated on every edge.
- Checked directly: `shor_like_sequential.qasm` is made ONLY of `u` gates (1
  qubit) and `cx` gates (2 qubits, no parameter) -- zero parameterized gates.
  It cannot have the QAOA signature however dense its graph is.
- `qaoa_farm.qasm` and `qaoa_small_test.qasm`, in contrast, implement their
  cost operator as `CX; RZ(2*gamma); CX` (the standard form of
  `exp(-i*gamma*ZZ)`), with exactly 1 distinct angle repeated in 100% of those
  `rz` instances.

`_qaoa_repeated_angle_signature()` was added to `technique_advisor.py` as an
additional condition (AND, not a replacement) of the existing rule. Result,
checked on the 9 reference circuits: the WARNING now triggers ONLY on the 2
real QAOA circuits (where the real full_reduce() still gives 0.0% reduction,
confirmed again) and NO longer triggers on `shor_like_sequential.qasm` (the
false positive). The rest of the circuits (adder8, qft6, qft10, random8,
vqe_ansatz, grover) do not trigger either, as before.

## Fixed again: the previous fix had a false negative (QAOA with edge weights)

When trying the obvious missing case -- QAOA with WEIGHTED MaxCut (each edge
uses `gamma * edge_weight`, a different angle per edge; the real application
case, not the toy with a single shared angle) -- it was found that
`_qaoa_repeated_angle_signature` (v1 of the fix) failed: since each edge has a
different angle, no angle dominates, the signature is False, the WARNING does
not trigger -- but the real `full_reduce()` still gives **0.0%** reduction, as
in unweighted QAOA. Checked with a 17-qubit circuit built specifically for this
test.

The "single repeated angle" signature (fragile with weights) was replaced by
`_zz_cost_operator_motif_fraction`: instead of looking at the VALUE of the
angle, it looks for the invariant STRUCTURAL motif of a cost operator diagonal
in Z -- the sandwich `CX(a,b); RZ(theta); CX(a,b)` that implements
`exp(-i*theta*Z_aZ_b)`, whatever the value of `theta`. This is angle-agnostic
by construction: it detects QAOA with and without weights alike, and still
detects nothing in `shor_like_sequential.qasm` (which has no `rz` gate).
Re-checked on the 9 circuits + the weighted case: the WARNING triggers on the 3
QAOA cases (with and without weights) and on no other.

Declared limitation of the new detector: it is a scan of CONTIGUOUS TRIPLETS in
the instruction stream, not a full commutation analysis -- a circuit reordered
by a transpiler (interleaving other commuting gates between the opening and
closing CX of the same edge) could evade detection. It is not solved here; it
is declared as a known limit, like the rest of the heuristics in this project.

## Cross-validation: Qiskit's native `VF2PostLayout` pass does not improve on our search

Qiskit ships its own post-routing refinement pass, `VF2PostLayout` (subgraph
isomorphism applied AFTER routing, looking for an alternative physical
assignment with better calibration for the SAME topology already used). It was
run directly on the best result of our 10-seed search for
`shor_like_sequential.qasm`: it returned
`VF2PostLayoutStopReason.NO_BETTER_SOLUTION_FOUND` -- it found no better
alternative mapping. This is a useful cross-validation (not just one more
test): it confirms that our seed search already converges to a point that not
even Qiskit's official pass for this exact problem can beat, instead of
suggesting that we were missing an easy, obvious improvement that already
existed in the library.

## Generalized (v3): from "QAOA pattern" to "Hamiltonian layer diagonal in Z" -- with a theoretical basis, not only an empirical one

`_zz_cost_operator_motif_fraction` was generalized beyond QAOA, relying on the
phase-polynomial theory behind ZX-calculus (Kissinger & van de Wetering): the
power of `full_reduce()` to lower the T-count comes from fusing spiders ACROSS
non-diagonal bases (Hadamard edges). If ALL the non-Clifford part of a circuit
is already a single layer diagonal in Z (a sum of terms `exp(-i*theta*Z_aZ_b)`
that already commute and are maximally fused by construction), there is nothing
left to fuse -- this is a STRUCTURAL result, not only the empirical pattern
"QAOA gives 0%" found earlier. It applies equally to Ising VQE, QUBO, and any
other ansatz with a single diagonal-cost + mixer layer, not only to QAOA.

Detection of the NATIVE form of that layer was added (`rzz`, `cp`, `crz`, `cu1`
gates applied directly, without the `CX;RZ;CX` decomposition) in addition to
the sandwich already detected. A test Ising VQE was built (17 qubits, native
`rzz`, different angles per edge, unrelated to QAOA in its generator)
specifically to validate this generalization:

- real `full_reduce()`: **0.0%** reduction -- confirms the theoretical
  prediction before even running the detector.
- The generalized detector: `motif=1.00`, the WARNING triggers correctly.

Re-checked on the 9 reference circuits + the 2 synthetic cases (weighted QAOA,
native Ising VQE): the WARNING triggers on the 4 diagonal-layer cases (with and
without weights, with and without decomposition) and on no other. `grover.qasm`
went from motif=0.00 to motif=0.40 (its oracle uses some native
controlled-phase gates) but stays below the 0.8 threshold -- it does not
trigger a warning, consistent with the fact that Grover does benefit from real
synthesis/reduction (it is not a full diagonal layer, it only has SOME diagonal
terms inside a richer structure).

## New experiment: circuit reduction as an explicit DECISION VARIABLE (not only a preliminary step)

No published work was found that formulates circuit reduction (ZX-calculus,
teleportation, etc.) as a DECISION lever for the QEM-vs-FTQC regime -- the
reduction literature optimizes resources for their own sake, and resource
estimators (Azure QRE) do not include circuit reduction before estimating.
`reduction_sensitivity_sweep.py` was implemented to answer the question
directly: for `shor_like_sequential.qasm` (the only circuit in this project
that does not clearly fall in any regime today), HOW MUCH T-count reduction
would be needed to change the verdict?

Result (sweep from 0% to 90% hypothetical T-count reduction, with p_phys and
num_qubits fixed at their real measured values):

**NO CROSSING.** The verdict stays "NO FTQC ADVANTAGE POSSIBLE TODAY" over the
WHOLE range, including a hypothetical 90% reduction (much more aggressive than
the real 39.2% measured with ZX-calculus). The reason, quantified: the physical
qubit count Azure QRE demands for this circuit (706,250 unreduced, 294,010 with
a hypothetical 90% reduction) is dominated by the number of LOGICAL qubits and
the code distance the measured `p_phys` (0.32%) demands -- NOT by the T-count.
Reducing the T-count lowers the estimated RUNTIME (from 3.9e-2s to 3.4e-3s) but
barely moves the qubit count needed. For this circuit to be feasible at the
budget used (50x the backend qubits = 6,650), a budget multiplier of ~2,211x
would be needed even with a 90% reduction -- almost the same order of magnitude
as unreduced (~5,310x). That is: **for this circuit, T-count reduction is not
the lever that solves feasibility -- the bottleneck is the number of physical
qubits available, not the structure of the circuit.** This reconfirms, from a
different angle specific to a real circuit (not a sweep of scaled archetypes),
the finding of `ftqc_crossover_sweep.py`: scaling the qubit budget, not
improving the quality of the circuit or the hardware, is the constraint that
really matters here.

## Question: "can physical qubits be reused, supported by mid-circuit measurements?"

Short answer: the possibility exists and can be MEASURED in our own circuits --
but the physical qubit saving it promises can NOT be captured correctly with
the FTQC estimation tools this project already uses (Azure QRE). It was
investigated directly instead of assumed.

**New metric added:** `max_concurrent_qubits` (in `technique_advisor.py`,
`profile_circuit`) -- instead of the earlier crude proxy ("candidate ancilla" =
last use before the middle of the circuit), it computes the MINIMUM number of
simultaneous logical "slots" the circuit really needs (activity intervals
`[first_use, last_use]` per qubit, maximum overlap -- the classic
register-allocation problem through interval-graph coloring). Result on the 9
reference circuits: most have NO margin (concurrent == declared), but
**`shor_like_sequential.qasm` does**: 16 declared qubits, only 11 concurrent at
the worst moment (31% margin), and `vqe_ansatz.qasm` even more (8 declared, 3
concurrent, 62% margin).

**But when directly testing whether Azure QRE can exploit this (passing it
`numQubits=11` instead of 16 for `shor_like_sequential.qasm`, T-count and
p_phys fixed), the result was COUNTERINTUITIVE:** the total physical qubit
count got WORSE (706,250 -> 1,242,274), not better. The internal breakdown was
investigated: `physicalQubitsForAlgorithm` DID drop as expected (56,250 ->
34,914), but `physicalQubitsForTfactories` ROSE sharply (650,000 -> 1,207,360),
dominating the net result.

**Root cause:** Azure QRE's `LogicalCounts` model has NO concept of qubit reuse
in time through measurement+reset -- `numQubits` is a STATIC parameter that
represents how many surface-code patches exist simultaneously during the WHOLE
execution. When that number is reduced by hand without changing anything else,
Azure's joint optimizer (which balances code distance, distillation factories
and TOTAL error budget among all the qubits) re-optimizes non-linearly and ends
up demanding more expensive distillation factories to meet the same error
budget with less logical "space" available. That is: substituting a smaller
`numQubits` by hand, to simulate reuse, is an INVALID USE of the Azure QRE
model, and it produces a result that is literally the opposite of what is
expected.

**Honest conclusion:** physical qubit reuse through measurement+reset is a
real, established technique in the NISQ era (dynamic circuits), and our
Shor-like circuit DOES have measurable margin for it (31%) -- but no FTQC
resource-estimation tool this project uses (Azure QRE, or our own estimator)
models reuse in time of surface-code patches through lattice surgery.
Quantifying the real benefit would require a different estimation model (or
building our own) that does not exist in this project yet -- it is declared as
an open limitation, not as a false improvement.

## The metric was searched for and CUDA-Q was tested directly: reuse in time is NOT implemented in any tool we reviewed

Question: does the "maximum concurrent qubits" metric already exist in the
state of the art, and does the CUDA-Q tool (NVIDIA) do that reuse?

**The metric does exist** -- it is called `logical_qubits_peak` in
`cudaq.logical` (the same NVIDIA module we already used in `qft_cudaq.py` to
compare against Azure QRE), so we did not invent it in isolation: it is a
recognized concept.

**But whether CUDA-Q performs the reuse was tested DIRECTLY, and it does NOT by
default.** A test kernel was built (6 declared qubits, 3 active in the first
half, another 3 in the second half, with NO interaction between the two groups
-- exactly the pattern that does have reuse margin according to our own
metric):
  - Without any special annotation: `logical_qubits_peak = 6` (not 3).
  - Adding an explicit measurement (`mz`) on the first 3 qubits before using
    the other 3: it still gives `logical_qubits_peak = 6` -- the measurement
    alone does NOT tell the estimator that it can reuse the patch.
  - CUDA-Q DOES expose lower-level primitives (`allocate`, `discard`, `reset`,
    `allocate_patch`) that suggest reuse is possible in principle, but they
    belong to an API for building protocols by hand, DIFFERENT from the
    standard kernel API (`@cudaq.kernel`) we use in this project -- `discard()`
    is not even a recognized call inside a normal kernel (real compilation
    error: "unknown function call").

**The published literature (2025) was also searched:** neither the paper
"Space-Time Optimisations" (arXiv:2511.08848) nor "A Resource Allocating
Compiler for Lattice Surgery" (arXiv:2506.04620) -- the latter, specifically a
compiler devoted to managing surface-code patch memory -- implements reuse in
time of patches for LOGICAL qubits. This second paper DOES reuse memory, but
only for the magic-state distillation factories (`"Once a factory is complete a
RESET operation indicates to the compiler that the unit of memory required by
the factory may be deallocated for re-use"`) -- never for general-purpose
logical qubits.

**Conclusion, now with more confidence than before:** it is not that this
project fails to implement reuse -- it is that, as far as could be checked
(Azure QRE, CUDA-Q Logical, and a lattice-surgery compiler published in 2025),
NO FTQC resource-estimation tool available today models reuse in time of
patches for general-purpose logical qubits. The margin we measured (31% in
Shor-like) is real and quantifiable with our own metric, but exploiting it
would require building an estimation layer that does not exist today anywhere
we have been able to review -- a genuine gap in the state of the art, not only
in this project.

## HOW to do it was found: qubit reuse implemented correctly in OUR OWN estimator

After confirming that neither Azure QRE nor CUDA-Q Logical nor the 2025
literature model reuse in time of logical qubits, we investigated whether there
WAS a way to implement it ourselves -- and there is.

**The key:** Azure QRE failed (gave an inverted result) because its formula is
a non-linear JOINT OPTIMIZER that splits a shared error budget between data
qubits and distillation factories -- changing the number of qubits re-optimizes
EVERYTHING, factories included, unpredictably. Our own estimator
(`open_resource_estimator.py`) does NOT have that coupling -- it already
declared, from before, that it does NOT model distillation factories at all.
That means its formula (`total_physical_qubits = num_logical_qubits *
physical_qubits_per_logical(d)`) is LINEAR and SEPARATE from the runtime
calculation (which depends only on the T-count) -- replacing
`num_logical_qubits` with `max_concurrent_qubits` (the metric of the previous
section) is mathematically valid here, without any hidden coupling that breaks
it.

Checked on `shor_like_sequential.qasm` (T-count=3930, p_phys=0.32%):

| | logical qubits | physical qubits | runtime |
|---|---|---|---|
| without reuse (declared) | 16 | 18,016 | 2.712e-02s |
| WITH reuse (max concurrent) | 11 | 12,386 | 2.712e-02s (identical, correct) |

The reduction (18,016 -> 12,386) is EXACTLY proportional to 11/16 = 0.6875, as
it must be in a linear formula -- and the runtime does NOT change (correct: our
time model depends only on the T-count, not on qubit concurrency).

**Honest limitation of this result:** this ONLY corrects the DATA qubit part of
the estimator -- the part our estimator DOES model. It does not include the
cost of distillation factories (which our estimator declares it does not model
from the start), so the total is still an undercount relative to Azure QRE (as
before, now for one more reason). To have a FULLY correct reuse number (data +
factories), the natural next step would be to also implement Litinski's (2019)
distillation-factory model INSIDE this same own estimator -- so that both
pieces (data-qubit reuse, factory costing) would be in a model we control and
fully understand, instead of fighting a vendor's joint optimizer.

## Litinski's (2019) factory model was implemented -- the reuse saving holds, but shrinks

Following the previous section (where Litinski's factory model was proposed as
the natural next step), it was implemented in `open_resource_estimator.py`
(`litinski_15to1_factory_qubits()` and `estimate_open_ftqc_with_factories()`).

**The formula was NOT refitted or re-derived with our data** (unlike
`physical_qubits_per_logical(d)`, which does come from our own Stim
simulation). It was taken LITERALLY from Litinski's 2019 paper ("A Game of
Surface Codes: Large-Scale Quantum Computing with Lattice Surgery",
arXiv:1808.02892), checked by fetching the PDF directly:

- "the 15-to-1 protocol of Fig. 15 is implemented in 11*Delta using 11 tiles"
- Numerical example of Section 4.1, d=13: "11 tiles x 2d^2 = 11 x 338 = 3,718
  physical data qubits" (11 x 2 x 13^2 = 3718, checked arithmetically)

=> `qubits_per_factory(d) = 11 * 2 * d^2 = 22*d^2`

### Result for shor_like_sequential.qasm (tcount=3930, p_physical=0.0032, d=23)

| | Data qubits only (previous section) | With one 15-to-1 factory (new) |
|---|---|---|
| nq=16 (without reuse) | 18,016 | 18,016 + 11,638 = **29,654** |
| nq=11 (with reuse, max_concurrent_qubits) | 12,386 | 12,386 + 11,638 = **24,024** |
| **Saving from reuse** | **31.25%** | **18.99%** |

The saving from qubit reuse **stays positive** -- unlike the substitution in
Azure QRE, which gave an inverted/incorrect result (see the earlier section) --
but it **shrinks from 31.25% to 18.99%**, because the factory cost (11,638
qubits, fixed once d is fixed) does NOT depend on `num_logical_qubits` at all:
it is a constant cost that does not benefit from the reduction in concurrent
qubits, while the data cost benefits fully (the exact ratio 11/16 holds in the
data column).

**Declared limitations of this first factory model (not solved here):**

1. **`num_factories=1` fixed by default.** It is the only option consistent
   with the time model already declared (sequential consumption of T gates,
   without parallelizing factories). Using more than one factory without also
   correcting the time model (which was not done) would give a number of
   required factories inconsistent with the reported runtime -- that is why it
   is exposed as an auditable knob, not as a recommended case.
2. The time model does NOT change relative to the version without factories (it
   is still a declared upper bound, not a Litinski-type optimization).
3. Reuse in time of the factories themselves is not modeled (only of data
   qubits) -- the paper "A Resource Allocating Compiler for Lattice Surgery"
   (arXiv:2506.04620, already cited in the earlier section) DOES model
   release/reuse of factory memory after completion, which is a natural
   candidate for a second iteration, not implemented here.

**Honest conclusion:** qubit reuse is still a real, quantifiable optimization
(not an artifact of an incomplete model), but its relative impact depends on
what fraction of the total cost of a specific FTQC computation is data qubits
vs. factories -- and that fraction, in this case, makes the benefit fall from
~31% to ~19% when it is counted more completely.

## Flagship demonstration: is this circuit achievable TODAY, and where do QEC and QEM really help?

Everything built was put together in a concrete demonstration on
`shor_like_sequential.qasm` (the hardest circuit of this project, studied in
all the previous sections):

**The circuit, measured in two real ways:** Qiskit reports depth 6,301 (3,050
layers of two-qubit gates), 8,210 instructions as written; our profiler (which
decomposes into PyZX elementary gates) reports 28,618 elementary gates, 3,108
two-qubit gates, T-count=3,930. Both counts are real measurements of the same
circuit, not disagreeing estimates -- they differ because they count different
things (instructions as is vs. after decomposing to a fixed gate set).

**Is it achievable TODAY with QEM alone?** With the two-qubit error rate
already used throughout this project (p=0.32%, real IBM calibration), the
probability that A SINGLE shot of the 3,108 two-qubit gates comes out without
any error is `(1-0.0032)^3108 ≈ 4.7e-5`. This is the number that matters for an
algorithm whose correctness depends on a clean output bitstring (not on an
expectation value). That is why QEM (ZNE, twirling, TREX) is the wrong tool for
THIS circuit specifically: those techniques reduce the BIAS of an expectation
value averaged over many noisy shots, not the error probability per shot -- no
amount of QEM turns 4.7e-5 into something usable. It is a structural mismatch
between technique and problem, not a matter of degree.

**Real hardware anchor (March 2026, cited from contemporary web coverage):**
Quantinuum reported on its Helios processor 94 "detected" (not corrected)
logical qubits from 98 physical ones (overhead ~1:1, distance-2 iceberg code),
or 48 logical qubits corrected through a concatenated [[80,48,4]] code
(overhead ~1.67:1). Both overheads are dramatically lower than the surface code
we use in the rest of this project (~1,126 physical qubits per logical at d=23)
-- but its deepest test (64 logical qubits, 10 Trotter steps) already saw the
acceptance rate (post-selection) fall to ~3.2%. That is no coincidence:
detection codes DISCARD a shot at the first detected error (they do not correct
it), so the surviving fraction shrinks multiplicatively with depth. Our
flagship circuit (depth 6,301, 3,930 T gates) is two or three orders of
magnitude beyond that already demanding regime -- the honest reading is that
Quantinuum's real result, extraordinary as it is, points to a shallower class
of circuit than the one studied here, and is evidence AGAINST using detection
codes for this circuit, not a demonstration that it is already within reach.

**What our own estimator says (factories included), and its floor:**

| logical qubits | d | data qubits | factory qubits | TOTAL |
|---|---|---|---|---|
| 1 | 23 | 1,126 | 11,638 | 12,764 |
| 4 | 23 | 4,504 | 11,638 | 16,142 |
| 11 | 23 | 12,386 | 11,638 | 24,024 |
| 16 | 23 | 18,016 | 11,638 | 29,654 |

The total does NOT go below ~12,764 physical qubits even with a single
hypothetical logical qubit, because the factory cost (11,638 at d=23) is set by
p_physical and the error budget, not by the number of qubits.

Reducing the T-count instead (nq=16 fixed) does move the total, because a
smaller T-count relaxes the error budget per gate and allows a smaller
distance:

| T-count reduction | T-count | d | PHYSICAL TOTAL |
|---|---|---|---|
| 0% | 3,930 | 23 | 29,654 |
| 70% | 1,179 | 19 | 20,390 |
| 90% | 392 | 17 | 16,406 |
| 99% | 39 | 11 | 7,046 |

Even with a hypothetical 99% T-count reduction (far beyond what our real
reduction techniques achieved on this circuit), the total (7,046 physical
qubits) still exceeds the largest physical qubit count publicly reported for a
single real device, IBM's Condor processor (1,121 qubits), cited only as an
order-of-magnitude reference. **This circuit, at this size, is not achievable
in full FTQC on any real device that exists today, under any T-count reduction
tried in this project.**

**Honest conclusion on where each technique helps:** FTQC/QEC is the only
technique that could ever make the output of this exact circuit reliable, but
it is not achievable today at this size, by a wide margin, and detection codes
(the only real logical-qubit result available) are the wrong family for its
depth. QEM alone does not fix that mismatch either. What our own
`technique_advisor` DOES recommend for this exact circuit, applied directly to
it: RZZ teleportation (recommended), reduction through ZX-calculus
(recommended, with the honest base rate of 68% declared, not inflated), and
measurement-based uncomputation of its 2 candidate ancillas (recommended,
pending manual verification). Those are the techniques that benefit this
circuit TODAY, on real or simulated NISQ hardware, by reducing the two-qubit
gate count and therefore the error probability per shot computed above -- they
do not remove the T-count/qubit floor that keeps full FTQC out of reach, but
they are the right lever, available today, while QEC/FTQC remains a scale this
specific problem does not reach yet.

## Toward a single tool: QASM as the only input, hardware-agnostic

Everything built in this project was integrated into a single entry point,
`qasm_tool.py`: a QASM file + a minimal hardware profile -> a consolidated
report (profiling, recommended techniques, structural feasibility, FTQC
resource estimate with factories). No vendor-specific code is generated at any
point of the pipeline.

**The only place where hardware enters:** `HardwareProfile` -- name, `p_2q`
(two-qubit gate error rate), `connectivity` (`all_to_all` or `limited` with a
declared maximum degree), and a mandatory cited source. This is not a design
claim -- it is checked by function signature: `profile_circuit()` and
`recommend_techniques()` receive NO hardware parameter, and
`estimate_open_ftqc_with_factories()` only receives the scalar `p_2q`.

**Validated, not only argued -- the SAME tool on 3 real published
architectures, without changing a line of code:**

| architecture | p_2q | connectivity | d | total physical qubits |
|---|---|---|---|---|
| Superconducting (IBM, real calibration) | 0.32% | limited (degree 3) | 23 | 29,654 |
| Trapped-ion (Quantinuum H2, published) | 0.10% | all-to-all | 9 | 4,790 |
| Trapped-ion (IonQ/Oxford Ionics, published, Oct. 2025) | 0.01% | all-to-all | 5 | 1,574 |

The gap between rows is explained almost entirely by p_2q through the code
distance required, and structural feasibility (a real, independent finding for
the superconducting case) becomes trivially true for all-to-all connectivity --
exactly as the formalism predicts, not as a special case added later.

**What does NOT generalize automatically (declared, not hidden):**

1. Reconfigurable connectivity (neutral atoms with shuttling between circuit
   layers) is not a static coupling map -- `structural_feasibility_generic`
   only distinguishes `limited` (static) from `all_to_all`, with no model for
   connectivity that changes in the middle of the circuit.
2. Measurement-based photonic computing (MBQC) cannot honestly be fed through
   this pipeline: its resource cost is measured in cluster-state size and
   adaptive-measurement depth, not in gate count on a fixed register -- a QASM
   file does not represent the same computation in that model. It is declared
   NOT SUPPORTED instead of silently reinterpreting a gate circuit as a
   photonic one.
3. The reused threshold fit (p_th=0.74%, from our own Stim simulation under a
   depolarizing/Pauli noise model) is applied unchanged to the trapped-ion p_2q
   values above -- it is the standard assumption in most of the surface-code
   literature, not a check that the specific trapped-ion error channels
   (leakage, ion heating, global-gate crosstalk) are approximately Pauli -- an
   honest approximation, not re-derived per channel.

## Beyond the analytic estimate: what happens if you run it TODAY (real noisy simulation, not only a formula)

`simulate_expectation()` was added to `qasm_tool.py`: instead of only computing
analytically how many physical qubits full FTQC would need, it runs an actual
NOISY simulation (Qiskit Aer, statevector method with trajectory sampling, a
generic two-qubit depolarizing channel parameterized by the p_2q of each
`HardwareProfile`) and measures what fraction of the shots falls in the ideal
support of the circuit (64 bitstrings with non-zero probability out of 2^16,
computed once with an exact `Statevector`) -- the same success criterion a real
Shor-type circuit would use (it does not demand the exact bitstring, it demands
a valid result).

**Result, 150 shots per architecture, same seed, same code -- only the
HardwareProfile changed:**

| architecture | p_2q | measured success (150 shots) |
|---|---|---|
| Superconducting (IBM) | 0.32% | 0/150 (0.0%) |
| Trapped-ion (Quantinuum H2) | 0.10% | 15/150 (10.0%) |
| Trapped-ion (IonQ/Oxford Ionics) | 0.01% | 125/150 (83.3%) |

This is consistent with, and more conclusive than, the analytic "zero errors"
estimate computed earlier (4.7e-5 at the superconducting error rate): zero
successes in 150 shots is exactly what that estimate predicts, and the two
low-error trapped-ion profiles show the same qualitative crossover already
found in the analytic resource comparison -- now DEMONSTRATED by actual
execution, not only estimated.

**Declared limitation:** the noise model is a generic two-qubit depolarizing
channel parameterized only by p_2q -- without readout error, one-qubit error,
gate-time-dependent T1/T2 decoherence or spatial correlations. The SAME
simplified model was deliberately used for the 3 architectures (instead of
mixing the full calibration that does exist for the superconducting case
elsewhere in this project, through `AerSimulator.from_backend`, with two
approximations for trapped-ion) so that the comparison isolates the effect of
p_2q, not that of having noise models of different fidelity.

## Dependencies and vendor independence

The core of the tool (`qasm_tool.py`, `technique_advisor.py`,
`open_resource_estimator.py`, `graph_layout_search.py`) depends ONLY on
open-source libraries that run locally, without an account or API key from any
vendor:

| Library | License | What for | Needs cloud/account |
|---|---|---|---|
| Qiskit (core) | Apache 2.0 | Parsing QASM, depth, gate count | No |
| Qiskit Aer | Apache 2.0 | Noisy simulation (expectation layer) | No |
| `qiskit_ibm_runtime.fake_provider` | Apache 2.0 | STATIC snapshot of real calibration (FakeTorino) | No -- it is a packaged file, not a connection |
| PyZX | MIT | ZX-calculus, circuit reduction | No |
| Stim + PyMatching | BSD / MIT | Our own surface-code simulation | No |
| rustworkx | Apache 2.0 | Interaction graphs, VF2 | No |
| NumPy | BSD | Linear algebra | No |

Checked through the actual imports (not by assertion): none of those 4 core
modules imports `qdk.estimator` (Azure QRE) or `cudaq` (NVIDIA CUDA-Q). Those
two WERE touched in this project -- but instead of removing them, they were
explicitly organized as what they are: **external validation comparisons**,
isolated in their own folder,
[`validation-comparatives/`](validation-comparatives/README.md), separate from
the vendor-independent core:

- **`validation-comparatives/pipeline_v2_azure_qre_comparative.py`** (formerly
  `pipeline_v2.py`) -- uses Azure QRE (`qdk.estimator`) to cross-check our own
  estimator. That cross-check (documented in `cross_validate_three_way.py` and
  in the section on qubit reuse) was what led us to build
  `open_resource_estimator.py`: an estimator of our own that does not depend on
  Azure staying available, free, or with the same API -- and that also corrects
  a case where Azure's model breaks (qubit reuse, inverted result).
- **`validation-comparatives/cudaq_reuse_comparative.py`** -- tests directly
  whether CUDA-Q Logical (NVIDIA) automatically reuses qubits in time (result:
  no). It consolidates and replaces the loose scripts of the original session
  (`test_cudaq_reuse.py`, `test_cudaq_reuse3.py`), now in a single file,
  checked again before moving it, with its purpose as an "external comparison"
  declared in the docstring instead of implicit.

Both scripts REQUIRE the corresponding vendor's package to be installed in
order to run -- that is precisely what makes them validation comparisons and
not part of the core. If `qdk.estimator` and `cudaq` are removed from the
environment, `qasm_tool.py` (and everything outside `validation-comparatives/`)
keeps working exactly the same: profiling, recommendations, FTQC estimate with
factories, and expectation simulation, all intact.

## The pipeline was tried against IBM's "quantum utility" experiment (Kim et al. 2023, Nature)

[Kim et al. 2023](https://www.nature.com/articles/s41586-023-06096-3),
"Evidence for the utility of quantum computing before fault tolerance", ran 127
real qubits (heavy-hex, the SAME device family as the `FakeTorino` used
throughout this project), up to 60 layers of two-qubit gates (2,880 CNOTs),
simulating the Trotter evolution of a 2D transverse-field Ising model,
mitigated with Zero-Noise Extrapolation (ZNE) -- QEM, not QEC.

We could not reproduce their exact 127-qubit circuit (the point of the paper is
that this scale is beyond exact classical simulation), so we built an honest
analogue at a smaller scale: a real 16-qubit patch of the SAME IBM heavy-hex
coupling map, extracted programmatically from `FakeTorino` (BFS from a degree-3
node, not drawn by hand), colored in 3 layers (matching the "3 CNOT layers per
Trotter step" of the real paper) with `networkx`, with the same
Rx(2*theta_h)/Rzz(2*theta_J) structure at a generic NON-Clifford angle
(theta_J=0.35).

**A real false negative, found by testing against this circuit:** the circuit
gave `zz_cost_operator_motif_fraction=1.0` and, checked directly with
`full_reduce()`, exactly 0% actual T-count reduction -- consistent with the
other diagonal cost-operator circuits in this project. But
`recommend_techniques()` still returned `zx_calculus: recommended` WITHOUT a
warning, because the trigger condition of the QAOA pattern (inherited from when
the detector only looked for dense, high-degree graphs) required `max_degree >=
4.5`, and this circuit has degree 3 (limited by the heavy-hex connectivity
itself). It is a real false negative, found by testing against a real published
circuit, not only synthetic ones. That degree/sparsity condition was removed,
leaving only `motif_fraction >= 0.8` (already sufficient by itself), and it was
re-validated against ALL the circuits already tried in this project: the two
IBM-style circuits and all the earlier QAOA/Ising cases now warn correctly, and
none of the 6 non-diagonal reference circuits (adder, Grover, QFT, random,
Shor-like, VQE ansatz) gave a false positive again.

**Structural feasibility -- the contrast this circuit should show:** run
through `qasm_tool.py` against the same heavy-hex coupling map it was extracted
from, the circuit is (expected, but now checked) `feasible=True` -- unlike this
project's own flagship Shor-like circuit, which is not. This is no coincidence:
IBM's circuit was deliberately designed to match the heavy-hex connectivity.

**What this exact circuit would cost in full FTQC:** the same 16-qubit analogue
(T-count=465 at 15 Trotter steps) gives, on the superconducting profile
(p_2q=0.32%): code distance d=15, **12,854 physical qubits** (Litinski factory
cost included). A useful contrast: the same computation IBM ran with 127 noisy
qubits + ZNE would need more than 12,000 physical qubits in full FTQC with only
16 logical qubits -- reinforcing, from a completely different circuit family,
the central thesis of that paper: QEM and FTQC occupy genuinely different
resource regimes.

**Reproducing the ZNE mechanism itself, at a small scale:** the "success =
falls in the ideal support" metric (flagship demonstration section) is useless
here: the ideal support of this circuit covers 99.8% of the 2^16 basis states,
so ANY noisy result "succeeds" by that criterion -- an honest finding in itself
(that metric was designed for sparse Shor-type circuits, not for dense
simulation). Instead, we measured a real local observable, `<Z4 Z5>`, with p_2q
scaled by gains {1, 1.5, 2, 3} (a simplified, declared analogue of gate
folding) and extrapolated linearly to zero noise:

- Shallow depth (4 Trotter steps, 120 two-qubit gates): the noise bias was
  smaller than the statistical noise of 1,500 shots -- no visible benefit, an
  honest null result, not hidden.
- Depth matched to the real scale of the paper (60 two-qubit layers, 15 Trotter
  steps): ideal=0.3312, raw unmitigated=0.2520 (error=0.0792), linear
  extrapolated ZNE=0.2854 (error=0.0458) -- a real reduction of ~42% of the
  error, the same mechanism the paper reports, reproduced at a scale we can
  check against exact simulation.

**The honest counterweight without which this comparison would not be
complete:** the "quantum utility" framing of Kim et al. was directly challenged
by [Tindall et al. 2023](https://arxiv.org/abs/2306.14887) (PRX Quantum 2024),
who report a classical tensor-network method (belief propagation exploiting the
tree-like structure of the heavy-hex lattice) "significantly more accurate"
than the mitigated quantum result, for the same observables. We do not cite it
to litigate that dispute, but because the ethic of this project is to report
the negative result next to the positive one: the lesson is methodological --
circuit size and entanglement alone do not guarantee classical intractability,
and any resource-estimation tool (including ours) that only reasons about qubit
count, depth or T-count, without looking for exploitable structure (tree-like
correlations, low bond dimension), can be blind to exactly this kind of
classical shortcut.

## Closing the loop: Tindall's weak point turned into a routine metric of the pipeline

Tindall's finding is not only a counterweight about one paper -- it is evidence
of a structural hole in EVERY resource-estimation tool tried in this project,
including ours: both Azure QRE and `open_resource_estimator.py` reason only
about qubits, depth and T-count, and neither ever asks whether the circuit has
exploitable structure (tree-like correlations, low bond dimension) that would
make all the estimated QEC/FTQC cost irrelevant, because a classical
tensor-network method solves the same problem more cheaply. We did not stop at
citing the hole: we built the cheapest honest version of that question that can
be computed with what we already have installed (without adding any new
tensor-network library), and integrated it into the pipeline as a routine,
reusable metric, not as an isolated script.

**Method**: for circuits within a practical budget of exact simulation (<=24
qubits), the von Neumann entanglement entropy (in bits) of the FINAL STATE of
the circuit is computed, on the simplest possible bipartition (first half of
the qubits vs second half, in QASM register order), reported as a fraction of
the theoretical maximum for that cut (`min(n_a, n_b)` bits). This is already a
field, `final_state_entanglement_fraction`, inside `profile_circuit()`
(`technique_advisor.py`), and `recommend_techniques()` emits a new
low-confidence flag, `possible_classical_shortcut`, when that fraction falls
below 50% -- a declared midpoint, not calibrated against a labeled dataset.
Above that midpoint, the flag reports the circuit as consistent with a "volume
law" (hard to compress with tensor networks of bounded bond dimension),
although this is not a formal proof either. It degrades gracefully (returns
`None`, no signal) for circuits with more than 24 qubits, where the exact
statevector stops being practical.

**Results on the project's eleven reference circuits:**

| Circuit | Final entropy (% of the maximum) | Reading |
|---|---:|---|
| `kicked_ising_analog_16q_deep` | 59.5% | closer to a volume law |
| `qaoa_farm` | 63.4% | closer to a volume law |
| `qaoa_small_test` | 57.0% | closer to a volume law |
| `random_circuit8` | 54.2% | closer to a volume law |
| `kicked_ising_analog_16q` (shallow) | 41.7% | below the midpoint -- flagged |
| `vqe_ansatz` | 39.5% | below the midpoint -- flagged |
| `shor_like_sequential` (our flagship circuit) | 29.2% | below the midpoint -- flagged |
| `grover` | 28.8% | below the midpoint -- flagged |
| `adder8` | ~0% (machine precision) | exact zero -- a different mechanism |
| `qft10`, `qft6` | ~0% (machine precision) | exact zero -- a different mechanism |

**The honest complication that is not hidden:** the most important line of that
table is ours: `shor_like_sequential.qasm`, the circuit this project repeatedly
uses as its flagship example of a genuinely hard, FTQC-relevant workload, lands
at only 29.2% of the maximum bipartite entanglement -- exactly in the same
low-entropy zone this very metric flags as a possible classical shortcut, the
same zone Tindall et al. exploited against the circuit of Kim et al. We do not
have, in this project, the tool to prove or rule out that
`shor_like_sequential.qasm` admits a cheap tensor-network solution; the honest
claim is narrower and, we believe, more useful: **we cannot currently rule it
out**, and neither can any tool that reasons only about gate counts. That is
exactly the finding this exercise was after: a complication about our own
flagship circuit, reported with the same weight as a favorable result.

**The two exact-zero cases are a different mechanism, checked directly:**
`adder8.qasm` and `qft10.qasm`/`qft6.qasm` show entropy at machine precision
(1e-14 to 1e-16), not just low -- and checking why matters, because it is a
more trivial mechanism than Tindall's tensor-network compression of a genuinely
entangled state. For `adder8.qasm` it was confirmed directly that there ARE
gates crossing the chosen bipartition (81 of 273), ruling out the trivial
explanation that "the two halves never interact"; its gate set (`tdg, h, cx,
t`) is a classical-reversible circuit decomposed into Toffolis, which acts on a
computational-basis input state and stays in a computational-basis state
throughout its execution -- so it carries zero entanglement entropy by
construction, regardless of the depth or number of gates. For
`qft10.qasm`/`qft6.qasm` (gate set `cx, u`), the exact zero reflects the known
special case that the Quantum Fourier Transform applied to an all-zeros input
produces an exact product state. Both are honestly classically simulable
circuits, but for a reason this metric alone cannot distinguish from
Tindall-type compressibility -- another declared, not hidden, limitation: a
reading of 0% or close to 0% in this metric means "very probably cheap to
simulate classically", but by itself it does not say whether it is because the
state factorizes trivially (as here) or because it compresses well into a
tensor network of low bond dimension (as in Tindall et al.). Telling those two
cases apart would require inspecting the real structure of the state, not only
its entropy.

## Synthesis: what we can say now, with the comparison against a real external result

Testing this pipeline against a real, external, peer-reviewed benchmark -- the
"quantum utility" experiment of Kim et al. 2023 in Nature, not only our own
synthetic circuit families -- changes what we can honestly claim, in five
concrete points:

1. **The hardware-agnostic, QASM-as-input architecture holds against a real
   circuit family we did not design.** A 16-qubit subgraph extracted directly
   from the real coupling map of a device (`FakeTorino`), not drawn by hand,
   ran through the same unmodified `qasm_tool.py` used for our synthetic
   circuits, on all three hardware profiles, without circuit-specific code.
2. **That same real circuit family exposed and fixed a genuine false negative**
   in `recommend_techniques()` (the `qaoa_like_pattern` condition with a degree
   gate), because our synthetic test set never included a sparse (maximum
   degree 3) diagonal-cost circuit -- the fix generalizes the detector beyond
   dense QAOA-type graphs to any single diagonal Hamiltonian layer.
3. **Our own FTQC cost estimate for this circuit (12,854 physical qubits)
   quantifies exactly why IBM ran it as a NISQ+QEM experiment instead of
   waiting for fault tolerance** -- the QEM-vs-FTQC decision this whole project
   is based on is not hypothetical for this circuit; it is the decision IBM
   actually took.
4. **The ZNE mechanism itself is reproducible and quantifiable at a scale we
   can check completely against exact simulation**, not only citable from the
   paper: a genuine null result at shallow depth (noise bias below the
   statistical noise floor) and a genuine ~42% error reduction at a depth
   matched to the scale of the paper.
5. **The counterweight of Tindall et al. is the most consequential finding of
   this comparison**: it shows that circuit size and measured entanglement
   alone do not establish classical intractability, and that this blind spot is
   shared by every resource-estimation tool tried in this project, including
   ours. We do not treat it as a reason to discard the comparison, but as its
   main deliverable -- it motivated a new routine low-confidence metric
   (entanglement fraction, previous section) already integrated into the
   pipeline, and the most important result of that metric was a complication
   about our own flagship circuit, reported honestly instead of omitted.

## Toward new theory: three provable statements, not only calibrated rules

Most of this project consists of honestly calibrated empirical rules -- right
for a validation tool, but not new theory. The strongest patterns found so far
were taken (the ZX-calculus blind spot, the entanglement blind spot, and the
calibrated cost/reliability trade-off used by the decision and partial-QEC
sections) and for each one we asked whether it can be raised to a provable
statement. Two can, one only partially -- and that limit is reported with the
same honesty as the rest of the project. The three rest on different,
independent pieces of theory: Proposition 1 is a direct consequence of the
phase-polynomial theory of ZX-calculus (Kissinger & van de Wetering) plus the
linear independence of parity characters (Boolean Fourier/Walsh-Hadamard
analysis); Proposition 2 rests on the theorem of Markov & Shi on treewidth and
the cost of simulating tensor networks; Proposition 3, added in this revision,
needs no external theorem -- it is a direct algebraic consequence of the two
closed formulas (physical qubits of the surface code, and our own
Stim+PyMatching fit of the logical error rate) that this project already uses
empirically but about which it had never proved anything.

### Proposition 1 (proved): a structural condition under which ZX-calculus does not help

The already validated empirical rule (`zz_cost_operator_motif_fraction >= 0.8`
=> 0% measured T-count reduction, checked in 24/24 QAOA instances and on the
real circuit derived from IBM's heavy-hex) turns out to be a direct consequence
of the very phase-polynomial theory ZX-calculus rests on (Kissinger & van de
Wetering), and it can be stated and proved:

**Proposition 1.** Let `C` be a Clifford circuit with a single layer of
diagonal two-qubit rotations `{exp(i*theta_e*Z_a*Z_b) : e=(a,b) in E}` on a set
of qubit pairs `E` (written as a native diagonal gate, or as the sandwich
`CX(a,b); RZ(2*theta_e); CX(a,b)`), with all the edges of `E` distinct from
each other and every `theta_e != 0`. Then `full_reduce()` cannot reduce the
T-count of `C` below `|E|`, and `|E|` is also the minimum number of single-edge
`Z_aZ_b` rotation terms needed to realize the same diagonal unitary.

**Proof (summary).** In the phase-polynomial representation used by the
ZX-calculus rewrites, each diagonal term corresponds to a "phase gadget"
attached to the parity (linear Boolean function) `x_a XOR x_b`. The rules that
reduce the T-count work by FUSING two gadgets that share an IDENTICAL parity;
no other rewrite of `full_reduce()` changes the T-count. Since the edges of `E`
are distinct from each other, no pair of gadgets shares a parity here, so no
fusion ever applies -- the T-count does not change. For the second part: the
functions `x -> (-1)^(x_a XOR x_b)`, one per edge, are characters of `F_2^n`
restricted to distinct elements, and distinct characters of `F_2^n` are
linearly independent as real functions on `{0,1}^n` (a standard fact of Boolean
Fourier / Walsh-Hadamard analysis). The diagonal unitary implemented by `C` is
a non-zero linear combination, with coefficients `{theta_e}`, of exactly those
`|E|` linearly independent functions -- by linear independence, no set of fewer
than `|E|` terms can reproduce that combination for generic `theta_e`. QED.

**Corollary.** The empirical rule of `technique_advisor.py` is not only a
calibrated heuristic: for any circuit whose non-Clifford content is exactly one
layer of diagonal `ZZ` rotations on distinct edges (QAOA-style cost operators,
Trotter layers of Ising models, or any other single diagonal Hamiltonian
layer), 0% T-count reduction by `full_reduce()` is GUARANTEED, not only
observed. This also explains why the rule generalized correctly from dense QAOA
graphs to the sparse heavy-hex circuit (maximum degree 3): the proof never used
the density or degree of the graph, only that the edges are distinct and the
fusion mechanism -- exactly the fix made empirically in this project, now shown
to be the right generalization for a structural reason, not by chance.

**Declared scope (so as not to over-claim):** this is about a specific
rewriting system (phase-gadget fusion in ZX-calculus) and a specific family of
circuits (one diagonal layer of distinct edges). It does NOT claim that `|E|` T
gates is the global minimum over ANY Clifford+T circuit implementing the same
unitary (a stronger statement that would need the matroid-partitioning
machinery of Amy, Maslov & Mosca); it only claims that this specific, practical
rewriting system cannot do better -- which is exactly what the tool needs to
know before spending compute on `full_reduce()`.

### Proposition 2 (partial): treewidth as a necessary, not sufficient, condition

The bipartite entropy metric (earlier section) is an honest empirical proxy,
without a formal guarantee in either direction. There is an alternative with a
real theoretical basis in the tensor-network literature:

**Theorem (Markov & Shi, SIAM J. Comput. 2008).** If the tensor network
representing a quantum computation has treewidth `<= w`, the computation can be
simulated classically in time `poly(circuit size) * 2^O(w)`.

A direct application of this theorem was implemented
(`treewidth_simulability.py`): for each reference circuit, the STATIC
INTERACTION GRAPH is computed (qubits as vertices, one edge for each pair of
qubits that share some two-qubit gate at some moment, collapsed in time), and
its treewidth is bounded from above using two standard approximation heuristics
of `networkx` (`min_degree`, `min_fill_in`), reporting the smaller of the two
-- each heuristic returns a VALID tree decomposition, so its width is a
legitimate upper bound of the real treewidth, whether or not the heuristic is
optimal.

**The scope limit, declared honestly.** The theorem is proved for the tensor
network of the COMPLETE circuit, which encodes time as well as topology; the
static interaction graph we compute collapses all the time steps into a single
topology. This makes the computed bound exact and valid ONLY for one layer of
O(1) depth on that topology -- a real, proved statement about HARDWARE
CONNECTIVITY, independent of the depth of the circuit, but NOT by itself a
valid bound on the cost of simulating an arbitrarily deep circuit on that
topology. The physical reason why a static-topology bound does not
automatically extend to arbitrary depth is exactly what we already measured
directly: entanglement can grow with depth even on a fixed, sparse topology of
low treewidth, until it saturates the volume-law limit. The treewidth of the
static topology is therefore a NECESSARY (structural, topological, proved)
condition for a topology-driven classical shortcut to exist, but -- unlike
Proposition 1 -- we do not claim that it is sufficient for deep circuits; that
requires combining it with the (weaker, empirical) evidence of entanglement
growth.

**Results on the reference circuits, which make this concrete rather than
abstract:**

| Circuit | treewidth (static) | 2^tw (bound per layer) | Entropy fraction |
|---|---:|---:|---:|
| `kicked_ising_analog_16q_deep` | 1 | 2 | 59.5% |
| `vqe_ansatz` | 1 | 2 | 39.5% |
| `adder8` | 2 | 4 | ~0% |
| `grover` | 4 | 16 | 28.8% |
| `qaoa_farm` | 4 | 16 | 63.4% |
| `qft6` | 5 | 32 | ~0% |
| `random_circuit8` | 5 | 32 | 54.2% |
| `shor_like_sequential` | 8 | 256 | 29.2% |
| `qft10` | 9 | 512 | ~0% |

The most informative row is `kicked_ising_analog_16q_deep`: its static topology
(a real subgraph derived from heavy-hex) has treewidth 1 -- the most favorable
structural score of all the circuits tried, exactly consistent with the sparse,
tree-like heavy-hex connectivity Tindall et al. exploited -- but its MEASURED
entanglement fraction is 59.5%, the highest of any circuit in this table,
closer to a volume law than any other reference circuit. This is exactly the
case that the declared scope limit of Proposition 2 predicts and that the
mechanism of Proposition 1 cannot address: a favorable, proved topological
condition does NOT stay favorable by itself as depth grows. Reading the two
metrics together, not just one, is the real honest contribution of this
section: `shor_like_sequential.qasm` (treewidth 8, entropy 29.2%) has neither
the strongest topological guarantee nor a saturated entanglement reading --
which is exactly why a classical shortcut could not be ruled out for our own
flagship circuit, and this table shows precisely why no single number --
neither treewidth alone nor entropy alone -- would have settled the question.

## Formalizing QEM-vs-FTQC as a constrained optimization problem (with an explicit QEC gap)

Unlike Propositions 1 and 2, this is NOT a theorem -- it is a FORMALIZATION:
turning the if/else comparison that already existed in this project
(`decide_regime()` in `comparative_benchmark_multi.py`, which compared expected
QEM vs FTQC time case by case) into an explicit, auditable decision problem,
built entirely from pieces this project already validated separately: our own
FTQC estimator with Litinski factories, the empirically measured QEM success
rate (actual noisy simulation, not a formula), and the classical-shortcut
certificate of Propositions 1-2.

**Definition.** Given a circuit profile `P=(n, tcount, tw, ef)` (qubits,
T-count, static treewidth, final entanglement fraction), a hardware context
(`p_2q`, physical qubit budget `B`), and a target reliability threshold
`epsilon in (0,1]`:

```
regime* = argmin_{r in {QEM, FTQC}} Cost(r)
          subject to  Reliability(r) >= epsilon  and  Cost(r) <= B
```

with `Cost(QEM) = n` (physical qubits, no code overhead), `Reliability(QEM) = `
success fraction MEASURED by `simulate_expectation()` (an empirical quantity,
not a formula), `Cost(FTQC) = physicalQubits` from our own estimator with
factories, and `Reliability(FTQC) = 1 - error_budget` (achieved by construction
if feasible). Before solving this problem, the classical-shortcut notice of
Propositions 1-2 is consulted first (not binding). **When the feasible set is
empty** -- neither does QEM reach epsilon, nor does FTQC fit in `B` -- a
QUANTIFIED GAP is reported instead of forcing an answer: exactly the space a
partial (not fully fault-tolerant) QEC scheme would have to fill, and which
this project does not yet have an estimator to cover.

**Executed, not only defined** (`regime_decision.py`), on the reference
circuits (`B=1,121` physical qubits, the largest publicly reported real
superconducting processor -- IBM Condor, cited only as an order-of-magnitude
reference; `epsilon=0.5`, the same usability threshold already used in the
dashboard):

| Circuit | QEM (reliability) | FTQC qubits | Chosen |
|---|---:|---:|---|
| grover, qft6/10, qaoa\_\*, random8, vqe | 1.00 | 5.4k-10.1k | QEM |
| adder8 | 0.75 | 13.8k | QEM |
| **shor\_like\_sequential (flagship)** | **0.00** | 29.7k | **GAP** |

**The honest result: mostly a null result, with one real gap.** At the qubit
scale of this project's reference circuits, the FTQC cost never fits in the
declared budget, so the formalized procedure chooses QEM by default on eight of
nine circuits -- a declared limitation of the reference set (too small to show
a genuine crossover in favor of FTQC; the separate sweep of
`ftqc_crossover_sweep.py` already showed that those crossovers do exist at
other parameter combinations). The only circuit where the formalization really
contributes is our own flagship, `shor_like_sequential.qasm`: the measured QEM
reliability is exactly 0% on this hardware profile, FTQC costs 29,654 physical
qubits (~26x the declared budget), and the procedure reports this directly as
an unresolved GAP -- reliability short by 0.5, qubits short by 28,533 --
instead of choosing by default whichever regime runs without error. That it is
exactly the same circuit Propositions 1-2 could not rule out as a classical
shortcut is not a manufactured coincidence: it is what happens when a formal
decision procedure is honestly applied to the circuit this project repeatedly
used as its hardest example, instead of only to circuits chosen because the
answer looks clean.

## A first attempt to fill the gap: a partial-distance QEC sweep

`regime_decision.py` deliberately stopped at reporting the gap instead of
guessing a regime for which this project has no estimator. A concrete step was
taken to try to close it, instead of leaving it only declared: the two pieces
the full FTQC estimator already uses (our own logical-error-rate fit with
Stim+PyMatching, and the physical-qubit formula of the surface code) do not, in
themselves, require solving for the LARGE distance `d` demanded by a strict
error budget. `solve_min_distance()` only looks for that large `d`; nothing
prevents SWEEPING the same two formulas from small `d` upward, to see whether a
partial distance (insufficient for asymptotic fault tolerance, but enough to
bring the logical error below the raw physical error, at a much lower qubit
cost) reaches the reliability threshold within the budget.

**Method, and its honest limit** (`partial_qec_sweep.py`): for each odd `d`
from 3 to 51, `cost(d) = n*(2d^2+3d-1) + Litinski factory qubits(d)` and
`reliability(d) = (1-p_logical(d))^tcount` are computed using the project's
already validated fit, and the lowest-cost `d` that meets the threshold within
the budget is reported, or an honest failure if none does. **This is NOT a
validated partial-QEC scheme** -- it is an extrapolation of a surface-code
threshold model calibrated (through Stim+PyMatching) in the range of distances
used for the full FTQC estimates, evaluated here at distances below that
calibrated range; whether the fit stays accurate that low was not checked
separately, and it is declared as such instead of presenting the sweep with
more certainty than it has.

**Result on the gap circuit** (`shor_like_sequential.qasm`, n=16, tcount=3,930,
p_2q=0.0032): the reliability crosses the 0.5 threshold between d=11 (41%,
7,046 qubits) and d=13 (68%, 9,734 qubits) -- about ONE THIRD of the cost of
the full fault-tolerance estimate (29,654 qubits at d=23) for the same
reliability threshold used in the rest of the project. But 9,734 qubits is
still ~9x the declared budget of 1,121, so not even this cheaper route closes
the gap at this budget; the honest output of the sweep is `GAP`, not a false
positive. The useful finding is narrower and, we believe, more useful than
either extreme alone: partial distance buys a real, quantified ~3x reduction in
physical qubit cost for the same reliability threshold -- exactly the kind of
number a near-term hardware roadmap needs, even though it is still not enough
to make `shor_like_sequential.qasm` runnable within a realistic qubit budget
today.

### Rephrasing the question: not pass/fail, but which confidence quartile it falls in

A hard budget does not have to give a binary answer. A second query was added
(`best_feasible_within_hard_budget()`) that asks something different and more
honest: given that the budget `B` is fixed and non-negotiable, what is the BEST
reliability achievable at all (the largest `d` that still fits in `B`, without
demanding that it meet any entry threshold), and in which confidence quartile
does it fall -- `[0,25%)` low, `[25,50%)` low-moderate, `[50,75%)` moderate,
`[75,100%]` high?

Sweeping the budget itself for `shor_like_sequential.qasm`:

| Budget B | Best d | Reliability | Quartile |
|---:|---:|---:|---|
| 1,121 (declared) | 3 | ~0% | low |
| 2,000 | 5 | ~0% | low |
| 5,000 | 9 | 12.6% | low |
| 8,000 | 11 | 40.8% | low-moderate |
| 10,000 | 13 | 67.8% | moderate |
| 15,000 | 15 | 84.6% | high |

At this project's declared budget (1,121 qubits), the honest answer is not "no
code helps" in the abstract -- it is that even the cheapest possible
surface-code patch (d=3) already consumes more than half of the budget while
delivering practically no protection (reliability ~1e-12, lowest quartile): the
budget is simply too small relative to this circuit's T-count for ANY distance
to matter yet. The reliability only leaves the lowest quartile when the budget
reaches ~5-8x the declared one. This is a more useful statement than a single
pass/fail bit: it tells the reader exactly how much the budget would have to
grow before partial QEC is worth considering for this circuit, instead of
leaving "the budget is insufficient" as an unquantified dead end.

## Proposition 3: the monotonicity of the calibrated cost/reliability trade-off, and why the sweep is correct (not just works)

The two previous sections (the QEM-vs-FTQC formalization and the partial-QEC
sweep) depended on two assumptions that were only declared as COMMENTS in the
code, never proved: that the cost grows monotonically with the distance `d` (so
an ascending sweep that stops at the first value exceeding the budget is safe),
and that the reliability also grows monotonically with `d` (so the largest `d`
that fits in a hard budget is automatically the one with the best achievable
reliability, and the quartile "ladder" of the budget table cannot go backwards
as the budget grows).

It turns out that both assumptions are PROVABLE directly, without any external
theorem from the literature -- only algebra applied honestly to the two closed
formulas this project already validated and uses:

- `Cost(d) = n*(2d^2+3d-1) + 22*d^2` (data qubits checked against Stim, plus
  one Litinski distillation factory) is a parabola in `d` with a positive
  leading coefficient and vertex at `d* < 0` -- therefore it is STRICTLY
  INCREASING for every `d >= 3`, whatever `n` is.
- `Reliability(d) = (1 - A*(p/p_th)^((d+1)/2))^tcount`, using our own
  Stim+PyMatching fit: since `p/p_th < 1`, the term `(p/p_th)^((d+1)/2)`
  strictly decreases as `d` grows (a growing exponent on a base smaller than
  1), so the logical error decreases and the reliability strictly increases in
  `d`.

From this follow, as a corollary, two things that used to be only design
assumptions: (1) `sweep_partial_qec()` and `best_feasible_within_hard_budget()`
can stop at the first threshold crossing instead of sweeping exhaustively up to
`d_max` -- it is a PROVED optimality guarantee, not only an efficiency
shortcut; and (2) the confidence-quartile ladder can never drop a quartile as
the budget increases -- it is a structural property of the calibrated model,
not a coincidence of the six budget values that were swept.

**Declared limit, with the same honesty as always:** this proves that the
ALGORITHM is correct GIVEN the calibrated model -- it does NOT validate that
the model itself is accurate at small distances, which the previous section
already declares as an extrapolation outside the calibrated range. A model with
wrongly fitted constants at `d=3` would still satisfy this proposition just the
same (monotonicity is a property of the functional FORM `A*r^((d+1)/2)`, not
evidence that the constants are accurate there) -- they are two independent
questions, and this proposition only answers the first.

## Stress test: scale, learned predictors (ML), and operational cost

Everything measured so far was calibrated on the dataset of 98 instances / 9
families (circuits up to 20 qubits) or on the 9 reference circuits. Four
questions were left open by that scope: does the deployed rule generalize to
circuits genuinely larger than those used to calibrate it?, does combining
features with standard ML improve the prediction when evaluated with the SAME
LOFO honesty as the rest of the project?, how expensive is it to run this
pipeline in practice?, and what does all this imply for planning as hardware
evolves? The 4 were answered with new experiments, not with more claims.

**1) Generalization to scale.** 21 new, never-seen circuits were generated,
reusing the same family generators of the original dataset but at larger sizes
-- up to 32 qubits (GHZ), against a previous maximum of 20. Three QFT instances
(n=16,20,24) INITIALLY failed to export to QASM because of a
numerical-precision bug (a phase value that is too small is formatted in a way
that pyzx reads as an unbound variable) -- this bug, and two more that this
same stress test found, were fixed in the same session (see point 3.5 below).
With the ground truth now available for 21/21 instances: the ALREADY DEPLOYED
rule, evaluated on the 19 that also run in reasonable time through the full
pipeline (see 3.5 for why 2 are left out), is right 73.7% of the time, against
a trivial baseline of 57.9% on that same set -- better than its own
in-distribution LOFO result (70.4%, which does not beat the baseline). The two
real failures are informative: it failed on the 4 large QAOA instances (the
diagonal-motif detector that got 24/24 right on the original dataset did not
trigger here), and it failed on one random instance where ZX-calculus actually
INCREASED the T-count (-3.8%) -- a case the rule has no way to anticipate.

**2) Does combining features with Machine Learning help, evaluated honestly?**
An earlier iteration of this project trained a decision tree (85.1%) and a
logistic regression (88.8%) combining several features, but with ORDINARY
5-fold cross-validation -- not LOFO -- on a smaller dataset. That combined
approach had never been re-evaluated with the same LOFO honesty already applied
to the single-feature rule. It was done here: both models, with ALL the
structural features already computed for the 98 instances (including the
tensor-network contraction cost, previously used only for a 9-point
correlation, here as a real per-instance feature), evaluated with a real
`LeaveOneGroupOut` by family.

Honest result, with a genuine nuance: **negative, confirmed** -- combining
features with standard ML, evaluated on never-seen families, does NOT beat the
majority baseline (62.2% logistic regression, 52.0% tree, both below 66.3%) --
the already deployed single-feature rule (70.4% LOFO) is still the best honest
predictor that generalizes to a new family found in the whole project.
**Nuance, new** -- those SAME models, trained once on the full 98 instances and
evaluated on the 19 large circuits of point 1 (new instances, but from families
ALREADY seen, only at a never-seen scale), reach 94.7% -- clearly beating both
the baseline and the deployed rule (73.7%) on that same set. They are two
different generalization questions: ML here fails to generalize to a new
FAMILY, but generalizes well to a new SCALE of a known family. Reporting both
numbers, not only the favorable one, is the point.

**3) Operational cost of the decision layer itself.** A decision layer is only
useful if computing its recommendation is cheap enough to run before
dispatching a job. The real end-to-end pipeline was measured (`profile_circuit`
+ `recommend_techniques`) -- the numbers below are AFTER the 3 fixes of point
3.5: `vqe_ansatz.qasm` (8 qubits) 0.06s, `qft10.qasm` (10 qubits) 0.18s,
`qaoa_farm.qasm` (17 qubits) 0.41s, `adder8.qasm` (18 qubits) 0.99s -- and the
flagship circuit (`shor_like_sequential.qasm`, 16 qubits, thousands of gates),
which BEFORE took 44.4s, now takes 11.6s (-74%). The remaining cost is pyzx's
own QASM parser (a third-party library, not code of this project). Honest
conclusion: the pipeline is already practical to run online, today, even on the
heaviest circuit of this project.

**3.5) The 3 bugs found, fixed in the same session.**

- **Bug 1 -- duplicated `profile_circuit()`:** the pattern used almost
  everywhere in this project (`p = profile_circuit(path)` followed by
  `recommend_techniques(path)`) computed the full profile TWICE, because
  `recommend_techniques()` always recomputed it internally whether or not the
  caller already had it. *Fix:* `recommend_techniques()` now accepts an
  optional `profile=` and skips the recomputation if it is given; the only real
  caller with this pattern was updated (`qasm_tool.analyze_circuit`). *Effect
  measured on the flagship circuit:* 44.4s -> 11.6s.
- **Bug 2 -- exponential memory allocation in the QCP tracker (the real cause
  of the >60s hangs):** in `qcp_bounded_tracker.py`, EVERY merged qubit group
  -- even one about to be marked `known=False` (give up tracking, the mechanism
  that should keep this cheap) -- unconditionally allocated a state vector of
  size `2**group_qubits` in its constructor, BEFORE checking whether it would
  ever be used. *Fix:* the constructor now receives a `known` flag and skips
  the allocation entirely when it is `False` (no code reads `.state` for an
  unknown group, so it was never needed). *Effect measured directly on the
  circuit that hung* (`Adder_n10`, 22 qubits): >60s (killed) -> 0.18s.
- **Bug 3 -- unreadable scientific notation in the exported QASM:**
  `qiskit.qasm2.dumps()` writes very small angles in scientific notation (e.g.
  `9.587...e-05`); pyzx's QASM parser cannot read it and fails with a
  misleading "unbound variable" error. Checked directly: the SAME value in
  plain decimal notation parses without problems. *Fix:* a new utility
  (`qasm_safe_export.py`) that rewrites any literal in scientific notation to
  its decimal equivalent before passing the text to pyzx. *Effect:* the 3 QFT
  instances that used to fail now parse and measure correctly -- ground truth
  available for 21/21 circuits (18/21 before).
- **A fourth finding, made while fixing the previous 3, different from a bug of
  our own:** once Bug 2 stopped hiding it, a separate real cost appeared -- the
  exact entanglement check (`_final_state_entanglement_fraction`), already
  limited to <=24 qubits, is expensive NEAR that very limit for some circuits
  (e.g. `GHZ_n24`, only 24 gates, still took >40s) -- the bottleneck seems to
  be memory, not the number of gates. The limit was lowered from 24 to 20
  qubits, the largest size confirmed fast in practice, instead of leaving a
  limit that in theory "degrades gracefully" but in practice hung the pipeline
  before reaching that degradation.
- **What remains open, honestly:** pyzx's QASM parser (a third-party library)
  is slow for circuits with many DISTINCT phase literals -- not because of the
  number of qubits -- and QFT has O(n^2) of them. Measured directly: `QFT_n16`
  2.3s, `QFT_n20` 25.2s, `QFT_n24` did not finish in several minutes. This is
  not a bug of this project and fixing it is out of scope -- that is why the
  accuracy test of point 1 specifically excludes `QFT_n20`/`n24` (19 of 21
  circuits), although their actual ZX-calculus gain COULD be measured without
  running the full pipeline.

**4) What this implies for planning as hardware evolves.** Putting the 3
previous points together with the crossover sweep and the budget quartile
table: (i) the regime decision is not fixed -- as the declared budget grows
along the trajectory of that table (1,121 -> 15,000), the same flagship circuit
goes from the lowest-confidence quartile to the highest WITHOUT changing
anything in the circuit -- a hardware roadmap and a circuit-reduction roadmap
answer the same question from two sides and should be planned together; (ii)
since Proposition 3 proves that this progression cannot reverse, a team can
commit to re-running the sweep as the budget grows, trusting that the
reliability only improves; (iii) since the deployed rule degrades gradually,
not catastrophically, at larger scale (15.8 points above the baseline out of
distribution), it is still reasonable to consult it automatically before
dispatching, as long as its two known failure modes (large, sparse QAOA; rare
instances of negative gain) are flagged for manual review; and (iv) the
operational-cost finding identified a concrete engineering priority -- removing
the duplicated call to `profile_circuit()` and bounding the cost of QCP
tracking -- and both were fixed in the same session (point 3.5), lowering the
latency of the flagship circuit by 74% (44.4s -> 11.6s) and completely removing
the >60s hangs, leaving pyzx's QASM parser (a third-party library) as the only
remaining bottleneck, already identified and outside our scope to fix.

## Does mid-circuit measurement really deliver the reuse this project has been estimating?

Everything above measures the POTENTIAL for reuse from the static structure of
the circuit (`qubit_reuse_potential_fraction`, `max_concurrent_qubits`) -- no
reference circuit, until now, really used mid-circuit measurement + classical
feedback to REALIZE that potential. A real one was built: Iterative Phase
Estimation (IQPE, Griffiths & Niu 1996, also called the "semiclassical QFT") --
the textbook technique for replacing an n-qubit QFT-based phase readout with A
SINGLE ancilla reused n times, with classically conditioned phase corrections
that replace the coherent controlled-phase network of the inverse QFT --
exactly the mechanism this project's reuse metrics were designed to anticipate,
and directly relevant to the QFT/phase-estimation circuits (`qft6/10.qasm`,
`shor_like_sequential.qasm`) already used throughout the project.

**Correctness first, not only the qubit count.** Both versions were implemented
in Qiskit (`qc.if_test` for the classical feedback) and it was checked -- not
assumed -- that the iterative version reproduces EXACTLY the same output bits
as the standard version, with 100% measured probability over 200 shots, for
four independently chosen test phases. The saving is then exactly what theory
predicts, and independent of the precision: from 5 to 2 declared-and-concurrent
qubits for 4 counting bits (60% reduction), and -- unlike any other reuse case
measured earlier in this project -- this ratio IMPROVES the more precision bits
are requested, because the iterative version always uses 2 qubits whatever n
is.

**An honest architectural limitation this really exposes.** This project built
its central pipeline on the "QASM in, hardware-agnostic" promise. That promise
was tested against this real circuit instead of assuming it holds, at two
levels:

- **Export**: Qiskit CANNOT serialize the classically conditioned circuit to
  OpenQASM 2 at all (`"OpenQASM 2 only supports register-equality
  conditions"`), although export to OpenQASM 3 does work.
- **Ingestion**: although `pyzx` -- the engine under
  `technique_advisor.profile_circuit()`, the entry point of the WHOLE analysis
  pipeline of this project -- documents support for OpenQASM 3 `if` statements,
  passing it that exact, valid OpenQASM 3 file FAILS (`TypeError: Phase
  expression 'out[0]' contains unbound variables`), and it was confirmed that
  the failure is not specific to pyzx but reaches `profile_circuit()` itself.

This project's approach of "avoid vendor-specific code, just take QASM" had
only been put to the test, until now, on static circuits; real dynamic circuits
with classical feedback -- exactly the mechanism whose benefit this project's
reuse metrics have been estimating -- are currently OUTSIDE what the pipeline
can really ingest. This is reported as a genuine, previously undiscovered scope
limitation, not as a footnote: the tool that measures reuse potential cannot
yet analyze the class of circuit that most directly realizes it.
