"""
PRE-decision layer: before running any reduction technique (ZX,
teleportation, AND-gate, QCP, deferred uncomputation), measure cheap metrics
of the circuit (gates, qubits, interaction degree, candidate ancillas) and use
the THRESHOLDS this project measured -- not invented numbers -- to predict
which techniques are worth trying.

This is a heuristic calibrated on a small sample (4 circuit families + 9
QOBLIB instances from an earlier benchmark) -- it is declared as such, not as
a validated general classifier. The goal is to automate Part 4.6 of the report
(which technique suits which kind of circuit) instead of leaving it as a
qualitative table.
"""

import warnings
warnings.filterwarnings("ignore")

import collections

import networkx as nx
from . import circuit as _circuit
from .simulate import bipartite_entropy as _bipartite_entropy, statevector as _statevector

from ._qasm import load_pyzx
from .hypergraph import CircuitHypergraph, resource_report
from .qcp_tracker import run_tracker
from .sparsifiability import spectral_sparsifiability
from .synthesis import classify_non_clifford


_PARAMETRIZED_TWO_QUBIT_GATES = {"rzz", "crz", "cp", "rxx", "ryy", "cu1", "cry", "crx"}
# `rz` (1 qubit) is ALSO included: checked directly that
# `qaoa_farm.qasm`/`qaoa_small_test.qasm` use no gate from the list above --
# their cost operator is already written decomposed as CX; RZ(2*gamma); CX
# (the standard way to implement exp(-i*gamma*ZZ)), so the repeated gamma
# angle lives in the intermediate `rz` gate, not in a named two-qubit gate.
# Adding it was checked to be safe: none of the other 7 reference circuits
# uses `rz` at all (adder8, qft10, random8, vqe_ansatz, grover), so this
# change introduces no new risk of false positives.
_PARAMETRIZED_SINGLE_QUBIT_GATES_IN_ZZ_DECOMPOSITION = {"rz"}


_NATIVE_DIAGONAL_TWO_QUBIT_GATES = {"rzz", "cp", "crz", "cu1"}
# These gates ARE already, atomically, exp(-i*theta*Z_aZ_b) (or an equivalent
# phase) -- they do not need the CX;RZ;CX sandwich because they are not
# decomposed; they count as a diagonal motif directly, whatever theta is.


def _zz_cost_operator_motif_fraction(qasm_path: str, qc=None) -> float:
    """GENERALIZATION (v3) of what was originally called the "QAOA"
    signature: the real mechanism that makes ZX-calculus reduce nothing is
    not "it is QAOA" -- it is that the circuit implements a single
    Z-DIAGONAL HAMILTONIAN LAYER (a sum of mutually commuting Z_aZ_b terms,
    of the form exp(-i*theta*Z_aZ_b) per edge). This follows from the
    phase-polynomial theory behind ZX-calculus (Kissinger & van de Wetering):
    the real power of `full_reduce()` to lower T-count comes from fusing
    spiders ACROSS non-diagonal bases (Hadamard edges); if ALL the
    non-Clifford part of the circuit is already one diagonal layer, fused as
    far as possible by construction, there is nothing left to fuse -- it is a
    structural result, not only an empirical one. This applies to QAOA (the
    case that motivated the original rule) but ALSO to any other ansatz with
    a single diagonal Hamiltonian layer: Ising VQE, QUBO, other solvers of
    the "diagonal cost + mixer" type.

    TWO equivalent ways of writing that term are detected, so as not to be
    tied to one specific decomposition:
      1. the sandwich CX(a,b); RZ(theta); CX(a,b) (the "decomposed" form,
         which this project's circuit generators use and which motivated the
         original false positive/negative finding)
      2. a NATIVE two-qubit diagonal gate (`rzz`, `cp`, `crz`, `cu1`) applied
         directly on that edge -- the way a backend with a native rzz gate
         (e.g. trapped-ion) or a transpiler that does not decompose would
         write the same thing.
    Both forms are angle-agnostic by construction (theta can differ per edge,
    as in QAOA with edge weights, and it is still detected).

    Declared limitation: the scan for the CX;RZ;CX sandwich still looks at
    CONTIGUOUS TRIPLETS (not a full commutation analysis), so a circuit
    reordered by a transpiler could evade that branch of the detection -- it
    is declared as a known limit and not solved here.

    Returns the fraction of interaction-graph edges that DO show either form
    (0.0 if there is none).

    ``qc``: the circuit already parsed (``qregime.circuit``), to skip re-parsing."""
    if qc is None:
        qc = _circuit.load(qasm_path)
    data = qc.gates()
    motif_edges = set()
    total_two_qubit_edges = set()
    for i in range(len(data)):
        instr = data[i]
        if len(instr.qubits) != 2:
            continue
        a, b = instr.qubits
        edge = (min(a, b), max(a, b))

        if instr.name in _NATIVE_DIAGONAL_TWO_QUBIT_GATES:
            total_two_qubit_edges.add(edge)
            motif_edges.add(edge)
            continue

        if instr.name != "cx":
            total_two_qubit_edges.add(edge)
            continue
        total_two_qubit_edges.add(edge)
    # look for the sandwich CX(a,b) ... RZ ... CX(a,b) in contiguous triplets
    # (allowing one-qubit gates in between)
        j = i + 1
        saw_rz = False
        while j < len(data) and j < i + 4:
            nxt = data[j]
            nxt_qubits = set(nxt.qubits)
            if len(nxt.qubits) == 1 and nxt_qubits <= {a, b}:
                if nxt.name == "rz":
                    saw_rz = True
                j += 1
                continue
            if (nxt.name == "cx" and len(nxt.qubits) == 2
                    and set(nxt.qubits) == {a, b}):
                if saw_rz:
                    motif_edges.add(edge)
                break
            break
    if not total_two_qubit_edges:
        return 0.0
    return len(motif_edges) / len(total_two_qubit_edges)


def _qaoa_repeated_angle_signature(qasm_path: str, qc=None) -> bool:
    """Addresses the root cause of the false positive reported on
    `shor_like_sequential.qasm`: the original `qaoa_like_pattern` looked only
    at the shape of the graph (maximum degree, spectral sparsity) and NEVER
    checked the real mechanism that distinguishes a QAOA cost operator --
    that its two-qubit gates are PARAMETERIZED rotations
    (exp(-i*gamma*Z_aZ_b)) with the SAME angle gamma repeated on every edge of
    the graph. Checked directly: `shor_like_sequential.qasm` is made only of
    `u` (1 qubit) and `cx` (2 qubits, FIXED, no parameter) gates -- zero
    parameterized two-qubit gates, so it cannot have this signature no matter
    how densely or sparsely connected its interaction graph is.
    `qaoa_farm.qasm` and `qaoa_small_test.qasm`, in contrast, do have exactly
    1 distinct angle repeated in 100% of their parameterized two-qubit gates
    -- the real signature.
    Returns False (no QAOA signature possible) if the circuit uses NO
    parameterized two-qubit gate; if it uses any, True only if a single angle
    dominates (>=30% of those instances).

    ``qc``: the circuit already parsed (``qregime.circuit``), to skip re-parsing."""
    if qc is None:
        qc = _circuit.load(qasm_path)
    relevant_gate_names = _PARAMETRIZED_TWO_QUBIT_GATES | _PARAMETRIZED_SINGLE_QUBIT_GATES_IN_ZZ_DECOMPOSITION
    angles = []
    for instr in qc.gates():
        if instr.name in relevant_gate_names and instr.params:
            angles.append(round(float(instr.params[0]), 6))
    if not angles:
        return False
    most_common_count = collections.Counter(angles).most_common(1)[0][1]
    return (most_common_count / len(angles)) >= 0.3


_MAX_QUBITS_FOR_EXACT_ENTANGLEMENT_PROBE = 20
# FIXED (after measuring real latency while fixing the 3 scaling bugs found in
# the large-scale generalization test): the previous limit (24) was ONLY about
# qubits and did NOT bound the actual time -- measured directly,
# `Statevector.from_instruction` + `partial_trace` completes in 6-12s at 20
# qubits (acceptable for online use) but hangs for more than 40s at 22-24
# qubits even for circuits with few gates (e.g. GHZ_n24, only 24 gates, hung
# all the same) -- memory (2^24 amplitudes ~256MB, plus the intermediates of
# partial_trace) seems to be the real bottleneck, not the number of gates. The
# limit is lowered to 20 qubits, the largest value confirmed empirically to be
# fast, instead of keeping one that in theory "degrades gracefully" but in
# practice hangs the whole pipeline before that degradation is reached.


def _final_state_entanglement_fraction(qasm_path: str, qc=None):
    """Cheap, SINGLE-POINT version (only the final state, not the complete
    growth curve by depth) of the metric implemented and validated in
    `entanglement_growth.py` -- see that file for the full motivation (a
    direct answer to the weak point found when comparing against Tindall et
    al. 2023 on IBM's "quantum utility" experiment: our own resource
    estimators, like Azure's, never ask whether the circuit has structure
    that is classically exploitable through tensor networks / low bond
    dimension).

    Computes the bipartite entanglement entropy (von Neumann, in bits) of the
    FINAL STATE of the circuit over the simplest possible cut (first half of
    the qubits vs second half, by register index), and reports it as a
    fraction of the theoretical maximum for that cut size (min(n_a, n_b)
    bits).

    SAME declared limitation as in `entanglement_growth.py`: this bipartition
    is not necessarily the best cut for detecting tree-like compressibility (a
    cut informed by the real geometry of the interaction graph could be more
    representative); it is a cheap FIRST APPROXIMATION for routine use in the
    pipeline, not a rigorous bond-dimension analysis of an optimized MPS (that
    would need a tensor-network library, which this project does not have
    installed).

    Returns None (graceful degradation, not an error) for circuits above
    `_MAX_QUBITS_FOR_EXACT_ENTANGLEMENT_PROBE` qubits, where the exact
    statevector is no longer practical.

    ``qc``: the circuit already parsed (``qregime.circuit``), to skip re-parsing."""
    if qc is None:
        qc = _circuit.load(qasm_path)
    n = qc.num_qubits
    if n < 2 or n > _MAX_QUBITS_FOR_EXACT_ENTANGLEMENT_PROBE:
        return None
    n_a = n // 2
    max_entropy_bits = min(n_a, n - n_a)
    if max_entropy_bits == 0:
        return None
    s_bits = _bipartite_entropy(_statevector(qc), n, n_a)
    return s_bits / max_entropy_bits


def profile_circuit(qasm_path: str, n_pcm_probe: int = 4):
    return profile_circuit_and_parse(qasm_path, n_pcm_probe)[0]


def profile_circuit_and_parse(qasm_path: str, n_pcm_probe: int = 4):
    """:func:`profile_circuit`, plus the parsed pyzx circuit (basic gates),
    so callers that need it again (e.g. the treewidth certificate) do not
    parse the file a second time. Each file is parsed once with pyzx and
    once with ``qregime.circuit``."""
    qc = _circuit.load(qasm_path)
    # Validate declared sizes and gate expansion before PyZX allocates its
    # graph. These checks bound work caused by tiny, adversarial QASM files.
    qc.basis_ops()
    circuit = load_pyzx(qasm_path).to_basic_gates()
    hg = CircuitHypergraph(circuit)
    metrics = resource_report(circuit, hypergraph=hg)
    ig = hg.interaction_graph()

    degrees = [d for _, d in ig.degree()]
    avg_degree = sum(degrees) / len(degrees) if degrees else 0
    max_degree = max(degrees) if degrees else 0

    # cheap heuristic for "ancilla that could be discarded": a qubit whose
    # LAST use in the circuit comes before the middle of the circuit (it stays
    # idle the rest of the time) -- a proxy, not an exact proof that it
    # returns to |0>, and declared as such
    first_use, last_use = {}, {}
    for he in hg.hyperedges:
        for q in he["qubits"]:
            if q not in first_use:
                first_use[q] = he["index"]
            last_use[q] = he["index"]
    midpoint = len(hg.hyperedges) / 2
    ancilla_candidates = sum(1 for q, idx in last_use.items() if idx < midpoint)

    # NEW METRIC (motivated by a real question: "can physical qubits be
    # reused, with the help of mid-circuit measurements?"): instead of the
    # crude proxy above (before/after the midpoint), compute the MINIMUM
    # number of simultaneous logical "slots" the circuit really needs,
    # treating each qubit as an activity interval [first_use, last_use] and
    # finding the maximum number of overlapping intervals at any point --
    # exactly the classic register-allocation problem through interval-graph
    # coloring (if a logical qubit may be measured+reset and its physical slot
    # reused for another logical qubit that has not started yet). Checked on
    # the 9 reference circuits: most have no margin (concurrent == declared),
    # but `shor_like_sequential.qasm` does (16 declared, 11 actually
    # concurrent, 31% margin) and `vqe_ansatz.qasm` even more (8 declared, 3
    # concurrent, 62% margin).
    events = []
    for q in first_use:
        events.append((first_use[q], 1))
        events.append((last_use[q] + 0.5, -1))
    events.sort()
    concurrent, max_concurrent_qubits = 0, 0
    for _, delta in events:
        concurrent += delta
        max_concurrent_qubits = max(max_concurrent_qubits, concurrent)

    # opportunity for bounded QCP tracking at a modest budget (n_pcm_probe)
    # with genuinely superposed input -- a proxy for "how globally entangling
    # is the circuit by design"
    # BUG FIXED: the ALREADY PARSED `circuit` (from earlier in this function)
    # is passed instead of letting run_tracker() parse the same QASM file
    # again from scratch -- for this project's flagship circuit this avoids
    # paying the dominant cost of the pipeline (the pyzx parser) twice for the
    # same call.
    qcp = run_tracker(qasm_path, n_pcm=n_pcm_probe, superpose_inputs=True, circuit=circuit)

    # spectral sparsity of the interaction graph (Spielman-Srivastava): the
    # BEST honest predictor found for "does ZX-calculus help?", 70.4%
    # leave-one-family-out accuracy over the 98 complete instances of this
    # project's dataset (see benchmarks/README.md) -- it replaces the previous
    # decision-tree rule (43-47% LOFO)
    sparsifiability = spectral_sparsifiability(ig, tol=0.20, max_frac=0.9)

    # "tcount" is pyzx's count: one per non-Clifford phase. A fault-tolerant
    # estimate needs the T gates after synthesizing the arbitrary rotations
    # (see qregime.synthesis), so the split is kept here too.
    non_clifford = classify_non_clifford(circuit)

    return {
        "num_qubits": metrics["num_qubits"],
        "num_gates": metrics["num_gates"],
        "tcount": metrics["tcount"],
        "exact_tcount": non_clifford["exact_t"],
        "rotation_count": non_clifford["rotations"],
        "two_qubit_count": metrics["two_qubit_count"],
        "avg_degree": avg_degree,
        "max_degree": max_degree,
        "ancilla_candidates": ancilla_candidates,
        "max_concurrent_qubits": max_concurrent_qubits,
        "qubit_reuse_potential_fraction": 1 - (max_concurrent_qubits / metrics["num_qubits"]) if metrics["num_qubits"] else 0.0,
        "qcp_known_fraction_at_probe": qcp["known_fraction"],
        "spectral_sparsifiability": sparsifiability,
        "qaoa_repeated_angle_signature": _qaoa_repeated_angle_signature(qasm_path, qc),
        "zz_cost_operator_motif_fraction": _zz_cost_operator_motif_fraction(qasm_path, qc),
        "final_state_entanglement_fraction": _final_state_entanglement_fraction(qasm_path, qc),
    }, circuit


def recommend_techniques(qasm_path: str, profile: dict = None):
    """
    BUG FIXED (found by measuring operational latency): this function always
    called `profile_circuit(qasm_path)` again internally, even when the caller
    had ALREADY computed that same profile a moment earlier (the pattern used
    in almost every script of this project: `p = profile_circuit(...)`
    followed by `recs = recommend_techniques(...)` on the SAME file) --
    duplicating, for the flagship circuit, more than 15 seconds of work (QASM
    parsing + QCP tracking) for nothing. The already computed result of
    `profile_circuit()` is now accepted optionally through the `profile`
    parameter; if none is given, the previous behavior (calling it
    internally) is kept so as not to break existing code that calls
    `recommend_techniques(qasm_path)` alone.
    Thresholds calibrated with THIS project's data (not generic):
      - RZZ teleportation: helps at low average degree (<15; the only real
        negative case, MANN-a9, had ~40); 25/27 runs with single-digit degree
        improved.
      - ZX-calculus: the original rule (tcount/num_gates > 10%) was calibrated
        with only 4 circuits and tested later on a real dataset of 62 circuits
        (build_circuit_dataset.py: QFT n=3-12, Cuccaro adder n=2-8, QAOA
        n=6-16 x density 0.2-0.8, random n=4-16 x depth 8-24), where it was
        right only 56.5% of the time -- with 27 false positives, ALL from the
        QAOA family (high fractional T-count but a real ZX-calculus gain of
        0.0% in the 16 instances tested, without exception). A decision tree
        (depth 2, sklearn) trained on the same features with 5-fold
        cross-validation reaches 85.1% +/- 9.8%, and a logistic regression
        88.8% +/- 3.5% -- both CLASSICAL ML methods, not a neural network
        (62 samples are not enough data for a deep-learning model to avoid
        overfitting, so it was not tried). The tree learned a second condition
        (maximum degree of the interaction graph) that the hand-written rule
        never had, and it is exactly what separates QAOA (high fractional
        T-count AND high maximum degree -> does NOT help) from the rest (high
        fractional T-count and moderate maximum degree -> DOES help).
      - AND-gate + measurement-based uncomputation: requires real candidate
        ancillas (>0 by this heuristic) AND that those ancillas are not part
        of the output register (cannot be checked automatically here -- it is
        marked "check by hand", the same honest limit already found with the
        Cuccaro adder).
      - Bounded QCP / general mid-circuit measurement: only if the circuit
        shows a known fraction > 0 at a modest budget (n_pcm=4) -- if it gives
        0%, the circuit entangles globally by design and there is nothing to
        track partially.
    """
    p = profile if profile is not None else profile_circuit(qasm_path)
    recs = {}

    recs["rzz_gate_teleportation"] = {
        "recommended": p["avg_degree"] < 15,
        "reason": f"average degree of the interaction graph = {p['avg_degree']:.1f} "
                 f"({'< 15 -> within the range where 25/27 cases improved' if p['avg_degree'] < 15 else '>= 15 -> close to the only real negative case (MANN-a9, ~40)'})",
    }

    tcount_fraction = p["tcount"] / p["num_gates"] if p["num_gates"] else 0

    # IMPORTANT CORRECTION: the previous version of this rule (a depth-2
    # decision tree on tcount_frac + max_degree) was reported with 82.9%
    # leave-one-family-out accuracy using spectral_sparsifiability. When
    # re-checked with the complete dataset of 98 circuits and the SAME honest
    # protocol (LOFO), the correct figure is 70.4% -- and that 70.4% turns out
    # to be EXACTLY equal to the accuracy of a trivial baseline ("assume it
    # DOES help, unless tcount_frac==0"). In other words: NONE of the features
    # tried (spectral_sparsifiability, maximum degree, tensor-contraction
    # cost, ratio of distinct angles, combinations of the above) honestly
    # beats simply assuming it helps by default. This is corrected here
    # instead of leaving the inflated figure.
    #
    # Deployed rule, with that in mind: the ONLY filter that is exact (not
    # probabilistic) is tcount_frac==0 -- with no fractional T gates there is
    # no room for reduction, period. Beyond that, YES is assumed by default
    # (the real majority group: 68% of this project's non-trivial instances
    # benefit), and a low-confidence WARNING is issued specifically for the
    # QAOA pattern (high maximum degree AND many two-qubit rotations with the
    # SAME repeated angle -- the signature of a QAOA cost operator), the only
    # case where 0/24 tested instances benefited even though everything else
    # assumes yes.
    # CORRECTION v1 (after finding a real false positive on
    # shor_like_sequential.qasm): the repeated-angle signature was added as an
    # extra condition. CORRECTION v2 (after trying the obvious missing case --
    # QAOA with real edge weights): the SINGLE-angle signature failed there
    # (false negative, checked with the real full_reduce: 0.0%, the same as
    # without weights). It is replaced by `zz_cost_operator_motif_fraction`,
    # which is angle-agnostic (it detects the structural motif CX;RZ;CX
    # whatever the value of theta) -- see `_zz_cost_operator_motif_fraction`
    # above for the detail and its declared limitation (a scan of contiguous
    # triplets, not a full commutation analysis).
    # CORRECTION (after testing against a REAL circuit derived from IBM's
    # quantum utility experiment, Kim et al. 2023, Nature): the gates
    # max_degree>=4.5 and spectral_sparsifiability>=0.08 were heuristics about
    # the SHAPE of the graph, inherited from when the detector only asked
    # "does it look like dense QAOA" -- but the real mechanism (a Z-diagonal
    # layer, grounded in phase-polynomial theory, see the docstring above)
    # does NOT depend on the graph being dense. A sparse heavy-hex circuit
    # (maximum degree 3, IBM's) has zz_cost_operator_motif_fraction=1.0 and a
    # measured real reduction of 0% (checked with full_reduce() directly), but
    # the old degree/sparsity gates let it through without a warning -- a
    # real, not hypothetical, false negative. motif_fraction IS ALREADY the
    # sufficient, angle-agnostic signal; the rest of the compound filter is
    # removed.
    qaoa_like_pattern = p.get("zz_cost_operator_motif_fraction", 0) >= 0.8

    if tcount_fraction == 0:
        zx_ok, why = False, "fractional T-count = 0 -- there is no non-Clifford content to reduce (exact rule, not probabilistic)"
    elif qaoa_like_pattern:
        zx_ok, why = ("WARNING", "most interacting pairs carry a Z_aZ_b rotation -- a QAOA-like pattern "
                          "(measured gain = 0% in 24/24 QAOA instances tested). LOW confidence: "
                          "no rule we tested separates these cases reliably, so "
                          "check with full_reduce() directly before deciding")
    else:
        zx_ok, why = True, ("default value (68% of the non-trivial instances in this project "
                                "benefit) -- NO feature we tested honestly beats "
                                "this baseline; no more confidence is reported than there is")

    recs["zx_calculus_tcount_reduction"] = {
        "recommended": zx_ok,
        "reason": f"{why} (tcount_frac={tcount_fraction*100:.1f}%, max_degree={p['max_degree']:.1f}, "
                 f"spectral_sparsifiability={p.get('spectral_sparsifiability', float('nan')):.3f}); "
                 f"it ALWAYS raises the 2q-count when applied -- check with decide_regime() before using it on the QEM route",
    }

    recs["measurement_based_uncomputation"] = {
        "recommended": p["ancilla_candidates"] > 0,
        "reason": f"{p['ancilla_candidates']} candidate temporary ancilla qubit(s) (heuristic: "
                 f"last use before the middle of the circuit) -- "
                 f"{'check by hand that they are really discarded to |0> and not reused (the Cuccaro case)' if p['ancilla_candidates'] > 0 else 'no candidates -- probably does not apply'}",
    }

    recs["bounded_qcp_mid_circuit_measurement"] = {
        "recommended": p["qcp_known_fraction_at_probe"] > 0,
        "reason": f"fraction trackable at a modest budget (n_pcm=4) = {p['qcp_known_fraction_at_probe']*100:.0f}% "
                 f"({'there are decoupled subsets to exploit' if p['qcp_known_fraction_at_probe'] > 0 else 'the circuit entangles the whole register by design -- no partial opportunity'})",
    }

    # NEW WARNING (motivated directly by Tindall et al. 2023 vs. Kim et al.
    # 2023): unlike the recommendations above (which say which reduction
    # TECHNIQUE to use), this signal does not recommend a technique -- it
    # warns that the circuit, AS IT IS, might not need QEC/QEM at all, because
    # it might be classically simulable through tensor networks (the same
    # shortcut Tindall used against IBM's heavy-hex circuit, which none of our
    # estimators -- neither our own nor Azure's -- ever asks about). It is
    # explicitly declared LOW CONFIDENCE: it is a naive bipartition (half/half
    # by index), not the best cut, and it is not a real bond-dimension test.
    # The threshold (50%) was chosen as the midpoint declared in
    # `entanglement_growth.py`, not calibrated with a labeled dataset -- it
    # will be re-evaluated if evidence appears that another threshold better
    # separates classically simulable cases from genuinely hard ones.
    frac = p.get("final_state_entanglement_fraction")
    if frac is None:
        shortcut_msg = (f"not evaluated (circuit with {p['num_qubits']} qubits, above the practical "
                              f"limit of {_MAX_QUBITS_FOR_EXACT_ENTANGLEMENT_PROBE} qubits for an exact "
                              f"statevector, or fewer than 2 qubits) -- no signal")
        shortcut_flag = None
    elif frac < 0.5:
        shortcut_msg = (f"final bipartite entanglement entropy = {frac*100:.1f}% of the theoretical maximum "
                              f"(naive half/half cut) -- POSSIBLE classical shortcut (tensor-network-like "
                              f"compression/low bond dimension), the same mechanism Tindall et al. exploited "
                              f"against the heavy-hex circuit of Kim et al. 2023. NOT VERIFIED: only a LOW "
                              f"confidence signal (naive bipartition, not the best cut) -- check "
                              f"with a real tensor-network library before assuming that the "
                              f"circuit needs QEC/FTQC")
        shortcut_flag = "WARNING"
    else:
        shortcut_msg = (f"final bipartite entanglement entropy = {frac*100:.1f}% of the theoretical maximum "
                              f"-- consistent with a volume law (hard to compress classically with tensor "
                              f"networks of bounded bond dimension), although this is not a formal proof either")
        shortcut_flag = False

    recs["possible_classical_shortcut"] = {
        "recommended": shortcut_flag,
        "reason": shortcut_msg,
    }

    return p, recs


def print_report(qasm_path, label):
    p, recs = recommend_techniques(qasm_path)
    print(f"\n{'='*90}\n{label}  ({qasm_path})\n{'='*90}")
    print(f"  qubits={p['num_qubits']}  gates={p['num_gates']}  T-count={p['tcount']}  "
          f"2q-count={p['two_qubit_count']}  avg_degree={p['avg_degree']:.1f}  max_degree={p['max_degree']}  "
          f"candidate_ancillas={p['ancilla_candidates']}")
    for tech, r in recs.items():
        mark = "YES" if r["recommended"] else "NO"
        print(f"  [{mark:>3s}] {tech:35s}  {r['reason']}")


if __name__ == "__main__":
    circuits = {
        "QFT10 (controlled phase)": "qft10.qasm",
        "Adder8 (Clifford+T, Cuccaro)": "adder8.qasm",
        "QAOA/farm (dense graph)": "qaoa_farm.qasm",
        "random8 (unstructured)": "random_circuit8.qasm",
    }
    for label, path in circuits.items():
        print_report(path, label)
