"""
Bounded version (not the full framework) of "Quantum Constant Propagation"
(QCP), the technique published by Chen, Fulginiti, Mendl (ICCS 2025,
"Optimization Framework for Reducing Mid-circuit Measurements and Resets") to
detect, by walking the circuit DAG in order, at which points the state of a
qubit (or of a small group of entangled qubits) is still KNOWN at "compile"
time -- which makes it possible to replace measurements/resets, or (the
direction of interest here) to insert a measurement instead of applying more
gates, as long as the result of that measurement is already determined or
bounded.

What is implemented (a simplified version, not the paper's full algorithm):
  - A partition of the qubits into groups is kept (union-find), like the
    "union-table" the paper describes.
  - Each group of size <= n_pcm is simulated EXACTLY with a dense state vector
    (any gate, not only Clifford -- unlike a pure stabilizer tracker, this CAN
    follow T gates inside a small group).
  - When a two-qubit gate merges two groups and the resulting group exceeds
    n_pcm, the WHOLE group is marked unknown (throw-away, equivalent to the
    paper's "top" symbol) and is no longer simulated -- the same "give up
    tracking" criterion QCP uses to stay polynomial, except that here the size
    limit is the ONLY give-up mechanism (the real QCP also has additional
    heuristics that we do not reproduce).

A methodological lesson applied here on purpose: testing an arithmetic circuit
(adder, QAOA) with the trivial input |0...0> gives a degenerate result
(everything stays "known" all the time, because a classical reversible circuit
on a classical input never creates real superposition) -- the same mistake we
already made once with bond dimension in AQC-Tensor. For that reason a layer
of Hadamards is applied to the input registers BEFORE running the circuit, so
that the question is informative (how far can an arithmetic circuit be tracked
when used inside a larger algorithm, where its inputs ARE in superposition --
the real use case, e.g. inside Shor).
"""

import numpy as np
import pyzx as zx

from ._qasm import load_pyzx


def gate_matrix(gate_type: str, phase=None, adjoint=False):
    """One-qubit unitary matrix for the relevant gate types."""
    if gate_type == "HAD":
        return np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    if gate_type in ("XPhase", "NOT"):
        return np.array([[0, 1], [1, 0]])
    if gate_type == "ZPhase" or gate_type == "T" or gate_type == "S" or gate_type == "Z":
        defaults = {"S": 0.5, "Z": 1.0, "T": 0.25}
        p = float(phase) if phase is not None else defaults.get(gate_type, 0.5)
        if adjoint:
            p = -p
        return np.array([[1, 0], [0, np.exp(1j * np.pi * p)]])
    raise ValueError(f"unsupported gate type: {gate_type}")


class UnionGroup:
    """Group of entangled qubits tracked as a dense state vector.

    BUG FOUND AND FIXED (after finding that the pipeline did not scale beyond
    ~20 qubits): the constructor allocated a state vector of size
    2**len(qubits) UNCONDITIONALLY, even for a group about to be marked
    `known=False` (the "give up tracking" case, which is precisely the
    mechanism that should keep this cheap). A circuit with enough real
    entanglement (any non-trivial circuit with more than a handful of qubits)
    repeatedly merges "unknown" groups through `_merge`, and each merge
    allocated again a `complex128` array of EXPONENTIAL size in the number of
    accumulated qubits -- for a group of 22 qubits that is 2**22 * 16 bytes =
    64 MB at once, and it grows to hundreds of GB around 34 qubits -- which is
    why circuits of that range hung the pipeline in the large-scale
    generalization test. The dense state is NEVER read or written for a group
    with `known=False` (`apply_1q`/`apply_2q`/`is_deterministic` return early
    before touching `self.state`), so there is no reason to allocate it.
    """
    def __init__(self, qubits, known=True):
        self.qubits = list(qubits)  # fixed order -> position in the tensor
        self.known = known
        if known:
            dim = 2 ** len(self.qubits)
            self.state = np.zeros(dim, dtype=complex)
            self.state[0] = 1.0  # |0...0>
        else:
            # no state -- this avoids the exponential allocation for groups
            # already given up on, which are most of the large groups in any
            # circuit with real entanglement
            self.state = None

    def index_of(self, q):
        return self.qubits.index(q)

    def apply_1q(self, q, mat):
        if not self.known:
            return
        i = self.index_of(q)
        n = len(self.qubits)
        state = self.state.reshape([2] * n)
        state = np.tensordot(mat, state, axes=([1], [i]))
        state = np.moveaxis(state, 0, i)
        self.state = state.reshape(-1)

    def apply_2q(self, control, target, kind="cnot"):
        if not self.known:
            return
        ci, ti = self.index_of(control), self.index_of(target)
        n = len(self.qubits)
        state = self.state.reshape([2] * n)
        # building the full operator is expensive for large n, but n_pcm is
        # small by design (that is the guarantee of bounded cost)
        out = state.copy()
        idx = [slice(None)] * n
        if kind == "cnot":
            idx_c1 = idx.copy(); idx_c1[ci] = 1
            sl = tuple(idx_c1)
            sub = out[sl]
            out[sl] = np.take(sub, [1, 0], axis=ti if ti < ci else ti - 1)
        elif kind == "cz":
            idx_c1 = idx.copy(); idx_c1[ci] = 1; idx_c1[ti] = 1
            out[tuple(idx_c1)] *= -1
        self.state = out.reshape(-1)

    def is_deterministic(self):
        """True if the group is in a single computational state (prob=1)."""
        if not self.known:
            return False
        probs = np.abs(self.state) ** 2
        return np.isclose(probs.max(), 1.0, atol=1e-9)


class BoundedQCPTracker:
    def __init__(self, num_qubits, n_pcm=4):
        self.n_pcm = n_pcm
        self.groups = {q: UnionGroup([q]) for q in range(num_qubits)}

    def _merge(self, a, b):
        ga, gb = self.groups[a], self.groups[b]
        if ga is gb:
            return ga
        merged_qubits = ga.qubits + [q for q in gb.qubits if q not in ga.qubits]
        if not (ga.known and gb.known) or len(merged_qubits) > self.n_pcm:
            # FIXED: known=False from construction -- the state vector of size
            # 2**len(merged_qubits), which was never going to be used anyway,
            # is not allocated (see the UnionGroup docstring)
            new_group = UnionGroup(merged_qubits, known=False)
        else:
            new_group = UnionGroup(merged_qubits, known=True)
        # tensor product of the two known states, in the order of
        # merged_qubits (ga first, then the new ones from gb)
            new_group.state = np.kron(ga.state, gb.state)
        for q in merged_qubits:
            self.groups[q] = new_group
        return new_group

    def _classical_control_value(self, q):
        """
        If q is in a SINGLETON group and its state is exactly |0> or |1>
        (deterministic classical control), return 0 or 1. Otherwise
        (superposition, entangled or unknown), return None -- this is the
        central case of "constant propagation": a two-qubit gate with a
        classical control does NOT entangle, and the groups need not be merged
        to keep tracking it (which is what lets QCP, and our bounded version,
        avoid inflating groups needlessly with classically controlled CNOTs --
        exactly the pattern of a reversible arithmetic circuit operating on
        classical bits).
        """
        g = self.groups[q]
        if not g.known or len(g.qubits) != 1:
            return None
        probs = np.abs(g.state) ** 2
        if np.isclose(probs[0], 1.0, atol=1e-9):
            return 0
        if np.isclose(probs[1], 1.0, atol=1e-9):
            return 1
        return None

    def apply_gate(self, gate_type, qubits, phase=None, adjoint=False):
        if len(qubits) == 1:
            q = qubits[0]
            g = self.groups[q]
            if g.known:
                g.apply_1q(q, gate_matrix(gate_type, phase, adjoint))
        elif len(qubits) == 2:
            a, b = qubits
            kind = "cz" if gate_type in ("CZ",) else "cnot"

            # constant-propagation shortcut: deterministic classical control
            # -> do not merge groups, only propagate the classical/phase effect
            ctrl_val = self._classical_control_value(a)
            if ctrl_val is not None:
                if ctrl_val == 1:
                    gb = self.groups[b]
                    if gb.known:
                        mat = gate_matrix("XPhase") if kind == "cnot" else gate_matrix("Z")
                        gb.apply_1q(b, mat)
                return
            ctrl_val_b = self._classical_control_value(b) if kind == "cz" else None
            if kind == "cz" and ctrl_val_b is not None:
                if ctrl_val_b == 1:
                    ga = self.groups[a]
                    if ga.known:
                        ga.apply_1q(a, gate_matrix("Z"))
                return

            g = self._merge(a, b)
            if g.known:
                g.apply_2q(a, b, kind=kind)
        else:
            # gates on 3+ qubits (already decomposed Toffolis should not show
            # up here, but to be safe: mark as unknown)
            for q in qubits:
                self.groups[q].known = False

    def known_fraction(self):
        seen = set()
        known_qubits = 0
        total = 0
        for q, g in self.groups.items():
            total += 1
            if id(g) in seen:
                continue
            seen.add(id(g))
        for q, g in self.groups.items():
            if g.known:
                known_qubits += 1
        return known_qubits / total

    def deterministic_fraction(self):
        seen_groups = {}
        for q, g in self.groups.items():
            seen_groups[id(g)] = g
        det_qubits = 0
        for q, g in self.groups.items():
            if g.known and g.is_deterministic():
                det_qubits += 1
        return det_qubits / len(self.groups)


def gate_qubits(gate):
    qs = []
    for attr in ("target", "control", "ctrl1", "ctrl2"):
        if hasattr(gate, attr):
            qs.append(getattr(gate, attr))
    return sorted(set(qs))


def run_tracker(qasm_path, n_pcm=4, superpose_inputs=True, circuit=None):
    """BUG FOUND AND FIXED: this function always parsed the QASM file from
    scratch with `zx.Circuit.from_qasm_file`, even when the caller
    (`technique_advisor.profile_circuit`) had ALREADY parsed the same file a
    few lines earlier. For this project's flagship circuit (thousands of
    gates), the pyzx parser (based on a `lark` grammar, invoked again for each
    phase expression) is the dominant cost of the whole pipeline -- paying it
    TWICE for the same `profile_circuit()` call was pure waste. An already
    parsed circuit is now accepted optionally; if none is given, the previous
    behavior (parsing from `qasm_path`) is kept so as not to break whoever
    calls `run_tracker()` on its own."""
    if circuit is None:
        circuit = load_pyzx(qasm_path).to_basic_gates()
    n = circuit.qubits
    tracker = BoundedQCPTracker(n, n_pcm=n_pcm)

    if superpose_inputs:
        # apply H followed by S (preparing |+i>) to every input qubit BEFORE
        # the real circuit -- NOT just H, because several of these circuits
        # (QAOA) already start with their own H layer, and an extra H would
        # cancel exactly (H*H=identity), reproducing the same degenerate case
        # of classical input that already gave an uninformative result with
        # bond dimension in AQC-Tensor. H+S prepares a one-qubit state that no
        # later H returns trivially to |0>, so the input superposition is
        # genuine whatever the first gate of the real circuit is.
        for q in range(n):
            tracker.apply_gate("HAD", [q])
            tracker.apply_gate("S", [q])

    for gate in circuit.gates:
        name = type(gate).__name__
        qs = gate_qubits(gate)
        phase = getattr(gate, "phase", None)
        adjoint = getattr(gate, "adjoint", False)
        tracker.apply_gate(name, qs, phase=phase, adjoint=adjoint)

    return {
        "num_qubits": n,
        "known_fraction": tracker.known_fraction(),
        "deterministic_fraction": tracker.deterministic_fraction(),
    }


if __name__ == "__main__":
    import sys

    circuits = {
        "QFT10": "qft10.qasm",
        "Adder8": "adder8.qasm",
        "QAOA/farm": "qaoa_farm.qasm",
    }

    for n_pcm in [1, 2, 3, 4]:
        print(f"\n=== n_pcm = {n_pcm} ===")
        for name, path in circuits.items():
            r = run_tracker(path, n_pcm=n_pcm, superpose_inputs=True)
            print(f"  {name:12s}  n_qubits={r['num_qubits']:3d}  "
                  f"final_known_fraction={r['known_fraction']*100:5.1f}%  "
                  f"deterministic_fraction={r['deterministic_fraction']*100:5.1f}%")
