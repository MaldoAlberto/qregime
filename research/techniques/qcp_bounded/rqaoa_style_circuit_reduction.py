"""
Extension of qcp_bounded_tracker.py (Part 8 of the report): instead of simply
marking a group that exceeds the budget (n_pcm) as "unknown" and giving up
tracking it, do what RQAOA does with an optimization problem -- FIX the most
reliable variable (here: the qubit) in the group (the one with the largest
|P(0)-P(1)|, the direct analogue of "largest |<Z_i>|" in RQAOA), project the
group onto that result, reduce its size by 1, and RETRY fitting it in the
budget -- counting how many of these "fixing rounds" were needed in total, like
the number of recursive rounds of RQAOA.

This turns "give up tracking" (a binary decision: it fits or it does not) into
"how many temporal measurement/fixing blocks are needed" (a continuous,
measurable quantity that can be compared between circuit families).

Declared limitation: fixing a qubit to its most likely value, when the group is
NOT deterministic, introduces a real error (the projection is not exact if
there is genuine superposition) -- this is exactly what RQAOA also accepts (it
fixes by ROUNDING the sign, not because the problem is deterministic). Both the
number of rounds and the fidelity error accumulated by the fixings are
reported, so as not to hide that cost.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pyzx as zx

from qcp_bounded_tracker import UnionGroup, gate_matrix, gate_qubits


class RQAOAStyleTracker:
    def __init__(self, num_qubits, n_pcm=4):
        self.n_pcm = n_pcm
        self.groups = {q: UnionGroup([q]) for q in range(num_qubits)}
        self.rounds = 0             # how many RQAOA-style fixings happened
        self.fidelity_loss_log = [] # how "abrupt" each fixing was

    def _marginal_prob0(self, group: UnionGroup, q):
        if not group.known:
            return None
        i = group.index_of(q)
        n = len(group.qubits)
        state = group.state.reshape([2] * n)
        idx0 = [slice(None)] * n
        idx0[i] = 0
        p0 = np.sum(np.abs(state[tuple(idx0)]) ** 2)
        return p0

    def _fix_most_confident_qubit(self, group: UnionGroup, protected=()):
        """
        Finds the qubit of the group whose marginal is CLOSEST to 0 or 1, projects it
        onto that result (fixing it, RQAOA style: rounding to the most likely sign),
        and returns a NEW, smaller group (without that qubit) plus a record of how much
        "fidelity loss" it implied (0.0 if the qubit was already truly deterministic --
        a free fixing).

        IMPORTANT (bug fixed): the fixed qubit does not disappear from the system -- it
        becomes its OWN deterministic singleton group (with the fixed value), and
        self.groups must point there instead of dangling to the old group (that caused
        a real ValueError when a gate was later applied to that qubit).
        """
        candidates = [q for q in group.qubits if q not in protected]
        if len(candidates) == 0 or not group.known:
            return group, 0.0  # there is no "spare" qubit to fix without touching a/b

        best_q, best_conf, best_p0 = None, -1.0, 0.5
        for q in candidates:
            p0 = self._marginal_prob0(group, q)
            conf = abs(p0 - 0.5)
            if conf > best_conf:
                best_q, best_conf, best_p0 = q, conf, p0

        outcome = 0 if best_p0 >= 0.5 else 1
        fidelity_loss = 1.0 - (best_p0 if outcome == 0 else 1 - best_p0)

        i = group.index_of(best_q)
        n = len(group.qubits)
        state = group.state.reshape([2] * n)
        idx = [slice(None)] * n
        idx[i] = outcome
        projected = state[tuple(idx)]
        norm = np.linalg.norm(projected)
        if norm > 1e-12:
            projected = projected / norm

        # the fixed qubit becomes its own deterministic singleton group
        fixed_group = UnionGroup([best_q])
        fixed_group.state = np.array([1.0, 0.0]) if outcome == 0 else np.array([0.0, 1.0])
        fixed_group.known = True
        self.groups[best_q] = fixed_group

        remaining_qubits = [x for x in group.qubits if x != best_q]
        new_group = UnionGroup(remaining_qubits) if remaining_qubits else None
        if new_group is not None:
            new_group.state = projected.reshape(-1)
            new_group.known = True
            for q in remaining_qubits:
                self.groups[q] = new_group

        self.rounds += 1
        self.fidelity_loss_log.append(fidelity_loss)
        return new_group, fidelity_loss

    def _merge(self, a, b):
        ga, gb = self.groups[a], self.groups[b]
        if ga is gb:
            return ga
        merged_qubits = ga.qubits + [q for q in gb.qubits if q not in ga.qubits]

        # while the combined group exceeds the budget, fix (RQAOA style) the
        # most reliable qubit of the LARGER of the two groups (never a or b --
        # we need them intact to apply the two-qubit gate at the end), and
        # retry
        stalled = False
        while len(merged_qubits) > self.n_pcm and not stalled:
            bigger = ga if len(ga.qubits) >= len(gb.qubits) else gb
            protected = {a, b}
            candidates = [q for q in bigger.qubits if q not in protected]
            if len(candidates) == 0:
                stalled = True  # the large group is already only {a} or {b} -- there is no margin
                break
            new_bigger, _ = self._fix_most_confident_qubit(bigger, protected=protected)
            if bigger is ga:
                ga = new_bigger if new_bigger is not None else self.groups[a]
            else:
                gb = new_bigger if new_bigger is not None else self.groups[b]
            merged_qubits = ga.qubits + [q for q in gb.qubits if q not in ga.qubits]

        if not (ga.known and gb.known) or len(merged_qubits) > self.n_pcm:
            new_group = UnionGroup(merged_qubits)
            new_group.known = False
        else:
            new_group = UnionGroup(merged_qubits)
            new_group.state = np.kron(ga.state, gb.state) if ga.qubits and gb.qubits else \
                (ga.state if ga.qubits else gb.state)
        for q in merged_qubits:
            self.groups[q] = new_group
        return new_group

    def apply_gate(self, gate_type, qubits, phase=None, adjoint=False):
        if len(qubits) == 1:
            q = qubits[0]
            g = self.groups[q]
            if g.known:
                g.apply_1q(q, gate_matrix(gate_type, phase, adjoint))
        elif len(qubits) == 2:
            a, b = qubits
            kind = "cz" if gate_type in ("CZ",) else "cnot"
            g = self._merge(a, b)
            if g.known and g.qubits:
                g.apply_2q(a, b, kind=kind)
        else:
            for q in qubits:
                self.groups[q].known = False


def run_rqaoa_style(qasm_path, n_pcm=4, superpose_inputs=True):
    circuit = zx.Circuit.from_qasm_file(qasm_path).to_basic_gates()
    n = circuit.qubits
    tracker = RQAOAStyleTracker(n, n_pcm=n_pcm)

    if superpose_inputs:
        for q in range(n):
            tracker.apply_gate("HAD", [q])
            tracker.apply_gate("S", [q])

    for gate in circuit.gates:
        name = type(gate).__name__
        qs = gate_qubits(gate)
        phase = getattr(gate, "phase", None)
        adjoint = getattr(gate, "adjoint", False)
        tracker.apply_gate(name, qs, phase=phase, adjoint=adjoint)

    avg_fid_loss = np.mean(tracker.fidelity_loss_log) if tracker.fidelity_loss_log else 0.0
    return {
        "num_qubits": n,
        "rqaoa_style_rounds": tracker.rounds,
        "mean_fidelity_loss_per_round": avg_fid_loss,
        "perdida_fidelidad_total_aprox": sum(tracker.fidelity_loss_log),
    }


if __name__ == "__main__":
    circuits = {
        "QFT10": "qft10.qasm",
        "Adder8": "adder8.qasm",
        "QAOA/farm": "qaoa_farm.qasm",
        "random8": "random_circuit8.qasm",
    }
    for n_pcm in [4, 6, 8]:
        print(f"\n=== n_pcm = {n_pcm} ===")
        for name, path in circuits.items():
            r = run_rqaoa_style(path, n_pcm=n_pcm)
            print(f"  {name:12s} n_qubits={r['num_qubits']:3d}  "
                  f"rondas_RQAOA-style={r['rqaoa_style_rounds']:3d}  "
                  f"mean_fidelity_loss/round={r['mean_fidelity_loss_per_round']:.4f}  "
                  f"perdida_total_aprox={r['perdida_fidelidad_total_aprox']:.3f}")
