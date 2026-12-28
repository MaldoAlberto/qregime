"""
Direct implementation (not pyzx; linear algebra over GF(2)) of the EXACT
phase-polynomial fusion criterion -- the method of Amy, Maslov, Mosca
("Polynomial-Time T-Depth Optimization of Clifford+T Circuits via Matroid
Partitioning", 2014, the basis of the `t-par` tool), which is NOT an
approximation or a heuristic: it is a deterministic algebraic calculation.

Idea: inside a circuit block made only of CNOTs and Z rotations (without
Hadamard, which changes basis and "breaks" the block), each Z rotation acting
on qubit q is really rotating the accumulated PARITY of q (the XOR of which
input qubits contributed to it through the previous CNOTs), not the "pure"
qubit q. Two Z rotations can be fused into one (adding their angles) if and only
if they have EXACTLY the same parity at the moment they are applied -- however
far apart they are in the circuit, and WITHOUT any heuristic
pivoting/restructuring of the diagram. This is what pyzx's `gadget_simp` CAN
miss (it only fuses what is already adjacent in its graph representation), but
linear algebra never misses it, because it does not depend on the shape of the
intermediate diagram.

Declared limitation: this only applies WITHIN a CNOT+RZ block (between H gates,
which change basis Z<->X and break the validity of the parity tracking). A
circuit with many interleaved H gates (like the decomposed Toffoli, or QFT with
an H on each qubit) is split into several blocks, and fusion only happens WITHIN
each block -- exactly as a real t-par implementation would do.
"""

import warnings
warnings.filterwarnings("ignore")

from collections import defaultdict
import pyzx as zx


def parity_blocks(circuit: zx.Circuit):
    """
    Goes through the gates and returns a list of blocks. Each block is a list of
    (parity: frozenset(qubits), angle) for each Z rotation found, with the parity
    accumulated from the CNOTs WITHIN that block (every block starts with parity =
    {q} for each qubit q, i.e. it is reset at each H -- a conservative and correct
    approximation: no attempt is made to track across a basis change).
    """
    n = circuit.qubits
    blocks = []
    parity = {q: frozenset([q]) for q in range(n)}
    current_block = []

    def gate_qubits(gate):
        qs = []
        for attr in ("target", "control"):
            if hasattr(gate, attr):
                qs.append(getattr(gate, attr))
        return qs

    for gate in circuit.gates:
        name = type(gate).__name__
        qs = gate_qubits(gate)

        if name == "HAD":
            # basis change -- close the current block and reset the parity
            if current_block:
                blocks.append(current_block)
            current_block = []
            q = qs[0]
            parity[q] = frozenset([q])  # reset (conservative and correct)

        elif name in ("CNOT", "CZ"):
            # CNOT: the target's parity becomes the XOR with the control's.
            # CZ is diagonal, it does not change the parity for later Z
            # rotations -- it is ignored here (it neither breaks nor modifies blocks)
            if name == "CNOT":
                c, t = gate.control, gate.target
                parity[t] = parity[t].symmetric_difference(parity[c])

        elif name in ("ZPhase", "S", "T", "Z"):
            q = qs[0] if qs else gate.target
            phase = getattr(gate, "phase", None)
            adjoint = getattr(gate, "adjoint", False)
            defaults = {"S": 0.5, "Z": 1.0, "T": 0.25}
            p = float(phase) if phase is not None else defaults.get(name, 0.25)
            if adjoint:
                p = -p
            current_block.append((parity[q], p % 2.0))

        elif name in ("NOT", "XPhase"):
            # Pure Pauli-X (phase multiple of 1.0): it is not a rotation and
            # does not count as non-Clifford; it is ignored as before.
            # XPhase with an arbitrary angle (e.g. QAOA's RX mixer, or the RY
            # of a VQE ansatz already decomposed into ZPhase-XPhase-ZPhase):
            # BUG FIXED -- it used to be ignored completely and disappeared
            # from the "after" count, artificially inflating the computed gain
            # (fusion in the X basis would need its own dual parity tracking,
            # which is NOT implemented here; the honest thing is to count it as
            # non-fusable in this analysis, not to drop it from the count)
            phase = getattr(gate, "phase", None)
            if phase is not None:
                p = float(phase) % 2.0
                is_clifford = abs(p % 0.5) < 1e-9 or abs((p % 0.5) - 0.5) < 1e-9
                if not is_clifford:
                    unique_key = frozenset([f"__X_BASIS_NOFUSE__{id(gate)}"])  # unique -> never matches another one
                    current_block.append((unique_key, p))

        else:
            # any other unknown gate: close the block so as not to risk an
            # invalid fusion
            if current_block:
                blocks.append(current_block)
            current_block = []

    if current_block:
        blocks.append(current_block)
    return blocks


def exact_phase_poly_tcount_after_fusion(circuit: zx.Circuit) -> int:
    """
    Counts how many non-Clifford rotations would remain after fusing ALL those that
    share EXACT parity within each block (exact linear algebra, no heuristics). A
    Clifford rotation (multiple of 0.5, i.e. 0, pi/2, pi, 3pi/2) does not count as
    "T-like"; the rest do.
    """
    blocks = parity_blocks(circuit)
    total_after = 0
    for block in blocks:
        groups = defaultdict(float)
        for parity, phase in block:
            groups[parity] = (groups[parity] + phase) % 2.0
        for parity, total_phase in groups.items():
            # it is Clifford (and so does not count as non-Clifford) if the
            # combined angle is a multiple of 0.5 (in units of pi)
            if abs(total_phase % 0.5) > 1e-9 and abs((total_phase % 0.5) - 0.5) > 1e-9:
                total_after += 1
    return total_after


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    from build_circuit_dataset import generate_circuits as gen1
    from build_circuit_dataset_v2 import generate_circuits as gen2
    from qiskit import qasm2
    from qasm_hypergraph import resource_report

    print(f"{'circuit':26s} {'T-count before':>14s} {'ACTUAL gain (full_reduce)':>28s} {'LINEAR ALGEBRA gain':>24s}")
    for gen in (gen1, gen2):
        for name, qc in gen():
            qasm_str = qasm2.dumps(qc)
            circuit = zx.Circuit.from_qasm(qasm_str).to_basic_gates()
            tcount_before = resource_report(circuit)["tcount"]
            if tcount_before == 0:
                continue
            tcount_algebra = exact_phase_poly_tcount_after_fusion(circuit)
            gain_algebra = 100.0 * (tcount_before - tcount_algebra) / tcount_before
            print(f"{name:26s} {tcount_before:14d} {'(ver script anterior)':>28s} {gain_algebra:23.1f}%")
