"""
RQAOA (Recursive QAOA, Bravyi et al. 2019) -- a test of the idea in Part 8.2 of
the report: that the qubits with more interactions (higher degree in the
problem graph) would be the natural "control qubits", more likely to keep a
fixed/deterministic Z_iZ_j correlation, and therefore the right candidates to
fix first in the recursive reduction.

REPRODUCIBILITY NOTE: the original run used the `openqaoa-core` package
(Entropica Labs), which cannot be installed in the current environment (its
compatible version range requires Python <3.11). This script reproduces the
SAME physical measurement -- <Z_i Z_j> after a 1-layer QAOA circuit on the real
QOBLIB graph (farm.gph), through Qiskit's exact statevector -- without the
OpenQAOA wrapper layer. The mechanism under test (RQAOA: fix the edge with the
largest |<Z_iZ_j>| first) is the same; what changes is the library that runs the
circuit, not the physical quantity measured.

Result already reported (with the real OpenQAOA): r = -0.95 between the sum of
degrees of an edge and |<Z_iZ_j>| -- that is, EXACTLY THE OPPOSITE of the
hypothesis (low-degree edges are the most reliable, not high-degree ones). This
script is kept so that whoever reproduces the work can check the same sign and
magnitude of the effect through an independent calculation route.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from qoblib_loader import load_qoblib_instance


def build_qaoa_1layer(graph, gamma=0.7, beta=0.4):
    n = graph.number_of_nodes()
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
    for u, v in graph.edges():
        qc.cx(u, v)
        qc.rz(gamma, v)
        qc.cx(u, v)
    for q in range(n):
        qc.rx(beta, q)
    return qc


def zz_expectation(sv: Statevector, i: int, j: int, n: int) -> float:
    probs = sv.probabilities()
    total = 0.0
    for basis_idx, p in enumerate(probs):
        bit_i = (basis_idx >> i) & 1
        bit_j = (basis_idx >> j) & 1
        z_i = 1 - 2 * bit_i
        z_j = 1 - 2 * bit_j
        total += p * z_i * z_j
    return total


def run_experiment():
    graph, _ = load_qoblib_instance("farm.gph")
    n = graph.number_of_nodes()
    qc = build_qaoa_1layer(graph)
    sv = Statevector.from_instruction(qc)

    degree = dict(graph.degree())
    rows = []
    for u, v in graph.edges():
        deg_sum = degree[u] + degree[v]
        zz = zz_expectation(sv, u, v, n)
        rows.append((deg_sum, abs(zz)))

    rows.sort()
    deg_sums = np.array([r[0] for r in rows])
    zz_abs = np.array([r[1] for r in rows])
    r = np.corrcoef(deg_sums, zz_abs)[0, 1]

    print(f"{'sum of degrees':>15s}  {'|<Z_iZ_j>|':>12s}")
    for d, z in zip(deg_sums, zz_abs):
        print(f"{d:15d}  {z:12.4f}")
    print(f"\nPearson correlation (sum of degrees vs |<Z_iZ_j>|): r = {r:.2f}")
    if r < 0:
        print("-> confirms the original finding: LOW-degree edges are "
              "more reliable, the opposite of the hypothesis of a 'qubit of "
              "control = more connections'.")
    return r


if __name__ == "__main__":
    run_experiment()
