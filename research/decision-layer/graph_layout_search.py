"""
Generalization of the strategy of the IBM QGSS 2025 notebook (lab-2, Exercises
4 and 5: github.com/qiskit-community/qgss-2025/blob/main/solutions/
lab-2/lab2-solution.ipynb) for choosing the BEST initial layout:

  Exercise 4 of that notebook builds a directed graph of the backend with the
  two-qubit gate error as the weight of each edge, and searches for ALL paths
  of physical qubits whose connectivity reproduces exactly the connectivity
  the circuit requires (`logical_pair_list`) and whose accumulated error is
  below a threshold -- before transpiling at all. It only works there because
  the test circuit (5-7 node Max-cut) is sparse: its interaction graph has
  maximum degree 2-3, which is compatible with the real heavy-hex connectivity
  of the hardware (maximum degree 3).

This module generalizes that idea TO ANY real circuit, and uses it as a
STRUCTURAL FEASIBILITY TEST before spending time on any layout search: if the
maximum degree of the circuit's LOGICAL interaction graph exceeds the maximum
degree of the backend's PHYSICAL coupling map, then NO layout -- however well
calibrated -- can avoid extra SWAPs, because no isomorphic subgraph exists in
the hardware. This explains, with a structural (not only empirical) argument,
why the joint layout+routing search of `layout_noise_search.py` cannot improve
beyond a certain point on dense circuits such as the Shor-like one: the
problem is not the search, it is that the circuit does not fit.

When the circuit IS structurally feasible (maximum degree <= maximum hardware
degree), this module reproduces the notebook's actual strategy: it builds the
calibration graph weighted by two-qubit gate error and searches, through VF2
(subgraph isomorphism, exact, not heuristic), for the physical subgraphs that
reproduce the required connectivity, sorted by accumulated error -- returning
candidate layouts already built from real calibration data, not from random
transpiler seeds.
"""
import itertools
import time

import rustworkx as rx
from qiskit import QuantumCircuit


def circuit_interaction_graph(qasm_path: str) -> rx.PyGraph:
    """UNdirected graph of logical interaction: one node per circuit qubit,
    one edge for each pair of qubits that shares at least one two-qubit gate
    (weight = number of times they interact)."""
    qc = QuantumCircuit.from_qasm_file(qasm_path)
    graph = rx.PyGraph()
    graph.add_nodes_from(range(qc.num_qubits))
    weight = {}
    for instruction in qc.data:
        if len(instruction.qubits) == 2:
            a, b = (qc.find_bit(q).index for q in instruction.qubits)
            key = (min(a, b), max(a, b))
            weight[key] = weight.get(key, 0) + 1
    for (a, b), w in weight.items():
        graph.add_edge(a, b, w)
    return graph


def calibration_graph(backend, two_qubit_gate: str = None) -> rx.PyGraph:
    """UNdirected graph of the real backend: one node per physical qubit, one
    edge per coupling link, with the measured/calibrated two-qubit gate error as
    the weight."""
    if two_qubit_gate is None:
        basis = backend.configuration().basis_gates
        two_qubit_gate = "ecr" if "ecr" in basis else ("cz" if "cz" in basis else "cx")

    props = backend.properties()
    graph = rx.PyGraph()
    graph.add_nodes_from(range(backend.num_qubits))
    seen = set()
    for pair in backend.coupling_map:
        key = (min(pair), max(pair))
        if key in seen:
            continue
        seen.add(key)
        try:
            err = props.gate_error(gate=two_qubit_gate, qubits=pair)
        except Exception:
            continue
        graph.add_edge(key[0], key[1], err)
    return graph


def structural_feasibility(qasm_path: str, backend, verbose: bool = True) -> dict:
    """STRUCTURAL (not calibration) feasibility test: compares the maximum
    degree the circuit requires with the maximum degree the physical coupling map
    can offer. If the circuit asks for more direct connections than ANY physical
    qubit can have, no layout can avoid SWAPs -- it is a topological limitation of
    the circuit against the hardware, not a limitation of the layout search."""
    interaction = circuit_interaction_graph(qasm_path)
    cal = calibration_graph(backend)

    degrees_circuit = [interaction.degree(n) for n in interaction.node_indices()]
    degrees_hw = [cal.degree(n) for n in cal.node_indices()]
    max_deg_circuit = max(degrees_circuit) if degrees_circuit else 0
    max_deg_hw = max(degrees_hw) if degrees_hw else 0

    feasible = max_deg_circuit <= max_deg_hw
    result = {
        "qasm_path": qasm_path,
        "num_qubits_circuit": interaction.num_nodes(),
        "num_interaction_edges": interaction.num_edges(),
        "max_degree_circuit": max_deg_circuit,
        "max_degree_hardware": max_deg_hw,
        "structurally_feasible_without_swaps": feasible,
    }
    if verbose:
        verdict = "FEASIBLE (a layout without SWAPs might exist)" if feasible else \
            "STRUCTURALLY INFEASIBLE (no layout avoids SWAPs)"
        print(f"  {qasm_path}: grado_max_circuito={max_deg_circuit}  "
              f"grado_max_hardware={max_deg_hw}  -> {verdict}")
    return result


def find_layout_candidates_by_isomorphism(qasm_path: str, backend, max_candidates: int = 5,
                                            timeout_s: float = 20.0, verbose: bool = True):
    """Reproduces Exercise 4/5 of the QGSS notebook: searches, through VF2
    (exact subgraph isomorphism), for assignments of physical qubits whose
    connectivity reproduces EXACTLY the connectivity the circuit requires, and
    sorts them by accumulated calibration error -- it ONLY makes sense to call it
    if `structural_feasibility(...)` already returned True, because otherwise the
    VF2 search returns zero results by construction (there is no isomorphic
    subgraph to find)."""
    interaction = circuit_interaction_graph(qasm_path)
    cal = calibration_graph(backend)

    feas = structural_feasibility(qasm_path, backend, verbose=False)
    if not feas["structurally_feasible_without_swaps"]:
        if verbose:
            print(f"  Structural feasibility: NO -- the VF2 search is skipped "
                  f"(there cannot be any isomorphic subgraph: circuit_max_degree="
                  f"{feas['max_degree_circuit']} > grado_max_hardware="
                  f"{feas['max_degree_hardware']}).")
        return {"feasibility": feas, "candidates": []}

    t0 = time.time()
    matcher = rx.vf2_mapping(cal, interaction, subgraph=True, id_order=False)
    candidates = []
    for mapping in matcher:
        if time.time() - t0 > timeout_s or len(candidates) >= max_candidates * 20:
            break
        # mapping: {physical_node: logical_node}
        total_error = 0.0
        for phys_a, log_a in mapping.items():
            for phys_b, log_b in mapping.items():
                if phys_a < phys_b and cal.has_edge(phys_a, phys_b) and interaction.has_edge(log_a, log_b):
                    total_error += cal.get_edge_data(phys_a, phys_b)
        candidates.append({"physical_to_logical": dict(mapping), "total_calibration_error": total_error})

    candidates.sort(key=lambda c: c["total_calibration_error"])
    candidates = candidates[:max_candidates]
    if verbose:
        print(f"  Structural feasibility: YES -- VF2 found "
              f"{len(candidates)} candidates in {time.time()-t0:.1f}s "
              f"(out of a much larger search space, cut by timeout/limit).")
        for i, c in enumerate(candidates):
            print(f"    candidate {i}: accumulated_calibration_error={c['total_calibration_error']:.5f}")
    return {"feasibility": feas, "candidates": candidates}


if __name__ == "__main__":
    from qiskit_ibm_runtime.fake_provider import FakeTorino

    backend = FakeTorino()
    print("Structural feasibility test (circuit degree vs. hardware degree)"
          " over all the reference circuits of the project:\n")

    circuits = [
        "adder8.qasm", "qft6.qasm", "qft10.qasm", "random_circuit8.qasm",
        "qaoa_small_test.qasm", "qaoa_farm.qasm", "vqe_ansatz.qasm",
        "grover.qasm", "shor_like_sequential.qasm",
    ]
    results = []
    for path in circuits:
        try:
            results.append(structural_feasibility(path, backend, verbose=True))
        except Exception as e:
            print(f"  {path}: could not be evaluated ({e})")

    print("\nFor the structurally feasible circuit(s), the VF2 search is run"
          " (the actual strategy of the QGSS lab-2 notebook):\n")
    for r in results:
        if r["structurally_feasible_without_swaps"] and r["num_qubits_circuit"] <= 10:
            print(f"-- {r['qasm_path']} --")
            find_layout_candidates_by_isomorphism(r["qasm_path"], backend, max_candidates=3)
            print()
