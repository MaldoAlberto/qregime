"""
Comparison of SwapStrategy (Qiskit's structured routing for circuits with
mutually commuting two-qubit gates, e.g. QAOA) vs SabreSwap (generic heuristic
search), on random 17-qubit graphs of increasing density -- Part 8.3 of the
report.

Bug found and fixed originally (it is left documented here because it is easy
to repeat): wrapping a raw PauliEvolutionGate in a
PassManager([Commuting2qGateRouter(strategy)]) WITHOUT first running
FindCommutingPauliEvolutions() makes the router simply copy the node without
routing (0 SWAPs, a physically impossible result).
FindCommutingPauliEvolutions() has to be inserted BEFORE
Commuting2qGateRouter.
"""

import json
import warnings
warnings.filterwarnings("ignore")

import networkx as nx
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import PassManager, CouplingMap
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing import (
    SwapStrategy, FindCommutingPauliEvolutions, Commuting2qGateRouter,
)

NUM_QUBITS = 17
DENSITIES = [0.15, 0.30, 0.45, 0.60, 0.80, 1.00]


def build_cost_operator(graph, gamma=0.7):
    n = graph.number_of_nodes()
    pauli_terms = []
    for u, v in graph.edges():
        label = ["I"] * n
        label[u] = "Z"
        label[v] = "Z"
        pauli_terms.append(("".join(label), gamma))
    return SparsePauliOp.from_list(pauli_terms)


def swapstrategy_route(graph):
    op = build_cost_operator(graph)
    qc = QuantumCircuit(NUM_QUBITS)
    qc.append(PauliEvolutionGate(op, time=1.0), range(NUM_QUBITS))

    strategy = SwapStrategy.from_line(list(range(NUM_QUBITS)))
    pm = PassManager([
        FindCommutingPauliEvolutions(),   # without this pass, the router is a no-op
        Commuting2qGateRouter(strategy),
    ])
    routed = pm.run(qc)
    # count the SWAPs at the HIGHEST level (no decompose): as soon as a single
    # level is decomposed, the router already synthesizes each SWAP inside the
    # commuting block into 3 CX and the "swap" count drops to 0 -- checked
    # explicitly (reps=0 -> swap=120; reps=1 -> swap=0, cx=360)
    counts = routed.count_ops()
    # the depth DOES need the composite blocks to be expanded to be comparable
    # with Sabre's depth (which already works at the CX level)
    depth = routed.decompose(reps=2).depth()
    return counts.get("swap", 0), depth


def sabre_route(graph):
    qc = QuantumCircuit(NUM_QUBITS)
    qc.h(range(NUM_QUBITS))
    for u, v in graph.edges():
        qc.cx(u, v)
        qc.rz(0.7, v)
        qc.cx(u, v)

    coupling = CouplingMap.from_line(NUM_QUBITS)
    # basis_gates is NOT forced here: if it were forced to ["cx","rz","h"], each
    # inserted SWAP would be synthesized into 3 CX and disappear from the count --
    # the SWAP is left as a named instruction so it can be counted
    routed = transpile(
        qc, coupling_map=coupling, routing_method="sabre",
        layout_method="sabre",
        optimization_level=1, seed_transpiler=0,
    )
    counts = routed.count_ops()
    return counts.get("swap", 0), routed.depth()


def run_sweep():
    results = []
    for density in DENSITIES:
        graph = nx.gnp_random_graph(NUM_QUBITS, density, seed=0)
        sw_swaps, sw_depth = swapstrategy_route(graph)
        sa_swaps, sa_depth = sabre_route(graph)
        row = {
            "density": density, "num_edges": graph.number_of_edges(),
            "swapstrategy_swaps": sw_swaps, "swapstrategy_depth": sw_depth,
            "sabre_swaps": sa_swaps, "sabre_depth": sa_depth,
        }
        results.append(row)
        print(f"density={density:.2f}  edges={graph.number_of_edges():4d}   "
              f"SwapStrategy: SWAPs={sw_swaps:4d} depth={sw_depth:4d}   "
              f"Sabre: SWAPs={sa_swaps:4d}  depth={sa_depth:4d}")
    with open("paper/data/density_sweep.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved in paper/data/density_sweep.json")
    return results


if __name__ == "__main__":
    run_sweep()
