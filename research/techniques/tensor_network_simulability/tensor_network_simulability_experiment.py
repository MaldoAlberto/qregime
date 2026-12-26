"""
The other half of the "lattice + minimum energy" idea: represent each circuit
as a real TENSOR NETWORK (one tensor per gate, one index per wire segment
between consecutive gates on the same qubit) and use a real contraction-order
optimizer (cotengra) to measure how cheap it is to simulate the circuit
classically.

Why this is literally "looking for the minimum energy" on a lattice-like
structure: finding the optimal contraction order of a tensor network is an
NP-hard hypergraph-partitioning problem, and cotengra solves it by default with
SIMULATED ANNEALING (the same combinatorial optimization algorithm used in this
project's Ising/MaxCut experiment) -- here the "cost" being minimized is the
number of floating-point operations (flops) or the contraction width (the size
of the largest intermediate tensor, a direct analogue of the treewidth of the
interaction graph).

Hypothesis to test: if a circuit is "lattice-like" (a sparse interaction graph
of low density -- what spectral_sparsifiability already measures), it should be
cheap to contract (low contraction width). If that is confirmed,
spectral_sparsifiability and the real contraction width should be correlated --
which would be evidence that both measure the SAME underlying structural
property, only by different routes (spectral algebra vs. combinatorial
optimization of the contraction).

Declared limitation: the contraction cost depends on the ORDER in which
cotengra decides to contract, which is a HEURISTIC (annealing with a bounded
number of repeats), not the guaranteed global optimum -- the best found in
`max_repeats` attempts is reported, not the true NP-hard minimum.
"""

import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import cotengra as ctg
from qiskit import QuantumCircuit, transpile

REAL_BASIS = ["cz", "rz", "sx", "x"]


def to_real_basis(qc: QuantumCircuit):
    return transpile(qc, basis_gates=REAL_BASIS, optimization_level=1, seed_transpiler=0)


def circuit_to_tensor_network(qc: QuantumCircuit):
    """
    Builds the index structure of the tensor network (WITHOUT numerical values --
    cotengra only needs the connection structure to search for the contraction
    order, not the actual tensors, exactly as opt_einsum/cotengra are used in
    production to PLAN a contraction before running it).

    Each 1- or 2-qubit gate (after transpiling to REAL_BASIS, which only has 1- and
    2-qubit gates) becomes a tensor whose input indices are the current "wire" of
    each qubit it touches, and whose output indices are NEW wires (the gate
    relabels the wire).

    Input and output are FIXED (|0...0> as input, a fixed bitstring as output) by
    giving those boundary indices dimension 1 -- this measures the cost of ONE
    transition amplitude, the standard metric used in the "quantum
    advantage"/supremacy literature to characterize how hard a circuit is to
    simulate classically (Boixo et al. 2018, and the Google Sycamore benchmarks use
    exactly this quantity).
    """
    n = qc.num_qubits
    counters = [0] * n
    inputs = []
    initial_idx = [f"q{q}_0" for q in range(n)]

    for instr in qc.data:
        qubits = [qc.find_bit(q).index for q in instr.qubits]
        idx_group = []
        for q in qubits:
            in_idx = f"q{q}_{counters[q]}"
            counters[q] += 1
            out_idx = f"q{q}_{counters[q]}"
            idx_group.extend([in_idx, out_idx])
        inputs.append(tuple(idx_group))

    final_idx = [f"q{q}_{counters[q]}" for q in range(n)]

    size_dict = {}
    for group in inputs:
        for idx in group:
            size_dict[idx] = 2
    # fix the boundary (input |0...0>, output to a fixed bitstring) to
    # dimension 1 -- one specific transition amplitude, not the full state
    for idx in initial_idx + final_idx:
        size_dict[idx] = 1

    output = ()  # scalar: a single amplitude
    return inputs, output, size_dict


def measure_contraction_cost(qc: QuantumCircuit, max_repeats=24, seed=0):
    real_qc = to_real_basis(qc)
    inputs, output, size_dict = circuit_to_tensor_network(real_qc)

    opt = ctg.HyperOptimizer(minimize="flops", max_repeats=max_repeats,
                              progbar=False, parallel=False)
    tree = opt.search(inputs, output, size_dict)

    return {
        "num_qubits": real_qc.num_qubits,
        "num_tensors": len(inputs),
        "log2_flops": float(np.log2(max(tree.contraction_cost(), 1))),
        "contraction_width": float(tree.contraction_width()),  # log2 of the largest intermediate tensor
    }


def run():
    import sys
    sys.path.insert(0, ".")
    from build_circuit_dataset import generate_circuits as gen1
    from build_circuit_dataset_v2 import generate_circuits as gen2
    import re

    # one representative instance per family, of moderate and comparable size
    # (not all 98 -- this is a proof of concept of the metric, not an exhaustive
    # sweep; it is declared as such)
    targets = {
        "QFT": "QFT_n8", "Adder": "Adder_n5",
        "QAOA": "QAOA_n8_d0.4", "Random": "Random_n8_depth16",
        "GHZ": "GHZ_n8", "VQEansatz": "VQEansatz_n8_r2",
        "Grover": "Grover_n5", "ToffoliChain": "ToffoliChain_n8",
        "QPE": "QPE_ncount5",
    }

    circuits = dict(gen1())
    circuits.update(dict(gen2()))

    rows = []
    print(f"{'family':14s} {'circuit':20s} {'qubits':>7s} {'tensores':>9s} "
          f"{'log2(flops)':>12s} {'ancho_contraccion':>18s}")
    for fam, name in targets.items():
        if name not in circuits:
            print(f"{fam:14s} {name:20s}  SKIPPED (not found in the dataset)")
            continue
        qc = circuits[name]
        try:
            r = measure_contraction_cost(qc, max_repeats=24, seed=hash(name) % 2**31)
            r["family"] = fam
            r["name"] = name
            rows.append(r)
            print(f"{fam:14s} {name:20s} {r['num_qubits']:7d} {r['num_tensors']:9d} "
                  f"{r['log2_flops']:12.2f} {r['contraction_width']:18.2f}")
        except Exception as e:
            print(f"{fam:14s} {name:20s}  ERROR ({type(e).__name__}: {e})")

    with open("tensor_network_contraction_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\n{len(rows)} circuits analyzed, saved in tensor_network_contraction_results.json")
    return rows


if __name__ == "__main__":
    run()
