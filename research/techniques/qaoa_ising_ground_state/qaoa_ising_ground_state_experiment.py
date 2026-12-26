"""
Map the problem each QAOA circuit of this project encodes to an Ising model
(MaxCut on the same random graph already used in build_circuit_dataset.py) and
look for its ground state (minimum energy) in three different ways, for an
honest comparison:

  1. EXACT (brute force, 2^n assignments -- feasible for n<=16, which is the
     real range of this project): the true minimum, without approximation.
  2. Approximate classical (simulated annealing, a standard classical
     combinatorial optimization method, nothing quantum).
  3. REAL QAOA p=1, in two forms:
     a. With the FIXED parameters already used when building the dataset
        (gamma=0.7, beta=0.4, not optimized) -- what the project already had.
     b. With actually OPTIMIZED parameters (scipy.optimize on the real
        expectation value through Statevector) -- the best possible case of
        QAOA p=1 on these instances.

Why this matters for the decision layer: it connects the "lattice + minimum
energy" idea with the problem QAOA already tries to solve by design. If
classical annealing equals or beats optimized QAOA on these instances (an
expected and well-documented result in the literature for QAOA p=1 on small
random graphs), that is an honest limitation to report, not a reason not to
report it.

Declared limitation: brute force and annealing run on the SAME small instances
(n<=16) of this project -- large instances, where quantum advantage (if it
exists) would typically be sought, are not tested.
"""

import warnings
warnings.filterwarnings("ignore")

import json
import itertools
import numpy as np
import networkx as nx
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def build_graph(n, density):
    return nx.gnp_random_graph(n, density, seed=hash((n, density)) % 1000)


def cut_value(bitstring, edges):
    """bitstring: tuple of 0/1. Counts how many edges are CUT (endpoints in
    different partitions) -- the real MaxCut objective."""
    return sum(1 for (u, v) in edges if bitstring[u] != bitstring[v])


def exact_ground_state_from_cutvals(cutvals):
    """Vectorized brute force: the maximum over the 2^n already precomputed
    assignments -- exact, without approximation, only faster to compute."""
    return int(np.max(cutvals))


def simulated_annealing_maxcut(n, edges, iters=1500, restarts=4, seed=0):
    """Standard classical method (nothing quantum): one spin flip at a time,
    accepting worse solutions with decreasing Boltzmann probability
    (temperature). Real, not a placeholder. The cut delta is computed only over
    the neighbors of the flipped qubit (O(degree), not O(|E|) per step)."""
    neighbors = {q: [] for q in range(n)}
    for (u, v) in edges:
        neighbors[u].append(v)
        neighbors[v].append(u)

    rng = np.random.default_rng(seed)
    best_overall = -1
    for r in range(restarts):
        state = rng.integers(0, 2, size=n)
        current = sum(1 for (u, v) in edges if state[u] != state[v])
        best = current
        for t in range(iters):
            temp = max(0.01, 1.0 * (1 - t / iters))
            i = rng.integers(0, n)
            before = sum(1 for j in neighbors[i] if state[i] != state[j])
            state[i] ^= 1
            after = sum(1 for j in neighbors[i] if state[i] != state[j])
            delta = after - before
            if delta >= 0 or rng.random() < np.exp(delta / temp):
                current += delta
                best = max(best, current)
            else:
                state[i] ^= 1  # undo
        best_overall = max(best_overall, best)
    return best_overall


def qaoa_p1_circuit(n, edges, gamma, beta):
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for u, v in edges:
        qc.cx(u, v)
        qc.rz(2 * gamma, v)
        qc.cx(u, v)
    for q in range(n):
        qc.rx(2 * beta, q)
    return qc


def precompute_cutvals(n, edges):
    """Vectorized with numpy (no Python loop per state): the cut value of EACH
    of the 2^n classical strings, computed once per graph -- this is what makes
    the later evaluation of <C> cheap, without changing the result (it is still the
    same exact expectation value)."""
    idx = np.arange(2 ** n)
    bits = ((idx[:, None] >> np.arange(n - 1, -1, -1)) & 1)  # shape (2^n, n)
    cutvals = np.zeros(2 ** n, dtype=np.int32)
    for (u, v) in edges:
        cutvals += (bits[:, u] != bits[:, v]).astype(np.int32)
    return cutvals


def expected_cut_value_fast(n, gamma, beta, edges, cutvals):
    """ACTUAL expectation value of the cost function (MaxCut) under the QAOA
    p=1 state, through an exact Statevector (no shots, no sampling noise),
    vectorized with the precomputed cutvals array."""
    qc = qaoa_p1_circuit(n, edges, gamma, beta)
    probs = Statevector(qc).probabilities()
    return float(np.dot(probs, cutvals))


def optimize_qaoa_p1(n, edges, cutvals, restarts=4, seed=0):
    rng = np.random.default_rng(seed)
    best_val, best_params = -1.0, (0.0, 0.0)
    for _ in range(restarts):
        g0, b0 = rng.uniform(0, np.pi, 2)
        res = minimize(lambda x: -expected_cut_value_fast(n, x[0], x[1], edges, cutvals),
                        x0=[g0, b0], method="Nelder-Mead",
                        options={"xatol": 1e-2, "fatol": 1e-2, "maxiter": 40})
        val = -res.fun
        if val > best_val:
            best_val, best_params = val, tuple(res.x)
    return best_val, best_params


def run():
    configs = [(n, d) for n in [6, 8, 10, 12, 14, 16] for d in [0.2, 0.4, 0.6, 0.8]]
    rows = []
    print(f"{'n':>3s} {'dens':>5s} {'|E|':>4s} {'maxcut_exacto':>14s} {'annealing':>10s} "
          f"{'QAOA_fixed(0.7,0.4)':>19s} {'QAOA_optimized':>16s} {'ratio_opt/exact':>17s}")
    for n, density in configs:
        g = build_graph(n, density)
        edges = list(g.edges())
        if len(edges) == 0:
            continue

        cutvals = precompute_cutvals(n, edges)
        exact = exact_ground_state_from_cutvals(cutvals)
        annealing = simulated_annealing_maxcut(n, edges, seed=hash((n, density, "sa")) % 2**31)
        fixed_val = expected_cut_value_fast(n, 0.7, 0.4, edges, cutvals)
        opt_val, opt_params = optimize_qaoa_p1(n, edges, cutvals, seed=hash((n, density, "qaoa")) % 2**31)
        ratio_opt = opt_val / exact if exact > 0 else float("nan")
        ratio_annealing = annealing / exact if exact > 0 else float("nan")

        rows.append({
            "n": n, "density": density, "num_edges": len(edges),
            "maxcut_exact": exact, "annealing_best": annealing,
            "qaoa_fixed_params_expected": fixed_val,
            "qaoa_optimized_expected": opt_val, "qaoa_optimized_params": opt_params,
            "ratio_annealing_over_exact": ratio_annealing,
            "ratio_qaoa_optimized_over_exact": ratio_opt,
        })
        print(f"{n:3d} {density:5.1f} {len(edges):4d} {exact:14d} {annealing:10d} "
              f"{fixed_val:19.2f} {opt_val:16.2f} {ratio_opt:17.3f}")

    with open("qaoa_ising_ground_state_results.json", "w") as f:
        json.dump(rows, f, indent=2)

    n_ok = sum(1 for r in rows)
    avg_ratio_opt = np.mean([r["ratio_qaoa_optimized_over_exact"] for r in rows])
    avg_ratio_ann = np.mean([r["ratio_annealing_over_exact"] for r in rows])
    beats = sum(1 for r in rows if r["ratio_qaoa_optimized_over_exact"] > r["ratio_annealing_over_exact"])
    print(f"\nN={n_ok} instances")
    print(f"Average ratio optimized QAOA p=1 / exact optimum: {avg_ratio_opt:.3f}")
    print(f"Average ratio simulated annealing / exact optimum: {avg_ratio_ann:.3f}")
    print(f"Optimized QAOA p=1 beats classical annealing in {beats}/{n_ok} instances")


if __name__ == "__main__":
    run()
