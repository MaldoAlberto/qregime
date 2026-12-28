"""
Comparison: a PRIOR decision system (cheap, a direct check of phase-gadget
fusion, WITHOUT restructuring the diagram) vs a POSTERIOR one (the full
full_reduce, which also uses "pivoting" to CREATE fusions that did not exist in
the original diagram).

Motivation: instead of approximating with ML whether ZX-calculus will help
(which failed to generalize on QAOA/VQE-ansatz, see Part 9), use directly the
real analytic criterion the literature already describes (Kissinger-van de
Wetering 2019): two phase gadgets fuse if they act on the SAME set of neighbors.
PyZX exposes this as its own cheap step (`gadget_simp` /
`merge_phase_gadgets_for_apply`), separate from the full `full_reduce` (which
also uses `pivot_gadget_simp` to restructure the diagram and create new fusions
that did not exist at the start -- the expensive/heuristic part).

Question answered empirically: does the cheap check (are there gadgets already
aligned?) predict well whether paying the cost of full_reduce is worth it? Or
does the restructuring through pivoting contribute a substantial fraction of the
total gain, so that a "prior" check would systematically underestimate the real
benefit?
"""

import warnings
warnings.filterwarnings("ignore")

import json
import time
import pyzx as zx
from qiskit import QuantumCircuit, transpile, qasm2

from qasm_hypergraph import resource_report

REAL_BASIS = ["cz", "rz", "sx", "x"]


def to_real_basis_pyzx(qc: QuantumCircuit):
    normalized = transpile(qc, basis_gates=REAL_BASIS, optimization_level=1, seed_transpiler=0)
    return zx.Circuit.from_qasm(qasm2.dumps(normalized))


def tcount_of_qasm_str(qasm_str, basis_normalize=True):
    qc = QuantumCircuit.from_qasm_str(qasm_str)
    if basis_normalize:
        c = to_real_basis_pyzx(qc)
    else:
        c = zx.Circuit.from_qasm(qasm_str)
    return resource_report(c)["tcount"]


def measure_pre_and_post(original_qasm_str):
    """
    original_qasm_str: the circuit ALREADY in PyZX's native basis (the one passed to
    full_reduce in the rest of the project).
    """
    tcount_before = tcount_of_qasm_str(original_qasm_str)
    if tcount_before == 0:
        return None

    # --- PRIOR system: only fuse gadgets already aligned, WITHOUT pivoting ---
    t0 = time.perf_counter()
    g_pre = zx.Circuit.from_qasm(original_qasm_str).to_graph()
    zx.simplify.interior_clifford_simp(g_pre)   # basic Clifford cleanup (cheap, guaranteed)
    zx.simplify.gadget_simp(g_pre)              # ONLY direct fusion of aligned gadgets
    t_pre = time.perf_counter() - t0
    try:
        c_pre = zx.extract_circuit(g_pre.copy())
        tcount_pre = resource_report(zx.Circuit.from_qasm(c_pre.to_qasm()))["tcount"] \
            if False else tcount_of_qasm_str(c_pre.to_qasm(), basis_normalize=True)
    except Exception:
        tcount_pre = tcount_before  # extraction failed -> treat as "no usable gain"

    # --- POSTERIOR system: the full full_reduce (includes pivoting) ---
    t0 = time.perf_counter()
    g_post = zx.Circuit.from_qasm(original_qasm_str).to_graph()
    zx.simplify.full_reduce(g_post, quiet=True)
    t_post = time.perf_counter() - t0
    c_post = zx.extract_circuit(g_post.copy())
    tcount_post = tcount_of_qasm_str(c_post.to_qasm(), basis_normalize=True)

    gain_pre = 100.0 * (tcount_before - tcount_pre) / tcount_before
    gain_post = 100.0 * (tcount_before - tcount_post) / tcount_before

    return {
        "tcount_before": tcount_before,
        "tcount_pre": tcount_pre, "tcount_post": tcount_post,
        "gain_pre_pct": gain_pre, "gain_post_pct": gain_post,
        "time_pre_s": t_pre, "time_post_s": t_post,
        "pre_predicts_post_well": abs(gain_pre - gain_post) < 5.0,
    }


if __name__ == "__main__":
    import sys
    from build_circuit_dataset import generate_circuits
    from qiskit import qasm2 as _qasm2

    circuits = generate_circuits()
    results = []
    print(f"{'circuit':26s} {'T before':>8s} {'PRIOR gain':>16s} {'POSTERIOR gain':>19s} "
          f"{'t_prior':>9s} {'t_posterior':>11s} {'prior predicts well':>20s}")
    for name, qc in circuits:
        qasm_str = _qasm2.dumps(qc)
        r = measure_pre_and_post(qasm_str)
        if r is None:
            continue
        r["name"] = name
        results.append(r)
        print(f"{name:26s} {r['tcount_before']:8d} {r['gain_pre_pct']:15.1f}% {r['gain_post_pct']:18.1f}% "
              f"{r['time_pre_s']:8.3f}s {r['time_post_s']:10.3f}s {'YES' if r['pre_predicts_post_well'] else 'NO':>20s}")

    with open("pre_vs_post_zx_results.json", "w") as f:
        json.dump(results, f, indent=2)

    n = len(results)
    ok = sum(1 for r in results if r["pre_predicts_post_well"])
    speedup = sum(r["time_post_s"] for r in results) / max(sum(r["time_pre_s"] for r in results), 1e-9)
    print(f"\nN={n}  the prior check predicts well (diff<5pp) in {ok}/{n} ({100*ok/n:.1f}%)")
    print(f"speed: the prior check is {speedup:.1f}x faster on average than full_reduce")
