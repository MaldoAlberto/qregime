"""
STAGE 0 (new, before estimating QEM or FTQC): search, among several REAL
transpilation configurations (not an isolated calibration heuristic -- see
below why that one failed), for the one that gives the LOWEST measured
effective physical error for THIS circuit on THIS backend.

Why this and not a "pick the best calibrated region" heuristic: that was tried
first (finding the 16-qubit subgraph with the lowest average link error) and
gave a WORSE result than a multi-seed search with the full transpiler
(2,071,530 vs 470,970 final physical qubits on the test circuit) -- the
calibration quality of a region does NOT predict the real error once the
circuit is routed there (a region that is well calibrated on average can force
more SWAPs if its topology does not match the circuit's interaction graph, and
those extra SWAPs outweigh the calibration gain). What has to be explored is
the joint layout+routing search (which SabreLayout already does internally,
differently with each seed), not a separate calibration metric.

This module simply tries N seeds of the real transpiler (optimization_level=3,
which already enables SabreLayout with iterative refinement) and keeps the one
with the lowest MEASURED (not estimated) avg_error on the real, already
transpiled circuit -- the same real_two_qubit_error_rate the rest of the
project already uses for everything.
"""
import time

from qiskit import QuantumCircuit, transpile
from case_study import real_two_qubit_error_rate


def find_best_layout(qasm_path: str, backend, n_trials: int = 20,
                       optimization_level: int = 3, verbose: bool = False):
    qc = QuantumCircuit.from_qasm_file(qasm_path)

    best = None
    t0 = time.time()
    for seed in range(n_trials):
        transpiled = transpile(qc, backend=backend, optimization_level=optimization_level,
                                 seed_transpiler=seed)
        avg_error, fidelity, n2q, shot_time_s = real_two_qubit_error_rate(transpiled, backend)
        if best is None or avg_error < best["avg_error"]:
            best = {"seed": seed, "avg_error": avg_error, "fidelity": fidelity,
                    "num_2q_gates": n2q, "shot_time_s": shot_time_s,
                    "transpiled_circuit": transpiled}
        if verbose:
            print(f"    seed={seed:2d}  2q_gates={n2q:5d}  avg_error={avg_error:.5f}"
                  f"{'  <- best so far' if best['seed'] == seed else ''}")

    if verbose:
        print(f"  best seed: {best['seed']}  avg_error={best['avg_error']:.5f}  "
              f"({n_trials} configurations tried in {time.time()-t0:.1f}s)")
    return best


if __name__ == "__main__":
    import sys
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    from pipeline_v2 import estimate_with_azure_qre

    qasm_path = sys.argv[1] if len(sys.argv) > 1 else "shor_like_sequential.qasm"
    backend = FakeTorino()

    print(f"Searching for the best layout/routing configuration for {qasm_path} ({20} seeds)...")
    best = find_best_layout(qasm_path, backend, n_trials=20, verbose=True)

    from qasm_hypergraph import load_qasm_circuit, resource_report
    metrics = resource_report(load_qasm_circuit(qasm_path).to_basic_gates())
    tcount, nq = metrics["tcount"], metrics["num_qubits"]

    az = estimate_with_azure_qre(num_logical_qubits=nq, tcount=tcount,
                                   p_phys=max(best["avg_error"], 1e-6))
    print(f"\n  with the best configuration found: d={az['logicalQubit']['codeDistance']}  "
          f"physical_qubits={az['physicalCounts']['physicalQubits']:,}")
