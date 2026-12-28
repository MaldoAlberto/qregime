"""
Turns circuit reduction (T-count) into an explicit DECISION VARIABLE of the
QEM-vs-FTQC verdict, instead of a preliminary step that is simply applied or
not. The concrete question: for the Shor-like circuit (the only case in this
project that does not clearly fall in any regime today), HOW MUCH T-count
reduction would be needed for the verdict to change?

We did not find any published work that formulates circuit reduction
(ZX-calculus, teleportation, etc.) as a DECISION lever for the regime -- the
circuit-reduction literature optimizes resources for their own sake; resource
estimators (Azure QRE) do not include circuit reduction before estimating.
This is the question that intersection leaves unanswered, and this script
answers it for a real case.

Methodology (declared explicitly):
  - The QEM time is kept FIXED at the value measured TODAY (it is not modeled
    as a function of the T-count, since ZX-calculus reduces the T-count, not
    necessarily the two-qubit gate count that dominates the QEM time) -- this
    is a declared modeling choice, not a hidden assumption.
  - Only the T-count (and therefore the FTQC cost through Azure QRE and our
    own estimator) is swept hypothetically from 0% to 90% reduction.
  - p_phys (the real measured physical error rate) and num_qubits stay fixed
    at their real measured values -- they are not re-simulated for each sweep
    point (it would be very expensive); this assumes that the T-count
    reduction does not change the layout/routing significantly, a reasonable
    simplification since ZX-calculus acts on the non-Clifford structure of the
    circuit, not on its two-qubit connectivity.
"""
from qiskit_ibm_runtime.fake_provider import FakeTorino

from qasm_hypergraph import load_qasm_circuit, resource_report
from layout_noise_search import find_best_layout
from case_study import qem_expected_time_to_reliable_answer
from pipeline_v2 import estimate_with_azure_qre
from open_resource_estimator import estimate_open_ftqc
from evaluate_circuit import _signal_or_noise


def sweep(qasm_path: str, backend=None, budget_multiplier: int = 50,
          reduction_fractions=None, verbose: bool = True):
    backend = backend or FakeTorino()
    reduction_fractions = reduction_fractions or [0.0, 0.1, 0.2, 0.3, 0.392, 0.5, 0.6, 0.7, 0.8, 0.9]

    circuit = load_qasm_circuit(qasm_path).to_basic_gates()
    metrics = resource_report(circuit)
    nq, tcount_original = metrics["num_qubits"], metrics["tcount"]

    if verbose:
        print(f"Circuit: {qasm_path}  (qubits={nq}, T-count original={tcount_original})")
        print("Searching for the best real layout/routing (20 seeds, STAGE 0)...")
    best_layout = find_best_layout(qasm_path, backend, n_trials=20, optimization_level=3, verbose=False)
    p_phys = max(best_layout["avg_error"], 1e-6)
    qem_time_s = qem_expected_time_to_reliable_answer(best_layout["shot_time_s"], best_layout["fidelity"])
    physical_budget = backend.num_qubits * budget_multiplier

    if verbose:
        print(f"  measured p_phys (best of 20 seeds) = {p_phys:.5f}")
        print(f"  measured QEM time (FIXED during the sweep) = {qem_time_s:.3e} s")
        print(f"  physical qubit budget = {physical_budget:,}\n")
        print(f"{'reduction':>10s} {'T-count':>8s} {'qubits Azure':>13s} {'feasible?':>10s} "
              f"{'FTQC time (Azure)':>20s} {'verdict':>32s}")

    rows = []
    for f in reduction_fractions:
        tcount = max(1, round(tcount_original * (1 - f)))
        azure = estimate_with_azure_qre(num_logical_qubits=nq, tcount=tcount, p_phys=p_phys)
        ftqc_qubits = azure["physicalCounts"]["physicalQubits"]
        ftqc_time_azure_s = azure["physicalCounts"]["runtime"] / 1e9
        ftqc_feasible = ftqc_qubits <= physical_budget

        own = estimate_open_ftqc(nq, tcount, p_phys=p_phys)
        ftqc_time_own_s = own["runtime_s"] if own.get("feasible") else None

        verdict, detail = _signal_or_noise(qem_time_s, ftqc_time_azure_s, ftqc_time_own_s, ftqc_feasible)
        rows.append({"reduction_fraction": f, "tcount": tcount, "ftqc_qubits": ftqc_qubits,
                     "ftqc_feasible": ftqc_feasible, "ftqc_time_azure_s": ftqc_time_azure_s,
                     "verdict": verdict})
        if verbose:
            print(f"{f*100:9.1f}% {tcount:8d} {ftqc_qubits:13,d} {'YES' if ftqc_feasible else 'NO':>10s} "
                  f"{ftqc_time_azure_s:20.3e} {verdict:>32s}")

    # find the crossing point (first fraction where the verdict changes with respect to 0%)
    baseline_verdict = rows[0]["verdict"]
    crossover = next((r for r in rows if r["verdict"] != baseline_verdict), None)
    if verbose:
        print()
        if crossover:
            print(f"CROSSING FOUND: the verdict changes from '{baseline_verdict}' to "
                  f"'{crossover['verdict']}' between {rows[rows.index(crossover)-1]['reduction_fraction']*100:.1f}% "
                  f"and {crossover['reduction_fraction']*100:.1f}% T-count reduction "
                  f"(T-count {rows[rows.index(crossover)-1]['tcount']} -> {crossover['tcount']}).")
        else:
            print(f"NO CROSSING: the verdict stays '{baseline_verdict}' over the WHOLE range tried "
                  f"(0% to {reduction_fractions[-1]*100:.0f}% T-count reduction). No "
                  f"reasonable amount of T-count reduction, on its own, moves the needle for this circuit.")
    return rows, crossover


if __name__ == "__main__":
    import sys
    qasm_path = sys.argv[1] if len(sys.argv) > 1 else "shor_like_sequential.qasm"
    sweep(qasm_path)
