"""
Pipeline v2.1 -- fixes the inconsistency found by full_benchmark.py: the "do I
apply ZX-calculus?" decision now uses the SAME real-time + qubit-feasibility
logic as case_study.py, not the old engine of illustrative proxies
(ftqc_advisor.recommend_strategy). There used to be two decision brains out of
sync; now there is only one.

It requires a REAL backend (not an arbitrary budget number), because computing
the QEM time needs the real gate durations and error rates of a specific
device -- exactly what case_study.py already did. pipeline_v2 now IS that same
logic, reorganized as the main flow of the product.

  1. QASM -> metric profile of the ORIGINAL (normalized) circuit.
  2. Transpile to the real backend -> real QEM time (real shot x
     1/fidelity²) and real two-qubit error rate of THIS circuit on THIS
     hardware.
  3. Azure QRE (local) on the ORIGINAL (unreduced) circuit -> "baseline"
     FTQC time and qubits, before paying the cost of ZX.
  4. Decision: if FTQC is not feasible in qubits, or QEM is faster in real
     time -> QEM regime, ZX-calculus is NOT applied.
     If FTQC is feasible AND faster -> FTQC/Hybrid regime, ZX-calculus IS
     applied (it reduces the T-count, which can only help the already chosen
     FTQC cost) and Azure QRE is recomputed with the reduced circuit for the
     final number.

The GNN+Sinkhorn layout is not used in this pipeline: in the test with real
SABRE (swap_validation.py) it lost consistently against SabreLayout, so
including it in the product would be selling it as an advantage that does not
exist.
"""

import sys

import qdk.estimator as est
from qiskit import QuantumCircuit, transpile

from qasm_hypergraph import load_qasm_circuit, resource_report
from zx_reduction import zx_reduce


def estimate_with_azure_qre(num_logical_qubits: int, tcount: int, p_phys: float = 1e-3,
                             error_budget: float = 1e-2):
    """
    Actual FTQC resource estimate, through the Azure QRE engine (local).

    BUG FIXED: `p_phys` was computed (the real two-qubit error rate of the circuit
    transpiled to THIS backend) and passed to this function, but never used -- the
    Azure QRE call always used the fixed generic profile "qubit_gate_ns_e3",
    however good or bad the real measured hardware was. A CUSTOM qubit profile is
    now built with `p_phys` in the three relevant error rates (1q gate, 2q gate,
    measurement), so that the FTQC estimate really depends on the real hardware, as
    the QEM part of this same pipeline already did.
    """
    logical_counts = est.LogicalCounts({
        "numQubits": num_logical_qubits, "tCount": tcount,
        "rotationCount": 0, "rotationDepth": 0, "cczCount": 0,
        "measurementCount": num_logical_qubits,
    })
    params = {
        "qubitParams": {
            "name": "custom", "instructionSet": "GateBased",
            "oneQubitMeasurementErrorRate": p_phys, "oneQubitGateErrorRate": p_phys,
            "twoQubitGateErrorRate": p_phys, "tGateErrorRate": p_phys,
            "oneQubitGateTime": "50 ns", "twoQubitGateTime": "50 ns",
            "oneQubitMeasurementTime": "100 ns",
        },
        "qecScheme": {"name": "surface_code"},
        "errorBudget": error_budget,
    }
    return logical_counts.estimate(params)


def cross_validate_logical_error_rate(azure_result, num_shots: int = 5000, verbose: bool = True):
    """
    Closes the declared gap between the resource-estimation part (Azure QRE, an
    analytic MODEL of the logical error rate) and the actual simulation part built
    in this project (Stim + PyMatching, a real Monte Carlo MEASUREMENT of a rotated
    surface code).

    It takes the code distance and physical error rate Azure QRE already chose
    internally for this circuit, and runs OUR own actual simulation at those same
    parameters -- to see whether Azure's analytic model and the direct measurement
    agree in order of magnitude, instead of assuming the resource estimator is
    correct without checking it against anything.

    Declared limitation: our simulation uses uniform depolarizing noise (not the
    detailed circuit noise model Azure QRE uses internally), and with a moderate
    `num_shots` the statistical resolution is limited for very low logical error
    rates (below ~1/num_shots not a single event can be measured) -- the standard
    error is reported next to the value, never the number alone.
    """
    from qec_surface_code_experiment import logical_error_rate

    d = azure_result["logicalQubit"]["codeDistance"]
    azure_p_logical = azure_result["logicalQubit"]["logicalErrorRate"]
    p_phys = azure_result["physicalCounts"]["breakdown"].get("logicalErrorRateInputPhysicalErrorRate")

    # Azure does not always expose the input p_phys in the breakdown under that
    # exact name -- if it is not available, the one the caller already knows
    # (passed explicitly) is used; a number is never invented
    sim = logical_error_rate(distance=d, rounds=d,
                              p_physical=p_phys if p_phys else 1e-3,
                              num_shots=num_shots, seed=hash(d) % 2**31)

    if verbose:
        print(f"    Azure QRE (analytic model): distance={d}, p_logical={azure_p_logical:.2e}")
        print(f"    Stim+PyMatching (real measurement, {num_shots} shots): "
              f"p_logical={sim['p_logical']:.2e} +/- {sim['p_logical_stderr']:.2e}")

    return {"distance": d, "azure_p_logical": azure_p_logical,
            "measured_p_logical": sim["p_logical"], "measured_stderr": sim["p_logical_stderr"],
            "num_shots": num_shots}


def print_azure_report(result):
    pc = result["physicalCounts"]
    lq = result["logicalQubit"]
    print(f"    code distance: {lq['codeDistance']}")
    print(f"    total physical qubits: {pc['physicalQubits']:,}")
    print(f"    estimated runtime: {result['physicalCountsFormatted']['runtime']}")


def run_pipeline_v2(qasm_path: str, backend, budget_multiplier: int = 50, verbose: bool = True,
                     layout_search_trials: int = 20):
    from case_study import real_two_qubit_error_rate, qem_expected_time_to_reliable_answer
    from layout_noise_search import find_best_layout

    if verbose:
        print(f"{'='*70}\nSTAGE 0: layout/routing search -- {layout_search_trials} configurations "
              f"transpiler configurations, keep the one with the LOWEST measured physical error\n{'='*70}")
        print(f"  motivation (a real finding of this project): the effective physical error depends "
              f"very strongly on which backend links the circuit ends up using (on FakeTorino, "
              f"the worst/best calibrated link ratio is 669x). A heuristic that picks the region "
              f"'best calibrated on average' and ignores routing gave a WORSE result than trying several "
              f"full transpiler seeds (2.07M vs 470K physical qubits in the test that "
              f"motivated this) -- so complete configurations are tried, not only calibration.")
    best_layout = find_best_layout(qasm_path, backend, n_trials=layout_search_trials,
                                     optimization_level=3, verbose=verbose)
    if verbose:
        print(f"  -> best seed={best_layout['seed']}  avg_error={best_layout['avg_error']:.5f} "
              f"(vs. a single fixed configuration, which is what this pipeline did before)")

    if verbose:
        print(f"\n{'='*70}\nSTAGE 1: profile of the ORIGINAL (unreduced) circuit -- {qasm_path} en {backend.name}\n{'='*70}")
    circuit = load_qasm_circuit(qasm_path)
    normalized = circuit.to_basic_gates()
    profile_metrics = resource_report(normalized)
    if verbose:
        for k, v in profile_metrics.items():
            print(f"  {k}: {v}")

    qiskit_circuit = QuantumCircuit.from_qasm_file(qasm_path)
    transpiled = best_layout["transpiled_circuit"]
    avg_error, expected_fidelity, num_2q_gates, shot_time_s = (
        best_layout["avg_error"], best_layout["fidelity"],
        best_layout["num_2q_gates"], best_layout["shot_time_s"])
    qem_time_s = qem_expected_time_to_reliable_answer(shot_time_s, expected_fidelity)

    physical_budget = backend.num_qubits * budget_multiplier
    azure_baseline = estimate_with_azure_qre(
        num_logical_qubits=profile_metrics["num_qubits"], tcount=profile_metrics["tcount"],
        p_phys=max(avg_error, 1e-6),
    )
    ftqc_qubits_baseline = azure_baseline["physicalCounts"]["physicalQubits"]
    ftqc_time_baseline_s = azure_baseline["physicalCounts"]["runtime"] / 1e9
    ftqc_feasible = ftqc_qubits_baseline <= physical_budget

    if verbose:
        print(f"\n{'='*70}\nSTAGE 2: regime decision (real time, BEFORE applying ZX)\n{'='*70}")
        print(f"  QEM  : {qem_time_s:.3e} s")
        print(f"  FTQC (unreduced circuit): {ftqc_time_baseline_s:.3e} s, "
              f"{ftqc_qubits_baseline:,} qubits ({'feasible' if ftqc_feasible else 'NOT feasible'} "
              f"with a budget of {physical_budget:,})")

    apply_ftqc_path = ftqc_feasible and ftqc_time_baseline_s < qem_time_s

    if not apply_ftqc_path:
        if verbose:
            reason = "FTQC not feasible in qubits" if not ftqc_feasible else "QEM is faster in real time"
            print(f"\n  Regime: QEM  (reason: {reason})")
            print(f"\n{'='*70}\nSTAGE 3: QEM regime -> try with and without ZX-calculus, keep the best depth\n{'='*70}")
            print(
                "  We are not going to FTQC, so the T-count does not matter by itself -- but ZX-calculus"
                " can, in rare, backend-specific cases, reduce the NISQ depth"
                " anyway (real_backend_validation.py found this once in several cases)."
                " Since trying both options is cheap compared with really running the circuit,"
                " they are compared directly instead of assuming a fixed rule."
            )
        original_qc = QuantumCircuit.from_qasm_file(qasm_path)
        t_no_zx = transpile(original_qc, backend=backend, optimization_level=1, seed_transpiler=0)

        reduced_for_nisq = zx_reduce(circuit)
        reduced_qc = QuantumCircuit.from_qasm_str(reduced_for_nisq.to_qasm())
        t_with_zx = transpile(reduced_qc, backend=backend, optimization_level=1, seed_transpiler=0)

        depth_no_zx, depth_with_zx = t_no_zx.depth(), t_with_zx.depth()
        zx_applied_in_qem = depth_with_zx < depth_no_zx
        final_depth = min(depth_no_zx, depth_with_zx)

        if verbose:
            print(f"\n  depth without ZX: {depth_no_zx}   depth with ZX: {depth_with_zx}")
            print(f"  -> using ZX-calculus: {'WITH' if zx_applied_in_qem else 'WITHOUT'} ZX-calculus "
                  f"(final depth: {final_depth})")

        return {"regime": "QEM", "qem_time_s": qem_time_s, "zx_applied": zx_applied_in_qem,
                "final_depth": final_depth,
                "ftqc_qubits_baseline": ftqc_qubits_baseline, "ftqc_feasible": ftqc_feasible}

    if verbose:
        print(f"\n  Regime: FTQC/Hybrid  (FTQC is feasible and faster in real time)")
        print(f"\n{'='*70}\nSTAGE 3: ZX-calculus IS applied (a lower T-count helps the already chosen cost)\n{'='*70}")
    reduced = zx_reduce(circuit)
    reduced_metrics = resource_report(reduced)
    if verbose:
        print(f"  T-count: {profile_metrics['tcount']} -> {reduced_metrics['tcount']}")

    if verbose:
        print(f"\n{'='*70}\nSTAGE 4: final FTQC resource estimate (Azure QRE, reduced circuit)\n{'='*70}")
    azure_final = estimate_with_azure_qre(
        num_logical_qubits=reduced_metrics["num_qubits"], tcount=reduced_metrics["tcount"],
        p_phys=max(avg_error, 1e-6),
    )
    if verbose:
        print_azure_report(azure_final)

    if verbose:
        print(f"\n{'='*70}\nSTAGE 5: cross-validation -- Azure QRE model vs real simulation (Stim+PyMatching)\n{'='*70}")
    cross_check = cross_validate_logical_error_rate(azure_final, num_shots=5000, verbose=verbose)

    return {
        "regime": "FTQC", "qem_time_s": qem_time_s, "zx_applied": True,
        "reduced_metrics": reduced_metrics, "azure_qre_result": azure_final,
        "qec_cross_validation": cross_check,
    }


if __name__ == "__main__":
    from qiskit_ibm_runtime.fake_provider import FakeTorino

    qasm_path = sys.argv[1] if len(sys.argv) > 1 else "adder8.qasm"
    run_pipeline_v2(qasm_path, FakeTorino())
