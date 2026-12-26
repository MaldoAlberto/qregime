"""
End-to-end case study, v2 -- with consistent cost units.

For a circuit and a specific REAL BACKEND (with its real calibration map, not a
generic proxy), it answers in ONE comparable unit (expected time, in seconds,
until a reliable answer is obtained):

  1. What is the real two-qubit error rate this circuit would experience on
     this specific backend?
  2. QEM: expected time = (real time of one shot, computed from the backend's
     real gate durations) x (repetitions needed, ~1/fidelity²).
  3. FTQC: expected time = the actual runtime the Azure Quantum Resource
     Estimator (qdk.estimator, runs locally) reports for running the complete
     circuit under fault tolerance.
  4. Compare both numbers, in the same unit, plus the hard constraint of
     whether the qubit budget is enough for FTQC.

This replaces the earlier attempt (case_study.py v1), where mixing a real cost
(QEM, through 1/fidelity) with illustrative proxies (FTQC/Hybrid) gave an
invalid comparison -- QEM always "won", not because it was better but because
it was on another scale. Now both sides of the comparison are real numbers, in
the same physical unit.

A unit caveat that DOES remain (honesty, not hiding it): the error rate per
two-qubit gate reported by the backend is NOT exactly the same physical
quantity as the "p_phys per QEC cycle" used by Azure QRE -- they are quantities
of the same order of magnitude and are used this way as standard practice in
resource estimators, but they are not identical by definition. The
"1/fidelity²" model for QEM is a declared polynomial approximation, not a
reproduction of any specific protocol (ZNE/PEC can scale worse in some
regimes).
"""

from qiskit import QuantumCircuit, transpile

from qasm_hypergraph import load_qasm_circuit, resource_report
from zx_reduction import zx_reduce
from pipeline_v2 import estimate_with_azure_qre


def real_two_qubit_error_rate(transpiled_circuit: QuantumCircuit, backend) -> tuple:
    """
    Goes through the REAL two-qubit gates of the circuit already transpiled to
    THIS backend, and computes:
      - the average error rate of those specific gates
      - the first-order expected fidelity: product of (1 - error) of each two-qubit
        gate used (standard approximation; it ignores one-qubit, readout and
        time-decoherence errors, which a production estimator would also include)
      - the total execution time of ONE shot of the circuit (sum of the real
        durations of each two-qubit gate, from the backend's calibration map) --
        this is what allows the cost of QEM to be compared with that of FTQC in the
        SAME unit (time), instead of mixing a real cost with illustrative proxies
        without a common unit, which is what broke the comparison in the earlier
        attempt.
    """
    target = backend.target
    two_qubit_ops = [op for op in target.operation_names
                      if target.operation_from_name(op).num_qubits == 2]

    errors = []
    fidelity = 1.0
    total_time_s = 0.0
    for instruction in transpiled_circuit.data:
        op_name = instruction.operation.name
        if op_name in two_qubit_ops:
            qubits = tuple(transpiled_circuit.find_bit(q).index for q in instruction.qubits)
            props = target[op_name].get(qubits)
            if props is not None and props.error is not None:
                errors.append(props.error)
                fidelity *= (1 - props.error)
                if props.duration is not None:
                    total_time_s += props.duration

    avg_error = sum(errors) / len(errors) if errors else 0.0
    return avg_error, fidelity, len(errors), total_time_s


def qem_expected_time_to_reliable_answer(shot_time_s: float, expected_fidelity: float) -> float:
    """
    QEM cost in the SAME unit as the runtime Azure QRE reports for FTQC: expected
    time (seconds) until a reliable answer is obtained.

    shots_needed ~ 1 / fidelity^2 -- standard approximation: the signal-to-noise
    ratio of an expectation-value estimate scales with the fidelity, and the
    standard error of N repetitions scales as 1/sqrt(N), so for the signal to
    exceed the noise floor imposed by an imperfect fidelity about 1/fidelity^2
    repetitions are needed. This is a polynomial approximation -- the real overhead
    of specific QEM protocols (ZNE, PEC) can scale worse (exponentially in some
    regimes); it is declared as such, not hidden.
    """
    if expected_fidelity <= 0:
        return float("inf")
    shots_needed = 1.0 / (expected_fidelity ** 2)
    return shot_time_s * shots_needed





def run_case_study(qasm_path: str, backend, budget_multiplier: int = 50, verbose: bool = True):
    circuit = load_qasm_circuit(qasm_path)  # pyzx, for T-count/depth metrics
    qiskit_circuit = QuantumCircuit.from_qasm_file(qasm_path)

    normalized = circuit.to_basic_gates()
    metrics = resource_report(normalized)

    # transpile to the real backend to know the EXACT two-qubit gates this
    # circuit would use on this specific hardware
    transpiled = transpile(qiskit_circuit, backend=backend, optimization_level=1, seed_transpiler=0)
    avg_error, expected_fidelity, num_2q_gates, shot_time_s = real_two_qubit_error_rate(transpiled, backend)
    qem_time_s = qem_expected_time_to_reliable_answer(shot_time_s, expected_fidelity)

    if verbose:
        print(f"{'='*70}\nCase study: {qasm_path}  on  {backend.name}\n{'='*70}")
        print(f"\nReal hardware calibration:")
        print(f"  two-qubit gates after transpiling: {num_2q_gates}")
        print(f"  average error rate (2q, real, of THIS circuit on THIS backend): {avg_error:.4%}")
        print(f"  first-order expected fidelity (2q noise only): {expected_fidelity:.4%}")
        print(f"  time of one shot (2q gates only, real): {shot_time_s*1e9:.1f} ns")
        print(f"  expected QEM time until a reliable answer: {qem_time_s:.3e} s")

    # the qubit budget available for QEC is the size of the backend itself
    # multiplied (assuming that a future FTQC device of the same family would
    # have more physical qubits available)
    physical_budget = backend.num_qubits * budget_multiplier

    # --- comparison in ONE real unit: expected time (seconds) until a
    # reliable answer is obtained. QEM: shot_time * 1/fidelity^2 (computed
    # above). FTQC: the actual runtime Azure QRE reports for running the
    # COMPLETE circuit under fault tolerance, with the advantage of an almost
    # zero failure probability (unlike QEM, which only reduces the bias, it
    # does not remove it).
    reduced = zx_reduce(circuit)
    reduced_metrics = resource_report(reduced)
    azure_result = estimate_with_azure_qre(
        num_logical_qubits=reduced_metrics["num_qubits"],
        tcount=reduced_metrics["tcount"],
        p_phys=max(avg_error, 1e-6),  # REAL error rate of this backend
    )
    ftqc_qubits = azure_result["physicalCounts"]["physicalQubits"]
    ftqc_time_s = azure_result["physicalCounts"]["runtime"] / 1e9  # ns -> s
    ftqc_feasible = ftqc_qubits <= physical_budget

    if verbose:
        print(f"\nQubit budget considered: {physical_budget} "
              f"({backend.num_qubits} backend qubits x {budget_multiplier})")
        print(f"\n{'='*70}\nComparison in the SAME unit: expected time until a reliable answer\n{'='*70}")
        print(f"  QEM  : {qem_time_s:.3e} s  (real shot of {shot_time_s*1e9:.0f} ns x "
              f"1/fidelity² = {1/max(expected_fidelity,1e-9)**2:.2e} repetitions)")
        print(f"  FTQC : {ftqc_time_s:.3e} s  (actual Azure QRE runtime, "
              f"requires {ftqc_qubits:,} physical qubits -- "
              f"{'FEASIBLE' if ftqc_feasible else 'NOT FEASIBLE'} with the budget considered)")

        if not ftqc_feasible:
            recommendation = "QEM"
            reason = f"FTQC needs {ftqc_qubits:,} qubits, only {physical_budget:,} available -- a hard constraint."
        elif qem_time_s < ftqc_time_s:
            recommendation = "QEM"
            reason = f"QEM is {ftqc_time_s/qem_time_s:.1f}x faster in expected time, and FTQC is feasible in qubits."
        else:
            recommendation = "FTQC"
            reason = f"FTQC is {qem_time_s/ftqc_time_s:.1f}x faster in expected time until a reliable answer."
        print(f"\n  Recommendation (consistent units): {recommendation}")
        print(f"  Reason: {reason}")

    result = {
        "qasm_path": qasm_path, "backend": backend.name,
        "avg_2q_error": avg_error, "expected_fidelity": expected_fidelity,
        "num_2q_gates": num_2q_gates, "qem_time_s": qem_time_s,
        "ftqc_time_s": ftqc_time_s, "ftqc_qubits": ftqc_qubits,
        "ftqc_feasible": ftqc_feasible,
    }
    return result


if __name__ == "__main__":
    import sys
    from qiskit_ibm_runtime.fake_provider import FakeTorino, FakeSherbrooke

    qasm_files = sys.argv[1:] if len(sys.argv) > 1 else ["qft6.qasm", "adder8.qasm", "qaoa_farm.qasm"]
    backends = [FakeTorino(), FakeSherbrooke()]

    for qasm_path in qasm_files:
        for backend in backends:
            run_case_study(qasm_path, backend)
            print()
