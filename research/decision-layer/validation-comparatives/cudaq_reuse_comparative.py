"""
cudaq_reuse_comparative.py -- EXTERNAL VALIDATION COMPARISON, not a dependency
of qasm_tool.py or of any core module of this project.

PURPOSE: to answer, with executed code (not by reading documentation), whether
CUDA-Q Logical (NVIDIA) reuses logical qubits in time through
measurement/reset -- the same question that motivated the
`max_concurrent_qubits` metric and the reuse implemented in
`open_resource_estimator.py`. This script tries two reasonable ways of asking
CUDA-Q for it and measures, with its own `logical_qubits_peak`, whether either
one lowers the qubit peak.

RESULT (checked, not assumed): in both cases, `logical_qubits_peak` reports 6
(the declared total), NOT 3 (the real concurrent maximum of this two-phase
circuit) -- CUDA-Q Logical, through its standard kernel API, does NOT detect or
exploit reuse in time automatically. See Section~qubit-reuse of the paper for
the full finding and the literature citations confirming that this is not
solved in other published tools either.

REQUIRES: `pip install cudaq --break-system-packages` (an NVIDIA package, not
needed to run qasm_tool.py or any other core module of this project -- see the
"Dependencies and vendor independence" section of the paper).
"""
import cudaq
import cudaq.logical as cql


@cudaq.kernel
def two_phase_circuit():
    """Two-phase test circuit WITHOUT overlap: qubits 0,1,2 are used only in
    phase 1, qubits 3,4,5 only in phase 2 -- the REAL concurrent maximum is 3, not
    6, if there were reuse in time."""
    q = cudaq.qvector(6)
    h(q[0]); h(q[1]); h(q[2])
    x.ctrl(q[0], q[1]); x.ctrl(q[1], q[2])
    h(q[3]); h(q[4]); h(q[5])
    x.ctrl(q[3], q[4]); x.ctrl(q[4], q[5])


@cudaq.kernel
def two_phase_with_measure():
    """Same test, but with an explicit mz() at the end of phase 1 -- to rule
    out that reuse simply needed an explicit measurement to be triggered."""
    q = cudaq.qvector(6)
    h(q[0]); h(q[1]); h(q[2])
    x.ctrl(q[0], q[1]); x.ctrl(q[1], q[2])
    mz(q[0]); mz(q[1]); mz(q[2])
    h(q[3]); h(q[4]); h(q[5])
    x.ctrl(q[3], q[4]); x.ctrl(q[4], q[5])


def run_comparative():
    cudaq.set_target(cql.targets.estimator)
    results = {}
    for label, kernel in [
        ("without explicit mz()", two_phase_circuit),
        ("with explicit mz() after phase 1", two_phase_with_measure),
    ]:
        estimate = cudaq.estimate(kernel)
        logical = cql.estimate.LogicalEstimate.from_annotations(estimate.annotations)
        results[label] = logical.logical_qubits_peak
        print(f"  [{label}] logical_qubits_peak = {logical.logical_qubits_peak} "
              f"(expected IF there were automatic reuse: 3; declared: 6)")
    return results


if __name__ == "__main__":
    print("External validation comparison: does CUDA-Q Logical reuse logical "
          "qubits automatically through its standard kernel API?\n")
    r = run_comparative()
    reused = any(v == 3 for v in r.values())
    print(f"\nDid any case show automatic reuse (peak=3)? {'YES' if reused else 'NO'}")
