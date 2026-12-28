"""
Chaining the techniques instead of evaluating them separately on the complete
circuit. First it is checked whether real circuit cutting
(qiskit-addon-cutting) is feasible (sampling overhead below a declared
budget); if so, the circuit is partitioned into REAL subcircuits (through
`partition_problem`, not a simulation of the partition) and technique_advisor +
pipeline_v2 are run on EACH subcircuit separately, instead of once on the whole
circuit.

Declared limitation, checked empirically: `partition_problem` does not always
produce more than 1 fragment even if `find_cuts` found several cuts -- it was
tried with Adder8 (structurally a chain, 2 cuts reported) and the automatic
partitioner left it as a single block, but with QAOA/farm (dense graph, 46
cuts) it DID produce 3 real fragments (9, 7 and 1 qubits). This is reported as
is -- a partition the library did not find is not forced, and the
single-fragment case simply reduces to the current behavior (analyzing the
complete circuit), without breaking anything.
"""

import warnings
warnings.filterwarnings("ignore")

from qiskit import QuantumCircuit, qasm2
from qiskit_addon_cutting import find_cuts, OptimizationParameters, DeviceConstraints, partition_problem

from technique_advisor import profile_circuit, recommend_techniques


CUTTING_OVERHEAD_BUDGET = 1e6  # declared budget for the sampling overhead


def check_cutting_feasibility(qc: QuantumCircuit):
    opt = OptimizationParameters(seed=0)
    qps = max(2, qc.num_qubits // 2 + 1)
    constraints = DeviceConstraints(qubits_per_subcircuit=qps)
    try:
        cut_circuit, metadata = find_cuts(qc, opt, constraints)
    except Exception as e:
        return {"feasible": False, "reason": f"find_cuts failed: {e}", "cut_circuit": None}

    overhead = metadata.get("sampling_overhead", float("inf"))
    num_cuts = len(metadata.get("cuts", []))
    feasible = overhead < CUTTING_OVERHEAD_BUDGET
    return {"feasible": feasible, "overhead": overhead, "num_cuts": num_cuts,
            "cut_circuit": cut_circuit,
            "reason": f"overhead={overhead:.2e} {'<' if feasible else '>='} budget {CUTTING_OVERHEAD_BUDGET:.0e}"}


def run_chained_pipeline(qasm_path: str, verbose: bool = True):
    qc = QuantumCircuit.from_qasm_file(qasm_path)
    cut_check = check_cutting_feasibility(qc)

    if verbose:
        print(f"{'='*70}\nStep 1: circuit cutting feasibility\n{'='*70}")
        print(f"  {cut_check['reason']}")

    subcircuits = {0: qc}  # by default: the complete circuit, unpartitioned
    if cut_check["feasible"]:
        try:
            partitioned = partition_problem(circuit=cut_check["cut_circuit"])
            if len(partitioned.subcircuits) > 1:
                subcircuits = dict(partitioned.subcircuits)
                if verbose:
                    print(f"  Real partition obtained: {len(subcircuits)} subcircuits "
                          f"({', '.join(str(sc.num_qubits) + 'q' for sc in subcircuits.values())})")
            elif verbose:
                print("  find_cuts found cuts, but the automatic partitioner "
                      "did not split the circuit into more than 1 block -- it is analyzed whole")
        except Exception as e:
            if verbose:
                print(f"  partition_problem failed ({e}) -- the complete circuit is analyzed")

    results = {}
    for label, frag in subcircuits.items():
        if frag.num_qubits == 0 or len(frag.data) == 0:
            continue
        frag_qasm_path = f"/tmp/_chain_fragment_{label}.qasm"
        try:
            with open(frag_qasm_path, "w") as f:
                f.write(qasm2.dumps(frag))
        except Exception as e:
            if verbose:
                print(f"  fragment {label}: could not be exported to QASM ({e}), skipped")
            continue

        if verbose:
            print(f"\n{'='*70}\nStep 2 -- fragment {label} ({frag.num_qubits} qubits, {len(frag.data)} gates)\n{'='*70}")
        try:
            p, recs = recommend_techniques(frag_qasm_path)
        except Exception as e:
            if verbose:
                print(f"  profile/recommendation failed on this fragment ({e}) -- skipped")
            continue
        results[label] = {"profile": p, "recommendations": recs}
        if verbose:
            for tech, r in recs.items():
                mark = r["recommended"]
                print(f"  [{mark!s:>11s}] {tech}")

    return {"cutting_check": {k: v for k, v in cut_check.items() if k != "cut_circuit"},
            "num_fragments_analyzed": len(results), "fragment_results": results}


if __name__ == "__main__":
    import sys
    qasm_path = sys.argv[1] if len(sys.argv) > 1 else "qaoa_farm.qasm"
    run_chained_pipeline(qasm_path)
