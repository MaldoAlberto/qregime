"""Partial QEC always competes, and no multi-qubit gate is noiseless."""
from pathlib import Path

import pytest

import qregime
from qregime import circuit as C, simulate

QFT10 = str(Path(__file__).parents[1] / "examples/circuits/qft10.qasm")
HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'


@pytest.mark.parametrize("target", [0.5, 0.9])
def test_partial_qec_wins_when_cheaper_than_a_feasible_ftqc(target):
    r = qregime.decide_regime(QFT10, hardware="trapped_ion_quantinuum_h2",
                              physical_qubit_budget=100_000, reliability_target=target,
                              qem_success_fraction=0.1)
    assert r["ftqc"]["fits_budget"] and r["ftqc"]["meets_target"]
    assert r["regime"] == f"PARTIAL_QEC (d={r['partial_qec']['code_distance']})"
    assert r["cost_physical_qubits"] == r["partial_qec"]["cost_qubits"] < r["ftqc"]["cost_qubits"]
    assert r["partial_qec"]["reliability"] >= target
    assert r["gap"] is None


@pytest.mark.parametrize("hardware", ["trapped_ion_quantinuum_h2", "trapped_ion_ionq_oxford",
                                      "superconductor_ibm_heron"])
@pytest.mark.parametrize("target,qem", [(0.5, 0.1), (0.98, 0.1), (0.98, 0.995)])
def test_choice_is_the_cheapest_feasible_regime(hardware, target, qem):
    for budget in (1_121, 5_000, 10 ** 6):
        r = qregime.decide_regime(QFT10, hardware=hardware, physical_qubit_budget=budget,
                                  reliability_target=target, qem_success_fraction=qem)
        costs = [r["qem"]["cost_qubits"]] if r["qem"]["meets_target"] else []
        if r["ftqc"]["fits_budget"] and r["ftqc"]["meets_target"]:
            costs.append(r["ftqc"]["cost_qubits"])
        if r["partial_qec"]["feasible"]:
            costs.append(r["partial_qec"]["cost_qubits"])
        assert r["cost_physical_qubits"] == (min(costs) if costs else None)
        assert (r["regime"] == "GAP") == (not costs)


@pytest.mark.parametrize("gate,events", [
    ("cx q[0],q[1];", 1), ("cp(0.3) q[0],q[1];", 1), ("swap q[0],q[1];", 3),
    ("cy q[0],q[1];", 1), ("crz(0.3) q[0],q[1];", 2), ("cu1(0.3) q[0],q[1];", 2),
    ("ccx q[0],q[1],q[2];", 6), ("mine q[0],q[1];", 1)])
def test_every_multi_qubit_gate_is_noisy(gate, events):
    circ = C.parse(HEADER + "gate mine a,b { h b; cx a,b; h b; }\nqreg q[3];\nx q[0];\nx q[1];\n"
                   + (gate + "\n") * 10)
    assert sum(op[0] == "mark" for op in simulate._noisy_ops(circ)) == 10 * events
    support = abs(simulate.statevector(circ)) ** 2 > 1e-9
    exact = simulate.depolarizing_success(circ, support, 0.02)
    sampled, _ = simulate.depolarizing_trajectories(circ, support, 0.02, shots=1500)
    assert exact < 0.97
    assert sampled == pytest.approx(exact, abs=0.05)
