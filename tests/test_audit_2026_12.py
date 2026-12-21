"""Regression tests for the December 2026 audit: each one failed before its fix."""
import itertools
import math

import pytest

import qregime
from qregime import calibration, circuit as C, cli, simulate
from qregime.factories import distilled_error, factory, levels_needed
from qregime.partial_qec import sweep_partial_qec
from qregime.resources import (NOISE_MODELS, _load_fit, estimate_open_ftqc_with_factories,
                               predicted_logical_error_rate)

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'


# --- the cheapest regime wins -------------------------------------------------

@pytest.mark.parametrize("target", [0.5, 0.9])
def test_partial_qec_is_considered_even_when_ftqc_fits(circuit, target):
    r = qregime.decide_regime(circuit("qft10"), hardware="trapped_ion_quantinuum_h2",
                              physical_qubit_budget=20_000, reliability_target=target,
                              qem_success_fraction=0.1)
    assert r["ftqc"]["fits_budget"]
    assert r["regime"].startswith("PARTIAL_QEC")
    assert r["cost_physical_qubits"] < r["ftqc"]["cost_qubits"]
    assert r["partial_qec"]["reliability"] >= target
    assert r["gap"] is None


def test_chosen_regime_is_never_beaten_by_a_feasible_one(circuit):
    path = circuit("qft10")
    for hw, budget, target, qem in itertools.product(
            ("trapped_ion_quantinuum_h2", "trapped_ion_ionq_oxford", "superconductor_ibm_heron"),
            (5, 1_121, 5_000, 10 ** 6), (0.5, 0.99), (0.1, 0.995)):
        r = qregime.decide_regime(path, hardware=hw, physical_qubit_budget=budget,
                                  reliability_target=target, qem_success_fraction=qem)
        costs = [r["qem"]["cost_qubits"]] if r["qem"]["meets_target"] else []
        if r["ftqc"]["fits_budget"] and r["ftqc"]["meets_target"]:
            costs.append(r["ftqc"]["cost_qubits"])
        if r["partial_qec"]["feasible"]:
            costs.append(r["partial_qec"]["cost_qubits"])
        costs = [c for c in costs if c <= budget]
        assert r["cost_physical_qubits"] == (min(costs) if costs else None)


# --- every multi-qubit gate is noisy --------------------------------------------

@pytest.mark.parametrize("gate,cx_each", [
    ("swap q[0],q[1];", 3), ("cy q[0],q[1];", 1), ("crz(0.3) q[0],q[1];", 2),
    ("cu1(0.3) q[0],q[1];", 2), ("ccx q[0],q[1],q[2];", 6), ("mine q[0],q[1];", 1)])
def test_no_multi_qubit_gate_is_noiseless(gate, cx_each):
    circ = C.parse(HEADER + "gate mine a,b { h b; cx a,b; h b; }\nqreg q[3];\nx q[0];\nx q[1];\n"
                   + (gate + "\n") * 10)
    assert sum(op[0] == "mark" for op in simulate._noisy_ops(circ)) == 10 * cx_each
    support = abs(simulate.statevector(circ)) ** 2 > 1e-9
    exact = simulate.depolarizing_success(circ, support, 0.02)
    sampled, _ = simulate.depolarizing_trajectories(circ, support, 0.02, shots=1500)
    assert exact < 0.97
    assert sampled == pytest.approx(exact, abs=0.05)


# --- magic states -----------------------------------------------------------------

def test_levels_follow_the_error_allowed_per_state():
    assert distilled_error(1e-3, 1) == pytest.approx(3.5e-8)
    assert levels_needed(1e-3, 1e-7) == 1
    assert levels_needed(1e-3, 1e-8) == 2
    assert levels_needed(0.2, 1e-8) is None        # distillation diverges


def test_ftqc_total_error_stays_within_budget():
    for n, t, p, model in itertools.product((1, 16, 200), (1, 10 ** 3, 10 ** 6, 10 ** 10),
                                            (1e-4, 1e-3, 2e-3), NOISE_MODELS):
        r = estimate_open_ftqc_with_factories(n, t, p, 1e-2, noise_model=model)
        if r["feasible"]:
            total = n * t * r["achieved_p_logical_per_gate"] + r["magicStateErrorTotal"]
            assert total <= 1e-2 * (1 + 1e-9)


def test_large_t_counts_need_and_pay_for_a_second_level():
    small = estimate_open_ftqc_with_factories(16, 10 ** 4, 1e-3, noise_model="toy")
    large = estimate_open_ftqc_with_factories(16, 10 ** 7, 1e-3, noise_model="toy")
    assert (small["distillationLevels"], large["distillationLevels"]) == (1, 2)
    d = large["codeDistance"]
    assert large["physicalQubitsForFactories"] > 22 * d * d


def test_lower_levels_run_at_smaller_distances():
    fit = _load_fit("toy")
    f = factory(25, 1e-3, 2, lambda d: predicted_logical_error_rate(d, 1e-3, fit))
    assert f["distances"][0] < f["distances"][1] == 25
    assert f["units"][1] == math.ceil(15 * f["distances"][0] / 25)


def test_partial_qec_reliability_includes_magic_states():
    r = sweep_partial_qec(16, 10 ** 8, 1e-3, 0.5, 10 ** 8, verbose=False, noise_model="toy")
    assert r["feasible"] and r["distillation_levels"] == 2


# --- depth, runtime, inputs, CLI ------------------------------------------------------

def test_deep_circuit_switches_to_trajectories(monkeypatch):
    circ = C.parse(HEADER + "qreg q[3];\nx q[0];\n" + "cx q[0],q[1];\ncx q[1],q[2];\n" * 10)
    exact = calibration.success_fraction(circ, "quantinuum_h2_2")
    monkeypatch.setattr(calibration, "MAX_DENSITY_WORK", 1)
    sampled = calibration.success_fraction(circ, "quantinuum_h2_2")
    assert exact["engine"] == "exact density matrix" and "trajectories" in sampled["engine"]
    assert sampled["success_fraction"] == pytest.approx(exact["success_fraction"], abs=0.05)


def test_runtime_is_not_invented_for_unknown_gate_times(circuit):
    h2 = qregime.analyze(circuit("qft10"), "trapped_ion_quantinuum_h2")
    forte = qregime.analyze(circuit("qft10"), "trapped_ion_ionq_oxford")
    ibm = qregime.analyze(circuit("qft10"), "superconductor_ibm_heron")
    assert h2["resource_estimate_declared_qubits"]["runtime_s"] is None
    assert forte["resource_estimate_declared_qubits"]["runtime_s"] is None
    assert ibm["resource_estimate_declared_qubits"]["runtime_s"] > 0


@pytest.mark.parametrize("args", [(0, 10, 1e-3), (-5, 10, 1e-3), (5, -1, 1e-3),
                                  (5, float("nan"), 1e-3), (5, 10, 0.0), (5, 10, -1e-3),
                                  (5, 10, 1e-3, 0), (5, 10, 1e-3, 2.0)])
def test_estimate_rejects_impossible_inputs(args):
    with pytest.raises(ValueError):
        qregime.estimate_ftqc(*args)


@pytest.mark.parametrize("extra", [["nope.qasm"], ["CIRCUIT", "--target", "2"],
                                   ["CIRCUIT", "--budget", "-5"]])
def test_cli_reports_errors_without_a_traceback(circuit, capsys, extra):
    argv = ["decide"] + [circuit("vqe_ansatz") if a == "CIRCUIT" else a for a in extra]
    assert cli.main(argv) == 2
    assert "qregime: error:" in capsys.readouterr().err
