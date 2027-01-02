"""Clifford+T synthesis T-count (qregime.synthesis)."""
import math
import os
import sys
import types
from fractions import Fraction

import pytest

from qregime import api, cli
from qregime._qasm import load_pyzx
from qregime.synthesis import (classify_non_clifford, rotation_t_cost,
                               synthesized_tcount)

HERE = os.path.dirname(os.path.abspath(__file__))


def _write(tmp_path, body, n=2):
    p = tmp_path / "c.qasm"
    p.write_text(f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[{n}];\n{body}')
    return str(p)


def _circuit(path):
    return load_pyzx(path).to_basic_gates()


def test_exact_t_and_rotations_are_told_apart(tmp_path):
    path = _write(tmp_path, "t q[0];\ntdg q[1];\nrz(0.3) q[0];\nrz(pi/8) q[1];\ns q[0];\nh q[1];\n")
    c = classify_non_clifford(_circuit(path))
    assert c["exact_t"] == 2
    assert c["rotations"] == 2


def test_rz_pi_over_4_is_a_t_gate_not_a_rotation(tmp_path):
    path = _write(tmp_path, "rz(pi/4) q[0];\nrz(3*pi/4) q[1];\n")
    c = classify_non_clifford(_circuit(path))
    assert (c["exact_t"], c["rotations"]) == (2, 0)


def test_clifford_only_circuit_has_no_t(tmp_path):
    path = _write(tmp_path, "h q[0];\ncx q[0],q[1];\ns q[1];\nrz(pi/2) q[0];\n")
    s = synthesized_tcount(_circuit(path))
    assert s["tcount"] == 0 and s["rotations"] == 0 and s["epsilon_per_rotation"] is None


def test_rotation_cost_follows_ross_selinger_slope():
    # 3*log2(1/eps) leading term (arXiv:1403.2975)
    slope = rotation_t_cost(1e-10) - rotation_t_cost(1e-9)
    assert slope == pytest.approx(3.037 * math.log2(10), rel=1e-9)
    assert 30 < rotation_t_cost(1e-3) < 35
    with pytest.raises(ValueError):
        rotation_t_cost(0)
    with pytest.raises(ValueError, match="calibrated only"):
        rotation_t_cost(0.1)


@pytest.mark.parametrize("bad", [-1, 0, float("nan"), float("inf")])
def test_invalid_synthesis_error_is_rejected_even_without_rotations(bad):
    with pytest.raises(ValueError, match="finite number"):
        synthesized_tcount(None, synthesis_error=bad,
                           classified={"exact_t": 0, "rotations": 0,
                                       "rotation_phases": []})


def test_gridsynth_restores_mpmath_precision(monkeypatch):
    mpmath = pytest.importorskip("mpmath")
    module = types.ModuleType("pygridsynth.gridsynth")
    module.gridsynth_gates = lambda **_kwargs: "T"
    package = types.ModuleType("pygridsynth")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "pygridsynth", package)
    monkeypatch.setitem(sys.modules, "pygridsynth.gridsynth", module)
    original_dps = mpmath.mp.dps

    from qregime.synthesis import _gridsynth_t
    assert _gridsynth_t(Fraction(1, 3), 1e-8) == 1
    assert mpmath.mp.dps == original_dps


def test_cli_rejects_negative_synthesis_error_but_accepts_zero():
    with pytest.raises(cli.argparse.ArgumentTypeError):
        cli._synthesis_error_arg("-1")
    assert cli._synthesis_error_arg("0") == 0


def test_budget_is_split_across_rotations(tmp_path):
    path = _write(tmp_path, "".join(f"rz({0.1 * (k + 1)}) q[0];\n" for k in range(10)))
    s = synthesized_tcount(_circuit(path), synthesis_error=1e-3)
    assert s["rotations"] == 10
    assert s["epsilon_per_rotation"] == pytest.approx(1e-4)
    assert s["tcount"] == math.ceil(10 * rotation_t_cost(1e-4))
    assert s["pyzx_tcount"] == 10


def test_tiny_budget_is_refused(tmp_path):
    path = _write(tmp_path, "rz(0.3) q[0];\nrz(0.4) q[0];\n")
    with pytest.raises(ValueError, match="raise synthesis_error"):
        synthesized_tcount(_circuit(path), synthesis_error=1e-14)


def test_formula_tracks_gridsynth(tmp_path):
    pytest.importorskip("pygridsynth")
    path = _write(tmp_path, "rz(0.3) q[0];\nrz(1.1) q[1];\nrz(2.5) q[0];\nt q[1];\n")
    c = _circuit(path)
    f = synthesized_tcount(c, 1e-6, "formula")
    g = synthesized_tcount(c, 1e-6, "gridsynth")
    assert f["count_kind"] == "estimated"
    assert g["count_kind"] == "exact"
    assert g["exact_t"] == f["exact_t"] == 1
    assert f["tcount"] == pytest.approx(g["tcount"], rel=0.1)


def test_decide_regime_uses_synthesized_tcount(tmp_path):
    path = _write(tmp_path, "h q[0];\ncx q[0],q[1];\nrz(0.3) q[1];\ncx q[0],q[1];\n")
    new = api.decide_regime(path, use_calibration=False)
    old = api.decide_regime(path, use_calibration=False, synthesis_error=None)
    assert new["synthesis"]["tcount"] > old["synthesis"]["tcount"] == 1
    assert new["profile"]["tcount"] == old["profile"]["tcount"] == 1
    assert new["profile"]["rotation_count"] == 1


def test_decision_reserves_probability_budget_for_synthesis(monkeypatch):
    profile = {"num_qubits": 2, "tcount": 1, "exact_tcount": 0,
               "rotation_count": 1, "two_qubit_count": 1}
    captured = {}
    monkeypatch.setattr(api, "profile_circuit_and_parse", lambda _path: (profile, object()))
    monkeypatch.setattr(api, "synthesized_tcount", lambda *_a, **_kw: {
        "tcount": 20, "rotations": 1, "synthesis_error": 1e-3, "method": "formula"})

    def fake_formal(*_args, **kwargs):
        captured["synthesis_failure_bound"] = kwargs["synthesis_failure_bound"]
        return {
            "chosen_regime": "QEM", "chosen_cost_qubits": 2, "gap_report": None,
            "partial_qec": {"feasible": False},
            "cost_qem_qubits": 2, "reliability_qem_measured": 0.9,
            "qem_meets_target": True, "cost_ftqc_qubits": None,
            "ftqc_feasible_in_budget": False, "ftqc_meets_target": False,
            "ftqc_infeasible_reason": "unavailable",
            "classical_shortcut_advisory": False,
        }

    def fake_band(*_args, **kwargs):
        captured["band_error_budget"] = kwargs["error_budget"]
        return {"per_model": {}, "near_threshold": False}

    monkeypatch.setattr(api, "decide_regime_formal", fake_formal)
    monkeypatch.setattr(api, "estimate_ftqc_band", fake_band)

    report = api._decide_regime(
        "unused.qasm", api.HARDWARE_PROFILES["superconductor_ibm"],
        100, 0.5, 0.9, 10, synthesis_error=1e-3)

    assert captured["synthesis_failure_bound"] == pytest.approx(2e-3)
    assert captured["band_error_budget"] == pytest.approx(8e-3)
    assert report["synthesis"]["outcome_error_bound"] == pytest.approx(2e-3)
    assert report["synthesis"]["ftqc_logical_error_budget"] == pytest.approx(8e-3)


def test_cli_passes_synthesis_bound_to_budget_reliability(capsys, monkeypatch):
    captured = {}
    report = {
        "profile": {"num_qubits": 2, "num_gates": 4, "tcount": 1,
                    "rotation_count": 1},
        "synthesis": {"rotations": 1, "exact_t": 0, "tcount": 20,
                      "count_kind": "estimated", "epsilon_per_rotation": 1e-3,
                      "outcome_error_bound": 0.2},
        "hardware": "test hardware", "p_2q": 0.001,
        "p_2q_depolarizing": 0.00125, "noise_model": "toy",
        "physical_qubit_budget": 100, "reliability_target": 0.9,
        "qem": {"cost_qubits": 2, "reliability": 0.4,
                "reliability_source": "test", "mitigation": {
                    "feasible": False, "simulated": None}},
        "partial_qec": {"feasible": False},
        "ftqc": {"cost_qubits": None, "infeasible_reason": "test"},
        "regime": "GAP", "cost_physical_qubits": None,
        "gap": {"qem_qubit_overrun": 0, "qem_reliability_shortfall": 0.5,
                "ftqc_qubit_overrun": None},
        "ftqc_noise_band": {"per_model": {}, "near_threshold": False},
        "classical_shortcut_advisory": False,
        "warnings": [],
        "robustness": {"robust": True, "agree": 1, "total": 1, "scenarios": {}},
    }
    monkeypatch.setattr(cli.api, "decide_regime", lambda *_a, **_kw: report)
    monkeypatch.setattr(cli.api, "recommend", lambda *_a, **_kw: {})

    def best_within_budget(*_args, **kwargs):
        captured.update(kwargs)
        return {"realizable": True, "code_distance": 3,
                "reliability": 0.7, "confidence_quartile": 3,
                "confidence_label": "moderate"}

    monkeypatch.setattr(cli.api, "best_within_budget", best_within_budget)
    args = types.SimpleNamespace(
        t_supply="distillation",
        qasm="unused.qasm", hardware="test", budget=100, target=0.9,
        zne=False, no_calibration=True, calibration=None, noise_model=None, measured_memory=None,
        synthesis_error=1e-3, synthesis_method="formula", json=False,
        suppression=None, logical_error=None, logical_error_distance=None)

    assert cli._cmd_decide(args) == 0
    assert captured["synthesis_failure_bound"] == pytest.approx(0.2)
    assert "reliability 70.0%" in capsys.readouterr().out
