"""Edge cases that used to crash or give a wrong regime (review 2026-11)."""
import math
import pytest

import qregime
from qregime.regime import decide_regime_formal
from qregime.resources import estimate_open_ftqc, estimate_open_ftqc_with_factories, uncertainty_band
from qregime.tool import HardwareProfile

GHZ = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c[3];
h q[0];
cx q[0],q[1];
cx q[1],q[2];
barrier q;
measure q -> c;
"""


@pytest.fixture
def ghz(tmp_path):
    path = tmp_path / "ghz.qasm"
    path.write_text(GHZ)
    return str(path)


def test_final_measurements_are_accepted(ghz):
    r = qregime.decide_regime(ghz)
    assert r["qasm_path"] == ghz
    assert r["profile"]["num_qubits"] == 3


def test_mid_circuit_measurement_is_never_dropped_silently(tmp_path):
    path = tmp_path / "dyn.qasm"
    path.write_text(GHZ.replace("barrier q;\nmeasure q -> c;",
                                "measure q[0] -> c[0];\nh q[0];"))
    assert qregime.profile(str(path))["dynamic"]["mid_circuit_measurements"] == 1
    with pytest.raises(ValueError, match="mid-circuit"):
        qregime.recommend(str(path))


def test_clifford_only_circuit_does_not_crash(ghz):
    r = qregime.decide_regime(ghz)
    assert r["profile"]["tcount"] == 0
    assert r["regime"] in {"QEM", "FTQC"} or r["regime"].startswith("PARTIAL_QEC")
    est = estimate_open_ftqc_with_factories(3, tcount=0, p_phys=0.001)
    assert est["feasible"] and est["physicalQubitsForFactories"] == 0


@pytest.mark.parametrize("kwargs", [
    {"num_logical_qubits": 0},
    {"num_logical_qubits": -2},
    {"num_logical_qubits": 1.5},
    {"num_logical_qubits": True},
    {"tcount": -1},
    {"tcount": 1.5},
    {"p_phys": -0.1},
    {"p_phys": 1.1},
    {"p_phys": float("nan")},
    {"error_budget": 0},
    {"error_budget": 1},
    {"error_budget": float("inf")},
    {"two_qubit_gate_time_s": 0},
    {"two_qubit_gate_time_s": -1},
    {"rounds_per_tgate": 1.5},
    {"rounds_per_tgate": 0},
])
def test_ftqc_estimator_rejects_invalid_inputs(kwargs):
    inputs = {"num_logical_qubits": 4, "tcount": 20, "p_phys": 0.001}
    inputs.update(kwargs)
    with pytest.raises(ValueError):
        estimate_open_ftqc(**inputs)


@pytest.mark.parametrize("num_factories", [-1, 1.5, True, 0])
def test_ftqc_factory_estimator_rejects_invalid_factory_counts(num_factories):
    with pytest.raises(ValueError, match="num_factories"):
        estimate_open_ftqc_with_factories(4, 20, 0.001, num_factories=num_factories)


def test_ftqc_factory_estimator_allows_zero_factories_without_t_gates():
    result = estimate_open_ftqc_with_factories(4, 0, 0.001, num_factories=1)
    assert result["feasible"] and result["physicalQubitsForFactories"] == 0


def test_above_threshold_hardware_reports_gap_not_keyerror(circuit, monkeypatch):
    monkeypatch.setitem(qregime.HARDWARE_PROFILES, "noisy",
                        HardwareProfile("noisy", 0.01, "all_to_all"))
    r = qregime.decide_regime(circuit("shor_like_sequential"), hardware="noisy",
                              qem_success_fraction=0.0)
    assert r["regime"] == "GAP"
    assert r["ftqc"]["cost_qubits"] is None
    assert r["ftqc"]["infeasible_reason"]


def test_ftqc_not_chosen_when_target_exceeds_design_reliability(circuit):
    r = decide_regime_formal(circuit("shor_like_sequential"), tcount=3930, num_qubits=16,
                             p_phys=1e-4, qem_success_fraction=0.0, error_budget=1e-2,
                             reliability_target=0.999, physical_qubit_budget=10**7,
                             verbose=False)
    assert r["chosen_regime"] != "FTQC"
    assert r["ftqc_meets_target"] is False


def test_uncertainty_band_optimistic_never_costs_more():
    # near the sd6 limit, so the +/- sigma shift changes d (43/43/45)
    band = uncertainty_band(16, 3930, p_phys=0.0036)
    opt, mid, pes = (band[k]["codeDistance"] for k in ("optimistic", "central", "pessimistic"))
    assert opt <= mid <= pes and opt < pes


def test_ftqc_noise_band_brackets_every_model():
    band = qregime.estimate_ftqc_band(16, 3930, 0.001)
    assert set(band["per_model"]) == set(qregime.NOISE_MODELS)
    costs = [m["physical_qubits"] for m in band["per_model"].values()]
    assert band["min_qubits"] == min(costs) and band["max_qubits"] == max(costs)
    assert band["near_threshold"] is False


def test_ftqc_noise_band_near_threshold_is_open_ended():
    band = qregime.estimate_ftqc_band(16, 3930, 0.0045)
    assert band["near_threshold"] is True
    assert "si1000" not in band["feasible_models"]
    assert band["max_qubits"] is None  # unbounded: some model finds FTQC infeasible


def test_synthesis_error_is_reserved_from_qec_budgets(monkeypatch):
    calls = {}
    monkeypatch.setattr("qregime.regime.treewidth_simulability_certificate",
                        lambda *a, **k: {"best_treewidth_upper_bound": 100})

    def fake_ftqc(**kwargs):
        calls["ftqc_error_budget"] = kwargs["error_budget"]
        return {"feasible": False, "reason": "test"}

    def fake_partial(**kwargs):
        calls["partial_target"] = kwargs["reliability_target"]
        return {"feasible": False, "best_attempt": {"reliability": 0.4}}

    monkeypatch.setattr("qregime.regime.estimate_open_ftqc_with_factories", fake_ftqc)
    monkeypatch.setattr("qregime.regime.sweep_partial_qec", fake_partial)
    result = decide_regime_formal(
        "unused.qasm", tcount=10, num_qubits=2, p_phys=1e-3,
        qem_success_fraction=0.0, reliability_target=0.5,
        physical_qubit_budget=100, profile={"final_state_entanglement_fraction": 1.0},
        circuit=object(), synthesis_failure_bound=2e-3)

    assert calls["ftqc_error_budget"] == pytest.approx(8e-3)
    assert calls["partial_target"] == pytest.approx(0.502)
    attempt = result["gap_report"]["best_partial_qec_attempt"]
    assert attempt["logical_reliability"] == pytest.approx(0.4)
    assert attempt["reliability"] == pytest.approx(0.398)


def test_factory_throughput_is_included_in_runtime():
    one = estimate_open_ftqc_with_factories(
        2, 12, 0.001, num_factories=1, noise_model="toy")
    many = estimate_open_ftqc_with_factories(
        2, 12, 0.001, num_factories=12, noise_model="toy")

    # one factory: a state every 11 cycles / acceptance, slower than the data
    # block; twelve: the data block sets the pace after the first state
    produce, consume = 11 / 0.999 ** 15, {"compact": 9, "intermediate": 5, "fast": 1}
    for r, factories in ((one, 1), (many, 12)):
        use = consume[r["dataBlock"]]
        cycles = produce + 11 * max(use, produce / factories) + use
        assert r["total_qec_rounds"] == math.ceil(cycles * r["codeDistance"])
    assert one["runtime_s"] > many["runtime_s"]


def test_runtime_uses_explicit_physical_gate_duration():
    fast = qregime.estimate_ftqc(
        2, 12, 0.001, noise_model="toy", two_qubit_gate_time_s=50e-9)
    slow = qregime.estimate_ftqc(
        2, 12, 0.001, noise_model="toy", two_qubit_gate_time_s=100e-9)
    assert slow["runtime_s"] == pytest.approx(2 * fast["runtime_s"])
