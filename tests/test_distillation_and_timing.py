"""Magic-state distillation error in the budget, and device-specific runtime."""
import pytest

import qregime
from qregime import calibration
from qregime.partial_qec import best_feasible_within_hard_budget
from qregime.resources import DISTILLATION_PROTOCOLS, litinski_15to1_factory_qubits

BELL_T = ('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n'
          'h q[0];\nt q[0];\ncx q[0],q[1];\n')


@pytest.fixture
def qasm(tmp_path):
    path = tmp_path / "bell_t.qasm"
    path.write_text(BELL_T)
    return str(path)


def test_protocols_match_litinski_2019():
    one, two = DISTILLATION_PROTOCOLS
    assert one.qubits(13) == litinski_15to1_factory_qubits(13) == 3718
    assert one.output_error(1e-3) == pytest.approx(35e-9)
    assert two.qubits(13) == 176 * 2 * 13 ** 2
    assert two.output_error(1e-3) == pytest.approx(1500625e-27)


def test_small_t_count_keeps_single_level_distillation():
    r = qregime.estimate_ftqc(16, 3930, 1e-3, noise_model="toy")
    assert r["factoryProtocol"] == "15-to-1"
    assert r["distillation_error_total"] == pytest.approx(3930 * 35e-9)


@pytest.mark.parametrize("tcount,p", [(10**6, 1e-3), (66_313, 3e-3)])
def test_two_levels_when_one_exceeds_the_budget(tcount, p):
    assert tcount * DISTILLATION_PROTOCOLS[0].output_error(p) > 1e-2
    r = qregime.estimate_ftqc(16, tcount, p, noise_model="toy")
    assert r["feasible"] and r["factoryProtocol"] == "225-to-1"
    logical = 16 * tcount * r["achieved_p_logical_per_gate"]
    assert logical + r["distillation_error_total"] <= 1e-2


def test_infeasible_when_two_levels_are_not_enough(monkeypatch):
    monkeypatch.setattr("qregime.resources.DISTILLATION_PROTOCOLS", DISTILLATION_PROTOCOLS[:1])
    r = qregime.estimate_ftqc(16, 10**6, 1e-3, noise_model="toy")
    assert r["feasible"] is False
    assert "distillation" in r["reason"]


def test_partial_qec_reliability_includes_distillation_error():
    # 10^7 T states at 3.5e-8 each: 15-to-1 alone caps reliability near 70%.
    cap = (1 - 35e-9) ** 10**7
    small = best_feasible_within_hard_budget(16, 10**7, 1e-3, 40_000, verbose=False, noise_model="toy")
    large = best_feasible_within_hard_budget(16, 10**7, 1e-3, 10**6, verbose=False, noise_model="toy")
    assert small["factory_protocol"] == "15-to-1" and small["reliability"] <= cap
    assert large["factory_protocol"] == "225-to-1" and large["reliability"] > 0.99


def test_best_within_budget_is_monotone_across_protocol_change():
    rel = [best_feasible_within_hard_budget(16, 10**7, 1e-3, b, verbose=False,
                                            noise_model="toy").get("reliability", 0.0)
           for b in range(5_000, 400_001, 5_000)]
    assert all(a <= b for a, b in zip(rel, rel[1:]))


def test_calibration_gate_time_is_only_reported_in_seconds():
    assert calibration.load("ibm_boston").two_qubit_gate_time_s == pytest.approx(68e-9)
    assert calibration.load("ionq_forte").two_qubit_gate_time_s == pytest.approx(9e-4)
    # Quantinuum durations count layers.
    assert calibration.load("quantinuum_h2_2").two_qubit_gate_time_s is None
    assert calibration.load("quantinuum_helios").two_qubit_gate_time_s is None


def test_decision_runtime_uses_device_gate_time(qasm):
    def ftqc(hardware, **kwargs):
        r = qregime.decide_regime(qasm, hardware=hardware, qem_success_fraction=0.9, **kwargs)
        return r["ftqc"], r["ftqc_noise_band"]["per_model"]["toy"]["runtime_s"]

    unknown, band_unknown = ftqc("trapped_ion_quantinuum_h2")
    assert unknown["cost_qubits"] is not None
    assert unknown["runtime_s"] is None and band_unknown is None
    slow, band_slow = ftqc("trapped_ion_quantinuum_h2", two_qubit_gate_time_s=1e-3)
    fast, _ = ftqc("trapped_ion_quantinuum_h2", two_qubit_gate_time_s=1e-6)
    assert slow["runtime_s"] == pytest.approx(1000 * fast["runtime_s"])
    assert band_slow == pytest.approx(slow["runtime_s"])
    ion, _ = ftqc("trapped_ion_ionq_forte")
    assert ion["two_qubit_gate_time_s"] == pytest.approx(9e-4) and ion["runtime_s"] > 0


@pytest.mark.parametrize("value", [0, -1.0, float("nan"), True])
def test_decision_rejects_invalid_gate_time(qasm, value):
    with pytest.raises(ValueError, match="two_qubit_gate_time_s"):
        qregime.decide_regime(qasm, two_qubit_gate_time_s=value)
