"""The decision uses the device it is given, and says when it cannot."""
import pytest

import qregime
from qregime import calibration, cli

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'


def _write(tmp_path, body):
    path = tmp_path / "c.qasm"
    path.write_text(HEADER + body)
    return str(path)


def _device(error, n=30, **two_qubit):
    return {"schema": calibration.SCHEMA, "name": "mine", "num_qubits": n,
            "two_qubit": {"native": "cz", "error": error, **two_qubit}}


@pytest.fixture
def wide(tmp_path):
    """25 qubits: too many for the calibrated simulation."""
    return _write(tmp_path, "qreg q[25];\n" + "".join(
        f"h q[{i % 25}];\nt q[{i % 25}];\ncx q[{i % 25}],q[{(i + 1) % 25}];\n" for i in range(400)))


def test_calibration_error_reaches_every_estimate(wide):
    good, bad = (qregime.decide_regime(wide, calibration=_device(e), physical_qubit_budget=10**6)
                 for e in (1e-5, 2e-2))
    assert (good["p_2q"], bad["p_2q"]) == (1e-5, 2e-2)
    assert good["p_2q_source"] == "calibration mine (median)"
    assert good["qem"]["reliability"] == pytest.approx((1 - 1.25e-5) ** 400)
    assert good["ftqc"]["cost_qubits"] is not None and bad["ftqc"]["cost_qubits"] is None
    assert good["regime"] == "QEM" and bad["regime"] == "GAP"


def test_error_free_calibration(wide):
    assert qregime.decide_regime(wide, calibration=_device(0.0))["qem"]["reliability"] == 1.0


def test_the_profiles_own_calibration_keeps_the_profile(wide):
    default = qregime.decide_regime(wide)
    named = qregime.decide_regime(wide, calibration="ibm_torino")
    off = qregime.decide_regime(wide, calibration=_device(1e-5), use_calibration=False)
    assert default["p_2q"] == named["p_2q"] == off["p_2q"] == 0.0032
    assert default["p_2q_source"] == off["p_2q_source"] == "hardware profile"


def test_calibration_without_two_qubit_error_warns(wide):
    device = _device(0.0)
    del device["two_qubit"]
    r = qregime.decide_regime(wide, calibration=device)
    assert r["p_2q"] == 0.0032
    assert any("does not state every two-qubit error" in w for w in r["warnings"])


def test_median_counts_the_couplers_on_the_default():
    line = [[0, 1], [1, 2], [2, 3]]
    device = calibration.load({**_device(1e-3, n=4, pairs={"0,1": {"error": 0.5}}), "connectivity": line})
    assert device.two_qubit_error == 1e-3


def test_noise_model(wide):
    r = qregime.decide_regime(wide, calibration=_device(1e-3), noise_model="toy")
    assert r["noise_model"] == "toy"
    assert not any("noise model" in w for w in r["warnings"])
    assert any("noise model si1000" in w for w in
               qregime.decide_regime(wide, calibration=_device(1e-3))["warnings"])
    with pytest.raises(ValueError, match="noise_model must be one of"):
        qregime.decide_regime(wide, noise_model="nope")
    with pytest.raises(ValueError, match="not both"):
        qregime.decide_regime(wide, noise_model="toy",
                              measured_memory=qregime.MeasuredMemory(2.0, 1e-3, 5))


def test_circuit_wider_than_the_device_warns(tmp_path, capsys):
    path = _write(tmp_path, "qreg q[60];\ncx q[0],q[1];\nt q[0];\n")
    h2 = "trapped_ion_quantinuum_h2"
    r = qregime.decide_regime(path, hardware=h2)
    assert any("60 qubits" in w and "has 56" in w for w in r["warnings"])
    assert cli.main(["decide", path, "--hardware", h2, "--noise-model", "sd6"]) == 0
    assert "Warning: the circuit has 60 qubits" in capsys.readouterr().out


def test_clifford_gates_left_out_of_the_cost_warn(tmp_path, wide):
    ion = {"hardware": "trapped_ion_quantinuum_h2", "physical_qubit_budget": 10**6}
    assert qregime.decide_regime(wide, **ion)["warnings"] == []     # 400 T, 400 CX
    path = _write(tmp_path, "qreg q[25];\n" + "cx q[0],q[1];\ncx q[1],q[2];\n" * 50)
    warnings = qregime.decide_regime(path, **ion)["warnings"]
    assert len(warnings) == 1 and "100 two-qubit gates" in warnings[0]


def test_analyze_without_gates(tmp_path):
    report = qregime.analyze(_write(tmp_path, "qreg q[2];\nbarrier q;\n"))
    assert report["resource_estimate_with_reuse"]["feasible"] in (True, False)
