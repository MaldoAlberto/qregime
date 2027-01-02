"""Clifford sampling against the exact simulation, the error budget and the
values that research/hardware_validation/bias_analysis.py stored."""
import importlib.util
import json
import os

import pytest

from qregime import calibration, circuit

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "hardware_validation", "study.py")
_SPEC = importlib.util.spec_from_file_location("clifford_study", _PATH)
study = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(study)

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "hardware_validation", "runs")


def ghz(n):
    return circuit.parse(HEADER + f"qreg q[{n}];\nh q[0];\n"
                         + "".join(f"cx q[{i}],q[{i + 1}];\n" for i in range(n - 1)))


def bernstein_vazirani(n):
    h = "".join(f"h q[{i}];\n" for i in range(n))
    return circuit.parse(HEADER + f"qreg q[{n}];\nx q[{n - 1}];\n" + h
                         + "".join(f"cx q[{i}],q[{n - 1}];\n" for i in range(0, n - 1, 2)) + h)


@pytest.mark.parametrize("device", ["ibm_boston", "quantinuum_h2_2"])
@pytest.mark.parametrize("circ", [ghz(8), bernstein_vazirani(8)], ids=["ghz", "bv"])
def test_agrees_with_the_exact_simulation(device, circ):
    exact = calibration.success_fraction(circ, device)
    sampled = calibration.clifford_success(circ, device)
    assert sampled["output_support_fraction"] == pytest.approx(exact["output_support_fraction"])
    assert sampled["success_fraction"] == pytest.approx(exact["success_fraction"], abs=0.02)
    assert sampled["success_fraction"] > calibration.error_budget(circ, device)["success_fraction"]


@pytest.mark.parametrize("run", ["ibm_kingston-20261231T1537", "ibm_fez-20261231T1548"])
@pytest.mark.parametrize("name", ["ghz_24", "ghz_60", "bv_24", "shift_24", "shift_60"])
def test_reproduces_the_bias_analysis(run, name):
    def read(name):
        with open(os.path.join(RUNS, run, name), encoding="utf-8") as f:
            return json.load(f)
    stored, cal = read("bias_analysis.json")["circuits"][name], read("calibration.json")
    n, (ops, _) = study.LARGE[name]
    circ = circuit.parse(study.source(n, ops))
    for late, key in ((False, "sampled"), (True, "sampled_late")):
        value = calibration.clifford_success(circ, cal, late=late)["success_fraction"]
        assert value == pytest.approx(stored[key], abs=0.025)


def test_phase_errors_before_measurement_are_harmless():
    cal = {"schema": calibration.SCHEMA, "name": "dephasing", "num_qubits": 2, "connectivity": "all_to_all",
           "single_qubit": {"error": 0.0, "duration": 0.0}, "readout": {"p01": 0.0, "p10": 0.0},
           "two_qubit": {"native": "cx", "error": 0.0, "duration": 1.0}, "idle": {"t2": 1.0}}
    circ = circuit.parse(HEADER + "qreg q[2];\nh q[0];\ncx q[0],q[1];\n")
    assert calibration.clifford_success(circ, cal)["success_fraction"] == 1.0
    assert calibration.error_budget(circ, cal)["success_fraction"] < 0.7


@pytest.mark.parametrize("body, reason", [("h q[0];\nt q[0];\nh q[0];\ncx q[0],q[1];\n", "not Clifford"),
                                          ("h q[0];\nh q[1];\n", "uniform")])
def test_unavailable(body, reason):
    r = calibration.clifford_success(circuit.parse(HEADER + "qreg q[2];\n" + body), "ibm_boston")
    assert not r["available"] and reason in r["reason"]


@pytest.mark.parametrize("body, misread", [("x q[0];\ncx q[0],q[1];\n", 0.7 * 0.7),      # always 11
                                           ("x q[0];\nx q[0];\ncx q[0],q[1];\n", 1.0),   # always 00
                                           ("h q[0];\ns q[0];\ns q[0];\nh q[0];\n", 0.7)])  # always 01
def test_readout_depends_on_the_ideal_bit(body, misread):
    cal = {"schema": calibration.SCHEMA, "name": "readout", "num_qubits": 2, "connectivity": "all_to_all",
           "single_qubit": {"error": 0.0, "duration": 0.0}, "readout": {"p01": 0.0, "p10": 0.3},
           "two_qubit": {"native": "cx", "error": 0.0, "duration": 0.0}}
    r = calibration.clifford_success(circuit.parse(HEADER + "qreg q[2];\n" + body), cal)
    assert r["output_support_probability"] == pytest.approx(misread, abs=0.015)
