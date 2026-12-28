"""Bugs found by testing qregime 0.3.0 as an outside user."""

import json

import numpy as np
import pytest

import qregime
from qregime import calibration, circuit, cli
from qregime._qasm import load_pyzx
from qregime.simulate import statevector

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
CALIBRATION = {
    "schema": "qregime-calibration/1", "name": "toy", "num_qubits": 3,
    "connectivity": [[0, 1], [1, 2]],
    "single_qubit": {"error": 1e-3}, "two_qubit": {"native": "cz", "error": 1e-2},
    "readout": {"p01": 1e-2, "p10": 1e-2}, "idle": {"memory_error_per_layer": 1e-3}}


def _write(tmp_path, body, name="c.qasm"):
    path = tmp_path / name
    path.write_text(HEADER + body)
    return str(path)


def _fidelity_with_pyzx(path):
    circ = circuit.load(path)
    n = circ.num_qubits
    ours = statevector(circ)
    tensor = load_pyzx(path).to_basic_gates().to_tensor()
    theirs = tensor[(slice(None),) * n + (0,) * n].transpose(range(n)[::-1]).reshape(-1)
    return abs(np.vdot(ours, theirs)) ** 2 / (np.vdot(ours, ours) * np.vdot(theirs, theirs)).real


@pytest.mark.parametrize("angle, plain", [
    ("1e-3", "0.001"), ("1.5E-3", "0.0015"), ("+0.5", "0.5"), ("pi*1e-3", "0.0031415926535897933"),
    ("sin(0.5)", "0.479425538604203"), ("sqrt(2)", "1.4142135623730951")])
def test_angle_spelling_does_not_change_the_answer(tmp_path, angle, plain):
    body = "qreg q[2];\nh q[0];\nrz({0}) q[0];\ncx q[0],q[1];\nrx({0}) q[1];\n"
    got, expected = (qregime.decide_regime(_write(tmp_path, body.format(a)), use_calibration=False)
                     for a in (angle, plain))
    assert got["synthesis"] == expected["synthesis"]
    assert got["profile"] == expected["profile"]
    assert got["regime"] == expected["regime"]


@pytest.mark.parametrize("call, n", [
    ("u0(1) q[0]", 1), ("rccx q[0],q[1],q[2]", 3), ("rc3x q[0],q[1],q[2],q[3]", 4),
    ("c3x q[0],q[1],q[2],q[3]", 4), ("c3sqrtx q[0],q[1],q[2],q[3]", 4),
    ("c4x q[0],q[1],q[2],q[3],q[4]", 5)])
def test_standard_gates_pyzx_does_not_know(tmp_path, call, n):
    prep = "".join(f"ry({0.4 + 0.3 * i}) q[{i}];\n" for i in range(n))
    path = _write(tmp_path, f"qreg q[{n}];\n{prep}{call};\n")
    assert _fidelity_with_pyzx(path) == pytest.approx(1.0, abs=1e-6)
    assert qregime.decide_regime(path)["regime"]
    assert qregime.recommend(path)


def test_unsupported_syntax_inside_a_gate_definition(tmp_path):
    path = _write(tmp_path, "gate g(x) a,b,c { rz(x*1e-1) a; rccx a,b,c; ry(cos(x)) c; }\n"
                            "qreg q[3];\nh q;\ng(0.7) q[0],q[1],q[2];\n")
    assert _fidelity_with_pyzx(path) == pytest.approx(1.0, abs=1e-6)


def test_a_redefined_standard_gate_keeps_the_files_definition(tmp_path):
    path = tmp_path / "c.qasm"      # no include: the file brings its own "x"
    path.write_text("OPENQASM 2.0;\ngate x a { U(0,0,0) a; }\nqreg q[1];\nx q[0];\n"
                    "U(1e-3,0,0) q[0];\n")
    assert _fidelity_with_pyzx(str(path)) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("function", [qregime.profile, qregime.recommend, qregime.decide_regime,
                                      qregime.analyze])
def test_circuit_without_qubits(tmp_path, function):
    with pytest.raises(ValueError, match="declares no qubits"):
        function(_write(tmp_path, ""))


@pytest.mark.parametrize("section, label", [
    ("connectivity", "connectivity"), ("single_qubit", "single-qubit error"),
    ("two_qubit", "two-qubit error"), ("readout", "readout error"), ("idle", "idle error")])
def test_report_names_what_the_calibration_leaves_out(tmp_path, section, label):
    path = _write(tmp_path, "qreg q[2];\nh q[0];\ncx q[0],q[1];\n")
    partial = {k: v for k, v in CALIBRATION.items() if k != section}
    qem = qregime.decide_regime(path, calibration=partial)["qem"]
    assert qem["calibration"]["not_specified"] == [label]
    assert f"does not specify {label}: assumed ideal" in qem["reliability_source"]


def test_complete_calibrations_are_not_flagged(tmp_path):
    path = _write(tmp_path, "qreg q[2];\nh q[0];\ncx q[0],q[1];\n")
    assert "assumed ideal" not in qregime.decide_regime(
        path, calibration=CALIBRATION)["qem"]["reliability_source"]
    assert {n: calibration.load(n).not_specified for n in calibration.available()} == {
        n: [] for n in calibration.available()}


def test_two_qubit_errors_must_cover_every_coupler():
    pairs = {"0,1": {"error": 1e-2}}
    some = calibration.load({**CALIBRATION, "two_qubit": {"pairs": pairs}})
    every = calibration.load({**CALIBRATION, "two_qubit": {"pairs": {**pairs, "1,2": {"error": 1e-2}}}})
    assert some.not_specified == ["two-qubit error"]
    assert every.not_specified == []


def test_broken_calibration_file_is_named(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{")
    with pytest.raises(ValueError, match="broken.json is not valid JSON") as error:
        calibration.load(str(path))
    assert not isinstance(error.value, json.JSONDecodeError)


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"qregime {qregime.__version__}"


@pytest.mark.parametrize("angle", ["0.0000001", "-1e-7", "pi/8388608", "2e-12"])
@pytest.mark.parametrize("gate", ["rz({}) q[0]", "g({}) q[0]", "g(2*{}) q[0]", "p({}) q[1]"])
def test_small_rotations_are_counted(tmp_path, angle, gate):
    body = "gate g(x) a { rz(x/2) a; }\nqreg q[2];\n" + gate.format(angle) + ";\n"
    if angle == "2e-12" and gate.startswith("g({})"):
        body = body.replace("x/2", "x")
    assert qregime.decide_regime(_write(tmp_path, body))["synthesis"]["rotations"] == 1


@pytest.mark.parametrize("angle", ["0", "0.0", "-0.0", "pi-pi", "2*pi", "6.283185307179586",
                                   "cos(pi/2)", "6.123233995736766e-17"])
def test_zero_and_full_turns_are_not_rotations(tmp_path, angle):
    path = _write(tmp_path, f"qreg q[1];\nh q[0];\nrz({angle}) q[0];\n")
    assert qregime.decide_regime(path)["synthesis"]["tcount"] == 0


def test_small_angle_keeps_its_value(tmp_path):
    gate, = load_pyzx(_write(tmp_path, "qreg q[1];\nrz(1e-7) q[0];\n")).gates
    assert float(gate.phase) * np.pi == pytest.approx(1e-7, rel=1e-6)


@pytest.mark.parametrize("change, label", [
    ({"single_qubit": {"error": [1e-3, None, 1e-3]}}, "single-qubit error on 1 of 3 qubits"),
    ({"readout": {"p01": [None, 0.01, 0.01], "p10": [0.01, 0.01, None]}},
     "readout error on 2 of 3 qubits"),
    ({"idle": {"t1": [1e-4, None, 1e-4], "t2": 1e-4}}, "idle error on 1 of 3 qubits")])
def test_null_entries_are_reported(change, label):
    assert calibration.load({**CALIBRATION, **change}).not_specified == [label]
