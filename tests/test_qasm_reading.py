"""Valid files that 0.3.1 rejected, and hostile ones that crashed it."""

import json
import os
import subprocess
import sys

import pytest

import qregime
from qregime import calibration, circuit
from qregime._qasm import load_pyzx

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
BELL = "h q[0];\ncx q[0],q[1];\n"


def _write(tmp_path, text, name="c.qasm", encoding="utf-8"):
    path = tmp_path / name
    path.write_text(text, encoding=encoding)
    return str(path)


@pytest.mark.parametrize("body", ["reset q;\n" + BELL, BELL + "reset q;\n"])
def test_idle_resets_without_measurement(tmp_path, body):
    plain = _write(tmp_path, HEADER + "qreg q[2];\n" + BELL, "plain.qasm")
    path = _write(tmp_path, HEADER + "qreg q[2];\n" + body)
    assert qregime.profile(path)["tcount"] == qregime.profile(plain)["tcount"]
    assert qregime.recommend(path)
    got, expected = qregime.decide_regime(path), qregime.decide_regime(plain)
    assert got["regime"] == expected["regime"]
    assert got["qem"]["reliability"] == pytest.approx(expected["qem"]["reliability"])


def test_only_a_reset(tmp_path):
    assert qregime.profile(_write(tmp_path, HEADER + "qreg q[1];\nreset q[0];\n"))["num_qubits"] == 1


@pytest.mark.parametrize("expression", [
    "(" * 3000 + "1" + ")" * 3000, "-" * 3000 + "1", "2" + "^1" * 3000,
    "sin(" * 3000 + "1" + ")" * 3000, "1" + "+1" * 3000, "1" + "*1" * 3000])
@pytest.mark.parametrize("body", ["qreg q[1];\nrz({}) q[0];\n",
                                  "gate g a {{ rz({}) a; }}\nqreg q[1];\ng q[0];\n"])
def test_huge_expressions_give_a_clear_error(tmp_path, expression, body):
    with pytest.raises(ValueError, match="parameter expression"):
        qregime.profile(_write(tmp_path, HEADER + body.format(expression)))


@pytest.mark.parametrize("expression", [
    "(" * 31 + "0.5" + ")" * 31, "0" + "+0.002" * 249])
def test_expressions_at_the_limit_are_accepted(tmp_path, expression):
    path = _write(tmp_path, HEADER + f"qreg q[1];\nrz({expression}) q[0];\n")
    value = circuit.load(path).instructions[0].params[0]
    assert value == pytest.approx(0.5, abs=3e-3)
    assert qregime.profile(path)["num_qubits"] == 1


def test_byte_order_mark(tmp_path):
    _write(tmp_path, "gate mygate a { h a; }\n", "lib.inc", "utf-8-sig")
    path = _write(tmp_path, HEADER + 'include "lib.inc";\nqreg q[2];\nmygate q[1];\n' + BELL,
                  encoding="utf-8-sig")
    assert qregime.profile(path)["num_qubits"] == 2
    assert qregime.decide_regime(path)["regime"]


def test_utf8_comment_in_an_ascii_locale(tmp_path):
    path = _write(tmp_path, HEADER + "qreg q[2];\n// año\n" + BELL)
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    run = subprocess.run([sys.executable, "-c", "import sys, qregime; qregime.profile(sys.argv[1])", path],
                         env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("read", [circuit.load, load_pyzx, qregime.profile])
def test_other_encodings_give_an_error_with_the_file_name(tmp_path, read):
    path = _write(tmp_path, HEADER + "qreg q[2];\n// año\n" + BELL, encoding="latin-1")
    with pytest.raises(ValueError, match="c.qasm is not UTF-8 text"):
        read(path)


def test_include_in_another_encoding(tmp_path):
    _write(tmp_path, "// año\ngate mygate a { h a; }\n", "lib.inc", "latin-1")
    path = _write(tmp_path, HEADER + 'include "lib.inc";\nqreg q[1];\nmygate q[0];\n')
    with pytest.raises(ValueError, match="lib.inc is not UTF-8 text"):
        qregime.profile(path)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_calibration_in_an_ascii_locale(tmp_path, encoding):
    bundled = os.path.join(calibration._DIR, sorted(os.listdir(calibration._DIR))[0])
    with open(bundled, encoding="utf-8") as f:
        data = json.load(f)
    data["name"] = "año"
    path = _write(tmp_path, json.dumps(data, ensure_ascii=False), "cal.json", encoding)
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    run = subprocess.run([sys.executable, "-c",
                          "import sys; from qregime import calibration; calibration.load(sys.argv[1])", path],
                         env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
