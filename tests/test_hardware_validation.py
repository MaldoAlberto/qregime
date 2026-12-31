"""The hardware study: what is sent is what was predicted, and only once registered."""
import importlib.util
import json
import os
import re

import numpy as np
import pytest

from qregime import calibration, circuit
from qregime.simulate import distribution_quality, statevector

PATH = os.path.join(os.path.dirname(__file__), "..", "research", "hardware_validation", "study.py")
if not os.path.exists(PATH):
    pytest.skip("research is not in this distribution", allow_module_level=True)
spec = importlib.util.spec_from_file_location("hardware_study", PATH)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def run_openqasm3(text, physical):
    """Outcome probabilities of the exported program, bit i = c[i]."""
    n, slot = len(physical), {q: i for i, q in enumerate(physical)}
    ops, bits = [], {}
    for line in text.splitlines():
        qubits = [slot[int(q)] for q in re.findall(r"\$(\d+)", line)]
        if line.startswith("rz"):
            ops.append(f"rz({re.search(r'[(](.*)[)]', line)[1]}) q[{qubits[0]}];")
        elif line.startswith("sx"):
            ops.append(f"rx(pi/2) q[{qubits[0]}];")
        elif line.startswith("cz"):
            ops.append(f"cz q[{qubits[0]}],q[{qubits[1]}];")
        elif "measure" in line:
            bits[int(re.match(r"c\[(\d+)]", line)[1])] = qubits[0]
    state = np.abs(statevector(circuit.parse(study.HEADER + f"qreg q[{n}];\n" + "\n".join(ops)))) ** 2
    out = np.zeros(2 ** len(bits))
    for k, p in enumerate(state):
        out[sum((k >> s & 1) << i for i, s in bits.items())] += p
    return out


@pytest.mark.parametrize("name", ["bv_10", "qpe_4", "qpe_6", "grover_3", "adder_2", "ising_echo_8x4"])
def test_the_program_sent_has_the_ideal_output(name):
    n, (ops, known) = study.SMALL[name]
    compiled = calibration.compile_to_device(circuit.parse(study.source(n, ops)),
                                             calibration.load("ibm_boston"))
    p = run_openqasm3(study.to_openqasm3(compiled), compiled["physical"])
    for outcome, value in study.ideal_output(n, ops, known).items():
        assert p[outcome] == pytest.approx(value, abs=1e-6)


@pytest.mark.parametrize("group", [study.SMALL])
def test_known_outputs_are_right(group):
    for n, (ops, known) in group.values():
        if known is not None:
            computed = study.ideal_output(n, ops, None)
            assert computed == pytest.approx({k: v for k, v in sorted(known.items())}, abs=1e-6)


def test_as_many_pulses_as_the_noise_model_counts():
    cal, rng = calibration.load("ibm_boston"), np.random.default_rng(1)
    for _ in range(50):
        q, _r = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
        assert sum(g[0] == "sx" for g in study.zsx(q)) == calibration._pulses(cal, q)


def test_quality_matches_qregime():
    rng = np.random.default_rng(2)
    for ideal in ({0: 0.5, 15: 0.5}, {3: 1.0}, {1: 0.7, 6: 0.3}):
        noisy = rng.dirichlet(np.ones(16)) * 0.4
        dense = np.zeros(16)
        for k, p in ideal.items():
            dense[k] = p
            noisy[k] += 0.6 * p
        assert study.quality(dict(enumerate(noisy)), ideal, 4) == pytest.approx(
            distribution_quality(noisy, dense))


def test_nothing_is_sent_before_registration(tmp_path):
    class Account:
        def call(self, *_):
            raise AssertionError("sent")
    for name in ("calibration.json", "predictions.json", "programs.json"):
        (tmp_path / name).write_text("{}")
    with pytest.raises(SystemExit, match="commit"):
        study.submit(str(tmp_path), Account())


def test_a_changed_program_is_refused(tmp_path):
    study.save(tmp_path, "programs.json", {"a": "x"})
    study.save(tmp_path, "predictions.json", {"programs_sha256": study.digest({"a": "y"})})
    with pytest.raises(SystemExit, match="registered"):
        study.job_body(tmp_path)


def test_ibm_properties():
    def p(name, value, unit=""):
        return {"name": name, "value": value, "unit": unit}
    qubit = [p("T1", 200, "us"), p("T2", 150, "us"), p("readout_error", 0.01),
             p("prob_meas1_prep0", 0.005), p("prob_meas0_prep1", 0.015), p("readout_length", 1500, "ns")]
    cal = calibration.load(study.from_ibm_properties({
        "last_update_date": "2026-12-30T00:00:00Z", "qubits": [qubit, qubit],
        "gates": [{"gate": "sx", "qubits": [q], "parameters": [p("gate_error", 2e-4), p("gate_length", 32, "ns")]}
                  for q in (0, 1)]
        + [{"gate": "cz", "qubits": [1, 0], "parameters": [p("gate_error", 2e-3), p("gate_length", 68, "ns")]}]},
        "ibm_test"))
    assert cal.t1[0] == pytest.approx(2e-4) and cal.readout_duration == pytest.approx(1.5e-6)
    assert cal.two_qubit(0, 1) == pytest.approx((2e-3, 6.8e-8)) and not cal.not_specified


def _run(folder, measured_bit):
    rows = {name: {"stratum": s, "echo": False, "qubits": 3, "ideal": {"1": 1.0}, "prediction": q,
                   "proxy": 0.99, "error_budget": q}
            for name, s, q in (("a", "small", 1.0), ("b", "small", 0.0), ("c", "large", 1.0), ("d", "large", 0.0))}
    order = ["a", "b", "c", "d", "sentinel"] * 2
    flat = {str(k): 1 for k in range(8)}
    study.save(folder, "predictions.json", {"order": order, "circuits": rows})
    study.save(folder, "counts.json", [flat if n in "bd" else {str(measured_bit): 8} for n in order])
    return study.analyze(str(folder))


def test_analysis(tmp_path):
    summary = _run(tmp_path, 1)
    assert summary["small"]["pass"] and summary["large"]["pass"]
    assert summary["small"]["constant_answer_right"] == 1
    with pytest.raises(SystemExit, match="sentinel"):
        _run(tmp_path, 4)                # reversed bits


def test_unknown_result_format_stops():
    with pytest.raises(SystemExit, match="raw_results.json is saved"):
        study.counts_from(json.dumps({"schema_version": "v9"}))


def test_bias_analysis_uses_the_schedule_of_the_package(monkeypatch):
    path = os.path.join(os.path.dirname(PATH), "bias_analysis.py")
    spec = importlib.util.spec_from_file_location("bias_analysis", path)
    bias = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bias)
    cal, n = calibration.load("ibm_boston"), 12
    circ = circuit.parse(study.source(n, study.ghz(n)[0]))
    package = calibration.error_budget(circ, cal)["success_fraction"]
    for late in (False, True):
        monkeypatch.setattr(calibration, "_run", lambda *a, late=late: bias.run_late(*a, late=late))
        value = calibration.error_budget(circ, cal)["success_fraction"]
        assert value > package if late else value == pytest.approx(package, rel=1e-12)
