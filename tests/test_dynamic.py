"""Dynamic circuits: mid-circuit measurement, reset and classical conditions."""

import math

import numpy as np
import pytest

import qregime
from qregime import circuit, cli, dynamic

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
TELEPORT = """qreg q[3];
creg a[1];
creg b[1];
creg out[1];
ry(0.6) q[0];
h q[1];
cx q[1],q[2];
cx q[0],q[1];
h q[0];
measure q[0] -> a[0];
measure q[1] -> b[0];
if(b==1) x q[2];
if(a==1) z q[2];
ry(-0.6) q[2];
measure q[2] -> out[0];
"""


def device(n=3, native="cx", line=False, error=0.0, p01=0.0, p10=0.0, duration=0.0, **idle):
    data = {"schema": "qregime-calibration/1", "name": "toy", "num_qubits": n,
            "single_qubit": {"error": 0}, "two_qubit": {"native": native, "error": error},
            "readout": {"p01": p01, "p10": p10, "duration": duration},
            "idle": idle or {"t1": math.inf, "t2": math.inf}}
    if line:
        data["connectivity"] = [[k, k + 1] for k in range(n - 1)]
    return data


def score(body, calibration):
    return dynamic.success_fraction(circuit.parse(HEADER + body), calibration)


def write(tmp_path, body):
    path = tmp_path / "c.qasm"
    path.write_text(HEADER + body)
    return str(path)


@pytest.mark.parametrize("native", ["cx", "cz", "rzz"])
@pytest.mark.parametrize("line", [False, True])
def test_teleportation_is_perfect_without_noise(native, line):
    r = score(TELEPORT, device(native=native, line=line))
    assert r["output_support_fraction"] == 0.5          # two random bits, one certain
    assert r["success_fraction"] == pytest.approx(1.0)


def test_conditional_gates_are_routed_with_swaps():
    body = ("qreg q[4];\ncreg c[1];\ncreg d[4];\nx q[0];\nmeasure q[0] -> c[0];\n"
            "if(c==1) cx q[0],q[3];\nif(c==0) cx q[0],q[2];\ncx q[1],q[2];\ncx q[0],q[1];\n"
            "cx q[2],q[3];\nif(c==1) cx q[3],q[1];\nmeasure q -> d;\n")
    r = score(body, device(4, line=True))
    assert r["two_qubit_gates"] > 6                     # SWAPs were needed
    assert r["success_fraction"] == pytest.approx(1.0)


def test_misread_bit_triggers_the_wrong_correction():
    # q[0] is 0; reading 1 (probability p01) flips q[1]
    body = "qreg q[2];\ncreg c[1];\ncreg d[1];\nmeasure q[0] -> c[0];\nif(c==1) x q[1];\nmeasure q[1] -> d[0];\n"
    r = score(body, device(p01=0.1))
    assert r["output_support_probability"] == pytest.approx(0.9 * 0.9)


def test_misread_reset_leaves_a_one():
    body = "qreg q[1];\ncreg c[1];\nx q[0];\nreset q[0];\nmeasure q[0] -> c[0];\n"
    r = score(body, device(p10=0.2))
    assert r["output_support_probability"] == pytest.approx(1 - 0.2 * 0.8)


def test_other_qubits_decay_while_one_is_measured():
    # the X on q[1] waits for the result, so q[2] (in 1) relaxes that long
    body = ("qreg q[3];\ncreg c[1];\ncreg d[1];\nx q[2];\nmeasure q[0] -> c[0];\n"
            "if(c==0) x q[1];\ncx q[1],q[2];\ncx q[1],q[2];\nmeasure q[2] -> d[0];\n")
    r = score(body, device(duration=1e-6, t1=1e-5, t2=1e-5))
    assert r["output_support_probability"] == pytest.approx(math.exp(-0.1), abs=1e-9)


def test_condition_compares_the_whole_register():
    body = ("qreg q[3];\ncreg c[2];\ncreg d[1];\nx q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n"
            "if(c==2) x q[2];\nif(c==1) x q[2];\nmeasure q[2] -> d[0];\n")
    parsed = circuit.parse(HEADER + body)
    assert [i.condition for i in parsed.instructions if i.name == "if"] == [(0, 2, 2), (0, 2, 1)]
    assert score(body, device())["success_fraction"] == pytest.approx(1.0)


def test_repeated_syndrome_reuses_its_bit():
    round_ = "cx q[0],q[2];\ncx q[1],q[2];\nmeasure q[2] -> s[0];\nreset q[2];\n"
    r = score("qreg q[3];\ncreg s[1];\ncreg d[2];\n" + round_ * 30
              + "measure q[0] -> d[0];\nmeasure q[1] -> d[1];\n", device())
    assert r["available"] and r["success_fraction"] == pytest.approx(1.0)


@pytest.mark.parametrize("body, reason", [
    ("qreg q[1];\nh q[0];\nreset q[0];\nh q[0];\n", "measures nothing"),
    ("qreg q[11];\ncreg c[1];\nmeasure q[0] -> c[0];\nif(c==1) x q[1];\n", "11 qubits"),
    ("qreg q[1];\ncreg c[1];\nh q[0];\nmeasure q[0] -> c[0];\nh q[0];\n", "covers 100%"),
    ("qreg q[2];\ncreg c[12];\n" + "".join(f"h q[0];\nmeasure q[0] -> c[{k}];\n" for k in range(12)),
     "too many")])
def test_unavailable_simulation_says_why(body, reason):
    r = score(body, device(12))
    assert not r["available"] and reason in r["reason"]


@pytest.mark.parametrize("body, expected", [
    ("measure q[0] -> c[0];\nh q[0];\n", (1, 0, 0)),
    ("h q[0];\nreset q[0];\nh q[0];\n", (0, 1, 0)),
    ("h q[0];\nmeasure q[0] -> c[0];\nif(c==1) x q[1];\n", (1, 0, 1)),
    ("reset q;\nh q[0];\ncx q[0],q[1];\nmeasure q -> d;\n", None),
    ("h q[0];\nmeasure q[0] -> c[0];\nreset q[0];\n", None)])
def test_what_counts_as_dynamic(tmp_path, body, expected):
    prof = qregime.profile(write(tmp_path, "qreg q[2];\ncreg c[1];\ncreg d[2];\n" + body))
    found = prof.get("dynamic")
    assert (found and tuple(found.values())) == expected


def test_conditional_gates_count_as_executed(tmp_path):
    prof = qregime.profile(write(tmp_path, "qreg q[2];\ncreg c[1];\nh q[0];\nmeasure q[0] -> c[0];\n"
                                           "if(c==1) t q[1];\nif(c==0) cx q[0],q[1];\n"))
    assert (prof["tcount"], prof["two_qubit_count"]) == (1, 1)
    assert prof["final_state_entanglement_fraction"] is None


@pytest.mark.parametrize("bad", [
    "if(q==1) x q[0];", "if(z==1) x q[0];", "if(c==1) if(c==1) x q[0];", "if(c==1) barrier q;",
    "if(c==1) measure q -> c;"])
def test_invalid_conditions(bad):
    with pytest.raises(circuit.QASMError):
        circuit.parse(HEADER + "qreg q[2];\ncreg c[2];\n" + bad)


def test_decision_with_and_without_calibration(tmp_path):
    path = write(tmp_path, TELEPORT)
    r = qregime.decide_regime(path, hardware="superconductor_ibm_heron")
    assert r["dynamic"] == {"mid_circuit_measurements": 2, "resets": 0, "conditional_operations": 2}
    assert r["qem"]["reliability_source"].startswith("calibrated_simulation")
    assert "readout duration" in r["qem"]["reliability_source"]     # not in the calibration: said
    assert 0.9 < r["qem"]["reliability"] < 1
    proxy = qregime.decide_regime(path, use_calibration=False)
    assert proxy["qem"]["reliability"] == pytest.approx((1 - proxy["p_2q_depolarizing"]) ** 2)
    assert "without measurement errors" in proxy["qem"]["reliability_source"]
    zne = qregime.decide_regime(path, simulate_mitigation=True)["qem"]["mitigation"]["simulated"]
    assert not zne["available"]


def test_static_reports_say_so(tmp_path):
    path = write(tmp_path, "qreg q[2];\ncreg c[2];\nh q[0];\ncx q[0],q[1];\nmeasure q -> c;\n")
    assert qregime.decide_regime(path)["dynamic"] is None


@pytest.mark.parametrize("function", [qregime.recommend, qregime.analyze])
def test_other_analyses_reject_them(tmp_path, function):
    with pytest.raises(ValueError, match="dynamic circuits"):
        function(write(tmp_path, TELEPORT))


def test_measurements_cost_time_in_error_correction():
    base, more = (qregime.estimate_ftqc(10, 1000, 1e-3, mid_circuit_measurements=m) for m in (0, 1000))
    assert more["runtime_s"] > base["runtime_s"]
    assert more["physicalQubits"] >= base["physicalQubits"]
    clifford = qregime.estimate_ftqc(10, 0, 1e-3, mid_circuit_measurements=9)
    assert clifford["total_qec_rounds"] == 10 * clifford["codeDistance"]
    assert "mid-circuit" in " ".join(more["assumptions"])
    few, many = (qregime.best_within_budget(10, 1000, 1e-3, 10_000, mid_circuit_measurements=m)
                 for m in (0, 10**5))
    assert many["reliability"] < few["reliability"]


@pytest.mark.parametrize("count", [-1, 1.5, True, None])
def test_invalid_measurement_count(count):
    with pytest.raises(ValueError):
        qregime.estimate_ftqc(4, 10, 1e-3, mid_circuit_measurements=count)


def test_cli(tmp_path, capsys):
    assert cli.main(["decide", write(tmp_path, TELEPORT)]) == 0
    out = capsys.readouterr().out
    assert "2 mid-circuit measurements" in out and "not analysed for dynamic" in out


def test_branch_probabilities_add_to_one():
    b = dynamic._Branches(2)
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    b.apply_1q(h, 0)
    b.measure(0, 0, 0.1, 0.2)
    b.when((0, 1, 1))
    b.apply_1q(h, 1)
    b.when(None)
    p = b.distribution({1: 1}, {0: 0, 1: 1}, lambda slot: (0.0, 0.0))
    assert p == pytest.approx([0.55, 0.225, 0.0, 0.225])
