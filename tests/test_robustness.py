"""Decision under other error models, published memories, QEM above 20 qubits."""
import importlib.util
import json
import os

import pytest

import qregime
from qregime import calibration, circuit, cli
from qregime.resources import _load_fit, logical_failure_rate

HERE = os.path.dirname(os.path.abspath(__file__))
HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
WILLOW = "superconductor_google_willow"


def _circuit(tmp_path, n=25, gates=400, name="c.qasm"):
    path = tmp_path / name
    path.write_text(HEADER + f"qreg q[{n}];\n" + "".join(
        f"h q[{i % n}];\nt q[{i % n}];\ncx q[{i % n}],q[{(i + 1) % n}];\n" for i in range(gates)))
    return str(path)


def _device(n=30, error=1e-3, **extra):
    return {"schema": calibration.SCHEMA, "name": "mine", "num_qubits": n,
            "two_qubit": {"native": "cz", "error": error}, **extra}


# --- robustness

def test_a_decision_that_depends_on_the_error_model(tmp_path):
    r = qregime.decide_regime(_circuit(tmp_path, 10), hardware=WILLOW, qem_success_fraction=0.1,
                              physical_qubit_budget=10**6)
    rob = r["robustness"]
    measured = {f"measured:google_willow{end}" for end in ("", "_low", "_high")}
    assert set(rob["scenarios"]) == {"sd6", "si1000", "toy", "threshold_1pct"} | measured
    assert rob["scenarios"]["si1000"]["regime"] == "GAP"     # p is above that threshold
    assert r["regime"] == rob["scenarios"]["measured:google_willow"]["regime"]
    assert r["regime"].startswith("PARTIAL_QEC")
    assert rob["robust"] is False and rob["agree"] < rob["total"] == 7


def test_willow_uses_its_measured_memory_by_default(tmp_path):
    kwargs = dict(hardware=WILLOW, qem_success_fraction=0.1, physical_qubit_budget=10**6)
    path = _circuit(tmp_path, 10)
    default = qregime.decide_regime(path, **kwargs)
    named = qregime.decide_regime(path, measured_memory="google_willow", **kwargs)
    fitted = qregime.decide_regime(path, noise_model="si1000", **kwargs)
    assert default["measured_memory_source"] == "hardware profile (google_willow)"
    assert named["measured_memory_source"] == "argument"
    assert (default["regime"], default["cost_physical_qubits"]) == (
        named["regime"], named["cost_physical_qubits"])
    assert fitted["regime"] == "GAP" and fitted["measured_memory"] is None
    other = qregime.decide_regime(path, calibration=_device(), **kwargs)
    assert other["noise_model"] == "si1000" and other["measured_memory"] is None


def test_nighthawk_keeps_the_fit(tmp_path):
    r = qregime.decide_regime(_circuit(tmp_path, 4, 4), hardware="superconductor_ibm_nighthawk")
    assert r["noise_model"] == "si1000" and r["measured_memory_source"] is None
    assert "measured:ibm_nighthawk" in r["robustness"]["scenarios"]


def test_cli_with_the_default_memory_and_a_gap(tmp_path, capsys):
    path = _circuit(tmp_path, 10)
    assert cli.main(["decide", path, "--hardware", WILLOW, "--budget", "10"]) == 0
    out = capsys.readouterr().out
    assert "GAP" in out and "Lambda = 2.14" in out


@pytest.mark.parametrize("model", qregime.NOISE_MODELS)
def test_scenarios_match_the_decision_with_that_model(tmp_path, model):
    kwargs = dict(hardware="trapped_ion_quantinuum_h2", qem_success_fraction=0.1,
                  physical_qubit_budget=10**6)
    path = _circuit(tmp_path, 10)
    scenario = qregime.decide_regime(path, **kwargs)["robustness"]["scenarios"][model]
    r = qregime.decide_regime(path, noise_model=model, **kwargs)
    assert scenario == {"regime": r["regime"], "cost_physical_qubits": r["cost_physical_qubits"]}


def test_a_regime_with_another_distance_is_the_same_regime(tmp_path):
    r = qregime.decide_regime(_circuit(tmp_path, 10), hardware="trapped_ion_quantinuum_h2",
                              qem_success_fraction=0.1, physical_qubit_budget=10**6)
    assert len({s["regime"] for s in r["robustness"]["scenarios"].values()}) > 1
    assert r["robustness"]["robust"] is True


def test_another_calibration_drops_the_profiles_memory(tmp_path):
    r = qregime.decide_regime(_circuit(tmp_path, 4, 4), hardware=WILLOW, calibration=_device())
    assert not any(k.startswith("measured") for k in r["robustness"]["scenarios"])


def test_the_reference_threshold_is_azures_default():
    p, fit = 2e-3, _load_fit("threshold_1pct")
    assert logical_failure_rate(5, p, fit) == pytest.approx(0.03 * (p / 0.01) ** 3)
    assert "threshold_1pct" not in qregime.NOISE_MODELS


def test_cli_says_whether_the_decision_is_robust(tmp_path, capsys):
    assert cli.main(["decide", _circuit(tmp_path), "--hardware", WILLOW, "--budget", "1000000"]) == 0
    out = capsys.readouterr().out
    assert "NOT robust" in out and "si1000: GAP" in out


# --- published memories

def test_published_memories_match_the_research_data():
    study = os.path.join(HERE, "..", "research", "case_studies", "decision_flips_2026.py")
    spec = importlib.util.spec_from_file_location("flips", study)
    flips = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flips)
    assert set(flips.CHIPS) == set(qregime.PUBLISHED_MEMORIES)
    for name, (_, lam, interval, eps, d) in flips.CHIPS.items():
        m = qregime.published_memory(name)
        assert (m.suppression, m.logical_error_per_round, m.distance) == pytest.approx((lam, eps, d))
        assert m.suppression_interval == pytest.approx(interval)
        assert qregime.PUBLISHED_MEMORIES[name]["source"]


def test_a_memory_by_name(tmp_path):
    path = _circuit(tmp_path, 4, 4)
    r = qregime.decide_regime(path, hardware=WILLOW, measured_memory="google_willow")
    assert r["noise_model"] == "measured" and r["measured_memory"]["suppression"] == 2.14
    assert set(r["robustness"]["scenarios"]) == {"measured", "measured_low", "measured_high"}
    assert not any("not measured on" in w for w in r["warnings"])
    other = qregime.decide_regime(path, measured_memory="google_willow")
    assert any("not measured on the processor" in w for w in other["warnings"])
    with pytest.raises(ValueError, match="unknown measured memory"):
        qregime.decide_regime(path, measured_memory="nope")


def test_a_memory_without_interval_is_not_called_robust(tmp_path):
    memory = qregime.MeasuredMemory(2.0, 1e-3, 5)
    r = qregime.decide_regime(_circuit(tmp_path, 4, 4), measured_memory=memory)
    assert r["robustness"]["robust"] is None


@pytest.mark.parametrize("interval", [(2.1, 2.2), (0, 3), (1,), "ab", 5])
def test_invalid_interval(interval):
    with pytest.raises(ValueError, match="suppression_interval"):
        qregime.MeasuredMemory(2.0, 1e-3, 5, interval)


def test_cli_measured_memory(tmp_path, capsys):
    path = _circuit(tmp_path, 4, 4)
    assert cli.main(["decide", path, "--hardware", WILLOW, "--measured-memory", "google_willow"]) == 0
    assert "Lambda = 2.14" in capsys.readouterr().out
    assert cli.main(["decide", path, "--measured-memory", "google_willow", "--suppression", "2"]) != 0


# --- QEM estimate above 20 qubits

def test_large_circuits_use_the_error_budget(tmp_path):
    q = qregime.decide_regime(_circuit(tmp_path), hardware="trapped_ion_quantinuum_h2")["qem"]
    assert q["reliability_metric"] == "no_error_probability"
    sources = q["calibration"]["estimate"]["no_error"]
    product = 1.0
    for value in sources.values():
        assert 0 < value < 1
        product *= value
    assert q["reliability"] == pytest.approx(product)


@pytest.mark.parametrize("device", ["ibm_torino", "quantinuum_h2_2"])
def test_error_budget_is_just_below_the_simulation(device):
    circ = circuit.parse(HEADER + "qreg q[8];\nh q[0];\n"
                         + "".join(f"cx q[{i}],q[{i + 1}];\n" for i in range(7)))
    simulated = calibration.success_fraction(circ, device)["success_fraction"]
    estimate = calibration.error_budget(circ, device)["success_fraction"]
    assert simulated - 0.06 < estimate <= simulated


def test_readout_and_unused_qubits():
    circ = circuit.parse(HEADER + "qreg q[3];\ncx q[0],q[1];\ncx q[0],q[1];\n")
    cal = _device(3, 0.0, readout={"p01": 0.02, "p10": 0.04}, idle={"t1": 1e-9, "t2": 1e-9})
    r = calibration.error_budget(circ, cal)["no_error"]
    assert r["readout"] == pytest.approx(0.97 ** 3)
    assert r["relaxation"] == 1.0            # no durations, and qubit 2 stays in |0>


def test_circuit_that_does_not_fit_keeps_the_proxy(tmp_path):
    q = qregime.decide_regime(_circuit(tmp_path), calibration=_device(22))["qem"]
    assert q["reliability_source"].startswith("analytic_proxy")
    assert "do not fit on mine" in q["reliability_source"]


def test_stored_validation():
    path = os.path.join(HERE, "..", "research", "calibrations", "validate_error_budget_results.json")
    with open(path, encoding="utf-8") as f:
        stored = json.load(f)
    assert stored["error_budget"]["max_difference"] <= 0.005
    assert stored["error_budget"]["mean_abs_error"] < stored["proxy"]["mean_abs_error"] / 3


@pytest.mark.parametrize("n", [15, 16])
def test_layout_search_ends_when_the_circuit_may_not_fit(n):
    ring = circuit.parse(HEADER + f"qreg q[{n}];\n" + "".join(
        f"cx q[{i}],q[{(i + 1) % n}];\n" for i in range(n)))
    gates = calibration.error_budget(ring, "google_willow")["two_qubit_gates"]
    assert gates > n if n % 2 else gates == n      # odd rings need SWAPs on a square lattice
