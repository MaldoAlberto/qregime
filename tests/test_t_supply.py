"""Parallel factories, magic state cultivation, and the fast reading path."""

import math
import random

import pytest

import qregime
from qregime import circuit, cli, resources
from qregime.circuit import QASMError

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
CASES = [(n, t, p, m) for n in (4, 16, 100) for t in (1, 1000, 10**6, 10**9)
         for p in (2e-4, 1e-3, 2e-3) for m in resources.NOISE_MODELS]


@pytest.mark.parametrize("n, t, p, model", CASES)
def test_best_supply_never_costs_more(n, t, p, model):
    default = qregime.estimate_ftqc(n, t, p, noise_model=model)
    best = qregime.estimate_ftqc(n, t, p, noise_model=model, t_supply="best")
    if default["feasible"]:
        assert best["feasible"]
        assert best["physicalQubits"] <= default["physicalQubits"]
        assert best["failure_bound"] <= 1e-2
        assert best["physicalQubits"] == (best["physicalQubitsForData"]
                                          + best["physicalQubitsForFactories"])


def test_known_estimate_checked_by_hand():
    # 16 logical qubits: compact block of 27 tiles, d = 17, one cultivation patch
    r = qregime.estimate_ftqc(16, 1000, 1e-3, noise_model="sd6", t_supply="best")
    assert (r["factoryProtocol"], r["numFactories"], r["codeDistance"]) == ("cultivation", 1, 17)
    assert r["physicalQubits"] == (27 + 1) * 2 * 17**2
    # 1000 states with error 2.65e-6 each, from the paper
    assert r["distillation_error_total"] == pytest.approx(2.65e-3)
    assert "arXiv:2611.41716" in " ".join(r["assumptions"])


def test_cultivated_inputs_are_distilled_once():
    combined = next(s for s in resources._all_supplies(
        25, 1e-3, resources._load_fit("sd6"), consume=9) if s.name == "cultivation + 15-to-1")
    assert combined.t_error == pytest.approx(35 * 2.65e-6**3)
    # one patch gives a state every 1.5 * 6140 / (2 * 13^2) rounds
    per_state = 1.5 * 6.14e3 / 338 / 25
    feeders = math.ceil(15 * per_state / 11)
    assert combined.tiles == 11 + feeders
    assert feeders * 11 / per_state >= 15       # enough states for every round


def test_no_cultivation_above_the_published_error_rate():
    fit = resources._load_fit("toy")
    names = {s.name for s in resources._all_supplies(15, 1.01e-3, fit, consume=1)}
    assert names == {"15-to-1", "225-to-1"}


def test_patch_is_never_smaller_than_the_simulated_one():
    supply = next(s for s in resources._all_supplies(3, 1e-3, resources._load_fit("si1000"), 9)
                  if s.name == "cultivation")
    assert supply.qubits == supply.copies * 2 * 15**2


def test_parallel_factories_match_the_explicit_number():
    r = qregime.estimate_ftqc(100, 10**6, 2e-3, noise_model="toy", t_supply="best")
    same = qregime.estimate_ftqc(100, 10**6, 2e-3, noise_model="toy",
                                 num_factories=r["numFactories"])
    assert r["physicalQubits"] == same["physicalQubits"]


def test_best_within_budget_grows_with_the_budget():
    last = 0.0
    for budget in (2_000, 5_000, 10_000, 30_000, 100_000):
        r = qregime.best_within_budget(16, 66_313, 1e-3, budget, t_supply="best")
        reliability = r.get("reliability", 0.0)
        assert reliability >= last
        assert reliability >= qregime.best_within_budget(16, 66_313, 1e-3, budget).get("reliability", 0.0)
        last = reliability


@pytest.mark.parametrize("kwargs", [{"t_supply": "magic"}, {"t_supply": "best", "num_factories": 2}])
def test_invalid_supply(kwargs):
    with pytest.raises(ValueError):
        qregime.estimate_ftqc(4, 10, 1e-3, **kwargs)


def test_decision_and_cli(tmp_path, capsys):
    path = tmp_path / "c.qasm"
    path.write_text(HEADER + "qreg q[3];\nh q;\nt q[0];\ncx q[0],q[1];\nt q[1];\ncx q[1],q[2];\n")
    options = dict(qem_success_fraction=0.1, physical_qubit_budget=10**6,
                   hardware="superconductor_ibm_heron")
    default, best = (qregime.decide_regime(str(path), t_supply=s, **options)
                     for s in resources.T_SUPPLIES)
    assert (default["t_supply"], best["t_supply"]) == resources.T_SUPPLIES
    assert best["ftqc"]["cost_qubits"] <= default["ftqc"]["cost_qubits"]
    assert cli.main(["decide", str(path), "--t-supply", "best", "--hardware",
                     "trapped_ion_quantinuum_helios", "--target", "0.999",
                     "--budget", "1000000"]) in (0, None)
    assert "T states:" in capsys.readouterr().out


def _slow(monkeypatch, text):
    with monkeypatch.context() as m:
        m.setattr(circuit._Parser, "_plain_call", lambda self: False)
        return circuit.parse(text)


def test_fast_path_reads_the_same_circuit(monkeypatch):
    rng = random.Random(4)
    calls = ["h a[0];", "cx a[1] , b[0] ;", "rz(-1.5e-3) b[1];", "rz(.5)a[0];", "u3(1,-2.,3e0) b[0];",
             "  cp( 0.25 )  a[0],a[1];", "rz(pi/2) a[0];", "h a;", "cx a,b;", "cx a[0],b;",
             "barrier a;", "// note\n x a[1]; // end", "swap a[0],b[1]; h b[0];", "ccx a[0],a[1],b[0];",
             "foo(0.1) a[0],b[0];", "U(0.1,0.2,0.3) a[0];", "CX a[0],a[1];", "rz(-0) a[0];"]
    gate = "gate foo(x) p,q { rz(x) p; cx p,q; }\n"
    for _ in range(60):
        text = (HEADER + gate + "qreg a[2];\nqreg b[2];\ncreg c[2];\n"
                + rng.choice(["\n", " "]).join(rng.choices(calls, k=25)).replace("// end ", "")
                + "\nmeasure a -> c;\n")
        fast, slow = circuit.parse(text), _slow(monkeypatch, text)
        assert fast.instructions == slow.instructions
        assert fast.statements == slow.statements


@pytest.mark.parametrize("call", [
    "h a[2];", "cx a[0],a[0];", "rz a[0];", "rz(1,2) a[0];", "h(1) a[0];", "h c[0];", "nope a[0];",
    "h a[0],a[1];", "rz(1e999) a[0];", "rz() a[0];", "rz(1 2) a[0];", "rz(1.2.3) a[0];", "h a[-1];",
    "ha[0];", "h a[0]", "h a[99999999999999999999];", "measure a[0];", "h a[0]; $"])
def test_fast_path_reports_the_same_errors(monkeypatch, call):
    text = HEADER + "qreg a[2];\ncreg c[2];\nx a[0];\n" + call + "\n"
    with pytest.raises(QASMError) as slow:
        _slow(monkeypatch, text)
    with pytest.raises(QASMError) as fast:
        circuit.parse(text)
    assert str(fast.value) == str(slow.value)


def test_large_files_are_accepted_but_small_ones_cannot_explode():
    big = circuit.parse(HEADER + "qreg q[2];\n" + "cx q[0],q[1];\n" * 100_001)
    assert len(big.basis_ops()) == 100_001
    gates = "gate g0 a { x a; x a; }\n" + "".join(
        f"gate g{i} a {{ {f'g{i - 1} a; ' * 10} }}\n" for i in range(1, 5))
    small = circuit.parse(HEADER + gates + "qreg q[1];\n" + "g4 q[0];\n" * 10)
    with pytest.raises(QASMError, match="expansion exceeds"):
        small.basis_ops()
