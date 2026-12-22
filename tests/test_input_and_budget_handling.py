"""Budget applies to QEM, runtimes are not invented, bad input is reported."""
from pathlib import Path

import pytest

import qregime
from qregime import cli, tool

CIRCUITS = Path(__file__).parents[1] / "examples/circuits"
QFT10 = str(CIRCUITS / "qft10.qasm")
VQE = str(CIRCUITS / "vqe_ansatz.qasm")
H2 = "trapped_ion_quantinuum_h2"


@pytest.mark.parametrize("budget,regime", [(9, "GAP"), (10, "QEM")])
def test_qem_must_fit_the_qubit_budget(budget, regime):
    r = qregime.decide_regime(QFT10, hardware=H2, physical_qubit_budget=budget,
                              qem_success_fraction=0.995)
    assert r["regime"] == regime
    assert r["qem"]["meets_target"] and r["qem"]["fits_budget"] == (budget >= 10)
    if regime == "GAP":
        assert r["cost_physical_qubits"] is None
        assert r["gap"]["qem_qubit_overrun"] == 1
        assert r["gap"]["qem_reliability_shortfall"] == 0


def test_cli_explains_a_qem_budget_overrun(capsys):
    assert cli.main(["decide", VQE, "--hardware", H2, "--budget", "5"]) == 0
    out = capsys.readouterr().out
    assert "QEM overruns the budget by 3 qubits" in out and "falls short" not in out


@pytest.mark.parametrize("extra", [["nope.qasm"], [VQE, "--target", "2"], [VQE, "--budget", "-5"]])
def test_cli_reports_bad_input_without_a_traceback(extra, capsys):
    assert cli.main(["decide"] + extra) == 2
    assert capsys.readouterr().err.startswith("qregime: error: ")


def test_analyze_runtime_follows_the_device():
    def estimate(hardware):
        return qregime.analyze(QFT10, hardware)["resource_estimate_declared_qubits"]
    assert estimate(H2)["feasible"] and estimate(H2)["runtime_s"] is None
    forte = estimate("trapped_ion_ionq_forte")
    decided = qregime.decide_regime(QFT10, hardware="trapped_ion_ionq_forte",
                                    qem_success_fraction=0.9)
    assert decided["ftqc"]["two_qubit_gate_time_s"] == pytest.approx(9e-4)
    assert forte["cycle_time_s"] == pytest.approx(6 * 9e-4) and forte["runtime_s"] > 0


@pytest.mark.parametrize("gate,uses_aer", [("cx q[0],q[1];", True), ("ccx q[0],q[1],q[2];", False)])
def test_aer_is_skipped_when_it_would_miss_noise(gate, uses_aer, tmp_path, monkeypatch):
    path = tmp_path / "c.qasm"
    path.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[11];\nx q[0];\nx q[1];\n' + gate + "\n")
    monkeypatch.setattr(tool, "_aer_success", lambda *a: (1.0, 5, 5))
    r = tool.simulate_expectation(str(path), qregime.HARDWARE_PROFILES[H2], shots=5, verbose=False)
    assert (r["engine"] == "qiskit-aer") == uses_aer
