"""A measured surface-code memory can replace the fitted noise model."""
import json
import math
import os

import pytest

import qregime
from qregime import cli, resources
from qregime.partial_qec import best_feasible_within_hard_budget, sweep_partial_qec
from qregime.resources import MeasuredMemory, logical_failure_rate

CIRCUIT = os.path.join(os.path.dirname(__file__), "..", "examples", "circuits",
                       "shor_like_sequential.qasm")
WILLOW = MeasuredMemory(suppression=2.14, logical_error_per_round=1.43e-3, distance=7)
P_WILLOW = 1.25 * 3.3e-3


def per_round(memory, d):
    """Error of one basis per round, recovered from the d-round, two-basis rate."""
    return -math.expm1(math.log1p(-memory.failure_rate(d)) / (2 * d))


def test_failure_rate_returns_the_measurement_and_scales_with_lambda():
    assert per_round(WILLOW, 7) == pytest.approx(1.43e-3)
    assert per_round(WILLOW, 5) / per_round(WILLOW, 7) == pytest.approx(2.14)
    assert per_round(WILLOW, 11) == pytest.approx(1.43e-3 / 2.14 ** 2)
    assert logical_failure_rate(9, 0.9, resources._load_fit(WILLOW)) == WILLOW.failure_rate(9)


def test_even_distance_and_error_cap():
    assert per_round(MeasuredMemory(2.0, 1e-2, 6), 8) == pytest.approx(5e-3)
    assert MeasuredMemory(4.0, 0.4, 7).failure_rate(3) <= 1.0


@pytest.mark.parametrize("args", [
    (0, 1e-3, 7), (-1, 1e-3, 7), (float("nan"), 1e-3, 7), (float("inf"), 1e-3, 7), ("2", 1e-3, 7),
    (2, 0, 7), (2, 0.5, 7), (2, float("nan"), 7), (2, 1e-3, 1), (2, 1e-3, 7.0), (2, 1e-3, True)])
def test_invalid_values_are_rejected(args):
    with pytest.raises(ValueError):
        MeasuredMemory(*args)


def test_a_memory_that_reproduces_the_fit_gives_the_same_cost():
    """Same Lambda and same error near the chosen distance as the toy fit."""
    p, fit = 1.25e-3, resources._load_fit("toy")
    fitted = qregime.estimate_ftqc(16, 66_313, p, error_budget=0.008, noise_model="toy")
    d = fitted["codeDistance"]
    one_basis = -math.expm1(math.log1p(-logical_failure_rate(d, p, fit)) / (2 * d))
    memory = MeasuredMemory(fit["p_th"] / p, one_basis, d)
    measured = qregime.estimate_ftqc(16, 66_313, p, error_budget=0.008, noise_model=memory)
    assert measured["physicalQubits"] == fitted["physicalQubits"]


def test_willow_is_a_gap_for_the_fit_and_partial_qec_when_measured():
    args = (16, 66_313, P_WILLOW, 0.502, 1_000_000)
    assert not sweep_partial_qec(*args, verbose=False, noise_model="si1000")["feasible"]
    r = sweep_partial_qec(*args, verbose=False, noise_model=WILLOW)
    assert (r["chosen_d"], r["cost_qubits"]) == (49, 182_476)


@pytest.mark.parametrize("suppression", [1.0, 0.8])
def test_no_suppression_means_no_code(suppression):
    memory = MeasuredMemory(suppression, 1e-2, 5)
    for r in (qregime.estimate_ftqc(4, 10, 1e-3, noise_model=memory),
              sweep_partial_qec(4, 10, 1e-3, 0.5, 10 ** 6, verbose=False, noise_model=memory)):
        assert not r["feasible"] and "not above 1" in r["reason"]
    r = best_feasible_within_hard_budget(4, 10, 1e-3, 10 ** 6, verbose=False, noise_model=memory)
    assert not r["realizable"] and "not above 1" in r["reason"]


def test_weak_suppression_reports_the_distance_limit():
    r = qregime.estimate_ftqc(16, 66_313, 1e-3, noise_model=MeasuredMemory(1.01, 1e-2, 5))
    assert not r["feasible"] and "up to 501" in r["reason"]


def test_decide_regime_uses_the_measurement():
    kw = dict(hardware="superconductor_ibm", physical_qubit_budget=1_000_000,
              qem_success_fraction=0.0)
    fitted = qregime.decide_regime(CIRCUIT, **kw)
    measured = qregime.decide_regime(CIRCUIT, measured_memory=WILLOW, **kw)
    assert fitted["regime"] == "GAP" and fitted["measured_memory"] is None
    assert measured["regime"].startswith("PARTIAL_QEC")
    assert measured["noise_model"] == "measured"
    assert measured["measured_memory"]["suppression"] == 2.14
    assert measured["qem"]["reliability"] == fitted["qem"]["reliability"]
    assert measured["ftqc_noise_band"] == fitted["ftqc_noise_band"]
    json.dumps(measured["measured_memory"])


def test_wrong_type_is_rejected():
    with pytest.raises(ValueError, match="MeasuredMemory"):
        qregime.decide_regime(CIRCUIT, measured_memory={"suppression": 2})
    with pytest.raises(ValueError, match="fitted noise model"):
        resources.uncertainty_band(4, 10, 1e-3, noise_model=WILLOW)


def test_cli(capsys):
    flags = ["--suppression", "2.14", "--logical-error", "1.43e-3"]
    base = ["decide", CIRCUIT, "--no-calibration", "--budget", "1000000"]
    assert cli.main(base + flags) == 2
    assert "together" in capsys.readouterr().err
    assert cli.main(base + flags + ["--logical-error-distance", "7"]) == 0
    out = capsys.readouterr().out
    assert "measured memory: Lambda = 2.14" in out and "PARTIAL_QEC" in out


def test_cli_best_point_uses_the_depolarizing_rate(capsys, monkeypatch):
    """The fallback line of a GAP must use the same error rate as the decision."""
    seen = []
    original = cli.api.best_within_budget
    monkeypatch.setattr(cli.api, "best_within_budget",
                        lambda n, t, p, *a, **k: seen.append(p) or original(n, t, p, *a, **k))
    assert cli.main(["decide", CIRCUIT, "--no-calibration", "--budget", "1121"]) == 0
    assert seen == [qregime.HARDWARE_PROFILES["superconductor_ibm"].p_depolarizing]
