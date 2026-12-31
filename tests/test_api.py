"""Public API behaviour, pinned to numbers reported in the paper."""
import qregime
import pytest


def test_profile_has_core_fields(circuit):
    p = qregime.profile(circuit("vqe_ansatz"))
    for key in ("num_qubits", "num_gates", "tcount", "two_qubit_count",
                "max_concurrent_qubits", "zz_cost_operator_motif_fraction"):
        assert key in p
    assert p["num_qubits"] == 8


def test_profile_rejects_oversized_register_before_graph_build(tmp_path):
    source = tmp_path / "large.qasm"
    source.write_text("OPENQASM 2.0;\nqreg q[10001];\n")
    with pytest.raises(ValueError, match="declared qubits"):
        qregime.profile(str(source))


def test_recommendations_use_english_keys(circuit):
    recs = qregime.recommend(circuit("qft10"))
    assert "zx_calculus_tcount_reduction" in recs
    assert all({"recommended", "reason"} <= set(v) for v in recs.values())


def test_user_qem_value_is_labeled_as_caller_defined(circuit):
    report = qregime.decide_regime(
        circuit("vqe_ansatz"), qem_success_fraction=0.75, use_calibration=False)
    assert report["qem"]["reliability_metric"] == "caller_defined_success_fraction"


@pytest.mark.parametrize("kwargs", [
    {"reliability_target": -0.1},
    {"reliability_target": 1.1},
    {"reliability_target": float("nan")},
    {"qem_success_fraction": -0.1},
    {"qem_success_fraction": 1.1},
    {"qem_success_fraction": float("inf")},
])
def test_decide_rejects_invalid_probability_inputs(kwargs):
    with pytest.raises(ValueError, match=r"probability in \[0, 1\]"):
        qregime.decide_regime("unused.qasm", **kwargs)


def test_ftqc_estimate_for_the_paper_flagship():
    # Flagship circuit of the paper: 16 logical qubits, T-count 3,930.
    # Trapped-ion noise at p=0.1%: d=15. The first paper has d=11 and 6,534
    # qubits: one logical basis, no routing space, no waiting for T states.
    r = qregime.estimate_ftqc(16, 3930, 0.001, noise_model="toy")
    assert r["feasible"]
    assert r["codeDistance"] == 15
    assert r["physicalQubits"] == 17100
    # Superconducting (p=0.32%, SI1000 fit, p_th ~0.40%): too close to
    # threshold, only an enormous code meets the 1% error budget.
    r = qregime.estimate_ftqc(16, 3930, 0.0032, noise_model="si1000")
    assert r["codeDistance"] > 100 and r["physicalQubits"] > 10 ** 6


def test_best_within_budget_for_the_paper_flagship():
    # The first paper reaches 0.597 with 3,000 qubits; that budget now buys d=5.
    r = qregime.best_within_budget(16, 3930, 0.001, 10_000, noise_model="toy")
    assert r["code_distance"] == 11
    assert r["cost_physical_qubits"] == 9196
    assert abs(r["reliability"] - 0.683) < 0.01
    assert r["confidence_quartile"] == 3


def test_best_within_budget_deducts_synthesis_bound(monkeypatch):
    from qregime import api

    monkeypatch.setattr(api, "best_feasible_within_hard_budget", lambda **kwargs: {
        "realizable": True, "chosen_d": 5, "cost_qubits": 100,
        "reliability": 0.8,
    })

    result = qregime.best_within_budget(
        2, 10, 0.001, 100, synthesis_failure_bound=0.1)

    assert result["logical_reliability"] == 0.8
    assert result["reliability"] == pytest.approx(0.7)
    assert result["synthesis_failure_bound"] == 0.1
    assert result["confidence_quartile"] == 3


@pytest.mark.parametrize("bound", [-0.1, 1.0, float("nan"), float("inf")])
def test_best_within_budget_rejects_invalid_synthesis_bound(bound):
    with pytest.raises(ValueError, match="synthesis_failure_bound"):
        qregime.best_within_budget(2, 10, 0.001, 100,
                                   synthesis_failure_bound=bound)


def test_above_threshold_is_reported_not_forced():
    r = qregime.best_within_budget(16, 3930, 0.05, 10**9)
    assert r["realizable"] is False


def test_decide_regime_small_circuit_picks_qem(circuit):
    r = qregime.decide_regime(circuit("vqe_ansatz"))
    assert r["regime"] == "QEM"


def test_uninformative_simulation_metric_is_not_used(circuit):
    # VQE ansatz output covers every bitstring: every noisy shot would "succeed".
    # With a calibration, qregime uses the mirror estimate instead...
    r = qregime.decide_regime(circuit("vqe_ansatz"))
    assert "mirror estimate" in r["qem"]["reliability_source"]
    assert r["qem"]["calibration"]["metric"] == "mirror"
    assert 0 < r["qem"]["reliability"] < 1.0
    # ...without one, it falls back to the analytic proxy, not the support metric
    r = qregime.decide_regime(circuit("vqe_ansatz"), use_calibration=False)
    assert r["qem"]["reliability_source"].startswith("analytic_proxy")
    assert r["qem"]["reliability"] < 1.0


def test_unknown_hardware_raises(circuit):
    import pytest
    with pytest.raises(ValueError):
        qregime.decide_regime(circuit("vqe_ansatz"), hardware="no_such_device")
