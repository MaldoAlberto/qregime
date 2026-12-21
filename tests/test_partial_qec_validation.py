"""Input validation for the partial-QEC estimators and decision APIs."""
import pytest

import qregime
from qregime.partial_qec import (
    best_feasible_within_hard_budget,
    sweep_partial_qec,
)
from qregime.regime import decide_regime_formal
from qregime.resources import physical_qubits_per_logical


_PARTIAL_ESTIMATORS = (sweep_partial_qec, best_feasible_within_hard_budget)


@pytest.mark.parametrize("estimator", _PARTIAL_ESTIMATORS)
@pytest.mark.parametrize("field,value", [
    ("num_logical_qubits", 0),
    ("num_logical_qubits", -2),
    ("num_logical_qubits", 1.5),
    ("num_logical_qubits", True),
    ("tcount", -1),
    ("tcount", 1.5),
    ("tcount", False),
    ("p_phys", -0.1),
    ("p_phys", 1.1),
    ("p_phys", float("nan")),
    ("p_phys", True),
    ("physical_qubit_budget", -1),
    ("physical_qubit_budget", 100.5),
    ("physical_qubit_budget", True),
    ("d_max", 2),
    ("d_max", 7.5),
    ("d_max", True),
])
def test_partial_qec_estimators_reject_invalid_inputs(estimator, field, value):
    kwargs = {
        "num_logical_qubits": 4,
        "tcount": 20,
        "p_phys": 0.001,
        "physical_qubit_budget": 10_000,
        "d_max": 51,
        "verbose": False,
    }
    if estimator is sweep_partial_qec:
        kwargs["reliability_target"] = 0.5
    kwargs[field] = value

    with pytest.raises(ValueError, match=field):
        estimator(**kwargs)


@pytest.mark.parametrize("target", [-0.1, 1.1, float("nan"), True])
def test_partial_qec_sweep_rejects_invalid_reliability_target(target):
    with pytest.raises(ValueError, match="reliability_target"):
        sweep_partial_qec(4, 20, 0.001, target, 10_000, verbose=False)


@pytest.mark.parametrize("field,value", [
    ("num_logical_qubits", -2),
    ("num_logical_qubits", 1.5),
    ("tcount", -10),
    ("tcount", 2.5),
])
def test_public_best_within_budget_rejects_invalid_counts(field, value):
    args = {"num_logical_qubits": 4, "tcount": 20, "p_phys": 0.001,
            "physical_qubit_budget": 10_000}
    args[field] = value
    with pytest.raises(ValueError, match=field):
        qregime.best_within_budget(**args)


@pytest.mark.parametrize("kwargs,field", [
    ({"num_qubits": -1}, "num_logical_qubits"),
    ({"num_qubits": 1.5}, "num_logical_qubits"),
    ({"tcount": -1}, "tcount"),
    ({"tcount": 1.5}, "tcount"),
    ({"p_phys": float("nan")}, "p_phys"),
    ({"physical_qubit_budget": -1}, "physical_qubit_budget"),
    ({"physical_qubit_budget": 1.5}, "physical_qubit_budget"),
])
def test_formal_decision_rejects_invalid_resource_inputs(kwargs, field):
    args = {"qasm_path": "unused.qasm", "tcount": 20, "num_qubits": 4,
            "p_phys": 0.001, "qem_success_fraction": 0.9,
            "physical_qubit_budget": 10_000, "verbose": False}
    args.update(kwargs)
    with pytest.raises(ValueError, match=field):
        decide_regime_formal(**args)


@pytest.mark.parametrize("kwargs,field", [
    ({"physical_qubit_budget": -1}, "physical_qubit_budget"),
    ({"physical_qubit_budget": 10.5}, "physical_qubit_budget"),
    ({"shots": 0}, "shots"),
    ({"shots": 1.5}, "shots"),
])
def test_public_decision_rejects_invalid_budget_and_shots(kwargs, field):
    with pytest.raises(ValueError, match=field):
        qregime.decide_regime("unused.qasm", **kwargs)


def test_partial_qec_accepts_zero_error_and_zero_t_count():
    result = best_feasible_within_hard_budget(2, 0, 0.0, 10_000, verbose=False)
    assert result["realizable"] is True
    assert result["reliability"] == pytest.approx(1.0)
    assert result["cost_qubits"] == 2 * physical_qubits_per_logical(result["chosen_d"])


def test_partial_qec_zero_t_sweep_does_not_add_a_factory():
    result = sweep_partial_qec(2, 0, 0.001, 0.99, 10_000, verbose=False,
                               noise_model="toy")
    assert result["feasible"] is True
    assert result["cost_qubits"] == 2 * physical_qubits_per_logical(result["chosen_d"])


def test_partial_qec_zero_t_count_charges_one_logical_interval(monkeypatch):
    monkeypatch.setattr("qregime.partial_qec.predicted_logical_error_rate",
                        lambda *_args: 0.2)

    sweep = sweep_partial_qec(1, 0, 0.001, 0.85, 1_000, d_max=3,
                              verbose=False, noise_model="toy")
    best = best_feasible_within_hard_budget(1, 0, 0.001, 1_000,
                                             d_max=3, verbose=False,
                                             noise_model="toy")

    assert sweep["feasible"] is False
    assert sweep["best_attempt"]["reliability"] == pytest.approx(0.8)
    assert best["reliability"] == pytest.approx(0.8)


def test_synthesis_bound_above_remaining_target_returns_gap(monkeypatch):
    monkeypatch.setattr(
        "qregime.regime.treewidth_simulability_certificate",
        lambda *_args, **_kwargs: {"best_treewidth_upper_bound": 100},
    )
    result = decide_regime_formal(
        "unused.qasm", tcount=1, num_qubits=1, p_phys=0.0,
        qem_success_fraction=0.0, reliability_target=0.5,
        physical_qubit_budget=10_000, verbose=False,
        profile={"final_state_entanglement_fraction": 1.0},
        circuit=object(), synthesis_failure_bound=0.8,
    )

    assert result["chosen_regime"].startswith("BRECHA")
    assert result["ftqc_feasible_in_budget"] is False
    assert result["gap_report"]["qec_parcial_mejor_intento"] is None

