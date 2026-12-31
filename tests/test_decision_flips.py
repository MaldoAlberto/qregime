"""The stored decision-flip study matches its script and the decision function."""
import importlib.util
import json
import os

import pytest

import qregime
from qregime.resources import MeasuredMemory

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.join(HERE, "..", "research", "case_studies")
spec = importlib.util.spec_from_file_location(
    "decision_flips_2026", os.path.join(STUDY, "decision_flips_2026.py"))
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def load(name):
    with open(os.path.join(STUDY, name)) as f:
        return json.load(f)


@pytest.mark.parametrize("chip", study.CHIPS)
def test_stored_decisions_are_reproduced(chip):
    circuits = load("benchmark_counts.json")["circuits"]
    stored = load("decision_flips_2026_results.json")["chips"][chip]["rows"]
    p, fits = study.CHIPS[chip][0], study.models(chip)
    assert len(stored) == 75
    for name in list(stored)[::6]:
        for model, fit in fits.items():
            costs = study.qec_costs(circuits[name], p, fit)
            assert [study.decide(circuits[name], p, costs, b) for b in study.BUDGETS] \
                == stored[name]["decisions"][model]


def test_rule_matches_decide_regime():
    p, lam, _, eps, d = study.CHIPS["google_willow"]
    path = os.path.join(HERE, "..", "examples", "circuits", "shor_like_sequential.qasm")
    for model, memory in (("fit", {"noise_model": "si1000"}),
                          ("measured", {"measured_memory": MeasuredMemory(lam, eps, d)})):
        r = qregime.decide_regime(path, hardware="superconductor_google_willow",
                                  physical_qubit_budget=1_000_000, qem_success_fraction=0.0,
                                  **memory)
        circuit = {"n": r["profile"]["num_qubits"], "t": r["synthesis"]["tcount"],
                   "rotations": r["synthesis"]["rotations"], "two_qubit": 10 ** 9}
        costs = study.qec_costs(circuit, p, study.models("google_willow")[model])
        assert r["regime"].split(" ")[0] == study.decide(circuit, p, costs, 1_000_000)


def test_the_budget_limits_the_answers_not_the_distance():
    """The smallest layout at the largest distance is beyond every budget."""
    points = study.resources.code_points(1, 1, 1e-3, study.resources._load_fit("toy"))
    last = min(c["cost_qubits"] for c in points if c["d"] == study.resources.MAX_DISTANCE)
    assert last > 8 * max(study.BUDGETS)


def test_stored_sensitivity():
    circuits = [c for c in load("benchmark_counts.json")["circuits"].values() if c["t"]]
    stored = load("decision_flips_2026_results.json")["chips"]["ibm_nighthawk"]["sensitivity"]
    p = study.CHIPS["ibm_nighthawk"][0]
    for target in study.TARGETS:
        unencoded = sum((1 - p) ** c["two_qubit"] >= target for c in circuits)
        assert stored[str(target)]["need"] == len(circuits) - unencoded
