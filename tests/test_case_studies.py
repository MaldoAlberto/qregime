"""The committed case-study results match the scripts and the current model."""
import importlib.util
import json
import os

import pytest

CASES = os.path.join(os.path.dirname(__file__), "..", "research", "case_studies")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(CASES, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_close(actual, stored):
    if isinstance(stored, dict):
        assert actual.keys() == stored.keys()
        for key in stored:
            _assert_close(actual[key], stored[key])
    elif isinstance(stored, float):
        assert actual == pytest.approx(stored, rel=1e-6)
    else:
        assert actual == stored


@pytest.mark.parametrize("script, results", [
    ("ibm_nighthawk_2026_projection", "ibm_nighthawk_2026_projection.json"),
    ("google_cultivation_2026", "google_cultivation_2026_results.json"),
])
def test_committed_results_are_current(script, results):
    with open(os.path.join(CASES, results)) as f:
        stored = json.load(f)
    stored.pop("leakage_scan", None)  # sampled with Deltakit
    _assert_close(json.loads(json.dumps(_load(script).compute())), stored)


def test_projection_reproduces_qregime_for_its_own_model():
    import qregime
    study = _load("ibm_nighthawk_2026_projection")
    ours = study.project(study.models()["qregime_si1000"], 66313)["ftqc"]
    theirs = qregime.estimate_ftqc(16, 66313, study.P_DEPOLARIZING, noise_model="si1000")
    assert (ours["codeDistance"], ours["physicalQubits"]) == (
        theirs["codeDistance"], theirs["physicalQubits"])
    ours = study.project(study.models()["qregime_si1000"], 3930)["ftqc"]
    theirs = qregime.estimate_ftqc(16, 3930, study.P_DEPOLARIZING, noise_model="si1000")
    assert (ours["codeDistance"], ours["physicalQubits"]) == (
        theirs["codeDistance"], theirs["physicalQubits"])


def test_cultivation_table_reproduces_qregime_with_distillation():
    import qregime
    study = _load("google_cultivation_2026")
    row = study.cultivation_instead_of_distillation(66313)["15-to-1"]["reliability_50pct"]
    best = qregime.best_within_budget(16, 66313, 1e-3, row["qubits"], noise_model="si1000")
    assert best["code_distance"] == row["d"]
    assert best["reliability"] == pytest.approx(row["reliability"], rel=1e-6)
