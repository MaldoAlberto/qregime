"""The fast numbers of paper/v2 still match the current model."""
import importlib.util
import json
import os

import pytest

PAPER = os.path.join(os.path.dirname(__file__), "..", "paper", "v2")


def _script():
    spec = importlib.util.spec_from_file_location(
        "make_results", os.path.join(PAPER, "make_results.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_corrections_table_is_current():
    with open(os.path.join(PAPER, "results.json")) as f:
        stored = json.load(f)["corrections"]
    for now, then in zip(_script().corrections(), stored, strict=True):
        for noise in ("toy", "si1000"):
            for option in ("partial", "full"):
                for key in ("d", "qubits"):
                    assert now[noise][option][key] == then[noise][option][key]


def test_partial_never_costs_more_than_full():
    """Proposition 1(ii) of the paper, on a grid."""
    script = _script()
    for noise in ("toy", "si1000", "sd6"):
        for tcount in (100, 4000, 66313):
            for p in (2e-4, 1e-3, 1.8e-3, 3e-3):
                full = script.full(tcount, p, noise, 0.008)
                if full:
                    partial = script.cheapest_partial(tcount, p, noise)
                    assert partial["qubits"] <= full["qubits"]


@pytest.mark.parametrize("name", ["numbers.tex", "table_decisions.tex", "table_corrections.tex"])
def test_generated_files_match_results(name, tmp_path, monkeypatch):
    script = _script()
    with open(os.path.join(PAPER, "results.json")) as f:
        results = json.load(f)
    # JSON turns the integer budget keys into strings.
    for model in results["nighthawk"]["projection"].values():
        model["best_within_budget"] = {int(k): v for k, v in model["best_within_budget"].items()}
    monkeypatch.setattr(script, "HERE", str(tmp_path))
    script.write_numbers(results)
    script.write_tables(results)
    with open(os.path.join(PAPER, name)) as f:
        assert (tmp_path / name).read_text() == f.read()
