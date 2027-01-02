"""The diagnostic job: each variant changes one thing, and the analysis finds it."""
import importlib.util
import os

import numpy as np
import pytest

from qregime import calibration

PATH = os.path.join(os.path.dirname(__file__), "..", "research", "hardware_validation", "diagnostic.py")
if not os.path.exists(PATH):
    pytest.skip("research is not in this distribution", allow_module_level=True)
spec = importlib.util.spec_from_file_location("hardware_diagnostic", PATH)
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)
study = diagnostic.study


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    source, run = tmp_path_factory.mktemp("source"), tmp_path_factory.mktemp("run")
    data = calibration.load("ibm_boston").data
    n, (ops, _) = study.LARGE[diagnostic.CIRCUIT]
    compiled = calibration.compile_to_device(study.circuit.parse(study.source(n, ops)), calibration.load(data))
    study.save(source, "calibration.json", data)
    study.save(source, "programs.json", {diagnostic.CIRCUIT: study.to_openqasm3(compiled)})
    study.save(run, "calibration.json", data)
    diagnostic.prepare(str(run), str(source))
    return str(run)


def lines(text, qubits):
    return [x for x in text.splitlines() if not x.startswith("barrier") and set(diagnostic.qubits(x)) & qubits]


def test_the_own_gates_of_a_pair_never_change(run):
    p, programs = study.read(run, "predictions.json"), study.read(run, "programs.json")
    assert sorted(q for g in p["groups"] for pair in g for q in pair) == sorted(p["measured_qubits"])
    for i, group in enumerate(p["groups"]):
        mine = {q for pair in group for q in pair}
        for kind in ("all", "single", "alone", "alone_read_all"):
            assert lines(programs[f"{kind}/{i}"], mine) == lines(programs["all/all"], mine)
        others = [x for x in programs[f"alone/{i}"].splitlines()
                  if not x.startswith("barrier") and set(diagnostic.qubits(x)) - mine]
        assert others == []
        cz = [x for x in programs[f"single/{i}"].splitlines() if x.startswith("cz")]
        assert all(set(diagnostic.qubits(x)) <= mine for x in cz)


def test_groups_are_apart(run):
    p, edges = study.read(run, "predictions.json"), calibration.load("ibm_boston").edges
    for group in p["groups"]:
        owner = {q: i for i, pair in enumerate(group) for q in pair}
        assert not any(a in owner and b in owner and owner[a] != owner[b] for a, b in edges)


def test_the_job_asks_for_its_own_time_limit(run):
    assert study.job_body(run)["cost"] == diagnostic.MAX_SECONDS


@pytest.mark.parametrize("cause,where", [
    ("cz gates of the others", ("all/",)),
    ("readout of the others", ("all/all",)),
    ("already there when alone", ("all/", "single/", "alone")),
])
def test_analysis_finds_a_planted_cause(run, cause, where):
    p, rng = study.read(run, "predictions.json"), np.random.default_rng(3)
    model, answer = np.array(p["model_flip_rate"]), int(p["answer"])
    n, counts = len(model), []
    for name in p["order"]:
        if name in ("zeros", "ones"):
            counts.append({str(0 if name == "zeros" else 2 ** n - 1): study.SHOTS})
            continue
        flip = rng.random((study.SHOTS, n)) < model + (0.02 if name.startswith(where) else 0)
        c = {}
        for row in flip:
            k = str(answer ^ sum(1 << i for i in np.flatnonzero(row).tolist()))
            c[k] = c.get(k, 0) + 1
        counts.append(c)
    study.save(run, "counts.json", counts)
    effects = diagnostic.analyze(run)
    assert [name for name, e in effects.items() if e["main_cause"]] == [cause]
    assert effects[cause]["flips_per_qubit"] == pytest.approx(0.02, abs=0.003)
