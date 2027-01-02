"""The self-calibration job recovers known cz errors from its own programs."""
import importlib.util
import os
import random

import numpy as np
import pytest

from qregime import calibration

PATH = os.path.join(os.path.dirname(__file__), "..", "research", "hardware_validation", "selfcal.py")
if not os.path.exists(PATH):
    pytest.skip("research is not in this distribution", allow_module_level=True)
spec = importlib.util.spec_from_file_location("hardware_selfcal", PATH)
selfcal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selfcal)
study = selfcal.study


def good_edges(number):
    cal = calibration.load("ibm_boston")
    return [e for e in sorted(cal.tq_pairs) if cal.tq_pairs[e][0] < 0.005
            and max(cal.sq_error[q] for q in e) < 0.001][:number]


@pytest.mark.parametrize("coherent, tolerance", [(0.0, 0.001), (0.15, 0.002)])
def test_recovers_known_errors(tmp_path, coherent, tolerance):
    result = selfcal.rehearse(str(tmp_path), edges=good_edges(20), coherent=coherent)
    miss = [r["error"] - t for t, r in result.values()]
    assert len(miss) == 20 and np.mean(np.abs(miss)) < tolerance and abs(np.mean(miss)) < tolerance / 2
    new = calibration.load(study.read(tmp_path, "calibration_measured.json"))
    a, b = good_edges(1)[0]
    assert new.two_qubit(a, b)[0] == pytest.approx(result[f"{a},{b}"][1]["error"])


@pytest.mark.parametrize("device, groups", [("ibm_boston", 3), (None, 4)])
def test_groups_cover_every_coupler_once(device, groups):
    if device:
        edges = sorted(calibration.load(device).tq_pairs)
    else:                                   # square lattice
        edges = [(r * 7 + c, r * 7 + c + d) for r in range(6) for c in range(7) for d in (1, 7)
                 if (d == 7 and r < 5) or (d == 1 and c < 6)]
    found = selfcal.matchings(edges)
    assert len(found) == groups and sorted(e for g in found for e in g) == sorted(edges)
    assert all(len({q for e in g for q in e}) == 2 * len(g) for g in found)


def test_job_fits_the_limit_and_skips_dead_couplers(tmp_path):
    data = calibration.load("ibm_boston").data
    a, b = good_edges(1)[0]
    pairs = {**data["two_qubit"]["pairs"], f"{a},{b}": {"error": 1.0, "duration": 1e-7}}
    study.save(tmp_path, "calibration.json", {**data, "two_qubit": {**data["two_qubit"], "pairs": pairs}})
    selfcal.prepare(str(tmp_path))
    p = study.read(tmp_path, "predictions.json")
    assert [a, b] not in [e for g in p["groups"] for e in g]
    assert p["expected_seconds"] < selfcal.MAX_SECONDS == study.job_body(str(tmp_path))["cost"]


def test_a_bad_qubit_keeps_the_calibrated_error(tmp_path):
    (a, b), other = good_edges(2)
    data = calibration.load("ibm_boston").data
    errors = list(calibration.load(data).sq_error)
    errors[a] = 0.05
    study.save(tmp_path, "calibration.json",
               {**data, "single_qubit": {**data["single_qubit"], "error": errors}})
    selfcal.prepare(str(tmp_path), [(a, b), other])
    study.save(tmp_path, "counts.json",
               selfcal.simulated_counts(str(tmp_path), calibration.load(study.read(tmp_path, "calibration.json"))))
    selfcal.analyze(str(tmp_path))
    assert f"{a},{b}" in study.read(tmp_path, "analysis.json")["not_measured"]
    new = calibration.load(study.read(tmp_path, "calibration_measured.json"))
    assert new.two_qubit(a, b) == calibration.load(data).two_qubit(a, b)


def test_sequences_are_right_without_noise():
    rng, zero = random.Random(1), {"schema": calibration.SCHEMA, "name": "ideal", "num_qubits": 2,
                                   "connectivity": [[0, 1]], "two_qubit": {"native": "cz", "error": 0.0}}
    sx = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
    for _ in range(20):
        lines, read, parity = selfcal.sequence((0, 1), 5, rng)
        ops = []
        for line in lines:
            q = int(line.split("$")[1][0])
            if line.startswith("cz"):
                ops.append(("2q", (0, 1), selfcal.CZ, "cz"))
            else:
                angle = line.startswith("rz") and float(line[3:line.index(")")])
                ops.append(("1q", (q,), sx if line.startswith("sx") else np.diag([1, np.exp(1j * angle)])))
        dm = selfcal.DensityMatrix(2)
        calibration._run({"ops": ops, "physical": [0, 1]}, calibration.load(zero), 2, dm)
        right = sum(p for k, p in enumerate(dm.probabilities()) if sum(k >> q & 1 for q in read) % 2 == parity)
        assert right == pytest.approx(1.0)
