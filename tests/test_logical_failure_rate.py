"""The logical error model must count both bases and agree with simulation."""
import json
from pathlib import Path

import pytest

from qregime.resources import (NOISE_MODELS, _load_fit, logical_failure_rate,
                               predicted_logical_error_rate)

RESULTS = Path(__file__).parents[1] / "research/qec/validate_partial_qec_results.json"


@pytest.mark.parametrize("noise_model", NOISE_MODELS)
def test_both_bases_are_counted_and_capped(noise_model):
    fit = _load_fit(noise_model)
    p = 0.3 * fit["p_th"]
    assert logical_failure_rate(5, p, fit) == pytest.approx(2 * predicted_logical_error_rate(5, p, fit))
    assert logical_failure_rate(3, 1.0, fit) == 1.0


def test_model_matches_stored_stim_memories():
    if not RESULTS.exists():
        pytest.skip("research data is not in this distribution")
    points = {(r["model"], r["p"], r["d"], r["basis"]): r
              for r in json.loads(RESULTS.read_text())["points"] if r["blocks"] == 1}
    checked = 0
    for (model, p, d, basis), z in points.items():
        x = points[model, p, d, "x"]
        if basis == "z" and min(z["fails"], x["fails"]) >= 100:
            measured = z["p_fail"] + x["p_fail"]
            assert 0.7 < measured / logical_failure_rate(d, p, _load_fit(model)) < 1.4
            checked += 1
    assert checked >= 10
