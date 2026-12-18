"""The draft decision report schema remains valid and matches its example."""
import json
from pathlib import Path

from jsonschema import Draft202012Validator


DOCS = Path(__file__).resolve().parents[1] / "docs"


def _validator():
    schema = json.loads((DOCS / "decision-plan-0.1.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


def _example():
    return json.loads((DOCS / "decision-plan-0.1.example.json").read_text())


def test_decision_plan_example_matches_schema():
    _validator().validate(_example())


def test_selected_outcome_requires_route_id():
    report = _example()
    report["decision"]["chosen_route_id"] = None

    assert not _validator().is_valid(report)


def test_non_selected_outcome_cannot_name_route():
    report = _example()
    report["decision"]["outcome"] = "needs_user_choice"

    assert not _validator().is_valid(report)


def test_measurement_can_carry_numeric_uncertainty_interval():
    report = _example()
    measurement = report["routes"][0]["estimates"][0]["original"]
    measurement.pop("value")
    measurement["interval"] = {
        "lower": 0.99,
        "upper": 0.999,
        "confidence_level": 0.95,
        "method": "illustrative interval",
    }

    _validator().validate(report)


def test_normalized_estimate_requires_conversion_provenance():
    report = _example()
    estimate = report["routes"][0]["estimates"][0]
    estimate["normalized"] = {"value": 0.995, "unit": "fraction"}

    assert not _validator().is_valid(report)

    estimate["normalization"] = {
        "method": "identity",
        "reference": None,
        "assumptions": [],
    }
    _validator().validate(report)


def test_non_comparable_routes_cannot_claim_a_break_even_point():
    report = _example()
    report["decision"]["comparisons"][0]["break_even"] = {
        "value": 42,
        "unit": "microseconds",
    }

    assert not _validator().is_valid(report)
