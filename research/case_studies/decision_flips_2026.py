"""How often does a measured error suppression change the decision?

Every QASMBench circuit with T gates that qregime can read (benchmark_counts.json)
is decided on five processors and three qubit budgets, changing only the model
of the logical error:

  fit        qregime's SI1000 fit at the chip's two-qubit error (the default)
  one_pct    Azure's constants, threshold 1%, at the same error
  measured   the published error suppression of that chip (MeasuredMemory)
  low, high  the same at both ends of its 95% interval

The rule is qregime's: the cheapest option that meets a 50% success within the
budget. The largest budget is also decided with targets of 10% and 90%
("sensitivity" in the results). QEM's reliability is (1 - p)^(two-qubit gates), the same under every
model; it ignores routing, idling and readout, so it favors QEM.

    python research/case_studies/decision_flips_2026.py        # seconds

Writes decision_flips_2026_results.json.
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
import statistics

from qregime import resources
from qregime.resources import MeasuredMemory
from qregime.synthesis import DEFAULT_SYNTHESIS_ERROR

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "decision_flips_2026_results.json")
BUDGETS = (10_000, 100_000, 1_000_000)
TARGET, ERROR_BUDGET = 0.5, 0.01
TARGETS = (0.1, 0.5, 0.9)
ONE_PCT = {"A": 0.03 / 2, "p_th": 0.01}   # qregime doubles A for the two bases

#: p, then Lambda and its 95% interval, logical error per round, its distance.
#: Sources in published_lambda_2026.py. Published one-sigma errors are doubled.
CHIPS = {
    "google_willow": (1.25 * 3.3e-3, 2.14, (2.10, 2.18), 1.43e-3, 7),
    "ibm_nighthawk": (1.25 * 1.6e-3, math.sqrt(1.68 * 1.85),
                      (math.sqrt(1.57 * 1.71), math.sqrt(1.81 * 2.00)),
                      (5.26e-3 + 5.23e-3) / 2, 3),
    "ustc_zuchongzhi": (1.25 * 5.43e-3, 1.40, (1.28, 1.52), 7.83e-3, 7),
    "google_sycamore": (6.05e-3, 3.028 / 2.914, (1.02, 1.06), 2.914e-2, 5),
    "harvard_atoms": (1.25 * 5e-3, 2.14, (1.88, 2.40), 6.2e-3, 5),
}


def models(chip):
    p, lam, (low, high), eps, d = CHIPS[chip]
    return {"fit": resources._load_fit("si1000"), "one_pct": ONE_PCT,
            **{k: resources._load_fit(MeasuredMemory(v, eps, d))
               for k, v in (("measured", lam), ("low", low), ("high", high))}}


def qec_costs(circuit, p, fit, target=TARGET):
    """Cheapest partial-QEC and FTQC points, with no qubit budget."""
    return qec_costs_by_target(circuit, p, fit, (target,))[target]


def qec_costs_by_target(circuit, p, fit, targets=TARGETS):
    if resources.error_over_threshold(p, fit) >= 1:
        return {t: {"partial": None, "full": None} for t in targets}
    synthesis = 2 * DEFAULT_SYNTHESIS_ERROR if circuit["rotations"] else 0.0
    points = list(resources.code_points(circuit["n"], circuit["t"], p, fit))

    def cheapest(ok):
        best = min(filter(ok, points), key=lambda c: c["cost_qubits"], default=None)
        return best and {"d": best["d"], "qubits": best["cost_qubits"]}
    full = cheapest(lambda c: c["failure_bound"] <= ERROR_BUDGET - synthesis)
    return {t: {"partial": cheapest(lambda c: c["reliability"] >= t + synthesis), "full": full}
            for t in targets}


def decide(circuit, p, costs, budget, target=TARGET):
    options = []
    if (1 - p) ** circuit["two_qubit"] >= target and circuit["n"] <= budget:
        options.append((circuit["n"], 2, "QEM"))
    for rank, (key, name) in enumerate((("full", "FTQC"), ("partial", "PARTIAL_QEC"))):
        if costs[key] and costs[key]["qubits"] <= budget:
            options.append((costs[key]["qubits"], rank, name))
    return min(options)[2] if options else "GAP"


def family(name):
    return re.sub(r"_n\d+.*$|_N\d+.*$", "", name.split("/")[1]).lower()


def main():
    with open(os.path.join(HERE, "benchmark_counts.json")) as f:
        circuits = {k: c for k, c in json.load(f)["circuits"].items() if c["t"]}
    out = {"circuits": len(circuits), "families": len({family(k) for k in circuits}),
           "budgets": BUDGETS, "chips": {}}
    print(out["circuits"], "circuits with T gates,", out["families"], "families")
    for chip, (p, *_rest) in CHIPS.items():
        fits = models(chip)
        rows, at_target = {}, {t: [] for t in TARGETS}
        for name, c in circuits.items():
            by_target = {m: qec_costs_by_target(c, p, fit) for m, fit in fits.items()}
            for t, decided in at_target.items():
                decided.append({m: decide(c, p, by_target[m][t], BUDGETS[-1], t) for m in fits})
            costs = {m: by_target[m][TARGET] for m in fits}
            rows[name] = {"costs": costs, "decisions": {
                m: [decide(c, p, costs[m], b) for b in BUDGETS] for m in fits}}
        summary = {}
        for i, b in enumerate(BUDGETS):
            count = {m: dict(collections.Counter(r["decisions"][m][i] for r in rows.values()))
                     for m in fits}
            flips = {m: collections.Counter(
                f"{r['decisions'][m][i]} -> {r['decisions']['measured'][i]}" for r in rows.values()
                if r["decisions"][m][i] != r["decisions"]["measured"][i]) for m in fits}
            summary[b] = {
                "decisions": count, "changes_to_measured": {m: dict(v) for m, v in flips.items()},
                "families_changed_from_fit": len({
                    family(k) for k, r in rows.items()
                    if r["decisions"]["fit"][i] != r["decisions"]["measured"][i]})}
            print(f"\n{chip} budget {b:,}")
            for m in fits:
                print(f"  {m:9s}{count[m]}  changes to measured: {dict(flips[m])}")
        ratios = {m: [r["costs"][m]["partial"]["qubits"] / r["costs"]["measured"]["partial"]["qubits"]
                      for r in rows.values()
                      if r["costs"][m]["partial"] and r["costs"]["measured"]["partial"]]
                  for m in ("fit", "one_pct")}
        summary["partial_cost_over_measured"] = {
            m: {"median": statistics.median(v), "min": min(v), "max": max(v), "circuits": len(v)}
            for m, v in ratios.items() if v}
        print("  partial cost / measured:", summary["partial_cost_over_measured"])
        sensitivity = {t: {
            "need": sum(d["fit"] != "QEM" for d in decided),
            "solved": {m: sum(d[m] not in ("QEM", "GAP") for d in decided) for m in fits},
            "changed": {m: sum(d[m] != d["measured"] for d in decided) for m in ("fit", "one_pct")}}
            for t, decided in at_target.items()}
        print("  by target:", sensitivity)
        out["chips"][chip] = {"p": p, "summary": summary, "sensitivity": sensitivity, "rows": rows}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
