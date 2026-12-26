"""
partial_qec_sweep.py -- first attempt at filling the GAP that
`regime_decision.py` reports explicitly (neither QEM nor full FTQC meets the
constraint, for circuits such as `shor_like_sequential.qasm`) instead of only
pointing it out.

THE IDEA, in simple terms: this project's FTQC estimator
(`open_resource_estimator.py`) can ONLY solve "give me the smallest distance d
that makes the logical error almost zero" (`solve_min_distance()`, with a very
strict error target split among tcount gates). That is the FULL surface code
-- the expensive end. The other end that already exists (QEM) is "no code at
all" -- zero overhead, but no protection.

What is missing -- PARTIAL QEC -- is the middle ground: a SMALL-distance code
that does not suppress the error to fully fault-tolerant levels, but DOES
reduce the logical error below the raw physical error, at a much lower qubit
cost than the full distance. The pieces to compute it ALREADY EXIST in the
project -- `physical_qubits_per_logical(d)` and
`predicted_logical_error_rate(d, p_phys, fit)`, both already validated against
Stim+PyMatching -- they had just never been used to SWEEP d from below instead
of solving for a single target d.

METHOD: for each ODD d from 3 to d_max, compute:
  cost(d)         = data qubits (already validated formula) + Litinski
                    factory qubits AT THE SAME d (declared: using the same d
                    for data and factory is a simplification; in principle
                    they could differ, see the limitation below)
  p_logical(d)    = logical error rate predicted by OUR OWN fit
                    (Stim+PyMatching), not a number from a paper
  reliability(d)  = (1 - p_logical(d))^tcount -- probability that NONE of the
                    tcount error-prone operations fails, the same
                    simplification of an "error budget split equally among
                    tcount gates" that `open_resource_estimator.py` already
                    declares

The LOWEST-COST d that reaches reliability >= epsilon is reported (equivalent
to the smallest d, because the cost grows monotonically with d). If NO d in
the swept range does, it is reported explicitly that not even partial QEC
closes the gap with this model -- again, no answer is forced.

DECLARED LIMITATION (important, with the same honesty as the rest of the
project): this is NOT a model of a real, published partial-QEC scheme (small
concatenated codes, subsystem codes, cat/GKP-type bosonic qubits) -- it is an
EXTRAPOLATION of the same surface-code model already used and validated for
full FTQC, evaluated at smaller distances than it was designed to operate at.
Our own fit (A, p_th) was calibrated with Stim+PyMatching over the same range
of d already used for full FTQC (see `fit_own_threshold_model.py`); it has not
been checked separately that the formula stays accurate at small distances
(d=3,5) outside that calibration range -- the result is reported anyway, but
with this explicit warning, instead of appearing more certain than it is.
"""
from open_resource_estimator import (
    physical_qubits_per_logical, predicted_logical_error_rate,
    litinski_15to1_factory_qubits, _load_fit,
)


def sweep_partial_qec(num_logical_qubits: int, tcount: int, p_phys: float,
                       reliability_target: float, physical_qubit_budget: int,
                       d_max: int = 51, verbose: bool = True) -> dict:
    fit = _load_fit()
    if p_phys >= fit["p_th"]:
        return {"feasible": False, "reason": f"p_physical ({p_phys}) >= fitted threshold "
                f"({fit['p_th']:.4f}) -- no distance helps, for partial or full QEC"}

    rows = []
    chosen = None
    d = 3
    while d <= d_max:
        data_qubits = num_logical_qubits * physical_qubits_per_logical(d)
        factory_qubits = litinski_15to1_factory_qubits(d)
        cost = data_qubits + factory_qubits
        p_logical = predicted_logical_error_rate(d, p_phys, fit)
        reliability = (1 - p_logical) ** tcount
        rows.append({"d": d, "cost_qubits": cost, "p_logical_per_gate": p_logical,
                      "reliability": reliability})
        if chosen is None and reliability >= reliability_target and cost <= physical_qubit_budget:
            chosen = rows[-1]
        d += 2

    if verbose:
        print(f"  Distance sweep (n={num_logical_qubits}, tcount={tcount}, p_phys={p_phys}):")
        for r in rows[:8]:
            print(f"    d={r['d']:3d}  cost={r['cost_qubits']:>8,}  "
                  f"p_logical/gate={r['p_logical_per_gate']:.2e}  "
                  f"reliability~{r['reliability']*100:6.2f}%")
        if len(rows) > 8:
            print(f"    ... ({len(rows)-8} more values of d, up to d={d_max})")

    if chosen:
        result = {"feasible": True, "chosen_d": chosen["d"], "cost_qubits": chosen["cost_qubits"],
                   "reliability": chosen["reliability"],
                   "reduction_vs_full_ftqc_note": "see estimate_open_ftqc_with_factories() for the fully fault-tolerant d of the same circuit"}
        if verbose:
            print(f"  -> PARTIAL QEC FEASIBLE: d={chosen['d']}, cost={chosen['cost_qubits']:,} qubits, "
                  f"reliability~{chosen['reliability']*100:.2f}% (target={reliability_target*100:.0f}%, "
                  f"budget={physical_qubit_budget:,})")
    else:
        best = max(rows, key=lambda r: r["reliability"]) if rows else None
        result = {"feasible": False,
                   "reason": "no distance in the swept range reaches the reliability target within the budget",
                   "best_attempt": best}
        if verbose:
            print(f"  -> PARTIAL QEC DOES NOT CLOSE THE GAP with this model. Best attempt: "
                  f"d={best['d']}, cost={best['cost_qubits']:,}, reliability~{best['reliability']*100:.2f}%")
    return result


_CONFIDENCE_QUARTILE_LABELS = [
    (0.25, "LOW confidence (quartile 1, 0-25%) -- not usable as is, not even for exploration"),
    (0.50, "LOW-MODERATE confidence (quartile 2, 25-50%) -- exploratory, not fault tolerant"),
    (0.75, "MODERATE confidence (quartile 3, 50-75%) -- usable with care for non-critical results"),
    (1.01, "HIGH confidence (quartile 4, 75-100%) -- close to full fault tolerance"),
]


def best_feasible_within_hard_budget(num_logical_qubits: int, tcount: int, p_phys: float,
                                      physical_qubit_budget: int, d_max: int = 51,
                                      verbose: bool = True) -> dict:
    """Unlike `sweep_partial_qec` (which requires a reliability threshold AND
    a budget, and fails if no combination meets both), this function answers
    a different and more honest question when the budget is hard and
    non-negotiable (e.g. "these are the physical qubits there are, period"):
    of ALL the `d` that actually fit in the budget (with no reliability
    threshold required up front), which one has the BEST possible
    reliability? And instead of declaring a binary "not enough", it reports
    the confidence QUARTILE that best realizable point falls in -- a
    quantified and honest answer ("it is not fault tolerant, but it is in
    confidence quartile X") instead of a single pass/fail bit."""
    fit = _load_fit()
    if p_phys >= fit["p_th"]:
        return {"realizable": False, "reason": f"p_phys >= fitted threshold ({fit['p_th']:.4f})"}

    best = None
    d = 3
    while d <= d_max:
        data_qubits = num_logical_qubits * physical_qubits_per_logical(d)
        factory_qubits = litinski_15to1_factory_qubits(d)
        cost = data_qubits + factory_qubits
        if cost > physical_qubit_budget:
            break  # cost grows monotonically with d -- once it no longer fits, it never fits again
        p_logical = predicted_logical_error_rate(d, p_phys, fit)
        reliability = (1 - p_logical) ** tcount
        best = {"d": d, "cost_qubits": cost, "reliability": reliability}
        d += 2

    if best is None:
        result = {"realizable": False,
                   "reason": f"not even d=3 (the smallest real code) fits in the budget of "
                             f"{physical_qubit_budget:,} qubits -- the budget is too small for "
                             f"ANY surface code on {num_logical_qubits} logical qubits, "
                             f"whatever the distance"}
        if verbose:
            print(f"  -> NO REALIZABLE: {result['reason']}")
        return result

    quartile_label = next(lbl for cutoff, lbl in _CONFIDENCE_QUARTILE_LABELS if best["reliability"] < cutoff)
    result = {
        "realizable": True, "chosen_d": best["d"], "cost_qubits": best["cost_qubits"],
        "reliability": best["reliability"], "confidence_quartile": quartile_label,
        "declared_honestly": "this is NOT fault tolerance -- it is the best point the budget "
                              "allows, reported with its real confidence level, not rounded up",
    }
    if verbose:
        print(f"  Best realizable d within {physical_qubit_budget:,} qubits: d={best['d']} "
              f"(cost={best['cost_qubits']:,}), reliability~{best['reliability']*100:.2f}%")
        print(f"  -> {quartile_label}")
    return result


if __name__ == "__main__":
    print("This project's flagship circuit (the gap that regime_decision.py reported as unsolved):\n")
    r = sweep_partial_qec(num_logical_qubits=16, tcount=3930, p_phys=0.0032,
                           reliability_target=0.5, physical_qubit_budget=1121)
    print(f"\nResult: {r}")
