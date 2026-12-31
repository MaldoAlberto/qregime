"""What the IBM Nighthawk r2 memory results mean for a real circuit.

Reads ibm_nighthawk_2026_results.json (written by ibm_nighthawk_2026.py) and
runs qregime's fault-tolerance estimators for the paper's flagship circuit
(16 logical qubits) at the Nighthawk two-qubit error rate, for two T-counts:
3,930 (pyzx's count, one T per rotation, kept to compare with older results)
and 66,313 (rotations synthesized, qregime.synthesis). Surface-code models:

  qregime_si1000      qregime's default superconducting model: SI1000 noise,
                      threshold fitted with Deltakit (p_th ~0.40%).
  deltakit_median     the calibration-derived Deltakit model of
                      ibm_nighthawk_2026.py (median calibration, echo).
  measured_ml         errors per round and Lambdas measured on hardware
                      (arXiv:2610.23840, Z and X memory, exact ML decoding).
  measured_ml_low/high  the same with both Lambdas at the low or high end of
                      their published intervals.

Except for SI1000, a model is an error per round in each memory basis,
eps(d) = eps(3) * Lambda ** (-(d - 3) / 2), and a logical qubit fails over d
rounds with probability d * (eps_Z(d) + eps_X(d)), a union bound. That curve
is used directly. An earlier version fitted it to A * (p / p_th) ** ((d+1)/2),
which was off by up to 2.3 times, and counted the Z basis only. The estimators
charge that rate to every tile, routing and factories included, for the whole
schedule (resources.code_points).

The measured rows extrapolate from d = 3..6 with the other distance fixed at
3. The paper reports lower Lambdas at other distance 5 (1.37 in Z, 1.03 in X)
and a weaker distance advantage over long memories, so read them as
optimistic bounds, including measured_ml_low.

    python research/case_studies/ibm_nighthawk_2026_projection.py
"""
from __future__ import annotations

import contextlib
import json
import os
from unittest import mock

import qregime
from qregime import partial_qec, resources

HERE = os.path.dirname(os.path.abspath(__file__))
N_LOGICAL = 16
TCOUNTS = (3930, 66313)  # pyzx's count; after rotation synthesis
ERROR_BUDGET = 1e-2
P_2Q = 1.6e-3          # Nighthawk r2 median CZ error, day 2 (Table 1)
P_DEPOLARIZING = resources.stim_error_rate(P_2Q)  # as the SI1000 fit uses it
BUDGETS = (10_000, 100_000, 1_000_000)


def memory_model(*bases: tuple[float, float]):
    """Failure rate of a logical qubit over d rounds from (eps3, Lambda) per basis."""
    def failure(d, *_):
        return min(1.0, sum(d * eps3 * lam ** (-(d - 3) / 2) for eps3, lam in bases))
    return failure


def models() -> dict:
    with open(os.path.join(HERE, "ibm_nighthawk_2026_results.json")) as f:
        sim = json.load(f)
    base = next(r for r in sim["scale_scan"] if r["scale"] == 1.0)
    z, x = sim["measured"]["Z"], sim["measured"]["X"]
    si1000 = resources._load_fit("si1000")
    fitted = resources.logical_failure_rate  # bound now: patched() replaces the name

    def measured(pick):
        return memory_model(*((b["eps"]["3"], pick(b)) for b in (z, x)))

    return {
        "qregime_si1000": lambda d, *_: fitted(d, P_DEPOLARIZING, si1000),
        # Only the Z memory was scanned; X is assumed equal, as in qregime.
        "deltakit_median": memory_model(*[(base["eps_d3"], base["lambda"])] * 2),
        "measured_ml": measured(lambda b: b["lambda"]),
        "measured_ml_low": measured(lambda b: b["lambda_ci"][0]),
        "measured_ml_high": measured(lambda b: b["lambda_ci"][1]),
    }


def patched(failure):
    """Replace the package's failure rate by ``failure``. Every model here is
    below threshold, which is all the estimators read from the fit then."""
    fit = {"A": 1.0, "p_th": 1.0, "p_th_stderr": 0.0, "chi2_per_dof": float("nan")}
    stack = contextlib.ExitStack()
    for target, name, value in ((resources, "_load_fit", lambda *_a, **_k: fit),
                                (partial_qec, "_load_fit", lambda *_a, **_k: fit),
                                (resources, "logical_failure_rate", failure)):
        stack.enter_context(mock.patch.object(target, name, value))
    return stack


def distance_needed(tcount: int) -> dict | None:
    """Cheapest layout whose logical errors alone fit the error budget. Call it inside ``patched``."""
    return min((r for r in resources.code_points(N_LOGICAL, tcount, P_DEPOLARIZING, {})
                if r["failure_bound"] - r["distillation_error_total"] <= ERROR_BUDGET),
               key=lambda r: r["cost_qubits"], default=None)


def half_success(tcount: int) -> dict | None:
    """Cheapest layout with a 50% circuit success. Call it inside ``patched``."""
    best = min((r for r in resources.code_points(N_LOGICAL, tcount, P_DEPOLARIZING, {})
                if r["reliability"] >= 0.5), key=lambda r: r["cost_qubits"], default=None)
    return best and {k: best[k] for k in ("d", "cost_qubits", "reliability")}


def reliability_by_distance(failure, tcount: int, distances) -> list[float]:
    """Best circuit success probability at each distance, over all layouts."""
    with patched(failure):
        points = list(resources.code_points(N_LOGICAL, tcount, P_DEPOLARIZING, {},
                                            max(distances)))
    return [max(r["reliability"] for r in points if r["d"] == d) for d in distances]


def project(failure, tcount: int) -> dict:
    with patched(failure):
        needed, half = distance_needed(tcount), half_success(tcount)
        ftqc = qregime.estimate_ftqc(N_LOGICAL, tcount, P_DEPOLARIZING, error_budget=ERROR_BUDGET)
        budget = {b: qregime.best_within_budget(N_LOGICAL, tcount, P_DEPOLARIZING, b)
                  for b in BUDGETS}
    return {"ftqc": {k: ftqc.get(k) for k in ("feasible", "codeDistance", "physicalQubits",
                                               "physicalQubitsForFactories", "factoryProtocol",
                                               "dataBlock", "reason")},
            "distance_needed": needed["d"] if needed else None,
            "data_qubits_at_distance_needed": needed["data_qubits"] if needed else None,
            "half_success": half, "best_within_budget": budget}


def compute() -> dict:
    curves = models()
    return {"n_logical": N_LOGICAL, "p_2q": P_2Q, "p_depolarizing": P_DEPOLARIZING, "error_budget": ERROR_BUDGET,
            "failure_rate_per_d_rounds": {
                name: {str(d): f(d) for d in (3, 11, 27, 51)} for name, f in curves.items()},
            "tcounts": {str(t): {name: project(f, t) for name, f in curves.items()}
                        for t in TCOUNTS}}


def main():
    out = compute()
    for tcount, rows in out["tcounts"].items():
        print(f"T-count {int(tcount):,}")
        for name, res in rows.items():
            f = res["ftqc"]
            print(f"  {name:17s} "
                  + (f"FTQC d={f['codeDistance']}, {f['physicalQubits']:,} qubits"
                     if f["feasible"] else
                     f"FTQC infeasible; logical errors need d={res['distance_needed']}, "
                     f"{res['data_qubits_at_distance_needed'] or 0:,} data qubits"))
            for b, r in res["best_within_budget"].items():
                print(f"      budget {b:>9,}: " + (
                    f"d={r['code_distance']}, reliability {r['reliability']:.3g}"
                    if r["realizable"] else f"not realizable: {r['reason']}"))
    path = os.path.join(HERE, "ibm_nighthawk_2026_projection.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
