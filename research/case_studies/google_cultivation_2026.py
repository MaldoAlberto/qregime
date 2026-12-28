"""Case study: magic state cultivation on Google Willow (arXiv:2512.13908;
Science, 15 Oct 2026).

Rosenfeld, Gidney, Satzinger et al. grew |T> states in a distance-3 color code
on Willow (105 qubits; 12-14 used for cultivation) and bounded the logical
error at 1(1)e-4, retaining 8% of attempts. Simulations in the paper use
SI1000 noise with p = 2.3e-3, and the error is expected to scale as p^3.
A distance-5 graft into a surface-code-compatible encoding (54 qubits)
performed worse than simulated, which the paper attributes possibly to
leakage, not included in its noise model.

This script asks:

  1. qregime: is a 1e-4 T state good enough for a real circuit, the paper's
     flagship (16 logical qubits; T-count 66,313 after synthesizing its
     rotations, 3,930 in pyzx's count)? If not, what physical error rate
     would cultivation need (p^3 scaling), and what does adding one 15-to-1
     distillation round on cultivated inputs buy?
  2. How do published simulated cultivation points compare, and what does
     replacing the distillation factory with one cultivation patch save?
  3. Deltakit: how much can leakage degrade a distance-5 surface-code memory
     at the paper's simulated noise strength (SI1000, p = 2.3e-3)? Deltakit's
     SI1000Noise has a leakage parameter pL (arXiv:2411.10343).

    pip install 'qregime[deltakit] @ git+https://github.com/MaldoAlberto/qregime.git'
    python research/case_studies/google_cultivation_2026.py   # writes google_cultivation_2026_results.json

The leakage scan is the only part that needs Deltakit and does not depend on
the circuit. --keep-leakage recomputes the rest and keeps the stored scan.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from unittest import mock
import warnings

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "qec"))

import qregime
from qregime import resources

# arXiv:2512.13908 (read in the HTML version)
T_ERROR_MEASURED = 1e-4        # upper bound, 1(1)e-4
KEEP_FRACTION = 0.08           # "retaining 8% of attempts"
P_SIM = 2.3e-3                 # SI1000 strength used for the cultivation simulations
CULTIVATION_QUBITS = 14        # qubits used in the cultivation experiment (Fig. 3)
INJECTION_ONLY_ERROR = 4.4e-3  # "4.4(2)e-3" without cultivation

# qregime's flagship circuit: 16 logical qubits. T-count in pyzx's count (one T
# per rotation, kept to compare with older results) and after synthesis.
N_LOGICAL, TCOUNTS = 16, (3930, 66313)
ERROR_BUDGET = 1e-2
RELIABILITY_TARGET = 0.5       # qregime's default for partial QEC
D_SEARCH = 401                 # the estimators stop at d=51; this search goes on

# Cultivated T states: (output error, p, noise, fraction of attempts discarded).
# "simulated" means simulated with a stand-in for the T state; see each paper.
CULTIVATION_POINTS = {
    "willow_measured": {
        "error": T_ERROR_MEASURED, "discard": 1 - KEEP_FRACTION,
        "source": "arXiv:2512.13908, measured upper bound, before growing to a large code"},
    "simulated_si1000_f3": {
        "error": 2.66e-6, "qubit_rounds": 9.99e3,
        "source": "arXiv:2611.41716 App. F, SI1000 p=1e-3, fault distance 3, final distance 15"},
    "simulated_depolarizing_f3": {
        "error": 3e-6, "discard": 0.80,
        "source": "arXiv:2409.17595 Fig. 2, uniform depolarizing p=1e-3, end to end"},
    "simulated_depolarizing_f5": {
        "error": 2e-9, "discard": 0.99,
        "source": "arXiv:2409.17595 Fig. 2, uniform depolarizing p=1e-3, end to end"},
}
P_CULTIVATION_SIM = 1e-3
LEAKAGE_SCAN = (0.0, 1e-4, 3e-4, 1e-3, 2.3e-3)


def distance_needed(tcount: int, p: float) -> dict | None:
    """Cheapest layout whose logical errors alone fit the 1% budget."""
    fit = resources._load_fit("si1000")
    return min((r for r in resources.code_points(N_LOGICAL, tcount, p, fit, D_SEARCH)
                if r["failure_bound"] - r["distillation_error_total"] <= ERROR_BUDGET),
               key=lambda r: r["cost_qubits"], default=None)


def t_state_analysis(tcount: int) -> dict:
    """What T-state error does the flagship circuit need, and what would it take?"""
    needed = ERROR_BUDGET / tcount  # whole budget spent on T states (optimistic)
    # p^3 scaling anchored at the measured bound (an upper bound, so the
    # p it implies is conservative)
    p_needed = P_SIM * (needed / T_ERROR_MEASURED) ** (1 / 3)
    # one 15-to-1 round on cultivated inputs: output error ~ 35 eps_in^3
    distilled = 35 * T_ERROR_MEASURED ** 3
    ftqc = qregime.estimate_ftqc(N_LOGICAL, tcount, P_SIM, error_budget=ERROR_BUDGET,
                                 noise_model="si1000")
    needed_layout = distance_needed(tcount, P_SIM)
    return {
        "t_error_needed_for_1pct_budget": needed,
        "gap_factor_vs_measured": T_ERROR_MEASURED / needed,
        "circuit_success_from_T_errors_alone": {
            name: (1 - point["error"]) ** tcount for name, point in CULTIVATION_POINTS.items()},
        "p_needed_for_cultivation_alone_p3_scaling": p_needed,
        "one_15to1_round_on_cultivated_inputs_error": distilled,
        "one_15to1_round_total_over_circuit": distilled * tcount,
        "attempts_per_accepted_state": 1 / KEEP_FRACTION,
        "cultivation_qubits": CULTIVATION_QUBITS,
        "qregime_ftqc_at_p_sim_si1000": {
            k: ftqc.get(k) for k in ("feasible", "codeDistance", "physicalQubits",
                                     "physicalQubitsForFactories", "factoryProtocol", "reason")},
        "distance_needed_at_p_sim": needed_layout["d"] if needed_layout else None,
        "data_qubits_at_distance_needed":
            needed_layout["data_qubits"] if needed_layout else None,
    }


class Cultivation:
    """A cultivation patch in place of a factory: one tile. The time per state
    is the paper's cost per accepted state (qubit-rounds, retries included) on
    one patch at its final distance of 15."""
    name, tiles = "cultivation", 1

    def __init__(self, point):
        self.point = point

    def output_error(self, _p):
        return self.point["error"]

    def cycles_per_state(self, _p):
        return self.point["qubit_rounds"] / (resources.physical_qubits_per_logical(15) * 15)


def cultivation_instead_of_distillation(tcount: int) -> dict:
    """Cheapest partial QEC at p = 1e-3 (SI1000) with each source of T states,
    one source at a time, under the package's own schedule and layouts."""
    fit = resources._load_fit("si1000")
    sources = (*resources.DISTILLATION_PROTOCOLS,
               Cultivation(CULTIVATION_POINTS["simulated_si1000_f3"]))
    out = {}
    for source in sources:
        t_error = source.output_error(P_CULTIVATION_SIM)
        row = {"tiles": source.tiles, "t_error": t_error,
               "success_from_T_errors_alone": (1 - t_error) ** tcount}
        with mock.patch.object(resources, "DISTILLATION_PROTOCOLS", (source,)):
            points = list(resources.code_points(N_LOGICAL, tcount, P_CULTIVATION_SIM, fit))
        for goal, target in (("reliability_50pct", RELIABILITY_TARGET),
                             ("reliability_99pct", 1 - ERROR_BUDGET)):
            best = min((r for r in points if r["reliability"] >= target),
                       key=lambda r: r["cost_qubits"], default=None)
            row[goal] = best and {
                "d": best["d"], "data_block": best["data_block"],
                "reliability": best["reliability"], "source_qubits": best["factory_qubits"],
                "qubits": best["cost_qubits"]}
        out[source.name] = row
    return out


def leakage_scan() -> list[dict]:
    from deltakit.explorer.qpu import SI1000Noise
    from fit_threshold_deltakit import measure_circuit, memory_circuit

    rows = []
    t0 = time.time()
    for pl in LEAKAGE_SCAN:
        m = measure_circuit(memory_circuit(5, SI1000Noise(p=P_SIM, pL=pl)))
        rows.append({"pL": pl, **m})
        print(f"  d=5 SI1000 p={P_SIM}  pL={pl:.1e}  p_L={m['p_L']:.4f} "
              f"+/- {m['stderr']:.4f}   ({time.time() - t0:.0f} s)", flush=True)
    base = rows[0]["p_L"]
    for r in rows:
        r["factor_vs_no_leakage"] = r["p_L"] / base
    return rows


def compute() -> dict:
    """Everything except the Deltakit leakage scan."""
    return {"source": "arXiv:2512.13908 (Science, 15 Oct 2026)",
            "inputs": {"t_error_measured": T_ERROR_MEASURED, "keep_fraction": KEEP_FRACTION,
                       "p_sim_si1000": P_SIM, "n_logical": N_LOGICAL,
                       "tcounts": list(TCOUNTS), "error_budget": ERROR_BUDGET,
                       "cultivation_points": CULTIVATION_POINTS},
            "t_state": {str(t): t_state_analysis(t) for t in TCOUNTS},
            "cultivation_instead_of_distillation": {
                str(t): cultivation_instead_of_distillation(t) for t in TCOUNTS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep-leakage", action="store_true",
                        help="keep the stored leakage scan instead of rerunning Deltakit")
    keep_leakage = parser.parse_args().keep_leakage
    path = os.path.join(HERE, "google_cultivation_2026_results.json")
    out = compute()
    print(json.dumps({k: out[k] for k in ("t_state", "cultivation_instead_of_distillation")},
                     indent=1))
    if keep_leakage:
        with open(path) as f:
            out["leakage_scan"] = json.load(f)["leakage_scan"]
    else:
        print("Deltakit leakage scan (distance-5 surface-code memory, 5 rounds):")
        out["leakage_scan"] = leakage_scan()
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
