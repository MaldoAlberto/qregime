"""
Answers the direct question: AT WHAT POINT can FTQC be applied?

It is not a fixed "yes or no" question -- it is a surface in three variables:
  (1) how good the physical hardware is (p_phys, two-qubit error rate)
  (2) how many physical qubits are available (qubit budget)
  (3) how large the problem to solve is (T-count, which scales with the size
      of the algorithm instance, not only with its type)

This project's 4 ALREADY MEASURED reference circuits are used as real
archetypes (not invented numbers: each archetype's two-qubit-gate/T-count
ratio is the actually measured one), scaled to larger problem sizes (same type
of circuit, more qubits/T-count) -- just as a real QFT or adder grows with the
instance size without changing shape.

For each combination the following are used:
  - Azure QRE (the real one, distillation factories included) for FTQC qubits/runtime
  - the QEM time model already validated in this project (shot_time x 1/fid^2)
  - the "signal vs noise" rule already built in evaluate_circuit.py
"""
import json
import numpy as np

from pipeline_v2 import estimate_with_azure_qre
from case_study import qem_expected_time_to_reliable_answer

TWO_QUBIT_GATE_TIME_S = 50e-9  # same value used throughout the project (custom Azure QRE profile)

# real archetypes: (name, measured num_qubits, measured tcount, measured two_qubit_count)
ARCHETYPES = {
    "QFT (controlled phase)": {"num_qubits": 10, "tcount": 135, "two_qubit_count": 415},
    "Adder Cuccaro (Clifford+T)": {"num_qubits": 18, "tcount": 112, "two_qubit_count": 154},
    "QAOA (dense graph)": {"num_qubits": 17, "tcount": 56, "two_qubit_count": 79},
    "Random (unstructured)": {"num_qubits": 8, "tcount": 117, "two_qubit_count": 350},
}

SCALE_FACTORS = [1, 10, 100, 1000]  # "same type of circuit, problem 1x/10x/100x/1000x larger"
P_PHYS_GRID = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6]  # from current hardware to long-term roadmap goals
QUBIT_BUDGET_GRID = [1_000, 10_000, 100_000, 1_000_000]  # from current devices to public roadmap goals


def qem_time_estimate(two_qubit_count: int, p_phys: float) -> float:
    fidelity = (1 - p_phys) ** two_qubit_count
    shot_time_s = two_qubit_count * TWO_QUBIT_GATE_TIME_S
    if fidelity < 1e-150:
        # underflows to 0 for large circuits/noisy hardware -- this is real, not a
        # bug: it means QEM would need a non-representable number of shots (>1e300),
        # i.e. QEM has ALREADY failed completely at this scale. It is reported as a
        # very large finite ceiling (not inf, so ratios can still be compared) instead
        # of dividing by zero.
        return 1e300
    return qem_expected_time_to_reliable_answer(shot_time_s, fidelity)


def sweep(verbose=True):
    rows = []
    for name, arche in ARCHETYPES.items():
        for scale in SCALE_FACTORS:
            nq = arche["num_qubits"]  # the number of logical qubits of the instance is kept
            # (same logical circuit, e.g. the same fixed-size QFT applied repeatedly, or an
            # instance with more depth/repetitions) -- what scales is the real T-count of a
            # LARGER instance of the same type of problem, and the two-qubit count scales
            # in the same ratio measured on the real reference circuit
            tcount = arche["tcount"] * scale
            two_q = arche["two_qubit_count"] * scale

            qem_t = qem_time_estimate(two_q, p_phys=1e-3)  # fixed reference to report next to the best case

            for p_phys in P_PHYS_GRID:
                qem_t_here = qem_time_estimate(two_q, p_phys)
                azure = estimate_with_azure_qre(num_logical_qubits=nq, tcount=tcount, p_phys=p_phys)
                ftqc_qubits = azure["physicalCounts"]["physicalQubits"]
                ftqc_time_s = azure["physicalCounts"]["runtime"] / 1e9

                for budget in QUBIT_BUDGET_GRID:
                    feasible = ftqc_qubits <= budget
                    faster = ftqc_time_s < qem_t_here
                    ratio = (qem_t_here / ftqc_time_s) if ftqc_time_s > 0 else float("inf")
                    clear_advantage = feasible and faster and ratio > 10

                    rows.append({
                        "archetype": name, "scale": scale, "tcount": tcount,
                        "p_phys": p_phys, "qubit_budget": budget,
                        "ftqc_qubits_needed": ftqc_qubits, "ftqc_time_s": ftqc_time_s,
                        "qem_time_s": qem_t_here, "feasible": feasible, "faster": faster,
                        "ratio_qem_over_ftqc": ratio, "clear_ftqc_advantage": clear_advantage,
                    })

    return rows


def find_crossover_points(rows, verbose=True):
    """For each archetype x scale, the LARGEST p_phys (worst acceptable
    hardware) and the SMALLEST qubit budget (fewest qubits needed) for which there
    is ALREADY a clear FTQC advantage -- that is, the LEAST demanding point on the
    feasibility frontier, not the best possible case."""
    results = {}
    for (archetype, scale) in sorted(set((r["archetype"], r["scale"]) for r in rows),
                                      key=lambda x: (x[0], x[1])):
        subset = [r for r in rows if r["archetype"] == archetype and r["scale"] == scale
                  and r["clear_ftqc_advantage"]]
        if not subset:
            results[(archetype, scale)] = None
            continue
        # the least demanding "entry point": the highest p_phys (worst acceptable
        # hardware) among those that work, and within those, the smallest budget
        best = max(subset, key=lambda r: (r["p_phys"], -r["qubit_budget"]))
        results[(archetype, scale)] = best
    return results


if __name__ == "__main__":
    rows = sweep()
    json.dump(rows, open("ftqc_crossover_sweep_results.json", "w"), indent=2)

    crossovers = find_crossover_points(rows)
    print(f"{'='*100}\nENTRY POINT TO FTQC: the LEAST demanding hardware (highest p_phys,")
    print(f"smallest qubit budget) where there is ALREADY a clear FTQC advantage (feasible + >10x faster)\n{'='*100}")
    for (archetype, scale), best in crossovers.items():
        label = f"{archetype}  (scale x{scale}, T-count={[a for a in ARCHETYPES.values()][0]['tcount']*scale if False else ''})"
        if best is None:
            print(f"\n{archetype} x{scale}: NO combination tried (up to p_physical=1e-6, "
                  f"budget=1,000,000 qubits) reaches a clear FTQC advantage")
        else:
            print(f"\n{archetype} x{scale} (T-count={best['tcount']:,}):")
            print(f"  enters FTQC with a clear advantage from: p_phys <= {best['p_phys']:.0e}  "
                  f"AND  budget >= {best['qubit_budget']:,} physical qubits")
            print(f"  at that point: qubits_needed={best['ftqc_qubits_needed']:,}  "
                  f"tiempo_FTQC={best['ftqc_time_s']:.2e}s  tiempo_QEM={best['qem_time_s']:.2e}s  "
                  f"({best['ratio_qem_over_ftqc']:.0f}x faster)")
