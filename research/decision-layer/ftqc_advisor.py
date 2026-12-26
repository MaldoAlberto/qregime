"""
Stage 4 of the pipeline: given a circuit's metric profile (post-ZX,
post-layout), recommend an error-protection strategy.

IMPORTANT (honesty): the cost formulas used here are ILLUSTRATIVE PROXIES for
the qualitative scaling laws known in the literature -- they are not resource
estimates calibrated against a real noise model or a specific QEC code. They
serve to rank the three strategies relative to each other for a given circuit
profile, not to predict a real number of qubits or runtime. Any serious use of
these numbers requires replacing the constants with calibrated parameters of
the target hardware (physical error rate, chosen QEC code, distillation
protocol).

Scaling laws the proxies are based on (see the earlier research-idea report,
section 2.1 and its references):
  - QEM: the sampling overhead grows EXPONENTIALLY with circuit depth.
  - FTQC / magic-state distillation: the overhead grows roughly LINEARLY with
    the T-count (more precisely, with the T-count after ZX reduction, which is
    the figure that really matters).
  - QEC (rotated surface code): the physical-qubit overhead per logical qubit
    scales as (2d-1)^2 with the code distance d.
"""

from dataclasses import dataclass, field


@dataclass
class CircuitProfile:
    num_logical_qubits: int
    total_depth: int
    two_qubit_depth: int
    tcount: int
    two_qubit_count: int
    ancillas_routing: int = 0


@dataclass
class HardwareBudget:
    available_physical_qubits: int
    # depth above which the QEM sampling overhead is considered "high" in this
    # proxy (illustrative threshold, not calibrated)
    qem_depth_scale: float = 20.0
    # T gates per unit of distillation overhead in this proxy
    ftqc_tgate_scale: float = 15.0
    # surface-code distances to evaluate
    candidate_code_distances: tuple = (3, 5, 7)


def surface_code_overhead(num_logical_qubits: int, distance: int) -> int:
    """Approximate physical qubits for a rotated surface code of distance d."""
    return num_logical_qubits * (2 * distance - 1) ** 2


def qem_cost_proxy(profile: CircuitProfile, budget: HardwareBudget) -> float:
    """Dimensionless proxy for the QEM sampling overhead (grows exponentially with depth)."""
    return 2 ** (profile.total_depth / budget.qem_depth_scale)


def ftqc_cost_proxy(profile: CircuitProfile, budget: HardwareBudget, distance: int) -> float:
    """Dimensionless proxy for the full FTQC cost: QEC overhead + distillation."""
    qec_overhead = surface_code_overhead(profile.num_logical_qubits, distance) / profile.num_logical_qubits
    distillation_overhead = 1.0 + profile.tcount / budget.ftqc_tgate_scale
    return qec_overhead * distillation_overhead


def hybrid_eft_cost_proxy(profile: CircuitProfile, budget: HardwareBudget, distance: int) -> float:
    """
    Proxy for the EFT hybrid: QEC only for the Clifford part (cheap,
    transversal) + QEM only for the residual T-count (not for the whole depth, as
    in pure QEM) -- it reflects the central idea of the EFT works cited in the
    earlier report.
    """
    qec_overhead = surface_code_overhead(profile.num_logical_qubits, distance) / profile.num_logical_qubits
    residual_qem_overhead = 2 ** (profile.tcount / budget.qem_depth_scale)
    return qec_overhead * 0.5 + residual_qem_overhead  # transversal QEC ~ half the cost of full distillation


def recommend_strategy(profile: CircuitProfile, budget: HardwareBudget,
                        qem_cost_override: float = None) -> dict:
    """
    qem_cost_override: if given (e.g. 1/real_fidelity measured on a real
    backend), it replaces the illustrative QEM cost proxy with a number informed
    by real data -- see case_study.py, which computes the real fidelity of a
    circuit transpiled to a specific backend and passes it here instead of letting
    the generic proxy decide blindly.
    """
    feasible_distances = [
        d for d in budget.candidate_code_distances
        if surface_code_overhead(profile.num_logical_qubits, d) <= budget.available_physical_qubits
    ]

    if not feasible_distances:
        return {
            "recommendation": "QEM",
            "reason": (
                f"There is not enough qubit budget for ANY candidate QEC code "
                f"(at least "
                f"{surface_code_overhead(profile.num_logical_qubits, min(budget.candidate_code_distances))} "
                f"physical qubits would be needed for distance {min(budget.candidate_code_distances)}, "
                f"{budget.available_physical_qubits} available). This is a "
                f"hard constraint, not a cost comparison."
            ),
            "costs": None,
        }

    best_distance = min(feasible_distances)  # the cheapest distance that fits the budget

    costs = {
        "QEM": qem_cost_override if qem_cost_override is not None else qem_cost_proxy(profile, budget),
        "FTQC": ftqc_cost_proxy(profile, budget, best_distance),
        "EFT hybrid": hybrid_eft_cost_proxy(profile, budget, best_distance),
    }

    best_strategy = min(costs, key=costs.get)

    reason = (
        f"With feasible code distance d={best_distance}, the lowest cost "
        f"proxy is that of '{best_strategy}'."
    )
    if qem_cost_override is not None:
        reason += " (QEM cost informed by the real fidelity measured on hardware, not by the generic proxy)"

    return {
        "recommendation": best_strategy,
        "reason": reason,
        "costs": costs,
        "code_distance_used": best_distance,
        "feasible_distances": feasible_distances,
    }


def print_recommendation(profile: CircuitProfile, budget: HardwareBudget, result: dict):
    print("Circuit profile:")
    print(f"  logical qubits       : {profile.num_logical_qubits}")
    print(f"  total depth          : {profile.total_depth}")
    print(f"  two-qubit depth      : {profile.two_qubit_depth}")
    print(f"  T-count              : {profile.tcount}")
    print(f"  two-qubit gates      : {profile.two_qubit_count}")
    print(f"  routing ancillas     : {profile.ancillas_routing}")
    print()
    print(f"Available physical qubit budget: {budget.available_physical_qubits}")
    print()

    if result["costs"] is None:
        print(f"Recommendation: {result['recommendation']}")
        print(f"Reason: {result['reason']}")
        return

    print("Cost proxies (dimensionless, NOT calibrated -- see the module docstring):")
    for strategy, cost in sorted(result["costs"].items(), key=lambda kv: kv[1]):
        marker = " <-- recommended" if strategy == result["recommendation"] else ""
        print(f"  {strategy:15s}: {cost:8.2f}{marker}")
    print()
    print(f"Recommendation: {result['recommendation']}")
    print(f"Reason: {result['reason']}")


if __name__ == "__main__":
    # standalone example
    profile = CircuitProfile(
        num_logical_qubits=6, total_depth=86, two_qubit_depth=51,
        tcount=25, two_qubit_count=61, ancillas_routing=4,
    )
    budget = HardwareBudget(available_physical_qubits=500)
    result = recommend_strategy(profile, budget)
    print_recommendation(profile, budget, result)
