"""
regime_decision.py -- formalizes the QEM vs FTQC decision (with an explicit
notice of the QEC GAP that this project does not solve) as a CONSTRAINED
OPTIMIZATION problem, instead of an ad hoc case-by-case comparison (which is
what `decide_regime()` in `comparative_benchmark_multi.py` did before: it
compared the expected time of QEM vs FTQC with an if/else rule, without an
explicit statement of the problem being solved).

IMPORTANT, to be honest about the kind of contribution this is: unlike
Propositions 1 and 2 of the paper (proved mathematical statements), this is
NOT a theorem -- it is a FORMALIZATION / DEFINITION of a decision problem,
built on pieces this project already validated separately (our own FTQC
estimator with Litinski factories, the empirical measurements of QEM success
through actual noisy simulation, and the structural certificate of classical
simulability of Propositions 1-2). The value is not a new proof; it is making
EXPLICIT and AUDITABLE the decision criterion that used to be implicit in an
if/else.

------------------------------------------------------------------------
DEFINITION (QEM-vs-FTQC decision problem, with a declared QEC gap)
------------------------------------------------------------------------
Given a circuit with profile P = (n, tcount, tw, ef) [qubits, T-count,
static treewidth, final entanglement fraction -- Propositions 1 and 2], a
hardware context (p_2q, physical qubit budget B) and a target reliability
threshold epsilon_target in (0,1]:

  regime* = argmin_{r in {QEM, FTQC}} Cost(r)
            subject to  Reliability(r) >= epsilon_target
                   and  Cost(r) <= B

  where:
    Cost(QEM)         = n                         (physical qubits, no code overhead)
    Reliability(QEM)  = empirically measured success (simulate_expectation, NOT a formula -- a measurement)
    Cost(FTQC)        = physicalQubits            (open_resource_estimator + Litinski factories, THIS project)
    Reliability(FTQC) = 1 - error_budget          (design parameter; met BY CONSTRUCTION if feasible)

  If the feasible set is empty (QEM does not reach epsilon_target and FTQC
  does not fit in the budget B), a QUANTIFIED GAP is reported instead of
  forcing an answer: this is exactly the space that a PARTIAL error
  correction code (intermediate QEC, neither NISQ+QEM nor full FTQC) would
  have to fill -- a space this project does not have a tool to estimate
  yet, and it is declared as such instead of forcing an answer with the wrong
  estimator.

  IN ADDITION, before solving the problem above, the classical simulability
  certificate (Propositions 1-2) is consulted: if it is positive (tw<=20 AND
  ef<50%), a notice "check for a classical shortcut before spending ANY
  quantum resource" comes first -- it does not force the decision (its
  confidence is low, as declared in the Propositions), but it is always shown
  first.
"""
import json

from open_resource_estimator import estimate_open_ftqc_with_factories
from treewidth_simulability import treewidth_simulability_certificate
from technique_advisor import profile_circuit
from partial_qec_sweep import sweep_partial_qec


# reference physical budget: the largest real superconducting processor
# publicly reported at the time of this project (IBM "Condor", 1,121 physical
# qubits, announced December 2023) -- declared as an ORDER OF MAGNITUDE of
# what is reachable TODAY, not as a theoretical physical limit; see bibitem
# ibmcondor2023 in the paper
DEFAULT_PHYSICAL_QUBIT_BUDGET = 1121

# default reliability threshold: matches the verdict already used in the
# dashboard ("success>=50% -> usable today") -- declared, not calibrated
# against a real application with its own accuracy requirement
DEFAULT_RELIABILITY_TARGET = 0.5


def decide_regime_formal(qasm_path: str, tcount: int, num_qubits: int,
                          p_phys: float, qem_success_fraction: float,
                          error_budget: float = 1e-2,
                          reliability_target: float = DEFAULT_RELIABILITY_TARGET,
                          physical_qubit_budget: int = DEFAULT_PHYSICAL_QUBIT_BUDGET,
                          verbose: bool = True) -> dict:
    # step 0: classical-shortcut notice (Propositions 1-2), advisory, not binding
    tw_cert = treewidth_simulability_certificate(qasm_path, verbose=False)
    prof = profile_circuit(qasm_path)
    ef = prof.get("final_state_entanglement_fraction")
    classical_shortcut_flag = (
        tw_cert["best_treewidth_upper_bound"] <= 20 and ef is not None and ef < 0.5
    )

    # QEM candidate: cost = physical qubits used directly, no code overhead
    cost_qem = num_qubits
    reliability_qem = qem_success_fraction
    qem_meets_target = reliability_qem >= reliability_target

    # FTQC candidate: our own estimator (with Litinski factories, already validated)
    ftqc = estimate_open_ftqc_with_factories(
        num_logical_qubits=num_qubits, tcount=tcount, p_phys=p_phys,
        error_budget=error_budget, verbose=False,
    )
    cost_ftqc = ftqc["physicalQubits"]
    reliability_ftqc = 1 - error_budget  # by design, if feasible
    ftqc_feasible_in_budget = cost_ftqc <= physical_qubit_budget

    feasible = []
    if qem_meets_target:
        feasible.append(("QEM", cost_qem))
    if ftqc_feasible_in_budget:
        feasible.append(("FTQC", cost_ftqc))

    if feasible:
        regime, cost = min(feasible, key=lambda kv: kv[1])
        gap_report = None
        partial_qec = None
    else:
        # NEW: before only reporting the gap, try to fill it with a sweep of partial
        # QEC (a distance smaller than that of full fault tolerance) -- see
        # partial_qec_sweep.py for the method and its declared limitation (an
        # extrapolation of a model calibrated for large d, not a real, published
        # partial-QEC scheme)
        partial_qec = sweep_partial_qec(
            num_logical_qubits=num_qubits, tcount=tcount, p_phys=p_phys,
            reliability_target=reliability_target, physical_qubit_budget=physical_qubit_budget,
            verbose=False,
        )
        if partial_qec.get("feasible"):
            regime = f"PARTIAL_QEC (d={partial_qec['chosen_d']})"
            cost = partial_qec["cost_qubits"]
        else:
            regime = "GAP (neither QEM, partial QEC nor FTQC meets the constraint)"
            cost = None
        gap_report = {
            "qem_reliability_shortfall": max(0.0, reliability_target - reliability_qem),
            "ftqc_qubit_overrun": max(0, cost_ftqc - physical_qubit_budget),
            "best_partial_qec_attempt": partial_qec.get("best_attempt"),
        }

    result = {
        "qasm_path": qasm_path,
        "classical_shortcut_advisory": classical_shortcut_flag,
        "treewidth_static": tw_cert["best_treewidth_upper_bound"],
        "entanglement_fraction": ef,
        "cost_qem_qubits": cost_qem,
        "reliability_qem_measured": reliability_qem,
        "qem_meets_target": qem_meets_target,
        "cost_ftqc_qubits": cost_ftqc,
        "ftqc_feasible_in_budget": ftqc_feasible_in_budget,
        "physical_qubit_budget": physical_qubit_budget,
        "reliability_target": reliability_target,
        "chosen_regime": regime,
        "chosen_cost_qubits": cost,
        "gap_report": gap_report,
    }
    if verbose:
        flag = " [NOTICE: possible classical shortcut -- check before spending quantum resources]" if classical_shortcut_flag else ""
        print(f"  {qasm_path:40s} QEM(n={cost_qem},rel={reliability_qem:.2f}) "
              f"FTQC(n={cost_ftqc:,},feasible={ftqc_feasible_in_budget}) -> {regime}{flag}")
    return result


def run_over_dashboard_data(dashboard_json_path: str = "dashboard_data.json",
                             hardware_key: str = "superconductor_ibm"):
    with open(dashboard_json_path) as f:
        data = json.load(f)
    p_2q = data["hardware_profiles"][hardware_key]["p_2q"]

    results = {}
    for circuit_name, by_hw in data["circuits"].items():
        report = by_hw.get(hardware_key)
        if report is None:
            continue
        p = report["profile"]
        sim = report.get("simulated_expectation_today", {})
        qem_success = sim.get("success_fraction_measured", 0.0)
        r = decide_regime_formal(
            qasm_path=circuit_name, tcount=p["tcount"], num_qubits=p["num_qubits"],
            p_phys=p_2q, qem_success_fraction=qem_success,
        )
        results[circuit_name] = r
    return results


if __name__ == "__main__":
    print(f"Formalizing the QEM-vs-FTQC decision as a constrained optimization "
          f"(hardware profile: superconductor_ibm, budget={DEFAULT_PHYSICAL_QUBIT_BUDGET} "
          f"physical qubits, reliability target={DEFAULT_RELIABILITY_TARGET}):\n")
    results = run_over_dashboard_data()
    print("\nSummary:")
    for c, r in results.items():
        print(f"  {c:40s} -> {r['chosen_regime']}"
              + (f"  (gap: {r['gap_report']})" if r["gap_report"] else ""))
