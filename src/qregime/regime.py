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

  regime* = argmin_{r in {QEM, partial QEC, FTQC}} Cost(r)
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
  have to fill -- a space this project had no tool to estimate when this was
  written, and it is declared as such instead of forcing an answer with the
  wrong estimator.

  IN ADDITION, before solving the problem above, the classical simulability
  certificate (Propositions 1-2) is consulted: if it is positive (tw<=20 AND
  ef<50%), a notice "check for a classical shortcut before spending ANY
  quantum resource" comes first -- it does not force the decision (its
  confidence is low, as declared in the Propositions), but it is always shown
  first.
"""
import json
from numbers import Integral

from .resources import (
    DEFAULT_NOISE_MODEL, _finite_real, _validate_resource_counts,
    estimate_open_ftqc_with_factories,
)
from .treewidth import treewidth_simulability_certificate
from .advisor import profile_circuit
from .partial_qec import sweep_partial_qec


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
DEFAULT_FTQC_ERROR_BUDGET = 1e-2


def _fmt(x):
    return f"{x:,}" if isinstance(x, int) else str(x)


def compare_regimes(num_qubits, tcount, p_phys, qem_success_fraction, reliability_target,
                    physical_qubit_budget, error_budget=DEFAULT_FTQC_ERROR_BUDGET,
                    synthesis_failure_bound=0.0, noise_model=DEFAULT_NOISE_MODEL,
                    t_supply="distillation", mid_circuit_measurements=0) -> dict:
    """The decision rule itself: cheapest of QEM, partial QEC and FTQC that
    meets the target within the budget, from counts that are already validated."""
    # QEM candidate: cost = physical qubits used directly, no code overhead
    cost_qem = num_qubits
    reliability_qem = qem_success_fraction
    qem_meets_target = reliability_qem >= reliability_target

    # Preserve part of the total failure budget for approximation introduced
    # by Clifford+T synthesis. The rest covers distillation and logical QEC.
    logical_error_budget = error_budget - synthesis_failure_bound
    if logical_error_budget > 0:
        ftqc = estimate_open_ftqc_with_factories(
            num_logical_qubits=num_qubits, tcount=tcount, p_phys=p_phys,
            error_budget=logical_error_budget, verbose=False, noise_model=noise_model, t_supply=t_supply,
            mid_circuit_measurements=mid_circuit_measurements,
        )
    else:
        ftqc = {"feasible": False,
                "reason": "synthesis error bound exhausts the FTQC error budget"}
    reliability_ftqc = 1 - error_budget  # total design bound: synthesis + distillation + logical QEC
    if ftqc["feasible"]:
        cost_ftqc = ftqc["physicalQubits"]
        ftqc_infeasible_reason = None
        ftqc_feasible_in_budget = cost_ftqc <= physical_qubit_budget
    else:
        # p_phys >= threshold (or not even d=51 is enough): there is no FTQC
        # cost to report. This used to crash the function with a KeyError.
        cost_ftqc = None
        ftqc_infeasible_reason = ftqc["reason"]
        ftqc_feasible_in_budget = False
    # FTQC is only a candidate if its design reliability reaches the target
    # (it used to be accepted even when reliability_target > 1 - error_budget)
    ftqc_meets_target = reliability_ftqc >= reliability_target

    # partial QEC always competes: a smaller distance can meet the target with
    # fewer qubits even if FTQC fits in the budget. See partial_qec.py for the
    # method and its declared limits.
    partial_target = reliability_target + synthesis_failure_bound
    if partial_target > 1.0:
        # The best possible logical reliability is 1.0, so after the
        # synthesis bound no code can meet this end-to-end target.
        partial_qec = {
            "feasible": False,
            "reason": "synthesis failure bound makes the reliability target unattainable",
            "best_attempt": None,
        }
    else:
        partial_qec = sweep_partial_qec(
            num_logical_qubits=num_qubits, tcount=tcount, p_phys=p_phys,
            reliability_target=partial_target,
            physical_qubit_budget=physical_qubit_budget,
            verbose=False, noise_model=noise_model, t_supply=t_supply,
            mid_circuit_measurements=mid_circuit_measurements,
        )
    # The sweep reports code-only reliability. Convert it to a conservative
    # end-to-end lower bound that also includes synthesis error.
    for point in (partial_qec if partial_qec.get("feasible") else None,
                  partial_qec.get("best_attempt")):
        if point:
            point["logical_reliability"] = point["reliability"]
            point["reliability"] = max(0.0, point["logical_reliability"] - synthesis_failure_bound)

    # (name, cost, tie-break): at equal cost the stronger guarantee wins
    feasible = []
    if qem_meets_target and cost_qem <= physical_qubit_budget:
        feasible.append(("QEM", cost_qem, 2))
    if ftqc_feasible_in_budget and ftqc_meets_target:
        feasible.append(("FTQC", cost_ftqc, 0))
    if partial_qec.get("feasible"):
        feasible.append((f"PARTIAL_QEC (d={partial_qec['chosen_d']})",
                         partial_qec["cost_qubits"], 1))

    gap_report = None
    if feasible:
        regime, cost, _ = min(feasible, key=lambda option: option[1:])
    else:
        regime = "GAP (neither QEM, partial QEC nor FTQC meets the constraint)"
        cost = None
    if not any(name in ("QEM", "FTQC") for name, _, _ in feasible):
        gap_report = {
            "qem_reliability_shortfall": max(0.0, reliability_target - reliability_qem),
            "qem_qubit_overrun": max(0, cost_qem - physical_qubit_budget),
            "ftqc_qubit_overrun": (max(0, cost_ftqc - physical_qubit_budget)
                                    if cost_ftqc is not None else None),
            "best_partial_qec_attempt": partial_qec.get("best_attempt"),
        }

    return {
        "cost_qem_qubits": cost_qem,
        "reliability_qem_measured": reliability_qem,
        "qem_meets_target": qem_meets_target,
        "cost_ftqc_qubits": cost_ftqc,
        "ftqc_feasible_in_budget": ftqc_feasible_in_budget,
        "ftqc_meets_target": ftqc_meets_target,
        "ftqc_infeasible_reason": ftqc_infeasible_reason,
        "ftqc_estimate": ftqc,
        "chosen_regime": regime,
        "chosen_cost_qubits": cost,
        "partial_qec": partial_qec,
        "gap_report": gap_report,
    }


def decide_regime_formal(qasm_path: str, tcount: int, num_qubits: int,
                          p_phys: float, qem_success_fraction: float,
                          error_budget: float = DEFAULT_FTQC_ERROR_BUDGET,
                          reliability_target: float = DEFAULT_RELIABILITY_TARGET,
                          physical_qubit_budget: int = DEFAULT_PHYSICAL_QUBIT_BUDGET,
                          verbose: bool = True, profile: dict = None,
                          noise_model: str = DEFAULT_NOISE_MODEL,
                          circuit=None,
                          synthesis_failure_bound: float = 0.0,
                          t_supply: str = "distillation",
                          mid_circuit_measurements: int = 0) -> dict:
    num_qubits, tcount, p_phys = _validate_resource_counts(num_qubits, tcount, p_phys)
    qem_success_fraction = _finite_real("qem_success_fraction", qem_success_fraction)
    reliability_target = _finite_real("reliability_target", reliability_target)
    if not 0.0 <= qem_success_fraction <= 1.0:
        raise ValueError("qem_success_fraction must be in [0, 1]")
    if not 0.0 <= reliability_target <= 1.0:
        raise ValueError("reliability_target must be in [0, 1]")
    error_budget = _finite_real("error_budget", error_budget)
    if not 0.0 < error_budget < 1.0:
        raise ValueError("error_budget must be a finite probability in (0, 1)")
    synthesis_failure_bound = _finite_real("synthesis_failure_bound", synthesis_failure_bound)
    if not 0.0 <= synthesis_failure_bound < 1.0:
        raise ValueError("synthesis_failure_bound must be in [0, 1)")
    if (isinstance(physical_qubit_budget, bool)
            or not isinstance(physical_qubit_budget, Integral)
            or physical_qubit_budget < 0):
        raise ValueError("physical_qubit_budget must be a non-negative integer")
    physical_qubit_budget = int(physical_qubit_budget)
    # ``circuit``: the pyzx circuit (basic gates) already parsed from
    # ``qasm_path``, passed on to the treewidth certificate so it does not
    # parse the file again.
    # step 0: classical-shortcut notice (Propositions 1-2), advisory, not binding
    tw_cert = treewidth_simulability_certificate(qasm_path, verbose=False, circuit=circuit)
    # Same duplicated-work pattern as Bug 1 (see advisor.recommend_techniques):
    # reuse a profile the caller already computed instead of re-parsing.
    prof = profile if profile is not None else profile_circuit(qasm_path)
    ef = prof.get("final_state_entanglement_fraction")
    classical_shortcut_flag = (
        tw_cert["best_treewidth_upper_bound"] <= 20 and ef is not None and ef < 0.5
    )

    c = compare_regimes(num_qubits, tcount, p_phys, qem_success_fraction, reliability_target,
                        physical_qubit_budget, error_budget, synthesis_failure_bound,
                        noise_model, t_supply, mid_circuit_measurements)

    result = {
        "qasm_path": qasm_path,
        "classical_shortcut_advisory": classical_shortcut_flag,
        "treewidth_static": tw_cert["best_treewidth_upper_bound"],
        "entanglement_fraction": ef,
        **c,
        "physical_qubit_budget": physical_qubit_budget,
        "reliability_target": reliability_target,
    }
    if verbose:
        flag = " [NOTICE: possible classical shortcut -- check before spending quantum resources]" if classical_shortcut_flag else ""
        print(f"  {qasm_path:40s} QEM(n={c['cost_qem_qubits']},rel={c['reliability_qem_measured']:.2f}) "
              f"FTQC(n={_fmt(c['cost_ftqc_qubits'])},feasible={c['ftqc_feasible_in_budget']}) -> {c['chosen_regime']}{flag}")
    return result


def run_over_dashboard_data(dashboard_json_path: str = "dashboard_data.json",
                             hardware_key: str = "superconductor_ibm"):
    with open(dashboard_json_path, encoding="utf-8-sig") as f:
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
