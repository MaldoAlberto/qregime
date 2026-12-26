"""
FTQC resource estimator, fully our own and auditable -- it does NOT call
Azure QRE or any NVIDIA/cuQuantum estimator. Every constant comes from:

  (a) the published threshold formula of surface codes (Fowler et al. 2012):
      p_L(d) = A * (p_phys/p_th)^((d+1)/2) -- the FORM is public, but A and
      p_th were fitted to OUR 27 points measured with Stim+PyMatching (see
      fit_own_threshold_model.py), not copied from any paper or vendor.
  (b) the EXACT count of physical qubits per logical qubit that our OWN
      simulation already uses (extracted empirically from
      stim.Circuit.generated("surface_code:rotated_memory_z", distance=d)):
      num_qubits(d) = 2*d^2 + 3*d - 1.
  (c) a simplified runtime model, declared as such: each T gate is assumed to
      be consumed sequentially in d code cycles (the standard rule of thumb
      in the lattice-surgery literature), without optimizing the parallelism
      of magic-state factories (unlike Litinski 2019, which does) -- this
      gives an UPPER (slower) bound on the real time, declared as such and
      never presented as a more accurate prediction than Azure QRE.

Purpose: to have a second, fully independent and inspectable estimator to
cross-check against Azure QRE (pipeline_v2.py) and against the actual Monte
Carlo measurement (qec_surface_code_experiment.py) -- if the three agree in
order of magnitude, confidence does not depend on trusting any vendor.
"""
import json
import math
import os

_FIT_PATH = os.path.join(os.path.dirname(__file__), "threshold_fit_result.json")


def _load_fit():
    if not os.path.exists(_FIT_PATH):
        raise RuntimeError(
            "threshold_fit_result.json does not exist -- first run "
            "fit_own_threshold_model.py to generate A and p_th from our "
            "own Stim+PyMatching data."
        )
    return json.load(open(_FIT_PATH))


def physical_qubits_per_logical(d: int) -> int:
    """EMPIRICAL formula (not from a paper): exactly what
    stim.Circuit.generated('surface_code:rotated_memory_z', distance=d) uses,
    checked for d in {3,5,7,9,11} against stim.Circuit.num_qubits."""
    return 2 * d * d + 3 * d - 1


def predicted_logical_error_rate(d: int, p_phys: float, fit: dict) -> float:
    A, p_th = fit["A"], fit["p_th"]
    return A * (p_phys / p_th) ** ((d + 1) / 2.0)


def solve_min_distance(p_phys: float, p_logical_target: float, fit: dict,
                        d_max: int = 51) -> int:
    """Smallest ODD distance d>=3 whose logical error rate, as predicted by
    OUR fitted model, is <= the target. If p_phys >= p_th no d helps (above
    threshold, more distance makes it worse, not better) -- this is reported
    explicitly as infeasible instead of forcing a number."""
    if p_phys >= fit["p_th"]:
        return None  # above threshold: FTQC is not viable at this p_phys
    d = 3
    while d <= d_max:
        if predicted_logical_error_rate(d, p_phys, fit) <= p_logical_target:
            return d
        d += 2
    return None  # the target was not reached even at d_max


def estimate_open_ftqc(num_logical_qubits: int, tcount: int, p_phys: float,
                        error_budget: float = 1e-2,
                        two_qubit_gate_time_s: float = 50e-9,
                        rounds_per_tgate: int = None,
                        verbose: bool = False) -> dict:
    """
    Full FTQC resource estimator, without Azure QRE.

    Parameters identical in spirit to estimate_with_azure_qre() of pipeline_v2.py,
    so both can be called in parallel with the same arguments and their results
    compared directly.

    NOTE: `num_logical_qubits` can be passed here as the MAXIMUM NUMBER OF
    CONCURRENT QUBITS (see `technique_advisor.profile_circuit`, field
    `max_concurrent_qubits`) instead of the total declared count, to model reuse
    of patches in time through measurement+reset -- unlike Azure QRE (see
    `open_resource_estimator_reuse_demo` below), THIS estimator DOES support that
    substitution validly, because `total_physical_qubits = num_logical_qubits *
    physical_qubits_per_logical` is a LINEAR formula, SEPARATE from the runtime
    calculation (which depends only on tcount) -- there is no error budget shared
    between "qubits" and "factories" that would be re-optimized non-linearly when
    this number changes, because this estimator (unlike Azure QRE) does NOT model
    distillation factories at all (an already declared gap). This IS a correct and
    honest way to quantify the reuse saving -- limited, however, to the part this
    estimator models (data qubits), not the part it lacks (factories).
    """
    fit = _load_fit()

    if tcount <= 0:
        raise ValueError("tcount must be > 0 for this model (the cost is measured in T gates)")

    # error budget split equally among the tcount T gates (declared
    # simplification: Azure QRE splits the budget among several error categories
    # more finely; here it is split evenly, which is MORE conservative, not
    # less)
    p_logical_target_per_gate = error_budget / max(tcount, 1)

    d = solve_min_distance(p_phys, p_logical_target_per_gate, fit)
    infeasible_reason = None
    if d is None:
        if p_phys >= fit["p_th"]:
            infeasible_reason = (f"p_physical ({p_phys*100:.3f}%) is at or above the "
                                  f"fitted threshold ({fit['p_th']*100:.3f}%) -- no code "
                                  f"of this type helps at this physical error rate")
        else:
            infeasible_reason = "the logical error target was not reached even with d=51"
        return {"feasible": False, "reason": infeasible_reason, "fit_used": fit}

    if rounds_per_tgate is None:
        rounds_per_tgate = d  # standard rule of thumb (lattice surgery), declared above

    physical_qubits_per_lq = physical_qubits_per_logical(d)
    total_physical_qubits = num_logical_qubits * physical_qubits_per_lq

    cycle_time_s = 6 * two_qubit_gate_time_s  # 6 steps per stabilizer round (standard)
    total_rounds = tcount * rounds_per_tgate
    runtime_s = total_rounds * cycle_time_s

    achieved_p_logical = predicted_logical_error_rate(d, p_phys, fit)

    result = {
        "feasible": True,
        "codeDistance": d,
        "physicalQubitsPerLogicalQubit": physical_qubits_per_lq,
        "physicalQubits": total_physical_qubits,
        "runtime_s": runtime_s,
        "achieved_p_logical_per_gate": achieved_p_logical,
        "p_logical_target_per_gate": p_logical_target_per_gate,
        "cycle_time_s": cycle_time_s,
        "total_qec_rounds": total_rounds,
        "fit_used": {"A": fit["A"], "p_th": fit["p_th"], "p_th_stderr": fit["p_th_stderr"]},
        "assumptions": [
            "T gates consumed sequentially (magic-state factories not parallelized, "
            "unlike Litinski 2019 -- this gives an UPPER bound on the real time, not an optimized estimate)",
            "error budget split equally among the tcount T gates",
            f"cycle time = 6 x two-qubit gate time ({two_qubit_gate_time_s*1e9:.0f} ns)",
        ],
    }
    if verbose:
        print(f"  [our estimator] d={d}  physical_qubits={total_physical_qubits:,}  "
              f"runtime={runtime_s:.3e}s  p_logico_por_compuerta={achieved_p_logical:.2e}")
    return result


def litinski_15to1_factory_qubits(d: int) -> int:
    """
    Cost of ONE 15-to-1 magic-state distillation factory, taken LITERALLY
    from Litinski 2019 ("A Game of Surface Codes: Large-Scale Quantum
    Computing with Lattice Surgery", arXiv:1808.02892), NOT refitted or
    re-estimated by us -- unlike physical_qubits_per_logical(), which does
    come from our own Stim simulation.

    Verbatim quotes from the paper (checked by fetching the PDF directly,
    Fig. 17c and Section 4.1):
      - "the 15-to-1 protocol of Fig. 15 is implemented in 11*Delta using
        11 tiles"
      - "each tile corresponds to d^2 physical data qubits" in general, but
        the concrete numerical example of Section 4.1 uses 2*d^2 qubits per
        tile (routing/ancilla included) and confirms:
        d=13 -> "11 tiles x 2d^2 = 11 x 338 = 3,718 physical data qubits"
        (11*2*13**2 = 3718, checked arithmetically).

    Therefore: qubits_per_factory(d) = 11 * 2 * d^2 = 22*d^2.

    NOTE: this is NOT our own fit (unlike the rest of this module) -- it is
    the paper's formula, cited, not derived from our data. It is used here
    only to give a FIRST (non-optimized) bound on the factory cost, which was
    missing from this estimator until now.
    """
    return 11 * 2 * d * d


def estimate_open_ftqc_with_factories(num_logical_qubits: int, tcount: int,
                                       p_phys: float, error_budget: float = 1e-2,
                                       two_qubit_gate_time_s: float = 50e-9,
                                       rounds_per_tgate: int = None,
                                       num_factories: int = 1,
                                       verbose: bool = False) -> dict:
    """
    Extension of estimate_open_ftqc() that ADDS the cost of 15-to-1 distillation
    factories (formula cited from Litinski 2019, see litinski_15to1_factory_qubits
    above) to the data-qubit cost already computed by estimate_open_ftqc().

    Declared limitation, on purpose: the TIME model does not change with respect
    to estimate_open_ftqc() (it still assumes sequential consumption of T gates,
    without parallelizing factories -- see that function's docstring). That is why
    num_factories=1 is the default here: it is the ONLY option consistent with the
    "no parallel factories" already declared. Using num_factories>1 here WITHOUT
    also correcting the time model (which we do not do) would inconsistently
    underestimate the number of factories really needed -- so that combination is
    not exposed as a "recommended" case, only as an auditable knob for whoever
    wants to explore it knowing this limitation.

    Motivation (why this matters for qubit reuse): unlike
    physical_qubits_per_logical(d)*num_logical_qubits (which DOES shrink if
    num_logical_qubits is replaced by max_concurrent_qubits), the factory cost does
    NOT depend on num_logical_qubits at all -- it is a FIXED cost once d is fixed.
    This means that the percentage saved by reusing qubits, measured on the total
    (data + factories), is necessarily SMALLER than the saving measured on data
    qubits alone -- it is quantified exactly below with shor_like_sequential.qasm.
    """
    base = estimate_open_ftqc(num_logical_qubits, tcount, p_phys, error_budget,
                               two_qubit_gate_time_s, rounds_per_tgate, verbose=False)
    if not base["feasible"]:
        return base

    d = base["codeDistance"]
    qubits_per_factory = litinski_15to1_factory_qubits(d)
    factory_qubits_total = num_factories * qubits_per_factory

    result = dict(base)
    result["codeDistanceUsedForFactory"] = d
    result["qubitsPerFactory_litinski2019"] = qubits_per_factory
    result["numFactories"] = num_factories
    result["physicalQubitsForFactories"] = factory_qubits_total
    result["physicalQubitsForData"] = base["physicalQubits"]
    result["physicalQubits"] = base["physicalQubits"] + factory_qubits_total
    result["assumptions"] = base["assumptions"] + [
        "factory cost = num_factories * 11 * 2 * d^2 qubits, formula "
        "CITED from Litinski 2019 (Fig. 17c / Sec. 4.1), not refitted by "
        "us; num_factories=1 by default, consistent with the assumption "
        "of no parallel factories already declared in the time model.",
        "the factory cost does NOT depend on num_logical_qubits -- it is "
        "constant once d is fixed, unlike the cost of data "
        "qubits (which does benefit from the substitution by "
        "max_concurrent_qubits to model reuse in time)",
    ]
    if verbose:
        print(f"  [with factories] d={d}  qubits_datos={base['physicalQubits']:,}  "
              f"qubits_fabricas({num_factories}x)={factory_qubits_total:,}  "
              f"TOTAL={result['physicalQubits']:,}")
    return result


def uncertainty_band(num_logical_qubits: int, tcount: int, p_phys: float,
                      error_budget: float = 1e-2, n_sigma: float = 1.0) -> dict:
    """
    Repeat the estimate with p_th +/- n_sigma * p_th_stderr (the ACTUAL
    uncertainty of the fit to our own data, not an invented number) to give a
    range of runtime/qubits instead of a single point value -- this is what
    later allows a real hardware advantage to be told apart from a difference
    that the uncertainty of the fit itself could explain.
    """
    fit = _load_fit()
    band = {}
    for label, p_th_shift in [("central", 0.0), ("optimistic", -n_sigma), ("pessimistic", +n_sigma)]:
        shifted_fit = dict(fit)
        shifted_fit["p_th"] = fit["p_th"] + p_th_shift * fit["p_th_stderr"]
        d = solve_min_distance(p_phys, error_budget / max(tcount, 1), shifted_fit)
        if d is None:
            band[label] = {"feasible": False}
            continue
        pq = num_logical_qubits * physical_qubits_per_logical(d)
        rounds = tcount * d
        runtime = rounds * 6 * 50e-9
        band[label] = {"feasible": True, "codeDistance": d, "physicalQubits": pq, "runtime_s": runtime}
    return band


if __name__ == "__main__":
    fit = _load_fit()
    print(f"Fitted model: A={fit['A']:.4f}  p_th={fit['p_th']*100:.3f}% +/- {fit['p_th_stderr']*100:.3f}pp\n")

    cases = [
        ("QFT10 (illustrative example)", 10, 168, 1e-3),
        ("Adder8 (illustrative example)", 9, 60, 1e-3),
    ]
    for label, nq, tc, p in cases:
        print(f"{label}: n_qubits_logicos={nq}, tcount={tc}, p_physical={p}")
        r = estimate_open_ftqc(nq, tc, p, verbose=True)
        if r["feasible"]:
            band = uncertainty_band(nq, tc, p)
            print(f"    uncertainty band (+/-1 sigma in the fitted p_th):")
            for k, v in band.items():
                if v.get("feasible"):
                    print(f"      {k:10s}: d={v['codeDistance']}  qubits={v['physicalQubits']:,}  runtime={v['runtime_s']:.3e}s")
                else:
                    print(f"      {k:10s}: infeasible")
        print()
