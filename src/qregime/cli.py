"""Command-line interface: ``qregime decide circuit.qasm``."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

from . import __version__, api, calibration
from .resources import T_SUPPLIES


def _fmt_int(x):
    return f"{x:,}" if isinstance(x, int) else str(x)


def _synthesis_error_arg(value):
    try:
        result = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a finite number >= 0") from None
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return result


def _cmd_hardware(_args):
    for key, hw in api.HARDWARE_PROFILES.items():
        print(f"{key:28s} p_2q={hw.p_2q:<8g} noise={'measured' if hw.use_measured_memory else hw.noise_model:<8s} "
              f"connectivity={hw.connectivity:<11s} calibration={hw.calibration or '-':<16s} "
              f"{hw.name}")
    return 0


def _cmd_profile(args):
    prof = api.profile(args.qasm)
    if args.json:
        print(json.dumps(prof, indent=2, default=str))
        return 0
    for k, v in prof.items():
        print(f"  {k:36s} {v}")
    return 0


def _measured_memory(args):
    values = (args.suppression, args.logical_error, args.logical_error_distance)
    if args.measured_memory is not None:
        if any(v is not None for v in values):
            raise ValueError("give --measured-memory or --suppression, not both")
        return api.published_memory(args.measured_memory)
    if all(v is None for v in values):
        return None
    if any(v is None for v in values):
        raise ValueError("--suppression, --logical-error and --logical-error-distance "
                         "must be given together")
    return api.MeasuredMemory(*values)


def _robustness_text(regime, robustness):
    if robustness["robust"] is None:
        return "Robustness: not checked, the measured memory has no uncertainty interval."
    if robustness["robust"]:
        return f"Robust: the same regime with all {robustness['total']} error models."
    others = ", ".join(f"{name}: {s['regime']}" for name, s in robustness["scenarios"].items()
                       if s["regime"].split(" ")[0] != regime.split(" ")[0])
    return (f"NOT robust: {robustness['agree']} of {robustness['total']} error models agree "
            f"({others}).")


def _cmd_decide(args):
    t0 = time.time()
    memory = _measured_memory(args)
    r = api.decide_regime(args.qasm, hardware=args.hardware,
                          physical_qubit_budget=args.budget,
                          reliability_target=args.target,
                          simulate_mitigation=args.zne,
                          use_calibration=not args.no_calibration,
                          calibration=args.calibration,
                          synthesis_error=None if args.synthesis_error == 0 else args.synthesis_error,
                          synthesis_method=args.synthesis_method,
                          measured_memory=args.measured_memory or memory, t_supply=args.t_supply,
                          noise_model=args.noise_model)
    if memory is None and r.get("measured_memory"):       # the profile's own
        memory = api.MeasuredMemory(**r["measured_memory"])
    dynamic = r.get("dynamic")
    recs = {} if dynamic else api.recommend(args.qasm, circuit_profile=r["profile"])
    elapsed = time.time() - t0
    if args.json:
        print(json.dumps({"decision": r, "recommendations": recs}, indent=2, default=str))
        return 0

    p = r["profile"]
    print(f"\nCircuit   {args.qasm}")
    count_label = "T-count proxy" if p.get("rotation_count", 0) else "T-count"
    print(f"          {p['num_qubits']} qubits, {p['num_gates']} gates, "
          f"{count_label} {p['tcount']}")
    if dynamic:
        print(f"          dynamic: {dynamic['mid_circuit_measurements']} mid-circuit measurements, "
              f"{dynamic['resets']} resets, {dynamic['conditional_operations']} conditional operations "
              "(all counted as executed)")
    syn = r["synthesis"]
    if syn["rotations"]:
        eps = syn.get("epsilon_per_rotation")
        count_label = {
            "estimated": "estimated T-count",
            "exact": "exact T-count",
            "proxy": "pyzx T-count proxy",
        }.get(syn.get("count_kind"), "T-count")
        print(f"          {syn['rotations']} rotations + {syn['exact_t']} exact T gates -> "
              f"{_fmt_int(syn['tcount'])} {count_label}"
              + (f" ({eps:.1e} per rotation)" if eps else ""))
    print(f"Hardware  {r['hardware']}  (p_2q = {r['p_2q']}, noise model {r['noise_model']})")
    if memory:
        print(f"          measured memory: Lambda = {memory.suppression:g}, logical error "
              f"{memory.logical_error_per_round:g} per round at d={memory.distance}")
    print(f"Budget    {_fmt_int(r['physical_qubit_budget'])} physical qubits, "
          f"reliability target {r['reliability_target']:.0%}\n")

    print("Techniques worth trying:" if recs else "Techniques: not analysed for dynamic circuits")
    for name, rec in recs.items():
        mark = {True: "yes ", False: "no  "}.get(rec["recommended"], "WARN")
        print(f"  [{mark}] {name}")

    q, f = r["qem"], r["ftqc"]
    print("\nRegime comparison:")
    print(f"  QEM   {_fmt_int(q['cost_qubits']):>10s} qubits   reliability {q['reliability']:.1%}"
          f"   ({q['reliability_source']})")
    m = q["mitigation"]
    if m["feasible"]:
        print(f"        mitigated with ZNE (+/-{m['precision']:g}): "
              f"{_fmt_int(m['total_shots'])} shots ({_fmt_int(m['shots_per_circuit'])} "
              f"x {len(m['scale_factors'])} noise scales; best case, bias not modelled)")
    sim = m.get("simulated")
    if sim is not None and not sim["available"]:
        print(f"        ZNE on device calibration: not run ({sim['reason']})")
    elif sim is not None:
        shots = sim["total_shots"]
        print(f"        ZNE on {sim['device_model'].split(' ')[0]} calibration: "
              f"{sim['best_method']}, bias {sim['best_abs_bias']:.3f} "
              f"-> {'reaches' if sim['viable'] else 'does NOT reach'} +/-{sim['precision']:g}"
              + (f", {_fmt_int(shots)} shots" if shots else ""))
    pq = r["partial_qec"]
    if pq["feasible"]:
        print(f"  pQEC  {_fmt_int(pq['cost_qubits']):>10s} qubits   reliability {pq['reliability']:.1%}"
              f"   (d={pq['code_distance']}, cheapest that meets the target"
              + (f"; T states: {pq['factory_protocol']}" if args.t_supply == "best"
                 and pq["factory_protocol"] else "") + ")")
    else:
        print("  pQEC  does not meet the target within the budget")
    if f["cost_qubits"] is None:
        print(f"  FTQC  not feasible: {f['infeasible_reason']}")
    else:
        print(f"  FTQC  {_fmt_int(f['cost_qubits']):>10s} qubits   fits budget: {f['fits_budget']}"
              + ("" if f["meets_target"] else "   (design reliability below target)")
              + (f"   (T states: {f['factory_protocol']})" if args.t_supply == "best"
                 and f["factory_protocol"] else ""))

    print(f"\n=> Regime: {r['regime']}", end="")
    if r["cost_physical_qubits"] is not None:
        print(f"  ({_fmt_int(r['cost_physical_qubits'])} physical qubits)")
    else:
        print()
    if r["gap"]:
        g = r["gap"]
        ftqc_msg = (f"FTQC overruns the budget by {_fmt_int(g['ftqc_qubit_overrun'])} qubits."
                    if g["ftqc_qubit_overrun"] is not None else "FTQC is not feasible.")
        qem_msg = []
        if g["qem_reliability_shortfall"] > 0:
            qem_msg.append(f"falls short by {g['qem_reliability_shortfall']:.1%} reliability")
        if g["qem_qubit_overrun"] > 0:
            qem_msg.append(f"overruns the budget by {_fmt_int(g['qem_qubit_overrun'])} qubits")
        print(f"   QEM {' and '.join(qem_msg)}; {ftqc_msg}")
        best = api.best_within_budget(p["num_qubits"], max(r["synthesis"]["tcount"], 1),
                                      r["p_2q_depolarizing"],
                                      r["physical_qubit_budget"],
                                      noise_model=memory or r["noise_model"],
                                      t_supply=args.t_supply,
                                      mid_circuit_measurements=(
                                          dynamic["mid_circuit_measurements"] + dynamic["resets"]
                                          if dynamic else 0),
                                      synthesis_failure_bound=r["synthesis"]["outcome_error_bound"])
        if best.get("realizable"):
            print(f"   Best reachable within budget: d={best['code_distance']}, "
                  f"reliability {best['reliability']:.1%} "
                  f"(quartile {best['confidence_quartile']}, {best['confidence_label']}).")
        else:
            print(f"   {best['reason']}")
    band = r["ftqc_noise_band"]
    parts = ", ".join(
        f"{m} {_fmt_int(v['physical_qubits']) if v['feasible'] else 'infeasible'}"
        for m, v in band["per_model"].items())
    print(f"   FTQC across {'fitted ' if memory else ''}noise models: {parts}.")
    if band["near_threshold"] and not memory:
        print("   Warning: p_2q is above half of at least one fitted threshold; "
              "the noise model, not the fit, dominates the uncertainty.")
    print(f"   {_robustness_text(r['regime'], r['robustness'])}")
    for warning in r["warnings"]:
        print(f"   Warning: {warning}.")
    if r["classical_shortcut_advisory"]:
        print("   Advisory: low treewidth and low entanglement -- check for a classical "
              "tensor-network shortcut before spending quantum resources.")
    print(f"\n({elapsed:.1f} s)")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="qregime",
        description="QEM, QEC or FTQC? Decide the error-handling regime for a quantum circuit.")
    parser.add_argument("--version", action="version", version=f"qregime {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_hw = sub.add_parser("hardware", help="list built-in hardware profiles")
    p_hw.set_defaults(func=_cmd_hardware)

    p_prof = sub.add_parser("profile", help="structural profile of a circuit")
    p_prof.add_argument("qasm")
    p_prof.add_argument("--json", action="store_true")
    p_prof.set_defaults(func=_cmd_profile)

    p_dec = sub.add_parser("decide", help="recommend techniques and choose a regime")
    p_dec.add_argument("qasm")
    p_dec.add_argument("--hardware", default="superconductor_ibm",
                       choices=sorted(api.HARDWARE_PROFILES))
    p_dec.add_argument("--budget", type=int, default=1121,
                       help="physical-qubit budget (default: 1121, IBM Condor)")
    p_dec.add_argument("--calibration", default=None,
                       help="device calibration: a bundled name "
                            f"({', '.join(calibration.available())}) or a JSON file "
                            "(default: the hardware profile's own)")
    p_dec.add_argument("--noise-model", choices=list(api.NOISE_MODELS), default=None,
                       help="threshold fit for QEC and FTQC (default: the hardware profile's)")
    p_dec.add_argument("--no-calibration", action="store_true",
                       help="use the depolarizing model even when a device calibration "
                            "is available")
    p_dec.add_argument("--zne", action="store_true",
                       help="also simulate ZNE on the device calibration (<= 10 qubits)")
    p_dec.add_argument("--target", type=float, default=0.5,
                       help="reliability target in [0,1] (default: 0.5)")
    p_dec.add_argument("--synthesis-error", type=_synthesis_error_arg, default=1e-3,
                       help="total spectral-norm error for synthesizing the rotations into "
                            "Clifford+T, split evenly (default: 1e-3); 0 counts one T per "
                            "rotation, as pyzx does")
    p_dec.add_argument("--synthesis-method", choices=["formula", "gridsynth"], default="formula",
                       help="fitted gridsynth cost (default) or run pygridsynth per angle")
    p_dec.add_argument("--t-supply", choices=T_SUPPLIES, default="distillation",
                       help="how QEC gets its T states: one distillation factory (default), or "
                            "the cheapest of one or more factories and magic state cultivation "
                            "(cultivation needs an error rate of at most 0.1%%)")
    p_dec.add_argument("--measured-memory", metavar="NAME", default=None,
                       help="published surface-code memory instead of the noise model: "
                            + ", ".join(sorted(api.PUBLISHED_MEMORIES)))
    p_dec.add_argument("--suppression", type=float, metavar="LAMBDA",
                       help="error suppression factor of a surface-code memory measured on the "
                            "device, used instead of the fitted noise model")
    p_dec.add_argument("--logical-error", type=float, metavar="EPS",
                       help="logical error per round of that memory, in one basis")
    p_dec.add_argument("--logical-error-distance", type=int, metavar="D",
                       help="code distance at which --logical-error was measured")
    p_dec.add_argument("--json", action="store_true")
    p_dec.set_defaults(func=_cmd_decide)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as error:      # bad input, not a bug: no traceback
        print(f"qregime: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
