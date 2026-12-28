"""Error-correction cost of the paper's circuits, by three independent tools.

qregime, Microsoft's Azure Quantum Resource Estimator and Google's Qualtran get
the same logical counts, the same physical error rate and the same failure
budget, and each returns its cheapest answer in physical qubits.

    pip install -e . qdk qualtran
    python research/comparison/external_estimators.py       # about a minute

Counts and unencoded reliabilities come from paper/v2/results.json. Two targets:
  full      total failure <= 1% minus the 0.2% spent on rotation synthesis
  partial   success >= 50%, i.e. summed failure <= -ln(0.5 + 0.002)

Estimators:
  qregime          its own fit for the device's noise model
  azure            default surface code; cheapest point of its qubit/time frontier
  qualtran_gf      Gidney-Fowler CCZ->2T factory, 50% routing (grid search)
  qualtran_lit     Litinski data blocks + 15-to-1 factory (grid search)
Two swaps separate the noise model from the layout:
  qregime_azfit    qregime's layouts with Azure's logical error constants
  azure_ourfit     Azure's layouts with qregime's logical error constants

Every tool gets the depolarizing probability (1.25 x average infidelity). The
error formulas are not equal: Azure and qregime charge p_L per tile and d rounds,
Qualtran charges it per tile and single round.
"""
from __future__ import annotations

import functools
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version

from qregime import resources

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "..", "paper", "v2", "results.json")
OUT = os.path.join(HERE, "external_estimators_results.json")
SYNTHESIS = 0.002
TARGETS = {"full": 0.01 - SYNTHESIS, "partial": -math.log(0.5 + SYNTHESIS)}
QUBIT_BUDGETS = (10_000, 100_000, 1_000_000)
TOOLS = ("qregime", "azure", "qualtran_gf", "qualtran_lit", "qregime_azfit", "azure_ourfit")
# Shor-like circuit at the 0.16% median error of research/case_studies' IBM Nighthawk study.
NIGHTHAWK = ("nighthawk_shor", 16, 66_313, 1.25 * 0.0016, "si1000")
# qregime doubles A (two logical bases); Azure's 0.03 is already the total.
AZURE_FIT = {"A": 0.03 / 2, "p_th": 0.01}


def qregime_cost(n, t, p, budget, fit):
    if p >= fit["p_th"]:
        return None
    best = min((c for c in resources.code_points(n, t, p, fit) if c["failure_bound"] <= budget),
               key=lambda c: c["cost_qubits"], default=None)
    return best and {"qubits": best["cost_qubits"], "d": best["d"],
                     "factory_qubits": best["factory_qubits"]}


def azure_cost(n, t, p, budget, fit=None):
    import qdk.estimator as est
    qubit = {"instructionSet": "GateBased", "name": "matched", "tGateTime": "50 ns",
             "oneQubitMeasurementTime": "100 ns", "oneQubitGateTime": "50 ns",
             "twoQubitGateTime": "50 ns", **{k: p for k in (
                 "oneQubitMeasurementErrorRate", "oneQubitGateErrorRate",
                 "twoQubitGateErrorRate", "tGateErrorRate", "idleErrorRate")}}
    code = {"name": "surface_code"}
    if fit:
        code.update(crossingPrefactor=2 * fit["A"], errorCorrectionThreshold=fit["p_th"],
                    maxCodeDistance=51)
    counts = est.LogicalCounts({"numQubits": n, "tCount": t, "measurementCount": n})
    try:
        r = dict(counts.estimate({"errorBudget": budget, "qubitParams": qubit,
                                  "qecScheme": code, "estimateType": "frontier"}))
    except est.EstimatorError as exc:
        return {"qubits": None, "reason": str(exc).splitlines()[0][:160]}
    best = min(r["frontierEntries"], key=lambda e: e["physicalCounts"]["physicalQubits"])
    b = best["physicalCounts"]["breakdown"]
    return {"qubits": best["physicalCounts"]["physicalQubits"],
            "d": best["logicalQubit"]["codeDistance"],
            "factory_qubits": b["physicalQubitsForTfactories"]}


@functools.cache
def _factories(kind, p):
    """Error model and (qubits, error per T, cycles per T) of every factory, smallest first."""
    from qualtran.resource_counting import GateCounts
    from qualtran.surface_code import FifteenToOne, LogicalErrorModel, QECScheme
    from qualtran.surface_code.gidney_fowler_model import iter_ccz2t_factories
    if kind == "gf":
        scheme, grid = QECScheme.make_gidney_fowler(), iter_ccz2t_factories(5, 41, 53)
    else:
        scheme = QECScheme.make_beverland_et_al()
        grid = [FifteenToOne(x, z, m) for x in range(7, 36, 4) for z in range(3, x + 1, 4)
                for m in range(3, x + 1, 4) if x <= 3 * m]
    model = LogicalErrorModel(physical_error=p, qec_scheme=scheme)
    many = GateCounts(t=10 ** 6)  # both costs are linear in the T count
    rows = [(f.n_physical_qubits(), f.factory_error(many, model) / 1e6,
             f.n_cycles(many, model) / 1e6) for f in grid]
    return model, sorted(rows)


def _qualtran(n, t, p, budget, kind, blocks):
    """Fewest physical qubits over factories x data blocks x odd distances to 51."""
    from qualtran.resource_counting import GateCounts
    gates = GateCounts(t=t)
    model, factories = _factories(kind, p)
    best = None
    for size, t_error, t_cycles in factories:
        error, made = t * t_error, t * t_cycles
        if error >= budget or (best and size >= best["qubits"]):
            continue
        for block in blocks:
            for d in range(3, 52, 2):
                b = block(data_d=d)
                qubits = size + b.n_physical_qubits(n)
                if best and qubits >= best["qubits"]:
                    break
                cycles = int(max(made, b.n_cycles(gates, model)))
                if error + b.data_error(n, cycles, model) <= budget:
                    best = {"qubits": qubits, "d": d, "factory_qubits": size}
                    break
    return best


def qualtran_gf_cost(n, t, p, budget):
    from qualtran.surface_code import SimpleDataBlock
    return _qualtran(n, t, p, budget, "gf", (SimpleDataBlock,))


def qualtran_lit_cost(n, t, p, budget):
    from qualtran.surface_code import CompactDataBlock, FastDataBlock, IntermediateDataBlock
    return _qualtran(n, t, p, budget, "lit",
                     (CompactDataBlock, IntermediateDataBlock, FastDataBlock))


def estimate_device(jobs):
    """One device per process: its circuits share the factory table."""
    return [estimate(job) for job in jobs]


def estimate(job):
    key, n, t, p, noise = job
    fit = resources._load_fit(noise)
    row = {}
    for target, budget in TARGETS.items():
        row[target] = {
            "qregime": qregime_cost(n, t, p, budget, fit),
            "azure": azure_cost(n, t, p, budget),
            "qualtran_gf": qualtran_gf_cost(n, t, p, budget),
            "qualtran_lit": qualtran_lit_cost(n, t, p, budget),
            "qregime_azfit": qregime_cost(n, t, p, budget, AZURE_FIT),
            "azure_ourfit": azure_cost(n, t, p, budget, fit)}
    return key, row


def qubits(cell):
    return cell["qubits"] if cell else None


def main():
    import qregime
    with open(RESULTS) as f:
        stored = json.load(f)["decisions"]
    jobs, info = [], {}
    for key, by_budget in stored.items():
        device, circuit = key.split("/")
        hw = qregime.HARDWARE_PROFILES[device]
        d = by_budget[str(QUBIT_BUDGETS[0])]
        info[key] = {"n": d["n"], "t": d["t_synth"], "p": hw.p_depolarizing,
                     "noise_model": hw.noise_model, "qem_reliability": d["qem_reliability"],
                     "paper_full": d["ftqc_qubits"],
                     "paper_regime": {b: v["regime"] for b, v in by_budget.items()}}
        jobs.append((key, d["n"], d["t_synth"], hw.p_depolarizing, hw.noise_model))
    devices = {}
    for job in jobs:
        devices.setdefault(job[0].split("/")[0], []).append(job)
    with ProcessPoolExecutor(3) as pool:
        costs = dict(row for rows in pool.map(estimate_device, devices.values()) for row in rows)
    rows = {}
    for key, i in info.items():
        decisions = {}
        for tool in TOOLS:
            cost = qubits(costs[key]["partial"][tool])
            decisions[tool] = {str(b): "QEM" if i["qem_reliability"] >= 0.5 else
                               "PARTIAL_QEC" if cost and cost <= b else "GAP"
                               for b in QUBIT_BUDGETS}
        rows[key] = {**i, **costs[key], "decisions": decisions}
    out = {"versions": {k: version(k) for k in ("qdk", "qualtran")},
           "targets": TARGETS, "rows": rows, "nighthawk_shor": estimate(NIGHTHAWK)[1]}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    for target in TARGETS:
        print(f"\n{target}: physical qubits\n{'':46s}" + "".join(f"{t:>15s}" for t in TOOLS))
        for key, r in rows.items():
            print(f"{key:46s}" + "".join(f"{qubits(r[target][t]) or '-':>15}" for t in TOOLS))


if __name__ == "__main__":
    main()
