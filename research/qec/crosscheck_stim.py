"""Check the shipped surface-code fits against an independent simulation.

The fits in src/qregime/data/threshold_fit_<noise>.json come from circuits
built and decoded with Deltakit. This script uses none of that code. It takes
Stim's own noiseless rotated-memory circuit, adds each noise model layer by
layer following the published definition, decodes with PyMatching, and
compares the logical error rate with the shipped fit:

    p_L(d) = A * (p / p_th) ** ((d + 1) / 2)     (per patch, per d rounds)

The points are not on the fitting grid, and d = 13 is beyond the fitted range.

Do not compare the fits with ``stim.Circuit.generated(..., p, p, p, p)``. Its
``before_round_data_depolarization=p`` puts an error p on every data qubit in
every round. The ``toy`` and ``si1000`` models charge p/10 per idle step, so
that circuit is a different and noisier model than ``toy``.

    pip install stim pymatching
    python research/qec/crosscheck_stim.py      # about 2 minutes on 4 cores
"""
from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "src", "qregime", "data")
OUT = os.path.join(HERE, "crosscheck_stim_results.json")

# Error rates in units of p.
#   gate1, idle   depolarizing after a one-qubit gate / on an idle qubit
#   reset, flip   wrong state after reset / wrong measurement result
#   resonator     extra depolarizing on data qubits while others are measured or reset
#   reset_depol, measure_depol   depolarizing after reset / measurement
#   native_x      X-basis reset and measurement are native: no H layers
NOISE = {
    "sd6": dict(gate1=1, idle=1, reset=1, flip=1, resonator=0, reset_depol=0,
                measure_depol=0, native_x=True),
    "si1000": dict(gate1=.1, idle=.1, reset=2, flip=5, resonator=2, reset_depol=0,
                   measure_depol=0, native_x=False),
    "toy": dict(gate1=.1, idle=.1, reset=0, flip=1, resonator=0, reset_depol=.1,
                measure_depol=.1, native_x=False),
}
POINTS = {
    "sd6": ((5, .0025), (7, .0025), (9, .0025), (7, .0035), (11, .0035), (13, .003)),
    "si1000": ((5, .00125), (7, .00125), (7, .00175), (9, .00175), (11, .00225), (13, .002)),
    "toy": ((5, .0025), (7, .0025), (7, .0035), (9, .0035), (11, .0045), (13, .004)),
}
BATCH, MAX_SHOTS, TARGET_FAILS = 50_000, 800_000, 250


def noisy_memory(d: int, p: float, model: str):
    """Z-memory over d rounds with ``model`` noise added to Stim's circuit."""
    import stim

    rate = {k: v * p for k, v in NOISE[model].items() if k != "native_x"}
    native_x = NOISE[model]["native_x"]
    clean = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d).flattened()
    qubits = {t.value for op in clean if op.name in ("R", "M", "MR") for t in op.targets_copy()}
    out = stim.Circuit()

    def add(channel, targets, probability):
        if targets and probability > 0:
            out.append(channel, sorted(targets) if channel != "DEPOLARIZE2" else targets, probability)

    def reset(targets):
        out.append("R", targets)
        add("X_ERROR", targets, rate["reset"])
        add("DEPOLARIZE1", targets, rate["reset_depol"])

    last_round = max(i for i, op in enumerate(clean) if op.name == "MR")
    for i, op in enumerate(clean):
        targets = [t.value for t in op.targets_copy()] if op.name in ("R", "M", "MR", "H", "CX") else []
        others = qubits - set(targets)
        if op.name == "R":
            reset(targets)
        elif op.name == "H":
            out.append(op)
            if not native_x:
                add("DEPOLARIZE1", targets, rate["gate1"])
                add("DEPOLARIZE1", others, rate["idle"])
        elif op.name == "CX":
            out.append(op)
            add("DEPOLARIZE2", targets, p)
            add("DEPOLARIZE1", others, rate["idle"])
        elif i == last_round:       # measured together with the data qubits
            out.append("M", targets, rate["flip"])
        elif op.name == "MR":       # two steps: measure, then reset
            out.append("M", targets, rate["flip"])
            add("DEPOLARIZE1", targets, rate["measure_depol"])
            for _ in range(2):
                add("DEPOLARIZE1", others, rate["idle"])
                add("DEPOLARIZE1", others, rate["resonator"])
            reset(targets)
        elif op.name == "M":
            out.append("M", targets, rate["flip"])
        else:
            out.append(op)
    return out


def measure(job):
    import numpy as np
    import pymatching

    model, d, p = job
    circuit = noisy_memory(d, p, model)
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True))
    sampler = circuit.compile_detector_sampler(seed=1000 * d + round(p * 1e6))
    shots = fails = 0
    while shots < MAX_SHOTS and fails < TARGET_FAILS:
        detectors, observed = sampler.sample(BATCH, separate_observables=True)
        fails += int(np.count_nonzero(matching.decode_batch(detectors)[:, 0] != observed[:, 0]))
        shots += BATCH
    return {"noise_model": model, "d": d, "p": p, "shots": shots, "fails": fails}


def main():
    fits = {}
    for model in NOISE:
        with open(os.path.join(DATA, f"threshold_fit_{model}.json")) as f:
            fits[model] = json.load(f)
    jobs = [(m, d, p) for m, points in POINTS.items() for d, p in points]
    with ProcessPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 2) - 2))) as pool:
        rows = list(pool.map(measure, jobs))
    print("noise     d  p         simulated p_L         fit        fit / simulated")
    for r in rows:
        fit = fits[r["noise_model"]]
        r["p_L"] = r["fails"] / r["shots"]
        r["stderr"] = math.sqrt(r["p_L"] * (1 - r["p_L"]) / r["shots"])
        r["fit"] = fit["A"] * (r["p"] / fit["p_th"]) ** ((r["d"] + 1) / 2)
        r["ratio"] = r["fit"] / r["p_L"]
        print(f"{r['noise_model']:7s} {r['d']:3d}  {r['p']:.5f}  {r['p_L']:.2e} +/- {r['stderr']:.0e}"
              f"   {r['fit']:.2e}   {r['ratio']:.2f}")
    low, high = min(r["ratio"] for r in rows), max(r["ratio"] for r in rows)
    print(f"fit / simulated between {low:.2f} and {high:.2f}")
    with open(OUT, "w") as f:
        json.dump({"ratio_min": low, "ratio_max": high, "rows": rows}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
