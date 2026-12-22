"""Check the assumptions behind qregime's partial-QEC reliability with Stim.

``qregime.partial_qec`` computes reliability as (1 - p_L(d))**(n * T), with
p_L(d) from a threshold fit to Z-memory experiments of d rounds. This script
tests, with circuits built independently of Deltakit (which made the fits):

  1. small distances: is the fitted p_L(d) right for d = 3-11?
  2. both bases: a logical qubit fails by a logical X or a logical Z error,
     but the fits only see one of them. How large is the X-memory rate?
  3. composition: does error grow with the number of d-round intervals as
     the formula says? Memories of 4d and 8d rounds are compared with it.

It does NOT validate lattice surgery, magic-state factories or correlated
errors across patches; those stay modelling assumptions.

    python research/qec/validate_partial_qec.py      # about 1-2 min

Needs stim and pymatching. Writes validate_partial_qec_results.json.
"""
from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SECONDS_PER_POINT = 8.0
TARGET_FAILS = 400
BATCH = 20_000
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validate_partial_qec_results.json")

#: (one-qubit gate and idle, measurement flip, reset flip, idle during a
#: measurement layer and again during a reset layer) as multiples of the
#: two-qubit error p. Same channels as Deltakit's SI1000Noise and ToyNoise;
#: ToyNoise depolarizes by p/10 after a reset, which flips it with 2/3 of that.
NOISE = {"si1000": (0.1, 5.0, 2.0, 2.0), "toy": (0.1, 1.0, 0.2 / 3, 0.1)}


def noisy_circuit(basis: str, d: int, rounds: int, p: float, model: str):
    """Rotated-code memory with circuit noise and native CX, as in the fits."""
    import stim
    p1, pm, pr, pwait = (k * p for k in NOISE[model])
    clean = stim.Circuit.generated(f"surface_code:rotated_memory_{basis}",
                                   distance=d, rounds=rounds).flattened()
    qubits = sorted(clean.get_final_qubit_coordinates())
    out = stim.Circuit()
    for inst in clean:
        name = inst.name
        targets = [t.value for t in inst.targets_copy()] if name in (
            "R", "RX", "H", "CX", "MR", "M", "MX") else []
        idle = [q for q in qubits if q not in set(targets)]
        if name in ("R", "RX"):
            out.append(inst)
            out.append("Z_ERROR" if name == "RX" else "X_ERROR", targets, pr)
        elif name == "H":
            out.append(inst)
            out.append("DEPOLARIZE1", qubits, p1)
        elif name == "CX":
            out.append(inst)
            out.append("DEPOLARIZE2", targets, p)
            out.append("DEPOLARIZE1", idle, p1)
        elif name in ("MR", "M", "MX"):
            out.append("Z_ERROR" if name == "MX" else "X_ERROR", targets, pm)
            out.append(inst)
            if name == "MR":
                out.append("X_ERROR", targets, pr)
                out.append("DEPOLARIZE1", idle, pwait)   # while measuring
                out.append("DEPOLARIZE1", idle, pwait)   # while resetting
        else:
            out.append(inst)
    return out


def measure(task: tuple) -> dict:
    import pymatching
    basis, d, blocks, p, model, seed = task
    circuit = noisy_circuit(basis, d, blocks * d, p, model)
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True))
    sampler = circuit.compile_detector_sampler(seed=seed)
    shots = fails = 0
    start = time.time()
    # fixed-size batches: a slower machine takes fewer of the same samples
    while fails < TARGET_FAILS and time.time() - start < SECONDS_PER_POINT:
        dets, obs = sampler.sample(BATCH, separate_observables=True, bit_packed=True)
        predicted = matching.decode_batch(dets, bit_packed_shots=True, bit_packed_predictions=True)
        fails += int(np.any(predicted != obs, axis=1).sum())
        shots += BATCH
    p_fail = fails / shots
    return {"basis": basis, "d": d, "blocks": blocks, "p": p, "model": model,
            "seed": seed, "shots": shots, "fails": fails, "p_fail": p_fail,
            "stderr": math.sqrt(max(p_fail * (1 - p_fail), 1 / shots) / shots)}


def tasks() -> list:
    points = [("toy", 0.001, (3, 5, 7)), ("toy", 0.0014, (3, 5, 7)), ("toy", 0.003, (3, 5, 7, 9, 11)),
              ("si1000", 0.001, (3, 5, 7)), ("si1000", 0.002, (3, 5, 7, 9, 11))]
    out = [(b, d, 1, p, m) for m, p, ds in points for d in ds for b in "zx"]
    out += [(b, d, k, p, m) for m, p in (("toy", 0.003), ("si1000", 0.002))
            for d in (3, 5, 7) for k in (4, 8) for b in "zx"]
    return [t + (1000 + i,) for i, t in enumerate(out)]


def main():
    from qregime.resources import _load_fit, predicted_logical_error_rate
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 2))) as pool:
        rows = list(pool.map(measure, tasks()))
    for r in rows:
        r["model_p_L"] = predicted_logical_error_rate(r["d"], r["p"], _load_fit(r["model"]))
    at = {(r["model"], r["p"], r["d"], r["blocks"], r["basis"]): r for r in rows}

    def ratio(r, ref):
        return f"{r['p_fail'] / ref:5.2f}+-{r['stderr'] / ref:4.2f}"

    print("d-round memories: measured / fitted p_L\n  model   p       d   Z            X            X+Z")
    for (m, p, d, k, b), z in at.items():
        if k == 1 and b == "z":
            x, ref = at[m, p, d, 1, "x"], z["model_p_L"]
            print(f"  {m:7s} {p:.4f} {d:2d}   {ratio(z, ref)}  {ratio(x, ref)}  "
                  f"{(z['p_fail'] + x['p_fail']) / ref:5.2f}   fails {z['fails']}/{x['fails']}")
    print("\nlong memories: per-interval rate / that of a single d-round memory")
    for (m, p, d, k, b), r in at.items():
        if k > 1:
            # odd number of flips in k intervals: P = (1 - (1 - 2 e)^k) / 2
            e = (1 - (1 - 2 * r["p_fail"]) ** (1 / k)) / 2
            r["rate_per_interval"] = e
            print(f"  {m:7s} {p:.4f} d={d} {b} {k}d rounds: {e / at[m, p, d, 1, b]['p_fail']:.2f}"
                  f"  (/ fitted {e / r['model_p_L']:.2f}, fails {r['fails']})")
    with open(OUT, "w") as fh:
        json.dump({"noise_multiples_of_p": NOISE, "points": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
