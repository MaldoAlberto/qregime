"""Does the two-qubit error predict the error suppression measured on other processors?

Every published surface-code memory we found with both a measured Lambda (the
factor by which the logical error per round falls when the distance grows by
two) and a two-qubit error is compared with three predictions that use only
that two-qubit error p:

  threshold_1pct   Lambda = 1% / p, the threshold of Azure QRE and Qualtran
  fit_si1000       Lambda = p_th / p with qregime's SI1000 fit
  sim_si1000       Lambda of simulated SI1000 memories at that p, same distances
  sim_toy          the same for the noise model of qregime's ion profile

The simulations matter near threshold, where p_th / p is not accurate. They are
decoded with uncorrelated matching; the experiments use better decoders.

    python research/case_studies/published_lambda_2026.py     # about a minute

Writes published_lambda_2026_results.json. Needs stim and pymatching.
"""
from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "qec"))
from validate_partial_qec import noisy_circuit  # noqa: E402

from qregime import resources  # noqa: E402

OUT = os.path.join(HERE, "published_lambda_2026_results.json")
ROUNDS = 10
SHOTS, BATCH = 400_000, 20_000

#: p is the depolarizing probability: 1.25 x average error, or the Pauli error
#: itself. "distances" are the ones behind the measured Lambda.
DEVICES = {
    "google_sycamore_2022": {
        "p": 6.05e-3, "p_from": "CZ Pauli error 6.05e-3 (Table I)",
        "lambda": 3.028 / 2.914, "lambda_from": "3.028% / 2.914% per cycle",
        "distances": (3, 5), "decoder": "tensor network", "source": "arXiv:2207.06431"},
    "google_willow_2024": {
        "p": 1.25 * 3.3e-3, "p_from": "mean CZ average error 0.33% (Willow spec sheet, chip 1)",
        "lambda": 2.14, "lambda_err": 0.02, "distances": (3, 5, 7),
        "decoder": "neural network", "source": "arXiv:2408.13687",
        "note": "uncorrelated matching gives 1.56 on the same data (arXiv:2610.03869)"},
    "ustc_zuchongzhi_2025": {
        "p": 1.25 * 5.43e-3, "p_from": "average two-qubit error 0.543%, taken as average infidelity",
        "lambda": 1.40, "lambda_err": 0.06, "distances": (3, 5, 7),
        "decoder": "see source", "source": "PRL 135, 260601"},
    "harvard_atoms_2025": {
        "p": 1.25 * 5e-3, "p_from": "CZ fidelity up to 99.5%, 99.3% at short gate spacing",
        "lambda": 2.14, "lambda_err": 0.13, "distances": (3, 5),
        "decoder": "machine learning with atom-loss data", "source": "arXiv:2506.20661",
        "note": "most-likely-error decoding without loss data gives 1.24(5)"},
    "ibm_nighthawk_2026": {
        "p": 1.25 * 1.6e-3, "p_from": "median CZ error 0.16%",
        "lambda": math.sqrt(1.68 * 1.85), "lambda_from": "geometric mean of 1.68 (Z) and 1.85 (X)",
        "distances": (3, 5), "decoder": "maximum likelihood", "source": "arXiv:2610.23840",
        "note": "distances 3 and 6 in one direction, the other fixed at 3"},
}


def sample(task):
    import pymatching
    model, p, d, seed = task
    circuit = noisy_circuit("z", d, ROUNDS, p, model)
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True))
    sampler = circuit.compile_detector_sampler(seed=seed)
    fails = shots = 0
    while shots < SHOTS and fails < 4_000:
        dets, obs = sampler.sample(BATCH, separate_observables=True, bit_packed=True)
        fails += int(np.any(matching.decode_batch(
            dets, bit_packed_shots=True, bit_packed_predictions=True) != obs, axis=1).sum())
        shots += BATCH
    per_round = (1 - (1 - 2 * fails / shots) ** (1 / ROUNDS)) / 2
    return {"fails": fails, "shots": shots, "error_per_round": per_round}


def suppression(points):
    """Lambda from a straight-line fit of log(error per round) against (d + 1) / 2."""
    ds = sorted(points)
    slope = np.polyfit([(d + 1) / 2 for d in ds],
                       [math.log(points[d]["error_per_round"]) for d in ds], 1)[0]
    return math.exp(-slope)


#: Logical error per round at one distance, for the two chips that publish d = 7.
MEASURED_AT_7 = {"google_willow_2024": 1.43e-3, "ustc_zuchongzhi_2025": 7.83e-3}


def shor_like_cost(name):
    """qregime's cheapest code for the Shor-like circuit (T = 66,313), with its
    SI1000 fit and with the measured suppression extrapolated from d = 7. The
    measured search goes past the tool's limit of d = 51, up to 151."""
    x, targets = DEVICES[name], {"full": 0.008, "partial": -math.log(0.502)}

    def cheapest(d_max):
        points = list(resources.code_points(16, 66_313, x["p"],
                                            resources._load_fit("si1000"), d_max))
        out = {}
        for target, budget in targets.items():
            best = min((c for c in points if c["failure_bound"] <= budget),
                       key=lambda c: c["cost_qubits"], default=None)
            out[target] = best and {k: best[k] for k in ("d", "cost_qubits")}
        return out

    def measured(d, *_):  # same error assumed in both bases, over d rounds
        eps = MEASURED_AT_7[name] * x["lambda"] ** ((7 - d) / 2)
        return 1 - (1 - min(eps, 0.5)) ** (2 * d)

    result = {"si1000": cheapest(51) if x["p"] < resources._load_fit("si1000")["p_th"] else None}
    with mock.patch.object(resources, "logical_failure_rate", measured):
        result["measured"] = cheapest(151)
    return result


def main():
    tasks = [(m, x["p"], d, 100 * i + d) for i, x in enumerate(DEVICES.values())
             for m in ("si1000", "toy") for d in x["distances"]]
    with ProcessPoolExecutor(4) as pool:
        sampled = dict(zip([t[:3] for t in tasks], pool.map(sample, tasks)))
    p_th = resources._load_fit("si1000")["p_th"]
    rows = {}
    for name, x in DEVICES.items():
        row = {**x, "threshold_1pct": 0.01 / x["p"], "fit_si1000": p_th / x["p"]}
        for m in ("si1000", "toy"):
            points = {d: sampled[m, x["p"], d] for d in x["distances"]}
            row[f"sim_{m}"] = suppression(points)
            row[f"sim_{m}_points"] = points
        if name in MEASURED_AT_7:
            row["shor_like"] = shor_like_cost(name)
        rows[name] = row
        print(f"{name:22s} p={x['p']:.5f} measured={x['lambda']:.2f} " + " ".join(
            f"{k}={row[k]:.2f}" for k in ("threshold_1pct", "fit_si1000", "sim_si1000", "sim_toy")),
              row.get("shor_like", ""))
    with open(OUT, "w") as f:
        json.dump({"rounds": ROUNDS, "devices": rows}, f, indent=1)


if __name__ == "__main__":
    main()
