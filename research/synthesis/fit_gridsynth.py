"""Fit the T-count of a single-qubit Rz rotation synthesized with gridsynth.

qregime charges every arbitrary-angle rotation the T-count that Ross-Selinger
gridsynth (arXiv:1403.2975) needs to approximate it to spectral-norm error eps.
Their analysis gives 3*log2(1/eps) + O(log log(1/eps)) T gates for a typical
angle; this script measures the constants with pygridsynth, the open-source
implementation, so qregime can use a closed form without that dependency.

Run: python research/synthesis/fit_gridsynth.py  (needs: pip install pygridsynth)
Writes research/synthesis/gridsynth_fit.json.
"""
import json
import math
import os
import time

import mpmath
import numpy as np
from pygridsynth.gridsynth import gridsynth_gates

EPSILONS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12]
N_ANGLES = 40
SEED = 1312


def t_count(theta: float, eps: float) -> int:
    mpmath.mp.dps = max(30, int(-math.log10(eps)) * 3 + 20)
    gates = gridsynth_gates(theta=mpmath.mpf(theta), epsilon=mpmath.mpf(eps))
    return gates.count("T")


def main():
    rng = np.random.default_rng(SEED)
    # generic angles: avoid multiples of pi/4, which are Clifford or exact T
    angles = rng.uniform(0, 2 * math.pi, N_ANGLES)
    rows = []
    t0 = time.time()
    for eps in EPSILONS:
        counts = [t_count(float(a), eps) for a in angles]
        rows.append({"epsilon": eps, "log2_inv_eps": math.log2(1 / eps),
                     "t_mean": float(np.mean(counts)), "t_std": float(np.std(counts)),
                     "t_min": int(min(counts)), "t_max": int(max(counts))})
        print(f"eps={eps:.0e}  T mean {rows[-1]['t_mean']:.1f} +/- {rows[-1]['t_std']:.1f}"
              f"  [{rows[-1]['t_min']}, {rows[-1]['t_max']}]")
    x = np.array([r["log2_inv_eps"] for r in rows])
    y = np.array([r["t_mean"] for r in rows])
    slope, intercept = np.polyfit(x, y, 1)
    resid = float(np.max(np.abs(y - (slope * x + intercept))))
    out = {
        "method": "pygridsynth gridsynth_gates, Rz(theta), uniform random theta",
        "n_angles": N_ANGLES, "seed": SEED,
        "fit": {"slope": float(slope), "intercept": float(intercept),
                "max_abs_residual_of_mean": resid,
                "form": "T(eps) = slope * log2(1/eps) + intercept"},
        "rows": rows, "seconds": time.time() - t0,
    }
    print(f"fit: T = {slope:.3f} log2(1/eps) + {intercept:.2f}  (max residual {resid:.2f})")
    path = os.path.join(os.path.dirname(__file__), "gridsynth_fit.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
