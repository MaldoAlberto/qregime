"""Do the threshold fits (d = 5 to 11) hold at larger distances?

Samples Z memories at d = 13 to 21 with the same Deltakit circuits, noise
models and decoder as fit_threshold_deltakit.py, and compares the failures with
the fitted formula. The points are not used in any fit.

    python research/qec/validate_large_distance.py [noise ...]   # ~15 min each

Writes validate_large_distance_results.json. Needs deltakit.
"""
import json
import math
import os
import sys

import fit_threshold_deltakit as fits

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "validate_large_distance_results.json")
DATA = os.path.join(HERE, "..", "..", "src", "qregime", "data", "threshold_fit_{}.json")
POINTS = {"sd6": (0.003, 0.004, 0.005), "si1000": (0.0015, 0.002, 0.0025, 0.003),
          "toy": (0.003, 0.004, 0.005, 0.006)}
DISTANCES = (13, 15, 17, 21)


def compare(model: str, points: list[dict]) -> list[dict]:
    with open(DATA.format(model)) as f:
        fit = json.load(f)
    rows = []
    for r in points:
        predicted = fit["A"] * (r["p"] / fit["p_th"]) ** ((r["d"] + 1) / 2)
        rows.append({"model": model, "d": r["d"], "p": r["p"], "fails": r["fails"],
                     "shots": r["shots"], "predicted_p_L": predicted,
                     "ratio": r["fails"] / r["shots"] / predicted,
                     "ratio_stderr": math.sqrt(max(r["fails"], 1)) / r["shots"] / predicted})
    return rows


def main():
    fits.MAX_SHOTS, fits.MIN_FAILS = 400_000, 100
    rows = []
    for model in sys.argv[1:] or POINTS:
        noise = fits.GRIDS[model][0]
        points = []
        for d in DISTANCES:
            for p in reversed(POINTS[model]):
                points.append({"d": d, "p": p, **fits.measure(d, noise(p=p))})
                print(model, d, p, points[-1]["fails"], points[-1]["shots"], flush=True)
        rows += compare(model, points)
    with open(OUT, "w") as f:
        json.dump({"points": rows}, f, indent=1)


if __name__ == "__main__":
    main()
