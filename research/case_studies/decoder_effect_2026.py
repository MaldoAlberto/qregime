"""Same experiment, other decoder: does the decision change?

Recomputes the logical error per round of two open datasets from their raw
decoder outputs, then decides the 75 circuits of decision_flips_2026.py with
each decoder's error suppression.

    python research/case_studies/decoder_effect_2026.py SYCAMORE_ZIP HARVARD_DIR

SYCAMORE_ZIP  google_qec3v5_experiment_data.zip, doi.org/10.5281/zenodo.6804040
HARVARD_DIR   folder with the d3_*_memory_*.npz and d5_*_memory.npz files of
              Zenodo.zip, doi.org/10.5281/zenodo.15685795

Without arguments it keeps the stored logical errors and only decides again.

Writes decoder_effect_2026_results.json. The best Harvard decoder combines
neural networks and is not rerun here: its published values are used. The three
Willow decoders are published values too (arXiv:2408.13687; the uncorrelated
matching one is from arXiv:2610.03869, on the same public dataset).
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decision_flips_2026 as study  # noqa: E402

from qregime.resources import MeasuredMemory, _load_fit  # noqa: E402

OUT = os.path.join(HERE, "decoder_effect_2026_results.json")
HARVARD_ROUNDS = 4


def sycamore(path):
    """Fit F = 1 - 2 p_L to an exponential from round 3, as in arXiv:2207.06431."""
    pattern = re.compile(r"surface_code_b(\w)_d(\d)_r(\d+)_center_\w+/"
                         r"obs_flips_predicted_by_(\w+)\.01$")
    counts = collections.defaultdict(lambda: [0, 0])
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            m = pattern.match(name)
            if not m or int(m[3]) < 3:
                continue
            actual = np.frombuffer(z.read(name.rsplit("/", 1)[0] + "/obs_flips_actual.01"), np.uint8)
            predicted = np.frombuffer(z.read(name), np.uint8)
            c = counts[m[4], int(m[2]), int(m[3]), m[1]]
            c[0] += int((actual != predicted).sum())
            c[1] += int((actual != ord("\n")).sum())
    out = {}
    for decoder in sorted({k[0] for k in counts}):
        error = {}
        for d in (3, 5):
            t, y, w = [], [], []
            for r in sorted({k[2] for k in counts}):
                cells = [counts[decoder, d, r, b] for b in "XZ"]
                p, n = np.mean([f / s for f, s in cells]), sum(s for _, s in cells)
                t.append(r)
                y.append(math.log(1 - 2 * p))
                w.append((1 - 2 * p) / (2 * math.sqrt(p * (1 - p) / n)))
            error[d] = (1 - math.exp(np.polyfit(t, y, 1, w=w)[0])) / 2
        out[decoder] = error
    return out


def harvard(folder):
    """Mean of both bases (and four quadrants at d = 3) after 4 rounds."""
    def error(suffix, files):
        p = np.mean([np.mean(z["predictions" + suffix] != z["observable_flips" + suffix])
                     for z in (np.load(os.path.join(folder, f)) for f in files)])
        return float((1 - (1 - 2 * p) ** (1 / HARVARD_ROUNDS)) / 2)
    d3 = [f"d3_{b}_memory_{q}.npz" for b in "XZ" for q in ("ul", "ur", "ll", "lr")]
    d5 = [f"d5_{b}_memory.npz" for b in "XZ"]
    return {"most_likely_error": {3: error("_lossto0", d3), 5: error("_lossto0", d5)},
            "most_likely_error_with_loss": {3: error("", d3), 5: error("", d5)},
            "neural_hybrid_with_loss (published)": {3: 1.33e-2, 5: 6.2e-3}}


#: Lambda and logical error per round at d = 7.
WILLOW = {"matching (published)": (1.56, 5.62e-3),
          "ensembled matching synthesis (published)": (2.04, 1.71e-3),
          "neural network (published)": (2.14, 1.43e-3)}


def stored(chip):
    with open(OUT) as f:
        return {k: (r["lambda"], r["error_per_round"]) for k, r in json.load(f)[chip].items()}


def main(sycamore_zip=None, harvard_dir=None):
    with open(os.path.join(HERE, "benchmark_counts.json")) as f:
        circuits = [c for c in json.load(f)["circuits"].values() if c["t"]]
    out = {}
    recomputed = {chip: stored(chip) for chip in ("google_sycamore", "harvard_atoms")
                  } if sycamore_zip is None else {chip: {k: (e[3] / e[5], e[5]) for k, e in rows.items()}
                  for chip, rows in (("google_sycamore", sycamore(sycamore_zip)),
                                     ("harvard_atoms", harvard(harvard_dir)))}
    for chip, d, decoders in (("google_sycamore", 5, recomputed["google_sycamore"]),
                              ("harvard_atoms", 5, recomputed["harvard_atoms"]),
                              ("google_willow", 7, WILLOW)):
        p = study.CHIPS[chip][0]
        out[chip] = {}
        for decoder, (lam, error) in decoders.items():
            fit = _load_fit(MeasuredMemory(lam, error, d))
            costs = [study.qec_costs(c, p, fit) for c in circuits]
            row = {"distance": d, "error_per_round": error, "lambda": lam, "decisions": {
                b: dict(collections.Counter(study.decide(c, p, k, b)
                                            for c, k in zip(circuits, costs)))
                for b in study.BUDGETS}}
            out[chip][decoder] = row
            print(f"{chip:16s}{decoder:42s}d={d} {error:.3%} "
                  f"Lambda {lam:.2f}  {row['decisions'][1_000_000]}")
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
