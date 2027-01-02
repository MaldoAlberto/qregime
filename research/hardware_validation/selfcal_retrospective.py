"""Would measured cz errors have improved the predictions? Uses saved runs only.

    python selfcal_retrospective.py        # seconds; writes selfcal_retrospective.json

The cz error of 50 couplers of ibm_fez comes from the diagnostic run (how often
each pair of shift_100 is right), and is used to predict the validation run made
4.5 hours before. Couplers that the diagnostic did not use get the median.
Not a validation: the data were known when this was written, and shift_100 is
in both runs. The GHZ circuits are not.
"""
import copy
import os
import sys
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study  # noqa: E402

from qregime import calibration, circuit  # noqa: E402
from qregime.simulate import DensityMatrix  # noqa: E402

DIAGNOSTIC, VALIDATION = (os.path.join(study.HERE, "runs", r)
                          for r in ("ibm_fez-20261231T2007", "ibm_fez-20261231T1548"))
CIRCUITS = ["shift_24", "shift_40", "shift_60", "shift_80", "shift_100", "ghz_24", "ghz_40", "ghz_60"]


def observed_pairs():
    """{pair: fraction of shots where both of its bits are right}."""
    p, total = study.read(DIAGNOSTIC, "predictions.json"), {}
    where, answer = {q: i for i, q in enumerate(p["measured_qubits"])}, int(p["answer"])
    for name, c in zip(p["order"], study.read(DIAGNOSTIC, "counts.json")):
        if name in ("zeros", "ones") or "read_all" in name:
            continue
        groups = p["groups"] if name == "all/all" else [p["groups"][int(name.split("/")[1])]]
        for a, b in (pair for g in groups for pair in g):
            mask = 1 << where[a] | 1 << where[b]
            good, shots = total.get((a, b), (0, 0))
            total[a, b] = (good + sum(v for k, v in c.items() if not (int(k) ^ answer) & mask),
                           shots + sum(c.values()))
    return {pair: good / shots for pair, (good, shots) in total.items()}


def pair_success(compiled, answer, cal, slots):
    """Probability that an isolated pair of a compiled circuit gives the right bits."""
    ops = [(op[0], tuple(slots.index(s) for s in op[1]), *op[2:]) for op in compiled["ops"] if set(op[1]) <= set(slots)]
    dm, qubits = DensityMatrix(2), [compiled["physical"][s] for s in slots]
    calibration._run({"ops": ops, "physical": qubits}, cal, 2, dm)
    probs = dm.probabilities().reshape(2, 2)                   # [bit of slot 1, bit of slot 0]
    for axis, (s, q) in enumerate(zip(slots, qubits)):
        right = [1 - cal.p01[q], cal.p10[q]]
        if answer >> compiled["final_pos"].index(s) & 1:
            right = [cal.p01[q], 1 - cal.p10[q]]
        probs = np.tensordot(probs, right, axes=([-1], [0])) if axis == 0 else probs @ right
    return float(probs)


def with_errors(data, errors, default):
    data = copy.deepcopy(data)
    for key, row in data["two_qubit"]["pairs"].items():
        if row["error"] < 0.5:
            row["error"] = errors.get(tuple(map(int, key.split(","))), default)
    return calibration.load(data)


def fitted_errors(compiled, answer):
    data, out = study.read(DIAGNOSTIC, "calibration.json"), {}
    slots_of = {tuple(sorted(compiled["physical"][s] for s in op[1])): tuple(op[1])
                for op in compiled["ops"] if op[0] == "2q"}
    cal = calibration.load(data)
    for pair, seen in observed_pairs().items():
        low, high, duration = 0.0, 0.5, cal.tq_pairs[pair][1]
        for _ in range(20):
            middle = cal.tq_pairs[pair] = ((low + high) / 2, duration)
            if pair_success(compiled, answer, cal, slots_of[pair]) > seen:
                low = middle[0]
            else:
                high = middle[0]
        out[pair] = low
    return out


def main():
    data = study.read(VALIDATION, "calibration.json")
    ibm, measured = calibration.load(data), study.read(VALIDATION, "analysis.json")["circuits"]
    n, (ops, ideal) = study.LARGE["shift_100"]
    compiled = calibration.compile_to_device(circuit.parse(study.source(n, ops)), ibm)
    errors = fitted_errors(compiled, next(iter(ideal)))
    median = float(np.median(list(errors.values())))
    calibrations = {"ibm": ibm, "per_coupler": with_errors(data, errors, median),
                    "one_median": with_errors(data, {}, median)}
    rows = {}
    for name in CIRCUITS:
        n, (ops, _) = study.LARGE[name]
        circ = circuit.parse(study.source(n, ops))
        compiled = calibration.compile_to_device(circ, ibm)       # the layout that really ran
        row = rows[name] = {"measured": measured[name]["measured"]}
        with mock.patch.object(calibration, "compile_to_device", lambda *a, **k: compiled):
            for key, cal in calibrations.items():
                row[key] = calibration.clifford_success(circ, cal)["success_fraction"]
        print(name, " ".join(f"{k} {v:.3f}" for k, v in row.items()))
    summary = {k: {"mean_abs_error": float(np.mean([abs(r[k] - r["measured"]) for r in rows.values()])),
                   "wrong_side_of_0.5": [c for c, r in rows.items() if (r[k] >= 0.5) != (r["measured"] >= 0.5)]}
               for k in calibrations}
    old = [calibration.load(study.read(DIAGNOSTIC, "calibration.json")).tq_pairs[p][0] for p in errors]
    study.save(study.HERE, "selfcal_retrospective.json", {
        "median_cz_error": {"ibm": float(np.median(old)), "fitted": median}, "summary": summary, "circuits": rows,
        "fitted_cz_errors": {f"{a},{b}": e for (a, b), e in sorted(errors.items())}})
    print(f"median cz error of {len(errors)} couplers: ibm {np.median(old):.4f}, fitted {median:.4f}\n{summary}")


if __name__ == "__main__":
    main()
