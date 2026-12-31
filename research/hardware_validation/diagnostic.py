"""Where does the noise that qregime lacks come from? (see DIAGNOSTIC.md)

    diagnostic.py prepare RUN --source OLD_RUN    after ``study.py calibrate``
    study.py submit RUN --yes ; study.py fetch RUN
    diagnostic.py analyze RUN

``shift_100`` is 50 independent pairs of qubits, so each pair can run with the
other 49 active or idle, and be read together with them or not, without any
other change to its own gates.
"""
import argparse
import os
import random
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bias_analysis  # noqa: E402
import study  # noqa: E402

from qregime import calibration, circuit  # noqa: E402

CIRCUIT, SEPARATION, MAX_SECONDS = "shift_100", 3, 60
SHARE = 0.5              # part of the excess that a cause must explain


def qubits(line):
    return [int(q) for q in re.findall(r"\$(\d+)", line)]


def groups_of(pairs, edges):
    """Groups of pairs at least SEPARATION couplers apart."""
    near = {}
    for a, b in edges:
        near.setdefault(a, set()).add(b)
        near.setdefault(b, set()).add(a)
    groups = []
    for pair in sorted(pairs):
        zone = set(pair)
        for _ in range(SEPARATION - 1):
            zone |= {n for q in zone for n in near.get(q, ())}
        fits = [g for g in groups if not any(zone & set(other) for other in g)]
        if fits:
            min(fits, key=len).append(pair)
        else:
            groups.append([pair])
    return groups


def variant(text, active, read, others="idle"):
    """The program with only ``active`` qubits running and ``read`` measured.
    With others="single", the rest keep their one-qubit gates."""
    out = []
    for line in text.splitlines():
        q = qubits(line)
        if line.startswith("barrier") or not q:
            out.append(line)
        elif "measure" in line:
            if q[0] in read:
                out.append(line)
        elif set(q) <= active or (others == "single" and len(q) == 1):
            out.append(line)
    return "\n".join(out) + "\n"


def readout_reference(text, one):
    """All qubits in |0> or |1>, all read at once."""
    kept = [line for line in text.splitlines() if not re.match(r"(rz|sx|cz)\b", line)]
    at = next(i for i, line in enumerate(kept) if line.startswith("barrier"))
    flips = [f"sx ${q};" for q in qubits(kept[at]) for _ in range(2)] if one else []
    return "\n".join(kept[:at] + flips + kept[at:]) + "\n"


def programs_of(text, groups):
    everyone = {q for g in groups for pair in g for q in pair}
    out = {"all/all": text, "zeros": readout_reference(text, False), "ones": readout_reference(text, True)}
    for i, group in enumerate(groups):
        mine = {q for pair in group for q in pair}
        out[f"all/{i}"] = variant(text, everyone, mine)
        out[f"single/{i}"] = variant(text, mine, mine, "single")
        out[f"alone/{i}"] = variant(text, mine, mine)
        out[f"alone_read_all/{i}"] = variant(text, mine, everyone)
    return out


def prepare(run, source):
    n, (ops, ideal) = study.LARGE[CIRCUIT]
    text = study.read(source, "programs.json")[CIRCUIT]
    compiled = calibration.compile_to_device(circuit.parse(study.source(n, ops)),
                                             calibration.load(study.read(source, "calibration.json")))
    if study.to_openqasm3(compiled) != text:
        sys.exit("the source run was made with another version of qregime")
    cal = calibration.load(study.read(run, "calibration.json"))
    pairs = sorted({tuple(sorted(qubits(line))) for line in text.splitlines() if line.startswith("cz")})
    if len(pairs) * 2 != n or any(p not in cal.tq_pairs or cal.tq_pairs[p][0] >= 0.5 for p in pairs):
        sys.exit("a pair overlaps with another or its coupler does not work today")
    groups = groups_of(pairs, cal.edges)
    programs = programs_of(text, groups)
    _, rate = bias_analysis.sample(compiled, cal, n, ideal, calibration._run)
    order, rng = [], random.Random(study.SEED)
    for _ in range(study.REPEATS):
        block = list(programs)
        rng.shuffle(block)
        order += block
    (answer, _), = ideal.items()
    study.save(run, "programs.json", programs)
    study.save(run, "predictions.json", {
        "registered": study.now().isoformat(timespec="seconds"), "qregime": study.qregime.__version__,
        "source": os.path.basename(os.path.normpath(source)), "shots": study.SHOTS,
        "max_seconds": MAX_SECONDS, "order": order, "programs_sha256": study.digest(programs),
        "calibration_sha256": study.digest(study.read(run, "calibration.json")),
        "groups": groups, "measured_qubits": [compiled["physical"][s] for s in compiled["final_pos"]],
        "answer": str(answer), "model_flip_rate": rate.tolist()})
    print(f"{len(groups)} groups of {[len(g) for g in groups]} pairs, {len(programs)} programs x "
          f"{study.REPEATS}; the model predicts {rate.mean():.4f} flips per qubit")


def bit_rates(counts, n):
    """Probability of reading 1, per classical bit."""
    total = sum(counts.values())
    ones = np.zeros(n)
    for k, v in counts.items():
        ones[[i for i in range(n) if int(k) >> i & 1]] += v
    return ones / total


def analyze(run):
    p, counts = study.read(run, "predictions.json"), study.read(run, "counts.json")
    if len(counts) != len(p["order"]):
        sys.exit(f"{len(counts)} results for {len(p['order'])} programs")
    where, n = {q: i for i, q in enumerate(p["measured_qubits"])}, len(p["measured_qubits"])
    want = np.array([int(p["answer"]) >> i & 1 for i in range(n)])
    seen = {}
    for name, c in zip(p["order"], counts):
        seen.setdefault(name, []).append(bit_rates(c, n))
    repeats = [np.abs(r - want).mean() for r in seen["all/all"]]
    mean = {name: np.mean(r, axis=0) for name, r in seen.items()}
    bits = [[where[q] for pair in g for q in pair] for g in p["groups"]]

    def collect(kind):
        out = np.zeros(n)
        for i, b in enumerate(bits):
            out[b] = np.abs(mean[f"{kind}/{i}"] - want)[b]
        return out
    full, model = np.abs(mean["all/all"] - want), np.array(p["model_flip_rate"])
    alone, single, crowd = collect("alone"), collect("single"), collect("all")
    effects = {
        "total excess": full - model,
        "already there when alone": alone - model,
        "one-qubit gates of the others": single - alone,
        "cz gates of the others": crowd - single,
        "readout of the others": full - crowd,
        "readout of the others, they stay in |0>": collect("alone_read_all") - alone,
    }
    # pairs are the independent unit
    pairs = np.array([[where[q] for q in pair] for g in p["groups"] for pair in g])
    picks = np.random.default_rng(study.SEED).integers(0, len(pairs), size=(4000, len(pairs)))
    out, total = {}, effects["total excess"][pairs].mean(1)[picks].mean(1)
    for name, e in effects.items():
        resampled = e[pairs].mean(1)[picks].mean(1)
        share = resampled / total
        out[name] = {"flips_per_qubit": float(e.mean()),
                     "interval_95": np.percentile(resampled, [2.5, 97.5]).tolist(),
                     "share": float(e.mean() / effects["total excess"].mean()),
                     "share_interval_95": np.percentile(share, [2.5, 97.5]).tolist()}
        out[name]["main_cause"] = bool(name != "total excess" and out[name]["share_interval_95"][0] >= SHARE)
    cal = calibration.load(study.read(run, "calibration.json"))
    q = p["measured_qubits"]
    readout = {"measured": [float(mean["zeros"].mean()), float(1 - mean["ones"].mean())],
               "calibration": [float(np.mean([cal.p01[x] for x in q])), float(np.mean([cal.p10[x] for x in q]))]}
    study.save(run, "analysis.json", {"effects": out, "readout_0_and_1": readout,
                                      "flip_rate_model": float(model.mean()),
                                      "flip_rate_all_active": float(full.mean()), "repeats": repeats})
    print(f"flips per qubit: model {model.mean():.4f}, measured {full.mean():.4f}, repeats "
          + " ".join(f"{r:.4f}" for r in repeats))
    for name, e in out.items():
        print(f"{name:42s} {e['flips_per_qubit']:+.4f}  share {e['share']:+.0%} "
              f"[{e['share_interval_95'][0]:+.0%}, {e['share_interval_95'][1]:+.0%}]"
              + ("  MAIN CAUSE" if e["main_cause"] else ""))
    print("readout error of 0 and 1:", readout)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["prepare", "analyze"])
    parser.add_argument("run")
    parser.add_argument("--source", help="run whose shift_100 program is reused")
    args = parser.parse_args()
    if args.step == "prepare":
        if not args.source:
            parser.error("prepare needs --source")
        prepare(os.path.abspath(args.run), os.path.abspath(args.source))
    else:
        analyze(os.path.abspath(args.run))
