"""Measure the error of every cz with a short job (see SELFCAL.md).

    study.py calibrate --backend NAME             today's calibration (no QPU time)
    selfcal.py prepare RUN                        write the job
    git add RUN && git commit                     register it
    study.py submit RUN --yes ; study.py fetch RUN
    selfcal.py analyze RUN                        write calibration_measured.json
    selfcal.py rehearse                           all of it offline, with known errors

Binary randomized benchmarking on every pair at once: start in an eigenstate of
a random Pauli, run m layers of random one-qubit Cliffords and one cz, measure
the Pauli that the first one has become. Its mean is A f^m. The random gates
turn coherent errors into a plain decay, and A takes the readout error.
"""
import argparse
import copy
import os
import random
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study  # noqa: E402

from qregime import calibration  # noqa: E402
from qregime.simulate import DensityMatrix  # noqa: E402

DEPTHS, SEQUENCES, SHOTS, MAX_SECONDS = (2, 12, 36), 8, 256, 15
SECONDS_PER_SHOT = 17.0 / (30 * 2048)      # from the execution span of ibm_fez-20261231T2007
DEAD = 0.5                                 # calibrated cz error of a coupler that does not work
BAD_QUBIT = 0.01                           # one-qubit error that hides the cz error
H, S = np.array([[1, 1], [1, -1]]) / 2 ** 0.5, np.diag([1, 1j])
CZ = np.diag([1, 1, 1, -1]).astype(complex)


def cliffords():
    """The 24 one-qubit Cliffords, up to phase."""
    found, queue = [], [np.eye(2, dtype=complex)]
    while queue:
        u = queue.pop()
        if not any(abs(abs(np.trace(u.conj().T @ v)) - 2) < 1e-9 for v in found):
            found.append(u)
            queue += [H @ u, S @ u]
    return found


CLIFFORDS = cliffords()
TABLES = [calibration._pauli_table(u) for u in CLIFFORDS]      # I, X, Y, Z are 0 to 3
CZ_TABLE = calibration._pauli_table(CZ)
TO_Z = [next(i for i, (image, minus) in enumerate(TABLES) if image[p] == 3 and not minus[p]) for p in (1, 2, 3)]


def matchings(edges):
    """Split the couplers into groups where no qubit appears twice, as few as
    the largest number of couplers on one qubit (the lattice is bipartite)."""
    at, colors = {}, max(sum(q in e for e in edges) for q in {q for e in edges for q in e})
    for a, b in sorted(edges):
        free = [next(c for c in range(colors) if c not in at.setdefault(q, {})) for q in (a, b)]
        if free[0] != free[1]:             # swap the two colors on the path that starts at b
            path, q, c = [], b, free[0]
            while c in at[q]:
                path.append((q, at[q][c], c))
                q, c = at[q][c], sum(free) - c
            for x, y, c in path:
                at[x].pop(c), at[y].pop(c)
            for x, y, c in path:
                at[x][sum(free) - c], at[y][sum(free) - c] = y, x
        at[a][free[0]], at[b][free[0]] = b, a
    return [sorted({tuple(sorted((q, n[c]))) for q, n in at.items() if c in n}) for c in range(colors)]


def sequence(pair, depth, rng):
    """(lines of OpenQASM, qubits whose parity is read, parity without noise)."""
    lines = []

    def gate(u, q):
        for g in study.zsx(u):
            lines.append(f"sx ${q};" if g[0] == "sx" else f"rz({g[1]:.9f}) ${q};")
    start = rng.randrange(1, 16)
    pauli, minus = [start % 4, start // 4], False
    before = [CLIFFORDS[TO_Z[p - 1]].conj().T if p else np.eye(2) for p in pauli]
    for _ in range(depth):
        for i in (0, 1):
            k = rng.randrange(24)
            gate(CLIFFORDS[k] @ before[i], pair[i])
            image, sign = TABLES[k]
            minus ^= bool(sign[pauli[i]])
            pauli[i] = int(image[pauli[i]])
        before = [np.eye(2)] * 2
        lines.append(f"cz ${pair[0]}, ${pair[1]};")
        k = pauli[0] + 4 * pauli[1]
        minus ^= bool(CZ_TABLE[1][k])
        pauli = [int(CZ_TABLE[0][k]) % 4, int(CZ_TABLE[0][k]) // 4]
    for i in (0, 1):
        if pauli[i]:
            gate(CLIFFORDS[TO_Z[pauli[i] - 1]], pair[i])
    return lines, [q for q, p in zip(pair, pauli) if p], int(minus)


def prepare(run, edges=None):
    cal, rng = calibration.load(study.read(run, "calibration.json")), random.Random(study.SEED)
    works = [e for e in sorted(cal.tq_pairs) if cal.tq_pairs[e][0] < DEAD and (edges is None or e in edges)]
    groups = matchings(works)
    programs, checks = {}, {}
    for g, group in enumerate(groups):
        measured = [q for pair in group for q in pair]
        for depth in DEPTHS:
            for s in range(SEQUENCES):
                name = f"{g}/{depth}/{s}"
                text, checks[name] = [], []
                for pair in group:
                    lines, read, parity = sequence(pair, depth, rng)
                    text += lines
                    checks[name].append([[measured.index(q) for q in read], parity])
                programs[name] = "\n".join(
                    ["OPENQASM 3.0;", 'include "stdgates.inc";', f"bit[{len(measured)}] c;"] + text
                    + ["barrier " + ", ".join(f"${q}" for q in measured) + ";"]
                    + [f"c[{i}] = measure ${q};" for i, q in enumerate(measured)]) + "\n"
    order = list(programs)
    rng.shuffle(order)
    seconds = len(order) * SHOTS * SECONDS_PER_SHOT
    study.save(run, "programs.json", programs)
    study.save(run, "predictions.json", {
        "registered": study.now().isoformat(timespec="seconds"), "qregime": study.qregime.__version__,
        "shots": SHOTS, "max_seconds": MAX_SECONDS, "expected_seconds": round(seconds, 1), "order": order,
        "programs_sha256": study.digest(programs),
        "calibration_sha256": study.digest(study.read(run, "calibration.json")),
        "groups": groups, "checks": checks})
    print(f"{len(works)} couplers in {len(groups)} groups, {len(order)} programs x {SHOTS} shots, "
          f"about {seconds:.0f} s, limit {MAX_SECONDS} s")


def decay(values):
    """(f, standard error of f) of A f^m, from {m: one mean per sequence}."""
    depths = np.array(sorted(values))
    mean = np.array([np.mean(values[m]) for m in depths])
    # shots, or the spread between sequences if it is larger
    variance = np.array([max((1 - min(1.0, x * x) + 1 / SHOTS) / SHOTS, np.var(values[m], ddof=1))
                         / len(values[m]) for m, x in zip(depths, mean)])
    f = np.concatenate([np.linspace(0, 0.9, 181), np.linspace(0.9, 1, 4001)[1:]])
    basis = f[:, None] ** depths
    a = np.clip((basis * mean / variance).sum(1) / np.maximum((basis ** 2 / variance).sum(1), 1e-300), 0, 1)
    cost = ((a[:, None] * basis - mean) ** 2 / variance).sum(1)
    likely = f[cost <= cost.min() + 1]
    return float(f[cost.argmin()]), float(max(likely.max() - likely.min(), 5e-5) / 2)


def analyze(run):
    p, counts = study.read(run, "predictions.json"), study.read(run, "counts.json")
    if len(counts) != len(p["order"]):
        sys.exit(f"{len(counts)} results for {len(p['order'])} programs")
    data = study.read(run, "calibration.json")
    cal, seen = calibration.load(data), {}
    for name, c in zip(p["order"], counts):
        g, depth, _ = map(int, name.split("/"))
        total = sum(c.values())
        for pair, (bits, parity) in zip(p["groups"][g], p["checks"][name]):
            odd = sum(v for k, v in c.items() if sum(int(k) >> b & 1 for b in bits) % 2 != parity)
            seen.setdefault(tuple(pair), {}).setdefault(depth, []).append(1 - 2 * odd / total)
    pulses = np.mean([calibration._pulses(cal, u) for u in CLIFFORDS])
    out, new = {}, copy.deepcopy(data)
    for pair, values in sorted(seen.items()):
        f, sigma = decay(values)
        # process fidelity of a layer, without its one-qubit gates
        ones = np.prod([(1 - 1.5 * cal.sq_error[q]) ** pulses for q in pair])
        error = 0.8 * (1 - min(1.0, (15 * f + 1) / 16 / ones))
        # no signal even at the lowest depth, or a bad qubit: the cz error stays unknown
        lost = np.mean(values[DEPTHS[0]]) < 0.5 or max(cal.sq_error[q] for q in pair) > BAD_QUBIT
        key = f"{pair[0]},{pair[1]}"
        out[key] = {"error": error, "standard_error": 0.75 * sigma, "calibrated": cal.tq_pairs[pair][0],
                    "measured": not lost, "means": {str(m): v for m, v in values.items()}}
        if not lost:
            new["two_qubit"]["pairs"][key]["error"] = error
    kept = [r for r in out.values() if r["measured"]]
    errors, old = np.array([r["error"] for r in kept]), np.array([r["calibrated"] for r in kept])
    new["two_qubit"]["error"] = float(np.median(errors))
    new["source"] = f"{data.get('source', '')}; cz errors measured in {os.path.basename(os.path.normpath(run))}"
    study.save(run, "analysis.json", {"pairs": out, "median_error": float(np.median(errors)),
                                      "median_calibrated": float(np.median(old)),
                                      "not_measured": [k for k, r in out.items() if not r["measured"]]})
    study.save(run, "calibration_measured.json", new)
    print(f"cz error, median of {len(kept)}: measured {np.median(errors):.4f}, calibrated {np.median(old):.4f}; "
          f"median standard error {np.median([r['standard_error'] for r in kept]):.4f}; "
          f"{len(out) - len(kept)} couplers keep the calibrated value")
    return out


def simulated_counts(run, true_cal):
    """Counts of the written programs, each pair alone, under ``true_cal``."""
    p, programs = study.read(run, "predictions.json"), study.read(run, "programs.json")
    sx, rng, counts = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2, np.random.default_rng(study.SEED), []
    for name in p["order"]:
        lines, samples = {}, np.zeros(p["shots"], dtype=object)
        for line in programs[name].splitlines():
            if re.match(r"(rz|sx|cz)\b", line):
                lines.setdefault(int(re.search(r"\$(\d+)", line)[1]), []).append(line)
        where = {int(q): int(i) for i, q in re.findall(r"c\[(\d+)\] = measure \$(\d+);", programs[name])}
        owner = {q: pair for pair in p["groups"][int(name.split("/")[0])] for q in pair}
        ops = {}
        for line in programs[name].splitlines():
            q = [int(x) for x in re.findall(r"\$(\d+)", line)]
            if line.startswith("cz"):
                ops.setdefault(tuple(owner[q[0]]), []).append(
                    ("2q", tuple(owner[q[0]].index(x) for x in q), CZ, "cz"))
            elif re.match(r"(rz|sx)\b", line):
                angle = re.match(r"rz\((.*?)\)", line)
                m = np.diag([1, np.exp(1j * float(angle[1]))]) if angle else sx
                ops.setdefault(tuple(owner[q[0]]), []).append(("1q", (owner[q[0]].index(q[0]),), m))
        for pair, todo in ops.items():
            dm = DensityMatrix(2)
            calibration._run({"ops": todo, "physical": list(pair)}, true_cal, 2, dm)
            probs = np.clip(dm.probabilities(), 0, None)
            outcome = rng.choice(4, p=probs / probs.sum(), size=p["shots"])
            for i, q in enumerate(pair):
                bit = outcome >> i & 1
                flip = rng.random(p["shots"]) < np.where(bit, true_cal.p10[q], true_cal.p01[q])
                samples += (bit ^ flip).astype(object) << where[q]
        values, number = np.unique(samples.astype(str), return_counts=True)
        counts.append({str(v): int(k) for v, k in zip(values, number)})
    return counts


def rehearse(run, device="ibm_boston", edges=None, coherent=0.0, scale=(1, 8)):
    """The whole chain on a device whose cz errors are 1 to 8 times the
    calibrated ones, plus ``coherent`` radians of extra conditional phase.
    Returns {pair: (true error, analysis)}."""
    data = copy.deepcopy(calibration.load(device).data)
    study.save(run, "calibration.json", data)
    prepare(run, edges)
    cal, rng = calibration.load(data), np.random.default_rng(study.SEED)
    pairs, truth = data["two_qubit"].setdefault("pairs", {}), {}
    for group in study.read(run, "predictions.json")["groups"]:
        for a, b in group:
            error, duration = cal.tq_pairs[a, b]
            error *= rng.uniform(*scale)
            pairs[f"{a},{b}"] = {"error": error, "duration": duration,
                                 **({"conditional_phase": coherent} if coherent else {})}
            # average infidelity of a conditional phase c: (3/10)(1 - cos c)
            truth[f"{a},{b}"] = error + 0.3 * (1 - np.cos(coherent))
    study.save(run, "counts.json", simulated_counts(run, calibration.load(data)))
    result = analyze(run)
    return {k: (truth[k], result[k]) for k in result}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["prepare", "analyze", "rehearse"])
    parser.add_argument("run", nargs="?")
    args = parser.parse_args()
    if args.step == "rehearse":
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            pairs = [(t, r) for t, r in rehearse(folder).values() if r["measured"]]
        miss = np.array([r["error"] - t for t, r in pairs])
        pull = miss / [r["standard_error"] for _, r in pairs]
        print(f"against the true errors: mean {miss.mean():+.5f}, mean absolute {np.abs(miss).mean():.5f}, "
              f"within two standard errors {np.mean(np.abs(pull) <= 2):.0%}")
    elif not args.run:
        parser.error(f"{args.step} needs the folder of the run")
    else:
        {"prepare": prepare, "analyze": analyze}[args.step](os.path.abspath(args.run))


if __name__ == "__main__":
    main()
