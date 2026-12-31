"""Why the prediction misses on the wide GHZ and hidden-shift circuits.

    python research/hardware_validation/bias_analysis.py RUN

Offline, about a minute per run. The GHZ, Bernstein-Vazirani and hidden-shift
circuits are Clifford, so qregime's own noise can be sampled at any width by
following Pauli errors. That separates two approximations of ``error_budget``
from noise that the model does not have. Nothing in the package is changed.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study  # noqa: E402

from qregime import calibration as C  # noqa: E402
from qregime import circuit  # noqa: E402

SHOTS, SEED = 8000, 5
PAULIS = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
X_PART, Z_PART = np.array([0, 1, 1, 0]), np.array([0, 0, 1, 1])      # of I, X, Y, Z


class Program(C._Program):
    """The model's noise as Pauli events; a qubit still in |0> does not relax."""

    def __init__(self):
        super().__init__()
        self.used = set()

    def apply_1q(self, m, q):
        self.used.add(q)
        super().apply_1q(m, q)

    def apply_2q(self, m, q0, q1):
        self.used.update((q0, q1))
        super().apply_2q(m, q0, q1)

    def relax(self, q, duration, t1, t2):
        if q in self.used:
            super().relax(q, duration, t1, t2)


def conjugation(u):
    """Index of U P U^dagger for every Pauli P (qubit 0 is the lowest digit)."""
    paulis = PAULIS if len(u) == 2 else [np.kron(b, a) for b in PAULIS for a in PAULIS]
    table = []
    for p in paulis:
        overlap = [abs(np.trace(r.conj().T @ u @ p @ u.conj().T)) / len(u) for r in paulis]
        table.append(int(np.argmax(overlap)))
        if max(overlap) < 1 - 1e-6:
            raise ValueError("the circuit is not Clifford")
    return np.array(table)


def flips(steps, n, rng):
    """Which qubits end flipped, per shot."""
    frame = np.zeros((n, SHOTS), dtype=np.int8)
    for kind, q, *rest in steps:
        if kind == "u":
            table = conjugation(rest[0])
            if len(q) == 1:
                frame[q[0]] = table[frame[q[0]]]
            else:
                k = table[frame[q[0]] + 4 * frame[q[1]]]
                frame[q[0]], frame[q[1]] = k % 4, k // 4
            continue
        probability, weights = rest
        hit = np.flatnonzero(rng.random(SHOTS) < probability)
        if weights is None:
            k = rng.integers(1, 4 ** len(q), len(hit))
            errors = [(k >> (2 * i)) & 3 for i in range(len(q))]
        else:
            errors = [rng.choice(3, p=weights, size=len(hit)) + 1]
        for slot, e in zip(q, errors):
            a = frame[slot, hit]
            x, z = X_PART[a] ^ X_PART[e], Z_PART[a] ^ Z_PART[e]
            frame[slot, hit] = np.where(x, np.where(z, 2, 1), np.where(z, 3, 0))
    return X_PART[frame]


def run_late(compiled, cal, n, sink, late=True):
    """``calibration._run`` for circuits of gates only, with every gate as late
    as possible. ``late=False`` gives the same schedule as ``_run``."""
    phys, ops, info = compiled["physical"], compiled["ops"], []
    for op in ops:
        if len(op[1]) == 1:
            p, pulses = phys[op[1][0]], C._pulses(cal, op[2])
            info.append((1 - (1 - cal.sq_error[p]) ** pulses, pulses * cal.sq_duration[p], 2))
        else:
            info.append((*cal.two_qubit(phys[op[1][0]], phys[op[1][1]]), 4))
    t, start = [0.0] * n, []
    for op, (_, duration, _) in zip(ops, info):
        start.append(max(t[s] for s in op[1]))
        for s in op[1]:
            t[s] = start[-1] + duration
    end = max(t)
    if late:
        t = [end] * n
        for j in reversed(range(len(ops))):
            start[j] = min(t[s] for s in ops[j][1]) - info[j][1]
            for s in ops[j][1]:
                t[s] = start[j]
    free, pending = [0.0] * n, [0.0] * n

    def flush(s):
        duration, pending[s] = pending[s], 0.0
        if duration > 1e-15:
            sink.relax(s, duration, cal.t1[phys[s]], cal.t2[phys[s]])
    for op, (error, duration, dims), begin in zip(ops, info, start):
        fidelity = 1.0
        for s in op[1]:
            pending[s] += begin - free[s]
            flush(s)
            fidelity *= C._relax_fidelity(duration, cal.t1[phys[s]], cal.t2[phys[s]])
        (sink.apply_1q if len(op[1]) == 1 else sink.apply_2q)(op[2], *op[1])
        lam = C._depolarizing_param(error, dims, fidelity)
        if lam > 0:
            sink.depolarize(op[1], lam)
        for s in op[1]:
            pending[s] += duration
            free[s] = begin + duration
    for s in range(n):
        pending[s] += end - free[s]
        flush(s)


def sample(compiled, cal, n, ideal, runner):
    """(quality, flip rate of each qubit) under the model's noise."""
    program, rng = Program(), np.random.default_rng(SEED)
    runner(compiled, cal, n, program)
    keys = list(ideal)
    bits = np.array([[k >> i & 1 for i in range(n)] for k in keys]).T
    bits = bits[:, rng.choice(len(keys), p=list(ideal.values()), size=SHOTS)]
    p01, p10 = (np.asarray(p)[:, None] for p in C._readout(compiled, cal))
    seen = bits ^ flips(program.steps, n, rng)[compiled["final_pos"]]
    seen = seen ^ (rng.random(seen.shape) < np.where(seen, p10, p01))
    measured = {}
    for column in seen.T:
        k = sum(1 << i for i in np.flatnonzero(column).tolist())
        measured[k] = measured.get(k, 0) + 1 / SHOTS
    return study.quality(measured, ideal, n), (seen ^ bits).mean(1)


def main(run):
    pred, analysis = study.read(run, "predictions.json"), study.read(run, "analysis.json")["circuits"]
    cal, totals = C.load(study.read(run, "calibration.json")), {}
    for name, counts in zip(pred["order"], study.read(run, "counts.json")):
        for k, v in counts.items():
            totals.setdefault(name, {}).setdefault(int(k), 0)
            totals[name][int(k)] += v
    rows, excess = {}, {}
    print("name        budget  harmless errors kept  and late gates  measured")
    for name, (n, (ops, _)) in {**study.SMALL, **study.LARGE}.items():
        if name.split("_")[0] not in ("ghz", "bv", "shift"):
            continue
        compiled = C.compile_to_device(circuit.parse(study.source(n, ops)), cal)
        ideal = {int(k): v for k, v in pred["circuits"][name]["ideal"].items()}
        early, rate = sample(compiled, cal, n, ideal, C._run)
        late, _ = sample(compiled, cal, n, ideal, run_late)
        row = rows[name] = {"budget": analysis[name]["error_budget"], "sampled": early,
                            "sampled_late": late, "measured": analysis[name]["measured"]}
        print(f"{name:10s}  {row['budget']:.3f}   {early:.3f}                 {late:.3f}           {row['measured']:.3f}")
        if name.startswith("shift"):
            (answer, _), = ideal.items()
            shots = sum(totals[name].values())
            real = np.array([sum(v for k, v in totals[name].items() if (k ^ answer) >> i & 1) / shots
                             for i in range(n)])
            qubits = [compiled["physical"][s] for s in compiled["final_pos"]]
            excess[name] = dict(zip(qubits, real - rate))
            row.update(flip_rate_model=float(rate.mean()), flip_rate_measured=float(real.mean()),
                       qubits_worse_than_model=float((real > rate).mean()))
    a, b = excess["shift_80"], excess["shift_100"]
    both = sorted(set(a) & set(b))
    correlation = float(np.corrcoef([a[q] for q in both], [b[q] for q in both])[0, 1])
    study.save(run, "bias_analysis.json", {"circuits": rows, "excess_correlation_shift_80_100": correlation})
    for name in excess:
        r = rows[name]
        print(f"{name}: flips per qubit {r['flip_rate_model']:.4f} model, {r['flip_rate_measured']:.4f} measured, "
              f"{r['qubits_worse_than_model']:.0%} of the qubits worse than the model")
    print(f"excess per qubit, shift_80 against shift_100: correlation {correlation:.2f}")


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
