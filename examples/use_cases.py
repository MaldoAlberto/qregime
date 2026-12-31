"""Concrete demos: which quantum use cases are possible, and on what hardware?

    python examples/use_cases.py          # about a minute

Part 1 runs five small problems on calibration-based noise models of real
devices and compares the answer with the exact one. Each tolerance is what the
problem needs, fixed before looking at the result. Expectation values are exact
(no shot noise). "mitigated" means perfect readout correction and zero-noise
extrapolation (quadratic, noise scales 1, 3, 5), so it is optimistic. "qregime" is the
default decision (50% reliability, 1,121 physical qubits): QEM means that the
signal survives the noise, not that the answer meets the tolerance.

Part 2 prices four problems of useful size with qregime's surface-code
estimator and its SD6 noise model. The logical counts come from the cited papers, or are counted here.

Nothing here runs on quantum hardware, and all small problems are solved
exactly by a laptop: "possible" does not mean "advantage".
"""
import itertools
import math
import os
import tempfile
import warnings

import numpy as np

import qregime
from qregime import calibration as cal
from qregime import circuit, simulate
from qregime.resources import MAX_DISTANCE

warnings.filterwarnings("ignore")
DEVICES = ("ibm_boston", "quantinuum_helios")
SCALES = (1, 3, 5)
RICHARDSON = np.array([15, -10, 3]) / 8


# ---- circuits: lists of (gate, angle or None, qubits) -----------------------

def qasm(n, ops):
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"]
    for gate, angle, qubits in ops:
        args = ",".join(f"q[{q}]" for q in qubits)
        lines.append(f"{gate}{'' if angle is None else f'({angle:.12f})'} {args};")
    return "\n".join(lines) + "\n"


def inverse(ops):
    return [(g, None if a is None else -a, q) for g, a, q in reversed(ops)]


def multiplexed_ry(angles, controls, target):
    """RY(angles[k]) on target, where k is the integer held by ``controls``."""
    if not controls:
        return [("ry", float(angles[0]), (target,))]
    low, high = np.split(np.asarray(angles, float), 2)
    cx = ("cx", None, (controls[-1], target))
    return (multiplexed_ry((low + high) / 2, controls[:-1], target) + [cx]
            + multiplexed_ry((low - high) / 2, controls[:-1], target) + [cx])


def flip_phase_of_ones(n):
    """Multiply the amplitude of |1...1> by -1, with a Gray-code walk."""
    ops = []
    for target in range(n):
        for i in range(2 ** target):
            gray = i ^ (i >> 1)
            sign = -1 if bin(gray).count("1") % 2 else 1
            ops.append(("u1", sign * math.pi / 2 ** (n - 1), (target,)))
            if target:
                nxt = (i + 1) % 2 ** target
                changed = gray ^ (nxt ^ (nxt >> 1))
                ops.append(("cx", None, (int(math.log2(changed)), target)))
    return ops


def bits(n):
    return (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1


# ---- five small problems ----------------------------------------------------
# Each returns: circuits [(n, ops)], answer(list of distributions) -> number,
# exact answer, tolerance, unit, note.

def split_assets():
    """Finance: split 8 assets into two groups with the least correlated pairs kept together."""
    n = 8
    rng = np.random.default_rng(7)
    edges = [(i, (i + 1) % n) for i in range(n)] + [(0, 4), (1, 5), (2, 6), (3, 7)]
    weights = rng.uniform(0.2, 1.0, len(edges))             # synthetic correlations
    z = bits(n)
    cut = sum(w * (z[:, a] != z[:, b]) for (a, b), w in zip(edges, weights))

    def ansatz(params):
        ops = [("h", None, (q,)) for q in range(n)]
        for gamma, beta in params.reshape(-1, 2):
            ops += [("rzz", -gamma * w, e) for e, w in zip(edges, weights)]
            ops += [("rx", 2 * beta, (q,)) for q in range(n)]
        return ops

    def value(params):
        psi = np.full(2 ** n, 2 ** (-n / 2), complex)
        for gamma, beta in params.reshape(-1, 2):
            psi = psi * np.exp(-1j * gamma * cut)
            for q in range(n):
                flipped = psi[np.arange(2 ** n) ^ (1 << q)]
                psi = math.cos(beta) * psi - 1j * math.sin(beta) * flipped
        return float(abs(psi) ** 2 @ cut)

    best, params = -1, None
    for _ in range(6):                                      # noiseless training
        x = rng.uniform(0, 1, 6)
        fx, step = value(x), 0.3
        while step > 1e-3:
            for y in [x + s * step * e for e in np.eye(6) for s in (1, -1)]:
                fy = value(y)
                if fy > fx:
                    x, fx = y, fy
                    break
            else:
                step /= 2
        if fx > best:
            best, params = fx, x
    ideal = best / cut.max()
    return ([(n, ansatz(params))], lambda p: float(p[0] @ cut / cut.max()), 1.0, 0.05,
            "of best split", f"random guess {cut.mean() / cut.max():.2f}, noiseless QAOA p=3 {ideal:.2f}")


def magnet(steps=10):
    """Materials: magnetization of 8 spins after a sudden field, time 1.5."""
    n, time = 8, 1.5
    dt = time / steps
    ops = []
    for _ in range(steps):
        ops += [("rx", -dt, (q,)) for q in range(n)]
        ops += [("rzz", -2 * dt, (q, q + 1)) for parity in (0, 1) for q in range(parity, n - 1, 2)]
        ops += [("rx", -dt, (q,)) for q in range(n)]
    z = 1 - 2 * bits(n)
    index = np.arange(2 ** n)
    h = np.diag(-(z[:, :-1] * z[:, 1:]).sum(1).astype(float))
    for q in range(n):
        h[index, index ^ (1 << q)] -= 1
    e, v = np.linalg.eigh(h)
    psi = v @ (np.exp(-1j * e * time) * v[0])
    magnetization = z.mean(1)
    return ([(n, ops)], lambda p: float(p[0] @ magnetization),
            float(abs(psi) ** 2 @ magnetization), 0.02, "magnetization", "")


def hydrogen():
    """Chemistry: energy of H2 at 0.75 angstrom (2-qubit Hamiltonian, O'Malley et al. 2016)."""
    g = dict(i=-0.4804, z0=0.3435, z1=-0.4347, zz=0.5716, xx=0.0910, yy=0.0910)
    repulsion = 0.7055                                      # 1 / (0.75 A in bohr)
    a, b = g["i"] - g["zz"], g["z0"] - g["z1"]
    exact = a - math.hypot(b, g["xx"] + g["yy"]) + repulsion
    theta = math.atan2(g["xx"] + g["yy"], b)
    # cos|q0=1,q1=0> + sin|q0=0,q1=1>, the only two states that mix
    prepare = [("x", None, (0,)), ("ry", -theta, (1,)), ("cx", None, (1, 0))]
    x_basis = [("h", None, (q,)) for q in (0, 1)]
    y_basis = [op for q in (0, 1) for op in (("sdg", None, (q,)), ("h", None, (q,)))]
    z = 1 - 2 * bits(2)
    parity = z[:, 0] * z[:, 1]

    def energy(p):
        return float(g["i"] + repulsion + p[0] @ (g["z0"] * z[:, 0] + g["z1"] * z[:, 1] + g["zz"] * parity)
                     + g["xx"] * (p[1] @ parity) + g["yy"] * (p[2] @ parity))
    return ([(2, prepare), (2, prepare + x_basis), (2, prepare + y_basis)], energy, exact, 0.0016,
            "hartree", "tolerance = chemical accuracy")


def option_price():
    """Pricing: a call option on an 8-point price grid, by amplitude estimation (2 Grover steps)."""
    prices = np.linspace(60, 160, 8)
    density = np.exp(-0.5 * ((np.log(prices / 100)) / 0.25) ** 2) / prices
    density /= density.sum()
    payoff = np.maximum(prices - 100, 0)
    load = []
    for level in range(3):                                  # most significant qubit first
        mass = density.reshape(2 ** level, 2, -1).sum(2)
        angles = 2 * np.arctan2(np.sqrt(mass[:, 1]), np.sqrt(mass[:, 0]))
        controls = list(range(3 - level, 3))                # integer order = grid order
        load += multiplexed_ry(angles, controls, 2 - level)
    a_ops = load + multiplexed_ry(2 * np.arcsin(np.sqrt(payoff / payoff.max())), [0, 1, 2], 3)
    flip_all = [("x", None, (q,)) for q in range(4)]
    grover = ([("z", None, (3,))] + inverse(a_ops) + flip_all + flip_phase_of_ones(4) + flip_all + a_ops)
    exact = float(density @ payoff)
    truth = math.asin(math.sqrt(exact / payoff.max()))
    k = 2
    one = bits(4)[:, 3]

    def price(p):
        angle = math.asin(math.sqrt(min(max(float(p[0] @ one), 0.0), 1.0)))
        branches = [(angle + m * math.pi) / (2 * k + 1) for m in range(k + 1)]
        branches += [(m * math.pi - angle) / (2 * k + 1) for m in range(1, k + 1)]
        return payoff.max() * math.sin(min(branches, key=lambda t: abs(t - truth))) ** 2
    return ([(4, a_ops + grover * k)], price, exact, 0.01 * exact, "dollars",
            "tolerance = 1%; the branch is chosen with the exact price, which helps the device")


def search():
    """Search: find 1 marked item among 16 (Grover, 3 steps)."""
    n, marked = 4, 11
    wrap = [("x", None, (q,)) for q in range(n) if not marked >> q & 1]
    h, x = [("h", None, (q,)) for q in range(n)], [("x", None, (q,)) for q in range(n)]
    step = wrap + flip_phase_of_ones(n) + wrap + h + x + flip_phase_of_ones(n) + x + h
    return ([(n, h + step * 3)], lambda p: float(p[0][marked]), 1.0, 0.5, "success probability",
            "one shot succeeds more often than not; a guess has 0.06")


SMALL = [split_assets, magnet, hydrogen, option_price, search]


def run_small(problem, device):
    circuits, answer, exact, tolerance, unit, note = problem()
    calibration = cal.load(device)
    ideal, raw, scaled = [], [], []
    for n, ops in circuits:
        circ = circuit.parse(qasm(n, ops))
        ideal.append(abs(simulate.statevector(circ)) ** 2)
        compiled = cal.compile_to_device(circ, calibration)
        levels = [cal.simulate_compiled(
            {**compiled, "ops": cal._fold(compiled["ops"], s)[0] if s > 1 else compiled["ops"]},
            calibration, n) for s in SCALES]
        raw.append(simulate.apply_readout_error(levels[0], *cal._readout(compiled, calibration)))
        scaled.append(levels)
    # Extrapolate the measured distributions, then evaluate: linear answers are unaffected.
    mitigated = [np.tensordot(RICHARDSON, np.array(levels), 1) for levels in scaled]
    gates = max(sum(op[0] == "2q" for op in cal.compile_to_device(
        circuit.parse(qasm(n, ops)), calibration)["ops"]) for n, ops in circuits)
    row = dict(exact=exact, tolerance=tolerance, unit=unit, note=note, two_qubit_gates=gates,
               ideal=answer(ideal), raw=answer(raw), mitigated=answer(mitigated))
    n, ops = circuits[0]
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "c.qasm")
        with open(path, "w") as f:
            f.write(qasm(n, ops))
        row["regime"] = qregime.decide_regime(path, calibration=device)["regime"]
    for key in ("ideal", "raw", "mitigated"):
        # a lucky noisy hit does not count if the noiseless circuit itself misses
        row[key + "_ok"] = abs(row[key] - exact) <= tolerance and row.get("ideal_ok", True)
    return row


# ---- four problems of useful size -------------------------------------------

def magnet_counts(side=10, time=10.0, steps=40, error=1e-2):
    """Second-order Trotter for a side x side Ising magnet: qubits and T gates."""
    rotations = steps * (2 * side * (side - 1) + side ** 2) + side ** 2
    t_each = math.ceil(3 * math.log2(rotations / error))    # Ross-Selinger leading term
    return side ** 2, rotations * t_each


# name, logical qubits, T gates (4 per Toffoli), deadline in seconds, source
LARGE = [
    ("Magnet 10x10, time 10", *magnet_counts(), 7 * 86400, "counted here, assuming 40 Trotter steps suffice"),
    ("Option pricing (autocallable)", 8000, 1.2e10, 1, "Chakrabarti et al., arXiv:2012.03819, Table 1"),
    ("FeMoco (nitrogen fixation)", 2142, 4 * 5.3e9, 30 * 86400, "Lee et al., arXiv:2011.03494, Table III"),
    ("Break RSA-2048", 1399, 4 * 6.5e9, 7 * 86400, "Gidney, arXiv:2505.15917, Table 5"),
]
WILLOW = qregime.MeasuredMemory(suppression=2.14, logical_error_per_round=1.43e-3, distance=7)
ASSUMPTIONS = [
    ("error 0.32% (2024 device)", dict(p_phys=3.2e-3)),
    ("measured Willow memory", dict(p_phys=3.2e-3, noise_model=WILLOW)),
    ("error 0.1%", dict(p_phys=1e-3)),
    ("error 0.03%", dict(p_phys=3e-4)),
]


def run_large(qubits, tcount, options):
    return qregime.estimate_ftqc(qubits, int(tcount), error_budget=0.1, **options)


def duration(s):
    for unit, size in (("years", 31557600), ("days", 86400), ("h", 3600), ("min", 60)):
        if s >= size:
            return f"{s / size:,.1f} {unit}"
    return f"{s:.1f} s"


def main():
    print("PART 1. Small problems on simulated devices\n")
    for problem, device in itertools.product(SMALL, DEVICES):
        r = run_small(problem, device)
        if device == DEVICES[0]:
            print(f"{problem.__doc__.strip()}\n  exact {r['exact']:.4f} {r['unit']}, needs +/-{r['tolerance']:.4f}"
                  f", noiseless circuit {r['ideal']:.4f}{' (' + r['note'] + ')' if r['note'] else ''}")
            if not r["ideal_ok"]:
                print("  the algorithm itself misses the tolerance, even without noise")
        mark = {True: "ok", False: "MISS"}
        print(f"  {device:18s} {r['two_qubit_gates']:4d} two-qubit gates   raw {r['raw']:.4f} {mark[r['raw_ok']]:4s}"
              f"  mitigated {r['mitigated']:.4f} {mark[r['mitigated_ok']]:4s}  qregime: {r['regime']}")
    print("\nPART 2. Useful sizes with the surface code (one magic-state factory)\n")
    for name, qubits, tcount, deadline, source in LARGE:
        print(f"{name}: {qubits:,} logical qubits, {tcount:.1e} T gates, useful within "
              f"{duration(deadline)} [{source}]")
        for label, options in ASSUMPTIONS:
            r = run_large(qubits, tcount, options)
            if not r["feasible"]:
                print(f"  {label:27s} not possible with code distances up to {MAX_DISTANCE}")
                continue
            late = r["runtime_s"] > deadline
            print(f"  {label:27s} {r['physicalQubits']:>12,} qubits, d={r['codeDistance']}, "
                  f"{duration(r['runtime_s'])}{'  TOO SLOW' if late else ''}")


if __name__ == "__main__":
    main()
