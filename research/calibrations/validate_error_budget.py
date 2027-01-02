"""How close is ``calibration.error_budget`` to the simulation it replaces above 20 qubits?

Runs both, and the older two-qubit proxy, on circuits of 6 to 12 qubits with
four device calibrations. The simulation is exact up to 10 qubits and uses
trajectories for 12.

    python research/calibrations/validate_error_budget.py     # about a minute

Writes validate_error_budget_results.json.
"""
import json
import os
import random
import statistics
from concurrent.futures import ProcessPoolExecutor

from qregime import calibration, circuit

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validate_error_budget_results.json")
DEVICES = ("ibm_boston", "ibm_torino", "quantinuum_h2_2", "iqm_garnet")
HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'


def ghz(n):
    return f"qreg q[{n}];\nh q[0];\n" + "".join(f"cx q[{i}],q[{i + 1}];\n" for i in range(n - 1))


def bernstein_vazirani(n):
    hadamards = "".join(f"h q[{i}];\n" for i in range(n))
    return (f"qreg q[{n}];\nx q[{n - 1}];\n" + hadamards
            + "".join(f"cx q[{i}],q[{n - 1}];\n" for i in range(0, n - 1, 2)) + hadamards)


def ising(n, layers):
    layer = "".join(f"rx(0.7) q[{i}];\n" for i in range(n)) + "".join(
        f"rzz(0.5) q[{i}],q[{i + 1}];\n" for start in (0, 1) for i in range(start, n - 1, 2))
    return f"qreg q[{n}];\n" + layer * layers


def mirror(n, layers):
    rng, forward, backward = random.Random(1), [], []
    for _ in range(layers):
        for i in range(n):
            a = round(rng.uniform(0.1, 3), 3)
            forward.append(f"ry({a}) q[{i}];\n")
            backward.append(f"ry(-{a}) q[{i}];\n")
        for i in range(n - 1):
            forward.append(f"cx q[{i}],q[{i + 1}];\n")
            backward.append(f"cx q[{i}],q[{i + 1}];\n")
    return f"qreg q[{n}];\n" + "".join(forward + backward[::-1])


CIRCUITS = {"ghz_8": ghz(8), "ghz_12": ghz(12), "bv_8": bernstein_vazirani(8),
            "bv_12": bernstein_vazirani(12), "ising_8x2": ising(8, 2), "ising_8x6": ising(8, 6),
            "ising_12x3": ising(12, 3), "mirror_6x2": mirror(6, 2), "mirror_8x4": mirror(8, 4),
            "mirror_10x2": mirror(10, 2)}


def run(job):
    device, name = job
    circ, cal = circuit.parse(HEADER + CIRCUITS[name]), calibration.load(device)
    simulated = calibration.success_fraction(circ, cal)
    n_2q = sum(len(inst.qubits) == 2 for inst in circ.gates())
    return {"device": device, "circuit": name, "metric": simulated["metric"],
            "simulated": simulated["success_fraction"],
            "error_budget": calibration.error_budget(circ, cal)["success_fraction"],
            "proxy": (1 - 1.25 * cal.two_qubit_error) ** n_2q}


def summary(rows, key):
    differences = [r[key] - r["simulated"] for r in rows]
    return {"mean_abs_error": statistics.mean(map(abs, differences)),
            "min_difference": min(differences), "max_difference": max(differences),
            "wrong_side_of_0.5": sum((r[key] >= 0.5) != (r["simulated"] >= 0.5) for r in rows)}


def main():
    jobs = [(d, c) for d in DEVICES for c in CIRCUITS]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, jobs))
    out = {"cases": len(rows), **{k: summary(rows, k) for k in ("error_budget", "proxy")}, "rows": rows}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
