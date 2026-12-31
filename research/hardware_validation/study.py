"""Does qregime's reliability without error correction match a real processor?

The protocol, with the pass criteria, is in PROTOCOL.md. Steps:

    study.py calibrate --backend NAME     read today's calibration (no QPU time)
    study.py predict RUN                  write the predictions and the job
    git add RUN && git commit             register them
    study.py submit RUN --yes             run the job (uses QPU time)
    study.py fetch RUN                    download the counts
    study.py analyze RUN                  compare
    study.py rehearse                     all of it offline, with simulated counts

The account comes from IBM_QUANTUM_TOKEN and IBM_QUANTUM_CRN, or from the saved
Qiskit account with --saved-account. Neither is ever printed or stored. Only the
standard library, NumPy and qregime are used.
"""
import argparse
import cmath
import datetime
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

import numpy as np

import qregime
from qregime import calibration, circuit
from qregime.simulate import statevector

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://quantum.cloud.ibm.com/api/v1"
API_VERSION = "2026-04-15"
SHOTS, REPEATS, SEED = 2048, 2, 20261230
MAX_SECONDS = 150               # hard limit on the QPU time of one job
MAX_CALIBRATION_AGE_H = 12
TARGET = 0.5
HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'


# ---------------------------------------------------------------- circuits

def ghz(n):
    return ["h q[0]"] + [f"cx q[{i}],q[{i + 1}]" for i in range(n - 1)], {0: 0.5, 2 ** n - 1: 0.5}


def bernstein_vazirani(n):
    """Secret 1010...; the last qubit is the ancilla, returned to |1>."""
    a = n - 1
    layer = [f"h q[{i}]" for i in range(n)]
    ones = list(range(0, a, 2))
    return ([f"x q[{a}]"] + layer + [f"cx q[{i}],q[{a}]" for i in ones] + layer,
            {sum(1 << i for i in ones) + (1 << a): 1.0})


def hidden_shift(n):
    """Bent function x0 x1 + x2 x3 + ...; the output is the shift."""
    shift = [i for i in range(n) if i % 3 == 0]
    h = [f"h q[{i}]" for i in range(n)]
    x = [f"x q[{i}]" for i in shift]
    cz = [f"cz q[{i}],q[{i + 1}]" for i in range(0, n, 2)]
    return h + x + cz + x + h + cz + h, {sum(1 << i for i in shift): 1.0}


def phase_estimation(n):
    """n counting qubits, phase k/2^n exact, eigenstate |1> on the last qubit."""
    k = int("10110101"[:n], 2)
    ops = [f"x q[{n}]"] + [f"h q[{i}]" for i in range(n)]
    ops += [f"cu1({2 * math.pi * k * 2 ** i / 2 ** n % (2 * math.pi)!r}) q[{i}],q[{n}]" for i in range(n)]
    for i in reversed(range(n)):                     # inverse QFT without swaps
        ops += [f"cu1({-math.pi / 2 ** (j - i)!r}) q[{i}],q[{j}]" for j in range(i + 1, n)]
        ops.append(f"h q[{i}]")
    return ops, None


def grover():
    """Three qubits, two marked states, one iteration: success 1."""
    h, x = [f"h q[{i}]" for i in range(3)], [f"x q[{i}]" for i in range(3)]
    ccz = ["h q[2]", "ccx q[0],q[1],q[2]", "h q[2]"]
    return h + ["cz q[0],q[2]", "cz q[1],q[2]"] + h + x + ccz + x + h, None


def adder():
    """Cuccaro adder, 3 + 1 on two bits: carry, b0, a0, b1, a1, carry out."""
    def maj(c, b, a):
        return [f"cx q[{a}],q[{b}]", f"cx q[{a}],q[{c}]", f"ccx q[{c}],q[{b}],q[{a}]"]

    def uma(c, b, a):
        return [f"ccx q[{c}],q[{b}],q[{a}]", f"cx q[{a}],q[{c}]", f"cx q[{c}],q[{b}]"]
    return (["x q[2]", "x q[1]", "x q[4]"] + maj(0, 1, 2) + maj(2, 3, 4) + ["cx q[4],q[5]"]
            + uma(2, 3, 4) + uma(0, 1, 2)), None


def _echo(forward, backward):
    return forward + backward[::-1], {0: 1.0}


def random_echo(n, layers):
    rng, f, b = random.Random(SEED + 100 * n + layers), [], []
    for layer in range(layers):
        for i in range(n):
            a = round(rng.uniform(0.1, 3.0), 4)
            f.append(f"ry({a}) q[{i}]")
            b.append(f"ry(-{a}) q[{i}]")
        for i in range(layer % 2, n - 1, 2):
            f.append(f"cx q[{i}],q[{i + 1}]")
            b.append(f"cx q[{i}],q[{i + 1}]")
    return _echo(f, b)


def ising_echo(n, steps):
    f, b = [], []
    for _ in range(steps):
        for i in range(n):
            f.append(f"rx(0.7) q[{i}]")
            b.append(f"rx(-0.7) q[{i}]")
        for s in (0, 1):
            for i in range(s, n - 1, 2):
                f.append(f"rzz(0.5) q[{i}],q[{i + 1}]")
                b.append(f"rzz(-0.5) q[{i}],q[{i + 1}]")
    return _echo(f, b)


# name -> (qubits, (operations, ideal output or None to compute it))
SMALL = {
    "ghz_8": (8, ghz(8)), "ghz_12": (12, ghz(12)), "bv_10": (10, bernstein_vazirani(10)),
    "shift_12": (12, hidden_shift(12)),
    "qpe_4": (5, phase_estimation(4)), "qpe_6": (7, phase_estimation(6)),
    "grover_3": (3, grover()), "adder_2": (6, adder()),
    "random_echo_8x12": (8, random_echo(8, 12)), "random_echo_10x24": (10, random_echo(10, 24)),
    "random_echo_10x40": (10, random_echo(10, 40)), "random_echo_8x70": (8, random_echo(8, 70)),
    "random_echo_10x80": (10, random_echo(10, 80)),
    "ising_echo_8x4": (8, ising_echo(8, 4)), "ising_echo_10x9": (10, ising_echo(10, 9)),
    "ising_echo_8x18": (8, ising_echo(8, 18)), "ising_echo_10x20": (10, ising_echo(10, 20)),
}
LARGE = {
    "ghz_24": (24, ghz(24)), "ghz_40": (40, ghz(40)),
    "bv_24": (24, bernstein_vazirani(24)),
    "shift_24": (24, hidden_shift(24)), "shift_40": (40, hidden_shift(40)),
    "random_echo_24x4": (24, random_echo(24, 4)), "random_echo_32x8": (32, random_echo(32, 8)),
    "ising_echo_24x2": (24, ising_echo(24, 2)), "ising_echo_24x5": (24, ising_echo(24, 5)),
    "ghz_60": (60, ghz(60)), "shift_60": (60, hidden_shift(60)),
    "shift_80": (80, hidden_shift(80)), "shift_100": (100, hidden_shift(100)),
    "random_echo_60x2": (60, random_echo(60, 2)), "random_echo_100x2": (100, random_echo(100, 2)),
    "ising_echo_60x1": (60, ising_echo(60, 1)),
}
# asymmetric output: tells the bit order and the qubit order of the results
SENTINEL = (3, (["x q[0]"], {1: 1.0}))


def source(n, ops):
    return HEADER + f"qreg q[{n}];\n" + "".join(op + ";\n" for op in ops)


def two_qubit_count(qasm: str) -> int:
    """The count that decide_regime uses for its two-qubit proxy."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "c.qasm")
        with open(path, "w", encoding="utf-8") as f:
            f.write(qasm)
        return qregime.profile(path)["two_qubit_count"]


def ideal_output(n, ops, known):
    if known is not None:
        return known
    p = np.abs(statevector(circuit.parse(source(n, ops)))) ** 2
    return {int(k): float(p[k]) for k in np.flatnonzero(p > 1e-9)}


def quality(measured: dict, ideal: dict, n: int) -> float:
    """``simulate.distribution_quality`` for sparse distributions, so that it
    works at any width. ``measured`` maps outcomes to probabilities."""
    size, m = 2.0 ** n, len(ideal)
    tv = 0.5 * (sum(abs(measured.get(k, 0.0) - p) for k, p in ideal.items())
                + sum(p for k, p in measured.items() if k not in ideal))
    scale = 0.5 * (sum(abs(p - 1 / size) for p in ideal.values()) + (size - m) / size)
    q = 1 - tv / scale
    spread = 0.5 * sum(abs(p - 1 / m) for p in ideal.values())
    kept = sum(measured.get(k, 0.0) for k in ideal)
    if spread >= 0.1 and kept > 0:
        q = min(q, 1 - 0.5 * sum(abs(measured.get(k, 0.0) / kept - p) for k, p in ideal.items()) / spread)
    return max(0.0, q)


# ------------------------------------------------- compiled circuit to OpenQASM 3

def zsx(m):
    """[("rz", angle) | ("sx",)] in time order, equal to ``m`` up to phase, with
    as many sx pulses as qregime's noise model counts."""
    theta = 2 * math.atan2(abs(m[1, 0]), abs(m[0, 0]))
    if theta < 1e-9:
        return [("rz", cmath.phase(m[1, 1] / m[0, 0]))]
    if abs(theta - math.pi) < 1e-9:
        phi, lam = cmath.phase(m[1, 0] / -m[0, 1]), 0.0
    else:
        phi, lam = cmath.phase(m[1, 0] / m[0, 0]), cmath.phase(-m[0, 1] / m[0, 0])
    if abs(theta - math.pi / 2) < 1e-9:
        return [("rz", lam - math.pi / 2), ("sx",), ("rz", phi + math.pi / 2)]
    return [("rz", lam), ("sx",), ("rz", theta + math.pi), ("sx",), ("rz", phi + math.pi)]


def to_openqasm3(compiled) -> str:
    """The circuit exactly as qregime compiled it, on physical qubits."""
    phys, n = compiled["physical"], len(compiled["final_pos"])
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"bit[{n}] c;"]
    for op in compiled["ops"]:
        if op[0] == "1q":
            q = f"${phys[op[1][0]]}"
            for g in zsx(op[2]):
                if g[0] == "sx":
                    lines.append(f"sx {q};")
                elif abs(math.remainder(g[1], 2 * math.pi)) > 1e-12:
                    lines.append(f"rz({math.remainder(g[1], 2 * math.pi):.15f}) {q};")
        elif op[0] == "2q" and op[3] == "cz":
            lines.append(f"cz ${phys[op[1][0]]}, ${phys[op[1][1]]};")
        else:
            raise ValueError(f"no OpenQASM form for {op[0]} {op[3:]}")
    lines.append("barrier " + ", ".join(f"${phys[s]}" for s in compiled["final_pos"]) + ";")
    lines += [f"c[{i}] = measure ${phys[s]};" for i, s in enumerate(compiled["final_pos"])]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- IBM account

def credentials(saved: bool):
    """(API key, instance CRN or None)."""
    token, crn = os.environ.get("IBM_QUANTUM_TOKEN"), os.environ.get("IBM_QUANTUM_CRN")
    if saved:
        with open(os.path.expanduser("~/.qiskit/qiskit-ibm.json"), encoding="utf-8") as f:
            accounts = [a for a in json.load(f).values() if a.get("channel") != "ibm_quantum"]
        if len(accounts) != 1:
            sys.exit(f"{len(accounts)} saved accounts: set IBM_QUANTUM_TOKEN instead")
        token = accounts[0]["token"]
        saved_instance = accounts[0].get("instance") or ""
        crn = crn or (saved_instance if saved_instance.startswith("crn:") else None)
    if not token:
        sys.exit("set IBM_QUANTUM_TOKEN and IBM_QUANTUM_CRN, or pass --saved-account")
    return token, crn


class Account:
    def __init__(self, saved: bool):
        key, self.crn = credentials(saved)
        body = urllib.parse.urlencode({"grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                                       "apikey": key}).encode()
        request = urllib.request.Request("https://iam.cloud.ibm.com/identity/token", data=body)
        self.bearer = json.loads(self._open(request))["access_token"]
        if self.crn is None:
            self.crn = self._only_instance()

    def _only_instance(self) -> str:
        request = urllib.request.Request(
            "https://resource-controller.cloud.ibm.com/v2/resource_instances?limit=100",
            headers={"Authorization": f"Bearer {self.bearer}", "Accept": "application/json"})
        found = [i for i in json.loads(self._open(request))["resources"]
                 if ":quantum-computing:" in i["crn"] and i.get("state") == "active"]
        if len(found) != 1:
            sys.exit(f"{len(found)} Qiskit Runtime instances {[i['name'] for i in found]}: "
                     "choose one with IBM_QUANTUM_CRN")
        return found[0]["crn"]

    @staticmethod
    def _open(request) -> str:
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                return r.read().decode()
        except urllib.error.HTTPError as error:
            where = urllib.parse.urlsplit(request.full_url).path
            sys.exit(f"HTTP {error.code} from {where}: {error.read().decode()[:400]}")

    def call(self, path: str, body=None):
        request = urllib.request.Request(
            API + path, data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.bearer}", "Service-CRN": self.crn,
                     "IBM-API-Version": API_VERSION, "Content-Type": "application/json",
                     "Accept": "application/json", "User-Agent": "rest-client/1.0"})
        text = self._open(request)
        return json.loads(text) if text else None


UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9, "": 1.0}


def from_ibm_properties(props: dict, name: str) -> dict:
    """IBM backend properties to qregime's calibration format."""
    def values(items):
        return {i["name"]: i["value"] * UNITS.get(i.get("unit", ""), 1.0) for i in items}
    qubits = [values(q) for q in props["qubits"]]
    n, sx, pairs = len(qubits), {}, {}
    for gate in props["gates"]:
        v = values(gate["parameters"])
        if gate["gate"] == "sx":
            sx[gate["qubits"][0]] = v
        elif gate["gate"] == "cz" and "gate_error" in v:
            a, b = sorted(gate["qubits"])
            pairs[f"{a},{b}"] = {"error": min(1.0, v["gate_error"]), "duration": v.get("gate_length", 0.0)}
    if not pairs:
        sys.exit(f"{name} has no cz gate: this study needs a Heron or Nighthawk processor")
    readout = [q.get("readout_error") for q in qubits]
    lengths = [q["readout_length"] for q in qubits if "readout_length" in q]
    return {"schema": calibration.SCHEMA, "name": name, "num_qubits": n,
            "source": f"IBM Quantum REST API, properties updated {props.get('last_update_date')}",
            "date": str(props.get("last_update_date"))[:10],
            "connectivity": sorted([int(x) for x in k.split(",")] for k in pairs),
            "single_qubit": {"error": [sx.get(q, {}).get("gate_error") for q in range(n)],
                             "duration": [sx.get(q, {}).get("gate_length") for q in range(n)],
                             "decomposition": "zsx"},
            "two_qubit": {"native": "cz",
                          "error": statistics.median(p["error"] for p in pairs.values()),
                          "duration": statistics.median(p["duration"] for p in pairs.values()),
                          "pairs": pairs},
            "readout": {"p01": [q.get("prob_meas1_prep0", r) for q, r in zip(qubits, readout)],
                        "p10": [q.get("prob_meas0_prep1", r) for q, r in zip(qubits, readout)],
                        **({"duration": statistics.median(lengths)} if lengths else {})},
            "idle": {"t1": [q.get("T1") for q in qubits], "t2": [q.get("T2") for q in qubits]}}


# --------------------------------------------------------------------- steps

def save(run, name, data):
    with open(os.path.join(run, name), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def read(run, name):
    with open(os.path.join(run, name), encoding="utf-8") as f:
        return json.load(f)


def digest(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc)


def predict(run):
    cal = calibration.load(read(run, "calibration.json"))
    rows, programs = {}, {}
    for stratum, group in (("small", SMALL), ("large", LARGE)):
        for name, (n, (ops, known)) in group.items():
            circ = circuit.parse(source(n, ops))
            compiled = calibration.compile_to_device(circ, cal)
            budget = calibration.error_budget(circ, cal)
            n_2q = two_qubit_count(source(n, ops))
            row = {"stratum": stratum, "echo": "echo" in name, "qubits": n,
                   "ideal": {str(k): p for k, p in ideal_output(n, ops, known).items()},
                   "native_two_qubit_gates": budget["two_qubit_gates"],
                   "proxy": (1 - 1.25 * cal.two_qubit_error) ** n_2q,
                   "error_budget": budget["success_fraction"]}
            if stratum == "small":
                r = calibration.success_fraction(circ, cal)
                if r["metric"] != "output_distribution":
                    raise ValueError(f"{name}: unexpected metric {r['metric']}")
                row["simulation"] = r["success_fraction"]
            row["prediction"] = row.get("simulation", row["error_budget"])
            rows[name], programs[name] = row, to_openqasm3(compiled)
            print(f"{name:20s} {n:3d} qubits {row['native_two_qubit_gates']:4d} cz  "
                  f"predicted {row['prediction']:.3f}  proxy {row['proxy']:.3f}", flush=True)
    n, (ops, _) = SENTINEL
    programs["sentinel"] = to_openqasm3(calibration.compile_to_device(circuit.parse(source(n, ops)), cal))
    rng, order = random.Random(SEED), []
    for _ in range(REPEATS):
        block = list(programs)
        rng.shuffle(block)
        order += block
    save(run, "predictions.json", {
        "registered": now().isoformat(timespec="seconds"), "qregime": qregime.__version__,
        "target": TARGET, "shots": SHOTS, "order": order,
        "calibration_sha256": digest(read(run, "calibration.json")),
        "programs_sha256": digest(programs), "circuits": rows})
    save(run, "programs.json", programs)


def registered(run) -> bool:
    """Are the predictions committed, with no later change?"""
    files = [os.path.join(run, f) for f in ("calibration.json", "predictions.json", "programs.json")]
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", *files], cwd=HERE, capture_output=True)
    same = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *files], cwd=HERE, capture_output=True)
    return tracked.returncode == 0 and same.returncode == 0


def job_body(run) -> dict:
    p, programs = read(run, "predictions.json"), read(run, "programs.json")
    if digest(programs) != p["programs_sha256"]:
        sys.exit("programs.json is not the one that was registered")
    return {"program_id": "sampler", "backend": read(run, "calibration.json")["name"],
            "cost": p.get("max_seconds", MAX_SECONDS),
            "params": {"version": 2,
                       "pubs": [[programs[name]] for name in p["order"]],
                       "options": {"default_shots": p["shots"],
                                   "dynamical_decoupling": {"enable": False},
                                   "twirling": {"enable_gates": False, "enable_measure": False}}}}


def submit(run, account):
    if os.path.exists(os.path.join(run, "job.json")):
        sys.exit("this run already has a job")
    if not registered(run):
        sys.exit("commit calibration.json, predictions.json and programs.json first")
    age = now() - datetime.datetime.fromisoformat(read(run, "predictions.json")["registered"])
    if age > datetime.timedelta(hours=MAX_CALIBRATION_AGE_H):
        sys.exit(f"the predictions are older than {MAX_CALIBRATION_AGE_H} h: start a new run")
    answer = account.call("/jobs", job_body(run))
    save(run, "job.json", {"id": answer["id"], "submitted": now().isoformat(timespec="seconds")})
    print("job", answer["id"])


def fetch(run, account):
    job = read(run, "job.json")["id"]
    state = account.call(f"/jobs/{job}")
    print("status:", state.get("status") or state.get("state"))
    raw = account.call(f"/jobs/{job}/results")
    if raw is None:
        sys.exit("no results yet")
    save(run, "raw_results.json", raw)             # before any interpretation
    save(run, "counts.json", counts_from(raw))


def counts_from(raw) -> list:
    """[{outcome: count}] per program, bit i = c[i], from Sampler V2 results."""
    raw = json.loads(raw) if isinstance(raw, str) else raw
    if "results" not in raw:
        sys.exit(f"unknown result format {sorted(raw)}: raw_results.json is saved, extend counts_from")
    out = []
    for result in raw["results"]:
        register = result["data"]["c"]
        out.append({str(k): v for k, v in Counter(int(s, 16) for s in register["samples"]).items()})
    return out


def summarize(rows, key) -> dict:
    error = [r[key] - r["measured"] for r in rows]
    return {"mean_abs_error": statistics.mean(map(abs, error)), "mean_error": statistics.mean(error),
            "right_side_of_target": sum((r[key] >= TARGET) == (r["measured"] >= TARGET) for r in rows),
            "circuits": len(rows)}


def analyze(run) -> dict:
    p, counts = read(run, "predictions.json"), read(run, "counts.json")
    if len(counts) != len(p["order"]):
        sys.exit(f"{len(counts)} results for {len(p['order'])} programs")
    repeats = {}
    for name, c in zip(p["order"], counts):
        repeats.setdefault(name, []).append({int(k): v / sum(c.values()) for k, v in c.items()})
    for c in repeats.pop("sentinel"):
        if max(c, key=c.get) != 1:
            sys.exit("the sentinel is wrong: check the bit order before reading anything")
    rows = {}
    for name, r in p["circuits"].items():
        ideal = {int(k): v for k, v in r["ideal"].items()}
        q = [quality(c, ideal, r["qubits"]) for c in repeats[name]]
        rows[name] = {**{k: r[k] for k in ("stratum", "echo", "qubits", "prediction", "proxy", "error_budget")},
                      "measured": statistics.mean(q), "repeats": q}
    group = {"small": [r for r in rows.values() if r["stratum"] == "small"],
             "large": [r for r in rows.values() if r["stratum"] == "large"]}
    summary = {g: {k: summarize(rs, k) for k in ("prediction", "proxy")} for g, rs in group.items()}
    for g, limit in (("small", 0.10), ("large", 0.15)):
        ours, proxy = summary[g]["prediction"], summary[g]["proxy"]
        # the best answer that ignores the circuit: "all run" or "none runs"
        runs = sum(r["measured"] >= TARGET for r in group[g])
        summary[g]["constant_answer_right"] = max(runs, ours["circuits"] - runs)
        summary[g]["pass"] = bool(ours["right_side_of_target"] >= 0.8 * ours["circuits"]
                                  and ours["mean_abs_error"] <= limit
                                  and ours["right_side_of_target"] > summary[g]["constant_answer_right"]
                                  and ours["mean_abs_error"] < proxy["mean_abs_error"])
    summary["without_echo"] = summarize([r for r in rows.values() if not r["echo"]], "prediction")
    summary["largest_difference_between_repeats"] = max(abs(a - b) for a, b in
                                                        (r["repeats"] for r in rows.values()))
    save(run, "analysis.json", {"summary": summary, "circuits": rows})
    for name, r in rows.items():
        print(f"{name:20s} predicted {r['prediction']:.3f}  measured {r['measured']:.3f}  proxy {r['proxy']:.3f}")
    print(json.dumps(summary, indent=1))
    return summary


def rehearse(run, device="ibm_boston"):
    """The whole chain without an account. The counts are drawn from qregime's
    own predictions, so agreement here says nothing about hardware."""
    save(run, "calibration.json", calibration.load(device).data)
    predict(run)
    p, rng = read(run, "predictions.json"), np.random.default_rng(SEED)
    rows = {**p["circuits"], "sentinel": {"ideal": {"1": 1.0}, "prediction": 0.97, "qubits": 3}}
    results = []
    for name in p["order"]:
        r = rows[name]
        outcomes = rng.choice([int(k) for k in r["ideal"]], p=list(r["ideal"].values()), size=SHOTS)
        good = rng.random(SHOTS) < r["prediction"]
        bits = rng.integers(0, 2, size=(SHOTS, r["qubits"]))
        noise = [int("".join(map(str, row)), 2) for row in bits]
        results.append({"data": {"c": {"samples": [hex(int(a if g else b)) for a, g, b in
                                                   zip(outcomes, good, noise)],
                                       "num_bits": r["qubits"]}}})
    save(run, "counts.json", counts_from({"results": results}))
    return analyze(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["backends", "calibrate", "predict", "submit", "fetch",
                                         "analyze", "rehearse"])
    parser.add_argument("run", nargs="?", help="folder of the run")
    parser.add_argument("--backend")
    parser.add_argument("--saved-account", action="store_true")
    parser.add_argument("--yes", action="store_true", help="really use QPU time")
    args = parser.parse_args()
    if args.step == "rehearse":
        with tempfile.TemporaryDirectory() as folder:
            rehearse(folder)
        return
    if args.step == "backends":
        account = Account(args.saved_account)
        print(json.dumps(account.call("/backends"), indent=1)[:6000])
        print(json.dumps(account.call("/instances/usage"), indent=1))
        return
    if args.step == "calibrate":
        if not args.backend:
            parser.error("calibrate needs --backend")
        props = Account(args.saved_account).call(f"/backends/{args.backend}/properties")
        run = os.path.join(HERE, "runs", f"{args.backend}-{now():%Y%m%dT%H%M}")
        os.makedirs(run)
        data = from_ibm_properties(props, args.backend)
        calibration.load(data)                     # validates it
        save(run, "calibration.json", data)
        print(run)
        return
    if not args.run:
        parser.error(f"{args.step} needs the folder of the run")
    run = os.path.abspath(args.run)
    if args.step == "submit" and not args.yes:
        body = job_body(run)
        print(f"{len(body['params']['pubs'])} programs on {body['backend']}, {SHOTS} shots each, at most "
              f"{body['cost']} s of QPU time. Nothing was sent: add --yes to run it.")
    elif args.step in ("submit", "fetch"):
        {"submit": submit, "fetch": fetch}[args.step](run, Account(args.saved_account))
    else:
        {"predict": predict, "analyze": analyze}[args.step](run)


if __name__ == "__main__":
    main()
