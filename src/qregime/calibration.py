"""Vendor-neutral device calibrations and a calibrated simulator (exact density
matrix up to 10 qubits, quantum trajectories up to 20).

A calibration is a small JSON document (schema ``qregime-calibration/1``)
that any vendor's published numbers can fill in:

    {
      "schema": "qregime-calibration/1",
      "name": "my_device", "source": "where the numbers come from", "date": "2026-01-01",
      "num_qubits": 56,
      "connectivity": "all_to_all"            # or [[0, 1], [1, 2], ...]
      "single_qubit": {"error": 8e-5,          # per pulse; number or per-qubit list
                       "duration": 0.0,        # seconds (or layers, see "idle")
                       "decomposition": "arbitrary",   # or "zsx" (IBM: 0-2 sx pulses)
                       "pi_rotation_pulses": 2},         # optional; defaults to 2 for zsx, 1 otherwise
      "two_qubit": {"native": "rzz",           # "cz", "cx" or "rzz"
                    "error": 1.4e-3, "duration": 1.0,
                    "pairs": {"0,1": {"error": ..., "duration": ...,   # optional overrides
                                      # coherent fSim error after each gate, radians
                                      "swap_angle": 0.0, "conditional_phase": 0.0}},
                    "zz_overrotation": 0.0},    # optional coherent error (radians)
      "readout": {"p01": 9e-4, "p10": 1.8e-3},  # P(read 1 | 0), P(read 0 | 1); numbers or lists
      "idle": {"t1": [...], "t2": [...]}        # seconds, per qubit or one number
           or {"memory_error_per_layer": 5.3e-4}   # dephasing per qubit per two-qubit layer
    }

Missing sections mean "no error of that kind". Error values are average
gate infidelities; as in Qiskit Aer, the part of a gate's error explained by
relaxation during the gate is not counted twice.

``success_fraction`` maps a circuit onto the device (embedding its
interaction graph when possible, otherwise routing with SWAPs), compiles it
to the native gates, schedules it (idle times included) and simulates it
exactly with a density matrix. The metric is qregime's: the probability of
landing in the ideal output support.

Not modelled: leakage, crosstalk, drift, non-Markovian noise.
"""
from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import replace
from numbers import Integral, Real
from typing import Optional, Union

import numpy as np

from . import circuit as _circuit
from .simulate import (DensityMatrix, FusedTrajectories, apply_readout_error, distribution_quality,
                       statevector, u_matrix)

SCHEMA = "qregime-calibration/1"
_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "calibrations")
MAX_QUBITS = 10          # exact density matrix: 4**n complex entries
MAX_QUBITS_TRAJECTORIES = 20   # pure-state trajectories: 2**n amplitudes each
MAX_TRAJECTORY_WORK = 6e9      # gate applications x 2**n, over all trajectories
MIN_TRAJECTORIES, MAX_TRAJECTORIES = 16, 400
TARGET_STANDARD_ERROR = 0.01
CHECKPOINT_BYTES = 2 ** 28     # memory for saved ideal states (256 MB)

_H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
_CZ = np.diag([1, 1, 1, -1]).astype(complex)
_CX = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)  # |q1 q0>, control q0


def fsim_matrix(theta: float, phi: float) -> np.ndarray:
    """fSim(theta, phi), as cirq's PhasedFSimGate(theta, phi) with zero
    single-qubit phases: swap angle theta, conditional phase phi."""
    c, s = math.cos(theta), -1j * math.sin(theta)
    return np.array([[1, 0, 0, 0], [0, c, s, 0], [0, s, c, 0],
                     [0, 0, 0, np.exp(-1j * phi)]], dtype=complex)


def rzz_matrix(theta: float) -> np.ndarray:
    """exp(-i theta/2 Z(x)Z), OpenQASM's rzz."""
    a, b = np.exp(-0.5j * theta), np.exp(0.5j * theta)
    return np.diag([a, b, b, a])


# --------------------------------------------------------------------------
# loading and validation
# --------------------------------------------------------------------------

def available() -> list:
    """Names of the calibrations bundled with qregime."""
    if not os.path.isdir(_DIR):
        return []
    return sorted(f[:-5] for f in os.listdir(_DIR) if f.endswith(".json"))


def _load_file(path: str) -> "Calibration":
    with open(path, encoding="utf-8-sig") as f:
        try:
            data = json.load(f)
        except ValueError as error:     # not JSON, or not text
            raise ValueError(f"calibration {path} is not valid JSON: {error}") from None
    return Calibration(data)


def load(spec: Union[str, dict, "Calibration"]) -> "Calibration":
    """A bundled calibration by name, a JSON file path, a dict, or a Calibration."""
    if isinstance(spec, Calibration):
        return spec
    if isinstance(spec, dict):
        return Calibration(spec)
    path = spec if os.path.exists(spec) else os.path.join(_DIR, f"{spec}.json")
    if not os.path.exists(path):
        raise ValueError(f"unknown calibration {spec!r}; bundled: {available()}")
    return _load_file(os.path.abspath(path))


def _calibration_number(value, name, allow_positive_infinity=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"calibration {name} must be a number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"calibration {name} must be finite") from None
    if math.isnan(number) or (not math.isfinite(number) and
                              not (allow_positive_infinity and number == math.inf)):
        raise ValueError(f"calibration {name} must be finite")
    return number


def _probability(value, name):
    number = _calibration_number(value, name)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"calibration {name} must be in [0, 1]")
    return number


def _duration(value, name):
    number = _calibration_number(value, name)
    if number < 0.0:
        raise ValueError(f"calibration {name} must be non-negative")
    return number


def _time_constant(value, name):
    number = _calibration_number(value, name, allow_positive_infinity=True)
    if number <= 0.0:
        raise ValueError(f"calibration {name} must be positive")
    return number


def _qubit_index(value, n, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"calibration {name} must contain integer qubit indices")
    index = int(value)
    if not 0 <= index < n:
        raise ValueError(f"calibration {name} qubit index {index} is outside [0, {n})")
    return index


def _section(data, name):
    section = data.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"calibration {name} must be an object")
    return section


def _per_qubit(value, n, name, default=0.0, validate=_probability):
    if value is None:
        return [default] * n
    if isinstance(value, Real) and not isinstance(value, bool):
        return [validate(value, name)] * n
    if isinstance(value, (str, bytes)):
        raise ValueError(f"calibration {name} must be a number or a sequence of numbers")
    try:
        size = len(value)
    except TypeError:
        raise ValueError(f"calibration {name} must be a number or a sequence of numbers") from None
    if size != n:
        raise ValueError(f"calibration {name}: expected {n} values, got {size}")
    return [default if item is None else validate(item, name) for item in value]


class Calibration:
    """A validated ``qregime-calibration/1`` document."""

    def __init__(self, data: dict):
        if not isinstance(data, dict):
            raise ValueError("calibration must be a JSON object")
        if data.get("schema") != SCHEMA:
            raise ValueError(f"calibration schema must be {SCHEMA!r}")
        self.data = data
        self.name = data.get("name", "unnamed")
        self.source = data.get("source", "")
        n_value = data.get("num_qubits")
        if isinstance(n_value, bool) or not isinstance(n_value, Integral) or n_value <= 0:
            raise ValueError("calibration num_qubits must be a positive integer")
        n = self.num_qubits = int(n_value)
        conn = data.get("connectivity", "all_to_all")
        if isinstance(conn, str) and conn == "all_to_all":
            self.all_to_all, self.edges = True, set()
        else:
            if not isinstance(conn, (list, tuple)):
                raise ValueError("calibration connectivity must be 'all_to_all' or a list of pairs")
            edges = set()
            for edge in conn:
                if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                    raise ValueError("calibration connectivity entries must be pairs")
                a = _qubit_index(edge[0], n, "connectivity")
                b = _qubit_index(edge[1], n, "connectivity")
                if a == b:
                    raise ValueError("calibration connectivity cannot contain self-couplings")
                pair = (min(a, b), max(a, b))
                if pair in edges:
                    raise ValueError(f"calibration connectivity contains duplicate pair {pair}")
                edges.add(pair)
            self.all_to_all, self.edges = False, edges

        sq = _section(data, "single_qubit")
        self.sq_error = _per_qubit(sq.get("error"), n, "single_qubit.error")
        self.sq_duration = _per_qubit(sq.get("duration"), n, "single_qubit.duration",
                                      validate=_duration)
        self.decomposition = sq.get("decomposition", "arbitrary")
        if self.decomposition not in ("arbitrary", "zsx"):
            raise ValueError("single_qubit.decomposition must be 'arbitrary' or 'zsx'")
        default_pi_pulses = 2 if self.decomposition == "zsx" else 1
        pulses = sq.get("pi_rotation_pulses", default_pi_pulses)
        if isinstance(pulses, bool) or not isinstance(pulses, Integral):
            raise ValueError("single_qubit.pi_rotation_pulses must be an integer")
        self.pi_rotation_pulses = int(pulses)
        if self.pi_rotation_pulses not in (1, 2):
            raise ValueError("single_qubit.pi_rotation_pulses must be 1 or 2")

        tq = _section(data, "two_qubit")
        self.native = tq.get("native", "cx")
        if self.native not in ("cx", "cz", "rzz"):
            raise ValueError("two_qubit.native must be 'cx', 'cz' or 'rzz'")
        self.tq_default = (_probability(tq.get("error", 0.0), "two_qubit.error"),
                           _duration(tq.get("duration", 0.0), "two_qubit.duration"))
        self.tq_pairs = {}
        self.coherent_2q = {}   # (a, b) -> 4x4 coherent error after each native gate
        pairs = tq.get("pairs", {})
        if not isinstance(pairs, dict):
            raise ValueError("calibration two_qubit.pairs must be an object")
        for key, values in pairs.items():
            if not isinstance(key, str) or len(key.split(",")) != 2:
                raise ValueError(f"invalid calibration two_qubit pair {key!r}")
            try:
                a, b = (_qubit_index(int(part.strip()), n, "two_qubit.pairs")
                        for part in key.split(","))
            except ValueError as error:
                raise ValueError(f"invalid calibration two_qubit pair {key!r}: {error}") from None
            if a == b:
                raise ValueError(f"calibration two_qubit pair {key!r} must use distinct qubits")
            pair = (min(a, b), max(a, b))
            if not self.all_to_all and pair not in self.edges:
                raise ValueError(f"calibration two_qubit pair {pair} is not in connectivity")
            if pair in self.tq_pairs:
                raise ValueError(f"duplicate calibration two_qubit pair {pair}")
            if not isinstance(values, dict):
                raise ValueError(f"calibration two_qubit pair {key!r} must be an object")
            self.tq_pairs[pair] = (
                _probability(values.get("error", self.tq_default[0]), "two_qubit.pairs.error"),
                _duration(values.get("duration", self.tq_default[1]), "two_qubit.pairs.duration"),
            )
            theta = _calibration_number(values.get("swap_angle", 0.0),
                                        "two_qubit.pairs.swap_angle")
            phi = _calibration_number(values.get("conditional_phase", 0.0),
                                      "two_qubit.pairs.conditional_phase")
            if theta or phi:
                self.coherent_2q[pair] = fsim_matrix(theta, phi)
        self.zz_overrotation = _calibration_number(tq.get("zz_overrotation", 0.0),
                                                   "two_qubit.zz_overrotation")

        ro = _section(data, "readout")
        self.p01 = _per_qubit(ro.get("p01"), n, "readout.p01")
        self.p10 = _per_qubit(ro.get("p10"), n, "readout.p10")
        self.readout_duration = _duration(ro.get("duration", 0.0), "readout.duration")

        idle = _section(data, "idle")
        # With a per-layer memory error, durations count layers, not seconds.
        self.durations_in_seconds = "memory_error_per_layer" not in idle
        if not self.durations_in_seconds:
            m = _probability(idle["memory_error_per_layer"], "idle.memory_error_per_layer")
            if m >= 0.5:
                raise ValueError("calibration idle.memory_error_per_layer must be below 0.5")
            # dephasing with probability m per layer: coherence x (1 - 2m) per layer
            t2 = -1.0 / math.log1p(-2 * m) if m > 0 else math.inf
            self.t1 = [math.inf] * n
            self.t2 = [t2] * n
        else:
            self.t1 = _per_qubit(idle.get("t1"), n, "idle.t1", default=math.inf,
                                 validate=_time_constant)
            self.t2 = _per_qubit(idle.get("t2"), n, "idle.t2", default=math.inf,
                                 validate=_time_constant)

        specified = {
            "connectivity": "connectivity" in data,
            "single-qubit error": sq.get("error") is not None,
            "two-qubit error": "error" in tq or (
                bool(pairs) and all("error" in values for values in pairs.values())
                and (self.all_to_all or self.edges <= set(self.tq_pairs))),
            "readout error": ro.get("p01") is not None and ro.get("p10") is not None,
            "idle error": any(idle.get(key) is not None
                              for key in ("t1", "t2", "memory_error_per_layer")),
        }
        # What the document leaves out, and the simulation therefore takes as ideal.
        self.not_specified = [name for name, given in specified.items() if not given]
        # Same for single qubits: a null entry in a per-qubit list.
        per_qubit = {"single-qubit error": (sq.get("error"),),
                     "readout error": (ro.get("p01"), ro.get("p10"))}
        if self.durations_in_seconds:
            per_qubit["idle error"] = (idle.get("t1"), idle.get("t2"))
        for name, columns in per_qubit.items():
            lists = [c for c in columns if c is not None and not isinstance(c, Real)]
            missing = sum(any(c[q] is None for c in lists) for q in range(n))
            if missing and specified[name]:
                self.not_specified.append(f"{name} on {missing} of {n} qubits")

    @property
    def two_qubit_gate_time_s(self) -> Optional[float]:
        """Median two-qubit gate duration in seconds, or ``None`` when the
        calibration does not state one."""
        if not self.durations_in_seconds:
            return None
        durations = [duration for _, duration in self.tq_pairs.values()] or [self.tq_default[1]]
        return float(np.median(durations)) or None

    @property
    def two_qubit_error(self) -> Optional[float]:
        """Median two-qubit error (average gate infidelity) over the device's
        couplers, or ``None`` when the calibration does not state all of them."""
        if "two-qubit error" in self.not_specified:
            return None
        errors = [error for error, _ in self.tq_pairs.values()]
        couplers = self.num_qubits * (self.num_qubits - 1) // 2 if self.all_to_all else len(self.edges)
        errors += [self.tq_default[0]] * (couplers - len(errors))
        return float(np.median(errors)) if errors else self.tq_default[0]

    def two_qubit(self, a: int, b: int):
        pair = (min(a, b), max(a, b))
        if not self.all_to_all and pair not in self.edges:
            raise ValueError(f"qubits {pair} are not coupled on {self.name}")
        return self.tq_pairs.get(pair, self.tq_default)

    @property
    def usable_edges(self) -> set:
        """Couplers whose gate still carries information. Vendors report a
        broken coupler or qubit with error 1.0; an average error of 3/4 on two
        qubits, or 1/2 on one, is already complete depolarization."""
        return {(a, b) for a, b in self.edges
                if self.two_qubit(a, b)[0] < 0.75 and max(self.sq_error[a], self.sq_error[b]) < 0.5}

    def coupling_graph(self):
        """Graph of the couplers that automatic layouts may use."""
        import rustworkx as rx
        g = rx.PyGraph()
        g.add_nodes_from(range(self.num_qubits))
        edges = self.usable_edges if not self.all_to_all else {
            (a, b) for a in range(self.num_qubits) for b in range(a + 1, self.num_qubits)}
        g.add_edges_from_no_data(sorted(edges))
        return g


# --------------------------------------------------------------------------
# compilation: logical circuit -> native ops on a set of physical qubits
# --------------------------------------------------------------------------

def _logical_ops(circ, native: str, steps=None) -> list:
    """("1q", (q,), U) and ("2q", (a, b), M, name) ops on logical qubits.

    ``steps``, for dynamic circuits: the (instruction, condition) pairs to use
    instead of ``circ.gates()``. They add ("measure", (q,), clbit, condition),
    ("reset", (q,), condition), and "c1q" and "c2q": gates that end in their
    condition, (first classical bit, size, value).

    CX is rewritten into the native entangler (CZ: H CZ H; RZZ: one
    rzz(pi/2) plus single-qubit rotations); top-level ``rzz`` gates stay a
    single native gate when the device's native gate is rzz.
    """
    if steps is not None:
        ops = []
        for inst, condition in steps:
            if inst.name == "measure":
                ops.append(("measure", inst.qubits, inst.clbits[0], condition))
            elif inst.name == "reset":
                ops.append(("reset", inst.qubits, condition))
            else:
                gates = _logical_ops(replace(circ, instructions=[inst]), native)
                ops += gates if condition is None else [
                    ("c" + op[0],) + op[1:] + (condition,) for op in gates]
        return ops
    ops = []
    for inst in circ.gates():
        if native == "rzz" and inst.name == "rzz":
            ops.append(("2q", inst.qubits, rzz_matrix(inst.params[0]), "rzz"))
            continue
        for kind, qubits, params in circ.expand(inst):
            if kind == "U":
                ops.append(("1q", qubits, u_matrix(*params)))
            else:
                ops.extend(_native_cx(qubits[0], qubits[1], native))
    return ops


def _native_cx(c: int, t: int, native: str) -> list:
    if native == "cx":
        return [("2q", (c, t), _CX, "cx")]
    if native == "cz":
        return [("1q", (t,), _H), ("2q", (c, t), _CZ, "cz"), ("1q", (t,), _H)]
    # CZ = e^{i pi/4} (Rz(pi/2) (x) Rz(pi/2)) Rzz(-pi/2), up to global phase;
    # the -pi/2 angle has the same cost as +pi/2 on ZZ-native hardware
    rz = np.diag([np.exp(-0.25j * math.pi), np.exp(0.25j * math.pi)])
    return [("1q", (t,), _H), ("2q", (c, t), rzz_matrix(-math.pi / 2), "rzz"),
            ("1q", (c,), rz), ("1q", (t,), rz), ("1q", (t,), _H)]


def _fuse(ops) -> list:
    pending: dict = {}
    out = []

    def flush(q):
        if q in pending:
            out.append(("1q", (q,), pending.pop(q)))

    for op in ops:
        if op[0] == "1q":
            q = op[1][0]
            pending[q] = op[2] @ pending.get(q, np.eye(2, dtype=complex))
        else:
            for q in op[1]:
                flush(q)
            out.append(op)
    for q in sorted(pending):
        flush(q)
    return out


# States the embedding search may visit before the router takes over: a few
# seconds. Without a limit, a circuit that does not fit can take forever.
MAX_EMBEDDING_STATES = 1_000_000


def _choose_layout(cal: Calibration, n: int, pairs: dict, max_mappings: int = 20000,
                   ops_per_qubit=None):
    """Physical qubit for each logical qubit. Embeds the interaction graph
    (weighted by gate counts) into the coupling graph when possible,
    scoring by expected error; otherwise returns a connected region and
    lets the router insert SWAPs. Returns (layout, needs_routing).

    The score adds, per qubit, readout error, single-qubit error times the
    qubit's gate count, and decoherence over an estimated circuit duration
    (two-qubit gate count x two-qubit duration / T2); per coupler, the
    two-qubit error times its gate count."""
    import rustworkx as rx

    ops_per_qubit = ops_per_qubit or [1] * n
    n_2q = sum(pairs.values())
    est_duration = n_2q * cal.tq_default[1] * 2 / max(1, n)

    def cost_q_for(q, k=0):
        t2 = cal.t2[q]
        idle = est_duration / t2 if math.isfinite(t2) and t2 > 0 else 0.0
        return cal.p01[q] + cal.p10[q] + 2 * cal.sq_error[q] * ops_per_qubit[k] + idle

    cost_q = [cost_q_for(q) for q in range(cal.num_qubits)]
    if cal.all_to_all:
        best = sorted(range(cal.num_qubits), key=lambda q: cost_q[q])[:n]
        return list(best), False

    coupling = cal.coupling_graph()
    logical = rx.PyGraph()
    logical.add_nodes_from(range(n))
    logical.add_edges_from_no_data(sorted(pairs))

    def component_score(nodes, assignment):
        s = sum(cost_q_for(assignment[q], q) for q in nodes)
        for (a, b), count in pairs.items():
            if a in assignment and b in assignment and a in nodes:
                pa, pb = assignment[a], assignment[b]
                if (min(pa, pb), max(pa, pb)) not in cal.edges:
                    return math.inf
                s += count * -math.log(max(1e-12, 1 - cal.two_qubit(pa, pb)[0]))
        return s

    # embed each connected component separately (largest first), then
    # assign greedily without overlaps: enumerating whole-circuit mappings
    # never leaves one corner of the device when components are disjoint
    components = sorted((sorted(c) for c in rx.connected_components(logical)),
                        key=len, reverse=True)
    used, layout_map = set(), {}
    for nodes in components:
        if len(nodes) == 1:
            free = [q for q in range(cal.num_qubits) if q not in used and coupling.degree(q)]
            choice = {nodes[0]: min(free, key=lambda q: cost_q_for(q, nodes[0]))}
        else:
            sub = rx.PyGraph()
            sub.add_nodes_from(range(len(nodes)))
            index = {q: k for k, q in enumerate(nodes)}
            sub.add_edges_from_no_data([(index[a], index[b]) for (a, b) in pairs
                                        if a in index and b in index])
            candidates = []
            # an odd cycle never fits on a bipartite lattice; VF2 would search it all
            fits = rx.is_bipartite(sub) or not rx.is_bipartite(coupling)
            for k, mapping in enumerate(rx.vf2_mapping(
                    coupling, sub, subgraph=True, induced=False, id_order=False,
                    call_limit=MAX_EMBEDDING_STATES) if fits else ()):
                if k >= max_mappings:
                    break
                assignment = {nodes[log]: phys for phys, log in mapping.items()}
                if used.isdisjoint(assignment.values()):
                    candidates.append((component_score(nodes, assignment), assignment))
            if not candidates:
                layout_map = None
                break
            choice = min(candidates, key=lambda c: c[0])[1]
        layout_map.update(choice)
        used.update(choice.values())
    if layout_map is not None and len(layout_map) == n:
        return [layout_map[q] for q in range(n)], False
    # no embedding: grow a connected region from the best qubit that has room
    roomy = [q for c in rx.connected_components(coupling) if len(c) >= n for q in c]
    if not roomy:
        raise ValueError(f"{cal.name}: no connected region of {n} qubits")
    seed = min(sorted(roomy), key=lambda q: cost_q[q])
    region, frontier = [seed], [seed]
    while len(region) < n and frontier:
        nxt = []
        for q in frontier:
            # rustworkx gives the neighbors in a changing order: ties go to the lower index
            for nb in sorted(coupling.neighbors(q), key=lambda x: (cost_q[x], x)):
                if nb not in region and len(region) < n:
                    region.append(nb)
                    nxt.append(nb)
        frontier = nxt
    return region, True


def compile_to_device(circ, cal: Calibration, layout: Optional[list] = None, steps=None) -> dict:
    """Native, fused ops on local slots 0..n-1 (slot k = physical qubit
    ``physical[k]``), plus the final position of every logical qubit.
    ``steps`` as in :func:`_logical_ops`. The SWAPs that a conditional gate
    needs always run, so the layout does not depend on the outcomes."""
    import rustworkx as rx

    n = circ.num_qubits
    if n > cal.num_qubits:
        raise ValueError(f"{n} qubits do not fit on {cal.name} ({cal.num_qubits} qubits)")
    ops = _logical_ops(circ, cal.native, steps)
    pairs: dict = {}
    for op in ops:
        if len(op[1]) == 2:
            key = (min(op[1]), max(op[1]))
            pairs[key] = pairs.get(key, 0) + 1
    edges = cal.edges                     # a layout given by the user is taken as is
    if layout is None:
        edges = cal.edges if cal.all_to_all else cal.usable_edges
        per_qubit = [0] * n
        for op in ops:
            for q in op[1]:
                per_qubit[q] += 1
        layout, _ = _choose_layout(cal, n, pairs, ops_per_qubit=per_qubit)
    physical = list(layout)
    if len(physical) != n:
        raise ValueError(f"layout must contain exactly {n} physical qubit indices")
    if any(isinstance(q, bool) or not isinstance(q, Integral) for q in physical):
        raise ValueError("layout entries must be integer physical qubit indices")
    if len(set(physical)) != n:
        raise ValueError("layout physical qubit indices must be distinct")
    if any(q < 0 or q >= cal.num_qubits for q in physical):
        raise ValueError(f"layout indices must be in [0, {cal.num_qubits})")
    pos = list(range(n))                  # logical -> slot
    occupant = list(range(n))             # slot -> logical
    if cal.all_to_all:
        adjacent = lambda a, b: True      # noqa: E731
    else:
        slots = rx.PyGraph()
        slots.add_nodes_from(range(n))
        slots.add_edges_from_no_data([(k, l) for k in range(n) for l in range(k + 1, n)
                                      if (min(physical[k], physical[l]),
                                          max(physical[k], physical[l])) in edges])
        dist = rx.distance_matrix(slots, null_value=math.inf)
        adjacent = lambda a, b: dist[a][b] == 1         # noqa: E731

    routed = []
    for op in ops:
        if len(op[1]) == 1:
            routed.append((op[0], (pos[op[1][0]],)) + tuple(op[2:]))
            continue
        a, b = op[1]
        while not adjacent(pos[a], pos[b]):
            # move a one step towards b along a shortest path
            sa, sb = pos[a], pos[b]
            if not math.isfinite(dist[sa][sb]):
                raise ValueError(f"layout {physical}: qubits {physical[sa]} and {physical[sb]} "
                                 f"are not connected within the layout on {cal.name}")
            step = min((s for s in range(n) if dist[sa][s] == 1),
                       key=lambda s: dist[s][sb])
            for c, t in ((sa, step), (step, sa), (sa, step)):
                routed.extend(_native_cx(c, t, cal.native))
            la, lb = occupant[sa], occupant[step]
            occupant[sa], occupant[step] = lb, la
            pos[la], pos[lb] = step, sa
        routed.append((op[0], (pos[a], pos[b])) + tuple(op[2:]))
    return {"ops": _fuse(routed), "physical": physical, "final_pos": pos}


# --------------------------------------------------------------------------
# noisy simulation
# --------------------------------------------------------------------------

def _pulses(cal: Calibration, m: np.ndarray) -> int:
    """Physical single-qubit pulses needed for the 2x2 unitary ``m``."""
    theta = 2 * math.acos(min(1.0, abs(m[0, 0])))
    if theta < 1e-9:
        return 0                          # diagonal: virtual Z
    if cal.decomposition == "arbitrary":
        return 1
    if abs(theta - math.pi / 2) < 1e-9:
        return 1                          # one sx (or equivalent pi/2 pulse)
    if abs(theta - math.pi) < 1e-9:
        return cal.pi_rotation_pulses    # two sx pulses on IBM; one native pi pulse if calibrated
    return 2


def _relax_fidelity(duration, t1, t2):
    """Process fidelity of T1/T2 relaxation over ``duration``."""
    if duration <= 0:
        return 1.0
    t2 = min(t2, 2 * t1)
    gamma = 1 - math.exp(-duration / t1) if math.isfinite(t1) else 0.0
    coh = math.exp(-duration / t2) if math.isfinite(t2) else 1.0
    return (1 + (1 - gamma) + 2 * coh) / 4


def _depolarizing_param(error, dim, relax_process_fidelity):
    """Depolarizing parameter giving average infidelity ``error`` once the
    relaxation during the gate is accounted for (Aer's convention)."""
    if error <= 0:
        return 0.0
    f_total = ((dim + 1) * (1 - error) - 1) / dim          # process fidelity
    f_dep = min(1.0, f_total / relax_process_fidelity)
    return max(0.0, (1 - f_dep) * dim * dim / (dim * dim - 1))


def _fold(ops, scale: float):
    """Local folding G -> G G^dag G of a share of the ops, spread evenly."""
    m = len(ops)
    n_fold = min(m, round((scale - 1) / 2 * m)) if m else 0
    chosen = {int(j * m / n_fold) for j in range(n_fold)} if n_fold else set()
    out = []
    for k, op in enumerate(ops):
        out.append(op)
        if k in chosen:
            inv = (op[0], op[1], op[2].conj().T) + tuple(op[3:])
            out.extend([inv, op])
    return out, (1 + 2 * n_fold / m) if m else 1.0


def _validate_zne_scale_factors(scale_factors) -> tuple[float, ...]:
    """Return usable ZNE scales, rejecting invalid or duplicate points."""
    try:
        factors = tuple(scale_factors)
    except TypeError:
        raise ValueError("scale_factors must be an iterable of finite numbers") from None
    if len(factors) < 2:
        raise ValueError("scale_factors must contain at least two distinct values >= 1")
    normalized = []
    for value in factors:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("scale_factors must contain finite numbers >= 1")
        try:
            value = float(value)
        except (OverflowError, ValueError):
            raise ValueError("scale_factors must contain finite numbers >= 1") from None
        if not math.isfinite(value) or value < 1.0:
            raise ValueError("scale_factors must contain finite numbers >= 1")
        normalized.append(value)
    if len(set(normalized)) != len(normalized):
        raise ValueError("scale_factors must be distinct")
    return tuple(normalized)


def simulate_compiled(compiled: dict, cal: Calibration, n: int) -> np.ndarray:
    """Probabilities over logical bitstrings (no readout error) for compiled
    ops, exact (density matrix)."""
    dm = DensityMatrix(n)
    _run(compiled, cal, n, dm)
    return _to_logical(dm.probabilities(), compiled, n)


def _to_logical(probs: np.ndarray, compiled: dict, n: int) -> np.ndarray:
    """Reorder probabilities (bit k = slot k) so that bit i = logical qubit i."""
    pos = compiled["final_pos"]
    tensor = probs.reshape((2,) * n)                  # axis n-1-k = slot k
    tensor = np.transpose(tensor, [n - 1 - pos[n - 1 - axis] for axis in range(n)])
    return tensor.reshape(-1)


def _late_starts(compiled: dict, cal: Calibration, n: int) -> list:
    """Start time of each gate when all run as late as possible, in a circuit
    as long as the one that ``_run`` schedules as early as possible."""
    phys, durations = compiled["physical"], []
    for op in compiled["ops"]:
        if op[0] not in ("1q", "2q"):
            raise ValueError("late scheduling needs a circuit of gates only")
        slots = [phys[s] for s in op[1]]
        durations.append(_pulses(cal, op[2]) * cal.sq_duration[slots[0]] if len(slots) == 1
                         else cal.two_qubit(*slots)[1])
    early = [0.0] * n
    for op, duration in zip(compiled["ops"], durations):
        finish = max(early[s] for s in op[1]) + duration
        for s in op[1]:
            early[s] = finish
    late, starts = [max(early, default=0.0)] * n, []
    for op, duration in zip(reversed(compiled["ops"]), reversed(durations)):
        starts.append(min(late[s] for s in op[1]) - duration)
        for s in op[1]:
            late[s] = starts[-1]
    return starts[::-1]


def _run(compiled: dict, cal: Calibration, n: int, dm, late: bool = False) -> None:
    """Drive ``dm`` (anything with apply_1q, apply_2q, depolarize, relax)
    through the scheduled, noisy compiled circuit. Gates start as early as
    possible, or as late as possible with ``late`` (gates only)."""
    phys = compiled["physical"]
    t = [0.0] * n
    late_starts = _late_starts(compiled, cal, n) if late else None

    # relaxation is applied lazily: T1/T2 channels compose, so the time a
    # qubit spends after its last gate is accumulated and applied once,
    # right before the qubit is used again (or at the end)
    pending = [0.0] * n

    def flush(slot):
        p = phys[slot]
        duration, pending[slot] = pending[slot], 0.0
        if duration > 0 and (math.isfinite(cal.t1[p]) or math.isfinite(cal.t2[p])):
            dm.relax(slot, duration, cal.t1[p], cal.t2[p])

    def relax(slot, duration):
        pending[slot] += duration

    written: dict = {}                    # classical bit -> time it is known
    for index, op in enumerate(compiled["ops"]):
        slots = op[1]
        dynamic = op[0] not in ("1q", "2q")
        condition = op[-1] if dynamic else None
        if op[0] in ("measure", "reset"):
            error, duration, dims = 0.0, cal.readout_duration, 2
        elif len(slots) == 1:
            p = phys[slots[0]]
            pulses = _pulses(cal, op[2])
            duration = pulses * cal.sq_duration[p]
            error = 1 - (1 - cal.sq_error[p]) ** pulses
            dims = 2
        else:
            pa, pb = phys[slots[0]], phys[slots[1]]
            error, duration = cal.two_qubit(pa, pb)
            dims = 4
        start = max(t[s] for s in slots)
        if late_starts is not None:
            start = max(start, late_starts[index])      # max: rounding only
        if condition is not None:
            first, size, _ = condition
            start = max([start] + [written.get(c, 0.0) for c in range(first, first + size)])
        for s in slots:
            relax(s, start - t[s])
            flush(s)
        if dynamic:
            dm.when(condition)
        if op[0] == "measure":
            dm.measure(slots[0], op[2], cal.p01[phys[slots[0]]], cal.p10[phys[slots[0]]])
            written[op[2]] = start + duration
        elif op[0] == "reset":
            dm.reset(slots[0], cal.p01[phys[slots[0]]], cal.p10[phys[slots[0]]])
        elif len(slots) == 1:
            dm.apply_1q(op[2], slots[0])
        else:
            # 4x4 matrices are in the basis |slot1 slot0>
            dm.apply_2q(op[2], slots[0], slots[1])
            if cal.zz_overrotation:
                dm.apply_2q(rzz_matrix(cal.zz_overrotation), slots[0], slots[1])
            coherent = cal.coherent_2q.get((min(pa, pb), max(pa, pb)))
            if coherent is not None:
                dm.apply_2q(coherent, slots[0], slots[1])
        f_relax = 1.0
        for s in slots:
            f_relax *= _relax_fidelity(duration, cal.t1[phys[s]], cal.t2[phys[s]])
        lam = _depolarizing_param(error, dims, f_relax)
        if lam > 0:
            dm.depolarize(slots, lam)
        if dynamic:
            dm.when(None)
        for s in slots:
            relax(s, duration)
            t[s] = start + duration
    end = max(t) if t else 0.0
    for s in range(n):
        relax(s, end - t[s])
        flush(s)


class _Program:
    """Records the noisy circuit as unitaries and Pauli channels: the
    trajectory form of what ``_run`` does to a density matrix. Depolarizing
    noise is exact; T1/T2 relaxation is Pauli-twirled (px = py = gamma/4,
    pz = (1 - exp(-t/T2))/2 - gamma/4), as in Stim-style circuit noise."""

    def __init__(self):
        self.steps = []        # ("u", qubits, matrix) or ("p", qubits, p_event, weights)

    def apply_1q(self, m, q):
        self.steps.append(("u", (q,), m))

    def apply_2q(self, m, q0, q1):
        self.steps.append(("u", (q0, q1), m))

    def depolarize(self, qubits, lam):
        d2 = 4 ** len(qubits)
        if lam > 0:
            self.steps.append(("p", tuple(qubits), lam * (d2 - 1) / d2, None))

    def relax(self, q, duration, t1, t2):
        if duration <= 0:
            return
        t2 = min(t2, 2 * t1)
        gamma = 1 - math.exp(-duration / t1) if math.isfinite(t1) else 0.0
        pz = (1 - math.exp(-duration / t2)) / 2 - gamma / 4 if math.isfinite(t2) else 0.0
        weights = np.array([gamma / 4, gamma / 4, max(0.0, pz)])
        if weights.sum() > 0:
            self.steps.append(("p", (q,), float(weights.sum()), weights / weights.sum()))


def _draw_error(qubits, weights, rng):
    """A non-identity Pauli on ``qubits``, one number per qubit: uniform for
    depolarizing noise (weights None), else X/Y/Z with the given weights."""
    if weights is None:
        k = int(rng.integers(1, 4 ** len(qubits)))
        return [(k >> (2 * i)) & 3 for i in range(len(qubits))]
    return [int(rng.choice(3, p=weights)) + 1]


def _trajectories(compiled: dict, cal: Calibration, n: int, support: np.ndarray, seed: int = 7):
    """Mean probabilities by quantum trajectories with no-error splitting.

    The probability P0 that no noise event happens is computed exactly; its
    contribution is the ideal output. Only trajectories with at least one
    event are sampled: the first event is drawn from its exact distribution,
    and the run restarts from a saved copy of the ideal state before it.
    """
    prog = _Program()
    _run(compiled, cal, n, prog)
    steps = prog.steps
    p_event = np.array([st[2] if st[0] == "p" else 0.0 for st in steps])
    log_keep = np.log1p(-np.minimum(p_event, 1 - 1e-15))
    before = np.concatenate([[0.0], np.cumsum(log_keep)[:-1]])   # log P(no event before i)
    p0 = float(np.exp(log_keep.sum()))
    first = np.where(p_event > 0, p_event * np.exp(before), 0.0)
    n_unitary = sum(1 for st in steps if st[0] == "u")

    engine = FusedTrajectories(n, [(st[1], st[2] if st[0] == "u" else None) for st in steps],
                               CHECKPOINT_BYTES)
    noise_steps = np.nonzero(p_event > 0)[0].tolist()
    ideal = _to_logical(engine.ideal, compiled, n)
    if p0 >= 1 - 1e-12 or first.sum() <= 0:
        return ideal, {"engine": "trajectories (no noise events)", "trajectories": 0,
                       "standard_error": 0.0}

    rng = np.random.default_rng(seed)
    first = first / first.sum()
    max_traj = int(min(MAX_TRAJECTORIES,
                       max(MIN_TRAJECTORIES, MAX_TRAJECTORY_WORK / (max(1, n_unitary) * 2 ** n))))
    total, values = None, []
    while len(values) < max_traj:
        i0 = int(rng.choice(len(steps), p=first))
        errors = {}
        for i in noise_steps:
            if i == i0 or (i > i0 and rng.random() < steps[i][2]):
                errors[i] = _draw_error(steps[i][1], steps[i][3], rng)
        probs = _to_logical(engine.run(errors), compiled, n)
        total = probs if total is None else total + probs
        values.append(float(probs[support].sum()))
        k = len(values)
        if k >= MIN_TRAJECTORIES and \
                (1 - p0) * np.std(values, ddof=1) / math.sqrt(k) <= TARGET_STANDARD_ERROR:
            break
    k = len(values)
    se = float((1 - p0) * np.std(values, ddof=1) / math.sqrt(k)) if k > 1 else math.nan
    mean = p0 * ideal + (1 - p0) * total / k
    return mean, {"engine": f"{k} trajectories", "trajectories": k, "standard_error": se,
                  "p_no_error": p0}


def _readout(compiled, cal):
    phys, pos = compiled["physical"], compiled["final_pos"]
    return ([cal.p01[phys[pos[i]]] for i in range(len(pos))],
            [cal.p10[phys[pos[i]]] for i in range(len(pos))])


def _no_misread_probability(probs: np.ndarray, p01, p10) -> float:
    """Probability that no qubit is misread, averaged over the outcomes in
    ``probs`` (bit i = qubit i): a 0 is misread with p01, a 1 with p10."""
    t = np.asarray(probs, dtype=float)
    for a, b in zip(p01, p10):                 # contracts the lowest bit first
        t = t.reshape(-1, 2) @ np.array([1 - a, 1 - b])
    return float(t[0])


def _mirror(compiled: dict) -> dict:
    """The compiled circuit followed by its inverse (same native ops,
    reversed and conjugated). Ideally it returns every qubit to |0>, so its
    success is measurable whatever the original output looks like."""
    inverse = []
    for op in reversed(compiled["ops"]):
        inverse.append((op[0], op[1], op[2].conj().T) + tuple(op[3:]))
    n = len(compiled["final_pos"])
    return {**compiled, "ops": list(compiled["ops"]) + inverse, "final_pos": list(range(n))}


def _prepare(qasm_path_or_circuit, calibration, exact_only: bool = False):
    circ = (qasm_path_or_circuit if isinstance(qasm_path_or_circuit, _circuit.Circuit)
            else _circuit.load(qasm_path_or_circuit))
    cal = load(calibration)
    n = circ.num_qubits
    limit = MAX_QUBITS if exact_only else MAX_QUBITS_TRAJECTORIES
    if n > limit:
        kind = "exact density-matrix" if exact_only else "trajectory"
        return None, f"{n} qubits > {limit} ({kind} limit)"
    support = np.abs(statevector(circ)) ** 2 > 1e-9
    fraction = float(support.sum()) / 2 ** n
    return (circ, cal, support, fraction), None


def _simulate(compiled: dict, cal: Calibration, n: int, support: np.ndarray, seed: int = 7):
    """Mean probabilities and engine info: exact up to MAX_QUBITS, else
    quantum trajectories (see ``_trajectories``)."""
    if n <= MAX_QUBITS:
        return simulate_compiled(compiled, cal, n), {"engine": "exact density matrix"}
    return _trajectories(compiled, cal, n, support, seed)


def success_fraction(qasm_path_or_circuit, calibration, layout: Optional[list] = None) -> dict:
    """Unmitigated reliability on a calibrated device.

    Two metrics, chosen from the ideal output:

    - ``output_distribution`` (ideal output on at most half of the bitstrings):
      ``simulate.distribution_quality``, 1 for the ideal output distribution
      and 0 for random bitstrings. With trajectories, ``standard_error`` is
      that of ``output_support_probability``, the chance of an allowed outcome;
    - ``mirror`` (broad outputs, e.g. variational circuits): the circuit
      followed by its inverse is simulated on the device; its probability of
      returning to |0...0> without readout error, F_mirror, gives the
      circuit's estimated fidelity sqrt(F_mirror), times the probability
      that no measured qubit is misread. An estimate: errors in the two
      halves are assumed independent; coherent errors can partly cancel.

    Exact (density matrix) up to 10 qubits, quantum trajectories up to 20
    (``standard_error`` then reports the sampling uncertainty).
    """
    prepared, reason = _prepare(qasm_path_or_circuit, calibration)
    if prepared is None:
        return {"available": False, "reason": reason}
    circ, cal, support, fraction = prepared
    n = circ.num_qubits
    compiled = compile_to_device(circ, cal, layout)
    p01, p10 = _readout(compiled, cal)
    result = {"available": True,
              "device_model": f"{cal.name} calibration",
              "calibration_source": cal.source,
              "not_specified": list(cal.not_specified),
              "physical_qubits": compiled["physical"],
              "two_qubit_gates": sum(1 for op in compiled["ops"] if op[0] == "2q")}
    if fraction <= 0.5:
        probs, engine = _simulate(compiled, cal, n, support)
        ideal = np.abs(statevector(circ)) ** 2
        noisy = apply_readout_error(probs, p01, p10)
        result.update(metric="output_distribution", **engine,
                      output_support_fraction=fraction,
                      output_support_probability=float(noisy[support].sum()),
                      success_fraction=distribution_quality(noisy, ideal),
                      success_fraction_readout_mitigated=distribution_quality(probs, ideal))
    else:
        zero = np.zeros(2 ** n, dtype=bool)
        zero[0] = True
        probs, engine = _simulate(_mirror(compiled), cal, n, zero)
        f_mirror = float(probs[0])
        fidelity = math.sqrt(max(0.0, f_mirror))
        # The mirror run only gives the fidelity. The circuit being scored is
        # the original one, whose broad output holds ones as well as zeroes,
        # so both readout errors count, weighted by its ideal output.
        readout = _no_misread_probability(np.abs(statevector(circ)) ** 2, p01, p10)
        if "standard_error" in engine:          # propagate to sqrt
            engine["standard_error"] = engine["standard_error"] / (2 * max(fidelity, 1e-12))
        result.update(metric="mirror", **engine, mirror_success=f_mirror,
                      output_support_fraction=fraction,
                      success_fraction=fidelity * readout,
                      success_fraction_readout_mitigated=fidelity)
    return result


class _ErrorBudget:
    """Adds up what ``_run`` would apply: log-probabilities that no two-qubit,
    single-qubit or relaxation error happens. Same channels as ``_Program``."""

    def __init__(self):
        self.log = {"two_qubit_gates": 0.0, "single_qubit_gates": 0.0, "relaxation": 0.0}
        self.used = set()

    def apply_1q(self, m, q):
        self.used.add(q)

    def apply_2q(self, m, q0, q1):
        self.used.update((q0, q1))

    def _event(self, source, p):
        self.log[source] += math.log1p(-min(p, 1 - 1e-15))

    def depolarize(self, qubits, lam):
        d2 = 4 ** len(qubits)
        self._event("two_qubit_gates" if len(qubits) == 2 else "single_qubit_gates",
                    lam * (d2 - 1) / d2)

    def relax(self, q, duration, t1, t2):
        if q not in self.used:            # still |0>: relaxation does nothing
            return
        prog = _Program()
        prog.relax(q, duration, t1, t2)
        for step in prog.steps:
            self._event("relaxation", step[2])


def error_budget(qasm_path_or_circuit, calibration, layout: Optional[list] = None) -> dict:
    """Estimated reliability of a circuit too large to simulate: the probability
    that no gate, relaxation or readout error happens on the calibrated device.

    The circuit is compiled and scheduled as in :func:`success_fraction`, so
    routing and idle times count. An error does not always change the output,
    so the estimate is usually below the simulated reliability
    (research/calibrations/validate_error_budget.py). Coherent errors of the
    calibration are left out. ``no_error`` splits the result by source.
    """
    circ = (qasm_path_or_circuit if isinstance(qasm_path_or_circuit, _circuit.Circuit)
            else _circuit.load(qasm_path_or_circuit))
    cal = load(calibration)
    if "two-qubit error" in cal.not_specified:
        return {"available": False, "reason": f"{cal.name} does not state every two-qubit error"}
    if circ.num_qubits > cal.num_qubits:
        return {"available": False, "reason": f"{circ.num_qubits} qubits do not fit on {cal.name} "
                                              f"({cal.num_qubits} qubits)"}
    try:
        compiled = compile_to_device(circ, cal, layout)
    except ValueError as error:           # e.g. no connected region of that size
        return {"available": False, "reason": str(error)}
    budget = _ErrorBudget()
    _run(compiled, cal, circ.num_qubits, budget)
    p01, p10 = _readout(compiled, cal)
    budget.log["readout"] = sum(math.log1p(-min((a + b) / 2, 1 - 1e-15)) for a, b in zip(p01, p10))
    return {"available": True,
            "device_model": f"{cal.name} calibration",
            "not_specified": list(cal.not_specified),
            "coherent_errors_left_out": bool(cal.zz_overrotation or cal.coherent_2q),
            "two_qubit_gates": sum(1 for op in compiled["ops"] if op[0] == "2q"),
            "no_error": {source: math.exp(v) for source, v in budget.log.items()},
            "success_fraction": math.exp(sum(budget.log.values()))}


class _CliffordProgram(_Program):
    """``_Program`` where a qubit still in |0> does not relax."""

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


_PAULIS = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
_X_PART, _Z_PART = np.array([0, 1, 1, 0]), np.array([0, 0, 1, 1])      # of I, X, Y, Z


def _pauli_table(u: np.ndarray) -> Optional[tuple]:
    """Index of U P U^dagger for every Pauli P (the first qubit is the lowest
    base-4 digit), and whether its sign is -1. None if ``u`` is not Clifford."""
    paulis = np.array(_PAULIS if len(u) == 2 else [np.kron(b, a) for b in _PAULIS for a in _PAULIS])
    overlap = np.einsum("rji,pji->pr", paulis.conj(), u @ paulis @ u.conj().T).real / len(u)
    size = np.abs(overlap)
    return (size.argmax(1), overlap.min(1) < -0.5) if size.max(1).min() > 1 - 1e-6 else None


def _conjugate(frame: np.ndarray, qubits: tuple, table: np.ndarray) -> np.ndarray:
    """Apply ``table`` to the Paulis on ``qubits``; returns their old indices."""
    old = sum(frame[q].astype(int) << (2 * i) for i, q in enumerate(qubits))
    for i, q in enumerate(qubits):
        frame[q] = (table[old] >> (2 * i)) & 3
    return old


def _ideal_outputs(steps, checks, generators, final_pos, shots, rng) -> np.ndarray:
    """Outcomes of the circuit without noise, one column per shot. Each check,
    taken back to the initial |0>s, becomes a product of Zs whose sign is the
    parity of the output."""
    n = len(final_pos)
    frame = np.zeros((n, len(checks)), dtype=np.int8)
    frame[final_pos] = 3 * checks.T
    parity = np.zeros(len(checks), dtype=bool)
    for kind, q, *rest in reversed(steps):
        if kind == "u":
            table, negative = _pauli_table(rest[0].conj().T)
            parity ^= negative[_conjugate(frame, q, table)]
    # each check has a column where no other check acts (its free column)
    own = [int(np.flatnonzero((checks.sum(0) == 1) & (row == 1))[0]) for row in checks]
    output = np.zeros(n, dtype=np.uint8)
    output[own] = parity
    mix = rng.integers(0, 2, (n, shots))
    return output[:, None] ^ ((generators.T.astype(np.int64) @ mix) % 2).astype(np.uint8)


def _output_checks(generators: np.ndarray) -> np.ndarray:
    """Parity checks (rows, modulo 2) of the space spanned by ``generators``."""
    m, pivots = generators.astype(np.uint8).copy(), []
    n = m.shape[1]
    for column in range(n):
        row = len(pivots)
        found = np.flatnonzero(m[row:, column]) + row
        if not len(found):
            continue
        m[[row, found[0]]] = m[[found[0], row]]
        others = np.flatnonzero(m[:, column])
        m[others[others != row]] ^= m[row]
        pivots.append(column)
    free = [c for c in range(n) if c not in pivots]
    checks = np.zeros((len(free), n), dtype=np.uint8)
    for i, column in enumerate(free):
        checks[i, column] = 1
        checks[i, pivots] = m[:len(pivots), column]
    return checks


def clifford_success(qasm_path_or_circuit, calibration, layout: Optional[list] = None,
                     late: bool = False, shots: int = 20000, seed: int = 7) -> dict:
    """Reliability of a Clifford circuit of any width, by sampling errors.

    Unlike :func:`error_budget`, an error counts only if it changes the output
    distribution. The noise is the same: depolarizing gates, Pauli-twirled
    relaxation and readout, without the coherent errors of the calibration.
    ``late`` starts every gate as late as possible, so that qubits wait in |0>.

    The ideal output of a Clifford circuit is uniform over an affine space.
    Flips inside that space leave it unchanged; all others leave the support.
    ``success_fraction`` is then ``simulate.distribution_quality``.

    ``decide_regime`` does not use it. On hardware the noise model is too
    optimistic, and the pessimism of ``error_budget`` partly hides that
    (research/hardware_validation/BIASES.md).
    """
    if isinstance(shots, bool) or not isinstance(shots, Integral) or shots < 1:
        raise ValueError("shots must be a positive integer")
    circ = (qasm_path_or_circuit if isinstance(qasm_path_or_circuit, _circuit.Circuit)
            else _circuit.load(qasm_path_or_circuit))
    cal, n = load(calibration), circ.num_qubits
    if "two-qubit error" in cal.not_specified:
        return {"available": False, "reason": f"{cal.name} does not state every two-qubit error"}
    if n > cal.num_qubits:
        return {"available": False, "reason": f"{n} qubits do not fit on {cal.name} "
                                              f"({cal.num_qubits} qubits)"}
    try:
        compiled = compile_to_device(circ, cal, layout)
    except ValueError as error:
        return {"available": False, "reason": str(error)}
    left_out = bool(cal.zz_overrotation or cal.coherent_2q)
    incoherent = copy.copy(cal)
    incoherent.zz_overrotation, incoherent.coherent_2q = 0.0, {}
    program = _CliffordProgram()
    _run(compiled, incoherent, n, program, late)

    # Columns 0..n-1 follow the Z of each initial |0>; their X parts span the
    # space of harmless flips. The other columns follow the errors of a shot.
    rng = np.random.default_rng(seed)
    frame = np.zeros((n, n + shots), dtype=np.int8)
    frame[np.arange(n), np.arange(n)] = 3
    for kind, q, *rest in program.steps:
        if kind == "u":
            table = _pauli_table(rest[0])
            if table is None:
                return {"available": False, "reason": "the circuit is not Clifford"}
            _conjugate(frame, q, table[0])
            continue
        probability, weights = rest
        hit = np.flatnonzero(rng.random(shots) < probability)
        if weights is None:
            k = rng.integers(1, 4 ** len(q), len(hit))
            errors = [(k >> (2 * i)) & 3 for i in range(len(q))]
        else:
            errors = [rng.choice(3, p=weights, size=len(hit)) + 1]
        for slot, e in zip(q, errors):
            a = frame[slot, n + hit]
            x, z = _X_PART[a] ^ _X_PART[e], _Z_PART[a] ^ _Z_PART[e]
            frame[slot, n + hit] = np.where(x, np.where(z, 2, 1), np.where(z, 3, 0))
    flips = _X_PART[frame][compiled["final_pos"]].astype(np.uint8)
    checks = _output_checks(flips[:, :n].T)
    if not len(checks):
        return {"available": False, "reason": "the ideal output is uniform: it cannot show noise"}
    ideal = _ideal_outputs(program.steps, checks, flips[:, :n].T, compiled["final_pos"], shots, rng)
    p01, p10 = (np.asarray(p)[:, None] for p in _readout(compiled, cal))
    changed = flips[:, n:]
    changed = changed ^ (rng.random((n, shots)) < np.where(ideal ^ changed, p10, p01))
    kept = float(1 - ((checks.astype(np.int64) @ changed) % 2).any(0).mean())
    uniform = 2.0 ** -len(checks)               # a random bitstring in the support
    return {"available": True,
            "device_model": f"{cal.name} calibration",
            "not_specified": list(cal.not_specified),
            "coherent_errors_left_out": left_out,
            "schedule": "late" if late else "early",
            "two_qubit_gates": sum(1 for op in compiled["ops"] if op[0] == "2q"),
            "output_support_fraction": uniform,
            "output_support_probability": kept,
            "standard_error": math.sqrt(kept * (1 - kept) / shots) / (1 - uniform),
            "success_fraction": max(0.0, (kept - uniform) / (1 - uniform))}


def zne_values(qasm_path_or_circuit, calibration, scale_factors=(1, 2, 3),
               layout: Optional[list] = None):
    """Success fractions at each noise scale (local folding of the native
    ops). Returns (prepared info dict, scales reached, raw values, values
    with ideal readout mitigation) or (None, reason)."""
    scale_factors = _validate_zne_scale_factors(scale_factors)
    prepared, reason = _prepare(qasm_path_or_circuit, calibration, exact_only=True)
    if prepared is None:
        return None, reason
    circ, cal, support, fraction = prepared
    if fraction > 0.5:
        return None, (f"ideal output support covers {fraction:.0%} of bitstrings: "
                      "the ZNE bias needs a concentrated output")
    compiled = compile_to_device(circ, cal, layout)
    if not any(op[0] == "2q" for op in compiled["ops"]):
        return None, "no two-qubit gates to fold"
    p01, p10 = _readout(compiled, cal)
    folded = []
    for scale in scale_factors:
        ops, reached = _fold(compiled["ops"], float(scale)) if scale != 1 else (compiled["ops"], 1.0)
        folded.append((ops, reached))
    scales = [reached for _, reached in folded]
    if len(set(scales)) != len(scales):
        raise ValueError("scale_factors are too close to produce distinct folded noise scales")
    raw, rem = [], []
    for ops, reached in folded:
        probs = simulate_compiled({**compiled, "ops": ops}, cal, circ.num_qubits)
        rem.append(float(probs[support].sum()))
        raw.append(float(apply_readout_error(probs, p01, p10)[support].sum()))
    info = {"device_model": f"{cal.name} calibration", "physical_qubits": compiled["physical"],
            "asymptote": fraction}
    return (info, scales, raw, rem), None


# --------------------------------------------------------------------------
# export from a Qiskit backend (optional)
# --------------------------------------------------------------------------

def from_qiskit_backend(backend, name: Optional[str] = None, source: str = "") -> dict:
    """Build a calibration dict from a Qiskit ``BackendV2`` (a real IBM
    backend or a fake one). Needs Qiskit; qregime itself does not."""
    target = backend.target
    n = backend.num_qubits
    props = target.qubit_properties or [None] * n

    def first_2q():
        for gate in ("cz", "ecr", "cx"):
            if gate in target.operation_names:
                return gate
        raise ValueError("backend has no cz, ecr or cx gate")

    gate2 = first_2q()
    sx = target["sx"]
    measure = target["measure"]
    pairs, edges = {}, set()
    for qargs, inst in target[gate2].items():
        if inst is None:
            continue
        a, b = sorted(qargs)
        edges.add((a, b))
        key = f"{a},{b}"
        error = inst.error or 0.0
        if key in pairs:      # directed gates: keep the better direction
            error = min(error, pairs[key]["error"])
        pairs[key] = {"error": error, "duration": inst.duration or 0.0}
    return {
        "schema": SCHEMA,
        "name": name or backend.name,
        "source": source or f"exported from Qiskit backend {backend.name}",
        "num_qubits": n,
        "connectivity": sorted([list(e) for e in edges]),
        "single_qubit": {"error": [(sx[(q,)].error or 0.0) if (q,) in sx else None for q in range(n)],
                         "duration": [(sx[(q,)].duration or 0.0) if (q,) in sx else None
                                      for q in range(n)],
                         "decomposition": "zsx"},
        "two_qubit": {"native": "cx" if gate2 == "cx" else "cz",
                      "error": float(np.median([p["error"] for p in pairs.values()])),
                      "duration": float(np.median([p["duration"] for p in pairs.values()])),
                      "pairs": pairs},
        "readout": {"p01": [(measure[(q,)].error or 0.0) if (q,) in measure else None
                            for q in range(n)],
                    "p10": [(measure[(q,)].error or 0.0) if (q,) in measure else None
                            for q in range(n)]},
        "idle": {"t1": [getattr(p, "t1", None) for p in props],
                 "t2": [getattr(p, "t2", None) for p in props]},
    }
