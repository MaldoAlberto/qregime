"""Dynamic circuits: mid-circuit measurement, reset and ``if (c == k)``.

Two questions, two treatments:

- **Resources.** The gates are counted as if every conditional gate ran
  (:func:`static_counterpart`). That is the worst case, and the one a machine
  must be ready for. Each mid-circuit measurement or reset is one more logical
  operation for error correction (``mid_circuit_measurements`` in
  ``resources.code_points``).
- **Reliability without error correction.** :func:`success_fraction` follows
  every classical outcome with its own density matrix, on the calibrated
  device, and compares the distribution of the classical bits with the ideal
  one. It is exact, so it is limited to small circuits.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import calibration as _calibration
from . import circuit as _circuit
from .simulate import DensityMatrix, _transfer_matrix, distribution_quality

#: classical bits written before the end; each can double the number of branches
MAX_BRANCH_BITS = 10
#: density-matrix entries over all branches (8 bytes each)
MAX_ENTRIES = 2 ** 24
MAX_OUTPUT_BITS = 20

_KET_BRA = {(a, b): np.eye(2, dtype=complex)[:, [a]] @ np.eye(2, dtype=complex)[[b], :]
            for a in (0, 1) for b in (0, 1)}
_T = {key: _transfer_matrix(m) for key, m in _KET_BRA.items()}      # rho -> |a><b| rho |b><a|


# --------------------------------------------------------------------------
# structure
# --------------------------------------------------------------------------

def _flat(circ):
    """(instruction, condition) with the bodies of ``if`` unpacked, no barriers."""
    for inst in circ.instructions:
        if inst.name == "if":
            for sub in inst.body:
                if sub.name != "barrier":
                    yield sub, inst.condition
        elif inst.name != "barrier":
            yield inst, None


def _bits(condition):
    offset, size, _ = condition
    return range(offset, offset + size)


def drop_idle_resets(circ):
    """``circ`` without the resets that do nothing: on a qubit not used yet, or
    not used again. Many exported files begin with them."""
    def unused(instructions):
        touched, idle = set(), set()
        for k, inst in instructions:
            if inst.name == "reset" and inst.qubits[0] not in touched:
                idle.add(k)
            elif inst.name != "barrier":
                touched.update(inst.qubits)
        return idle

    numbered = list(enumerate(circ.instructions))
    idle = unused(numbered)
    idle |= unused([(k, i) for k, i in reversed(numbered) if k not in idle])
    if not idle:
        return circ
    return replace(circ, instructions=[i for k, i in numbered if k not in idle])


def _final_measurements(circ) -> dict:
    """{position in ``_flat``: clbit} of the measurements that can wait until
    the end: neither the qubit nor the classical bit is used again."""
    qubits, bits, final = set(), set(), {}
    steps = list(_flat(circ))
    for k in range(len(steps) - 1, -1, -1):
        inst, condition = steps[k]
        if inst.name == "measure":
            if condition is None and inst.qubits[0] not in qubits and inst.clbits[0] not in bits:
                final[k] = inst.clbits[0]
            bits.add(inst.clbits[0])
        if condition is not None:
            bits.update(_bits(condition))
        qubits.update(inst.qubits)
    return final


def summary(circ):
    """What makes ``circ`` dynamic, or None if it only has final measurements."""
    try:
        _circuit.strip_final_measurements(circ)
        return None
    except _circuit.QASMError:
        pass
    final = _final_measurements(circ)
    steps = list(_flat(circ))
    return {
        "mid_circuit_measurements": sum(inst.name == "measure" and k not in final
                                        for k, (inst, _) in enumerate(steps)),
        "resets": sum(inst.name == "reset" for inst, _ in steps),
        "conditional_operations": sum(inst.name == "if" for inst in circ.instructions),
    }


def static_counterpart(circ) -> str:
    """OpenQASM text with the gates only, every conditional gate included."""
    gates = [inst for inst, _ in _flat(circ) if inst.name not in _circuit.NON_UNITARY]
    return _circuit.to_qasm(replace(circ, instructions=gates), gates_only=True)


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------

class _Branches:
    """One unnormalized density matrix per value of the classical bits. Its
    trace is the probability of that value. Gate methods act on the branches
    that satisfy the condition set with :meth:`when`."""

    def __init__(self, n: int):
        self.n = n
        self.states = {0: DensityMatrix(n)}
        self._active = list(self.states.values())

    def when(self, condition):
        if condition is None:
            self._active = list(self.states.values())
        else:
            offset, size, value = condition
            mask = (1 << size) - 1
            self._active = [s for key, s in self.states.items() if (key >> offset) & mask == value]

    def apply_1q(self, m, q):
        for s in self._active:
            s.apply_1q(m, q)

    def apply_2q(self, m, q0, q1):
        for s in self._active:
            s.apply_2q(m, q0, q1)

    def depolarize(self, qubits, lam):
        for s in self._active:
            s.depolarize(qubits, lam)

    def relax(self, q, duration, t1, t2):
        for s in self.states.values():
            s.relax(q, duration, t1, t2)

    def reset(self, q, p01=0.0, p10=0.0):
        """Measure and flip if 1: a misread leaves the qubit in 1."""
        m = ((1 - p01) * _T[0, 0] + p01 * _T[1, 0] + (1 - p10) * _T[0, 1] + p10 * _T[1, 1])
        for s in self._active:
            s._steps.append(((q,), m))

    def measure(self, q, clbit, p01=0.0, p10=0.0):
        active = {id(s) for s in self._active}
        recorded = ((1 - p01) * _T[0, 0] + p10 * _T[1, 1], p01 * _T[0, 0] + (1 - p10) * _T[1, 1])
        merged: dict = {}
        for key, s in self.states.items():
            s._flush()
            if id(s) not in active:
                self._add(merged, key, s)
                continue
            for bit in (0, 1):
                child = DensityMatrix.__new__(DensityMatrix)
                child.n, child._state, child._order = s.n, s._state, s._order
                child._steps = [((q,), recorded[bit])]
                child._flush()
                self._add(merged, (key & ~(1 << clbit)) | (bit << clbit), child)
        self.states = merged
        self._active = list(merged.values())

    def _add(self, merged, key, s):
        order = tuple(range(self.n - 1, -1, -1))
        s._state = np.transpose(s._state, [s._order.index(q) for q in order])
        s._order = order
        if s._state[(0,) * self.n] < 1e-13:         # <I>: the branch cannot happen
            return
        if key in merged:
            merged[key]._state = merged[key]._state + s._state
        else:
            merged[key] = s

    def distribution(self, final: dict, position: dict, readout) -> np.ndarray:
        """Probabilities of the output bits. ``final``: {clbit: slot} still to
        be measured; ``position``: {clbit: bit of the result};
        ``readout(slot)``: (p01, p10)."""
        out = np.zeros(2 ** len(position))
        clbits = list(final)
        slots = [final[c] for c in clbits]
        index = np.zeros(1, dtype=int)
        for c in clbits:
            index = np.add.outer(index, np.array([0, 1 << position[c]])).reshape(-1)
        others = tuple(self.n - 1 - s for s in range(self.n) if s not in slots)
        kept = [s for s in range(self.n - 1, -1, -1) if s in slots]
        for key, state in self.states.items():
            probs = state.probabilities().reshape((2,) * self.n).sum(axis=others)
            probs = np.transpose(probs, [kept.index(s) for s in slots])
            for axis, s in enumerate(slots):
                p01, p10 = readout(s)
                flip = np.array([[1 - p01, p10], [p01, 1 - p10]])
                probs = np.moveaxis(np.tensordot(flip, probs, axes=([1], [axis])), 0, axis)
            base = sum(1 << p for c, p in position.items() if c not in final and key >> c & 1)
            np.add.at(out, base + index, probs.reshape(-1))
        return out


def _ideal(ops, n) -> _Branches:
    branches = _Branches(n)
    for op in ops:
        if op[0] in ("1q", "2q"):
            branches.when(None)
        else:
            branches.when(op[-1])
        if op[0] == "measure":
            branches.measure(op[1][0], op[2])
        elif op[0] == "reset":
            branches.reset(op[1][0])
        elif len(op[1]) == 1:
            branches.apply_1q(op[2], op[1][0])
        else:
            branches.apply_2q(op[2], *op[1])
    return branches


def success_fraction(circ, calibration) -> dict:
    """Unmitigated reliability of a dynamic circuit on a calibrated device:
    ``simulate.distribution_quality`` of its classical bits. Same keys as
    ``calibration.success_fraction``."""
    cal = _calibration.load(calibration)
    n = circ.num_qubits
    steps = list(_flat(circ))
    final = _final_measurements(circ)
    written = sorted({inst.clbits[0] for inst, _ in steps if inst.name == "measure"})
    early = {inst.clbits[0] for k, (inst, _) in enumerate(steps)
             if inst.name == "measure" and k not in final}

    def unavailable(reason):
        return {"available": False, "reason": reason}

    if not written:
        return unavailable("the circuit measures nothing")
    if n > _calibration.MAX_QUBITS:
        return unavailable(f"{n} qubits > {_calibration.MAX_QUBITS} (exact density-matrix limit)")
    if (len(early) > MAX_BRANCH_BITS or 4 ** n * 2 ** len(early) > MAX_ENTRIES
            or len(written) > MAX_OUTPUT_BITS):
        return unavailable(f"{n} qubits with {len(early)} classical bits measured before the "
                           "end are too many for the exact simulation")
    kept = [(inst, condition) for k, (inst, condition) in enumerate(steps) if k not in final]
    compiled = _calibration.compile_to_device(circ, cal, steps=kept)
    where = {clbit: compiled["final_pos"][steps[k][0].qubits[0]] for k, clbit in final.items()}
    position = {c: k for k, c in enumerate(written)}
    physical = compiled["physical"]

    ideal = _ideal(compiled["ops"], n).distribution(where, position, lambda slot: (0.0, 0.0))
    support_fraction = float((ideal > 1e-9).sum()) / len(ideal)
    if support_fraction > 0.5:
        return unavailable(f"the ideal output covers {support_fraction:.0%} of the classical "
                           "outcomes, so it cannot show the noise")
    noisy = _Branches(n)
    _calibration._run(compiled, cal, n, noisy)
    output = noisy.distribution(where, position,
                                lambda slot: (cal.p01[physical[slot]], cal.p10[physical[slot]]))
    not_specified = list(cal.not_specified)
    if not cal.readout_duration:
        not_specified.append("readout duration")
    return {"available": True,
            "device_model": f"{cal.name} calibration",
            "calibration_source": cal.source,
            "not_specified": not_specified,
            "physical_qubits": physical,
            "two_qubit_gates": sum(op[0] in ("2q", "c2q") for op in compiled["ops"]),
            "metric": "output_distribution",
            "engine": "exact density matrix per classical outcome",
            "output_support_fraction": support_fraction,
            "output_support_probability": float(output[ideal > 1e-9].sum()),
            "success_fraction": distribution_quality(output, ideal)}
