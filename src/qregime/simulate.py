"""Small numpy simulators for qregime's circuits (no quantum SDK needed).

- ``statevector``: exact pure state, used for the ideal output support and
  the entanglement probe (up to ~20 qubits).
- ``DensityMatrix``: exact mixed state with the noise channels qregime
  needs (depolarizing, T1/T2 relaxation), used for noisy and calibrated
  simulations up to ~10 qubits.
- ``FusedTrajectories``: pure-state runs with sampled Pauli errors.

Both noisy engines group consecutive steps into blocks of a few qubits
(``cluster``) and apply one matrix per block, which gives the same result as
step-by-step evolution in far fewer passes over the state.

Conventions: qubit 0 is the least significant bit of a basis-state index
(as in Qiskit), so probabilities can be compared directly across tools.
"""
from __future__ import annotations

import cmath
import math
from numbers import Integral

import numpy as np

from .circuit import Circuit

#: basis |control target>
_CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)


def u_matrix(theta: float, phi: float, lam: float) -> np.ndarray:
    """OpenQASM U(theta, phi, lambda)."""
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -cmath.exp(1j * lam) * s],
                     [cmath.exp(1j * phi) * s, cmath.exp(1j * (phi + lam)) * c]], dtype=complex)


def fused_ops(ops, marks=()) -> list:
    """Merge consecutive one-qubit gates on the same qubit into one 2x2
    matrix. Input: (kind, qubits, params, tag) from ``Circuit.basis_ops``;
    output: ("1q", (q,), matrix, tags) and ("CX", (c, t), None, tags), where
    tags lists the top-level instructions each op came from.

    For every tag in ``marks``, pending gates on that instruction's qubits
    are flushed right after its last op and a ("mark", qubits, None, [tag])
    entry is emitted there, so noise can be attached to the instruction
    without moving it past later gates.
    """
    marks = set(marks)
    pending: dict = {}
    out = []

    def flush(q):
        if q in pending:
            m, tags = pending.pop(q)
            out.append(("1q", (q,), m, tags))

    def close(tag, qubits):
        for q in qubits:
            flush(q)
        out.append(("mark", tuple(qubits), None, [tag]))

    current, current_qubits = None, set()
    for kind, qubits, params, tag in ops:
        if tag != current:
            if current in marks:
                close(current, sorted(current_qubits))
            current, current_qubits = tag, set()
        current_qubits.update(qubits)
        if kind == "U":
            q = qubits[0]
            m, tags = pending.get(q, (np.eye(2, dtype=complex), []))
            pending[q] = (u_matrix(*params) @ m, tags + [tag])
        else:
            for q in qubits:
                flush(q)
            out.append(("CX", qubits, None, [tag]))
    if current in marks:
        close(current, sorted(current_qubits))
    for q in sorted(pending):
        flush(q)
    return out


# --------------------------------------------------------------------------
# block fusion
# --------------------------------------------------------------------------

def cluster(step_qubits, max_qubits: int) -> list:
    """Group steps into blocks acting on at most ``max_qubits`` qubits.

    ``step_qubits`` lists the qubits of each step, in circuit order. Returns
    [(qubits, step indices)]. Applying the blocks in order is equivalent to
    applying the steps in order: open blocks never share a qubit, and a block
    closes before a later one reuses any of its qubits.
    """
    owner: dict = {}               # qubit -> open block
    closed = []
    for i, qubits in enumerate(step_qubits):
        touched = []
        for q in qubits:
            block = owner.get(q)
            if block is not None and not any(block is b for b in touched):
                touched.append(block)
        merged, steps = set(qubits), []
        for block in sorted(touched, key=lambda b: len(b[0])):
            if len(merged | block[0]) <= max_qubits:
                merged |= block[0]
                steps += block[1]
            else:
                closed.append(block)
                for q in block[0]:
                    del owner[q]
        steps.append(i)
        block = (merged, steps)
        for q in merged:
            owner[q] = block
    still_open = {id(b): b for b in owner.values()}
    return [(tuple(sorted(qs)), sorted(steps))
            for qs, steps in closed + list(still_open.values())]


def _apply_block(tensor: np.ndarray, order: tuple, m: np.ndarray, qubits: tuple):
    """Apply ``m`` to the axes of ``qubits`` (first qubit least significant).
    ``order[k]`` is the qubit on axis k. The block's axes come out first and
    are not moved back; the new order is returned with the tensor."""
    base, k = tensor.shape[0], len(qubits)
    lead = tuple(reversed(qubits))
    out = np.tensordot(m.reshape((base,) * (2 * k)), tensor,
                       axes=(range(k, 2 * k), [order.index(q) for q in lead]))
    return out, lead + tuple(q for q in order if q not in qubits)


def _canonical(tensor: np.ndarray, order: tuple) -> np.ndarray:
    """Flatten with qubit 0 as the least significant digit."""
    n = len(order)
    return np.transpose(tensor, [order.index(q) for q in range(n - 1, -1, -1)]).reshape(-1)


# --------------------------------------------------------------------------
# pure states
# --------------------------------------------------------------------------

def _apply_1q_sv(psi: np.ndarray, m: np.ndarray, q: int, n: int) -> np.ndarray:
    psi = psi.reshape(2 ** (n - 1 - q), 2, 2 ** q)
    return np.einsum("ij,ajb->aib", m, psi).reshape(-1)


def _apply_cx_sv(psi: np.ndarray, c: int, t: int, n: int) -> np.ndarray:
    tensor = psi.reshape((2,) * n)
    ax_c, ax_t = n - 1 - c, n - 1 - t
    index = [slice(None)] * n
    index[ax_c] = 1
    sub = tensor[tuple(index)]
    axis = ax_t if ax_t < ax_c else ax_t - 1
    sub[...] = np.flip(sub, axis=axis).copy()
    return tensor.reshape(-1)


def statevector(circ: Circuit) -> np.ndarray:
    """Final state of ``circ`` from |0...0>, ignoring non-unitary instructions."""
    n = circ.num_qubits
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0
    for kind, qubits, m, _ in fused_ops(circ.basis_ops()):
        if kind == "1q":
            psi = _apply_1q_sv(psi, m, qubits[0], n)
        else:
            psi = _apply_cx_sv(psi, qubits[0], qubits[1], n)
    return psi


def bipartite_entropy(psi: np.ndarray, n: int, n_a: int) -> float:
    """Von Neumann entropy (bits) of qubits 0..n_a-1 of the pure state psi."""
    s = np.linalg.svd(psi.reshape(2 ** (n - n_a), 2 ** n_a), compute_uv=False)
    p = s ** 2
    p = p[p > 1e-15]
    return max(0.0, float(-np.sum(p * np.log2(p))))


# --------------------------------------------------------------------------
# mixed states
# --------------------------------------------------------------------------

_PAULIS = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
#: rows are vec(P) for the Paulis P on one and two qubits, scaled to be unitary
_PAULI_BASIS = {
    1: _PAULIS.reshape(4, 4) / math.sqrt(2),
    2: np.array([np.kron(b, a) for b in _PAULIS for a in _PAULIS]).reshape(16, 16) / 2,
}


def _transfer_matrix(m: np.ndarray) -> np.ndarray:
    """Real Pauli transfer matrix of the unitary ``m`` (one or two qubits)."""
    basis = _PAULI_BASIS[1 if len(m) == 2 else 2]
    return (basis.conj() @ np.kron(m, m.conj()) @ basis.T).real


class DensityMatrix:
    """Exact mixed state on n qubits (practical up to ~10-11 qubits).

    Stored as its 4**n real Pauli expectation values Tr(P rho). Operations
    are recorded and applied in fused blocks when the state is read."""

    #: qubits per fused block
    BLOCK_QUBITS = 3

    def __init__(self, n: int):
        self.n = n
        self._steps = []                               # (qubits, transfer matrix)
        self._order = tuple(range(n - 1, -1, -1))
        zero = np.array([1.0, 0.0, 0.0, 1.0])          # <I>, <X>, <Y>, <Z> of |0>
        state = np.ones(1)
        for _ in range(n):
            state = np.multiply.outer(state, zero).reshape(-1)
        self._state = state.reshape((4,) * n)

    def apply_1q(self, m: np.ndarray, q: int):
        self._steps.append(((q,), _transfer_matrix(m)))

    def apply_2q(self, m: np.ndarray, q0: int, q1: int):
        """``m`` is 4x4 in the basis |q1 q0> (q0 least significant)."""
        self._steps.append(((q0, q1), _transfer_matrix(m)))

    def apply_cx(self, c: int, t: int):
        self.apply_2q(_CX, t, c)

    def depolarize(self, qubits, lam: float):
        """rho -> (1 - lam) rho + lam Tr_S(rho) (x) I/d on the qubits S."""
        if lam <= 0:
            return
        diagonal = np.full(4 ** len(qubits), 1.0 - lam)
        diagonal[0] = 1.0
        self._steps.append((tuple(qubits), np.diag(diagonal)))

    def relax(self, q: int, duration: float, t1: float, t2: float):
        """Amplitude damping (T1) and dephasing (T2) for ``duration`` seconds."""
        if duration <= 0:
            return
        t2 = min(t2, 2 * t1)
        a = math.exp(-duration / t1)
        coh = math.exp(-duration / t2)
        m = np.diag([1.0, coh, coh, a])
        m[3, 0] = 1.0 - a
        self._steps.append(((q,), m))

    def _flush(self):
        steps, self._steps = self._steps, []
        for qubits, indices in cluster([qs for qs, _ in steps], self.BLOCK_QUBITS):
            k = len(qubits)
            block = np.eye(4 ** k).reshape((4,) * k + (4 ** k,))
            order = tuple(range(k - 1, -1, -1)) + (k,)   # axis k: the input index
            for i in indices:
                qs, m = steps[i]
                local = tuple(qubits.index(q) for q in qs)
                block, order = _apply_block(block, order, m, local)
            block = np.transpose(block, [order.index(q) for q in range(k - 1, -1, -1)] + [k])
            self._state, self._order = _apply_block(
                self._state, self._order, block.reshape(4 ** k, 4 ** k), qubits)

    def probabilities(self) -> np.ndarray:
        self._flush()
        diagonal = self._state[np.ix_(*[(0, 3)] * self.n)]      # I and Z terms only
        to_probs = np.array([[0.5, 0.5], [0.5, -0.5]])
        order = self._order
        for q in range(self.n):
            diagonal, order = _apply_block(diagonal, order, to_probs, (q,))
        return _canonical(diagonal, order).clip(min=0)


class StateVector:
    """A pure state on n qubits with in-place gate and Pauli kernels, for
    building the fused blocks of ``FusedTrajectories``.
    Bit q of the amplitude index is qubit q. Views use a few large axes
    rather than n axes of size 2, which keeps numpy's inner loops long."""

    def __init__(self, n: int, psi: np.ndarray = None):
        self.n = n
        if psi is None:
            psi = np.zeros(2 ** n, dtype=complex)
            psi[0] = 1.0
        self.psi = psi

    def copy(self) -> "StateVector":
        return StateVector(self.n, self.psi.copy())

    def _view(self, fixed: dict):
        qs = sorted(fixed, reverse=True)
        shape, index, prev = [], [], self.n
        for q in qs:
            shape += [2 ** (prev - q - 1), 2]
            index += [slice(None), fixed[q]]
            prev = q
        shape.append(2 ** prev)
        index.append(slice(None))
        return self.psi.reshape(shape)[tuple(index)]

    def apply_1q(self, m: np.ndarray, q: int):
        a, b = self._view({q: 0}), self._view({q: 1})
        a_old = a.copy()
        a *= m[0, 0]
        a += m[0, 1] * b
        b *= m[1, 1]
        b += m[1, 0] * a_old

    def apply_2q(self, m: np.ndarray, q0: int, q1: int):
        """``m`` is 4x4 in the basis |q1 q0> (q0 least significant)."""
        views = [self._view({q1: k >> 1, q0: k & 1}) for k in range(4)]
        old = [v.copy() for v in views]
        for i, v in enumerate(views):
            terms = [(m[i, j], old[j]) for j in range(4) if m[i, j] != 0]
            v[...] = terms[0][0] * terms[0][1]
            for c, o in terms[1:]:
                v += c * o

    def pauli(self, k: int, q: int):
        """Apply Pauli k (0 = I, 1 = X, 2 = Y, 3 = Z) to qubit q."""
        if k == 1 or k == 2:
            a, b = self._view({q: 0}), self._view({q: 1})
            tmp = a.copy()
            a[...] = b
            b[...] = tmp
            if k == 2:                  # Y = i X Z: after the swap, a holds old b
                a *= -1j
                b *= 1j
        elif k == 3:
            self._view({q: 1})[...] *= -1

    def probabilities(self) -> np.ndarray:
        return self.psi.real ** 2 + self.psi.imag ** 2


class FusedTrajectories:
    """Runs a circuit many times from |0...0>, each time with a different set
    of Pauli errors, without repeating work that is common to all runs.

    ``steps`` lists (qubits, matrix) in circuit order; matrix None marks a
    place where an error may be inserted. Blocks without errors use a matrix
    computed once, and each run starts from a saved copy of the ideal state
    just before its first block with an error."""

    BLOCK_QUBITS = 5

    def __init__(self, n: int, steps: list, checkpoint_bytes: int = 2 ** 28):
        self.n, self.steps = n, steps
        self.blocks = cluster([qubits for qubits, _ in steps], self.BLOCK_QUBITS)
        self.block_of = {i: b for b, (_, indices) in enumerate(self.blocks) for i in indices}
        self.matrices = [self._matrix(b, {}) for b in range(len(self.blocks))]
        saved = max(1, checkpoint_bytes // (16 * 2 ** n))
        self.stride = max(1, math.ceil(len(self.blocks) / saved))
        psi = np.zeros((2,) * n, dtype=complex)
        psi[(0,) * n] = 1.0
        order = tuple(range(n - 1, -1, -1))
        self.checkpoints = []
        for b, (qubits, _) in enumerate(self.blocks):
            if b % self.stride == 0:
                self.checkpoints.append((psi, order))     # never modified in place
            psi, order = _apply_block(psi, order, self.matrices[b], qubits)
        self.ideal = self._probabilities(psi, order)

    @staticmethod
    def _probabilities(psi, order):
        return _canonical(psi.real ** 2 + psi.imag ** 2, order)

    def _matrix(self, b: int, errors: dict) -> np.ndarray:
        qubits, indices = self.blocks[b]
        k = len(qubits)
        # the matrix is evolved as a state whose k low bits are the input index
        sv = StateVector(2 * k, np.eye(2 ** k, dtype=complex).reshape(-1))
        for i in indices:
            qs, m = self.steps[i]
            local = [k + qubits.index(q) for q in qs]
            if m is not None:
                (sv.apply_1q if len(qs) == 1 else sv.apply_2q)(m, *local)
            elif i in errors:
                for q, pauli in zip(local, errors[i]):
                    sv.pauli(pauli, q)
        return sv.psi.reshape(2 ** k, 2 ** k)

    def run(self, errors: dict) -> np.ndarray:
        """Final probabilities with the Paulis ``errors[step]`` (one number
        per qubit of the step, as in ``StateVector.pauli``) inserted."""
        by_block: dict = {}
        for i, paulis in errors.items():
            by_block.setdefault(self.block_of[i], {})[i] = paulis
        if not by_block:
            return self.ideal
        slot = min(by_block) // self.stride
        psi, order = self.checkpoints[slot]
        for b in range(slot * self.stride, len(self.blocks)):
            m = self._matrix(b, by_block[b]) if b in by_block else self.matrices[b]
            psi, order = _apply_block(psi, order, m, self.blocks[b][0])
        return self._probabilities(psi, order)


def apply_readout_error(probs: np.ndarray, p01, p10) -> np.ndarray:
    """Per-qubit readout flips: p01[i] = P(read 1 | 0), p10[i] = P(read 0 | 1)."""
    n = len(p01)
    t = np.asarray(probs, dtype=float).reshape((2,) * n)
    for i in range(n):
        axis = n - 1 - i
        m = np.array([[1 - p01[i], p10[i]], [p01[i], 1 - p10[i]]])
        t = np.moveaxis(np.tensordot(m, t, axes=([1], [axis])), 0, axis)
    return t.reshape(-1)


# --------------------------------------------------------------------------
# qregime's depolarizing model (two-qubit gates only)
# --------------------------------------------------------------------------

#: top-level gate names that receive the two-qubit depolarizing error
DEPOLARIZED_GATES = ("cx", "cz", "ecr", "rzz", "cp")


def distribution_quality(noisy: np.ndarray, ideal: np.ndarray) -> float:
    """How much of the ideal output distribution is left: 1 if ``noisy`` equals
    ``ideal``, 0 if it is as far from it as random bitstrings are.

    1 - TV(noisy, ideal) / TV(random, ideal), floored at 0, for two kinds of
    random output, and the lower of the two results:

    - uniform over all bitstrings;
    - uniform over the ideal support, with ``noisy`` restricted to it. Noise
      that only shuffles the allowed outcomes shows here. Skipped if the ideal
      is within 0.1 of uniform on its support: there is nothing to shuffle.

    Global depolarizing noise of fidelity F gives exactly F. Needs a
    non-uniform ideal.
    """
    scale = 0.5 * np.abs(ideal - 1 / len(ideal)).sum()
    if scale <= 1e-9:
        raise ValueError("a uniform ideal output cannot show noise")
    quality = 1 - 0.5 * np.abs(noisy - ideal).sum() / scale
    support = ideal > 1e-9
    kept, inside = noisy[support].sum(), ideal[support]
    spread = 0.5 * np.abs(inside - 1 / len(inside)).sum()
    if spread >= 0.1 and kept > 0:
        quality = min(quality, 1 - 0.5 * np.abs(noisy[support] / kept - inside).sum() / spread)
    return float(max(0.0, quality))


def _noisy_ops(circ: Circuit) -> list:
    """Fused ops with a ("mark", qubits, None, tags) at every noise event: one
    after each native two-qubit gate (``DEPOLARIZED_GATES``), and one after
    each CX in the decomposition of any other gate (swap, crz, ccx,
    user-defined...)."""
    native = {k for k, inst in enumerate(circ.instructions)
              if inst.name in DEPOLARIZED_GATES and len(inst.qubits) == 2}
    out = []
    for op in fused_ops(circ.basis_ops(), marks=native):
        if op[0] == "mark":
            op = ("mark", tuple(circ.instructions[op[3][0]].qubits), None, op[3])
        out.append(op)
        if op[0] == "CX" and op[3][0] not in native:
            out.append(("mark", op[1], None, op[3]))
    return out


def depolarizing_probabilities(circ: Circuit, p_2q: float) -> np.ndarray:
    """Exact terminal measurement distribution under the two-qubit noise model."""
    dm = DensityMatrix(circ.num_qubits)
    for kind, qubits, m, _ in _noisy_ops(circ):
        if kind == "1q":
            dm.apply_1q(m, qubits[0])
        elif kind == "CX":
            dm.apply_cx(*qubits)
        else:
            dm.depolarize(qubits, p_2q)
    return dm.probabilities()


def depolarizing_success(circ: Circuit, support: np.ndarray, p_2q: float) -> float:
    """Exact probability of landing in ``support`` under two-qubit noise."""
    return float(depolarizing_probabilities(circ, p_2q)[support].sum())


#: cap on trajectory work (amplitude updates) before giving up
MAX_TRAJECTORY_WORK = 4e10
# Bound the temporary hit and Pauli arrays before allocating them.
MAX_TRAJECTORY_MEMORY_BYTES = 512 * 1024 * 1024


def depolarizing_trajectories(circ: Circuit, support: np.ndarray, p_2q: float,
                              shots: int = 150, seed: int = 42,
                              return_distribution: bool = False,
                              ideal_probs: np.ndarray | None = None):
    """Monte Carlo version of :func:`depolarizing_success` for circuits too
    large for a density matrix. Each trajectory draws the depolarizing
    events (a uniformly random two-qubit Pauli with probability ``p_2q``
    after each noisy gate); trajectories without events land in the support
    with probability 1, the others are simulated and contribute their exact
    probability of landing in the support. Returns (estimate, trajectories
    simulated), or None if the work would exceed ``MAX_TRAJECTORY_WORK``.
    """
    if isinstance(shots, bool) or not isinstance(shots, Integral) or shots <= 0:
        raise ValueError("shots must be a positive integer")
    shots = int(shots)
    ops = _noisy_ops(circ)
    n_events = sum(op[0] == "mark" for op in ops)
    sample_bytes = shots * n_events * (
        np.dtype(np.bool_).itemsize + 2 * np.dtype(np.int64).itemsize
    )
    if sample_bytes > MAX_TRAJECTORY_MEMORY_BYTES:
        return None

    rng = np.random.default_rng(seed)
    hits = rng.random((shots, n_events)) < p_2q
    to_simulate = int(hits.any(axis=1).sum())
    n = circ.num_qubits
    if to_simulate * len(ops) * 2 ** n > MAX_TRAJECTORY_WORK:
        return None
    paulis = rng.integers(0, 4, size=(shots, n_events, 2))
    total = 0.0
    noisy_probs = np.zeros(2 ** n, dtype=float) if return_distribution else None
    if return_distribution and ideal_probs is None:
        ideal_probs = np.abs(statevector(circ)) ** 2
    engine = None
    if to_simulate:
        steps, step_of = [], []          # step_of[event] = its index in steps
        for kind, qubits, m, _ in ops:
            if kind == "mark":
                step_of.append(len(steps))
                steps.append((qubits, None))
            elif kind == "CX":
                steps.append(((qubits[1], qubits[0]), _CX))
            else:
                steps.append((qubits, m))
        engine = FusedTrajectories(n, steps)
    for shot in range(shots):
        if not hits[shot].any():
            total += 1.0
            if noisy_probs is not None:
                noisy_probs += ideal_probs
            continue
        probabilities = engine.run({step_of[j]: paulis[shot, j]
                                    for j in np.nonzero(hits[shot])[0]})
        total += float(np.sum(probabilities[support]))
        if noisy_probs is not None:
            noisy_probs += probabilities
    result = (total / shots, to_simulate)
    if noisy_probs is not None:
        return result + (noisy_probs / shots,)
    return result
