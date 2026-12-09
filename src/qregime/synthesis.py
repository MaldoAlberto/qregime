"""T-count after Clifford+T synthesis of arbitrary-angle rotations.

pyzx's ``Circuit.tcount()`` counts every non-Clifford phase as one T gate.
That is exact for T and T-dagger (phases that are odd multiples of pi/4), but
an arbitrary rotation such as ``rz(0.3)`` is not a T gate: a fault-tolerant
machine has to approximate it with a Clifford+T sequence, and the sequence
gets longer as the required precision grows. Ross and Selinger's gridsynth
(arXiv:1403.2975) needs about ``3 * log2(1/eps)`` T gates per rotation for
spectral-norm error ``eps``: ~32 at eps = 1e-3, ~104 at 1e-10. Feeding the
pyzx count to a resource estimator therefore undercounts the T gates, and so
the runtime and the magic-state factories, of every circuit with rotations
(VQE, QAOA, QFT, Hamiltonian simulation) by one to two orders of magnitude.

This module splits the non-Clifford content of a circuit into exact T gates
and rotations that need synthesis, and charges each rotation its gridsynth
T-count. The error budget follows the convention of Haiqu's
``clifford_t_synthesis`` (``total_precision_tolerance``): the sum of the
per-rotation spectral-norm errors, split evenly across the rotations.

The per-rotation cost is a closed form fitted with pygridsynth on random
angles (research/synthesis/fit_gridsynth.py, gridsynth_fit.json):
``T(eps) = 3.037 * log2(1/eps) + 2.32``, within 0.7 T of the measured mean
from eps = 1e-2 to 1e-12 (spread +/-2 T between angles). With
``method="gridsynth"`` and pygridsynth installed (``pip install
qregime[synthesis]``), every distinct angle is synthesized instead.

Not modelled: synthesis that targets a whole U3 or several rotations at
once (e.g. TRASYN, arXiv:2503.15843, or repeat-until-success circuits),
which can need fewer T gates; and ancilla-based rotation schemes that trade
T gates for qubits. The closed form is an upper reference for those, not a
lower bound.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Optional

# Fitted with research/synthesis/fit_gridsynth.py (pygridsynth 2.0.0,
# 40 uniform random angles, eps from 1e-2 to 1e-12).
GRIDSYNTH_SLOPE = 3.037
GRIDSYNTH_INTERCEPT = 2.32

# Default total synthesis error (sum of per-rotation spectral-norm errors).
# It consumes part of the total FTQC failure budget (1e-2 by default). The
# decision layer reserves the conservative 2*epsilon outcome-probability bound.
DEFAULT_SYNTHESIS_ERROR = 1e-3

# Below this pygridsynth's and Haiqu's synthesis lose numerical accuracy.
MIN_EPSILON = 1e-13
FORMULA_EPSILON_MIN = 1e-12
FORMULA_EPSILON_MAX = 1e-2


def classify_non_clifford(circuit) -> dict:
    """Split the non-Clifford phases of a pyzx circuit (basic gates).

    Returns ``{"exact_t": int, "rotations": int, "rotation_phases": list}``:
    ``exact_t`` counts phases that are odd multiples of pi/4 (T, T-dagger and
    their equivalents), ``rotations`` the other non-Clifford phases, each of
    which needs Clifford+T synthesis. ``rotation_phases`` holds those phases
    as fractions of pi, in circuit order.
    """
    exact_t = 0
    phases = []
    for gate in circuit.gates:
        if not hasattr(gate, "phase") or gate.tcount() == 0:
            # Clifford, or a multi-qubit gate whose T gates appear after
            # to_basic_gates() as separate phase gates
            continue
        phase = Fraction(gate.phase) if not isinstance(gate.phase, Fraction) else gate.phase
        if phase.denominator == 4:
            exact_t += 1
        else:
            phases.append(phase)
    return {"exact_t": exact_t, "rotations": len(phases), "rotation_phases": phases}


def rotation_t_cost(epsilon: float) -> float:
    """Expected gridsynth T-count of one Rz rotation to spectral-norm error ``epsilon``."""
    if not math.isfinite(epsilon) or not FORMULA_EPSILON_MIN <= epsilon <= FORMULA_EPSILON_MAX:
        raise ValueError(
            f"formula fit is calibrated only for epsilon in "
            f"[{FORMULA_EPSILON_MIN:g}, {FORMULA_EPSILON_MAX:g}], got {epsilon}")
    return GRIDSYNTH_SLOPE * math.log2(1 / epsilon) + GRIDSYNTH_INTERCEPT


def _gridsynth_t(phase: Fraction, epsilon: float) -> int:
    import mpmath
    from pygridsynth.gridsynth import gridsynth_gates

    precision = max(30, int(-math.log10(epsilon)) * 3 + 20)
    with mpmath.workdps(precision):
        theta = mpmath.mpf(phase.numerator) * mpmath.pi / phase.denominator
        return gridsynth_gates(theta=theta, epsilon=mpmath.mpf(epsilon)).count("T")


def synthesized_tcount(circuit, synthesis_error: float = DEFAULT_SYNTHESIS_ERROR,
                       method: str = "formula",
                       classified: Optional[dict] = None) -> dict:
    """T-count of ``circuit`` after synthesizing its rotations into Clifford+T.

    ``circuit`` is a pyzx circuit in basic gates. ``synthesis_error`` is the
    total spectral-norm error allowed for all rotations, split evenly, so each
    gets ``synthesis_error / rotations``. ``method`` is ``"formula"`` (the
    fitted gridsynth cost, no extra dependency) or ``"gridsynth"`` (run
    pygridsynth on every distinct angle). ``classified`` reuses the output of
    :func:`classify_non_clifford` for this circuit.

    Returns ``{"tcount", "exact_t", "rotations", "epsilon_per_rotation",
    "t_per_rotation", "pyzx_tcount", "synthesis_error", "method"}``;
    ``tcount`` is what a fault-tolerant estimate should use.
    """
    if method not in ("formula", "gridsynth"):
        raise ValueError(f"method must be 'formula' or 'gridsynth', got {method!r}")
    try:
        synthesis_error = float(synthesis_error)
    except (TypeError, ValueError):
        raise ValueError("synthesis_error must be a finite number in (0, 1)") from None
    if not math.isfinite(synthesis_error) or not 0 < synthesis_error < 1:
        raise ValueError("synthesis_error must be a finite number in (0, 1)")
    c = classified if classified is not None else classify_non_clifford(circuit)
    n_rot = c["rotations"]
    out = {"exact_t": c["exact_t"], "rotations": n_rot,
           "pyzx_tcount": c["exact_t"] + n_rot,
           "synthesis_error": synthesis_error, "method": method,
           "count_kind": "estimated" if method == "formula" and n_rot else "exact"}
    if n_rot == 0:
        return dict(out, tcount=c["exact_t"], epsilon_per_rotation=None, t_per_rotation=0.0)
    eps = synthesis_error / n_rot
    if eps < MIN_EPSILON:
        raise ValueError(
            f"{n_rot} rotations with total synthesis error {synthesis_error:g} need "
            f"{eps:.1e} per rotation, below the {MIN_EPSILON:g} that gridsynth "
            "resolves reliably; raise synthesis_error")
    if method == "formula":
        rot_t = n_rot * rotation_t_cost(eps)
    else:
        cache: dict = {}
        rot_t = 0
        for phase in c["rotation_phases"]:
            if phase not in cache:
                cache[phase] = _gridsynth_t(phase, eps)
            rot_t += cache[phase]
    tcount = c["exact_t"] + int(math.ceil(rot_t))
    return dict(out, tcount=tcount, epsilon_per_rotation=eps, t_per_rotation=rot_t / n_rot)
