"""Magic-state factories with as many distillation levels as the T-count needs.

qregime used to price one 15-to-1 factory whatever the T-count. One level
turns injected states of error p into states of error 35 p^3, so at p = 0.1%
it exhausts a 1% error budget after ~286,000 T gates. This module prices the
levels a computation needs and reports the error they leave behind.

Model
-----
- Level l outputs p_l = 35 p_{l-1}^3 (Litinski 2019), starting from injected
  states at the physical error rate p.
- Every level is the 15-to-1 block of Litinski, "A Game of Surface Codes":
  11 tiles of 2 d^2 qubits, one state every 11 time steps of d cycles. The top
  level runs at the computation's distance. A lower level runs at the smallest
  odd distance whose own logical failure, 121 patch-steps x p_L(d_l), stays
  below its output error p_l.
- ``k_l = ceil(15 d_{l-1} / d_l)`` lower units keep a level fed, so
  Q_1 = 22 d_1^2 and Q_l = 22 d_l^2 + k_l Q_{l-1}.

Not charged to the error budget: logical errors inside the top level.
Distillation detects part of them, and how many it misses depends on the
layout. Litinski's optimized factories (Quantum 3, 205) are smaller than
these because they use separate X, Z and measurement distances.
"""
from __future__ import annotations

import math

TILES = 11
TIME_STEPS = 11
PATCH_STEPS = TILES * TIME_STEPS
MAX_LEVELS = 4


def block_qubits(d: int) -> int:
    """One 15-to-1 block at distance d."""
    return TILES * 2 * d * d


def distilled_error(p_in: float, levels: int) -> float:
    """Error per state after ``levels`` rounds of 15-to-1 distillation."""
    e = p_in
    for _ in range(levels):
        e = min(1.0, 35 * e ** 3)
    return e


def levels_needed(p_in: float, target: float):
    """Fewest levels with output error <= ``target``; None if MAX_LEVELS is not enough."""
    for levels in range(1, MAX_LEVELS + 1):
        if distilled_error(p_in, levels) <= target:
            return levels
    return None


def _distance_for(target: float, pl_of_d, d_max: int) -> int:
    d = 3
    while d < d_max and PATCH_STEPS * pl_of_d(d) > target:
        d += 2
    return min(d, d_max)


def factory(d: int, p_in: float, levels: int, pl_of_d) -> dict:
    """A ``levels``-level factory for a computation at distance ``d``.
    ``pl_of_d(d)`` is the logical error per patch per d rounds."""
    distances = [_distance_for(distilled_error(p_in, lvl), pl_of_d, d)
                 for lvl in range(1, levels)] + [d]
    units, qubits = [1], block_qubits(distances[0])
    for lower, upper in zip(distances, distances[1:]):
        k = math.ceil(15 * lower / upper)
        units.append(k)
        qubits = block_qubits(upper) + k * qubits
    return {"levels": levels, "qubits": qubits, "distances": distances, "units": units,
            "p_out": distilled_error(p_in, levels)}
