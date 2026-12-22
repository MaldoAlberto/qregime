"""Proposition 1 as stated in the README, and the two cases that bound it."""
import itertools
import random
from fractions import Fraction

import pyzx as zx


def _reduced_tcount(n, edges, angles):
    circuit = zx.Circuit(n)
    for (a, b), angle in zip(edges, angles):
        circuit.add_gate("CNOT", a, b)
        circuit.add_gate("ZPhase", b, phase=angle)
        circuit.add_gate("CNOT", a, b)
    graph = circuit.to_graph()
    zx.full_reduce(graph, quiet=True)
    return zx.tcount(graph)


def test_full_reduce_removes_nothing_from_a_non_clifford_zz_layer():
    rng = random.Random(1)
    for _ in range(60):
        n = rng.randint(2, 9)
        pairs = list(itertools.combinations(range(n), 2))
        edges = rng.sample(pairs, rng.randint(1, len(pairs)))
        for denominator in (4, 13, 64):
            angles = [Fraction(rng.choice([1, 3, 5, 7]), denominator) for _ in edges]
            assert _reduced_tcount(n, edges, angles) == len(edges)


def test_clifford_angles_are_excluded():
    edges = list(itertools.combinations(range(5), 2))
    assert _reduced_tcount(5, edges, [Fraction(1, 2)] * 10) == 0


def test_other_methods_can_do_better_with_t_angles():
    """T on the 10 pair parities of 5 bits equals T-dagger on the 5 four-bit ones."""
    for x in itertools.product((0, 1), repeat=5):
        pairs = sum(sum(s) % 2 for s in itertools.combinations(x, 2))
        fours = sum(sum(s) % 2 for s in itertools.combinations(x, 4))
        assert (pairs + fours) % 8 == 0
