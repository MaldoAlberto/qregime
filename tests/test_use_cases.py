"""The demo circuits must solve their problem when there is no noise."""
import importlib.util
import pathlib

import numpy as np
import pytest

from qregime import circuit, simulate

PATH = pathlib.Path(__file__).parents[1] / "examples" / "use_cases.py"
spec = importlib.util.spec_from_file_location("use_cases", PATH)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


def noiseless(problem):
    circuits, answer, exact, tolerance, *_ = problem()
    probs = [abs(simulate.statevector(circuit.parse(demo.qasm(n, ops)))) ** 2 for n, ops in circuits]
    return answer(probs), exact, tolerance


@pytest.mark.parametrize("problem", [demo.magnet, demo.hydrogen, demo.option_price, demo.search])
def test_noiseless_circuit_meets_the_tolerance(problem):
    value, exact, tolerance = noiseless(problem)
    assert abs(value - exact) <= tolerance


def test_qaoa_beats_random_but_misses_its_tolerance():
    value, exact, tolerance = noiseless(demo.split_assets)
    assert 0.9 < value < exact - tolerance


def test_multi_controlled_z():
    n = 4
    ops = [("h", None, (q,)) for q in range(n)] + demo.flip_phase_of_ones(n)
    psi = simulate.statevector(circuit.parse(demo.qasm(n, ops)))
    expected = np.ones(2 ** n)
    expected[-1] = -1
    assert np.allclose(psi / psi[0], expected)
