"""Input and resource guards for trajectory simulation."""
import numpy as np
import pytest

from qregime.circuit import parse
from qregime import simulate


@pytest.fixture
def noisy_circuit():
    return parse("OPENQASM 2.0; qreg q[2]; cx q[0], q[1];")


@pytest.mark.parametrize("shots", [0, -1, 1.5, True])
def test_depolarizing_trajectories_rejects_invalid_shot_counts(noisy_circuit, shots):
    with pytest.raises(ValueError, match="shots must be a positive integer"):
        simulate.depolarizing_trajectories(
            noisy_circuit, np.array([0]), 0.01, shots=shots)


def test_trajectory_memory_limit_is_checked_before_sampling(noisy_circuit, monkeypatch):
    monkeypatch.setattr(simulate, "MAX_TRAJECTORY_MEMORY_BYTES", 0)

    def unexpected_rng(*_args, **_kwargs):
        raise AssertionError("sampling arrays must not be allocated over the memory limit")

    monkeypatch.setattr(simulate.np.random, "default_rng", unexpected_rng)
    assert simulate.depolarizing_trajectories(
        noisy_circuit, np.array([0]), 0.01, shots=1) is None
