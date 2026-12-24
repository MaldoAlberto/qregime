"""Regressions from the mathematics audit of 0.2.0."""
import math

import numpy as np
import pytest

import qregime
from qregime import calibration
from qregime.mitigation import zne_sampling_cost
from qregime.resources import (DATA_BLOCKS, _load_fit, code_points, logical_failure_rate,
                               stim_error_rate)
from qregime.simulate import distribution_quality

N, T = 16, 66313


def test_data_blocks_match_litinski_section_2():
    tiles = {b.name: (b.tiles(100), b.code_cycles) for b in DATA_BLOCKS}
    assert tiles == {"compact": (153, 9), "intermediate": (204, 5), "fast": (230, 1)}


def test_failure_bound_is_litinski_equation_11():
    """Tiles (data + factory) x code cycles x failure rate, with the factory
    pace: an independent evaluation for the compact block and 15-to-1."""
    p, d, fit = 1e-3, 15, _load_fit("toy")
    row = next(r for r in code_points(N, T, p, fit)
               if (r["d"], r["data_block"], r["factory_protocol"]) == (d, "compact", "15-to-1"))
    assert row["cost_qubits"] == (27 + 11) * 2 * d * d
    cycles = T * 11 / (1 - p) ** 15 + 9
    assert row["code_cycles"] == pytest.approx(cycles)
    logical = 38 * cycles * logical_failure_rate(d, p, fit)
    assert row["failure_bound"] == pytest.approx(logical + T * 35 * p ** 3)
    assert row["reliability"] >= 1 - row["failure_bound"]


def test_error_exposure_matches_the_runtime():
    """0.2.0 charged errors for d rounds per T gate but reported 12 d of runtime."""
    r = qregime.estimate_ftqc(N, T, 1e-3, noise_model="toy")
    tiles = r["physicalQubits"] / r["physicalQubitsPerLogicalQubit"]
    assert r["tile_cycles"] == pytest.approx(
        tiles * r["total_qec_rounds"] / r["codeDistance"], rel=1e-6)


def test_more_factories_shorten_the_exposure():
    fit = _load_fit("toy")
    def cycles(k):
        return min(r["code_cycles"] for r in code_points(N, T, 1e-3, fit, num_factories=k))
    assert cycles(1) > cycles(4) > cycles(12)


def test_flagship_costs():
    best = qregime.best_within_budget(N, T, 1e-3, 17_100, noise_model="toy")
    assert best["code_distance"] == 15 and best["reliability"] > 0.9
    # the distance that 0.2.0 recommended with a reliability of 0.78
    old = max(r["reliability"] for r in code_points(N, T, 1e-3, _load_fit("toy")) if r["d"] == 11)
    assert old < 0.01


def test_error_rate_conventions():
    # DEPOLARIZE2(p): 15 Paulis with p/15 each; average infidelity 4/5 of process
    assert stim_error_rate(8e-4) == pytest.approx(1e-3)
    assert stim_error_rate(1e-3, "process") == 1e-3
    with pytest.raises(ValueError):
        stim_error_rate(1e-3, "fidelity")
    profiles = qregime.HARDWARE_PROFILES
    assert profiles["trapped_ion_ionq_forte"].p_depolarizing == pytest.approx(4.6e-3)
    assert profiles["trapped_ion_quantinuum_h2"].p_depolarizing == pytest.approx(1.25e-3)


def test_distribution_quality_is_the_depolarizing_fidelity():
    rng = np.random.default_rng(0)
    ideal = rng.dirichlet(np.full(16, 0.3))
    for f in (0.0, 0.3, 1.0):
        assert distribution_quality(f * ideal + (1 - f) / 16, ideal) == pytest.approx(f)
    with pytest.raises(ValueError):
        distribution_quality(ideal, np.full(16, 1 / 16))


def test_noise_inside_the_support_is_not_success(tmp_path):
    """One idle |0> qubit halves the support; the rest is scrambled by 1,200
    two-qubit gates. 0.2.0 scored this 0.994 and chose error mitigation."""
    rng = np.random.default_rng(3)
    gates = [f"ry({rng.uniform(0.3, 1.2):.4f}) q[{q}];" for q in range(4)]
    for _ in range(300):
        gates += [f"cx q[{q}],q[{(q + 1) % 4}];" for q in range(4)]
        gates += [f"ry({rng.uniform(-0.5, 0.5):.4f}) q[{q}];" for q in range(4)]
    path = tmp_path / "scrambled.qasm"
    path.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[5];\n' + "\n".join(gates))
    r = calibration.success_fraction(str(path), "ibm_torino")
    assert r["metric"] == "output_distribution"
    assert r["output_support_probability"] > 0.9
    assert r["success_fraction"] < 0.2


@pytest.mark.parametrize("asymptote", [0.0, 0.25])
def test_zne_shots_reach_the_precision(asymptote):
    f, target, scales = 0.6, 0.02, (1, 2, 3)
    cost = zne_sampling_cost(f, target, scale_factors=scales, asymptote=asymptote)
    shots = cost["shots_per_circuit"]
    rng = np.random.default_rng(1)
    x = np.array(scales, float)
    y = rng.binomial(shots, asymptote + (1 - asymptote) * f ** x, size=(20000, 3)) / shots
    # Gauss-Newton fit of a + b exp(-k x), starting at the true values
    b, k = np.full(20000, 1 - asymptote), np.full(20000, -math.log(f))
    for _ in range(20):
        e = np.exp(-np.outer(k, x))
        jac = np.stack([e, -b[:, None] * x * e], axis=2)
        step = np.linalg.solve(jac.transpose(0, 2, 1) @ jac,
                               jac.transpose(0, 2, 1) @ (y - asymptote - b[:, None] * e)[..., None])
        b, k = b + step[:, 0, 0], k + step[:, 1, 0]
    assert b.std() == pytest.approx(target, rel=0.05)
