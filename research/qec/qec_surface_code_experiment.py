"""
Actual QEC (not resource estimation): simulation of a rotated surface code
with a real circuit (Stim) and a real decoder (PyMatching, Minimum Weight
Perfect Matching on the detection graph), measuring the actual LOGICAL error
rate by Monte Carlo while sweeping code distance (d) and physical error rate
(p).

Why this closes a declared gap of the project: until now, everything related
to "FTQC" went through Azure QRE as a resource estimator (physical qubits,
runtime) starting from an assumed physical error model -- a real
error-correcting code was never generated or decoded. Here the syndrome
circuit IS built (Stim), realistic circuit noise is injected (depolarizing +
faulty measurement), and it is decoded with a real algorithm (MWPM through
PyMatching) to measure the logical error rate experimentally -- not assumed
from a table, but observed in simulation.

Declared limitation: this is a classical simulation of a stabilizer code (Stim
is a Clifford circuit simulator, EXACT for this type of circuit, not an
approximation) -- it is not running on real hardware, and the noise model is
uniform depolarizing, not the specific noise profile of a real backend (unlike
pipeline_v2.py, which does use real FakeTorino error rates for the QEM part).
Combining both (real backend noise + real decoder) is left as a future
extension; it is not done here.
"""

import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import stim
import pymatching


def build_surface_code_circuit(distance: int, rounds: int, p_physical: float):
    """
    Rotated surface code (Z memory), using Stim's task generator
    (stim.Circuit.generated), which builds the REAL syndrome circuit (CX/CZ/H
    gates of a stabilizer round + measurements), not an analytic approximation.
    """
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p_physical,
        before_round_data_depolarization=p_physical,
        before_measure_flip_probability=p_physical,
        after_reset_flip_probability=p_physical,
    )
    return circuit


def logical_error_rate(distance: int, rounds: int, p_physical: float,
                        num_shots: int = 20000, seed: int = 0):
    """
    Actual Monte Carlo: samples `num_shots` runs of the noisy syndrome circuit,
    decodes each one with PyMatching (MWPM on the detection graph Stim derives
    automatically from the circuit), and counts how often the decoder is wrong
    about the real logical value -- that fraction IS the measured logical error
    rate.
    """
    circuit = build_surface_code_circuit(distance, rounds, p_physical)

    # the detection graph (which detector combinations correspond to which
    # error, and its weight) is derived EXACTLY from the circuit -- it is not
    # approximated by hand
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)

    sampler = circuit.compile_detector_sampler(seed=seed)
    detection_events, observable_flips = sampler.sample(num_shots, separate_observables=True)

    predictions = matcher.decode_batch(detection_events)
    actual = observable_flips.reshape(-1) if observable_flips.ndim > 1 else observable_flips
    predicted = predictions.reshape(-1) if predictions.ndim > 1 else predictions

    num_errors = int(np.sum(predicted != actual))
    p_logical = num_errors / num_shots

    # binomial standard error, to know whether the difference between points is
    # real or statistical noise of the Monte Carlo itself
    se = np.sqrt(p_logical * (1 - p_logical) / num_shots) if 0 < p_logical < 1 else 1.0 / num_shots

    return {
        "distance": distance, "rounds": rounds, "p_physical": p_physical,
        "num_shots": num_shots, "num_logical_errors": num_errors,
        "p_logical": p_logical, "p_logical_stderr": se,
    }


def run_threshold_sweep():
    """
    Actual sweep: for each code distance, the logical error rate must FALL as d
    increases when p_physical is below the code threshold, and RISE (or stay flat)
    above the threshold -- this is the classic experimental signature of a working
    error-correcting code, and it is what is measured here, not assumed.
    """
    distances = [3, 5, 7]
    p_values = [0.001, 0.003, 0.005, 0.008, 0.01, 0.02, 0.05, 0.08, 0.10]
    results = []

    print(f"{'d':>3s} {'p_physical':>10s} {'p_logical':>12s} {'stderr':>10s} {'errores/shots':>16s}")
    for d in distances:
        rounds = d  # standard convention: rounds = distance for a memory
        for p in p_values:
            r = logical_error_rate(d, rounds, p, num_shots=20000, seed=hash((d, p)) % (2**31))
            results.append(r)
            print(f"{d:3d} {p:10.4f} {r['p_logical']:12.5f} {r['p_logical_stderr']:10.5f} "
                  f"{r['num_logical_errors']:6d}/{r['num_shots']:6d}")

    with open("qec_surface_code_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # honest detection of the crossing (approximate threshold): the p at which d=7
    # stops having a LOWER p_logical than d=3 (if it never crosses in the swept
    # range, this is declared explicitly instead of inventing a number)
    by_p = {}
    for r in results:
        by_p.setdefault(r["p_physical"], {})[r["distance"]] = r["p_logical"]

    crossover_found = None
    for p in sorted(by_p.keys()):
        row = by_p[p]
        if 3 in row and 7 in row and row[7] >= row[3]:
            crossover_found = p
            break

    print(f"\n{len(results)} points simulated and saved in qec_surface_code_results.json")
    if crossover_found is not None:
        print(f"Approximate observed threshold: above p~{crossover_found:.3f}, "
              f"increasing the distance (d=7) no longer reduces the logical error relative to d=3.")
    else:
        print("In the swept range of p (0.001-0.10), increasing the distance ALWAYS reduced "
              "the logical error -- the real threshold of the code is outside this range or "
              "there was not enough statistical resolution to see it with 20000 shots.")

    return results, crossover_found


if __name__ == "__main__":
    run_threshold_sweep()
