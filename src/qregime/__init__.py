"""qregime -- QEM, QEC or FTQC? A validated decision layer for quantum circuits.

Give it an OpenQASM 2 circuit and a hardware profile; it tells you which
circuit-reduction techniques are worth trying, what full fault tolerance
would cost, the best reliability reachable under a hard qubit budget, and
whether error mitigation, partial error correction or full fault tolerance
is the cheapest regime that meets your reliability target -- or, if none
does, how large the gap is.

See https://github.com/MaldoAlberto/qregime for the tutorial and the
accompanying paper.
"""
from .api import (
    HARDWARE_PROFILES,
    MAX_QUBITS_FOR_SIMULATION,
    NOISE_MODELS,
    PUBLISHED_MEMORIES,
    HardwareProfile,
    analyze,
    best_within_budget,
    MeasuredMemory,
    decide_regime,
    estimate_ftqc,
    estimate_ftqc_band,
    estimate_zne_cost,
    profile,
    published_memory,
    recommend,
)
from .qasm_export import safe_qasm2_dumps, to_plain_decimal_qasm

__version__ = "0.4.0"

__all__ = [
    "profile", "recommend", "estimate_ftqc", "estimate_ftqc_band", "estimate_zne_cost",
    "best_within_budget",
    "decide_regime", "analyze", "HARDWARE_PROFILES", "HardwareProfile", "MeasuredMemory",
    "MAX_QUBITS_FOR_SIMULATION", "NOISE_MODELS", "PUBLISHED_MEMORIES", "published_memory",
    "safe_qasm2_dumps", "to_plain_decimal_qasm",
    "__version__",
]
