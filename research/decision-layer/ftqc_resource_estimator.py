"""
FTQC resource estimator based on PUBLISHED, citable formulas -- not on
illustrative proxies as in ftqc_advisor.py.

Main source: Litinski, "Magic State Distillation: Not as Costly as You Think",
Quantum 3, 205 (2019). https://arxiv.org/abs/1905.06903

Formulas used from that source:
  - Surface-code logical error rate:
        p_L(p_phys, d) = 0.1 * (100 * p_phys) ** ((d+1)/2)
    (Equation quoted directly in the paper, valid for p_phys below the
    physical threshold ~1%.)
  - Space-time cost of a full-distance logical CNOT: 3 * d^3 qubit-cycles
    (used as a comparison reference in the paper itself).
  - Cost of distilling one magic state through a single-level (15-to-1)
    protocol: 20,000-50,000 qubit-cycles, reaching p_out ~ 1e-9 to 1e-10, for
    p_phys = 1e-4 (values reported explicitly in the paper). We use 30,000
    qubit-cycles as the midpoint of that reported range.

What IS a simplification of ours (declared, not hidden):
  - We assume distillation runs in parallel with the main computation for
    roughly the same number of cycles as the circuit depth, to convert the
    space-time cost (qubit-cycles) into a number of physical qubits dedicated
    to distillation. This is a real resource-engineering simplification -- a
    production estimator (e.g. the "Azure Quantum Resource Estimator") models
    the parallelism of magic-state factories in more detail.
"""

from dataclasses import dataclass


LITINSKI_2019_REF = (
    "Litinski, 'Magic State Distillation: Not as Costly as You Think', "
    "Quantum 3, 205 (2019). arXiv:1905.06903"
)

QUBITCYCLES_PER_MAGIC_STATE_15TO1 = 30_000  # midpoint of the reported 20k-50k range, p_phys=1e-4


def logical_error_rate(p_phys: float, d: int) -> float:
    """p_L(p_phys, d) = 0.1 * (100 * p_phys) ** ((d+1)/2)  -- Litinski (2019)."""
    return 0.1 * (100 * p_phys) ** ((d + 1) / 2)


def min_code_distance(p_phys: float, num_logical_qubits: int, num_qec_rounds: int,
                       target_total_logical_error: float = 0.01, max_distance: int = 51) -> int:
    """
    Smallest (odd) code distance such that the probability of at least one
    logical error in the WHOLE computation (num_logical_qubits * num_qec_rounds
    space-time "slots") stays below target_total_logical_error.
    """
    for d in range(3, max_distance + 1, 2):
        total_error = num_logical_qubits * num_qec_rounds * logical_error_rate(p_phys, d)
        if total_error <= target_total_logical_error:
            return d
    return max_distance  # the threshold was not reached even at the largest distance tried


@dataclass
class FTQCResourceReport:
    num_logical_qubits: int
    tcount: int
    total_depth: int
    p_phys: float
    target_total_logical_error: float
    code_distance: int
    data_qubits: int
    distillation_qubitcycles: float
    distillation_qubits_estimate: int
    total_physical_qubits: int
    achieved_logical_error_per_slot: float
    achieved_total_logical_error: float
    active_fraction: float = 1.0
    idle_code_distance: int = None
    data_qubits_active: int = None
    data_qubits_idle: int = None


def estimate_ftqc_resources(num_logical_qubits: int, tcount: int, total_depth: int,
                             p_phys: float = 1e-4,
                             target_total_logical_error: float = 0.01,
                             active_fraction: float = 1.0) -> FTQCResourceReport:
    """
    active_fraction: fraction of the logical qubits that are ACTIVE (taking part
    in a fault-tolerant gate) at a given moment, vs. INACTIVE (they only need to
    keep their state in memory, without running gates). This distinction is the
    central idea behind the "yoked surface codes" of Gidney et al. and Litinski's
    variable code distance -- inactive qubits are protected at a SMALLER distance
    because they do not need to survive the error propagation of a fault-tolerant
    gate, only storage decoherence.

    With active_fraction=1.0 (default), the behavior is identical to the original
    estimator (all qubits always at full distance) -- validation against Gidney
    (2025) showed that this overestimates the data-qubit count by a factor of
    ~3.4x for RSA-2048, because most of that algorithm's 1,409 logical qubits are
    inactive (in memory) at any given instant, not all computing at once.

    HONESTY NOTE: we do not reproduce Gidney's exact "yoked surface codes" formula
    (it would require replicating his specific architecture in detail) -- this is
    a structural approximation: inactive qubits are protected at a distance equal
    to half the active distance (rounded to the nearest odd number, minimum 3),
    which is a reasonable simplification but not an exact reproduction of any
    specific paper.
    """
    d_active = min_code_distance(p_phys, num_logical_qubits, total_depth, target_total_logical_error)

    if active_fraction >= 1.0:
        data_qubits = num_logical_qubits * (2 * d_active - 1) ** 2
        d_idle = None
        active_qubits = num_logical_qubits
        idle_qubits = 0
        data_qubits_active = data_qubits
        data_qubits_idle = 0
    else:
        d_idle = max(3, d_active // 2 if (d_active // 2) % 2 == 1 else d_active // 2 - 1)
        active_qubits = max(1, round(num_logical_qubits * active_fraction))
        idle_qubits = num_logical_qubits - active_qubits
        data_qubits_active = active_qubits * (2 * d_active - 1) ** 2
        data_qubits_idle = idle_qubits * (2 * d_idle - 1) ** 2
        data_qubits = data_qubits_active + data_qubits_idle

    distillation_qubitcycles = tcount * QUBITCYCLES_PER_MAGIC_STATE_15TO1
    distillation_qubits_estimate = int(distillation_qubitcycles / max(total_depth, 1))

    total_physical_qubits = data_qubits + distillation_qubits_estimate

    p_l_slot = logical_error_rate(p_phys, d_active)
    achieved_total_error = num_logical_qubits * total_depth * p_l_slot

    return FTQCResourceReport(
        num_logical_qubits=num_logical_qubits,
        tcount=tcount,
        total_depth=total_depth,
        p_phys=p_phys,
        target_total_logical_error=target_total_logical_error,
        code_distance=d_active,
        data_qubits=data_qubits,
        distillation_qubitcycles=distillation_qubitcycles,
        distillation_qubits_estimate=distillation_qubits_estimate,
        total_physical_qubits=total_physical_qubits,
        achieved_logical_error_per_slot=p_l_slot,
        achieved_total_logical_error=achieved_total_error,
        active_fraction=active_fraction,
        idle_code_distance=d_idle,
        data_qubits_active=data_qubits_active,
        data_qubits_idle=data_qubits_idle,
    )


def print_ftqc_report(report: FTQCResourceReport):
    print(f"FTQC resource estimate  (formulas: {LITINSKI_2019_REF})\n")
    print(f"  Inputs:")
    print(f"    logical qubits       : {report.num_logical_qubits}")
    print(f"    T-count                  : {report.tcount}")
    print(f"    depth (≈ QEC rounds): {report.total_depth}")
    print(f"    physical error rate p     : {report.p_phys:.1e}")
    print(f"    target total logical error: {report.target_total_logical_error:.1e}")
    print()
    print(f"  Result:")
    print(f"    chosen code distance (d): {report.code_distance}")
    if report.active_fraction < 1.0:
        active_n = round(report.num_logical_qubits * report.active_fraction)
        idle_n = report.num_logical_qubits - active_n
        print(f"    active qubits (full distance d={report.code_distance}): "
              f"{active_n} -> {report.data_qubits_active:,} physical qubits")
        print(f"    idle qubits (reduced distance d={report.idle_code_distance}): "
              f"{idle_n} -> {report.data_qubits_idle:,} physical qubits")
    print(f"    physical data qubits (total): {report.data_qubits:,}")
    print(f"    distillation cost        : {report.distillation_qubitcycles:,.0f} qubit-cycles "
          f"[= {report.tcount} T-gates × {QUBITCYCLES_PER_MAGIC_STATE_15TO1:,} qubit-cycles/T]")
    print(f"    physical distillation qubits (estimated): {report.distillation_qubits_estimate:,}")
    print(f"    ESTIMATED TOTAL physical qubits: {report.total_physical_qubits:,}")
    print()
    print(f"    achieved logical error (per qubit-round): {report.achieved_logical_error_per_slot:.2e}")
    print(f"    achieved total logical error: {report.achieved_total_logical_error:.2e} "
          f"(target: {report.target_total_logical_error:.1e})")

    if report.distillation_qubits_estimate > 3 * report.data_qubits:
        print()
        print("  WARNING: distillation dominates the total count, which contradicts the")
        print("  central finding of Litinski's own paper (that distillation is usually")
        print("  ~2% of the cost, not the main driver). This is a sign that our")
        print("  simplification -- spreading the distillation cost over only `total_depth`")
        print("  cycles -- is too aggressive when the T-count is high relative to the")
        print("  depth (many T gates that must 'fit' in few cycles require extreme")
        print("  parallelism of distillation factories). A real estimator would let")
        print("  distillation take more cycles than total_depth (extending the total")
        print("  runtime instead of forcing more qubits in parallel) -- that time/space")
        print("  trade-off is precisely what Litinski optimizes and what we do NOT model here.")


if __name__ == "__main__":
    # example: the 18-qubit adder reduced with ZX (T-count=64, depth=232)
    report = estimate_ftqc_resources(
        num_logical_qubits=18, tcount=64, total_depth=232,
        p_phys=1e-4, target_total_logical_error=0.01,
    )
    print_ftqc_report(report)
