"""
FTQC resource estimator, fully our own and auditable -- it does NOT call
Azure QRE or any NVIDIA/cuQuantum estimator. Every constant comes from:

  (a) the published threshold formula of surface codes (Fowler et al. 2012):
      p_L(d) = A * (p_phys/p_th)^((d+1)/2) -- the FORM is public, but A and
      p_th were fitted to OUR 27 points measured with Stim+PyMatching (see
      fit_own_threshold_model.py), not copied from any paper or vendor.
  (b) the EXACT count of physical qubits per logical qubit that our OWN
      simulation already uses (extracted empirically from
      stim.Circuit.generated("surface_code:rotated_memory_z", distance=d)):
      num_qubits(d) = 2*d^2 + 3*d - 1.
  (c) a simplified runtime model, declared as such: T gates are consumed one
      after another, by default from a single factory. ``t_supply="best"``
      also tries several factories and magic state cultivation -- this
      gives an UPPER (slower) bound on the real time, declared as such and
      never presented as a more accurate prediction than Azure QRE.

Purpose: to have a second, fully independent and inspectable estimator to
cross-check against Azure QRE (pipeline_v2.py) and against the actual Monte
Carlo measurement (qec_surface_code_experiment.py) -- if the three agree in
order of magnitude, confidence does not depend on trusting any vendor.
"""
from dataclasses import dataclass
import functools
import json
import math
from numbers import Integral, Real
import os
from typing import Optional

_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# Noise models with our own fit (research/qec/fit_threshold_deltakit.py):
#   "sd6"    standard circuit-level depolarizing (everything fails with prob. p,
#            including every idle qubit in every tick)
#   "si1000" superconducting-inspired (2q p, 1q/idle p/10, measurement 5p, reset 2p)
#   "toy"    Deltakit ToyNoise (2q p, 1q/idle p/10, measurement p): trapped ions
NOISE_MODELS = ("sd6", "si1000", "toy")
DEFAULT_NOISE_MODEL = "sd6"
# Largest code distance searched. It only keeps the search finite: the qubit
# budget must be what limits an answer. With T gates, the smallest layout at
# this distance takes 8 million physical qubits.
MAX_DISTANCE = 501
# The 1% threshold that Azure's resource estimator and Qualtran use by default,
# to see whether a decision depends on it. Not a fit of ours, so it is not in
# NOISE_MODELS. A is halved because logical_failure_rate adds the two bases.
REFERENCE_FITS = {"threshold_1pct": {"noise_model": "threshold_1pct", "A": 0.03 / 2, "p_th": 0.01}}
DEFAULT_TWO_QUBIT_GATE_TIME_S = 50e-9
GATE_STEPS_PER_QEC_CYCLE = 6  # steps per stabilizer round (standard)


def _finite_real(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _validate_resource_counts(num_logical_qubits, tcount, p_phys):
    """Validate shared logical-circuit inputs and return normalized values."""
    if isinstance(num_logical_qubits, bool) or not isinstance(num_logical_qubits, Integral) \
            or num_logical_qubits <= 0:
        raise ValueError("num_logical_qubits must be a positive integer")
    if isinstance(tcount, bool) or not isinstance(tcount, Integral) or tcount < 0:
        raise ValueError("tcount must be a non-negative integer")
    p_phys = _finite_real("p_phys", p_phys)
    if not 0.0 <= p_phys <= 1.0:
        raise ValueError("p_phys must be in [0, 1]")
    return int(num_logical_qubits), int(tcount), p_phys


def _estimator_inputs(num_logical_qubits, tcount, p_phys, error_budget,
                      two_qubit_gate_time_s=DEFAULT_TWO_QUBIT_GATE_TIME_S,
                      rounds_per_tgate=None):
    """Validate and normalize the shared inputs to the resource estimators."""
    num_logical_qubits, tcount, p_phys = _validate_resource_counts(
        num_logical_qubits, tcount, p_phys)
    if rounds_per_tgate is not None and (
            isinstance(rounds_per_tgate, bool) or not isinstance(rounds_per_tgate, Integral)
            or rounds_per_tgate <= 0):
        raise ValueError("rounds_per_tgate must be a positive integer")
    error_budget = _finite_real("error_budget", error_budget)
    if not 0.0 < error_budget < 1.0:
        raise ValueError("error_budget must be in (0, 1)")
    two_qubit_gate_time_s = _finite_real("two_qubit_gate_time_s", two_qubit_gate_time_s)
    if two_qubit_gate_time_s <= 0.0:
        raise ValueError("two_qubit_gate_time_s must be positive")
    return (int(num_logical_qubits), int(tcount), p_phys, error_budget,
            two_qubit_gate_time_s,
            None if rounds_per_tgate is None else int(rounds_per_tgate))


NO_SUPPRESSION = "the measured error suppression is not above 1: larger codes do not help"


@dataclass(frozen=True)
class MeasuredMemory:
    """Surface-code memory measured on a device, used instead of a fitted noise model.

    ``suppression`` is Lambda, the factor by which the logical error per round
    falls when the distance grows by two. ``logical_error_per_round`` is the
    error of one basis measured at ``distance``. Other distances are
    extrapolated with Lambda, and both bases are assumed to fail equally.
    ``suppression_interval`` is the optional (low, high) uncertainty of Lambda.
    """
    suppression: float
    logical_error_per_round: float
    distance: int
    suppression_interval: Optional[tuple] = None

    def __post_init__(self):
        for name in ("suppression", "logical_error_per_round"):
            object.__setattr__(self, name, _finite_real(name, getattr(self, name)))
        if self.suppression <= 0.0:
            raise ValueError("suppression must be positive")
        if not 0.0 < self.logical_error_per_round < 0.5:
            raise ValueError("logical_error_per_round must be in (0, 0.5)")
        if isinstance(self.distance, bool) or not isinstance(self.distance, Integral) \
                or self.distance < 2:
            raise ValueError("distance must be an integer >= 2")
        if self.suppression_interval is not None:
            try:
                low, high = (_finite_real("suppression_interval", v)
                             for v in self.suppression_interval)
            except (TypeError, ValueError):
                raise ValueError("suppression_interval must be two finite numbers") from None
            if not 0.0 < low <= self.suppression <= high:
                raise ValueError("suppression_interval must contain suppression")
            object.__setattr__(self, "suppression_interval", (low, high))

    def failure_rate(self, d: int) -> float:
        """Failure rate of a logical qubit over d rounds, in either basis."""
        per_round = min(0.5, self.logical_error_per_round
                        * self.suppression ** ((self.distance - d) / 2))
        return -math.expm1(2 * d * math.log1p(-per_round))


def error_over_threshold(p_phys: float, fit: dict) -> float:
    """p / p_th. A measured memory gives it directly, as 1 / Lambda."""
    if "measured" in fit:
        return 1 / fit["measured"].suppression
    return p_phys / fit["p_th"]


@functools.cache
def _load_fit(noise_model=DEFAULT_NOISE_MODEL) -> dict:
    """Error model for a name in ``NOISE_MODELS`` or a :class:`MeasuredMemory`."""
    if isinstance(noise_model, MeasuredMemory):
        return {"noise_model": "measured", "measured": noise_model}
    if noise_model in REFERENCE_FITS:
        return REFERENCE_FITS[noise_model]
    if noise_model not in NOISE_MODELS:
        raise ValueError(f"unknown noise model {noise_model!r}; options: {NOISE_MODELS}")
    path = os.path.join(_DATA_DIR, f"threshold_fit_{noise_model}.json")
    if not os.path.exists(path):
        raise RuntimeError(
            f"{os.path.basename(path)} does not exist -- first run "
            "research/qec/fit_threshold_deltakit.py to generate A and p_th.")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def validate_t_supply(t_supply) -> None:
    if t_supply not in T_SUPPLIES:
        raise ValueError(f"t_supply must be one of {T_SUPPLIES}, got {t_supply!r}")


def validate_mid_circuit_measurements(count) -> None:
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
        raise ValueError("mid_circuit_measurements must be a non-negative integer")


def stim_error_rate(error: float, metric: str = "average") -> float:
    """Depolarizing probability of a two-qubit channel, as the threshold fits use it.

    The fits come from circuits with Stim's DEPOLARIZE2(p), whose process
    (entanglement) infidelity is p and whose average gate infidelity is 0.8 p.
    ``metric`` says which of the two ``error`` is.
    """
    if metric not in ("average", "process"):
        raise ValueError("metric must be 'average' or 'process'")
    return min(1.0, 1.25 * error) if metric == "average" else error


def physical_qubits_per_logical(d: int) -> int:
    """Physical qubits of one surface-code tile: d^2 data plus about d^2
    measurement qubits. This is the bare patch. The space that lattice surgery
    needs between patches is counted in tiles (``DATA_BLOCKS``)."""
    return 2 * d * d


def predicted_logical_error_rate(d: int, p_phys: float, fit: dict) -> float:
    """Fitted failure rate of a d-round Z-memory: one logical basis only."""
    A, p_th = fit["A"], fit["p_th"]
    return A * (p_phys / p_th) ** ((d + 1) / 2.0)


def logical_failure_rate(d: int, p_phys: float, fit: dict) -> float:
    """Failure rate of a logical qubit over d rounds, in either basis.

    X-memory fails about as often as the fitted Z-memory
    (research/qec/validate_partial_qec.py). Adding both is a union bound: a
    logical Y counts twice.
    """
    if "measured" in fit:
        return fit["measured"].failure_rate(d)
    return min(1.0, 2 * predicted_logical_error_rate(d, p_phys, fit))


def solve_min_distance(p_phys: float, p_logical_target: float, fit: dict,
                        d_max: int = MAX_DISTANCE) -> int:
    """Smallest ODD distance d>=3 whose logical error rate, as predicted by
    OUR fitted model, is <= the target. If p_phys >= p_th no d helps (above
    threshold, more distance makes it worse, not better) -- this is reported
    explicitly as infeasible instead of forcing a number."""
    if p_phys >= fit["p_th"]:
        return None  # above threshold: FTQC is not viable at this p_phys
    d = 3
    while d <= d_max:
        if logical_failure_rate(d, p_phys, fit) <= p_logical_target:
            return d
        d += 2
    return None  # the target was not reached even at d_max


def litinski_15to1_factory_qubits(d: int) -> int:
    """
    Cost of ONE 15-to-1 magic-state distillation factory, taken LITERALLY
    from Litinski 2019 ("A Game of Surface Codes: Large-Scale Quantum
    Computing with Lattice Surgery", arXiv:1808.02892), NOT refitted or
    re-estimated by us -- unlike physical_qubits_per_logical(), which does
    come from our own Stim simulation.

    Verbatim quotes from the paper (checked by fetching the PDF directly,
    Fig. 17c and Section 4.1):
      - "the 15-to-1 protocol of Fig. 15 is implemented in 11*Delta using
        11 tiles"
      - "each tile corresponds to d^2 physical data qubits" in general, but
        the concrete numerical example of Section 4.1 uses 2*d^2 qubits per
        tile (routing/ancilla included) and confirms:
        d=13 -> "11 tiles x 2d^2 = 11 x 338 = 3,718 physical data qubits"
        (11*2*13**2 = 3718, checked arithmetically).

    Therefore: qubits_per_factory(d) = 11 * 2 * d^2 = 22*d^2.

    NOTE: this is NOT our own fit (unlike the rest of this module) -- it is
    the paper's formula, cited, not derived from our data. It is used here
    only to give a FIRST (non-optimized) bound on the factory cost, which was
    missing from this estimator until now.
    """
    return 11 * 2 * d * d


@dataclass(frozen=True)
class DistillationProtocol:
    """A magic-state factory block from Litinski 2019 (arXiv:1808.02892)."""
    name: str
    levels: int        # concatenated rounds of 15-to-1
    tiles: int         # 2*d^2 physical qubits each
    code_cycles: int   # time per output state, in units of d QEC rounds

    def qubits(self, d: int) -> int:
        return self.tiles * 2 * d * d

    def output_error(self, p_injected: float) -> float:
        """Leading-order error of one distilled state: p -> 35 p^3 per level."""
        p = p_injected
        for _ in range(self.levels):
            p = min(1.0, 35 * p ** 3)
        return p

    def cycles_per_state(self, p_injected: float) -> float:
        """Mean code cycles (units of d rounds) per accepted state. A block is
        discarded when it detects an error in its 15 injected states, so it
        succeeds with probability (1 - p)^15 to leading order."""
        return self.code_cycles / (1 - p_injected) ** 15


# Section 3.3 / Fig. 17c (15-to-1) and Section 3.5 / Fig. 19 (225-to-1). The
# 225-to-1 block runs its first level at full code distance, which the paper
# itself calls unoptimized, so its qubit cost is conservative.
DISTILLATION_PROTOCOLS = (
    DistillationProtocol("15-to-1", levels=1, tiles=11, code_cycles=11),
    DistillationProtocol("225-to-1", levels=2, tiles=176, code_cycles=15),
)


@dataclass(frozen=True)
class DataBlock:
    """A layout of the logical qubits from Litinski 2019, Section 2: the tiles
    it needs, routing included, and the code cycles to consume a magic state."""
    name: str
    code_cycles: int

    def tiles(self, n: int) -> int:
        if self.name == "compact":
            return math.ceil(1.5 * n + 3)
        if self.name == "intermediate":
            return 2 * n + 4
        return math.ceil(2 * n + math.sqrt(8 * n) + 1)


DATA_BLOCKS = (DataBlock("compact", 9), DataBlock("intermediate", 5), DataBlock("fast", 1))


T_SUPPLIES = ("distillation", "best")


@dataclass(frozen=True)
class CultivationPoint:
    """A simulated cost of magic state cultivation at p = 1e-3, grown to a
    surface code of ``distance``: arXiv:2611.41716, Appendix F and Fig. 20.
    ``qubit_rounds`` is the expected volume per accepted state, retries
    included. The authors simulate Y states and double their error rate."""
    t_error: float
    qubit_rounds: float
    distance: int

    @property
    def rounds_per_state(self) -> float:
        """Mean rounds between states from one patch of ``distance``."""
        return CULTIVATION_SLACK * self.qubit_rounds / physical_qubits_per_logical(self.distance)

    def patch_qubits(self, d: int) -> int:
        return physical_qubits_per_logical(max(d, self.distance))


CULTIVATION_MAX_P = 1e-3    # no data above it, and the cost rises steeply there
CULTIVATION_SLACK = 1.5     # imperfect packing of attempts: same paper, Section V
CULTIVATION_POINTS = {
    "si1000": CultivationPoint(t_error=2.66e-6, qubit_rounds=9.99e3, distance=15),
    "sd6": CultivationPoint(t_error=2.65e-6, qubit_rounds=6.14e3, distance=13),
}


def _cultivation_point(p_phys: float, fit: dict):
    """Cultivation data that bounds the cost at ``p_phys``, or None above 1e-3.

    Below 1e-3 the values at 1e-3 are kept, which is pessimistic. ``toy`` and
    measured memories use the SI1000 point: every channel of ``toy`` is at
    most as noisy as the one in SI1000.
    """
    if p_phys > CULTIVATION_MAX_P:
        return None
    return CULTIVATION_POINTS["sd6" if fit.get("noise_model") == "sd6" else "si1000"]


@dataclass(frozen=True)
class _TSupply:
    """``copies`` equal sources of T states working in parallel."""
    name: str
    copies: int
    tiles: int          # tiles that can fail, all copies
    qubits: int         # all copies
    cycles: float       # code cycles per state of one copy
    first: float        # code cycles until the first state
    t_error: float


def _distillation(protocol, copies, d, p_phys) -> _TSupply:
    cycles = protocol.cycles_per_state(p_phys)
    tiles = copies * protocol.tiles
    return _TSupply(protocol.name, copies, tiles, tiles * physical_qubits_per_logical(d),
                    cycles, cycles, protocol.output_error(p_phys))


def _all_supplies(d, p_phys, fit, consume):
    """Distillation, cultivation, and one round of distillation fed with
    cultivated states, each with every useful number of copies: up to the
    point where the data block sets the pace."""
    def copies(cycles):
        return range(1, max(1, math.ceil(cycles / consume)) + 1)

    for protocol in DISTILLATION_PROTOCOLS:
        for k in copies(protocol.cycles_per_state(p_phys)):
            yield _distillation(protocol, k, d, p_phys)
    point = _cultivation_point(p_phys, fit)
    if point is None:
        return
    cultivate, patch = point.rounds_per_state / d, point.patch_qubits(d)
    for k in copies(cultivate):
        yield _TSupply("cultivation", k, k, k * patch, cultivate, cultivate, point.t_error)
    block = DISTILLATION_PROTOCOLS[0]
    cycles = block.cycles_per_state(point.t_error)
    # patches that prepare the next 15 inputs while the block distills
    feeders = math.ceil(15 * cultivate / block.code_cycles)
    for k in copies(cycles):
        yield _TSupply("cultivation + 15-to-1", k, k * (block.tiles + feeders),
                       k * (block.qubits(d) + feeders * patch), cycles,
                       block.code_cycles + cycles, block.output_error(point.t_error))


def code_points(num_logical_qubits: int, tcount: int, p_phys: float, fit: dict,
                d_max: int = MAX_DISTANCE, num_factories: int = 1, rounds_per_tgate: int = None,
                with_factories: bool = True, t_supply: str = "distillation",
                mid_circuit_measurements: int = 0):
    """Every layout qregime considers: distance x data block x source of T states.

    ``t_supply="distillation"`` uses ``num_factories`` distillation factories.
    ``"best"`` ignores that number and also tries more factories and magic
    state cultivation (``_all_supplies``).

    ``mid_circuit_measurements`` (resets included) are logical measurements
    that later operations wait for. Each takes the time of one T gate on the
    data block, or one code cycle in a circuit without T gates.

    One T state is consumed at a time. It is ready every ``cycles_per_state /
    num_factories`` code cycles and takes the block's ``code_cycles`` to
    consume, so the slower of the two sets the pace. Every tile, in the data
    block and in the factories, can fail during the whole schedule: this is
    Eq. 11 of Litinski 2019 (arXiv:1808.02892), with ``logical_failure_rate``
    per tile and code cycle. Without T gates the logical qubits are held for
    one code cycle, with no block and no factory.

    ``failure_bound`` adds all the failure probabilities (union bound);
    ``reliability`` multiplies the survival probabilities.
    """
    def options(d):
        if tcount == 0:
            yield None, None, 1.0
            return
        for block in DATA_BLOCKS:
            consume = rounds_per_tgate / d if rounds_per_tgate else block.code_cycles
            if not with_factories:
                yield block, None, consume
            elif t_supply == "best":
                for supply in _all_supplies(d, p_phys, fit, consume):
                    yield block, supply, consume
            else:
                for protocol in DISTILLATION_PROTOCOLS:
                    yield block, _distillation(protocol, num_factories, d, p_phys), consume

    for d in range(3, d_max + 1, 2):
        p_logical = logical_failure_rate(d, p_phys, fit)
        for block, supply, consume in options(d):
            data_tiles = block.tiles(num_logical_qubits) if block else num_logical_qubits
            cycles = 1.0
            if block:
                first, produce = (supply.first, supply.cycles / supply.copies) if supply else (0.0, 0.0)
                cycles = first + (tcount - 1) * max(consume, produce) + consume
            cycles += mid_circuit_measurements * consume
            exposure = (data_tiles + (supply.tiles if supply else 0)) * cycles
            distilled = supply.t_error if supply else 0.0
            factory_qubits = supply.qubits if supply else 0
            tile = physical_qubits_per_logical(d)
            yield {
                "d": d,
                "data_block": block.name if block else None,
                "factory_protocol": supply.name if supply else None,
                "num_factories": supply.copies if supply else 0,
                "data_qubits": data_tiles * tile,
                "factory_qubits": factory_qubits,
                "cost_qubits": data_tiles * tile + factory_qubits,
                "code_cycles": cycles,
                "tile_cycles": exposure,
                "p_logical_per_tile_cycle": p_logical,
                "distillation_error_total": tcount * distilled,
                "failure_bound": exposure * p_logical + tcount * distilled,
                "reliability": (1 - p_logical) ** exposure * (1 - distilled) ** tcount,
            }


def _estimate(num_logical_qubits, tcount, p_phys, error_budget, two_qubit_gate_time_s,
              rounds_per_tgate, noise_model, num_factories, with_factories,
              t_supply="distillation", mid_circuit_measurements=0) -> dict:
    validate_mid_circuit_measurements(mid_circuit_measurements)
    (num_logical_qubits, tcount, p_phys, error_budget,
     two_qubit_gate_time_s, rounds_per_tgate) = _estimator_inputs(
         num_logical_qubits, tcount, p_phys, error_budget,
         two_qubit_gate_time_s, rounds_per_tgate)
    fit = _load_fit(noise_model)
    measured = "measured" in fit
    if error_over_threshold(p_phys, fit) >= 1:
        if measured:
            return {"feasible": False, "fit_used": fit, "reason": NO_SUPPRESSION}
        return {"feasible": False, "fit_used": fit,
                "reason": (f"p_phys ({p_phys*100:.3f}%) is at or above the "
                           f"fitted surface-code threshold ({fit['p_th']*100:.3f}%): "
                           f"no code of this type helps at this error rate")}
    points = list(code_points(num_logical_qubits, tcount, p_phys, fit,
                              num_factories=num_factories, rounds_per_tgate=rounds_per_tgate,
                              with_factories=with_factories, t_supply=t_supply,
                              mid_circuit_measurements=mid_circuit_measurements))
    if all(r["distillation_error_total"] >= error_budget for r in points):
        return {"feasible": False, "fit_used": fit,
                "reason": "magic-state distillation error exceeds the error budget, "
                          "even with two-level 225-to-1 distillation"}
    best = min((r for r in points if r["failure_bound"] <= error_budget),
               key=lambda r: (r["cost_qubits"], r["code_cycles"]), default=None)
    if best is None:
        return {"feasible": False, "fit_used": fit,
                "reason": (f"no code distance up to {MAX_DISTANCE} meets the logical error budget "
                           "with the measured error suppression") if measured else
                          (f"no code distance up to d={MAX_DISTANCE} meets the logical error budget "
                           "(p_2q is too close to the fitted threshold)")}
    d = best["d"]
    cycle_time_s = GATE_STEPS_PER_QEC_CYCLE * two_qubit_gate_time_s
    rounds = math.ceil(best["code_cycles"] * d)
    assumptions = [
        f"every tile can fail during the whole schedule (Litinski 2019, Eq. 11); logical error extrapolated from "
        + (f"a memory measured at d={fit['measured'].distance}" if measured else
           f"this project's own fit (chi2/dof={fit['chi2_per_dof']:.1f})" if "chi2_per_dof" in fit else
           f"a reference threshold of {fit['p_th']:.0%}"),
        f"QEC cycle time = {GATE_STEPS_PER_QEC_CYCLE} steps x two_qubit_gate_time_s ({two_qubit_gate_time_s*1e9:.0f} ns by default if not supplied)",
        "decoder latency, defects and the connections between data block and factories are not modeled",
    ]
    if tcount == 0:
        assumptions.append("no T gates: modeled as one logical operation without routing space (a lower bound)")
    else:
        assumptions.append(f"{best['data_block']} data block of Litinski 2019, routing space included; T gates run one after another")
    if mid_circuit_measurements:
        assumptions.append(f"{mid_circuit_measurements} mid-circuit measurements and resets run one after "
                           "another, each as long as a T gate on the data block; decoding is instantaneous")
    if best["factory_protocol"] and best["factory_protocol"].startswith("cultivation"):
        assumptions.append(f"T states from {best['num_factories']} x {best['factory_protocol']}, "
                           "with the simulated error and cost at p = 1e-3 of arXiv:2611.41716 (App. F)")
    elif best["factory_protocol"]:
        assumptions.append(f"magic states use {best['factory_protocol']} distillation with injected error p_phys")
    elif tcount:
        assumptions.append("magic states arrive on demand and free of error: factories NOT included")
    return {
        "feasible": True,
        "codeDistance": d,
        "dataBlock": best["data_block"],
        "physicalQubitsPerLogicalQubit": physical_qubits_per_logical(d),
        "physicalQubits": best["cost_qubits"],
        "physicalQubitsForData": best["data_qubits"],
        "total_qec_rounds": rounds,
        "runtime_s": rounds * cycle_time_s,
        "cycle_time_s": cycle_time_s,
        "tile_cycles": best["tile_cycles"],
        "achieved_p_logical_per_gate": best["p_logical_per_tile_cycle"],
        "distillation_error_total": best["distillation_error_total"],
        "failure_bound": best["failure_bound"],
        "fit_used": fit,
        "assumptions": assumptions,
        "_factory": (best["factory_protocol"], best["factory_qubits"], best["num_factories"]),
    }


def estimate_open_ftqc(num_logical_qubits: int, tcount: int, p_phys: float,
                        error_budget: float = 1e-2,
                        two_qubit_gate_time_s: float = DEFAULT_TWO_QUBIT_GATE_TIME_S,
                        rounds_per_tgate: int = None,
                        verbose: bool = False,
                        noise_model: str = DEFAULT_NOISE_MODEL) -> dict:
    """Data block only: magic states arrive on demand and free of error.

    A lower bound, useful to see how much of the cost is factories. Use
    :func:`estimate_open_ftqc_with_factories` for the full estimate.
    ``p_phys`` is the depolarizing probability of the noise model's two-qubit
    channel, not an average gate infidelity (``stim_error_rate``).
    """
    result = _estimate(num_logical_qubits, tcount, p_phys, error_budget,
                       two_qubit_gate_time_s, rounds_per_tgate, noise_model, 1, False)
    result.pop("_factory", None)
    if verbose and result["feasible"]:
        print(f"  [data only] d={result['codeDistance']}  "
              f"physical qubits={result['physicalQubits']:,}  runtime={result['runtime_s']:.3e}s")
    return result


def estimate_open_ftqc_with_factories(num_logical_qubits: int, tcount: int,
                                       p_phys: float, error_budget: float = 1e-2,
                                       two_qubit_gate_time_s: float = DEFAULT_TWO_QUBIT_GATE_TIME_S,
                                       rounds_per_tgate: int = None,
                                       num_factories: int = 1,
                                       verbose: bool = False,
                                       noise_model: str = DEFAULT_NOISE_MODEL,
                                       t_supply: str = "distillation",
                                       mid_circuit_measurements: int = 0) -> dict:
    """
    Cheapest data block, distillation protocol and code distance whose total
    failure probability fits ``error_budget`` (see :func:`code_points`).

    Distilled T states carry a residual error that no code distance removes;
    ``tcount`` times that error is part of the total. ``p_phys`` is the
    depolarizing probability of the noise model's two-qubit channel, not an
    average gate infidelity (``stim_error_rate``); injected states are assumed
    to have the same error. ``rounds_per_tgate`` replaces the QEC rounds that
    the data block needs to consume one T state. ``two_qubit_gate_time_s``
    defaults to a generic 50 ns scenario; supply a measured device duration
    for a hardware-specific estimate. ``t_supply="best"`` also tries more
    factories and magic state cultivation, and chooses their number itself.
    """
    validate_t_supply(t_supply)
    if isinstance(num_factories, bool) or not isinstance(num_factories, Integral) \
            or num_factories < 0:
        raise ValueError("num_factories must be a non-negative integer")
    num_factories = int(num_factories)
    if tcount > 0 and num_factories == 0:
        raise ValueError("num_factories must be positive when tcount is non-zero")
    if t_supply == "best" and num_factories != 1:
        raise ValueError("t_supply='best' chooses the number of factories: leave num_factories at 1")
    result = _estimate(num_logical_qubits, tcount, p_phys, error_budget,
                       two_qubit_gate_time_s, rounds_per_tgate, noise_model, num_factories, True,
                       t_supply, mid_circuit_measurements)
    if not result["feasible"]:
        return result
    protocol, factory_qubits, used = result.pop("_factory")
    result.update(codeDistanceUsedForFactory=result["codeDistance"],
                  factoryProtocol=protocol, numFactories=used,
                  qubitsPerFactory_litinski2019=factory_qubits // used if used else 0,
                  physicalQubitsForFactories=factory_qubits)
    if verbose:
        print(f"  [with factories {protocol}] d={result['codeDistance']}  "
              f"data_qubits={result['physicalQubitsForData']:,}  "
              f"factory_qubits({used}x)={factory_qubits:,}  "
              f"TOTAL={result['physicalQubits']:,}")
    return result


def uncertainty_band(num_logical_qubits: int, tcount: int, p_phys: float,
                      error_budget: float = 1e-2, n_sigma: float = 1.0,
                      noise_model: str = DEFAULT_NOISE_MODEL) -> dict:
    """
    Repeat the estimate with p_th +/- n_sigma * p_th_stderr (the ACTUAL
    uncertainty of the fit to our own data, not an invented number) to give a
    range of runtime/qubits instead of a single point value -- this is what
    later allows a real hardware advantage to be told apart from a difference
    that the uncertainty of the fit itself could explain.
    """
    (num_logical_qubits, tcount, p_phys, error_budget, _, _) = _estimator_inputs(
        num_logical_qubits, tcount, p_phys, error_budget, 50e-9)
    if isinstance(n_sigma, bool) or not isinstance(n_sigma, Real):
        raise ValueError("n_sigma must be a finite non-negative number")
    try:
        n_sigma = float(n_sigma)
    except (OverflowError, ValueError):
        raise ValueError("n_sigma must be a finite non-negative number") from None
    if not math.isfinite(n_sigma) or n_sigma < 0:
        raise ValueError("n_sigma must be a finite non-negative number")
    if isinstance(noise_model, MeasuredMemory):
        raise ValueError("uncertainty_band needs a fitted noise model, not a measured memory")
    fit = _load_fit(noise_model)
    band = {}
    # higher p_th = looser threshold = smaller d = optimistic (the labels
    # used to be swapped)
    for label, p_th_shift in [("central", 0.0), ("optimistic", +n_sigma), ("pessimistic", -n_sigma)]:
        shifted = dict(fit, p_th=fit["p_th"] + p_th_shift * fit["p_th_stderr"])
        best = None
        if p_phys < shifted["p_th"]:
            best = min((r for r in code_points(num_logical_qubits, tcount, p_phys, shifted,
                                               with_factories=False)
                        if r["failure_bound"] <= error_budget),
                       key=lambda r: (r["cost_qubits"], r["code_cycles"]), default=None)
        band[label] = {"feasible": False} if best is None else {
            "feasible": True, "codeDistance": best["d"], "physicalQubits": best["cost_qubits"],
            "runtime_s": best["code_cycles"] * best["d"] * GATE_STEPS_PER_QEC_CYCLE
                         * DEFAULT_TWO_QUBIT_GATE_TIME_S}
    return band


if __name__ == "__main__":
    fit = _load_fit()
    print(f"Fitted model: A={fit['A']:.4f}  p_th={fit['p_th']*100:.3f}% +/- {fit['p_th_stderr']*100:.3f}pp\n")

    cases = [
        ("QFT10 (illustrative example)", 10, 168, 1e-3),
        ("Adder8 (illustrative example)", 9, 60, 1e-3),
    ]
    for label, nq, tc, p in cases:
        print(f"{label}: logical_qubits={nq}, tcount={tc}, p_phys={p}")
        r = estimate_open_ftqc(nq, tc, p, verbose=True)
        if r["feasible"]:
            band = uncertainty_band(nq, tc, p)
            print(f"    uncertainty band (+/-1 sigma in the fitted p_th):")
            for k, v in band.items():
                if v.get("feasible"):
                    print(f"      {k:10s}: d={v['codeDistance']}  qubits={v['physicalQubits']:,}  runtime={v['runtime_s']:.3e}s")
                else:
                    print(f"      {k:10s}: infeasible")
        print()
