"""
Estimador de recursos FTQC 100% propio y auditable -- SIN llamar a Azure QRE
ni a ningun estimador de NVIDIA/cuQuantum. Cada constante usada viene de:

  (a) la formula publicada del umbral de codigos de superficie (Fowler et
      al. 2012): p_L(d) = A * (p_fisico/p_th)^((d+1)/2) -- la FORMA es
      publica, pero A y p_th se ajustaron a NUESTROS 27 puntos medidos con
      Stim+PyMatching (ver fit_own_threshold_model.py), no se copiaron de
      ningun paper ni de ningun vendor.
  (b) el conteo EXACTO de qubits fisicos por qubit logico que nuestra
      PROPIA simulacion ya usa (extraido empiricamente de
      stim.Circuit.generated("surface_code:rotated_memory_z", distance=d)):
      num_qubits(d) = 2*d^2 + 3*d - 1.
  (c) un modelo de tiempo de ejecucion simplificado y declarado como tal:
      cada compuerta T se asume consumida secuencialmente en d ciclos del
      codigo (regla de bolsillo estandar en la literatura de lattice
      surgery), sin optimizar el paralelismo de fabricas de estados magicos
      (a diferencia de Litinski 2019, que si lo optimiza) -- esto da una
      cota SUPERIOR (mas lenta) del tiempo real, declarada como tal, nunca
      presentada como una prediccion mas precisa que Azure QRE.

Proposito: tener un segundo estimador, completamente independiente e
inspeccionable, para cruzar contra Azure QRE (pipeline_v2.py) y contra la
medicion Monte Carlo real (qec_surface_code_experiment.py) -- si los tres
coinciden en orden de magnitud, la confianza no depende de creer en ningun
vendor.
"""
from dataclasses import dataclass
import functools
import json
import math
from numbers import Integral, Real
import os

_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# Modelos de ruido con ajuste propio (research/qec/fit_threshold_deltakit.py):
#   "sd6"    depolarizante estandar de circuito (todo falla con prob. p,
#            incluido cada qubit en reposo en cada tick)
#   "si1000" inspirado en superconductores (2q p, 1q/idle p/10, medicion 5p, reset 2p)
#   "toy"    Deltakit ToyNoise (2q p, 1q/idle p/10, medicion p): iones atrapados
NOISE_MODELS = ("sd6", "si1000", "toy")
DEFAULT_NOISE_MODEL = "sd6"
DEFAULT_TWO_QUBIT_GATE_TIME_S = 50e-9
GATE_STEPS_PER_QEC_CYCLE = 6  # pasos por ronda de estabilizadores (estandar)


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
    """
    suppression: float
    logical_error_per_round: float
    distance: int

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
    if noise_model not in NOISE_MODELS:
        raise ValueError(f"modelo de ruido desconocido {noise_model!r}; opciones: {NOISE_MODELS}")
    path = os.path.join(_DATA_DIR, f"threshold_fit_{noise_model}.json")
    if not os.path.exists(path):
        raise RuntimeError(
            f"{os.path.basename(path)} no existe -- correr primero "
            "research/qec/fit_threshold_deltakit.py para generar A y p_th.")
    with open(path) as fh:
        return json.load(fh)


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
                        d_max: int = 51) -> int:
    """Menor distancia IMPAR d>=3 tal que la tasa de error logico predicha
    (por NUESTRO modelo ajustado) sea <= el objetivo. Si p_phys >= p_th,
    ningun d ayuda (por encima del umbral, mas distancia empeora, no
    mejora) -- se reporta explicitamente como infactible, no se fuerza un
    numero."""
    if p_phys >= fit["p_th"]:
        return None  # por encima del umbral: FTQC no es viable con este p_fisico
    d = 3
    while d <= d_max:
        if logical_failure_rate(d, p_phys, fit) <= p_logical_target:
            return d
        d += 2
    return None  # no se alcanzo el objetivo ni con d_max


def litinski_15to1_factory_qubits(d: int) -> int:
    """
    Costo de UNA fabrica de destilacion de magic states 15-a-1, tomado
    LITERALMENTE de Litinski 2019 ("A Game of Surface Codes: Large-Scale
    Quantum Computing with Lattice Surgery", arXiv:1808.02892), NO
    reajustado ni reestimado por nosotros -- a diferencia de
    physical_qubits_per_logical(), que si viene de nuestra propia
    simulacion Stim.

    Citas textuales del paper (verificadas via fetch directo del PDF,
    Fig. 17c y Seccion 4.1):
      - "the 15-to-1 protocol of Fig. 15 is implemented in 11*Delta using
        11 tiles"
      - "each tile corresponds to d^2 physical data qubits" en general,
        pero el ejemplo numerico concreto de la Seccion 4.1 usa
        2*d^2 qubits por tile (routing/ancilla incluidos) y confirma:
        d=13 -> "11 tiles x 2d^2 = 11 x 338 = 3,718 physical data qubits"
        (11*2*13**2 = 3718, verificado aritmeticamente).

    Por lo tanto: qubits_por_fabrica(d) = 11 * 2 * d^2 = 22*d^2.

    NOTA: esto NO es un ajuste propio (a diferencia del resto de este
    modulo) -- es la formula del paper, citada, no derivada de nuestros
    datos. Se usa aqui solo para dar una PRIMERA cota (no optimizada) del
    costo de fabricas, ausente hasta ahora en este estimador.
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


def code_points(num_logical_qubits: int, tcount: int, p_phys: float, fit: dict,
                d_max: int = 51, num_factories: int = 1, rounds_per_tgate: int = None,
                with_factories: bool = True):
    """Every layout qregime considers: distance x data block x distillation protocol.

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
    if tcount == 0:
        options = [(None, None)]
    else:
        options = [(block, protocol) for block in DATA_BLOCKS
                   for protocol in (DISTILLATION_PROTOCOLS if with_factories else (None,))]
    for d in range(3, d_max + 1, 2):
        p_logical = logical_failure_rate(d, p_phys, fit)
        for block, protocol in options:
            data_tiles = block.tiles(num_logical_qubits) if block else num_logical_qubits
            factory_tiles = num_factories * protocol.tiles if protocol else 0
            cycles = 1.0
            if block:
                consume = rounds_per_tgate / d if rounds_per_tgate else block.code_cycles
                produce = protocol.cycles_per_state(p_phys) if protocol else 0.0
                cycles = produce + (tcount - 1) * max(consume, produce / num_factories) + consume
            exposure = (data_tiles + factory_tiles) * cycles
            distilled = protocol.output_error(p_phys) if protocol else 0.0
            tile = physical_qubits_per_logical(d)
            yield {
                "d": d,
                "data_block": block.name if block else None,
                "factory_protocol": protocol.name if protocol else None,
                "data_qubits": data_tiles * tile,
                "factory_qubits": factory_tiles * tile,
                "cost_qubits": (data_tiles + factory_tiles) * tile,
                "code_cycles": cycles,
                "tile_cycles": exposure,
                "p_logical_per_tile_cycle": p_logical,
                "distillation_error_total": tcount * distilled,
                "failure_bound": exposure * p_logical + tcount * distilled,
                "reliability": (1 - p_logical) ** exposure * (1 - distilled) ** tcount,
            }


def _estimate(num_logical_qubits, tcount, p_phys, error_budget, two_qubit_gate_time_s,
              rounds_per_tgate, noise_model, num_factories, with_factories) -> dict:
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
                "reason": (f"p_fisico ({p_phys*100:.3f}%) esta en o por encima del "
                           f"umbral ajustado ({fit['p_th']*100:.3f}%) -- ningun codigo "
                           f"de superficie de este tipo ayuda a esta tasa de error fisico")}
    points = list(code_points(num_logical_qubits, tcount, p_phys, fit,
                              num_factories=num_factories, rounds_per_tgate=rounds_per_tgate,
                              with_factories=with_factories))
    if all(r["distillation_error_total"] >= error_budget for r in points):
        return {"feasible": False, "fit_used": fit,
                "reason": "magic-state distillation error exceeds the error budget, "
                          "even with two-level 225-to-1 distillation"}
    best = min((r for r in points if r["failure_bound"] <= error_budget),
               key=lambda r: (r["cost_qubits"], r["code_cycles"]), default=None)
    if best is None:
        return {"feasible": False, "fit_used": fit,
                "reason": ("no code distance up to 51 meets the logical error budget "
                           "with the measured error suppression") if measured else
                          "no se alcanzo el objetivo de error logico ni con d=51"}
    d = best["d"]
    cycle_time_s = GATE_STEPS_PER_QEC_CYCLE * two_qubit_gate_time_s
    rounds = math.ceil(best["code_cycles"] * d)
    assumptions = [
        f"every tile can fail during the whole schedule (Litinski 2019, Eq. 11); logical error extrapolated from "
        + (f"a memory measured at d={fit['measured'].distance}" if measured else
           f"this project's own fit (chi2/dof={fit['chi2_per_dof']:.1f})"),
        f"QEC cycle time = {GATE_STEPS_PER_QEC_CYCLE} steps x two_qubit_gate_time_s ({two_qubit_gate_time_s*1e9:.0f} ns by default if not supplied)",
        "decoder latency, defects and the connections between data block and factories are not modeled",
    ]
    if tcount == 0:
        assumptions.append("no T gates: modeled as one logical operation without routing space (a lower bound)")
    else:
        assumptions.append(f"{best['data_block']} data block of Litinski 2019, routing space included; T gates run one after another")
    if best["factory_protocol"]:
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
        "_factory": (best["factory_protocol"], best["factory_qubits"]),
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
                                       noise_model: str = DEFAULT_NOISE_MODEL) -> dict:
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
    for a hardware-specific estimate.
    """
    if isinstance(num_factories, bool) or not isinstance(num_factories, Integral) \
            or num_factories < 0:
        raise ValueError("num_factories must be a non-negative integer")
    num_factories = int(num_factories)
    if tcount > 0 and num_factories == 0:
        raise ValueError("num_factories must be positive when tcount is non-zero")
    result = _estimate(num_logical_qubits, tcount, p_phys, error_budget,
                       two_qubit_gate_time_s, rounds_per_tgate, noise_model, num_factories, True)
    if not result["feasible"]:
        return result
    protocol, factory_qubits = result.pop("_factory")
    used = num_factories if protocol else 0
    result.update(codeDistanceUsedForFactory=result["codeDistance"],
                  factoryProtocol=protocol, numFactories=used,
                  qubitsPerFactory_litinski2019=factory_qubits // used if used else 0,
                  physicalQubitsForFactories=factory_qubits)
    if verbose:
        print(f"  [con fabricas {protocol}] d={result['codeDistance']}  "
              f"qubits_datos={result['physicalQubitsForData']:,}  "
              f"qubits_fabricas({used}x)={factory_qubits:,}  "
              f"TOTAL={result['physicalQubits']:,}")
    return result


def uncertainty_band(num_logical_qubits: int, tcount: int, p_phys: float,
                      error_budget: float = 1e-2, n_sigma: float = 1.0,
                      noise_model: str = DEFAULT_NOISE_MODEL) -> dict:
    """
    Repite la estimacion con p_th +/- n_sigma * p_th_stderr (la incertidumbre
    REAL del ajuste a nuestros propios datos, no un numero inventado) para
    dar un rango de runtime/qubits, no un solo numero puntual -- esto es lo
    que permite despues distinguir una ventaja de hardware real de una
    diferencia que podria explicarse por la incertidumbre del propio ajuste.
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
    # p_th mas alto = umbral mas holgado = menor d = optimista (antes las
    # etiquetas estaban invertidas)
    for label, p_th_shift in [("central", 0.0), ("optimista", +n_sigma), ("pesimista", -n_sigma)]:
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
    print(f"Modelo ajustado: A={fit['A']:.4f}  p_th={fit['p_th']*100:.3f}% +/- {fit['p_th_stderr']*100:.3f}pp\n")

    casos = [
        ("QFT10 (ejemplo ilustrativo)", 10, 168, 1e-3),
        ("Sumador8 (ejemplo ilustrativo)", 9, 60, 1e-3),
    ]
    for label, nq, tc, p in casos:
        print(f"{label}: n_qubits_logicos={nq}, tcount={tc}, p_fisico={p}")
        r = estimate_open_ftqc(nq, tc, p, verbose=True)
        if r["feasible"]:
            band = uncertainty_band(nq, tc, p)
            print(f"    banda de incertidumbre (+/-1 sigma en p_th del ajuste):")
            for k, v in band.items():
                if v.get("feasible"):
                    print(f"      {k:10s}: d={v['codeDistance']}  qubits={v['physicalQubits']:,}  runtime={v['runtime_s']:.3e}s")
                else:
                    print(f"      {k:10s}: infactible")
        print()
