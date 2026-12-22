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


def logical_time_steps(tcount: int) -> int:
    """Execution intervals for logical-error models, with a one-step floor."""
    return max(tcount, 1)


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


@functools.cache
def _load_fit(noise_model: str = DEFAULT_NOISE_MODEL) -> dict:
    if noise_model not in NOISE_MODELS:
        raise ValueError(f"modelo de ruido desconocido {noise_model!r}; opciones: {NOISE_MODELS}")
    path = os.path.join(_DATA_DIR, f"threshold_fit_{noise_model}.json")
    if not os.path.exists(path):
        raise RuntimeError(
            f"{os.path.basename(path)} no existe -- correr primero "
            "research/qec/fit_threshold_deltakit.py para generar A y p_th.")
    with open(path) as fh:
        return json.load(fh)


def physical_qubits_per_logical(d: int) -> int:
    """2*d^2 qubits fisicos por qubit logico.

    Un parche rotado aislado usa d^2 datos + (d^2 - 1) ancillas = 2d^2 - 1
    (verificado contra Deltakit RotatedPlanarCode y contra los qubits que
    realmente usa stim.Circuit.generated; ver examples/deltakit_crosscheck.py).
    Se cuenta 2d^2 por tile, la convencion de Litinski 2019 que ya usa el
    costo de fabricas: incluye el espacio de routing para lattice surgery.

    Nota historica: antes se usaba 2d^2 + 3d - 1 = stim.Circuit.num_qubits,
    que cuenta indices de qubit SIN USAR del generador de stim (sobreconteo
    de 3d qubits por parche, +53% en d=3)."""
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


def estimate_open_ftqc(num_logical_qubits: int, tcount: int, p_phys: float,
                        error_budget: float = 1e-2,
                        two_qubit_gate_time_s: float = DEFAULT_TWO_QUBIT_GATE_TIME_S,
                        rounds_per_tgate: int = None,
                        verbose: bool = False,
                        noise_model: str = DEFAULT_NOISE_MODEL) -> dict:
    """
    Estimador de recursos FTQC completo, sin Azure QRE.

    Parametros identicos en espiritu a estimate_with_azure_qre() de
    pipeline_v2.py, para poder llamarse en paralelo con los mismos
    argumentos y comparar resultados directamente.

    NOTA (esta sesion): `num_logical_qubits` aqui puede pasarse como el
    MAXIMO DE QUBITS CONCURRENTES (ver `technique_advisor.profile_circuit`,
    campo `max_concurrent_qubits`) en vez del conteo total declarado, para
    modelar reuso temporal de parches via medicion+reset -- a diferencia
    de Azure QRE (ver `open_resource_estimator_reuse_demo` mas abajo),
    ESTE estimador SI soporta esa sustitucion de forma valida, porque
    `total_physical_qubits = num_logical_qubits * physical_qubits_por_
    logico` es una formula LINEAL y SEPARADA del calculo de runtime (que
    depende solo de tcount) -- no hay ningun presupuesto de error
    compartido entre "qubits" y "fabricas" que se reoptimice de forma no
    lineal al cambiar este numero, porque este estimador (a diferencia de
    Azure QRE) NO modela fabricas de destilacion en absoluto (gap ya
    declarado). Esto SI es una forma correcta y honesta de cuantificar el
    ahorro de reuso -- limitada, eso si, a la parte que este estimador
    modela (qubits de datos), no a la parte que le falta (fabricas).
    """
    (num_logical_qubits, tcount, p_phys, error_budget,
     two_qubit_gate_time_s, rounds_per_tgate) = _estimator_inputs(
         num_logical_qubits, tcount, p_phys, error_budget,
         two_qubit_gate_time_s, rounds_per_tgate)
    fit = _load_fit(noise_model)
    # tcount == 0 (circuito Clifford): no hay compuertas T que repartan el
    # presupuesto ni que marquen el tiempo. Se modela como UNA operacion
    # logica (cota minima, declarada en `assumptions`) en vez de fallar.
    clifford_only = tcount == 0
    tcount = logical_time_steps(tcount)

    # presupuesto de error repartido por igual entre las tcount compuertas T
    # (simplificacion declarada: Azure QRE reparte el presupuesto entre
    # varias categorias de error de forma mas fina; aqui se reparte parejo,
    # lo cual es MAS conservador, no menos)
    # Cada T dura ~d rondas, y en esas rondas TODOS los parches logicos
    # acumulan error: p_L(d) del ajuste es por parche y por d rondas (memoria
    # rotated_memory_z con rounds=d), x2 para contar tambien la base X. Hay num_logical_qubits * tcount
    # oportunidades de fallo, no solo tcount (antes se contaba un solo parche
    # y el error total real podia superar el presupuesto ~n veces).
    p_logical_target_per_gate = error_budget / (num_logical_qubits * tcount)

    d = solve_min_distance(p_phys, p_logical_target_per_gate, fit)
    infeasible_reason = None
    if d is None:
        if p_phys >= fit["p_th"]:
            infeasible_reason = (f"p_fisico ({p_phys*100:.3f}%) esta en o por encima del "
                                  f"umbral ajustado ({fit['p_th']*100:.3f}%) -- ningun codigo "
                                  f"de superficie de este tipo ayuda a esta tasa de error fisico")
        else:
            infeasible_reason = "no se alcanzo el objetivo de error logico ni con d=51"
        return {"feasible": False, "reason": infeasible_reason, "fit_used": fit}

    if rounds_per_tgate is None:
        rounds_per_tgate = d  # regla de bolsillo estandar (lattice surgery), declarada arriba

    physical_qubits_per_lq = physical_qubits_per_logical(d)
    total_physical_qubits = num_logical_qubits * physical_qubits_per_lq

    cycle_time_s = GATE_STEPS_PER_QEC_CYCLE * two_qubit_gate_time_s
    # A Clifford-only circuit still performs logical work; use one code
    # interval for its runtime instead of reporting zero seconds.
    total_rounds = tcount * rounds_per_tgate
    runtime_s = total_rounds * cycle_time_s

    achieved_p_logical = logical_failure_rate(d, p_phys, fit)

    result = {
        "feasible": True,
        "codeDistance": d,
        "physicalQubitsPerLogicalQubit": physical_qubits_per_lq,
        "physicalQubits": total_physical_qubits,
        "runtime_s": runtime_s,
        "achieved_p_logical_per_gate": achieved_p_logical,
        "p_logical_target_per_gate": p_logical_target_per_gate,
        "cycle_time_s": cycle_time_s,
        "total_qec_rounds": total_rounds,
        "fit_used": {"A": fit["A"], "p_th": fit["p_th"], "p_th_stderr": fit["p_th_stderr"],
                     "noise_model": noise_model},
        "assumptions": [
            "logical T-depth is modeled as sequential; physical gate scheduling and idle overlap are not modeled",
            "the error budget is divided evenly across num_logical_qubits x tcount logical events",
            f"cycle time = 6 x the supplied two-qubit gate time ({two_qubit_gate_time_s*1e9:g} ns); the 50 ns default is a generic scenario, not hardware-calibrated; measurement, reset and ion transport time are excluded",
        ],
    }
    if clifford_only:
        result["assumptions"].append(
            "tcount=0 (Clifford circuit): runtime includes one logical code interval; "
            "the ideal circuit is also classically simulable in polynomial time (Gottesman-Knill)")
    if verbose:
        print(f"  [estimador propio] d={d}  qubits_fisicos={total_physical_qubits:,}  "
              f"runtime={runtime_s:.3e}s  p_logico_por_compuerta={achieved_p_logical:.2e}")
    return result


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


# Section 3.3 / Fig. 17c (15-to-1) and Section 3.5 / Fig. 19 (225-to-1). The
# 225-to-1 block runs its first level at full code distance, which the paper
# itself calls unoptimized, so its qubit cost is conservative.
DISTILLATION_PROTOCOLS = (
    DistillationProtocol("15-to-1", levels=1, tiles=11, code_cycles=11),
    DistillationProtocol("225-to-1", levels=2, tiles=176, code_cycles=15),
)


def estimate_open_ftqc_with_factories(num_logical_qubits: int, tcount: int,
                                       p_phys: float, error_budget: float = 1e-2,
                                       two_qubit_gate_time_s: float = DEFAULT_TWO_QUBIT_GATE_TIME_S,
                                       rounds_per_tgate: int = None,
                                       num_factories: int = 1,
                                       verbose: bool = False,
                                       noise_model: str = DEFAULT_NOISE_MODEL) -> dict:
    """
    Estimate data patches plus magic-state factory qubits.

    Distilled T states carry a residual error that no code distance removes.
    ``tcount`` times that error is charged to ``error_budget`` and the rest
    goes to logical QEC. Of the protocols in ``DISTILLATION_PROTOCOLS`` that
    fit the budget, the one with the fewest physical qubits is used.
    Injected states are assumed to have error ``p_phys``.

    Runtime conservatively serializes logical T execution and factory
    production (one state per ``code_cycles``*d QEC rounds per factory). It is
    a no-overlap schedule, not a device prediction. Physical layout and
    feed-forward are not modeled. `two_qubit_gate_time_s` defaults to a
    generic 50 ns scenario; supply a measured device duration for a
    hardware-specific estimate.
    """
    if isinstance(num_factories, bool) or not isinstance(num_factories, Integral) \
            or num_factories < 0:
        raise ValueError("num_factories must be a non-negative integer")
    num_factories = int(num_factories)
    if tcount > 0 and num_factories == 0:
        raise ValueError("num_factories must be positive when tcount is non-zero")

    def data_estimate(budget):
        return estimate_open_ftqc(num_logical_qubits, tcount, p_phys, budget,
                                  two_qubit_gate_time_s, rounds_per_tgate, verbose=False,
                                  noise_model=noise_model)

    # Also validates the inputs, and settles infeasibility that no
    # distillation protocol can change.
    base = data_estimate(error_budget)
    if not base["feasible"]:
        return base
    if tcount == 0:
        return dict(base, codeDistanceUsedForFactory=base["codeDistance"],
                    factoryProtocol=None, distillation_error_total=0.0,
                    qubitsPerFactory_litinski2019=0, numFactories=0,
                    physicalQubitsForFactories=0,
                    physicalQubitsForData=base["physicalQubits"])

    candidates = []
    for protocol in DISTILLATION_PROTOCOLS:
        distillation_error = tcount * protocol.output_error(p_phys)
        if distillation_error >= error_budget:
            continue
        data = data_estimate(error_budget - distillation_error)
        if not data["feasible"]:
            continue
        d = data["codeDistance"]
        per_factory = protocol.qubits(d)
        rounds = (tcount * (rounds_per_tgate or d)
                  + math.ceil(tcount / num_factories) * protocol.code_cycles * d)
        candidates.append(dict(
            data,
            total_qec_rounds=rounds,
            runtime_s=rounds * data["cycle_time_s"],
            codeDistanceUsedForFactory=d,
            factoryProtocol=protocol.name,
            distillation_error_total=distillation_error,
            qubitsPerFactory_litinski2019=per_factory,
            numFactories=num_factories,
            physicalQubitsForFactories=num_factories * per_factory,
            physicalQubitsForData=data["physicalQubits"],
            physicalQubits=data["physicalQubits"] + num_factories * per_factory,
            assumptions=data["assumptions"] + [
                f"runtime conservatively serializes logical T execution and factory production; each {protocol.name} factory outputs one state per {protocol.code_cycles}*d QEC rounds",
                f"magic states use {protocol.name} distillation (Litinski 2019) with injected error p_phys; tcount x output error is charged to the error budget, logical errors inside the factory are not",
                "factory cost does not depend on num_logical_qubits for a fixed code distance, unlike data-qubit cost, which can benefit from max_concurrent_qubits when modeling temporal reuse",
            ]))
    if not candidates:
        return {"feasible": False, "fit_used": base["fit_used"],
                "reason": "magic-state distillation error exceeds the error budget, "
                          "even with two-level 225-to-1 distillation"}
    result = min(candidates, key=lambda c: c["physicalQubits"])
    if verbose:
        print(f"  [con fabricas {result['factoryProtocol']}] d={result['codeDistance']}  "
              f"qubits_datos={result['physicalQubitsForData']:,}  "
              f"qubits_fabricas({num_factories}x)={result['physicalQubitsForFactories']:,}  "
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
    fit = _load_fit(noise_model)
    band = {}
    # p_th mas alto = umbral mas holgado = menor d = optimista (antes las
    # etiquetas estaban invertidas)
    for label, p_th_shift in [("central", 0.0), ("optimista", +n_sigma), ("pesimista", -n_sigma)]:
        shifted_fit = dict(fit)
        shifted_fit["p_th"] = fit["p_th"] + p_th_shift * fit["p_th_stderr"]
        time_steps = logical_time_steps(tcount)
        d = solve_min_distance(p_phys, error_budget / (num_logical_qubits * time_steps),
                               shifted_fit)
        if d is None:
            band[label] = {"feasible": False}
            continue
        pq = num_logical_qubits * physical_qubits_per_logical(d)
        rounds = time_steps * d
        runtime = rounds * 6 * 50e-9
        band[label] = {"feasible": True, "codeDistance": d, "physicalQubits": pq, "runtime_s": runtime}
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
