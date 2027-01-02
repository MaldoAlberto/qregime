"""
Public, English-language API of qregime.

The research code underneath (``advisor``, ``resources``, ``regime``, ...)
was written during an exploratory research project. This module is the stable,
documented entry point: it wraps those functions and makes the known
limitations explicit instead of hiding them.

Typical use::

    import qregime

    report = qregime.decide_regime("my_circuit.qasm", hardware="superconductor_ibm")
    print(report["regime"])
"""
from __future__ import annotations

import contextlib
import math
import os
import tempfile
from dataclasses import asdict, replace
from numbers import Integral
from typing import Optional, Union

from .advisor import profile_circuit, profile_circuit_and_parse, recommend_techniques
from . import calibration as _calibration
from .mitigation import simulate_zne, zne_sampling_cost
from .partial_qec import best_feasible_within_hard_budget
from .regime import (
    DEFAULT_PHYSICAL_QUBIT_BUDGET,
    DEFAULT_RELIABILITY_TARGET,
    DEFAULT_FTQC_ERROR_BUDGET,
    compare_regimes,
    decide_regime_formal,
)
from .published import PUBLISHED_MEMORIES, published_memory
from .resources import (
    DEFAULT_NOISE_MODEL,
    DEFAULT_TWO_QUBIT_GATE_TIME_S,
    GATE_STEPS_PER_QEC_CYCLE,
    NOISE_MODELS,
    REFERENCE_FITS,
    MeasuredMemory,
    _finite_real,
    estimate_open_ftqc_with_factories,
    validate_t_supply,
)
from .synthesis import DEFAULT_SYNTHESIS_ERROR, synthesized_tcount
from .tool import HARDWARE_PROFILES, HardwareProfile, analyze_circuit, simulate_expectation

# Largest circuit for which the empirical (noisy-simulation) QEM estimate is
# attempted. It uses an exact statevector, whose memory cost doubles per qubit;
# 20 is the largest size measured to stay fast in practice (see the paper,
# "Bugs found and fixed").
MAX_QUBITS_FOR_SIMULATION = 20

# The noisy-simulation success metric is only informative when the ideal output
# distribution is concentrated. Above this fraction of all bitstrings, the
# analytic proxy is used instead (see decide_regime).
MAX_INFORMATIVE_SUPPORT_FRACTION = 0.5

@contextlib.contextmanager
def _gate_only_qasm(qasm_path: str, allow_dynamic: bool = False):
    """Yield a path to a measurement-free copy of ``qasm_path``, and None or,
    for a dynamic circuit, ``(circuit, dynamic.summary)``.

    The analysis layers (pyzx parsing, the QCP tracker, the statevector
    simulation) only understand unitary gates, yet almost every real QASM
    file ends in ``measure`` statements. Final measurements and barriers are
    dropped here, since they do not change the regime decision. Mid-circuit
    measurements, resets and conditions do change it (dynamic circuits). With
    ``allow_dynamic`` the copy then has every gate, conditional ones included,
    and the caller must account for the rest; otherwise it is an error.
    """
    from . import circuit as _circuit
    from . import dynamic as _dynamic

    found = None
    try:
        loaded = _circuit.load(qasm_path)
        if loaded.num_qubits == 0:
            raise ValueError(f"{qasm_path}: the circuit declares no qubits")
        as_written = loaded
        loaded = _dynamic.drop_idle_resets(as_written)
        dynamic = _dynamic.summary(loaded)
        if dynamic is None:
            stripped = _circuit.strip_final_measurements(loaded)
            if stripped is None and loaded is not as_written:
                # nothing left to strip, but the file still has the idle resets
                stripped = _circuit.to_qasm(loaded, gates_only=True)
        elif allow_dynamic:
            stripped, found = _dynamic.static_counterpart(loaded), (loaded, dynamic)
        else:
            raise ValueError(f"{qasm_path}: dynamic circuits (mid-circuit measurement, reset, if) are "
                             "only supported by profile and decide_regime")
    except _circuit.QASMError as e:
        raise ValueError(f"{qasm_path}: {e}") from None
    if stripped is None:
        yield qasm_path, found
        return
    fd, tmp_path = tempfile.mkstemp(suffix=".qasm", dir=os.path.dirname(os.path.abspath(qasm_path))
                                    if _has_relative_include(stripped) else None)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(stripped)
        yield tmp_path, found
    finally:
        os.remove(tmp_path)


def _has_relative_include(text: str) -> bool:
    """True if the circuit includes a file other than qelib1.inc, which must
    stay resolvable next to the stripped copy."""
    import re
    return any(name != "qelib1.inc" for name in re.findall(r'include\s+"([^"]+)"', text))


def _probability_parameter(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite probability in [0, 1]") from None
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be a finite probability in [0, 1]")
    return number


def _qem_reliability_metric(source: str) -> str:
    if source == "user_supplied":
        return "caller_defined_success_fraction"
    if "mirror estimate" in source:
        return "calibrated_mirror_return_fraction"
    if "output distribution" in source or source.startswith("noisy_simulation"):
        return "output_distribution_quality"
    if source.startswith("error_budget_estimate"):
        return "no_error_probability"
    if source.startswith("analytic_proxy"):
        return "two_qubit_error_free_proxy"
    return "source_defined_fraction"


def profile(qasm_path: str) -> dict:
    """Structural profile of an OpenQASM 2 circuit.

    Hardware-agnostic by construction. Returns qubit/gate/T counts,
    interaction-graph degree statistics, qubit-reuse potential, spectral
    sparsifiability, the diagonal-cost-layer motif fraction (the signal
    behind Proposition 1 of the paper), and the final-state entanglement
    fraction (``None`` above 20 qubits).

    For a dynamic circuit the counts include every conditional gate, and
    ``"dynamic"`` gives the mid-circuit measurements, resets and conditional
    operations. The entanglement fraction is ``None``: there is no single
    final state.
    """
    with _gate_only_qasm(qasm_path, allow_dynamic=True) as (path, found):
        prof = profile_circuit(path)
    if found:
        prof.update(final_state_entanglement_fraction=None, dynamic=found[1])
    return prof


def recommend(qasm_path: str, circuit_profile: Optional[dict] = None) -> dict:
    """Which circuit-reduction techniques are worth trying on this circuit.

    Returns ``{technique: {"recommended": bool | "WARNING", "reason": str}}``;
    "WARNING" means low confidence: verify before relying on it.
    Pass a ``circuit_profile`` you already computed with :func:`profile` to
    avoid recomputing it (this was the cause of a 4x slowdown, fixed in v0.1).
    """
    with _gate_only_qasm(qasm_path) as (path, _):
        _, recs = recommend_techniques(path, profile=circuit_profile)
    return recs


def estimate_ftqc(num_logical_qubits: int, tcount: int, p_phys: float,
                  error_budget: float = 1e-2,
                  noise_model: str = DEFAULT_NOISE_MODEL,
                  two_qubit_gate_time_s: float = DEFAULT_TWO_QUBIT_GATE_TIME_S,
                  rounds_per_tgate: Optional[int] = None,
                  num_factories: int = 1,
                  t_supply: str = "distillation",
                       mid_circuit_measurements: int = 0) -> dict:
    """Physical-qubit and runtime estimate for full fault tolerance.

    Rotated surface code, with code distance chosen from this project's own
    threshold fit for ``noise_model`` (one of ``NOISE_MODELS``: "sd6",
    standard circuit-level depolarizing; "si1000", superconducting-inspired;
    "toy", cheap idles, used for trapped ions; all fitted with Deltakit, see
    research/qec/fit_threshold_deltakit.py), plus Litinski (2019)
    magic-state factories: 15-to-1, or two-level 225-to-1 when the residual
    error of 15-to-1 states does not fit ``error_budget`` (``factoryProtocol``
    says which) and data blocks (``dataBlock``). ``p_phys`` is the
    depolarizing probability of a two-qubit gate, i.e. its process infidelity:
    multiply an average gate infidelity by 1.25 (``resources.stim_error_rate``).
    ``noise_model`` can also be a :class:`MeasuredMemory`, the error suppression
    measured on the device. Runtime defaults to a 50 ns two-qubit gate scenario; pass the target
    hardware duration explicitly for a device-specific time estimate. T gates
    run one after another, at the pace of the slower of factory and data block.

    ``t_supply="best"`` also tries several factories and magic state
    cultivation, alone or feeding 15-to-1 distillation, and keeps the cheapest.
    Cultivation uses simulated costs published for p = 1e-3
    (arXiv:2611.41716), so it is only considered for ``p_phys <= 1e-3``.

    ``mid_circuit_measurements``: mid-circuit measurements and resets of a
    dynamic circuit; each takes as long as a T gate on the data block.
    """
    r = estimate_open_ftqc_with_factories(
        num_logical_qubits=num_logical_qubits, tcount=tcount, p_phys=p_phys,
        error_budget=error_budget, two_qubit_gate_time_s=two_qubit_gate_time_s,
        rounds_per_tgate=rounds_per_tgate, num_factories=num_factories,
        verbose=False, noise_model=noise_model, t_supply=t_supply,
            mid_circuit_measurements=mid_circuit_measurements)
    return r


# Above this fraction of a fit's threshold, the noise-model choice can move
# the answer by orders of magnitude, so reports flag it.
NEAR_THRESHOLD_FRACTION = 0.5


def estimate_ftqc_band(num_logical_qubits: int, tcount: int, p_phys: float,
                       error_budget: float = DEFAULT_FTQC_ERROR_BUDGET,
                       *, two_qubit_gate_time_s: float = DEFAULT_TWO_QUBIT_GATE_TIME_S,
                       rounds_per_tgate: Optional[int] = None,
                       num_factories: int = 1,
                       t_supply: str = "distillation",
                       mid_circuit_measurements: int = 0) -> dict:
    """:func:`estimate_ftqc` under every fitted noise model, as a range.

    The threshold differs by ~2x between noise models (0.40-0.85%), which
    near threshold changes the answer far more than the fit uncertainty does.
    Report this band instead of a single number whenever the noise model of
    the target hardware is not well known.

    Returns ``{"per_model": {model: {"feasible", "code_distance",
    "physical_qubits", "p_over_p_th"}}, "min_qubits", "max_qubits",
    "feasible_models", "near_threshold"}``; ``max_qubits`` is ``None`` when
    at least one model finds FTQC infeasible (unbounded).
    """
    from .resources import _load_fit

    per_model = {}
    for model in NOISE_MODELS:
        r = estimate_ftqc(
            num_logical_qubits, tcount, p_phys, error_budget, noise_model=model,
            two_qubit_gate_time_s=two_qubit_gate_time_s,
            rounds_per_tgate=rounds_per_tgate, num_factories=num_factories,
            t_supply=t_supply,
            mid_circuit_measurements=mid_circuit_measurements)
        per_model[model] = {
            "feasible": r["feasible"],
            "code_distance": r.get("codeDistance"),
            "physical_qubits": r.get("physicalQubits"),
            "runtime_s": r.get("runtime_s"),
            "p_over_p_th": p_phys / _load_fit(model)["p_th"],
        }
    costs = [m["physical_qubits"] for m in per_model.values() if m["feasible"]]
    feasible = [k for k, m in per_model.items() if m["feasible"]]
    return {
        "per_model": per_model,
        "min_qubits": min(costs) if costs else None,
        "max_qubits": max(costs) if len(costs) == len(per_model) else None,
        "feasible_models": feasible,
        "near_threshold": any(m["p_over_p_th"] > NEAR_THRESHOLD_FRACTION
                              for m in per_model.values()),
    }


def _infeasible_ftqc_band(p_phys: float, reason: str) -> dict:
    """Band shape when a fixed error source leaves no budget for logical QEC."""
    from .resources import _load_fit

    per_model = {
        model: {"feasible": False, "code_distance": None, "physical_qubits": None,
                "p_over_p_th": p_phys / _load_fit(model)["p_th"], "reason": reason}
        for model in NOISE_MODELS
    }
    return {"per_model": per_model, "min_qubits": None, "max_qubits": None,
            "feasible_models": [],
            "near_threshold": any(v["p_over_p_th"] > NEAR_THRESHOLD_FRACTION
                                  for v in per_model.values())}


def best_within_budget(num_logical_qubits: int, tcount: int, p_phys: float,
                       physical_qubit_budget: int,
                       noise_model: str = DEFAULT_NOISE_MODEL,
                       synthesis_failure_bound: float = 0.0,
                       t_supply: str = "distillation",
                       mid_circuit_measurements: int = 0) -> dict:
    """Best reliability reachable under a hard physical-qubit budget.

    Instead of a pass/fail answer, returns the largest affordable code
    distance and the confidence quartile its reliability falls into. If the
    circuit was synthesized approximately, ``synthesis_failure_bound`` is
    subtracted from the logical reliability to report an end-to-end lower
    bound.
    Proposition 3 of the paper proves that this answer can only improve as
    the budget grows. ``t_supply`` as in :func:`estimate_ftqc`.

    Limitation: small code distances are an extrapolation of a threshold model
    calibrated for full fault tolerance, not a validated partial-QEC scheme.
    """
    synthesis_failure_bound = _probability_parameter(
        "synthesis_failure_bound", synthesis_failure_bound)
    if synthesis_failure_bound == 1.0:
        raise ValueError("synthesis_failure_bound must be in [0, 1)")
    raw = best_feasible_within_hard_budget(
        num_logical_qubits=num_logical_qubits, tcount=tcount, p_phys=p_phys,
        physical_qubit_budget=physical_qubit_budget, verbose=False,
        noise_model=noise_model, t_supply=t_supply,
            mid_circuit_measurements=mid_circuit_measurements)
    if not raw.get("realizable"):
        return {"realizable": False, "reason": raw.get("reason")}
    logical_reliability = raw["reliability"]
    rel = max(0.0, logical_reliability - synthesis_failure_bound)
    quartile = 1 if rel < 0.25 else 2 if rel < 0.5 else 3 if rel < 0.75 else 4
    label = {1: "low", 2: "low-moderate", 3: "moderate", 4: "high"}[quartile]
    return {
        "realizable": True,
        "code_distance": raw["chosen_d"],
        "cost_physical_qubits": raw["cost_qubits"],
        "reliability": rel,
        "logical_reliability": logical_reliability,
        "synthesis_failure_bound": synthesis_failure_bound,
        "confidence_quartile": quartile,
        "confidence_label": label,
        "note": "Not fault tolerance: the best point this budget allows, "
                "reported with its actual confidence, not rounded up.",
    }


def decide_regime(qasm_path: str, hardware: str = "superconductor_ibm",
                  physical_qubit_budget: int = DEFAULT_PHYSICAL_QUBIT_BUDGET,
                  reliability_target: float = DEFAULT_RELIABILITY_TARGET,
                  qem_success_fraction: Optional[float] = None,
                  shots: int = 150, simulate_mitigation: bool = False,
                  use_calibration: bool = True, calibration=None,
                  synthesis_error: Optional[float] = DEFAULT_SYNTHESIS_ERROR,
                  synthesis_method: str = "formula",
                  two_qubit_gate_time_s: Optional[float] = None,
                  measured_memory: Union[MeasuredMemory, str, None] = None,
                  t_supply: str = "distillation",
                  noise_model: Optional[str] = None) -> dict:
    """QEM, partial QEC, or FTQC for this circuit on this hardware?

    Solves ``argmin cost(regime)`` subject to ``reliability >= target`` and
    ``cost <= budget``. If no regime satisfies both, the answer is an explicit,
    quantified gap rather than a forced recommendation.

    The QEM reliability comes from, in order of preference:
      1. ``qem_success_fraction`` if you pass one (e.g. measured on hardware);
      2. a simulation on a device calibration, for circuits up to 20 qubits:
         the circuit is mapped and compiled to the device's native gates and
         simulated with its gate errors, idle decoherence and readout errors
         (exact density matrix up to 10 qubits, quantum trajectories up to
         20). Concentrated outputs use the success fraction; broad outputs
         (variational circuits, QFT on superpositions) use the mirror
         estimate, sqrt(P(circuit + inverse returns to |0...0>)) times the
         readout success. The calibration is ``calibration`` (a bundled name
         such as ``"ibm_boston"`` or ``"quantinuum_helios"``, a JSON path or
         a dict; see ``qregime.calibration``), else the hardware profile's
         own one. ``use_calibration=False`` skips it; ``qem["calibration"]``
         says why it was not used otherwise;
      3. a noisy simulation (depolarizing two-qubit noise at the hardware
         profile's error rate), for circuits up to 20 qubits whose ideal
         output is concentrated (support <= 50% of all bitstrings) -- the
         metric is the fraction of shots landing in that support, which
         cannot detect errors when the support is nearly everything;
      4. otherwise a crude analytic proxy, ``(1 - p_2q) ** two_qubit_count``
         (two-qubit gate errors only), labelled as such in the output.

    The regime decision uses the unmitigated reliability. ``qem["mitigation"]``
    adds what mitigating it would cost: the shots exponential ZNE needs for
    +/-0.01 precision (see ``estimate_zne_cost``). That estimate assumes
    unbiased extrapolation. With ``simulate_mitigation=True`` (up to 10
    qubits with a concentrated output), qregime also runs ZNE on the device
    calibration and reports its bias and whether it reaches the precision,
    under ``qem["mitigation"]["simulated"]``.

    The FTQC and partial-QEC estimates use the T-count after Clifford+T
    synthesis of the circuit's arbitrary-angle rotations, with total
    spectral-norm error ``synthesis_error`` split evenly across them
    (``synthesis_method`` "formula", the fitted gridsynth cost, or
    "gridsynth", which runs pygridsynth on every distinct angle); see
    ``qregime.synthesis``. The decision reserves up to ``2*synthesis_error``
    from the total FTQC failure budget and includes that bound when checking
    partial-QEC reliability. ``report["synthesis"]`` exposes the bound and
    remaining logical FTQC budget.
    ``synthesis_error=None`` uses pyzx's count instead, one T gate per
    rotation, which undercounts any circuit with rotations.

    A ``calibration`` other than the profile's own also sets the two-qubit
    error of the QEC and FTQC estimates and of the proxy: the median over its
    couplers. ``report["p_2q_source"]`` says which one was used. A calibration
    does not determine the noise model of the threshold fit; ``noise_model``
    (one of ``NOISE_MODELS``) replaces the profile's.

    ``report["warnings"]`` lists what may make the answer misleading, such as
    a circuit wider than the calibrated device.

    ``report["robustness"]`` repeats the decision with other error models: every
    fitted noise model, the 1% threshold that Azure and Qualtran use, and the
    memory published for the profile's processor, if any. ``robust`` says
    whether all choose the same regime. With your own ``measured_memory`` the check
    uses the ends of its ``suppression_interval`` instead, and ``robust`` is None
    without one. The QEM reliability is the same in every scenario.

    ``measured_memory``, a :class:`MeasuredMemory` or a name in
    ``PUBLISHED_MEMORIES``, replaces the profile's
    fitted noise model by the error suppression of a surface-code memory
    measured on the device. The two-qubit error alone does not predict that
    suppression well (research/case_studies/PUBLISHED_LAMBDA.md). It still
    sets the error of the injected magic states and the QEM simulation is
    unchanged. ``report["ftqc_noise_band"]`` keeps the fitted models.
    ``superconductor_google_willow`` uses its published memory by default;
    ``noise_model="si1000"`` gives the fitted model back, and another
    ``calibration`` does too. ``report["measured_memory_source"]`` tells.

    Dynamic circuits (mid-circuit measurement, reset, ``if``) are accepted.
    Gates are counted as if every conditional one ran. On a calibrated device
    the QEM reliability of a small circuit is that of its classical bits,
    simulated exactly; otherwise it is a proxy from the two-qubit and readout
    errors. ``report["dynamic"]`` has the counts, or None. See ``dynamic.py``.

    ``t_supply="best"`` lets partial QEC and FTQC use several factories and
    magic state cultivation; see :func:`estimate_ftqc`.

    ``report["ftqc"]["runtime_s"]`` uses ``two_qubit_gate_time_s`` if given,
    else the calibration's median two-qubit duration. It is ``None`` when
    neither exists (the Quantinuum calibrations count layers, not seconds).
    It excludes measurement, reset and ion transport, so it is optimistic.
    """
    if (isinstance(physical_qubit_budget, bool)
            or not isinstance(physical_qubit_budget, Integral)
            or physical_qubit_budget < 0):
        raise ValueError("physical_qubit_budget must be a non-negative integer")
    if isinstance(shots, bool) or not isinstance(shots, Integral) or shots <= 0:
        raise ValueError("shots must be a positive integer")
    physical_qubit_budget = int(physical_qubit_budget)
    shots = int(shots)
    reliability_target = _probability_parameter("reliability_target", reliability_target)
    if qem_success_fraction is not None:
        qem_success_fraction = _probability_parameter("qem_success_fraction", qem_success_fraction)
    if hardware not in HARDWARE_PROFILES:
        raise ValueError(f"unknown hardware profile {hardware!r}; "
                         f"choose one of {sorted(HARDWARE_PROFILES)}")
    memory_name = measured_memory if isinstance(measured_memory, str) else None
    if memory_name is not None:
        measured_memory = published_memory(memory_name)
    if measured_memory is not None and not isinstance(measured_memory, MeasuredMemory):
        raise ValueError("measured_memory must be a qregime.MeasuredMemory")
    validate_t_supply(t_supply)
    if noise_model is not None:
        if noise_model not in NOISE_MODELS:
            raise ValueError(f"noise_model must be one of {tuple(NOISE_MODELS)}, got {noise_model!r}")
        if measured_memory is not None:
            raise ValueError("give noise_model or measured_memory, not both")
    hw = HARDWARE_PROFILES[hardware]
    warnings = []
    p_2q_source = "hardware profile"
    if use_calibration and calibration is not None and calibration != hw.calibration:
        calibration = _calibration.load(calibration)
        if calibration.two_qubit_error is None:
            warnings.append(f"calibration {calibration.name} does not state every two-qubit error: "
                            f"QEC, FTQC and the proxy use the profile's {hw.p_2q:g}")
        else:
            hw = replace(hw, p_2q=calibration.two_qubit_error, error_metric="average",
                         measured_memory=None)
            p_2q_source = f"calibration {calibration.name} (median)"
            if noise_model is None and measured_memory is None:
                warnings.append(f"noise model {hw.noise_model} comes from the hardware profile, "
                                f"not from calibration {calibration.name}; set noise_model if the "
                                "device is of another kind")
    if memory_name is not None and memory_name != hw.measured_memory:
        warnings.append(f"the {memory_name} memory was not measured on the processor of "
                        f"profile {hardware}")
    memory_source = None if measured_memory is None else "argument"
    if noise_model is not None:
        hw = replace(hw, noise_model=noise_model)
    elif measured_memory is None and hw.use_measured_memory and hw.measured_memory:
        measured_memory = published_memory(hw.measured_memory)
        memory_source = f"hardware profile ({hw.measured_memory})"
    calibration = calibration if calibration is not None else hw.calibration
    if two_qubit_gate_time_s is not None:
        two_qubit_gate_time_s = _finite_real("two_qubit_gate_time_s", two_qubit_gate_time_s)
        if two_qubit_gate_time_s <= 0:
            raise ValueError("two_qubit_gate_time_s must be positive")
    elif calibration is not None:
        two_qubit_gate_time_s = _calibration.load(calibration).two_qubit_gate_time_s
    with _gate_only_qasm(qasm_path, allow_dynamic=True) as (path, found):
        calibrated = None
        if qem_success_fraction is None and use_calibration:
            from . import dynamic as _dynamic
            calibrated = (_dynamic.success_fraction(found[0], calibration) if calibration and found
                          else _calibration.success_fraction(path, calibration) if calibration
                          else {"available": False,
                                "reason": f"no calibration for profile {hardware!r}"})
            if calibration and not found and not calibrated["available"]:
                calibrated["estimate"] = _calibration.error_budget(path, calibration)
        report = _decide_regime(path, hw, physical_qubit_budget, reliability_target,
                                qem_success_fraction, shots, calibrated,
                                synthesis_error, synthesis_method, two_qubit_gate_time_s,
                                measured_memory, t_supply, memory_source=memory_source,
                                dynamic=found and found[1],
                                readout_error=_mean_readout_error(calibration)
                                if use_calibration else None)
        if simulate_mitigation:
            report["qem"]["mitigation"]["simulated"] = (
                {"available": False, "reason": "not supported for dynamic circuits"} if found
                else simulate_zne(path, calibration) if calibration
                else {"available": False, "reason": f"no calibration for profile {hardware!r}"})
    report["qasm_path"] = qasm_path
    report["p_2q_source"] = p_2q_source
    report["warnings"] = warnings + _decision_warnings(report, calibration)
    return report


def _regime_name(chosen: str) -> str:
    return "GAP" if chosen.startswith("GAP") else chosen


def _robustness(hw, regime: str, measured_memory, decide) -> dict:
    """The decision under other error models. ``decide`` maps a model to the
    output of ``compare_regimes``; ``measured_memory`` is the caller's own."""
    if measured_memory is None:
        models = {name: name for name in (*NOISE_MODELS, *REFERENCE_FITS)}
        if hw.measured_memory:
            models.update(_memory_range(f"measured:{hw.measured_memory}",
                                        published_memory(hw.measured_memory)))
    else:
        models = _memory_range("measured", measured_memory)
    scenarios = {}
    for name, model in models.items():
        c = decide(model)
        scenarios[name] = {"regime": _regime_name(c["chosen_regime"]),
                           "cost_physical_qubits": c["chosen_cost_qubits"]}

    # the code distance may change without changing the regime
    kind = regime.split(" ")[0]
    agree = sum(s["regime"].split(" ")[0] == kind for s in scenarios.values())
    return {"robust": agree == len(scenarios) if len(scenarios) > 1 else None,
            "agree": agree, "total": len(scenarios), "scenarios": scenarios}


def _memory_range(name: str, memory: MeasuredMemory) -> dict:
    """The memory and, if its uncertainty is known, both ends of the interval."""
    ends = zip(("low", "high"), memory.suppression_interval or ())
    return {name: memory,
            **{f"{name}_{end}": replace(memory, suppression=value, suppression_interval=None)
               for end, value in ends}}


def _decision_warnings(report: dict, calibration) -> list:
    warnings = []
    prof = report["profile"]
    if calibration is not None:
        device = _calibration.load(calibration)
        if prof["num_qubits"] > device.num_qubits:
            warnings.append(f"the circuit has {prof['num_qubits']} qubits and the calibrated device "
                            f"{device.name} has {device.num_qubits}: QEM cannot run on it as is")
    qec_available = report["partial_qec"]["feasible"] or report["ftqc"]["cost_qubits"] is not None
    if qec_available and prof["two_qubit_count"] > report["synthesis"]["tcount"]:
        warnings.append(f"QEC and FTQC count time by T gates only: the {prof['two_qubit_count']} "
                        "two-qubit gates are assumed absorbed into the logical measurements. "
                        "If they run as gates, the cost and the logical error are higher")
    return warnings


def _mean_readout_error(calibration) -> Optional[float]:
    if calibration is None:
        return None
    cal = _calibration.load(calibration)
    return (sum(cal.p01) + sum(cal.p10)) / (2 * cal.num_qubits)


def _decide_regime(qasm_path, hw, physical_qubit_budget, reliability_target,
                   qem_success_fraction, shots, calibrated=None,
                   synthesis_error=DEFAULT_SYNTHESIS_ERROR, synthesis_method="formula",
                   two_qubit_gate_time_s=None, measured_memory=None,
                   t_supply="distillation", dynamic=None, readout_error=None, memory_source=None):
    prof, circuit = profile_circuit_and_parse(qasm_path)
    mid_circuit = 0
    if dynamic:
        prof.update(final_state_entanglement_fraction=None, dynamic=dynamic)
        mid_circuit = dynamic["mid_circuit_measurements"] + dynamic["resets"]
    if synthesis_error is None:
        synthesis = {"tcount": prof["tcount"], "method": "none (pyzx count, one T per rotation)",
                     "exact_t": prof["exact_tcount"], "rotations": prof["rotation_count"],
                     "pyzx_tcount": prof["tcount"], "count_kind": "proxy"}
    else:
        synthesis = synthesized_tcount(
            circuit, synthesis_error, synthesis_method,
            classified=None if synthesis_method == "gridsynth" else
            {"exact_t": prof["exact_tcount"], "rotations": prof["rotation_count"],
             "rotation_phases": []})
    ftqc_tcount = synthesis["tcount"]
    # A spectral-norm unitary error epsilon changes any output probability by
    # at most 2*epsilon. Reserve that part of the total failure budget for
    # synthesis before estimating logical-code resources.
    synthesis_failure_bound = (
        2.0 * float(synthesis.get("synthesis_error", 0.0))
        if synthesis.get("rotations", 0) else 0.0
    )
    logical_error_budget = DEFAULT_FTQC_ERROR_BUDGET - synthesis_failure_bound
    synthesis["outcome_error_bound"] = synthesis_failure_bound
    synthesis["ftqc_logical_error_budget"] = max(0.0, logical_error_budget)

    proxy = (1 - hw.p_depolarizing) ** prof["two_qubit_count"]
    zne_asymptote = 0.0     # success probability of random bitstrings
    if qem_success_fraction is not None:
        qem_source = "user_supplied"
    elif calibrated is not None and calibrated["available"]:
        qem_success_fraction = calibrated["success_fraction"]
        if calibrated.get("metric") == "output_distribution":
            zne_asymptote = calibrated["output_support_fraction"]
        metric = ("output distribution" if calibrated.get("metric", "output_distribution") == "output_distribution"
                  else "mirror estimate")
        engine = calibrated.get("engine", "exact density matrix")
        if "standard_error" in calibrated:
            engine += f", +/-{calibrated['standard_error']:.3f}"
        qem_source = (f"calibrated_simulation ({calibrated['device_model'].split(' ')[0]}: "
                      f"native gates, idle and readout errors; {metric}; {engine})")
        if calibrated["not_specified"]:
            qem_source += ("; the calibration does not specify "
                           f"{', '.join(calibrated['not_specified'])}: assumed ideal")
    elif dynamic:
        qem_success_fraction = proxy * (1 - (readout_error or 0.0)) ** mid_circuit
        qem_source = ("analytic_proxy (1-p_2q)^two_qubit_count"
                      + (" x (1-p_readout)^mid_circuit_measurements" if readout_error is not None else
                         ", without measurement errors")
                      + "; every conditional gate counted"
                      + (f"; not simulated: {calibrated['reason']}" if calibrated else ""))
    elif prof["num_qubits"] <= MAX_QUBITS_FOR_SIMULATION:
        sim = simulate_expectation(qasm_path, hw, shots=shots, verbose=False)
        support_fraction = (sim["ideal_support_size"] / 2 ** prof["num_qubits"]
                            if sim is not None else None)
        if sim is None:
            qem_success_fraction = proxy
            qem_source = ("analytic_proxy (1-p_2q)^two_qubit_count; noisy simulation "
                          "too large without qiskit-aer")
        elif support_fraction <= MAX_INFORMATIVE_SUPPORT_FRACTION:
            qem_success_fraction = sim["success_fraction_measured"]
            zne_asymptote = support_fraction
            qem_source = {"qiskit-aer": f"noisy_simulation ({shots} shots)",
                          "exact density matrix": "noisy_simulation (exact density matrix)",
                          "numpy trajectories": f"noisy_simulation ({shots} trajectories)",
                          }[sim["engine"]]
        else:
            # When the ideal output covers (nearly) every bitstring -- as for
            # QAOA, QFT on superposed inputs, VQE ansatze -- noise can leave
            # much of the output distribution in place, or all of it if it is
            # uniform, so comparing distributions says little about the noise.
            qem_success_fraction = proxy
            qem_source = (f"analytic_proxy (1-p_2q)^two_qubit_count; noisy simulation "
                          f"not used: ideal output support covers {support_fraction:.0%} "
                          f"of all bitstrings, so it cannot detect errors")
    elif calibrated is not None and calibrated.get("estimate", {}).get("available"):
        estimate = calibrated["estimate"]
        qem_success_fraction = estimate["success_fraction"]
        left_out = estimate["not_specified"] + (
            ["coherent errors"] if estimate["coherent_errors_left_out"] else [])
        qem_source = (f"error_budget_estimate ({estimate['device_model'].split(' ')[0]}: probability of no "
                      "gate, idle or readout error; usually below the simulated value"
                      + (f"; left out: {', '.join(left_out)}" if left_out else "") + ")")
    else:
        qem_success_fraction = proxy
        qem_source = "analytic_proxy (1-p_2q)^two_qubit_count"
        if calibrated is not None and "estimate" in calibrated:
            qem_source += f"; no estimate from the calibration: {calibrated['estimate']['reason']}"

    raw = decide_regime_formal(
        qasm_path, tcount=ftqc_tcount, num_qubits=prof["num_qubits"],
        p_phys=hw.p_depolarizing, qem_success_fraction=qem_success_fraction,
        reliability_target=reliability_target,
        physical_qubit_budget=physical_qubit_budget,
        verbose=False, profile=prof, noise_model=measured_memory or hw.noise_model, circuit=circuit,
        t_supply=t_supply, mid_circuit_measurements=mid_circuit,
        synthesis_failure_bound=synthesis_failure_bound)

    regime = _regime_name(raw["chosen_regime"])
    robustness = _robustness(
        hw, regime, measured_memory if memory_source == "argument" else None,
        lambda model: compare_regimes(
            prof["num_qubits"], ftqc_tcount, hw.p_depolarizing, qem_success_fraction,
            reliability_target, physical_qubit_budget,
            synthesis_failure_bound=synthesis_failure_bound, noise_model=model,
            t_supply=t_supply, mid_circuit_measurements=mid_circuit))

    gap = raw["gap_report"]

    partial = raw["partial_qec"]
    partial_ok = bool(partial.get("feasible"))

    if logical_error_budget > 0:
        band = estimate_ftqc_band(
            prof["num_qubits"], ftqc_tcount, hw.p_depolarizing, error_budget=logical_error_budget,
            two_qubit_gate_time_s=two_qubit_gate_time_s or DEFAULT_TWO_QUBIT_GATE_TIME_S,
            t_supply=t_supply, mid_circuit_measurements=mid_circuit)
        if two_qubit_gate_time_s is None:
            for model in band["per_model"].values():
                model["runtime_s"] = None  # no device duration: do not report the generic one
    else:
        band = _infeasible_ftqc_band(hw.p_depolarizing, "synthesis error bound exhausts the FTQC error budget")

    ftqc = raw.get("ftqc_estimate", {})
    rounds = ftqc.get("total_qec_rounds")
    runtime_s = (rounds * GATE_STEPS_PER_QEC_CYCLE * two_qubit_gate_time_s
                 if rounds is not None and two_qubit_gate_time_s is not None else None)

    return {
        "qasm_path": qasm_path,
        "hardware": hw.name,
        "p_2q": hw.p_2q,
        "p_2q_depolarizing": hw.p_depolarizing,
        "noise_model": "measured" if measured_memory else hw.noise_model,
        "measured_memory": asdict(measured_memory) if measured_memory else None,
        "measured_memory_source": memory_source,
        "dynamic": dynamic,
        "regime": regime,
        "cost_physical_qubits": raw["chosen_cost_qubits"],
        "qem": {"cost_qubits": raw["cost_qem_qubits"],
                "reliability": qem_success_fraction,
                "reliability_source": qem_source,
                "reliability_metric": _qem_reliability_metric(qem_source),
                "fits_budget": raw["cost_qem_qubits"] <= physical_qubit_budget,
                "meets_target": raw["qem_meets_target"],
                "mitigation": zne_sampling_cost(qem_success_fraction, asymptote=zne_asymptote),
                "calibration": calibrated},
        "ftqc": {"cost_qubits": raw["cost_ftqc_qubits"],
                 "fits_budget": raw["ftqc_feasible_in_budget"],
                 "meets_target": raw["ftqc_meets_target"],
                 "infeasible_reason": raw["ftqc_infeasible_reason"],
                 "factory_protocol": ftqc.get("factoryProtocol"),
                 "runtime_s": runtime_s,
                 "two_qubit_gate_time_s": two_qubit_gate_time_s},
        "t_supply": t_supply,
        "physical_qubit_budget": physical_qubit_budget,
        "reliability_target": reliability_target,
        "gap": gap,
        "classical_shortcut_advisory": raw["classical_shortcut_advisory"],
        "partial_qec": {
            "feasible": partial_ok,
            "code_distance": partial["chosen_d"] if partial_ok else None,
            "cost_qubits": partial["cost_qubits"] if partial_ok else None,
            "reliability": partial["reliability"] if partial_ok else None,
            "factory_protocol": partial["factory_protocol"] if partial_ok else None},
        "ftqc_noise_band": band,
        "robustness": robustness,
        "synthesis": synthesis,
        "profile": prof,
    }


def estimate_zne_cost(reliability: float, precision: float = 0.01,
                      scale_factors=(1, 2, 3)) -> dict:
    """Shots that exponential zero-noise extrapolation needs to recover the
    ideal value to ``precision`` from an unmitigated success fraction
    ``reliability``. Assumes unbiased (exponential) decay, the best case for
    ZNE; bias from non-exponential hardware noise is not modelled."""
    return zne_sampling_cost(reliability, precision, scale_factors)


def analyze(qasm_path: str, hardware: str = "superconductor_ibm",
            simulate: bool = False, shots: int = 150) -> dict:
    """Full consolidated report: profile, recommendations, structural
    feasibility on the hardware's connectivity, and FTQC estimates with and
    without qubit reuse. With ``simulate=True`` it also runs the noisy
    simulation (only practical up to ~20 qubits)."""
    with _gate_only_qasm(qasm_path) as (path, _):
        return analyze_circuit(path, hardware, verbose=False,
                               simulate=simulate, shots=shots)


__all__ = [
    "profile", "recommend", "estimate_ftqc", "best_within_budget",
    "decide_regime", "analyze", "HARDWARE_PROFILES", "HardwareProfile", "MeasuredMemory",
    "MAX_QUBITS_FOR_SIMULATION", "NOISE_MODELS", "PUBLISHED_MEMORIES", "published_memory", "estimate_ftqc_band", "estimate_zne_cost",
]
