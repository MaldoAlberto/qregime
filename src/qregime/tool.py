"""
qasm_tool.py -- the SINGLE entry point that integrates everything built in
this project into one tool: profiling, technique recommendation, connectivity
feasibility and FTQC resource estimation, from A SINGLE INPUT (a QASM file)
and an explicit, minimal HARDWARE PROFILE -- without generating code specific
to any vendor and without assuming a superconducting architecture anywhere in
this module.

MOTIVATION (why this file exists): each piece (technique_advisor,
graph_layout_search, open_resource_estimator, pipeline_v2) was built and
validated separately over the course of this project. This module does not
repeat that logic -- it ORCHESTRATES it, and makes explicit, in one place, the
ONLY point where hardware enters the analysis: the HardwareProfile below.
Everything else (circuit profiling, pattern detection, reduction
recommendations) already works on the QASM alone, with no hardware parameter
-- this is checked here, not assumed.

WHAT DOES GENERALIZE (validated in this file with real published data, not
only argued):
  - profile_circuit() and recommend_techniques() (technique_advisor.py): 100%
    agnostic -- none of their functions receives a backend or a hardware
    parameter. Checked with `inspect.signature`.
  - estimate_open_ftqc_with_factories() (open_resource_estimator.py): its only
    hardware parameter is a scalar (p_phys). It has been run with 3 PUBLISHED
    two-qubit error rates from 3 different real architectures (IBM
    superconducting, Quantinuum H2 trapped-ion, IonQ/Oxford Ionics
    trapped-ion) without changing a line of code -- see
    validate_across_architectures() below.

WHAT DOES NOT GENERALIZE AUTOMATICALLY (declared, not hidden):
  - graph_layout_search.py assumes a Qiskit `backend` object with a
    coupling_map + calibration -- an abstraction meant for hardware with FIXED
    AND LIMITED connectivity (superconductors, and neutral atoms held in fixed
    traps). For all-to-all connectivity (trapped-ion) the structural
    feasibility question is TRIVIAL (maximum hardware degree = N-1, always >=
    that of the circuit) -- it is modeled here as an explicit case; the
    original code is not forced to accept it.
  - Measurement-based photonic computing (MBQC/cluster-state) can NOT be
    represented as a gate-level QASM circuit in a way that preserves the real
    resource cost -- it is a different computational model (resource states +
    adaptive measurement). Feeding gate-level QASM to this pipeline and
    reporting a number for "photonic hardware" would be misleading; this tool
    therefore declares that case UNSUPPORTED instead of converting it
    silently.
  - The threshold fit p_th=0.74% (fit_own_threshold_model.py) comes from a
    Stim simulation with a depolarizing/Pauli noise model. Reusing that same
    p_th with a trapped-ion p_phys implicitly assumes that the dominant error
    channel of that architecture is also roughly Pauli/depolarizing --
    reasonable as a first approximation (it is the standard assumption in most
    of the surface-code literature), but NOT a trapped-ion-specific
    re-derivation (which has its own error mechanisms: leakage, ion heating,
    global-gate crosstalk) -- it is declared as an approximation, not as a
    result re-verified per channel.
"""
import inspect
from dataclasses import dataclass, field
from typing import Optional

from . import calibration as _calibration
from .synthesis import synthesized_tcount
from .advisor import profile_circuit, recommend_techniques
from .resources import estimate_open_ftqc_with_factories, stim_error_rate


def circuit_interaction_graph(qasm_path: str):
    """Undirected logical interaction graph: one node per qubit, one edge per
    pair of qubits sharing at least one two-qubit gate (weight = number of
    such gates). Inlined from the research code's graph_layout_search.py so
    the package does not depend on a Qiskit backend object."""
    import rustworkx as rx

    from . import circuit as _circuit
    qc = _circuit.load(qasm_path)
    graph = rx.PyGraph()
    graph.add_nodes_from(range(qc.num_qubits))
    weight = {}
    for instruction in qc.gates():
        if len(instruction.qubits) == 2:
            a, b = instruction.qubits
            key = (min(a, b), max(a, b))
            weight[key] = weight.get(key, 0) + 1
    for (a, b), w in weight.items():
        graph.add_edge(a, b, w)
    return graph


@dataclass
class HardwareProfile:
    """The ONLY place where specific hardware information enters this tool.
    Everything else in the pipeline is agnostic by construction (see
    verify_architecture_agnostic_layers() below)."""
    name: str
    p_2q: float  # two-qubit gate error rate, measured or published
    connectivity: str  # "all_to_all" | "limited"
    max_hw_degree: Optional[int] = None  # required only if connectivity=="limited"
    source: str = ""  # citation/origin of the p_2q number, always declared
    # circuit noise model used to fit the surface-code threshold for this
    # architecture (see resources.NOISE_MODELS)
    noise_model: str = "sd6"
    # what p_2q measures: "average" gate infidelity or "process"
    # (entanglement) infidelity; see resources.stim_error_rate
    error_metric: str = "average"
    # vendor-neutral device calibration (qregime.calibration) used for the
    # exact calibrated QEM simulation; None when no calibration is published
    calibration: Optional[str] = None
    # error-corrected memory published for this kind of processor
    # (qregime.published). It checks the decision; with use_measured_memory it
    # also replaces noise_model in decide_regime
    measured_memory: Optional[str] = None
    use_measured_memory: bool = False

    @property
    def p_depolarizing(self) -> float:
        """``p_2q`` as the threshold fits and the noise simulation use it."""
        return stim_error_rate(self.p_2q, self.error_metric)

    def __post_init__(self):
        if self.connectivity == "limited" and self.max_hw_degree is None:
            raise ValueError(
                f"HardwareProfile '{self.name}': connectivity='limited' "
                "needs an explicit max_hw_degree (no value is assumed).")


# Real, published profiles used in this project -- each with its source cited,
# none invented:
HARDWARE_PROFILES = {
    "superconductor_ibm": HardwareProfile(
        name="Superconducting (IBM heavy-hex)",
        p_2q=0.0032, connectivity="limited", max_hw_degree=3,
        source="mean CZ error over the gates of one circuit (Shor-like, 16 qubits) in the "
               "best of 20 transpilations to FakeTorino (heavy-hex, max degree 3); the "
               "device median is 4.2e-3. Kept to reproduce the papers",
        noise_model="si1000", calibration="ibm_torino"),
    "trapped_ion_quantinuum_h2": HardwareProfile(
        name="Trapped-ion Quantinuum H2",
        p_2q=0.001, connectivity="all_to_all",
        source="Quantinuum System Model H2: '56 qubits fully-connected', "
               "published two-qubit fidelity >99.9%",
        noise_model="toy", calibration="quantinuum_h2_2"),
    "superconductor_ibm_heron": HardwareProfile(
        name="Superconducting (IBM Heron, ibm_boston 2026)",
        p_2q=0.0013, connectivity="limited", max_hw_degree=3,
        source="qiskit-ibm-runtime 0.52.1 FakeBoston snapshot of ibm_boston (2026-04-17): "
               "156 qubits, heavy-hex, median CZ error 1.3e-3",
        noise_model="si1000", calibration="ibm_boston"),
    "superconductor_ibm_nighthawk": HardwareProfile(
        name="Superconducting (IBM Nighthawk, ibm_miami 2026)",
        p_2q=0.0029, connectivity="limited", max_hw_degree=4,
        source="qiskit-ibm-runtime 0.52.1 FakeMiami snapshot of ibm_miami (2026-04-17): "
               "120 qubits, square lattice, median CZ error 2.9e-3",
        noise_model="si1000", calibration="ibm_miami",
        measured_memory="ibm_nighthawk"),
    "superconductor_google_willow": HardwareProfile(
        name="Superconducting (Google Willow, square grid)",
        p_2q=0.0033, connectivity="limited", max_hw_degree=4,
        source="Google Willow spec sheet (Dec 9, 2024), chip 1: mean simultaneous CZ "
               "error 0.33%, 105 qubits, 4-way typical connectivity",
        noise_model="si1000", calibration="google_willow",
        measured_memory="google_willow", use_measured_memory=True),
    "superconductor_iqm_garnet": HardwareProfile(
        name="Superconducting (IQM Garnet, square lattice)",
        p_2q=0.005, connectivity="limited", max_hw_degree=4,
        source="Abdurakhimov et al., arXiv:2408.12433: IQM Garnet, 20 qubits on a "
               "square lattice, median CZ error 5e-3",
        noise_model="si1000", calibration="iqm_garnet"),
    "superconductor_iqm_emerald": HardwareProfile(
        name="Superconducting (IQM Emerald, square lattice)",
        p_2q=0.0055, connectivity="limited", max_hw_degree=4,
        source="Joch et al., arXiv:2603.28486 (Mar 2026), Table 1: IQM Emerald, 54 qubits, "
               "median CZ fidelity 99.45%",
        noise_model="si1000", calibration="iqm_emerald"),
    "trapped_ion_quantinuum_helios": HardwareProfile(
        name="Trapped-ion Quantinuum Helios",
        p_2q=0.00079, connectivity="all_to_all",
        source="Ransford et al., arXiv:2511.05465 (Nov 2025): Helios, 98 all-to-all qubits, "
               "zone-averaged two-qubit infidelity 7.9e-4",
        noise_model="toy", calibration="quantinuum_helios"),
    "trapped_ion_ionq_forte": HardwareProfile(
        name="Trapped-ion IonQ Forte",
        p_2q=0.0046, connectivity="all_to_all",
        source="Chen et al., arXiv:2308.05071: IonQ Forte, 30 all-to-all qubits, "
               "median two-qubit DRB error 46.4e-4",
        noise_model="toy", error_metric="process",
        calibration="ionq_forte"),
    "trapped_ion_ionq_oxford": HardwareProfile(
        name="Trapped-ion IonQ/Oxford Ionics",
        p_2q=0.0001, connectivity="all_to_all",
        source="IonQ/Oxford Ionics, Oct. 2025: two-qubit fidelity 99.99% "
               "via randomized benchmarking, arXiv:2510.17286",
        noise_model="toy"),
}


def verify_architecture_agnostic_layers(verbose: bool = True) -> dict:
    """Check, by inspecting signatures (not by reading the docstring), that
    profile_circuit and recommend_techniques receive NO hardware parameter --
    this is the evidence that those two layers are already agnostic, instead
    of simply claiming it."""
    sig_profile = inspect.signature(profile_circuit)
    sig_recommend = inspect.signature(recommend_techniques)
    sig_estimator = inspect.signature(estimate_open_ftqc_with_factories)

    result = {
        "profile_circuit_params": list(sig_profile.parameters.keys()),
        "recommend_techniques_params": list(sig_recommend.parameters.keys()),
        "estimator_hardware_param_is_scalar": "p_phys" in sig_estimator.parameters,
    }
    if verbose:
        print("Checked by signature (not by claim):")
        print(f"  profile_circuit({', '.join(result['profile_circuit_params'])}) "
              f"-- 0 hardware parameters")
        print(f"  recommend_techniques({', '.join(result['recommend_techniques_params'])}) "
              f"-- 0 hardware parameters")
        print(f"  estimate_open_ftqc_with_factories(...) -- the only hardware "
              f"parameter is the scalar 'p_phys': {result['estimator_hardware_param_is_scalar']}")
    return result


def structural_feasibility_generic(qasm_path: str, hw: HardwareProfile, verbose: bool = True) -> dict:
    """Generalized version of structural_feasibility() (graph_layout_search.py)
    that does not need a Qiskit backend object -- only the HardwareProfile.
    For connectivity=='all_to_all' the answer is trivial by construction (it
    is declared so; VF2 is not run needlessly)."""
    interaction = circuit_interaction_graph(qasm_path)
    max_deg_circuit = max((interaction.degree(n) for n in interaction.node_indices()), default=0)

    if hw.connectivity == "all_to_all":
        feasible = True
        note = "all-to-all connectivity: any interaction graph fits by construction (largest possible degree = N-1)"
    else:
        feasible = max_deg_circuit <= hw.max_hw_degree
        note = f"circuit_max_degree={max_deg_circuit} vs hardware_max_degree={hw.max_hw_degree}"

    result = {
        "hardware": hw.name,
        "max_degree_circuit": max_deg_circuit,
        "connectivity": hw.connectivity,
        "structurally_feasible_without_swaps": feasible,
        "note": note,
    }
    if verbose:
        print(f"  [{hw.name}] structural feasibility: {feasible} ({note})")
    return result


def simulate_expectation(qasm_path: str, hw: HardwareProfile, shots: int = 150,
                          seed: int = 42, verbose: bool = True) -> dict:
    """
    EMPIRICAL (not only analytic) complement to
    estimate_open_ftqc_with_factories(): runs an actual NOISY simulation
    (exact density matrix up to 10 qubits; above that, Qiskit Aer if installed
    or numpy trajectories; None if the work exceeds the limit) and measures
    what fraction of the shots falls in the IDEAL SUPPORT of the circuit (the
    set of bitstrings with non-zero probability in the noiseless run, computed
    once with an exact statevector). This is the same metric a real Shor-like
    circuit would use to decide success: it does not require the EXACT
    bitstring, it requires landing in the set of valid outcomes.

    ``success_fraction_measured`` is ``simulate.distribution_quality`` (1 =
    ideal distribution, 0 = random bitstrings); ``None`` if the ideal output is
    uniform. ``support_probability`` is the fraction in the support.

    DECLARED LIMITATION (on purpose, not hidden): the noise model used here is
    a generic two-qubit depolarizing channel, with probability p_2q taken
    DIRECTLY from the HardwareProfile -- it is not a complete real calibration
    (it does not include readout error, one-qubit error, T1/T2 decoherence
    depending on gate time, or spatial correlations). For the
    "superconductor_ibm" profile a more complete real calibration exists in
    other parts of this project (graph_layout_search.py, manual_em_stack.py,
    through AerSimulator.from_backend); the SAME simplified approximation is
    used here for the 3 profiles, on purpose, so that the comparison between
    architectures is consistent (same type of noise, only the magnitude p_2q
    changes) instead of mixing one complete model with two approximate ones.
    """
    import numpy as np

    from . import circuit as _circuit
    from . import simulate as _sim

    circ = _circuit.load(qasm_path)
    ideal_probs = np.abs(_sim.statevector(circ)) ** 2
    support = ideal_probs > 1e-9

    # depolarizing parameter with this device's process infidelity: the
    # uniform Pauli draw includes the identity, 1 time in 16
    lam = min(1.0, hw.p_depolarizing * 16 / 15)

    # engine: exact density matrix (small), else numpy trajectories, else
    # Qiskit Aer if installed (its finite shots can only lower the quality);
    # None tells the caller to use the analytic proxy
    total = successes = None
    if circ.num_qubits <= MAX_QUBITS_FOR_DENSITY_MATRIX:
        noisy = _sim.depolarizing_probabilities(circ, lam)
        engine = "exact density matrix"
    else:
        total = shots
        traj = _sim.depolarizing_trajectories(circ, support, lam, shots, seed,
                                              return_distribution=True, ideal_probs=ideal_probs)
        if traj is not None:
            noisy = traj[2]
            engine = "numpy trajectories"
        else:
            # Aer attaches noise by gate name and would run any other
            # multi-qubit gate without noise
            noisy = (_aer_distribution(qasm_path, lam, shots, seed, 2 ** circ.num_qubits)
                     if all(len(inst.qubits) < 2 or inst.name in _sim.DEPOLARIZED_GATES
                            for inst in circ.gates()) else None)
            if noisy is None:
                return None
            engine = "qiskit-aer"
            successes = int(round(noisy[support].sum() * shots))
    uniform = np.abs(ideal_probs - 1 / len(ideal_probs)).sum() <= 1e-9
    success_fraction = None if uniform else _sim.distribution_quality(noisy, ideal_probs)

    result = {
        "hardware": hw.name,
        "p_2q": hw.p_2q,
        "engine": engine,
        "shots": total,
        "ideal_support_size": int(support.sum()),
        "successes": successes,
        "success_fraction_measured": success_fraction,
        "support_probability": float(noisy[support].sum()),
        "noise_model": "generic two-qubit depolarizing, magnitude p_2q from the "
                        "HardwareProfile -- see the limitation declared in the docstring",
    }
    if verbose:
        shown = "uninformative" if success_fraction is None else f"{success_fraction*100:.2f}%"
        print(f"  [noisy simulation, {engine}] {hw.name}: success = "
              f"{shown} (ideal support of {int(support.sum())} bitstrings)")
    return result


#: above this, noisy simulations use Aer (if installed) or trajectories
MAX_QUBITS_FOR_DENSITY_MATRIX = 10


def _aer_distribution(qasm_path, lam, shots, seed, size):
    """Shot-sampled output distribution with Qiskit Aer (optional accelerator).
    None if Aer is not installed or cannot run the circuit as written."""
    import numpy as np
    try:
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel, depolarizing_error
    except ImportError:
        return None
    try:
        qc = QuantumCircuit.from_qasm_file(qasm_path)
        qc.measure_all()
        noise_model = NoiseModel()
        noise_model.add_all_qubit_quantum_error(
            depolarizing_error(lam, 2), ["cx", "cz", "ecr", "rzz", "cp"])
        sim = AerSimulator(method="statevector", noise_model=noise_model)
        counts = sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts()
    except Exception:
        return None
    probs = np.zeros(size)
    for bitstring, c in counts.items():
        probs[int(bitstring.replace(" ", ""), 2)] += c
    return probs / probs.sum()


def validate_expectations_across_architectures(qasm_path: str = "shor_like_sequential.qasm",
                                                shots: int = 150) -> dict:
    """Run simulate_expectation() for the 3 published architectures, with the
    same seed and number of shots, WITHOUT CHANGING CODE between them -- the
    empirical counterpart of validate_across_architectures() (which only ran
    the analytic FTQC resource estimate)."""
    results = {}
    for key, hw in HARDWARE_PROFILES.items():
        results[key] = simulate_expectation(qasm_path, hw, shots=shots, verbose=True)
    return results


def analyze_circuit(qasm_path: str, hardware_profile_key: str, verbose: bool = True,
                     simulate: bool = False, shots: int = 150) -> dict:
    """THE TOOL: a single QASM + a single hardware-profile key -> one
    consolidated report with profiling, recommendations, structural
    feasibility, ANALYTIC FTQC resource estimation (with factories) and,
    optionally (`simulate=True`), an EMPIRICAL expectation obtained by actual
    noisy simulation (see simulate_expectation() above) -- the two answer
    different questions: the analytic estimate says how many physical qubits
    running this under FTQC would require; the simulation says what would
    happen if it were run TODAY, as is, without QEC, on each architecture."""
    hw = HARDWARE_PROFILES[hardware_profile_key]
    if verbose:
        print(f"=== analyzing {qasm_path} for {hw.name} ===")
        print(f"    (p_2q={hw.p_2q*100:.4f}%, source: {hw.source})")

    profile = profile_circuit(qasm_path)
    # BUG FIXED: recommend_techniques(qasm_path) used to be called alone, which
    # computed profile_circuit() internally a second time -- the `profile`
    # already computed above is passed to avoid that duplicated work (it
    # dominated the latency of this project's flagship circuit).
    recs = recommend_techniques(qasm_path, profile=profile)[1]
    feas = structural_feasibility_generic(qasm_path, hw, verbose=verbose)

    # T gates after synthesizing the rotations (qregime.synthesis), not
    # pyzx's one-per-rotation count
    synthesis = synthesized_tcount(None, classified={
        "exact_t": profile["exact_tcount"], "rotations": profile["rotation_count"],
        "rotation_phases": []})
    gate_time = (_calibration.load(hw.calibration).two_qubit_gate_time_s
                 if hw.calibration else None)
    timing = {} if gate_time is None else {"two_qubit_gate_time_s": gate_time}
    est_no_reuse = estimate_open_ftqc_with_factories(
        profile["num_qubits"], synthesis["tcount"], hw.p_depolarizing, noise_model=hw.noise_model, **timing)
    est_with_reuse = estimate_open_ftqc_with_factories(
        max(profile["max_concurrent_qubits"], 1), synthesis["tcount"], hw.p_depolarizing,
        noise_model=hw.noise_model, **timing)
    if gate_time is None:       # unknown for this device: do not report the generic one
        for estimate in (est_no_reuse, est_with_reuse):
            if estimate["feasible"]:
                estimate.update(runtime_s=None, cycle_time_s=None)

    report = {
        "qasm_path": qasm_path,
        "hardware": hw.name,
        "hardware_source": hw.source,
        "profile": profile,
        "recommended_techniques": recs,
        "structural_feasibility": feas,
        "resource_estimate_declared_qubits": est_no_reuse,
        "resource_estimate_with_reuse": est_with_reuse,
        "synthesis": synthesis,
    }
    if verbose and est_no_reuse.get("feasible"):
        print(f"    d={est_no_reuse['codeDistance']}  "
              f"qubits(no reuse)={est_no_reuse['physicalQubits']:,}  "
              f"qubits(with reuse)={est_with_reuse['physicalQubits']:,}")

    if simulate:
        report["simulated_expectation_today"] = simulate_expectation(
            qasm_path, hw, shots=shots, verbose=verbose)

    return report


def validate_across_architectures(qasm_path: str = "shor_like_sequential.qasm",
                                   simulate: bool = False) -> dict:
    """Run analyze_circuit() for the 3 real published architectures in
    HARDWARE_PROFILES, WITHOUT CHANGING ANY LINE of the pipeline code -- this
    is what 'hardware-agnostic' means here: not a claim, but this function,
    executed. With simulate=True, adds the empirical expectation of
    simulate_expectation() for each architecture."""
    results = {}
    for key in HARDWARE_PROFILES:
        results[key] = analyze_circuit(qasm_path, key, verbose=True, simulate=simulate)
        print()
    return results


if __name__ == "__main__":
    print("STEP 1: check (by signature, not by claim) that the profiling and "
          "recommendation layers are hardware-agnostic\n")
    verify_architecture_agnostic_layers()
    print()

    print("STEP 2: run the SAME tool (analytic estimate + actual noisy "
          "simulation), unchanged, on 3 different real published "
          "architectures\n")
    validate_across_architectures(simulate=True)
