"""Data of the demo page: qregime decisions and the saved hardware validation runs.

    python examples/demos/make_data.py      # writes data.json next to this file

Nothing is sent to a quantum computer. The measured values come from
research/hardware_validation/runs.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import qregime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CIRCUITS = ["vqe_ansatz", "qft10", "grover", "qaoa_farm", "adder8"]
HARDWARE = ["superconductor_ibm_heron", "superconductor_ibm_nighthawk", "superconductor_iqm_emerald",
            "trapped_ion_ionq_forte", "trapped_ion_quantinuum_h2", "trapped_ion_quantinuum_helios"]
BUDGETS = [1_000, 10_000, 100_000, 1_000_000]
RUNS = ["ibm_kingston-20261231T1537", "ibm_fez-20261231T1548"]


def decide(job):
    circuit, hardware = job
    path = os.path.join(ROOT, "examples", "circuits", circuit + ".qasm")
    by_budget = []
    for budget in BUDGETS:
        r = qregime.decide_regime(path, hardware=hardware, physical_qubit_budget=budget,
                                  reliability_target=0.5)
        by_budget.append({"budget": budget, "regime": r["regime"], "cost": r["cost_physical_qubits"],
                          "agree": r["robustness"]["agree"], "total": r["robustness"]["total"]})
    return {"circuit": circuit, "hardware": hardware, "qubits": r["profile"]["num_qubits"],
            "two_qubit": r["profile"]["two_qubit_count"], "reliability": r["qem"]["reliability"],
            "source": r["qem"]["reliability_source"], "ftqc": r["ftqc"]["cost_qubits"],
            "decisions": by_budget}


def main():
    jobs = [(c, h) for c in CIRCUITS for h in HARDWARE]
    with ProcessPoolExecutor(6) as pool:
        decisions = list(pool.map(decide, jobs))
    measured = {}
    for run in RUNS:
        with open(os.path.join(ROOT, "research", "hardware_validation", "runs", run, "analysis.json")) as f:
            circuits = json.load(f)["circuits"]
        measured[run.split("-")[0]] = [
            {"name": n, "qubits": c["qubits"], "predicted": c["prediction"], "measured": c["measured"]}
            for n, c in circuits.items()]
    data = {"hardware": {h: qregime.HARDWARE_PROFILES[h].name for h in HARDWARE},
            "decisions": decisions, "measured": measured}
    with open(os.path.join(HERE, "data.json"), "w") as f:
        json.dump(data, f, indent=1)


if __name__ == "__main__":
    main()
