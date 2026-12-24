"""How much does Clifford+T synthesis of rotations change qregime's answer?

Until December 2026 qregime fed pyzx's T-count to its FTQC estimate. pyzx
counts each non-Clifford phase as one T gate, so an arbitrary rotation such
as rz(0.3), which gridsynth needs ~30-100 T gates to approximate, cost one.
qregime.synthesis now charges each rotation its gridsynth T-count. This
script measures the effect on the bundled example circuits:

1. T-count, code distance, physical qubits and runtime of the FTQC estimate,
   before (pyzx count) and after (synthesis, total error 1e-3), on three
   hardware profiles below threshold (Quantinuum Helios, IBM Heron, and the
   IonQ Oxford 1e-4 target), all with the profile's own noise model.
2. The regime decision at physical-qubit budgets of 1e4, 1e5 and 1e6, where
   FTQC can be chosen, to see where the decision flips.
3. The fitted closed form against running pygridsynth on every distinct angle
   (method="gridsynth"), per circuit.

This is also the reference point for the vendor synthesizers released in
December 2026 (Haiqu clifford_t_synthesis, GridSynth + TRASYN; Q-CTRL Fire
Opal FTQC synthesizer): both run in their clouds behind an account, so their
columns are filled by research/case_studies/vendor_synthesis_2026.py when an
API key is available.

QEM reliability uses the hardware profile's depolarizing model
(use_calibration=False), which is enough here: synthesis changes only the
FTQC side of the decision.

Run: python research/case_studies/synthesis_tcount_2026.py
Writes research/case_studies/synthesis_tcount_2026_results.json.
"""
import glob
import json
import os
import time

from qregime import api
from qregime._qasm import load_pyzx
from qregime.regime import decide_regime_formal
from qregime.synthesis import synthesized_tcount

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CIRCUITS = sorted(glob.glob(os.path.join(ROOT, "examples", "circuits", "*.qasm")))
PROFILES = ["trapped_ion_quantinuum_helios", "superconductor_ibm_heron",
            "trapped_ion_ionq_oxford"]
BUDGETS = [10_000, 100_000, 1_000_000]
SYNTHESIS_ERROR = 1e-3


def _ftqc(r):
    f = r["ftqc"]
    return f["cost_qubits"]


def main():
    out = {"synthesis_error": SYNTHESIS_ERROR, "circuits": {}}
    t0 = time.time()
    for path in CIRCUITS:
        name = os.path.basename(path)
        circuit = load_pyzx(path).to_basic_gates()
        formula = synthesized_tcount(circuit, SYNTHESIS_ERROR, "formula")
        exact = synthesized_tcount(circuit, SYNTHESIS_ERROR, "gridsynth")
        row = {"synthesis": {k: v for k, v in formula.items()},
               "gridsynth_tcount": exact["tcount"],
               "formula_vs_gridsynth": (formula["tcount"] / exact["tcount"]
                                        if exact["tcount"] else None),
               "profiles": {}}
        prof = None
        for hw in PROFILES:
            new = api.decide_regime(path, hardware=hw, use_calibration=False,
                                    synthesis_error=SYNTHESIS_ERROR)
            prof = new["profile"]
            qem = new["qem"]["reliability"]
            p = api.HARDWARE_PROFILES[hw]
            per_budget = {}
            for budget in BUDGETS:
                regimes = {}
                for label, t in (("regime_pyzx", formula["pyzx_tcount"]),
                                 ("regime_synth", formula["tcount"])):
                    regimes[label] = decide_regime_formal(
                        path, tcount=t, num_qubits=prof["num_qubits"], p_phys=p.p_depolarizing,
                        qem_success_fraction=qem, physical_qubit_budget=budget,
                        verbose=False, profile=prof, noise_model=p.noise_model,
                        circuit=circuit)["chosen_regime"]
                per_budget[budget] = regimes
            e_old = api.estimate_ftqc(prof["num_qubits"], max(formula["pyzx_tcount"], 1),
                                      p.p_depolarizing, noise_model=p.noise_model)
            e_new = api.estimate_ftqc(prof["num_qubits"], max(formula["tcount"], 1),
                                      p.p_depolarizing, noise_model=p.noise_model)
            keep = ("feasible", "codeDistance", "physicalQubits", "runtime_s", "numFactories")
            row["profiles"][hw] = {
                "p_2q": p.p_2q, "noise_model": p.noise_model,
                "ftqc_pyzx": {k: e_old.get(k) for k in keep},
                "ftqc_synth": {k: e_new.get(k) for k in keep},
                "regime_by_budget": per_budget,
                "qem_reliability": qem,
            }
        row["num_qubits"] = prof["num_qubits"]
        out["circuits"][name] = row
        s = row["synthesis"]
        print(f"{name:28s} n={prof['num_qubits']:2d} rot={s['rotations']:4d} "
              f"T {s['pyzx_tcount']:5d} -> {s['tcount']:6d} "
              f"(gridsynth {exact['tcount']:6d}, formula/gridsynth "
              f"{row['formula_vs_gridsynth'] or 1:.3f})")
        for hw, r in row["profiles"].items():
            a, b = r["ftqc_pyzx"], r["ftqc_synth"]
            flips = {bud: f"{v['regime_pyzx']}->{v['regime_synth']}"
                     for bud, v in r["regime_by_budget"].items()
                     if v["regime_pyzx"] != v["regime_synth"]}
            print(f"    {hw:32s} d {a['codeDistance']}->{b['codeDistance']}  "
                  f"qubits {a['physicalQubits']}->{b['physicalQubits']}  "
                  f"runtime {a['runtime_s']}->{b['runtime_s']}  flips {flips or '-'}")
    out["seconds"] = time.time() - t0
    path = os.path.join(HERE, "synthesis_tcount_2026_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("wrote", path)


if __name__ == "__main__":
    main()
