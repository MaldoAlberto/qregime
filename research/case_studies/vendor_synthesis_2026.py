"""Vendor Clifford+T synthesizers against qregime's synthesis T-count.

Fills the vendor columns of synthesis_tcount_2026.py. Both synthesizers
released in December 2026 run in their vendor's cloud behind an account:

- Haiqu ``haiqu.clifford_t_synthesis`` (haiqu-sdk >= 1.8.2): GridSynth for a
  precision target, TRASYN (tensor-network U3 synthesis, arXiv:2503.15843)
  for small per-gate T budgets. Total precision is the sum of per-gate
  spectral-norm errors, the same convention as qregime.synthesis.
  Needs ``pip install haiqu-sdk qiskit`` and ``HAIQU_API_KEY``.
- Q-CTRL Fire Opal FTQC synthesizer (announced 2026-12-01, integrates with
  Qiskit and CUDA-Q). The public ``fire-opal`` client (13.1.1) has no
  synthesis function, so it is not called here; add it when Q-CTRL documents
  the API.

For each example circuit, two Haiqu runs:
1. ``total_precision_tolerance=1e-3``: compare its T-count with qregime's
   formula and with pygridsynth at the same budget.
2. ``total_t_gate_budget`` = qregime's T-count: compare the error Haiqu
   reaches (TRASYN can beat gridsynth per T gate) with the 1e-3 qregime
   assumed. A lower error means qregime's T-count is conservative.

UNTESTED against the live service: written from the haiqu-sdk 1.8.2
docstrings, since no API key was available when it was added.

Run: HAIQU_API_KEY=... python research/case_studies/vendor_synthesis_2026.py
Writes research/case_studies/vendor_synthesis_2026_results.json.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CIRCUITS = sorted(glob.glob(os.path.join(ROOT, "examples", "circuits", "*.qasm")))
SYNTHESIS_ERROR = 1e-3


def main():
    if not os.environ.get("HAIQU_API_KEY"):
        sys.exit("set HAIQU_API_KEY (Haiqu account) to run this comparison")
    from haiqu.sdk import haiqu
    from qiskit import QuantumCircuit, transpile

    from qregime._qasm import load_pyzx
    from qregime.synthesis import synthesized_tcount

    haiqu.login()
    haiqu.init("qregime synthesis comparison")
    ours = json.load(open(os.path.join(HERE, "synthesis_tcount_2026_results.json")))
    out = {"synthesis_error": SYNTHESIS_ERROR, "circuits": {}}
    for path in CIRCUITS:
        name = os.path.basename(path)
        if ours["circuits"].get(name, {}).get("synthesis", {}).get("rotations", 0) == 0:
            continue  # nothing to synthesize
        qc = transpile(QuantumCircuit.from_qasm_file(path),
                       basis_gates=["h", "s", "sdg", "t", "tdg", "x", "z", "cx", "rz"],
                       optimization_level=0)
        mine = synthesized_tcount(load_pyzx(path).to_basic_gates(), SYNTHESIS_ERROR)
        _, by_precision = haiqu.clifford_t_synthesis(
            qc, total_precision_tolerance=SYNTHESIS_ERROR)
        _, by_budget = haiqu.clifford_t_synthesis(qc, total_t_gate_budget=mine["tcount"])
        row = {
            "qregime_formula_tcount": mine["tcount"],
            "pygridsynth_tcount": ours["circuits"][name].get("gridsynth_tcount"),
            "haiqu_input": by_precision["input_circuit_properties"],
            "haiqu_tcount_at_precision": by_precision["output_circuit_properties"]["t_gate_count"],
            "haiqu_error_at_our_tcount": by_budget["output_circuit_properties"][
                "overall_spectral_norm_upper_bound"],
        }
        out["circuits"][name] = row
        print(name, row)
    path = os.path.join(HERE, "vendor_synthesis_2026_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
