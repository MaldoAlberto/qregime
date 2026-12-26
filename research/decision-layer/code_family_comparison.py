"""
Compares our pipeline (which assumes the surface code THROUGHOUT the project
-- Stim, Azure QRE with qecScheme="surface_code", and our own
open_resource_estimator.py) against a real data point, measured on hardware,
from ANOTHER code family: the Steane [[7,1,3]] code on trapped ions.

Source: Perlin, He, Alexiades Armenakas, Andres-Martinez, Hao, Herman, Jin,
Mayer, Self, Amaro, Ryan-Anderson, Shaydulin, "Fault-tolerant execution of
error-corrected quantum algorithms", arXiv:2603.04584 (2026). They ran real
(not simulated) QAOA on Quantinuum H2/Helios with the Steane code, reaching 12
logical qubits / 97 physical qubits / 2132 physical two-qubit gates, with a
fault-tolerant logical T gate of measured infidelity ~2.6(4)e-3.

IMPORTANT, declared honestly: Azure QRE (the local library used in this
project) ONLY offers qecScheme in {"surface_code", "floquet_code"} -- it has
no Steane option. No full estimator for Steane-type concatenated codes is
built here (that would need an error-suppression curve per concatenation
level, and the paper gives only ONE measured point, not a curve) -- this
script uses that single real point as an ANCHOR for comparison, not as a model
that generalizes.

The T-count of their 12-logical-qubit QAOA circuit is not reported in the
abstract -- it is extrapolated here from the T-count/two-qubit-gate ratio
measured on OUR own QAOA reference circuit (qaoa_farm.qasm: tcount=56, 2q=79
-> ratio 0.709), applied to their 2132 reported two-qubit gates. This is
declared as an EXTRAPOLATION, not as their data -- the real number could be
different.
"""
from pipeline_v2 import estimate_with_azure_qre
from open_resource_estimator import estimate_open_ftqc

# --- real data, cited, not invented ---
STEANE_DEMO = {
    "source": "Perlin et al., arXiv:2603.04584 (2026)",
    "code": "[[7,1,3]] Steane, trapped ions (Quantinuum H2/Helios)",
    "logical_qubits": 12,
    "physical_qubits": 97,
    "two_qubit_gates": 2132,
    "logical_T_gate_infidelity": 2.6e-3,
    "outcome": "better-than-random performance maintained (no full 'break-even' at this scale)",
}

# --- declared extrapolation of the T-count, from our own measured data ---
OUR_QAOA_REF_RATIO_TCOUNT_OVER_2Q = 56 / 79  # qaoa_farm.qasm, measured in this project
EXTRAPOLATED_TCOUNT = round(OUR_QAOA_REF_RATIO_TCOUNT_OVER_2Q * STEANE_DEMO["two_qubit_gates"])


def compare(p_phys_grid=(1e-3, 1e-4), verbose=True):
    if verbose:
        print(f"{'='*90}\nCODE FAMILY COMPARISON: surface (this project) vs Steane (real data, {STEANE_DEMO['source']})\n{'='*90}")
        print(f"  Steane, REAL, measured on hardware: {STEANE_DEMO['logical_qubits']} logical qubits, "
              f"{STEANE_DEMO['physical_qubits']} physical qubits ({STEANE_DEMO['physical_qubits']/STEANE_DEMO['logical_qubits']:.1f}x), "
              f"{STEANE_DEMO['two_qubit_gates']} two-qubit gates, logical T infidelity={STEANE_DEMO['logical_T_gate_infidelity']:.1e}")
        print(f"  EXTRAPOLATED T-count (not reported by them) from our T-count/2q ratio "
              f"measured on QAOA/farm: {EXTRAPOLATED_TCOUNT}")
        print()

    results = []
    for p in p_phys_grid:
        azure = estimate_with_azure_qre(num_logical_qubits=STEANE_DEMO["logical_qubits"],
                                          tcount=EXTRAPOLATED_TCOUNT, p_phys=p)
        own = estimate_open_ftqc(num_logical_qubits=STEANE_DEMO["logical_qubits"],
                                   tcount=EXTRAPOLATED_TCOUNT, p_phys=p)
        ratio_azure = azure["physicalCounts"]["physicalQubits"] / STEANE_DEMO["physical_qubits"]
        row = {"p_phys": p, "azure_qubits": azure["physicalCounts"]["physicalQubits"],
               "azure_d": azure["logicalQubit"]["codeDistance"],
               "ratio_azure_over_steane_real": ratio_azure}
        if own["feasible"]:
            row["own_qubits"] = own["physicalQubits"]
            row["own_d"] = own["codeDistance"]
            row["ratio_own_over_steane_real"] = own["physicalQubits"] / STEANE_DEMO["physical_qubits"]
        results.append(row)

        if verbose:
            print(f"  p_physical={p:.0e}  (assuming the SURFACE code, for a comparable "
                  f"12-logical-qubit circuit):")
            print(f"    Azure QRE       : d={row['azure_d']}  qubits={row['azure_qubits']:,}  "
                  f"({ratio_azure:.0f}x more than the real measured Steane)")
            if own["feasible"]:
                print(f"    Our estimator: d={row['own_d']}  qubits={row['own_qubits']:,}  "
                      f"({row['ratio_own_over_steane_real']:.0f}x more than the real measured Steane, "
                      f"even though distillation factories are NOT modeled)")
            print()

    if verbose:
        print("HONEST CONCLUSION: even with our most conservative estimator (which "
              "underestimates qubits because it does not model factories), a circuit of "
              "this size would need an order of magnitude more physical qubits under the "
              "surface-code assumption than Quantinuum demonstrated with the Steane code "
              "on trapped ions. This does NOT mean the surface code is worse in "
              "general -- Steane needs all-to-all connectivity (viable on "
              "trapped ions, not on superconducting qubits with local connectivity, which "
              "is where Azure QRE and our pipeline assume it runs) -- it means that "
              "the choice of CODE FAMILY, and not only of reduction technique, is a "
              "variable this project has not explored yet, and that it changes the "
              "conclusions of the FTQC crossover sweep substantially.")

    return results


if __name__ == "__main__":
    compare()
