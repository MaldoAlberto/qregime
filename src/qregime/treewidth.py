"""
treewidth_simulability.py -- a certificate of classical simulability GROUNDED
IN THEORY (not a heuristic proxy like `entanglement_growth.py` /
`final_state_entanglement_fraction`), motivated by the same weak point as
those two: our resource estimators never ask whether the circuit has
classically exploitable structure, the same mechanism Tindall et al. exploited
against the heavy-hex circuit of Kim et al. 2023.

KEY DIFFERENCE from the bipartite entropy metric already implemented: the
entropy of a naive (half/half) cut is an empirical PROXY -- a low value is
suggestive evidence of compressibility but not a formal guarantee (the cut
might simply not be the one that reveals the tree-like structure), and a high
value does not prove classical hardness.

This module instead uses a FORMAL, already published result, with a SCOPE
that is stated precisely (avoiding over-claiming matters as much here as the
result itself):

  Theorem (Markov & Shi, SIAM J. Comput. 2008, "Simulating Quantum
  Computation by Contracting Tensor Networks"): if the graph of a quantum
  circuit (vertices = gates/tensors, not only qubits) has treewidth <= w,
  there is a contraction strategy that simulates it in time
  poly(circuit size) * 2^O(w).

  EXACT SCOPE of what is computed here (so as not to over-claim): the
  treewidth this module computes is that of the STATIC INTERACTION GRAPH
  (qubits as vertices, one edge for each PAIR of qubits that share some
  two-qubit gate at some point -- the topology, collapsed in time, not the
  full temporal graph the original theorem uses). This is exact and
  sufficient ONLY to bound the cost of a single layer (depth O(1)) on that
  topology -- for example, to compare how favorable a hardware topology is
  (heavy-hex vs. all-to-all) regardless of how many Trotter steps are run
  later. It is NOT, on its own, a valid bound on the cost of simulating the
  COMPLETE circuit as the depth grows: the actual physics (and the reason
  Tindall needed belief propagation and not just a look at the topology) is
  that entanglement can grow with depth even on a low-treewidth topology,
  until it saturates the volume-law limit -- exactly what
  `entanglement_growth.py` / `final_state_entanglement_fraction` measure.
  This certificate is therefore COMPLEMENTARY, not a replacement: low static
  treewidth is a NECESSARY condition (structural, topological, proved) for a
  cheap tensor shortcut to exist; that the entanglement entropy does not
  saturate that ceiling as depth increases is the additional evidence
  (empirical, not a complete formal proof) that the shortcut survives. See
  the "New theory" section of the paper for the full argument with both
  pieces combined.

Why this is epistemically stronger than the bipartite entropy: the EXACT
treewidth is NP-hard to compute, so two approximation heuristics already in
networkx are used here (`treewidth_min_degree`, `treewidth_min_fill_in`), each
returning a VALID TREE DECOMPOSITION of some width w_heuristic >= w_optimal.
This matters in one direction only, but rigorously: IF a heuristic finds a
decomposition of width w, the Markov-Shi Theorem formally guarantees that a
simulation strategy of cost ~2^w exists -- a real guarantee, not a proxy. What
can NOT be concluded is the converse: if both heuristics return a large width,
that does NOT prove the circuit is hard (the real optimal treewidth could be
much smaller; the heuristics only bound it from above). This asymmetry is
stated explicitly in the code and in the report: a low treewidth FOUND is
positive proof usable today; a high treewidth found only means "no shortcut
was found with these two cheap heuristics", not a proof of hardness.

DECLARED LIMITATION (with the same honesty as the rest of the project): the
"interaction graph" (which edge exists, not how many times or in what order)
is a Markov-Shi abstraction for the CONTRACTION COST BOUND; it does not
capture the temporal structure of the circuit (which gates commute, the actual
order of application), so the 2^treewidth bound is conservative (a valid upper
bound, but possibly not tight). The EXACT treewidth (NP-hard) is not computed
here either: the BEST (smallest) width found by the two available heuristics
is reported, a valid upper limit on the real treewidth.
"""
import networkx as nx
from networkx.algorithms.approximation import treewidth_min_degree, treewidth_min_fill_in

from ._qasm import load_pyzx
from .hypergraph import CircuitHypergraph


def treewidth_simulability_certificate(qasm_path: str, verbose: bool = True,
                                       circuit=None) -> dict:
    """``circuit``: the pyzx circuit (basic gates) already parsed from
    ``qasm_path``, to skip parsing the file again."""
    if circuit is None:
        circuit = load_pyzx(qasm_path).to_basic_gates()
    hg = CircuitHypergraph(circuit)
    ig = hg.interaction_graph()
    n = ig.number_of_nodes()

    # two approximation heuristics (each gives a VALID tree decomposition, so
    # each returned width is a legitimate upper bound on the real treewidth --
    # the best (smallest) of the two is taken)
    w_min_degree, _ = treewidth_min_degree(ig)
    w_min_fill_in, _ = treewidth_min_fill_in(ig)
    best_w = min(w_min_degree, w_min_fill_in)

    # Markov & Shi 2008 bound, SCOPE DECLARED ABOVE: cost of contracting ONE
    # LAYER (depth O(1)) on this topology ~ 2^w, independent of the number of
    # qubits -- 2^w is reported as the "bond dimension" of that structural
    # bound (not a measurement; a formal bound, but only per layer, not for
    # the complete circuit at arbitrary depth)
    bond_dimension_bound = 2 ** best_w

    # declared threshold for a "favorable structural condition": a width <= 20
    # gives a per-layer bound <= 2^20 (~1M) -- not calibrated against a
    # labeled dataset, it is a declared order-of-magnitude threshold, like the
    # 50% of the entropy metric
    certificate_positive = best_w <= 20

    result = {
        "qasm_path": qasm_path,
        "num_qubits_in_interaction_graph": n,
        "treewidth_upper_bound_min_degree_heuristic": w_min_degree,
        "treewidth_upper_bound_min_fill_in_heuristic": w_min_fill_in,
        "best_treewidth_upper_bound": best_w,
        "bond_dimension_bound_2^w": bond_dimension_bound,
        "classical_simulation_certificate": (
            "FAVORABLE STRUCTURAL CONDITION (proved per layer, Markov & Shi 2008): "
            f"the topology admits a contraction strategy of cost ~2^{best_w} = "
            f"{bond_dimension_bound:,} per layer of depth O(1), independent of the "
            "number of qubits -- NECESSARY but not sufficient on its own for deep "
            "circuits: combine with `final_state_entanglement_fraction` to see whether the "
            "actual entanglement saturates this ceiling as depth grows" if certificate_positive else
            "NO FAVORABLE CONDITION FOUND with these heuristics (this is not a proof of "
            "hardness -- the real treewidth could be smaller; it only says that these two "
            "cheap heuristics did not find a decomposition of width <=20)"
        ),
    }
    if verbose:
        print(f"  {qasm_path}: static treewidth (best of 2 heuristics) = {best_w}  "
              f"(min_degree={w_min_degree}, min_fill_in={w_min_fill_in})  "
              f"-> per-layer bound = 2^{best_w} = {bond_dimension_bound:,}  "
              f"-> {'favorable structural condition' if certificate_positive else 'no favorable condition (inconclusive)'}")
    return result


if __name__ == "__main__":
    circuits = [
        "adder8.qasm", "grover.qasm", "qft10.qasm", "qft6.qasm",
        "random_circuit8.qasm", "shor_like_sequential.qasm",
        "kicked_ising_analog_16q.qasm", "kicked_ising_analog_16q_deep.qasm",
        "qaoa_farm.qasm", "qaoa_small_test.qasm", "vqe_ansatz.qasm",
    ]
    print("Structural (topological, per-layer) condition for classical simulability through\n"
          "the treewidth of the static interaction graph (Markov & Shi 2008) -- NECESSARY\n"
          "but not sufficient on its own for deep circuits; it complements (does not\n"
          "replace) the bipartite entanglement entropy already implemented:\n")
    results = {}
    for c in circuits:
        try:
            r = treewidth_simulability_certificate(c)
            results[c] = r
        except FileNotFoundError:
            print(f"  {c}: not found, skipped")

    print("\n\nSummary sorted by treewidth (smaller = more favorable structural condition):")
    for c, r in sorted(results.items(), key=lambda kv: kv[1]["best_treewidth_upper_bound"]):
        w = r["best_treewidth_upper_bound"]
        flag = "favorable condition" if w <= 20 else "inconclusive"
        print(f"  {c:40s} treewidth<={w:3d}  2^w={2**w:>15,}  {flag}")
