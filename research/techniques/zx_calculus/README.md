# ZX-calculus (T-count reduction)

Code: `zx_reduction.py` (wrapper of `pyzx.full_reduce`), `build_circuit_dataset.py`
+ `build_circuit_dataset_v2.py` (98 real circuits, 9 families),
`pre_vs_post_zx_check.py` (cheap check of aligned gadgets vs the full
`full_reduce`).

**Main result**: actual gain measured by family in `../../benchmarks/README.md`.
**Corrected after re-checking**: no feature tried (including
`spectral_sparsifiability`) honestly beats (leave-one-family-out, 98 instances)
the trivial baseline of assuming "it DOES help" by default (70.4% both -- an
earlier version of this document quoted 82.9% for spectral_sparsifiability, a
figure that was not reproduced in a clean re-check and is corrected here). See
`../../benchmarks/README.md` for the full table of methods tried.

It fails completely on QAOA (0% actual gain on the 24 instances tried, without
exception, explained by the phase-gadget fusion theorem of Kissinger & van de
Wetering, arXiv:1903.10477 -- QAOA's gadgets do not share exact qubit support).
No method tried (including the tensor-network contraction cost, see
`../tensor_network_simulability/`) separates this case reliably -- it is handled
in `../../decision-layer/technique_advisor.py` as a low-confidence warning, not
as a binary classification.

`phase_polynomial_parity_check.py` is **NOT used in production**: it is our own
reimplementation of the GF(2) algebra of phase polynomials which, when checked
with a real unitary equivalence check, turned out to be incorrect (maximum
difference 1.35 between the original circuit and the "optimized" one) because of
interleaved X-basis Clifford gates. It is left in the repository as an honest
record of an attempt that did not work, not as a recommended tool -- use pyzx's
`full_reduce()` directly instead.
