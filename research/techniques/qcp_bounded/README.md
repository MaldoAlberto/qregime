# Bounded QCP + RQAOA-style extension

Code: `qcp_bounded_tracker.py` (state tracking under a qubit budget `n_pcm`) and
`rqaoa_style_circuit_reduction.py` (extension: instead of giving up tracking when
a group exceeds the budget, it fixes the most reliable qubit -- the direct
analogue of RQAOA -- and counts how many "rounds" are needed).

**New metric, not validated externally**: number of rounds by family (20-33 for
Adder8/QAOA, decreasing with a larger budget). Checked only with one sanity case
(GHZ-3), not against any equivalent published work -- it is reported as
exploratory.
