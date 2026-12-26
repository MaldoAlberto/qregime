# AND gate + measurement-based uncomputation

Code: `verify_and_uncompute.py`. Requires real candidate ancilla qubits
(heuristic: last use before the middle of the circuit).

**Declared limit**: the heuristic does not check automatically that the ancilla
really returns to |0> instead of being reused -- the Cuccaro adder case showed
this explicitly and needs manual review.
