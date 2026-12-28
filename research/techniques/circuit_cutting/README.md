# Circuit cutting (real partitioning)

Code: `circuit_cutting_experiment.py`, using the real (not simulated)
`qiskit_addon_cutting.find_cuts`. Measured results: Adder8 = 2 cuts / 256x QPD
sampling overhead; QAOA/farm = 18-44 cuts / 1e17-1e43x overhead depending on the
subcircuit size allowed.

**Implementation note**: the `qubits_per_subcircuit` parameter affects the
result critically -- a very restrictive value gives many more cuts than are
structurally necessary (a real bug, found and fixed).
