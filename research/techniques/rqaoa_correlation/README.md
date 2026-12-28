# Reproduction of the RQAOA correlation

Code: `rqaoa_correlation_experiment.py`. Reproduces `<Z_iZ_j>` through a direct
Qiskit statevector (openqaoa-core can no longer be installed in this environment;
it requires Python <3.11).

**Result**: r=-0.95 -- a strong correlation but of the OPPOSITE sign to this
project's initial hypothesis. Reported as is, without adjusting the narrative to
match what was expected.
