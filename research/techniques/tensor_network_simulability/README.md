# Classical simulability through tensor networks (cotengra)

The other half of the original "lattice + minimum energy" idea: each circuit is
represented as a real tensor network (one tensor per gate, after transpiling to
REAL_BASIS to guarantee only 1- and 2-qubit gates), and `cotengra.HyperOptimizer`
is used to find the contraction order that MINIMIZES the cost (flops) --
cotengra's default algorithm uses simulated annealing internally, the same kind
of combinatorial optimization as this project's Ising/MaxCut experiment
(`../qaoa_ising_ground_state/`).

The cost of ONE transition amplitude is measured (input |0...0>, output to a
fixed bitstring) -- the standard metric in the "quantum advantage" literature
(Boixo et al. 2018) to characterize how hard a circuit is to simulate
classically.

## Measured result (1 representative instance per family, 9 families)

- **spectral_sparsifiability does NOT correlate with the tensor contraction
  cost** (r=0.16, practically zero) -- these two metrics, although both describe
  "how sparse/structured" the circuit is, measure DIFFERENT structural
  properties. This is an honest result: the hypothesis that they would be
  interchangeable is NOT confirmed with this sample.
- **The contraction cost DOES show a moderate correlation with the actual
  ZX-calculus gain** (r=0.66) -- circuits that are more expensive to contract
  tend to have a larger actual T-count reduction. This is suggestive, not a
  validated result: it is 9 points (one instance per family), with no possible
  leave-one-family-out on this sample.

See `tensor_network_correlation.png` for both panels.

## Declared limits

- The reported cost depends on cotengra's search heuristic (annealing with a
  bounded number of repeats, `max_repeats=24`); it is not the guaranteed global
  optimum of the NP-hard hypergraph-partitioning problem.
- A single instance per family -- it is not a statistical test, it is a first
  exploration of whether this metric is worth measuring at a larger scale.
  Extending to more instances per family (as in the 9 families of the full
  ZX-calculus dataset) is the natural next step before proposing this metric as
  part of the decision layer.

## Reproduce

```
pip install cotengra quimb opt_einsum
python3 tensor_network_simulability_experiment.py
```
