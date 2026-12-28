# QAOA as an Ising problem: true ground state vs QAOA vs classical annealing

Maps the circuit (the problem QAOA encodes) to an Ising model and looks for its
minimum energy. It was done on the SAME 24 random graphs already used to build
the QAOA circuits of `build_circuit_dataset.py` (n=6-16, density 0.2-0.8).

Three methods, all real, on the same MaxCut/Ising problem:

1. **Exact** (brute force, 2^n assignments, feasible for n<=16).
2. **Classical simulated annealing** (nothing quantum) -- a standard
   combinatorial optimization algorithm.
3. **Real QAOA p=1**, with truly optimized parameters (scipy on the exact
   expectation value through Statevector), and also with the FIXED parameters
   (gamma=0.7, beta=0.4) the project already used in the dataset.

## Measured result (24/24 instances)

- **Simulated annealing matches the exact optimum in 24/24 instances** (ratio =
  1.000 always) -- these graphs are small and easy for a simple classical
  method.
- **Optimized QAOA p=1 gives an average ratio of 0.740**, and **never beats**
  classical annealing in any of the 24 instances.
- The FIXED parameters the original dataset used (0.7, 0.4, not optimized) give
  results even worse than optimized QAOA -- an additional honest limitation: the
  QAOA circuits of this project never had their parameters tuned, so their
  "actual gain" reported elsewhere in the repository corresponds to that
  unoptimized case.

See `qaoa_vs_classical_ground_state.png` for the full curve by density and size.

## Why it is reported this way, without softening it

This is exactly the expected, well-documented result in the QAOA literature (p=1
on small random graphs rarely beats a good classical heuristic) -- it is not a
failure of the project, it is the known signature that low-depth QAOA offers no
advantage on instances of this size. It is declared here explicitly because it is
relevant to anyone using this repository to decide whether it is worth running
QAOA on similar instances: in this size range, a simple classical annealer
already solves the problem exactly.

## Extension: depth p=1,2,3 (`qaoa_depth_sweep_experiment.py`)

Does the pattern hold as depth increases? p=1,2,3 was tried on 9 graphs (a
smaller subset because of the optimization cost). Result: the approximation
ratio improves slightly with depth (0.708 at p=1 -> 0.738 at p=3, average), but
**QAOA does not beat classical annealing in ANY of the 27 instances tried (0/27),
at any depth**. See `qaoa_depth_sweep.png`.

## Reproduce

```
python3 qaoa_ising_ground_state_experiment.py
python3 qaoa_depth_sweep_experiment.py
```
