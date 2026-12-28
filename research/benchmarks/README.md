# Validation guide: technique x algorithm family x metric

A Metriq-style table, but built on our own experiments run in this project
(code in `techniques/`, `qec/`, `decision-layer/`), not on results submitted by
the community.

## IMPORTANT CORRECTION (later check, same day)

An earlier version of this document reported **82.9%** leave-one-family-out
accuracy for `spectral_sparsifiability` as a predictor of whether ZX-calculus
helps. When re-checked with a clean script on the full dataset (98 instances,
9 families) and the same honest protocol (LOFO), the correct figure is
**70.4%** -- and that 70.4% is EXACTLY equal to the accuracy of a trivial
baseline that simply assumes "it DOES help" by default (except for the exact
filter tcount_frac==0). That is: none of the features tried in this project
(spectral_sparsifiability, maximum degree of the graph, tensor-network
contraction cost, ratio of distinct rotation angles, and several combinations)
honestly beats that trivial baseline. It is corrected here explicitly instead
of leaving the inflated figure -- the original 82.9% probably mixed training
accuracy (without held-out data) with real LOFO accuracy.

| Method | Honest accuracy (LOFO, 98 instances) | Note |
| --- | --- | --- |
| Majority baseline (assume YES unless tcount_frac==0) | **70.4%** | The real ceiling available today |
| Fixed threshold tcount_frac > 0.10 (original rule) | 70.4% | Ties with the trivial baseline |
| Logistic regression: spectral_sparsifiability | 70.4% | Ties with the trivial baseline |
| Decision tree (tcount_frac + max_degree) | 49.0% | Worse than the trivial baseline (overfitting) |
| Logistic regression (tcount_frac + max_degree) | 59.2% | Worse than the trivial baseline |
| Tensor contraction cost (log2_flops) alone | 59.2% | Worse than the trivial baseline |
| Tree (tcount_frac + max_degree + spectral_sparsifiability) | 67.3% | The best combined model found, still worse than the baseline |

**Honest conclusion**: the only EXACT (non-probabilistic) filter is
`tcount_frac == 0` (there is no non-Clifford margin, ZX-calculus cannot help,
always correct). Beyond that, the best strategy available today is to assume it
DOES help by default, with a **low-confidence warning** for circuits that show
the structural pattern of QAOA (high maximum degree + moderate-to-high spectral
sparsity) -- the only systematic case where that default fails (0/24 QAOA
instances benefit, with every method tried, without exception).

## Actual ZX-calculus gain by family (full_reduce, `techniques/zx_calculus`)

| Family | # instances | T-count gain (average) | Range |
| --- | --- | --- | --- |
| QPE | 5 | 77.5% | 60.0% - 90.5% |
| QFT | 10 | 45.3% | 22.2% - 55.6% |
| Adder (Cuccaro) | 7 | 42.9% | 42.9% (constant) |
| ToffoliChain | 7 | 21.7% | 14.3% - 25.7% |
| VQEansatz | 12 | 21.0% | 15.8% - 25.2% |
| Grover | 5 | 18.4% | 0.0% - 38.5% |
| Random | 21 | 15.3% | 7.4% - 22.3% |
| GHZ | 7 | 0.0% | 0.0% (trivial, no T gates) |
| **QAOA** | 24 | **0.0%** | 0.0% (constant, in all 24 instances) |

## The other 6 techniques: measured only on 4 reference circuits (not on the full 9 families)

| Technique | QFT10 | Adder8 | QAOA/farm | random8 | Measured on more families |
| --- | --- | --- | --- | --- | --- |
| RZZ teleportation | Helps (low avg. degree) | Helps | Depends on the degree | Helps | Not yet |
| AND gate + measurement-based uncomputation | No clear candidate ancillas | Real ancillas, reuse must be checked by hand | No candidate ancillas | Variable | Not yet |
| Bounded QCP (n_pcm=4) | Partial trackable fraction | Partial trackable fraction | Entangles globally (0%) | Partial trackable fraction | Not yet |
| Circuit cutting (real `find_cuts`) | Not measured | 2 cuts / 256x overhead | 18-46 cuts / 1e17-1e44x overhead | Not measured | Not yet |
| RQAOA (correlation reproduction) | Does not apply | Does not apply | r=-0.95 (opposite of the initial hypothesis) | Does not apply | Not yet |
| RQAOA-style rounds (our extension) | 20-28 rounds (n_pcm=4-8) | 20-28 rounds | 22-33 rounds | Drops with a larger budget | Not yet |

## Classical simulability (new)

See `techniques/tensor_network_simulability/` (contraction cost vs
spectral_sparsifiability, r=0.16, and vs ZX-calculus gain, r=0.66 with only 9
points -- exploratory) and `techniques/qaoa_ising_ground_state/` (QAOA p=1,2,3
never beats classical simulated annealing, 0/27 instances in the depth sweep).
