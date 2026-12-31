# qregime against Azure QRE and Qualtran

Same logical counts, physical error rate and failure budget for every tool; each
returns its answer with the fewest physical qubits. Seven circuits of the new
paper on three devices, qdk 1.35.0 and qualtran 0.7.0. Script:
`external_estimators.py` (under a minute). Data: `external_estimators_results.json`.

## Full fault tolerance, ratio to qregime (median and range over 7 circuits)

| Device (p used) | Azure | Qualtran, Litinski blocks | Qualtran, Gidney-Fowler | qregime layout, Azure noise constants |
|---|---|---|---|---|
| Quantinuum H2 (0.125%) | 1.44 (1.33-2.01) | 0.75 (0.62-0.82) | 5.01 (3.41-6.92) | 0.78 (0.62-0.82) |
| IBM Heron (0.16%) | 0.40 (0.08-0.50) | 0.20 (0.04-0.23) | 1.38 (0.17-1.91) | 0.21 (0.19-0.24) |
| IBM (0.4%) | qregime finds none | qregime finds none | qregime finds none | qregime finds none |

- **Low error (ions):** qregime lies between the two Qualtran models and below Azure.
- **Superconducting devices:** the noise constants explain most of the gap. With
  Azure's constants our own layout falls to about a fifth of its cost.
- **IBM at 0.4%:** the SI1000 threshold is 0.404%, so errors barely fall with
  distance and qregime finds no code up to d = 501. Azure (threshold 1%) finds one for every circuit.

## Decisions

Unencoded reliability is always qregime's, so only the error-correction side
changes. Out of 63 decisions (21 circuit-device pairs, 3 budgets), the answer
differs in 12 with Azure, 15 with Qualtran-Litinski and 7 with
Qualtran-Gidney-Fowler. Nearly all go from GAP to partial QEC on the
superconducting devices.

## Which constants are closer to hardware?

At Nighthawk's median error (0.16%, p = 0.2%) a 1% threshold implies an error
suppression of 5.0 per distance step of two. SI1000 implies 2.0. The measured
values are 1.68 (Z) and 1.85 (X) (arXiv:2610.23840). For the Shor-like circuit
at the 1% budget, Azure answers d = 25 and Qualtran d = 27 to 29. With the
measured suppression the paper finds that the logical errors alone need d = 85.

This does not generalize. On four other processors the 1% threshold is closer to
the measurement than the SI1000 threshold in three, and SI1000 is too pessimistic:
see [`PUBLISHED_LAMBDA.md`](../case_studies/PUBLISHED_LAMBDA.md).

## Limits

- The tools do not define the physical error rate identically. We give all of
  them the depolarizing probability. With the average infidelity (1.25 times
  lower) Azure's Shor-like cost changes from 67,490 to 39,530 qubits on H2.
- Azure and qregime charge the logical error per tile and d rounds, Qualtran per
  tile and round. The factories and the routing also differ.
- Distances stop at 50 in Azure and 51 elsewhere. The 15-to-1 grid for Qualtran
  stops at dX = 35, so its missing answers at 0.4% may come from the grid.
- Agreement between tools is not validation: all of them are models.
