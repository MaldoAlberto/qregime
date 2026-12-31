# Diagnostic: where does the missing noise come from?

**Status: run on 2026-12-31**, job `dcrbf07qvvas73arbccg`. Run `ibm_fez-20261231T2007`. It looks for the cause of the
second bias in [BIASES.md](BIASES.md). It does not validate the prediction.

## Result

The registered rule finds one main cause: **the excess is already there when the
group runs alone.** Flips per qubit: 0.0187 in the model, 0.0309 measured.

| Part of the excess | Share | 95% interval |
|---|---|---|
| already there when alone | 94% | 85% to 101% |
| one-qubit gates of the others | -2% | -10% to 4% |
| `cz` gates of the others | 5% | -1% to 14% |
| readout of the others | 3% | -3% to 10% |

So neighbours that work at the same time are not the main problem on this circuit.

Looked at afterwards, not registered:

- **Not the readout:** measured in this job 0.0128 per qubit, calibration 0.0144.
- **Gates and decay:** 0.0173 measured, 0.0043 in the model, four times more.
- **The two qubits of a pair fail together** in 0.72% of the shots; independent
  failures would give 0.11%. This points to the `cz` of the pair itself.
- **The calibrated error does not say which pairs are worse:** rank correlation of 0.15
  between the `cz` error and the excess of the pair.

Not known: whether the `cz` was worse than its calibration, or has a coherent error
that adds up over the two `cz` of each pair.

## Design

`shift_100` is 50 independent pairs of qubits, with two `cz` per pair. The program is
the one that ran on `ibm_fez` before, on the same qubits. The pairs are split into 3
groups; inside a group, pairs are at least three couplers apart. Each pair always
runs its own gates; only what the other qubits do changes:

| Program | Other pairs: one-qubit gates | Other pairs: `cz` | Read together |
|---|---|---|---|
| `all/all` | yes | yes | all 100 qubits |
| `all/G` | yes | yes | the group |
| `single/G` | yes | no | the group |
| `alone/G` | no | no | the group |
| `alone_read_all/G` | no | no | all 100 qubits |

Two more programs read all qubits in 0 and in 1. In total 15 programs, twice, in a
random order fixed in advance, 2,048 shots, at most 60 s of QPU time.

## How it is read

The excess is the measured flip rate per qubit minus the one of qregime's model with
today's calibration. It splits exactly into four parts:

1. already there when the group runs alone: a calibration that is too good, or errors
   that the model lacks even without neighbours;
2. one-qubit gates of the others (`single` minus `alone`);
3. `cz` gates of the others (`all/G` minus `single`);
4. readout of the others (`all/all` minus `all/G`).

A part is a **main cause** if the 95% interval of its share of the excess, resampling
the pairs, is entirely at 50% or more. If none is, the answer is "no single main
cause", and that is reported.

## Limits

- One processor and one circuit family.
- "Alone" still means 16 or 17 pairs at the same time, so disturbance between qubits
  more than three couplers apart counts as part 1.
- Waiting qubits differ too: in `alone` the others stay in |0>.
