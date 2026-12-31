# Diagnostic: where does the missing noise come from?

**Status: prepared, not run.** Run `ibm_fez-20261231T2007`. It looks for the cause of the
second bias in [BIASES.md](BIASES.md). It does not validate the prediction.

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
