# Self-calibration: measure the error of every cz

**Status: prepared and rehearsed offline on 2027-01-02. Not run on hardware.**

On `ibm_fez` the cz gates failed about five times more than the calibration
says (see DIAGNOSTIC.md). This job measures them, and writes a calibration that
qregime reads like any other.

## The job

- Binary randomized benchmarking: a random Pauli eigenstate, `m` layers of
  random one-qubit Cliffords and one cz, and the parity of the Pauli that
  results. The mean is `A f^m`. The random gates turn coherent errors into a
  plain decay, and `A` takes the readout error.
- Depths 2, 12 and 36, 8 random sequences each, 256 shots.
- 3 groups of couplers without common qubits: 72 programs. Couplers of a group
  run at the same time, so the result includes crosstalk between them.
- About 5 s of execution by the rate of the diagnostic job, limit 15 s. The
  time that IBM charges can be longer.
- A coupler keeps its calibrated error if it gives no signal at depth 2, or if
  one of its qubits has a one-qubit error above 1%.

## Steps

    study.py calibrate --backend NAME
    selfcal.py prepare RUN          then commit RUN
    study.py submit RUN --yes ; study.py fetch RUN
    selfcal.py analyze RUN          writes calibration_measured.json

`selfcal.py rehearse` does all of it offline.

## Rehearsal (simulated, each pair alone)

On the `ibm_boston` calibration, 169 of 175 couplers measured:

| Added error | Mean absolute miss | Mean miss | Within 2 standard errors |
|---|---|---|---|
| cz errors 1 to 8 times larger | 0.0004 | +0.0001 | 96% |
| 0.15 rad of extra phase | 0.0008 | -0.0002 | 81% |
| 0.30 rad of extra phase | 0.0028 | -0.0011 | 84% |

The first two columns leave out the couplers with a true error above 5%. With
coherent errors the stated standard error is too small: 8 sequences are few.

## Would it have helped? (`selfcal_retrospective.py`)

With the cz errors of 50 couplers taken from the diagnostic run, the validation
run of `ibm_fez` made 4.5 hours earlier is predicted again with
`clifford_success`, gates as early as possible:

| Circuit | Measured | IBM calibration | Per coupler | One median for all |
|---|---|---|---|---|
| shift_24 | 0.600 | 0.828 | 0.683 | 0.662 |
| shift_40 | 0.433 | 0.677 | 0.486 | 0.468 |
| shift_60 | 0.191 | 0.508 | 0.276 | 0.301 |
| shift_80 | 0.104 | 0.354 | 0.157 | 0.170 |
| shift_100 | 0.052 | 0.187 | 0.062 | 0.078 |
| ghz_24 | 0.458 | 0.565 | 0.456 | 0.457 |
| ghz_40 | 0.256 | 0.233 | 0.159 | 0.172 |
| ghz_60 | 0.179 | 0.051 | 0.035 | 0.034 |
| Mean absolute miss | | 0.179 | 0.066 | 0.066 |
| Wrong side of 0.5 | | 3 of 8 | 0 of 8 | 0 of 8 |

What this does not show:

- It is not a validation. The data were known, and shift_100 is in both runs.
- **One median for all couplers is as good as one value per coupler here.** The
  gain comes from the size of the error, not from its map.
- Wide GHZ circuits are still predicted too low.
- The fit gives all the missing noise to the cz. The job tests that.

## Next

Run this job, then register new predictions with `calibration_measured.json`
and with its median for all couplers, and run the validation circuits again.
