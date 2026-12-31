# Why the prediction misses on wide GHZ and hidden-shift circuits

Exploratory analysis of the two runs in [RESULTS.md](RESULTS.md), made after seeing
the data. The model has not been changed. Reproduce it with `bias_analysis.py RUN`.

## GHZ: too pessimistic, because of two approximations

| Circuit | Processor | Now | Harmless errors not counted | and gates as late as possible | Measured |
|---|---|---|---|---|---|
| `ghz_24` | kingston | 0.47 | 0.63 | 0.72 | 0.60 |
| `ghz_40` | kingston | 0.15 | 0.30 | 0.50 | 0.41 |
| `ghz_60` | kingston | 0.02 | 0.11 | 0.27 | 0.24 |
| `ghz_24` | fez | 0.43 | 0.56 | 0.64 | 0.46 |
| `ghz_40` | fez | 0.11 | 0.23 | 0.37 | 0.26 |
| `ghz_60` | fez | 0.01 | 0.05 | 0.18 | 0.18 |

1. `error_budget` treats every error as fatal. Many do not change the output, such
   as a phase error just before the measurement.
2. qregime starts every gate as early as possible, so entangled qubits wait. With
   gates as late as possible, qubits wait in |0>, where they do not decay. That the
   processor schedules this way is inferred from the counts, not confirmed.

With both corrected, five of the six predictions are above the measurement. The
pessimism was hiding the missing noise described below.

## Hidden shift: too optimistic, because noise is missing

These circuits hardly wait, so neither correction lowers the prediction.

- Each qubit flips more often than the model says: 1.7 to 2.3 times on kingston and
  1.9 to 2.9 times on fez.
- It is general: 83% to 100% of the qubits are worse than the model.
- It is stable: the excess per qubit in `shift_80` and `shift_100` has a correlation of
  0.94 (kingston) and 0.98 (fez). It belongs to the qubits, or to their gates and
  readout, and is not shot noise.

The cause is not identified. Gates or readouts that run at the same time and disturb
each other would fit, and so would a calibration that is better than the
processor was during the job. These data cannot separate them.

## Late gates alone are not a fix

| Large circuits | Mean absolute error now | With late gates | Right side now | With late gates |
|---|---|---|---|---|
| kingston | 0.103 | 0.084 | 15 of 16 | 16 of 16 |
| fez | 0.108 | 0.099 | 15 of 16 | 14 of 16 |

On fez it gives one more wrong decision, because it removes pessimism and leaves the
missing noise. On small circuits it changes the error by less than 0.01.

## What would separate the causes

Same qubits, one job: readout of all qubits at once against a few at a time, and `cz`
layers in parallel against one after another. Any change of the model needs new
registered runs: these two can no longer test it.
