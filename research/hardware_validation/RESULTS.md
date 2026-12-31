# Results

| Circuits | `ibm_kingston` | `ibm_fez` | Conclusion |
|---|---|---|---|
| 3 to 12 qubits | met | met | the registered criteria hold on two processors |
| 24 to 100 qubits | met | **not met** | not validated |

So the prediction without error correction is validated, by the rule of the
protocol, for the circuits of 3 to 12 qubits only.

## ibm_kingston, 2026-12-31

Run `ibm_kingston-20261231T1537`, job `dcr7eop8s8ec73d9m6lg`, 2 x 2,048 shots per
circuit. The predictions were pushed in commit `6860a1a` before the job was sent.

| Circuits | Right side of 0.5 | Best constant answer | Mean absolute error | Proxy: right side | Proxy: error | Criteria |
|---|---|---|---|---|---|---|
| 3 to 12 qubits | 15 of 17 | 9 | 0.047 | 15 of 17 | 0.144 | met |
| 24 to 100 qubits | 15 of 16 | 12 | 0.103 | 5 of 16 | 0.438 | met |

Without the echo circuits: 15 of 17 on the right side, error 0.105.

What the summary hides:

- **On small circuits the proxy decides as well as qregime.** The gain there is in
  the value, not in the side of 0.5. The gain in the decision is on large circuits.
- **The three wrong decisions** are close to 0.5: `qpe_6` (0.53 predicted, 0.46
  measured), `random_echo_10x24` (0.50, 0.46) and `ghz_24` (0.47, 0.60).
- **Too pessimistic with long idle times:** `ghz_40` (0.15, 0.41), `ghz_60` (0.02,
  0.24) and `bv_24` (0.06, 0.26). The cause has not been investigated.
- **Too optimistic on wide hidden-shift circuits:** `shift_100` (0.23, 0.06) and
  `shift_80` (0.36, 0.23). The mean error of the large group is close to zero only
  because these two effects cancel.

## ibm_fez, 2026-12-31

Run `ibm_fez-20261231T1548`, job `dcr8kt8q40ec73fveuug`, same circuits, criteria, model
and script. The predictions were pushed in commit `299f66f` before the job was sent.

| Circuits | Right side of 0.5 | Best constant answer | Mean absolute error | Proxy: right side | Proxy: error | Criteria |
|---|---|---|---|---|---|---|
| 3 to 12 qubits | 15 of 17 | 9 | 0.086 | 14 of 17 | 0.201 | met |
| 24 to 100 qubits | 15 of 16 | 15 | 0.108 | 4 of 16 | 0.517 | **not met** |

Without the echo circuits: 14 of 17 on the right side, error 0.146.

- **Why the large group fails:** only `shift_24` reached 0.5, so "none runs" is also
  right 15 times and criterion 2 fails. The other three criteria hold. The set of
  large circuits was too hard for this processor to test the decision.
- **The three wrong decisions are all too optimistic:** `qpe_6` (0.54 predicted,
  0.39 measured), `adder_2` (0.65, 0.41) and `shift_40` (0.64, 0.43).
- **The same trends as on `ibm_kingston`:** too optimistic on hidden-shift circuits
  (`shift_60`: 0.46, 0.19), too pessimistic on `ghz_40` (0.11, 0.26) and `ghz_60`
  (0.01, 0.18). `random_echo_24x4` is also far off (0.46, 0.20).

## Limits

Two processors of the same family (Heron) on the same day. Nothing here tests
error mitigation, partial QEC or FTQC.
