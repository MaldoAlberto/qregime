# Results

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

One processor on one day is one sample. The protocol asks for a second processor
before the claim "validated on hardware". Nothing here tests error mitigation,
partial QEC or FTQC.
