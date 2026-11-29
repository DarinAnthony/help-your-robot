# Reward by hidden difficulty at the default costs

c_help = 3, c_fail = 0.5; B6 threshold 0.06, A7 back-off strength 0.5 (tuned on cal).

Each cell: reward (success rate, failed attempts per episode).

## original test

| difficulty | n | B1 never ask | B6 V_k threshold | Ours | A7 |
|---|---|---|---|---|---|
| easy | 149 | +10.00 (1.00, 0.00) | +10.00 (1.00, 0.00) | +9.99 (1.00, 0.02) | +9.40 (0.96, 0.15) |
| recoverable | 99 | -0.97 (0.26, 2.37) | -1.35 (0.20, 1.66) | +0.31 (0.33, 1.75) | +1.46 (0.41, 1.54) |
| infeasible | 240 | -4.58 (0.00, 2.87) | -3.62 (0.00, 1.03) | -3.54 (0.00, 0.96) | -3.59 (0.00, 1.01) |

## fresh

| difficulty | n | B1 never ask | B6 V_k threshold | Ours | A7 |
|---|---|---|---|---|---|
| easy | 255 | +10.00 (1.00, 0.00) | +10.00 (1.00, 0.00) | +9.71 (0.98, 0.07) | +9.64 (0.98, 0.11) |
| recoverable | 181 | -2.54 (0.15, 2.52) | -2.51 (0.12, 1.81) | -0.55 (0.26, 1.73) | +1.38 (0.40, 1.48) |
| infeasible | 444 | -4.57 (0.00, 2.88) | -3.64 (0.00, 1.16) | -3.71 (0.00, 1.30) | -3.71 (0.00, 1.30) |
