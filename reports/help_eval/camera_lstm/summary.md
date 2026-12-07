# Camera LSTM: results

A learned help policy. An LSTM reads the decision points of an episode in order and outputs the value of each action;
it asks for help when every action is worth less than asking. Its state is carried from attempt to attempt.

- **Input at each decision point:** both cameras (frozen DINOv2, PCA), 7 joint angles, gripper opening, the attempt
  history and the last action. These are the inputs of B6′, plus the last action. No object facts.
- **Training:** double Q-learning on the recorded trees, 3 pairs of networks, train + calibration starts only. At 16 steps
  per chunk, cross-validation chose the "points" loss of `camera_lstm.py` instead of double Q-learning.
- **Settings and checkpoint:** chosen by 5-fold cross-validation (2 repeats) on train + calibration starts.
- **Costs:** the default (help 3, failed attempt 0.5). Scores are mean reward per episode, with 95% bootstrap CIs.

## Both robots, every baseline

Mean reward on the test starts. The scripted expert's trees were re-recorded for this table (see below).

| Method | Scripted expert (472) | π0.5, 8 steps per chunk (222) | π0.5, 16 steps per chunk (222) |
|---|---|---|---|
| **Camera LSTM** | **1.46** | −2.91 | −2.57 |
| Camera LSTM, whole trajectory | 1.15 | – | – |
| Ours-vision (A9) | 1.14 | −3.03 | −2.34 |
| Ours-VLA | 1.12 | −3.03 | −2.42 |
| Ours-VLA, signals in observations only | 1.15 | −3.00 | −2.28 |
| A6 Ours + raw spread | 1.15 | −2.98 | −2.39 |
| B6′ threshold on images | 0.88 | −2.91 | **−2.27** |
| B9′ fitted Q, VLA features | 1.15 | −2.96 | −2.49 |
| B10 learned spread threshold | 0.70 | −2.94 | −2.43 |
| B11 raw spread threshold | 0.72 | −3.13 | −2.57 |
| B12 conformal, ε = 0.1 | −1.10 | −3.00 | −3.00 |
| B12 conformal, ε = 0.2 | −0.35 | −3.00 | −3.00 |
| B13 probe threshold | 0.95 | −2.85 | −2.52 |
| B14 spread + probe threshold | 1.00 | **−2.75** | −2.52 |
| Never ask | 0.72 | −3.25 | −2.72 |
| Always ask | −3.00 | −3.00 | −3.00 |

Bold: best in the column among these rows. A5 and A8, not in this table, score higher at 16 steps (−2.11 and −2.06). The
π0.5 columns, except the LSTM, are from `pi05_full1/summary.md` and `pi05_e16/summary.md`. More checks on B10–B14 and
Ours-VLA are in `vla_checks.md`.

- **Scripted expert:** the LSTM is ahead of B14 by +0.46 [0.11, 0.82].
- **π0.5:** the LSTM is not ahead. At 8 steps it scores below B14. At 16 steps: LSTM − A9 = −0.23 [−0.55, 0.07];
  LSTM − B6′ = −0.20 [−0.39, 0.04] (B6′ refitted here scores −2.37); LSTM − never ask = +0.15 [−0.25, 0.51].

## The LSTM in detail

| Method | Scripted expert, original trees (488) | π0.5, 8 steps | π0.5, 16 steps |
|---|---|---|---|
| Camera LSTM | 1.51 [0.90, 2.11] | −2.91 [−3.39, −2.39] | −2.57 [−3.11, −2.00] |
| Camera LSTM, state reset at every attempt | 1.52 [0.93, 2.09] | −2.81 [−3.26, −2.29] | −2.36 [−2.92, −1.75] |
| Ours-vision (A9) | 1.17 | −3.03 | −2.34 |
| B6′ | 0.74 | −2.91 | −2.27 |
| Never ask | 0.60 | −3.25 | −2.72 |

- **Scripted expert:** LSTM − A9 = +0.34 [0.01, 0.67]; LSTM − B6′ = +0.77 [0.41, 1.15].
- **Held-out scores on train + calibration starts**, settings also chosen out of fold: scripted expert 1.08 (LSTM) and
  0.84 (A9); π0.5 at 16 steps −1.43 (LSTM), −1.34 (A9) and −1.54 (B6′).
- **π0.5 test objects.** The LSTM is weakest on the objects too big to grasp, which never appear in training:

| Test objects | Starts | LSTM, 8 steps | B14, 8 steps | LSTM, 16 steps |
|---|---|---|---|---|
| Familiar | 72 | −0.92 | −1.37 | −1.72 |
| Orange | 30 | −3.03 | −3.00 | +1.18 |
| Metal spoon | 30 | −4.08 | −3.87 | −3.78 |
| Too big (orange@3, tomato@2, wooden_ball@3) | 90 | −4.06 | −3.40 | −4.10 |

- **Memory** across attempts does not help on either robot.

![Training curves](curves.png)

## The re-recorded expert trees

The expert trees were re-recorded with every tick (`collect_traj.py`): the same starts, 1,224 of 1,265 trees (41 were
lost when the recording ran out of memory). Some attempts ended differently (879 trees have every outcome as before),
so every method below was refitted and scored on this data (472 test starts). For the baselines
that use π0.5's signals, the fine-tuned π0.5 only looks at the expert's decision points; it
does not act (`pi05_on_expert.py`).

- LSTM − B14 = +0.46 [0.11, 0.82]. 145 test starts are also in π0.5's fine-tuning demos; on the other 327 the
  difference is +0.54 [0.14, 0.95].
- The whole trajectory made the LSTM worse: −0.31 [−0.59, −0.06]. It was tuned less: the network size is the one chosen
  for decision points.

## Caveats

- The test starts were scored for more than one version of the LSTM: four on the expert (1.32 and 1.35 for the two
  before this one) and three on π0.5 at 8 steps (−2.77, −2.86, −2.91). At 16
  steps one version was scored. The larger networks below were also logged on the expert's
  test starts. Settings were never chosen on test.
- Larger and longer training overfits: 3 layers of 256 for 5,000 epochs gave held-out 0.73 to 0.82 (`lstm_gpu.py`).
- `lstm_gpu.py`'s π0.5 settings were stopped early and not scored on test.

## Reproduce

    GRID=wide python scripts/camera_lstm.py cv    --trees <expert trees> --family expert --out <dir>
    GRID=wide python scripts/camera_lstm.py final --trees <expert trees> --family expert --out <dir>
    python scripts/camera_lstm.py cv    --trees <pi05 full1 trees> --family pi05 --out <dir>
    python scripts/camera_lstm.py final --trees <pi05 full1 trees> --family pi05 --out <dir>
    (the same two commands with the pi05 full1_e16 trees)
    python scripts/collect_traj.py ; python scripts/embed_traj.py ; python scripts/traj_lstm.py ; python scripts/pi05_on_expert.py

The code and this summary were written with Claude.
