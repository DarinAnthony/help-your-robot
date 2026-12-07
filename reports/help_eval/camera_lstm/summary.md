# Camera LSTM: results

A learned help policy. An LSTM reads the decision points of an episode in order and outputs the value of each action;
it asks for help when every action is worth less than asking. Its state is carried from attempt to attempt.

- **Input at each decision point:** both cameras (frozen DINOv2, PCA), 7 joint angles, gripper opening, the attempt
  history and the last action. These are the inputs of B6′, plus the last action. No object facts.
- **Training:** double Q-learning on the recorded trees, 3 pairs of networks, train + calibration starts only.
- **Settings and checkpoint:** chosen by 5-fold cross-validation (2 repeats) on train + calibration starts.
- **Costs:** the default (help 3, failed attempt 0.5). Scores are mean reward per episode, with 95% bootstrap CIs.

## Test scores

| Method | Scripted expert (488 starts) | π0.5, run full1 (222 starts) |
|---|---|---|
| **Camera LSTM** | **1.51** [0.90, 2.11] | −2.91 [−3.39, −2.39] |
| Camera LSTM, state reset at every attempt | 1.52 [0.93, 2.09] | −2.81 [−3.26, −2.29] |
| Ours-vision (A9) | 1.17 | −3.03 |
| B6′ (threshold on images) | 0.74 | −2.91 |
| B14 (threshold on π0.5's spread + probe) | see below | **−2.75** [−3.16, −2.30] |
| Always ask | −3.00 | −3.00 |
| Never ask | 0.60 | −3.25 |

- **Scripted expert:** LSTM − A9 = +0.34 [0.01, 0.67]; LSTM − B6′ = +0.77 [0.41, 1.15]. With settings also chosen out
  of fold, the held-out scores on train + calibration starts are 1.08 (LSTM) and 0.84 (A9).
- **π0.5:** the LSTM scores below B14. It is ahead on the familiar objects and behind on the objects too big to grasp,
  which never appear in training:

| Test objects | Starts | Camera LSTM | B14 |
|---|---|---|---|
| Familiar | 72 | −0.92 | −1.37 |
| Orange | 30 | −3.03 | −3.00 |
| Metal spoon | 30 | −4.08 | −3.87 |
| Too big (orange@3, tomato@2, wooden_ball@3) | 90 | −4.06 | −3.40 |

- **Memory** across attempts does not help on either robot.

![Training curves](curves.png)

## B14 and whole trajectories on the scripted expert

The expert trees were re-recorded with every tick (`collect_traj.py`): the same starts, 1,224 of 1,265 trees (41 were
lost when the recording ran out of memory). Some attempts ended differently (879 trees have every outcome as before),
so every method below was refitted and scored on this data (472 test starts). For B14, the fine-tuned π0.5 only looks at the expert's decision points; it
does not act (`pi05_on_expert.py`).

| Method | Test |
|---|---|
| **Camera LSTM (decision points)** | **1.46** |
| Camera LSTM, whole trajectory (cameras at 1 Hz, robot readings at 5 Hz) | 1.15 |
| Ours-vision (A9) | 1.14 |
| B14 | 1.00 |
| B6′ | 0.88 |
| Never ask | 0.72 |

- LSTM − B14 = +0.46 [0.11, 0.82]. 145 test starts are also in π0.5's fine-tuning demos; on the other 327 the
  difference is +0.54 [0.14, 0.95].
- The whole trajectory made the LSTM worse: −0.31 [−0.59, −0.06]. It was tuned less: the network size is the one chosen
  for decision points.

## Caveats

- The test starts were scored for more than one version of the LSTM: four on the expert (1.32 and 1.35 for the two
  before this one) and three on π0.5 (−2.77, −2.86, −2.91). The larger networks below were also logged on the expert's
  test starts. Settings were never chosen on test.
- Larger and longer training overfits: 3 layers of 256 for 5,000 epochs gave held-out 0.73 to 0.82 (`lstm_gpu.py`).
- `lstm_gpu.py`'s π0.5 settings were stopped early and not scored on test.

## Reproduce

    GRID=wide python scripts/camera_lstm.py cv    --trees <expert trees> --family expert --out <dir>
    GRID=wide python scripts/camera_lstm.py final --trees <expert trees> --family expert --out <dir>
    python scripts/camera_lstm.py cv    --trees <pi05 full1 trees> --family pi05 --out <dir>
    python scripts/camera_lstm.py final --trees <pi05 full1 trees> --family pi05 --out <dir>
    python scripts/collect_traj.py ; python scripts/embed_traj.py ; python scripts/traj_lstm.py ; python scripts/pi05_on_expert.py

The code and this summary were written with Claude.
