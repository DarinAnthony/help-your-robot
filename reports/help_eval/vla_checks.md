# Checks on the π0.5-signal baselines (HANDOFF T1, T3–T9)

Made by `scripts/vla_checks.py` at the default costs. Models are fitted on train and tuned on calibration starts. The
numbers are in `vla_checks.json` in each run's folder. "8 steps" is `pi05_full1`, "16 steps" is `pi05_e16` (the paper's main
π0.5 data). Both have 162 train, 36 calibration and 222 test starts. The rerun gives the same B10–B14 and Ours-VLA
scores as the summaries on main, up to 0.01.

## For the paper

1. **B12's signal.** The report (§7.5) and the paper's π0.5 table say B12 uses the spread. In `help_eval.py` it uses
   spread + probe. Its score on these data is −3.00 (always asks).
2. **The probe at 16 steps is not clearly better than chance.** Its test AUROC is 0.58; with shuffled labels the same
   probe gives 0.33 to 0.62 over 10 seeds.
3. **The prompt names the object.** π0.5's prompt contains the object's name, so its features and spread can carry the
   object's identity. The docstring of `vla.py` says no method there sees it.

## Results

| Check | 8 steps | 16 steps |
|---|---|---|
| T1. Spread field, test AUROC: `arm_std_exec` (used) | 0.71 | 0.70 |
| `arm_std_chunk` | 0.72 | 0.72 |
| `grip_std_exec` | 0.74 | 0.75 |
| T3. B12: attempts made on test (ε = 0.1 and 0.2) | 0 | 0 |
| T4. Probe, test AUROC | 0.69 | 0.58 |
| Probe with shuffled labels, 10 seeds: mean (range) | 0.52 (0.34–0.62) | 0.48 (0.33–0.62) |
| T5. B14 − B10 (spread alone) | +0.19 [−0.15, 0.49] | −0.09 [−0.32, 0.17] |
| B14 − B13 (probe alone) | +0.10 [−0.21, 0.37] | −0.01 [−0.04, 0.01] |
| T6. Ours-VLA, 3 score bins (used) | −3.03 | −2.42 |
| Ours-VLA, 2 score bins | −3.05 | −2.43 |
| Ours-VLA, root score not in the prior | −2.99 | −2.28 |

- **T1:** `grip_std_exec` predicts best, also by calibration likelihood. The main results keep `arm_std_exec`.
- **T3:** B12 makes no attempt, so it has no failure rate to compare with ε.
- **T5:** combining the two signals does not significantly beat either one alone.
- **T6:** the number of bins does not matter. Leaving the root score out of the prior is no worse.

## T7. Which signal predicts success?

![8 steps](pi05_full1/predictors.png)
![16 steps](pi05_e16/predictors.png)

*Each panel compares a predictor's success probability with the observed success rate, over all test decision points
(824 at 8 steps, 816 at 16 steps). The spread is the best calibrated of the five in both collections and has an AUROC of
0.71 and 0.70. Adding the probe to the spread does not raise the AUROC (0.69 and 0.58). At 16 steps the images rank
best (0.74). Only 4% and 6% of the decision points are successes, so these numbers rest on few positives.*

## T8. Success against failed attempts

![8 steps](pi05_full1/success_vs_failures_vla.png)
![16 steps](pi05_e16/success_vs_failures_vla.png)

*HANDOFF asks for success against help rate. A third failure forces an ask, so help rate = 1 − success for every method
and that plot is a single straight line. These plots show success against failed attempts instead, as the cost of a
failed attempt goes from 0.5 to 2 (asking costs 3). Higher and further left is better; equal points overlap. At 16 steps
Ours-VLA matches the success of B13 and B14 with fewer failed attempts. At 8 steps it lies below the thresholds.*

## T9. Drawer task

37 train, 9 calibration and 29 test starts; the trees have the spread but no probe features.

| Method | Test score |
|---|---|
| B10 learned spread threshold | 6.22 [3.83, 8.21] |
| Never ask | 6.22 [3.83, 8.24] |
| B11 raw spread threshold | 5.81 [3.40, 7.84] |
| B12 conformal (ε = 0.1 and 0.2) | 0.47 [−1.45, 2.74] |
| Always ask | −3.00 |

- B10 scores the same as never asking, so the spread adds nothing here.
- B12 makes 15 attempts and 2 fail (13%; targets 10% and 20%).
- Test AUROC: `arm_std_exec` 0.71, `base_std_exec` 0.71, `arm_std_chunk` 0.68, `grip_std_exec` 0.67.

The code and this page were written with Claude.
