# Handoff for Junik and Hangoo (Dec 7): verify the π0.5 baselines, add two figures

Written 2026-12-07. The paper is due **Dec 8**. Every result in the paper exists already (status:
[`HANDOFF.md`](HANDOFF.md)). What's missing is an independent check of the π0.5-signal baselines and two figures. Each
track below is self-contained and takes about 4–5 hours. It is written so that you can hand this file to your own
coding agent.

**Cutoff: push by noon PT, Dec 8** (Darin may move it). Anything that would change a number in the paper goes in your
pull request description: Darin decides what goes in the paper and edits it in Overleaf.

## 0. Setup (both tracks, ~20 min)

1. Clone `https://github.com/DarinAnthony/help-your-robot`. Ask Darin for write access if you don't have it.
2. Create your own branch: `git checkout -b junik/verify` or `git checkout -b hangoo/figures`.
3. Python 3.10+ with `numpy`, `scipy`, `matplotlib`. No GPU, simulator or π0.5 model is needed.
4. From the [team Drive folder](https://drive.google.com/drive/folders/1RxcadsQAg2PgNEnzmjv_6v180c9aNcb2), download
   these into the repo at the same relative paths:
   - `data/shelf_pnp/pi05_trees/full1_e16/` (main π0.5 trees: 16 steps per chunk; includes `dinov2_vits14.npz`)
   - `data/shelf_pnp/pi05_trees/full1/` (earlier trees: 8 steps per chunk)
5. **Reproduce first.** From the repo root:

   ```bash
   python scripts/help_eval.py --trees data/shelf_pnp/pi05_trees/full1_e16 --family pi05 --out reports/help_eval/pi05_e16
   git diff --stat reports/help_eval/pi05_e16/
   ```

   This takes a few minutes. The diff of `summary.md` should be empty (the PNGs may differ by a few bytes, and
   another machine may change a last digit here and there). If whole numbers move, stop and tell Darin: that is a
   finding in itself.

## Rules (for you and your agent)

- **Don't change any existing number.** New methods and checks get their own `np.random.default_rng(seed)`, so every
  row already in `summary.md` stays identical. Rerun the command in step 0, item 5, after your changes and check that the old rows are
  unchanged.
- Fit on **train**, tune on **cal**, and look at **test** only to report.
- Don't edit `reports/final/paper/main.tex` or `reports/final/report.md`. Put the text you'd add in your PR description.
- Commit small and often, with messages that say what changed. Push your branch and open a pull request to `main`;
  Darin merges. Don't push to `main` directly. Both tracks touch `scripts/help_eval.py`, so keep your changes in
  separate functions to avoid merge conflicts.

## Where the code is

| What | Where |
|---|---|
| Tree loading, scoring (`rollout`), `decision_points`, `default_success` | `helpsim/help/trees.py` |
| π0.5 signals: `SPREAD_KEY`, `Probe`, `SignalModel("spread"/"probe"/"both")`, `conformal_tau`, `attach_scores` | `helpsim/help/vla.py` |
| Evaluation: folds, `tune()`, `vla_setup`, `vla_methods`, `vla_predictor_metrics`, `figures`, `summary_md` | `scripts/help_eval.py` |
| Method definitions (B1–B14, Ours-VLA) | report §5.1, and the paper's Section V |

A tree's nodes have spread statistics under `spread`: `arm_std_exec` (used), `arm_std_chunk`, `arm_end_std`,
`grip_std_exec`. The probe's input is the 2,048-d backbone features stored in each tree's `tree_<seed>.npz`.

---

## Track A (Junik): verify the π0.5-signal baselines

### A1. Review the code for test leakage (1–2 h)

Read `vla_setup`, `vla_methods` and `vla_predictor_metrics` in `scripts/help_eval.py`, and all of `helpsim/help/vla.py`.
For each of B10, B11, B12, B13, B14, B9′ and Ours-VLA, write down where each fitted or tuned quantity comes from
(train, cal or test):

- the models' weights;
- the PCA size and L2 penalty, which are chosen by cal likelihood in `SignalModel.fit`;
- Platt scaling;
- the thresholds τ, from `tune(cal, ...)`;
- the conformal τ, from `conformal_tau(..., cal, eps)`;
- the score bins and prior quantiles in `vla_setup`;
- the out-of-fold scores, from `attach_scores`.

*Done when:* a table of those sources is in your PR description, and any line that touches test for anything other
than scoring is flagged.

### A2. Shuffled-label probe check (1 h)

Add `scripts/check_probe_shuffle.py`. It loads the `full1_e16` trees with the same folds as `evaluate()` in
`scripts/help_eval.py`. It fits `SignalModel("probe")` (and `"both"`) on train and cal with the **success labels
shuffled across starts**: permute whole starts, not decision points, so that labels stay consistent within a start.
It then reports the test AUROC against the **true** labels, over 20 shuffles.

The labels come from `default_success(tree, path)`, which `SignalModel._raw` calls. Wrap or patch that call in the
script rather than changing `vla.py`.

*Done when:* the script prints the mean and range of the shuffled AUROC, next to the real one (0.58 for the probe on
`full1_e16`; see `summary.md`). Expected: about 0.5. If it stays well above 0.5, the probe is learning something other
than success, such as which object it is. Say so in the PR.

### A3. Conformal check for B12 (1 h)

B12 always asks on both tree sets, because `conformal_tau` finds no τ on cal with at most ε = 0.1 or 0.2 failures
among the allowed attempts. Add a small function, called from the pi0.5 section of `summary_md`, that reports:

- on cal, the lowest failure rate achievable among the top-k scored decision points, for every k (shown as a curve or
  a few values), which shows why ε = 0.1 and 0.2 are unreachable;
- on test, for ε = 0.3, 0.4 and 0.5: the τ chosen on cal, then the failure rate and count among the test decision
  points it allows.

*Done when:* these lines are in `reports/help_eval/pi05_e16/summary.md` and `pi05_full1/summary.md`, every old row is
unchanged, and your PR has a sentence on what they show.

### A4. Hand-check five trees (30 min)

Pick five `full1_e16` test trees. By hand, from `trees.jsonl` (path `C` = continue, `R` = reset), work out the reward
of "never ask" and "always ask" under the default costs: +10 success, −3 ask, −0.5 per failed attempt, −5 more for
`off_shelf`. Compare with `rollout()` in `helpsim/help/trees.py`.

*Done when:* the five comparisons are in your PR.

**Your PR description should end with** a one-line contributions entry for the paper, e.g. "verified the π0.5-signal
baselines: leakage review, shuffled-label probe check, conformal coverage check".

---

## Track B (Hangoo): spread fields, two figures, number check

### B1. Which spread statistic predicts failure? (1 h)

Add a `--vla-spread-key` option to `scripts/help_eval.py` that sets `helpsim.help.vla.SPREAD_KEY`. The default stays
`arm_std_exec`, so the existing results don't change. Run the following with `--quick` for each of `arm_std_chunk`,
`arm_end_std` and `grip_std_exec`, with `--out reports/help_eval/pi05_e16_spread_<key>`:

```bash
python scripts/help_eval.py --trees data/shelf_pnp/pi05_trees/full1_e16 --family pi05 --quick \
    --vla-spread-key <key> --out reports/help_eval/pi05_e16_spread_<key>
```

*Done when:* a short table in `reports/help_eval/pi05_e16_spread.md` gives, for each key: the spread predictor's test
AUROC, B10's reward, and Ours-VLA − B14 at the default costs. Add one sentence on which key predicts failure best.

### B2. Predictor-quality figure for the π0.5 signals (1–1.5 h)

In `figures()` in `scripts/help_eval.py`, for `family == "pi05"` only, add `vla_predictors.png`. It has two panels:

- AUROC on test for V0, V1, spread, probe and both, as bars;
- a reliability diagram (binned predicted vs. observed success) for spread, probe and both.

The numbers already exist in `res["predictors"]` and `vla_predictor_metrics`. Reuse the style of the existing
`reliability_v0_v1.png`.

*Done when:* the PNG is made by the normal run (the step 0, item 5 command, without `--quick`) and linked in `summary.md`, with a
two-sentence caption in your PR.

### B3. Success vs. help rate for the VLA methods (1 h)

Also in `figures()`, for `pi05` only, add `vla_success_vs_help.png`: success rate against help rate as c_help sweeps
{1, 2, 3, 5, 8} at c_fail = 0.5, for Ours-VLA, B14, B10, B6′ and B3. Reuse the existing `success_vs_help.png` code;
it reads `res["costs"][f"{h},{c_fail}"]["methods"]`.

*Done when:* the PNG is made by the normal run and linked in `summary.md`.

### B4. Number check of the paper (1 h)

Open the paper in Overleaf (ask Darin for the link). For every number in the abstract, the π0.5 section (Section VI-E)
and Tables I–IV, find its source in `reports/help_eval/*/summary.md` and mark it OK or a mismatch. The sources are:

- expert splits: `expert`, `expert_split1`–`4`;
- fresh starts: `expert_fresh_frames`;
- objects too big to grasp: `expert_big`;
- π0.5 at 16 steps: `pi05_e16`;
- π0.5 at 8 steps: `pi05_full1`.

*Done when:* `reports/final/number_check.md` lists each number, its source file and the line, and OK or the mismatch.

**Your PR description should end with** a one-line contributions entry for the paper.

---

## Optional, only if a track finishes early

- **Drawer repeat (stretch, 2–3 h).** The π0.5-signal rows are only switched on for `--family pi05`: see the
  `vla_setup(...) if family == "pi05"` line in `evaluate()`. The drawer π0.5 data (Drive `data/pi05_drawer/`, 75
  episodes) has one path per episode, not full trees, and spread but no probe features. Enabling spread-only B10–B12
  for `--family drawer` is a real code change, and with 29 test episodes the result will be noisy. Ask Darin before
  starting.
- Review each other's PR.
