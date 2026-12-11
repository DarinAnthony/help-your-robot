# Handoff: asking for help with π0.5 (Dec 5 → Dec 8)

Written 2026-12-05. The report is due **Dec 8**. This page says what the last phase of the project is, who is doing
what, and which baselines teammates can take. To claim a task, put your name after `owner:` and commit (same as
[`TASKS.md`](TASKS.md)). Background: [`EXPLAINER.md`](EXPLAINER.md) and [`../TEAM_GUIDE.md`](../TEAM_GUIDE.md).

## Status (Dec 7): every result is in; what's left is review

All the numbers exist. The paper is `reports/final/paper/main.tex` (mirrored in Overleaf), and
`reports/final/report.md` is the long version. Result files:

| Trees | Summary | Headline |
|---|---|---|
| Expert, main split + 4 more splits | `reports/help_eval/expert*/summary.md`, `reports/help_eval/expert_splits.md` | Ours-vision − B6′ = +0.41 [0.11, 0.73] |
| Expert, 880 fresh starts | `reports/help_eval/expert_fresh_frames/summary.md` | +0.47 [0.22, 0.72], ahead at all 15 costs |
| Expert, objects too big to grasp | `reports/help_eval/expert_big/summary.md` | the planner gives up soonest |
| π0.5 `full1`, 8 of 32 chunk steps executed | `reports/help_eval/pi05_full1/summary.md` | Ours-VLA − B14 = −0.28 [−0.52, −0.01] |
| π0.5 `full1_e16`, 16 steps (main π0.5 result) | `reports/help_eval/pi05_e16/summary.md` | Ours-VLA − B14 = +0.10 [−0.19, +0.40]; ahead at 14 of 15 costs, 7 significantly |

π0.5 was fully fine-tuned on Iris: 8,000 steps on 4 H100s, checkpoint `full1/7999`. The trees are in
`data/shelf_pnp/pi05_trees/full1` and `full1_e16`; only `full1` is on Drive so far. Executing 16 steps per chunk instead
of 8 nearly doubled first-attempt success in a sweep (23% vs. 13%); see report §7.6.

**Tasks for Junik and Hangoo, written for their coding agents: [`HANDOFF_DEC7_TEAM.md`](HANDOFF_DEC7_TEAM.md).**

**What still needs a person** (most important first). The paper's π0.5 result rests on code only Darin has read:

1. **Review the VLA baseline code** (T1–T6 below): `helpsim/help/vla.py` and `vla_setup` / `vla_methods` in
   `scripts/help_eval.py`. Check that every threshold and model setting is chosen on cal or train only, never on test.
2. **Shuffled-label probe check** (T4): the probe's AUROC with shuffled labels should be about 0.5. Not done yet.
3. **Conformal check** (T3): the failure rate on test among the attempts B12 allows. B12 always asks on both π0.5
   tree sets: no τ reaches ε = 0.1 or 0.2 on cal.
4. **Check the paper's numbers** against the summary files above, in Overleaf.
5. **Fill in the paper's three blue placeholders:** Hangoo's and Junik's contributions, and the AI-disclosure sentence
   about what we checked ourselves.

Optional if there's time: T1's spread-field comparison, T7 and T8 figures for the VLA methods, T9 on the drawer.

## Update (Dec 6): the main result is now vision only

The robot is no longer given the object's size, mass or friction: everything comes from the cameras, its own joints and
how each attempt failed. The headline comparison is **Ours-vision** (belief planner, difficulty prior from the start
images; `A9` in the result files) against **B6′** (threshold on the image success predictor V1). At default costs it is
1.17 vs 0.76 (+0.41 [0.11, 0.73]); it wins when failed attempts are cheap, ties at moderate failure costs, and trails when
they are expensive (report §6.0). The fresh-start and data-split confirmations are running. The object-feature results
(old "Ours" vs B6) stay in the report as the privileged setting (§6.1–6.9). We also added three unseen objects too big
to grasp (orange ×3, wooden ball ×3, tomato ×2; report §4). For the π0.5 baselines below nothing changes: spread and the
probe are visual already, and Ours-VLA's prior comes from images.

## The goal in one paragraph

A π0.5 robot policy tries to put an object on a shelf. Before each try it can **try**, or **ask a human for help**
(which costs points but always succeeds). We want it to ask only when trying is likely to fail. Our signals come from
π0.5 itself, at the current scene:

- **Spread:** sample about 8–16 action chunks from the same observation and measure how much they disagree.
- **Probe:** read π0.5's internal activations for the same observation and train a small model on them to predict success.

**Main method (Ours-VLA):** the belief planner we already have (Bayes update over hidden difficulty after every try,
then plan), with spread and probe as its observations. Unlike a threshold, it remembers earlier failures: two
uncertain tries in a row push it toward asking.

**Core comparison:** thresholding a success predictor built from the same signals (ask if P(success) < τ). This is
what most prior work does (SAFE, KnowNo, ThriftyDAgger, VLAConf), so it's the baseline we have to beat.

## Pipeline

```
 train π0.5 (Iris H100s)
        │
        ▼
 run π0.5 in sim → trees            at every decision point log: spread (N sampled chunks),
 (every try/ask branch, per start)  activations (pooled hidden states), camera frame, outcome
        │
        ▼
 fit predictors on train starts     P(success | spread), P(success | probe), P(success | both); calibrate on cal
        │
        ▼
 score every help policy on test starts with scripts/help_eval.py (same folds, same costs, same tables)
```

Everything after the trees runs **offline on a laptop CPU**. No GPU or simulator is needed for the baselines.

## Who does what

| Track | Owner | Status |
|---|---|---|
| Train a stronger π0.5 (full fine-tune on 4 GPUs, ~14 epochs vs ~1.2 on Colab) | Darin | Done (Dec 6): `full1`, 8,000 steps on 4 H100s |
| Log activations from π0.5 (the probe's input) | Darin | Done: the server returns pooled backbone features (`--features`) |
| Collect π0.5 trees with spread + activations | Darin | Done: `full1` (8 steps per chunk) and `full1_e16` (16 steps), 420 trees each |
| Ours-VLA (belief planner with spread/probe observations) | Darin | Done; results in `reports/help_eval/pi05_e16/` |
| **Baselines, figures, π0.5 results section** | **Teammates A and B** | Rows and numbers done by Darin; **review still open** (see Status) |
| Report sections for the new results | Everyone | Written (paper + report §7.5–7.6); needs a teammate's number check |

**Existing π0.5 data you can start on now** (already has spread at every decision point, 5 samples):

- `data/shelf_pnp/pi05_trees/run1/` holds shelf π0.5 trees: 66 start × condition pairs (36 train / 9 cal / 21 test). The current π0.5
  is weak (17 of 21 test starts are infeasible for it), so the numbers will be noisy, but the code will carry over
  unchanged to the new trees.
- `data/shelf_pnp/pi05_eval/run1/` holds shelf π0.5 episodes with spread (no branching).
- The drawer π0.5 trees (see `reports/help_eval/pi05_drawer/`) also have spread, and A6 already runs on them.

Download from the team Drive folder (`help-your-robot/data/`) if you don't have `data/` locally. The current
results on these trees are in `reports/help_eval/pi05/summary.md`.

## Baselines

Every baseline is a function `policy(v) -> "A" | "D" | "ask"` scored by `score()` in `scripts/help_eval.py`. To add
one, write it in `helpsim/help/policies.py`, add it to the `methods` dict in `evaluate()` in `scripts/help_eval.py`,
and tune any threshold on the **cal** fold with `tune()` (never on test). Run:

```bash
source env.sh
$PY scripts/help_eval.py --trees data/shelf_pnp/pi05_trees/run1 --family pi05 --out reports/help_eval/pi05 --quick
```

### Already done (no work; they rerun automatically on the new trees)

| ID | Baseline | What it does |
|---|---|---|
| B1 | Never ask | Always try. Lower bound. |
| B2 | Always ask | Ask at once. |
| B3 | Ask after k failures | Try k times, then ask; k tuned on cal. |
| B4 | Random asking | Asks at random, at the same rate as Ours. Checks that *when* we ask matters. |
| B5/B6 | Threshold on V_k | Logistic success predictor on the robot's state; ask if below τ. |
| B6' | Threshold on V1 | Same, from DINOv2 image features (needs `scripts/embed_trees.py` run on the new trees). |
| B8 | QMDP | Belief planner shortcut. |
| B9 | Fitted Q-iteration | Offline RL on the trees. |
| O1/O2 | Oracles | Upper bounds: knows the difficulty / knows every outcome. |

### π0.5-signal baselines: run on the final trees, need a reviewer

**Update (Dec 7):** every row below has numbers on both π0.5 tree sets (`pi05_full1`, `pi05_e16`). A box is ticked when
its code and numbers exist. The review in each task is still open unless it says otherwise.

**Update (Dec 6, Darin):** first drafts of T1–T6 and Ours-VLA are in the code, so the evaluation could be tested
end to end before the new trees arrive:

- `helpsim/help/vla.py`: the success predictors `SignalModel("spread" | "probe" | "both")`, out-of-fold scores
  (`attach_scores`), Ours-VLA's prior (`ScorePrior`), the raw-spread rule, the conformal τ, and B9′'s features;
- `vla_setup` / `vla_methods` in `scripts/help_eval.py`: the rows B10–B14, B9′, A6 and Ours-VLA, with a summary section
  "pi0.5's own signals". Run with `--family pi05`; they appear only when the trees carry spread (and probe features).

The drafts run on `pi05_trees/run1`, but those trees have almost no successes, so nothing has been checked on real
data yet. **Nobody has reviewed this code.** Each task below is now "check it, test it, finish it", still about half
a day each:

- [x] **T1. Spread threshold, B10** (owner: _____). Runs with `SPREAD_KEY = "arm_std_exec"`; AUROC 0.70 (e16). The other fields are not compared yet
  - Review `SignalModel("spread")` (log spread + attempt index, logistic, Platt on cal). Try the other spread fields
    (`arm_std_chunk`, `grip_std_exec`; `vla.SPREAD_KEY`) and report which predicts failure best (AUROC on test).
  - *Done when:* the field choice is justified in a sentence and B10's AUROC and calibration sit next to V0's.
- [x] **T2. Raw spread threshold, B11** (owner: _____). e16: B10 −2.43, B11 −2.57, so the learned model helps a little
  - Review `raw_threshold` / `spread_grid`. Does the learned model (B10) add anything over the raw rule?
  - *Done when:* a one-line answer with numbers is in §7.5.
- [ ] **T3. Conformal threshold, B12** (owner: _____). Runs, and always asks on both tree sets; the test failure-rate check is not added
  - Review `conformal_tau` (KnowNo / SAFE style; papers in `docs/READING_GUIDE.md`). **Still to add:** the
    empirical failure rate among attempted decisions on test, against the target ε = 0.1, 0.2.
  - *Done when:* that check is in the summary and the report.
- [ ] **T4. Probe threshold, B13** (owner: _____). Runs; AUROC 0.69 (full1), 0.58 (e16). **Shuffled-label check not done**
  - Review `SignalModel("probe")` (PCA of the 2048-d backbone features, MLP ensemble, PCA size and penalty by cal
    likelihood; the SAFE baseline). Sanity check: probe AUROC with shuffled labels should be about 0.5.
  - *Done when:* B13's AUROC and calibration are reported, plus the shuffled-label check.
- [x] **T5. Spread + probe threshold, B14** (owner: _____). τ tuned on cal. On e16 it does *not* beat B10 alone (−2.52 vs. −2.43); on full1 it is the best threshold
  - **The core baseline Ours-VLA must beat.** Check that its threshold is tuned on cal only, and that it beats B10
    and B13 alone (if it doesn't, say so).
  - *Done when:* B14 is in the final table with a sentence on what each signal adds.
- [x] **T6. Fitted Q with VLA features, B9′, plus Ours-VLA ablations** (owner: _____). B9′ and "signals in observations only" are in; Ours-VLA uses 3 bins, and A6 is the 2-bin raw-spread variant
  - Review `FittedQ(feat=vla_features(...))`. Ablate Ours-VLA: 2 vs. 3 score bins (`spread_bins`), and with vs.
    without the root score in the prior (the row "Ours-VLA, signals in observations only").
  - *Done when:* the ablation rows are in the summary and in §7.5.
- [ ] **T7. Predictor quality figure** (owner: _____). The AUROC/ECE table for the VLA predictors is in the summary; the figure is not made
  - For each success predictor (V0, V1, spread, probe, spread + probe): AUROC and a reliability diagram on the test
    starts, in one figure. This answers "which π0.5 signal actually predicts failure?", separately from the help
    decisions. The expert version is Figure 4 (`predictor_metrics` and the reliability plot in `scripts/help_eval.py`).
  - *Done when:* `reports/help_eval/pi05/predictors.png` exists and has a one-paragraph caption.
- [ ] **T8. Success vs. help-rate curve for the VLA methods** (owner: _____). Not done: `success_vs_help.png` still plots only Ours, B6, B9 and B3
  - The π0.5 version of Figure 1: as the cost of asking changes, plot success rate against help rate for B6, the
    spread/probe thresholds and Ours-VLA. Reuse `figures()` in `scripts/help_eval.py`; it already sweeps the cost
    grid when run without `--quick`.
  - *Done when:* the figure is in `reports/help_eval/pi05/` with a takeaway caption.
- [ ] **T9. Repeat T1–T3 on the drawer π0.5 trees** (owner: _____). Not done
  - The drawer trees also log spread (with a mobile base, so `base_std_exec` too). Running the same baselines there
    shows whether the result holds on a second task. Use `--family drawer --drawer-runs 'pi05_drawer_*'`.
  - *Done when:* the new rows are in `reports/help_eval/pi05_drawer/summary.md`.
- [x] **T10. Fill in report §7.5: results with π0.5** (owner: Darin). Report §7.5–7.6 and the paper's π0.5 section are written; a teammate's number check is still open
  - The section, its protocol and an empty results table are already in `reports/final/report.md`; the methods are
    described in §5.1. Fill in the cells as numbers land, write the results paragraph, and resolve every TODO that
    mentions §7.5 (abstract, contribution 4, §4, §8, §9).
  - *Done when:* the section has final numbers and a teammate has checked them against the summary files.

### Rules for every baseline

- Fit on **train**, tune thresholds on **cal**, report on **test**. Never look at test numbers while choosing settings.
- Use the default costs (+10 success, −3 per ask, −0.5 per failed try) for the main table; the cost grid runs
  automatically without `--quick`.
- Keep each new method's randomness on its own `np.random.default_rng(seed)` so adding it doesn't change other rows.
- Commit the code and the updated `reports/help_eval/pi05/summary.md`. Say in the commit what you added.

## Report work

The report (`reports/final/report.md`) now describes the π0.5 phase: §5.1 defines the uncertainty signals, the VLA
baselines (B10–B14, B9′) and Ours-VLA; §7.5 has the protocol and an empty results table; §9 lists future work
(items 2 and 11–13 are new). What's left:

- [ ] **R1. Read §5.1 and §7.5 and fix anything unclear** (owner: _____). Still open. The baseline names and numbers there must
  match the code (`help_eval.py` row names) once T1–T6 land.
- [x] **R2. Results for §7.5** (T10 above).
- [ ] **R3. The open writing tasks in [`TASKS.md`](TASKS.md)** (intro, related work and conclusion are written in both
  the report and the paper; the AI disclosure and the final number check are still open): introduction (§1), related-work prose (§2),
  conclusion (§9), course format and page limit, the AI-use disclosure, and the final number check. These are split
  between A and B below.

## Split for two teammates

Two tracks of about the same size (~2.5 days each), so nobody waits on the other. The writing tasks are from
[`TASKS.md`](TASKS.md) and are still open.

| | **Teammate A: uncertainty signals** | **Teammate B: decision rules and the paper** |
|---|---|---|
| Dec 6 | T1 spread threshold, T2 raw spread (check the drafts) | T3 conformal threshold (add the ε check) |
| Dec 6 | T7 predictor figure (V0, V1, spread) · T9 drawer repeat | T6 fitted Q + VLA, Ours-VLA ablations · T10 set up §7.5 |
| Dec 6–7 | T4 probe threshold, T5 spread + probe (once the activation logs exist) · add probe to T7 | T8 success-vs-help figure · rerun T3 and T6 on the new trees |
| Dec 7 | Rerun A's rows on the new trees | Fill §7.5 with the final table |
| Writing (any time) | Report §2 related work prose (TASKS.md) | Report §1 introduction and §9 conclusion (TASKS.md) |
| Check | Hand-check never/always-ask on 5 trees (TASKS.md) | Read the scoring code: `trees.py`, `policies.py` (TASKS.md, blocking) |

If one of you finishes early: the other's writing task, or the T7/T8 captions. If the activation logs are late,
A does T9 and the related-work prose first.

## Final results table (what the report will show)

| Row | Method | Signal | Decision rule |
|---|---|---|---|
| B1–B3 | Never / always / ask after k | none | fixed rule |
| B6 | V_k threshold | robot state | threshold |
| B10 / B11 | Spread threshold (learned / raw) | spread | threshold |
| B12 | Conformal | spread | conformal threshold |
| B13 | Probe threshold | activations | threshold |
| B14 | Spread + probe threshold | both | threshold |
| B9 / B9' | Fitted Q (± VLA features) | state (+ both) | offline RL |
| **Ours-VLA** | **Belief planner** | **both, plus failure history** | **Bayes update + plan** |
| O1 / O2 | Oracles | true difficulty / outcomes | upper bounds |

The claim we're testing: **with the same π0.5 signals, updating a belief after each failure beats thresholding**.
If Ours-VLA only ties B14, that's still a result: it means the signals, not the planning, carry the gain (the expert
results already point that way: see report §6.9).

## Timeline

| When | What |
|---|---|
| Dec 5 (today) | Teammates A and B claim their tracks and start on `pi05_trees/run1`. Darin connects VPN; training starts. |
| Dec 6 | Training finishes (estimate: under a day on 4 GPUs; the smoke test will give the real speed). Activation logging added to the policy server. T1–T3 done. |
| Dec 6–7 | Collect new π0.5 trees with spread + activations. T4–T5 on the new trees. Ours-VLA run. |
| Dec 7 | Full evaluation on the new trees; figures. |
| Dec 8 | Write up §6 (new results) and submit. |

**Fallback if the new π0.5 isn't ready by Dec 7:** run everything on the existing π0.5 trees (shelf `run1` and
drawer) and say clearly in the report that the policy was undertrained. The baselines don't change either way.

## Where things are

| What | Where |
|---|---|
| Help policies and predictors | `helpsim/help/policies.py`, `helpsim/help/models.py` |
| Tree loading, scoring, oracles | `helpsim/help/trees.py` |
| Evaluation (all methods, tables, figures) | `scripts/help_eval.py` |
| π0.5 in the shelf sim (spread, trees) | `helpsim/pi05_shelf.py`, `scripts/pi05_rollouts.py` |
| π0.5 training configs and server | `helpsim/openpi_help.py`, `scripts/openpi_run.py` |
| Iris cluster jobs | `scripts/cluster/` (`help_smoke.sbatch`, `help_train.sbatch`) |
| Current results | `reports/help_eval/pi05/`, `reports/help_eval/pi05_drawer/`, `reports/help_eval/expert/` |
| Papers for the baselines | `docs/READING_GUIDE.md` (SAFE, KnowNo, FIPER, FAIL-Detect) |
