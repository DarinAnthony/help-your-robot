# Team guide: catch up on help-your-robot

Updated 2026-12-05. For teammates starting from zero: what the project is, what we found, what is left, and where
everything is. Reading time: about 15 minutes.

**Where we are.** The experiments are finished and checked. What is left is writing the report, having a teammate
check the code by hand, and submitting by about Dec 8.

**New (Dec 5): the π0.5 phase.** We're training a stronger π0.5 and testing when it should ask for help, using its own
uncertainty signals. Teammates can take baselines: see **[`docs/HANDOFF.md`](docs/HANDOFF.md)**.

## 1. Start here

Read in this order:

1. **This file.**
2. **[`SCOPE.md`](SCOPE.md)** (one page): the final-week plan: what the report claims, what we cut, and why.
3. **[`reports/final/report.md`](reports/final/report.md)**: the report draft. Most sections are written; sections
   marked TODO need a person.
4. **[`reports/help_eval/expert/summary.md`](reports/help_eval/expert/summary.md)**: every method's numbers, if you
   want the full tables.

Data and models are in the **[help-your-robot Google Drive folder](https://drive.google.com/drive/folders/1RxcadsQAg2PgNEnzmjv_6v180c9aNcb2)**
(anyone with the link can view and download). You need it only to re-run things; every result is already in this
repo.

Three more files in [`docs/`](docs/):

- **[`docs/EXPLAINER.md`](docs/EXPLAINER.md)**: the same story in plainer words, with the figures and click-to-expand
  details.
- **[`docs/TASKS.md`](docs/TASKS.md)**: the live task list. Put your name on a task there and commit.
- **[`docs/READING_GUIDE.md`](docs/READING_GUIDE.md)**: the related work, one paragraph per paper on what it does and
  how it relates to us, with a suggested reading order.

(Darin's claude.ai pages had the same content, but teammates can't open them; these files replace them.)

## 2. The project in plain words

A robot arm in a simulated kitchen must pick an object off a shelf and place it on a target spot. It gets up to
three tries. Before each try it picks one of three moves:

- **Attempt:** run the normal grasp again.
- **Adjust:** try a different approach (the arm comes in from an offset angle).
- **Ask:** a person finishes the job, and the episode ends.

Every outcome has a price: **+10** if the robot succeeds on its own, **−3** for asking, **−0.5** for each failed
try, and **−5** more for knocking the object off the shelf. We also re-ran everything at 15 other price settings.

**The catch is something the robot cannot see: how hard this start really is.** We sort each start by what actually
happens when every option is tried:

- **Easy** (31% of test starts): the first normal try works.
- **Recoverable** (20%): the first try fails, but a later one works, often only the adjusted one.
- **Infeasible** (49%): nothing works in three tries, so the best move is to ask right away.

A decision problem with a hidden state like this is a **POMDP**, the kind of problem CS 238 is about.

**How we test it.** For each start we did not record just one episode. We played out *every* sequence of attempt
and adjust and saved every outcome: a counterfactual tree. With the tree, any decision rule can be scored exactly,
with no simulator needed.

- 1,265 trees: 60% to train models, 15% to tune settings, 25% (488 trees) to test.
- 880 more trees collected on Nov 29, used only for a final check.
- The arm is driven by a scripted controller, so we study the asking decision separately from how good the grasping
  is. We also fine-tuned pi0.5, a learned robot policy, to show the pipeline works with it.

## 3. What we compared

Average reward per episode on the 488 test starts, at the default prices:

| Method | How it decides | Reward |
|---|---|---|
| Upper bound (O1) | Our method, but told the true difficulty. Not a real method: it shows the best possible score. | 2.43 |
| A7, our improved method | Ours, plus it uses which failure just happened. Added Nov 28. | 1.40 |
| QMDP (B8) | The same guess as Ours, with simpler planning. | 1.38 |
| **Ours** (belief planner) | A learned first guess of easy / recoverable / infeasible, updated with Bayes' rule after each try, then exact planning over the remaining tries. | **1.37** |
| **Main baseline (B6)** | Before every try, a learned model predicts the chance of success. Ask if it is below a tuned threshold. | **1.00** |
| Offline RL (B9) | Fitted Q-iteration: learns the value of each move from recorded data. | 0.93 |
| Never ask (B1) | Keep trying until the three tries are used up. | 0.60 |
| Ask after 2 failures (B3) | A fixed rule. | 0.59 |
| Always ask (B2) | Ask at once, every time. | −3.00 |

Models learn on the training split and settings are tuned on the calibration split; the test split is only for
scoring. Differences between two methods are measured on the same starts, with 95% confidence intervals. The full
list of methods and ablations is in report sections 5 and 6.

## 4. What we found

**Learning when to ask clearly beats simple rules, and our method beats the main baseline by a modest but repeatable
margin.**

1. **Learned methods beat every simple rule.** This is the result the proposal promised. Ours beats never asking by
   +0.77 reward per episode (95% CI [0.37, 1.17]).
2. **Ours beats the main baseline, modestly.** +0.37 [0.00, 0.75] on the test set, borderline on its own. It is
   positive on all 5 random data splits we tried, and +0.28 [0.05, 0.53] on the 880 new starts.
3. **What "modest" means.** The two methods do exactly the same thing on about 70% of starts. Where one finishes the
   task and the other does not, Ours wins 31 to 17 (40 to 20 on the new starts). On a scale where never asking is 0%
   and the upper bound is 100%, the main baseline gets about 21%, Ours 34–42%, and A7 and QMDP 42–50%.
4. **Where the gain comes from.** All of it is on recoverable starts: Ours finds the success on 33% of them against
   20% for the baseline (26% vs 12% on the new starts), by choosing the adjusted approach when the evidence points
   that way. On easy and infeasible starts the learned methods behave alike.
5. **Planning ahead does not matter; the difficulty guess does.** QMDP, a cheaper planner, ties Ours. Removing the
   per-start guess or the adjust move costs the most. So the headline is "a learned guess about difficulty beats
   thresholding a success predictor", not "POMDP planning helps".
6. **A7 fixes a mistake we spotted in an example episode.** Ours kept repeating a grasp that was out of reach. A7
   lets the model use which failure just happened. We designed it after looking at test data, so we checked it on
   the 880 new starts: +0.66 [0.40, 0.93] over the baseline and +0.38 [0.20, 0.56] over Ours.
7. **Offline RL does not beat Ours.** Ours is ahead on every data set, but significantly only on the main split, so
   we claim only "no better". QMDP is ahead of Ours on the new starts, so we do not claim full planning beats QMDP.
8. **The numbers hold up to two checks.** Re-running everything from scratch reproduced every number exactly.
   Re-collecting 220 trees gave identical outcomes on all 2,278 tries, so scoring on recorded trees equals running
   live in our simulator.
9. **Side experiments cannot rank the methods.** On a drawer-opening task every method, even never asking, scores
   within 0.4 of the best possible. The learned pi0.5 policy runs end to end but gave only 21–29 test episodes.

## 5. Is it enough for the final project?

**The experiments are enough. The report is not written yet, and no one on the team has checked the code.** No more
experiments are planned: every check since Nov 28 either confirmed a claim or trimmed it, and none changed the story.

| | What it covers |
|---|---|
| **Solid** | A real CS 238 problem (a POMDP, solved exactly). Simple rules, a learned predictor, offline RL, QMDP and two upper bounds. Careful testing: 15 price settings, 5 data splits, 880 untouched new starts, an exact re-run. The promised comparison is a clear win. |
| **Weak, so we say it plainly** | The gain over the main baseline is modest (about 14 more starts saved out of 488). Planning ahead does not matter. The best variant, A7, was designed after looking at test data, though it held up on new starts. The robot is a scripted controller, and the learned-policy and drawer results cannot rank the methods. |
| **Missing** | The writing: introduction, related work with real citations, conclusion, authors, and the course's format and page limit. A person reading the scoring code and recomputing two baselines by hand, because all the code was written with an AI assistant. Checking the course's AI policy and adding a disclosure. |

## 6. What is left

As of Dec 5 nothing below is done, and every task due by Dec 4 is overdue. [`docs/TASKS.md`](docs/TASKS.md) is the
live version: put your name on a task there.

| Task | Due | Why, or where to start |
|---|---|---|
| Give teammates write access to this repo (Darin) | Nov 29 | Needed to claim tasks and edit the report. |
| Read the scoring code (a person, not an AI) | Nov 29 | All code was written with an AI assistant; this is the most important check. Section 8, step 5. |
| Recompute never-ask and always-ask by hand on 5 trees | Nov 29 | Confirms the scoring. Section 8, step 4. |
| Find the report format and page limit | Nov 30 | The template and the cutting depend on it. Check the course page or Ed. |
| Review the A7 change (commit `72b08d5`) | Nov 30 | Confirm nothing in it learns from test data. |
| Read report sections 6.6–6.9 | Dec 1 | Agree with the wording or fix it. |
| Agree the headline | Dec 1 | "A learned guess about difficulty beats thresholding a success predictor", not "planning helps". |
| Move the draft into the required template | Dec 1 | Overleaf if the course wants LaTeX. |
| Write the introduction (section 1) | Dec 2 | Two paragraphs of motivation; the contributions list is already there. |
| Edit related work (section 2) | Dec 2 | A draft with 62 checked references is in the report (Dec 5); `docs/READING_GUIDE.md` summarizes each paper. Cut it to the page limit. |
| Check the course AI policy and write a disclosure | Dec 2 | Say how AI tools were used. |
| Agree how to present A7 | Dec 2 | Main text as a confirmed ablation, or the appendix. |
| Write the Figure 1 caption | Dec 3 | One sentence on success rate vs. help rate. |
| Write the conclusion (section 9) and add authors | Dec 4 | Two short paragraphs; future-work ideas are in the draft. |
| Cut to the page limit and check every number | Dec 4 | Every number must match the files in `reports/help_eval/`. |
| Final read-through and submit | Dec 8 | |

## 7. What was done when

| Date | What happened |
|---|---|
| Dec 1–4 | Catch-up material for the team: this file, the handoff doc, and the explainer page. |
| Nov 30 | Report section 6.9: the size of the gain in plain terms. |
| Nov 29 | Robustness checks: 4 more data splits; 880 new starts collected, scored and uploaded to Drive; the gain traced to recoverable starts; the simulator shown to be exactly repeatable. The offline-RL claim weakened. Report draft 2 and Figure 5. |
| Nov 28 | The full evaluation re-run from scratch, reproducing exactly. Example-episode figure, which revealed a mistake in Ours. The A7 fix. Report draft 1. |
| Nov 27 | Final-week scope agreed (`SCOPE.md`). pi0.5 drawer help data and its evaluation. |
| Nov 26 | Both pi0.5 policies trained on Colab and running in the simulator after several fixes. |
| Nov 22–25 | The help evaluation built: success predictors V0 and V1, all baselines, the belief planner, upper bounds and ablations. pi0.5 training data and Colab notebook. |
| Nov 13–15 | Simulation set up (Franka arm at a kitchen shelf, mobile robot at a drawer). Scripted data with injected faults. The 1,265 counterfactual trees. |

## 8. Getting started

The results need only Python on a laptop. Nobody needs the simulator or pi0.5 this week.

1. Clone this repo. To push edits (for example to the report), ask Darin for write access.
2. Read the items in section 1.
3. **Re-run the main result (about 2 minutes).** Download `data/shelf_pnp_droid_20261114_tree` from the Drive folder
   into the repo as `data/shelf_pnp/20261114_tree`. With Python 3.10 or newer, install numpy, scipy and matplotlib.
   From the repo root:

   ```bash
   python scripts/help_eval.py --trees data/shelf_pnp/20261114_tree --family expert --out reports/help_eval/expert
   ```

   Then check `git diff reports/help_eval/expert/summary.md` is empty. Every other result has its command in the
   appendix of the report.
4. **Check the scoring by hand.** Each `trees.jsonl` under `data/shelf_pnp/20261114_tree/<mode>/<split>/<object>/`
   holds one start per line. Its nodes are named by path: `A` = attempt, `D` = adjust, so `AD` = attempt, then adjust.
   - Never ask follows `A`, then `AD`, then `ADD`. Add +10 at a success and stop. Each failed try costs 0.5. A
     `place_miss` or `off_shelf` ends the episode with a forced ask (−3, and −5 more for `off_shelf`). Three failed
     tries also end with −3.
   - Always ask scores −3 on every start.
   - Compare with the code, which prints each start's path and reward:

     ```bash
     python -c "from helpsim.help.trees import load_trees, rollout, Costs; from helpsim.help.policies import never_ask; [print(t.seed, rollout(t, never_ask, Costs(3, 0.5))) for t in load_trees('data/shelf_pnp/20261114_tree/nominal/train/banana', 'expert')[:5]]"
     ```
5. **Read the scoring code:** `rollout` and `best_value` in `helpsim/help/trees.py`, then `never_ask`, `always_ask`,
   `ask_after`, `v_threshold` and `BeliefPlanner` in `helpsim/help/policies.py`.
6. Only if you need a pi0.5 policy: open `notebooks/pi05_train_colab.ipynb` in Colab and set `RESTORE` to a restore id
   from section 9. It costs Colab units; an L4 GPU is enough.
7. Only if you need the simulator: it depends on the private `xemb-vla` repository and the HomeBody kitchen scan (see
   "Dependencies" and "Setup on macOS" in the [README](README.md)). Ask Darin about access first.

## 9. Where everything is

| What | Where | Notes |
|---|---|---|
| Report draft | `reports/final/report.md` | Sections marked TODO need a person |
| Final-week plan | `SCOPE.md` | Claims, baselines, schedule, cuts |
| Main result tables | `reports/help_eval/expert/summary.md` | Every method at every price setting |
| Robustness results | `reports/help_eval/`: `expert_splits.md`, `expert_fresh/`, `difficulty_breakdown.md`, `plain_numbers.md`, `determinism.md` | One file per check |
| Evaluation code | `helpsim/help/trees.py` (scoring), `helpsim/help/policies.py` (every method), `scripts/help_eval.py` | Runs on a laptop CPU in about 2 minutes |
| Setup, data log, older plans | `README.md`, `PLAN.md`, `EXPERIMENT_PLAN.md`, `TASK_SPEC.md` | `SCOPE.md` overrides the older plans |
| Shelf trees, main result | Drive: `data/shelf_pnp_droid_20261114_tree` | 1,265 starts |
| Shelf trees, final check | Drive: `data/shelf_pnp_droid_20261129_fresh_tree` | 880 starts, never used for fitting or tuning |
| Other scripted data | Drive: `data/shelf_pnp_droid_20261113`, `data/shelf_pnp_droid_20261114`, `data/drawer_open_tidybot_*` | Raw runs and drawer data |
| pi0.5 checkpoints | Drive: `pi05/checkpoints/` (shelf `run1/6999`, drawer `run1/4999`) | 17.8 GB. Restore ids: shelf `1gA7ZKDduh9OcDU64v2I_0WdNxcbAQSh7`, drawer `1VnW93oFWWtxDAy0g1WvmBAcOFeeXMQi-` |
| pi0.5 training data | Drive: `data/lerobot/help/` (tar copies in `data/tars/`) | Shelf 1,087 demos, drawer 370 |
| pi0.5 evaluation data | Drive: `data/shelf_pnp/pi05_trees/run1`, `data/pi05_drawer/` | 66 shelf starts, 75 drawer episodes |
