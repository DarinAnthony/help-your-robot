# When should a robot ask for help? (explainer)

CS 238 final project. A plain-language walkthrough of the project and its results, updated 2026-12-05. This file is
the Markdown copy of Darin's explainer page, for teammates who can't open the claude.ai link. Click any "▸" line to
expand the details under it.

**Contents:** [Short answer](#short-answer) · [Is it enough?](#is-this-enough-for-the-final-project) ·
[The problem](#the-problem) · [How we test it](#how-we-test-it) · [Methods](#the-methods-we-compare) ·
[Results](#results) · [Why it works](#why-it-works) · [A fix we found](#a-fix-we-found-on-nov-28) ·
[Other experiments](#other-experiments) · [What's been done](#whats-been-done) · [Limitations](#limitations) ·
[Glossary](#glossary)

## Short answer

A robot fails a task. Should it try again, try a different way, or ask a person? We built a small decision problem
around that question, collected simulation data for it, and compared simple rules, a learned success predictor, an
offline RL policy, and a planner that reasons about how hard the task is.

The comparison the proposal promised has a clear winner: **learning when to ask beats simple rules** like "never ask"
or "ask after two failures". Our method, which keeps a running guess of how hard the task is, earns **1.37** reward per
episode. Never asking earns 0.60, always asking −3.00, and the main baseline (ask when a success predictor drops below
a threshold) earns 1.00.

Our method beats the main baseline, but by a **modest** amount. On most test starts the two do exactly the same thing.
On the 48 starts where one finishes the task and the other doesn't, ours wins 31 and the baseline 17. On 880 new starts
collected afterwards, ours wins 40 of 60 such starts. A fix found on Nov 28 (letting the model use which failure just
happened) widens the lead on those new starts.

## Is this enough for the final project?

**The experiments are enough. The report isn't yet, and nobody on the team has checked the code.**

| Solid | Weak, so say it plainly | Still missing |
|---|---|---|
| **A real CS 238 problem.** A POMDP with hidden difficulty, solved exactly. | **The gain over the main baseline is modest:** about 14 more starts saved out of 488. | **Writing:** introduction, related work, conclusion, authors, and the course's format and page limit. |
| **Many comparisons.** Simple rules, a learned success predictor, offline RL, QMDP and two "cheating" upper bounds. | **Planning ahead doesn't matter.** The simpler QMDP planner does as well. The lesson is "a good guess about difficulty", not "POMDP planning". | **A person checks the numbers.** All the code was written with an AI assistant. A teammate should read the scoring code and recompute never-ask and always-ask by hand from a few trees. |
| **Careful testing.** Paired confidence intervals, 15 cost settings, 5 data splits, 880 untouched new starts, and a repeat run that matched exactly. | **The best version (A7) was designed after looking at test data.** It held up on new starts. | **The course's AI policy.** Check it, and say in the report how AI tools were used. |
| **The promised result is a clear win.** Learned methods beat every simple rule. | **The robot is a scripted controller.** The learned pi0.5 policy gave too few episodes to rank methods, and the drawer task is too easy to separate them. | |

<details><summary><b>Would more experiments help?</b></summary>

Not much. Every check since Nov 28 either confirmed the claims or trimmed them (offline RL, QMDP). None changed the
story. A modest gain that is measured carefully, with a clear account of where it comes from, is a good class-project
result. "Planning ahead didn't matter, the difficulty guess did" is a finding, not a failure. The remaining days are
best spent on the writing and the code check.

</details>

## The problem

A robot arm has to pick an object off a kitchen shelf and place it at a target spot. It gets up to three tries. Before
each try it picks one of three moves:

- **Attempt** runs the normal grasp again.
- **Adjust** runs a different approach: the arm swings in from an offset angle.
- **Ask** means a person finishes the job and the episode ends.

What the robot knows grows with each try:

| Before try | What it knows |
|---|---|
| 1 | Only the start: which object, where it sits, where it must go. |
| 2 | Also how try 1 failed: couldn't reach, missed the grasp, dropped it, or missed the target. |
| 3 | Both earlier outcomes. If try 3 fails too, it has to ask. |

Each move has a price. We picked these numbers, then checked that the results hold across other prices:

| Outcome | Reward |
|---|---|
| Robot succeeds on its own | **+10** |
| Asking for help | **−3** |
| Each failed try | **−0.5** |
| Knocking the object off the shelf | **−5 more** |

### What the robot can't see

The right choice depends on something hidden: how hard this particular start really is. We sort every start into one
of three kinds, based on what actually happened when we tried everything:

| Kind | Meaning | Share of test starts |
|---|---|---|
| **Easy** | The normal first try works. Asking would waste 3 points. | 31% |
| **Recoverable** | The first try fails, but some later try works, often only the adjusted one. | 20% |
| **Infeasible** | Nothing works within three tries. The best move is to ask right away. | 49% |

![One easy, one recoverable and one infeasible start](../reports/help_eval/expert/difficulty_examples.png)

*Three real starts from the training data, seen from the scene camera at the end of each try. Green border: the try
succeeded; red: it failed, with the failure type underneath. The recoverable tomato is out of reach for the normal
grasp, but the adjusted approach gets it. The infeasible example is a roll of tape, 12.8 cm across (the gripper opens to
8 cm) and 500 g: the controller can't find a hand pose that reaches a grasp, and none of its 115 starts succeeds. The
robot can't tell easy from recoverable from the start frame alone; that is the hidden state.*

**What "infeasible" means here.** It is defined by outcomes: *this* robot, with its two approaches, fails all three
tries. It does not mean a person couldn't do it. In our data the infeasible starts fail mostly because the grasp pose is
out of the arm's reach (50%) or the fingers close on nothing (39%, e.g. the thin metal spoon); slips (8%) and missed
placements (3%) are rare. That is what matters for the decision: if no try can work, asking at once is best.

So the robot is making decisions with incomplete information. In CS 238 terms this is a **POMDP** (a partially
observable Markov decision process): the hidden state is the difficulty, the actions are attempt, adjust and ask, and
the observations are how each try turned out.

## How we test it

### The simulator and the data

Everything runs in MuJoCo, in a digital copy of a real kitchen, with a Franka arm (the DROID setup). A scripted expert
controls the arm, so we can study the "when to ask" decision separately from how good the grasping is. To get a mix of
failures we added faults on some runs: a slightly wrong object position, a wrong place target, or a weak grip.

<details><summary><b>Which objects are used</b></summary>

- **Training objects:** banana, drumstick, duster, egg, sponge, tape, tomato, waffle, wooden ball.
- **Held out, never trained on:** an orange (similar to the training objects) and a metal spoon (hard; almost always
  infeasible).

</details>

### Every possible future, recorded

For each start we didn't record just one episode. We played out **every** sequence of attempt and adjust up to three
tries and saved the outcome and camera images at every point. We call this a **counterfactual tree**:

![One real counterfactual tree](../reports/help_eval/expert/tree_example.png)

*The tree for the recoverable tomato above. Each circle is one try that was actually run in the simulator; the label is
how it ended. The dark path is what "never ask" does. To score any other rule, follow its choices down the tree and add
up the rewards.*

Because every branch was played out, we can follow any decision rule through the tree and know exactly what reward it
would have earned, with no simulator needed. Every method is scored on **488 test trees** it never learned from, and
then again on **880 new trees** collected after the analysis was done.

<details><summary><b>How the data is split and how differences are tested</b></summary>

- **1,265 trees** in total. Training objects' starts are split 60% train, 15% calibration, 25% test. A start never
  appears in two splits.
- **488 test trees** are used for every number on this page unless it says "new starts".
- Models learn from the train split. Any threshold or setting is tuned on the calibration split. Test is used only for
  scoring.
- Error bars are 95% bootstrap confidence intervals. When we compare two methods, we compare them on the same test
  starts ("paired"), which gives much tighter intervals than comparing two separate averages.
- We repeat everything at 15 price settings: help costs 1, 2, 3, 5 or 8, and a failed try costs 0.5, 1 or 2.

</details>

## The methods we compare

The project proposal promised one thing above all: a learned success predictor compared against simple rules like
always asking, never asking, or asking after a fixed number of failures. Four methods carry the story:

| Method | How it decides | Reward |
|---|---|---|
| Never ask | Keep trying until the three tries are used up. | 0.60 |
| Main baseline (B6) | Before every try, a learned model predicts the chance of success. Ask if it is too low. | 1.00 |
| **Ours** | Keep a running guess of how hard this start is (easy, recoverable or infeasible) and pick the best move from it. | **1.37** |
| Upper bound (O1) | Ours, but told the true difficulty. Not a real method: it shows the best score possible. | 2.43 |

<details><summary><b>All 13 methods we tested, with rewards</b></summary>

| Method | How it decides | Reward |
|---|---|---|
| ***Simple rules: no learning*** | | |
| B1 Never ask | Always keep going: attempt first, then adjust. | 0.60 |
| B2 Always ask | Ask immediately, every time. | −3.00 |
| B3 Ask after k failures | Keep going until k tries have failed, then ask. k is tuned (k = 2). | 0.59 |
| B4 Random | Ask at random, as often as our method asks. A sanity check. | −0.28 |
| ***Learned success predictor (the "value function")*** | | |
| B6 Predictor threshold (main baseline) | Before every try, predict P(success if I keep going). Ask if it's below a tuned threshold. | 1.00 |
| B5 Predict once | Same predictor, but decide only at the start. | 0.99 |
| B6′ Image predictor | B6 with a predictor that reads camera images instead of hand-picked features. | 0.76 |
| B7 One-step expected value | Keep going if 10 × P(success) beats the cost of failing. Never asks at our prices, because it looks only one try ahead. | 0.60 |
| ***Learned policy*** | | |
| B9 Offline RL | Fitted Q-iteration: learns the value of each move from the training trees, using the same features as B6. | 0.93 |
| ***Reasoning about difficulty*** | | |
| Ours: belief planner | Starts with a learned guess of easy / recoverable / infeasible for this start, updates it with Bayes' rule after each try, and plans the best move over the remaining tries. | 1.37 |
| B8 QMDP | Same guess, simpler planning: assumes the difficulty will be known after one step. | 1.38 |
| ***Upper bounds: cheat on purpose*** | | |
| O1 Knows the difficulty | Our planner, told the true difficulty. | 2.43 |
| O2 Knows everything | Picks the best path through the tree knowing every outcome. | 3.49 |

</details>

<details><summary><b>What the success predictor looks at</b></summary>

**V0** (used by B6) is a logistic regression on hand-picked features: the object's size, mass and friction; where it
starts and where it must go; how many tries have happened; how the earlier tries failed; and how far the object has
moved. Its probabilities are recalibrated on the calibration split.

**V1** (used by B6′) is an ensemble of 5 small neural networks on DINOv2 image features from two cameras, plus the
arm's state and the try history. It ranks starts better than V0 before the first try (AUROC 0.85 vs 0.75), but the
policy built on it does worse, because it asks too often.

![Reliability diagram of V0 and V1](../reports/help_eval/expert/reliability_v0_v1.png)

</details>

<details><summary><b>How "Ours" works, step by step</b></summary>

1. **First guess.** A classifier looks at the start (object and positions) and outputs, say, "50% recoverable, 40%
   infeasible, 10% easy".
2. **Outcome model.** From the training trees we count how often each outcome (success, unreachable, grasp miss, …)
   follows each move, for each difficulty.
3. **Update.** After a try, Bayes' rule shifts the guess. An "unreachable" makes "easy" very unlikely, for example.
4. **Plan.** With at most three tries, we can compute the expected reward of attempt, adjust and ask exactly, and pick
   the best.

</details>

## Results

### First, why every reward looks small

Half the test starts are impossible within three tries. On those the best anyone can do is ask right away (−3). So
even a robot that knew how hard each start was would average only 2.43, far below the +10 for a success. A fairer
scale runs from never asking (0%) to that all-knowing robot (100%), and shows **what share of the possible improvement
each method gets**:

| Method | Original test (488) | New starts (880) |
|---|---|---|
| B1 Never ask | 0% | 0% |
| B3 Ask after 2 failures | −1% | 8% |
| B9 Offline RL | 18% | 26% |
| B6 Main baseline | 22% | 21% |
| Ours | 42% | 34% |
| B8 QMDP | 42% | 43% |
| A7 (Ours + last outcome) | 44% | 50% |
| O1 Knows the difficulty | 100% | 100% |

The main baseline gets about a fifth of the possible gain on both data sets. Ours gets about two fifths on the
original test set and a third on the new starts. A7 and QMDP get 42–50%. Even the best real method is about halfway to
a robot that knows the difficulty.

### What the gain looks like start by start

Ours and the main baseline do exactly the same thing on about **70% of starts**. On the starts where one finishes the
task and the other doesn't, **Ours wins 31 to 17** (40 to 20 on the new starts). That handful of starts is the whole
result.

<details><summary><b>The start-by-start table</b></summary>

| Ours vs B6, start by start | Original test (488) | New starts (880) |
|---|---|---|
| Same reward | 336 | 614 |
| Small difference: one or two more or fewer failed tries (½–1 point) | Ours ahead 54, behind 50 | Ours ahead 73, behind 133 |
| Big difference: one method finishes the task and the other doesn't (about 13–14 points) | Ours ahead 31, behind 17 | Ours ahead 40, behind 20 |
| Total reward difference | +182 (+0.37 per start) | +250 (+0.28 per start) |

So the whole result rests on a few dozen starts where Ours finishes the task and B6 doesn't, mostly by choosing the
adjusted approach. The small differences cancel out on the original test set and go slightly against Ours on the new
starts: there it more often spends one extra failed try before asking.

</details>

<details><summary><b>Success rate vs. help rate for every method</b></summary>

Half the test starts are infeasible, so every method has to ask often. What separates them is how many failed tries
they waste before asking, and whether they find the success on recoverable starts. Our method succeeds about as often
as never asking (37% vs 36%) with less than half the failed tries (0.83 vs 1.89 per episode).

![Success rate vs help rate](../reports/help_eval/expert/success_vs_help.png)

</details>

### What the report claims

| Claim | Status | Evidence |
|---|---|---|
| A learned predictor beats the simple rules | **Holds** | B6 and Ours both beat never asking, always asking and asking after two failures. Ours beats never asking by +0.77 [0.37, 1.17]. |
| Reasoning about difficulty beats the predictor alone | **Holds** | Borderline on the original test set: Ours − B6 = +0.37 [0.00, 0.75]. Confirmed on 880 new starts: +0.28 [0.05, 0.53], significant in 11 of 15 price settings, and positive on all five data splits. |
| Offline RL doesn't beat our method | **Weaker** | Fitted Q-iteration (0.93) beats the simple rules and loses to Ours by +0.44 [0.21, 0.67] on the original test set. On the other splits and the new starts Ours stays ahead, but not significantly (new starts: +0.17 [−0.04, 0.37]). So we only claim offline RL is no better. |

<details><summary><b>Ours vs the main baseline at all 15 price settings</b></summary>

![Heatmap of Ours minus B6](../reports/help_eval/expert/ours_minus_b6_heatmap.png)

Ours − B6 across all 15 price settings. Ours is never significantly behind; the gap is largest when help is expensive
(+0.68 at a help cost of 8).

</details>

## Why it works

We switched off one piece of Ours at a time (an "ablation") and checked how much reward was lost.

- **The first guess matters most.** Without a per-start guess, Ours falls below never asking.
- **Choosing how to retry matters.** Taking away the adjust move costs 0.81.
- **Planning ahead and failure types don't help here.** The simpler planner ties, and so does ignoring failure types.

So the honest headline is "a learned guess about difficulty, updated after each try, with a choice of how to retry,
beats thresholding a success predictor". It is not "planning ahead helps".

<details><summary><b>The ablation table</b></summary>

| Ours, but… | Reward | Ours − variant |
|---|---|---|
| …with the simpler QMDP planner | 1.38 | −0.01 [−0.14, +0.12] |
| …seeing only success or failure, not the failure type | 1.37 | −0.00 [−0.16, +0.15] |
| …with a first guess from images instead of features | 1.12 | +0.25 [+0.00, +0.51] |
| …without the adjust move | 0.56 | +0.81 [+0.52, +1.12] |
| …with the same first guess for every start | 0.19 | +1.19 [+0.89, +1.50] |
| …with a 1/3, 1/3, 1/3 first guess | 0.23 | +1.14 [+0.84, +1.45] |

</details>

### Where the extra reward actually comes from

A calibrated success predictor is already good at deciding *when to give up*. What the difficulty model adds is
deciding *how to keep trying*: on starts that can be saved, it picks the adjusted approach when the evidence points that
way, instead of always retrying in the same fixed order.

<details><summary><b>Rewards split by hidden difficulty</b></summary>

Original test set / new starts:

| Difficulty | What happens | B6 | Ours | A7 |
|---|---|---|---|---|
| Easy | Everyone succeeds on the first try. | +10.0 | +10.0 / +9.7 | +9.4 / +9.6 |
| Infeasible | The learned methods all give up after about one failed try (never asking wastes almost three). | −3.6 | −3.5 / −3.7 | −3.6 / −3.7 |
| Recoverable | Success rate: B6 20% / 12%, Ours 33% / 26%, A7 41% / 40%. | −1.4 / −2.5 | +0.3 / −0.6 | +1.5 / +1.4 |

</details>

## A fix we found on Nov 28

Drawing example episodes turned up a mistake Ours keeps making. On some starts the normal grasp is unreachable, and
Ours repeats it, even though adjusting would work.

<details><summary><b>See the two example episodes</b></summary>

![Two example episodes](../reports/help_eval/expert/example_episode.png)

(a) Orange: Ours adjusts first and succeeds (+10), while B6 attempts, fails twice and asks (−4). (b) Drumstick: Ours
repeats an unreachable grasp three times (−4.5), while B6 adjusts and succeeds (+9.5).

</details>

The cause: Ours's outcome model doesn't depend on which failure came before.

<details><summary><b>Why that leads to the wrong move</b></summary>

In the training data, after an unreachable first try, adjusting works 8 of 71 times and repeating works 1 of 71.
Averaged over all histories, though, repeating looks better, so the model repeats.

</details>

The fix, called **A7**, lets the outcome model depend on the previous outcome. When there isn't much data for a given
history, it falls back toward the old model. It held up on 880 new starts that nobody had looked at. There, A7 beats
the main baseline by **+0.66 [0.40, 0.93]** and our original planner by **+0.38 [0.20, 0.56]**.

<details><summary><b>A7 on the original test set</b></summary>

- At the default prices: A7 earns 1.40, beats B6 by **+0.40 [0.04, 0.78]**, and ties Ours.
- Across 15 price settings: it beats B6 significantly in 14 and Ours in 8, and is never significantly worse than Ours.
- It helps most when failed tries are expensive.

</details>

<details><summary><b>Why we needed new starts, and the full check</b></summary>

**The catch.** We designed A7 after looking at a test episode, which can make a method look better than it is. So on
Nov 29 we collected 880 new starts that nobody had looked at and scored everything on them, with all models trained and
tuned on the old data only.

| On 880 new starts | Reward | Difference |
|---|---|---|
| A7: Ours + last outcome | 1.21 | vs Ours: +0.38 [+0.20, +0.56] |
| B8 QMDP | 1.04 | |
| Ours: belief planner | 0.83 | vs B6: +0.28 [+0.05, +0.53] |
| B9 Offline RL | 0.66 | |
| B6 Predictor threshold | 0.55 | |
| B1 Never ask | 0.07 | |

- A7 beats the main baseline in all 15 price settings and the original planner in 14 of 15.
- The ordering of the main methods is the same as on the original test set.
- QMDP, which tied Ours before, is ahead of it here, so we don't claim full POMDP planning beats QMDP.
- On re-shuffled versions of the original data, A7's lead over Ours comes and goes. It's a real improvement on the new
  starts, but a smaller and less certain one than its lead over B6.
- We re-ran 220 of the new starts a second time and got identical outcomes on every try. The simulator is fully
  repeatable, so scoring a method on a recorded tree is the same as running it live.

![Robustness across splits](../reports/help_eval/robustness.png)

The three key comparisons on five re-shuffled versions of the original data and on the 880 new starts (diamonds).
Ours − B6 is positive everywhere; A7 − Ours is clearly positive only on the new starts.

</details>

## Other experiments

Two side experiments ran end to end but are too small or too easy to rank the methods. They go in the report as one
paragraph each.

- **A drawer-opening task.** Every method, even never asking, scores within 0.4 of the best possible, so it can't tell
  them apart.
- **A learned robot policy (pi0.5).** The pipeline works with it, but 21–29 test episodes are too few to rank the
  methods.

<details><summary><b>Details: the drawer task</b></summary>

A mobile robot pulls a kitchen drawer open, with up to three pulls; faults include stuck, locked and hard drawers.
Ours, B6, offline RL and even never asking all land within 0.4 reward of the "knows everything" bound (Ours 5.87, B6
5.80, never ask 5.78, bound 6.18).

</details>

<details><summary><b>Details: the pi0.5 policy</b></summary>

To show the method doesn't depend on the scripted expert, we fine-tuned pi0.5, a vision-language-action model, for
both tasks on Google Colab (LoRA fine-tuning: 7,000 steps for the shelf, 5,000 for the drawer).

- **Drawer:** opens it in 8 of 9 checks. On 29 test episodes every learned method behaves like never asking, which is
  right for a policy that usually succeeds on a re-pull. When failures cost more, Ours beats never asking by +0.21
  [0.00, 0.41].
- **Shelf:** succeeds in only 5 of 30 episodes, and 17 of 21 test starts are infeasible. Ours does badly here (−3.24,
  worse than asking right away). There is too little success data to learn from.

</details>

## What's been done

Simulation and data (Nov 13–15), a learned pi0.5 policy (Nov 21–27), the full evaluation (Nov 22–23), the first report
draft and the A7 fix (Nov 28), the robustness checks (Nov 29), and write-ups (Nov 30 – Dec 5).

<details><summary><b>Day-by-day timeline</b></summary>

| Date | What happened |
|---|---|
| Nov 13 | Simulation set up: Franka arm on the kitchen-twin shelf and a mobile robot at the drawer. Scripted shelf pick-and-place (275 episodes) and drawer opening (20 of 20). |
| Nov 14–15 | Faults added to create failures. Experiment plan written. Counterfactual trees and drawer re-pull runs collected; difficulty labels computed. |
| Nov 21–25 | pi0.5 data prep and a Colab training notebook; checkpoints synced to the team Drive. |
| Nov 22–23 | pi0.5 running in both simulators. The full evaluation built: success predictors V0 and V1, all baselines, the belief planner, oracles and ablations. |
| Nov 26–27 | Both pi0.5 policies trained and evaluated in sim; help evaluations on pi0.5's own data. Final-week scope agreed (`SCOPE.md`). |
| Nov 28 | Results re-run from scratch and reproduced exactly. Example-episode figure. First full report draft. The A7 fix. |
| Nov 29 | Robustness checks: four other random data splits, and 880 new starts collected and scored with nothing tuned on them. The main claim and A7 hold up; the offline-RL comparison turns out weaker. The gain is all on recoverable starts; the simulator is fully repeatable. New starts uploaded to Drive. |
| Nov 30 | Report section 6.9: the size of the gain in plain terms. |
| Dec 1–4 | Team handoff material: `TEAM_GUIDE.md`, the task list. |
| Dec 5 | Report gains a scope section, a what's-next section and a reference list; a reading guide to related work (`docs/READING_GUIDE.md`); Markdown copies of the claude.ai pages (this file and `docs/TASKS.md`). |

</details>

## Limitations

- The main result uses a scripted expert. The learned pi0.5 shelf policy was too weak to give a comparable dataset.
- "Difficulty" is defined by outcomes within three tries, not by anything physical.
- Simulation only. The kitchen asset set has no cups, so held-out objects are just the orange and the metal spoon.
- All scoring uses recorded simulator trees. That matches running live in our simulator, which is fully repeatable,
  but a real robot wouldn't be.
- A7 was designed after looking at test data. It held up on new starts, but its lead over Ours varies across data
  splits.
- The cost of asking is a fixed number. A real person's cost depends on context.
- Training needs counterfactual trees: every start played out every possible way. That's cheap in simulation and
  impossible on a real robot. The planner itself only needs the start and each try's outcome, so it can run anywhere,
  but its numbers were learned for this shelf, arm and controller. A new object is fine; a new kitchen or robot would
  need the model relearned.
- The help policy is fixed after training: it doesn't get better with experience.

<details><summary><b>What could come next</b></summary>

- **Learn without trees.** Treat difficulty as a hidden variable and fit the model to ordinary episodes (one path each)
  with the EM algorithm. That's what a real robot would need, and our trees let us test it: hide all but one path per
  start and see how close it gets.
- **Keep learning after deployment.** The outcome table is just counts, so the robot can update it after every episode
  and improve with use in a new place. The catch: once it asks, it never finds out whether another try would have
  worked, so it needs to explore occasionally. And every time a person finishes the task, that's a demonstration that
  can improve the robot's grasping, so it should need to ask less over time.
- **Transfer.** Use image or policy features instead of shelf coordinates, and measure how much data a new setting needs.
- The full list (ten items) is in report §9.

</details>

## Glossary

| Term | Meaning |
|---|---|
| **Start** | One setup of the task: an object, where it sits, where it must go, and any fault. Each start is one episode of up to three tries. |
| **POMDP** | A decision problem where part of the state is hidden. Here the hidden part is how hard the start is. |
| **Belief** | The robot's current probabilities for easy, recoverable and infeasible. Updated with Bayes' rule after each try. |
| **Success predictor (value function)** | A model that outputs P(success if I keep going) from what the robot has seen. B6 asks when it falls below a threshold. |
| **QMDP** | A cheaper way to plan with a belief: it assumes the hidden difficulty becomes known after the next step. |
| **Offline RL (fitted Q-iteration)** | Learns the value of each action directly from recorded data, without a model of difficulty. |
| **Oracle / upper bound** | A method allowed to cheat (knowing the difficulty or every outcome). It shows the best score possible, not a real competitor. |
| **Train / calibration / test split** | Models learn on train, settings such as thresholds are chosen on calibration, and test is only for scoring. |
| **95% CI, paired** | The range the true difference probably lies in. "Paired" means both methods are compared on the same starts. If the range excludes 0, the difference is significant. |
| **Ablation** | Our method with one piece removed, to see how much that piece matters. |
| **Counterfactual tree** | Every possible sequence of attempt and adjust for one start, all played out and recorded, so any policy can be scored exactly. |

Numbers come from `reports/help_eval/expert/summary.md`, `reports/help_eval/expert_fresh/`,
`reports/help_eval/plain_numbers.md` and `reports/help_eval/difficulty_breakdown.md`. The report draft
([`reports/final/report.md`](../reports/final/report.md)) has the full tables, and `scripts/help_eval.py` regenerates
them in about two minutes.
