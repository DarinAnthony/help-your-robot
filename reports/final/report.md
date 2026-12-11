# When Should a Robot Ask for Help?

**CS 238 final project, draft 4 (2026-12-06), by Darin Djapri, Hangoo Kang and Junik Bae.** The paper version is `reports/final/paper/main.tex`. Every number
below comes from `reports/help_eval/*/summary.md` or `reports/help_eval/expert_splits.md`, which the scripts in the
appendix regenerate; the expert results were re-run on 2026-11-28 and reproduced exactly.

## Abstract

A robot that fails a manipulation task can keep trying, change its approach, or ask a person for help. Asking costs
the person's time; trying again costs time and risks making things worse. We frame this as a POMDP whose hidden state
is how hard the task really is (easy, recoverable, or infeasible), and compare ways of choosing between *attempt*,
*adjust* and *ask* over up to three attempts. The robot sees only its cameras, its own joints and how each attempt
failed: it is never told the object's size, mass or friction. On 488 held-out shelf pick-and-place starts in
simulation, a belief-state planner whose difficulty prior comes from the start images earns 1.17 reward per episode,
against 0.76 for thresholding an image-based success predictor (the main baseline; +0.41, 95% CI [0.11, 0.73]), 0.60
for never asking and 0.59 for asking after two failures. Over a grid of help and failure costs it wins whenever failed
attempts are cheap, ties at moderate failure costs, and trails when failures are expensive, because the baseline
re-reads the image before every attempt while the planner uses it only at the start. The vision-only gain is
positive on all five data splits we tried (significant on three) and holds on 880 fresh starts collected afterwards
(+0.47 [0.22, 0.72]), where the planner is ahead at every one of the 15 cost settings. On three held-out objects too
big to grasp, which no method has seen, the image-based planner tries once and then asks on every start of the
tripled orange (1.6 failed attempts per episode over the three objects), while the same planner given object size and
mass never asks before its third failure. With privileged object
features the same planner earns 1.37; its gain over a feature-based success predictor (+0.37 [0.00, 0.75]) holds on
five data splits and on the fresh starts, and ablations show it comes from the start-state prior and from choosing
*how* to retry, not from planning ahead.

We also ran the comparison on a fully fine-tuned π0.5 vision-language-action policy, with the planner's observations
taken from the policy's own uncertainty (the spread of its sampled action chunks and a probe on its internal
activations). How it compares depends on how often the policy's retries work. Executing 8 steps of each action chunk, the
policy succeeds on only 12% of first attempts and almost never recovers, so asking early is close to optimal and
thresholding a success predictor on the same signals does slightly better than the planner (−0.28 [−0.52, −0.01]).
Executing 16 steps (§7.6), retries work more often; the planner is then level with that threshold at the default costs
(+0.10 [−0.19, +0.40]) and ahead at 14 of 15 costs, significantly at 7, all with a failure cost of 1 or more. A help
policy can only be as good as the chances the robot has.

## 1. Introduction

A robot that works in a home will fail often: an object sits a little out of reach, a grasp closes on air, a heavy
item slips. A person nearby can fix most of these failures in seconds. But a robot that asks at every difficulty is
useless, and one that never asks wastes time, repeats the same failure and can knock things over. The useful behavior
is in between: keep trying while another try is likely to work, change approach when the evidence says the first one
will not, and ask once the task looks out of reach.

That decision depends on something the robot cannot see directly: how hard this particular task really is. A failed
grasp on a reachable object and a failed grasp on an object too big for the gripper look alike in the outcome, but
call for opposite responses. We treat the task's difficulty as a hidden state, infer it from the start images and
from how each attempt fails, and plan over it. We compare this belief-state planner with the approach common in the
literature, a learned predictor of success with a threshold below which the robot asks.

Contributions:

1. A small decision problem for help-seeking: three hidden difficulty levels, three actions, explicit costs, a horizon
   of three attempts.
2. A dataset of *counterfactual trees*: every start state is played out under every action sequence, so any help
   policy can be scored exactly offline, with no simulator in the loop.
3. A comparison of simple rules, learned success predictors, an offline RL policy, and a belief-state POMDP planner,
   with paired confidence intervals over a grid of help and failure costs, in the realistic setting where the robot
   sees only images (§6.0) and with privileged object features (§6.1–6.9).
4. An extension to a learned vision-language-action policy (π0.5), in which the belief is updated from the policy's
   own uncertainty signals, and a comparison with the threshold rules used in prior VLA failure-detection work
   (§5.1, §7.5). With a weak base policy the planner has nothing to gain from trying again, and the thresholds win.

## 2. Related work

*Draft (2026-12-05), for the team to edit and cut to the page limit. Every citation below is in the reference list and
was checked against arXiv's metadata; annotated summaries are in `docs/READING_GUIDE.md`.*

**Robots that ask for help.** Help-seeking has long been modeled as a POMDP with an explicit ask action: Rosenthal &
Veloso (2011) treat nearby people as observation providers who may be unavailable, Chung et al. (2017) track a hidden
novice/expert capability state that decides when a robot team requests help, and trust POMDPs make the human's trust the
hidden variable (Chen et al., 2018; Mangalindan et al., 2024). With language-model planners the focus moved to
*semantic* uncertainty, that is, which of several plans the user meant. KnowNo (Ren et al., 2023) asks when a conformal
prediction set over the planner's options holds more than one option, and later work tightens these sets (Liang et al.,
2024; Mullen & Manocha, 2024; Wang et al., 2025) or trains the agent with RL to ask clarifying questions (Ramrakhya et
al., 2025). Navigation agents learn when and what to ask a simulated assistant (Nguyen et al., 2018; Nguyen & Daumé,
2019; Nguyen et al., 2021). KnowNo explicitly assumes the chosen action executes successfully. Our problem is the other
half: the instruction is clear, but the robot may be unable to do it. The closest recent work learns intervention
requests for a navigating robot with offline RL (Jiang et al., 2026), combines calibrated module-level uncertainty with
a model of the human's cost (Banerjee et al., 2026), or asks when a failing robot's own diagnosis can be trusted
(Pathak & Krishna, 2026).

**Robot-gated interactive learning.** In interactive imitation learning, the robot hands control to a person when a
learned score says it is likely to fail or is out of distribution: a predicted deviation from the expert (Zhang & Cho,
2016), ensemble disagreement (Menda et al., 2018), novelty plus a learned risk estimate under a human-time budget (Hoque
et al., 2021), allocation of a few supervisors across a fleet (Hoque et al., 2022), and failure predictors used during
deployment (H. Liu et al., 2022; H. Liu et al., 2023). These systems threshold a single score, as our baseline B6 does.

**Predicting outcomes and detecting failures.** Our success predictor V_k belongs to a growing literature on estimating
whether a robot policy will succeed. Approaches include learned value functions and success detectors (Ahn et al., 2022;
Du et al., 2023; Ma et al., 2024; Singh et al., 2026), failure predictors with PAC-Bayes guarantees (Farid et al., 2022),
runtime monitors trained without failure data (Agia et al., 2024; Xu et al., 2025; Römer et al., 2025), probes and
calibration on vision-language-action models' internals (Gu et al., 2025; Zollo & Zemel, 2025; Huang et al., 2026;
Shangguan et al., 2026), and VLM failure reasoning (Z. Liu et al., 2023; Duan et al., 2024; Pacaud et al., 2025), which
benchmarks find unreliable on contact-rich tasks (Navasardyan et al., 2026). Outcomes are also much easier to recognize
after execution than to predict before it (Hong et al., 2026), as our V0 shows (§6.3). Nearly all of this work ends in a
threshold or budget rule. Our results suggest what a belief adds on top: the calibrated predictor already decides when
to give up, and a model of how attempts fail decides how to retry.

**Uncertainty, abstention and deferral in machine learning and LLMs.** The one-shot version of "ask or act" is selective
classification (Geifman & El-Yaniv, 2017) and learning to defer to an expert (Madras et al., 2017; Mozannar & Sontag,
2020), built on calibration (Guo et al., 2017; Platt, 1999), ensembles (Lakshminarayanan et al., 2016) and conformal
prediction (Angelopoulos & Bates, 2021). For language models, work studies whether models know what they know (Kadavath
et al., 2022; Lin et al., 2022), semantic and conformal uncertainty for generation (Kuhn et al., 2023; Quach et al.,
2023), abstention (Wen et al., 2024) and when to ask clarifying questions (Kuhn et al., 2022; Zhang & Choi, 2023;
Andukuri et al., 2024). Agents still ask for help poorly (Trinh et al., 2026). These are mostly single decisions; in our
problem asking ends the episode, so the value of one more try depends on what the next failure would reveal.

**Planning and learning.** We solve the belief POMDP (Kaelbling et al., 1998) exactly and compare it with QMDP (Littman
et al., 1995), whose one-step-lookahead assumption also underlies hindsight optimization in shared autonomy (Javdani et
al., 2015). B9 uses fitted Q-iteration (Ernst et al., 2005). The learned low-level policy is π0.5 (Physical
Intelligence et al., 2025), a successor of π0 (Black et al., 2024); V1 uses DINOv2 features (Oquab et al., 2023).

## 3. Problem formulation

**Episode.** The robot faces one start state (object, pose, shelf target). Before each attempt k = 0, 1, 2 it chooses:

- **attempt (A):** run the default grasp-and-place again;
- **adjust (D):** run a different approach (a swung, offset re-approach);
- **ask:** a person finishes the task and the episode ends.

**Reward.** +10 if the robot succeeds by itself; −c_help for asking; −c_fail for each failed attempt; −5 more if the
object is knocked off the shelf. Knocking it off, missing the placement, or failing a third time forces an ask.
Defaults: c_help = 3, c_fail = 0.5. We also sweep c_help ∈ {1, 2, 3, 5, 8} × c_fail ∈ {0.5, 1, 2}.

**Hidden state.** Difficulty d ∈ {easy, recoverable, infeasible}: *easy* if the first default attempt succeeds,
*recoverable* if some later action sequence succeeds, *infeasible* if none does within three attempts. The label is
defined by outcomes, so it is known for training data but never observed by a policy.

**Observations.** After each attempt the robot sees its outcome: success, unreachable, grasp miss, slip, place miss or
off the shelf, plus its own joint state and the two camera frames. In the main setting (§6.0) that is all it sees: it is
not told the object's identity, size, mass or friction, and must infer them from the images, as a real robot would. A
second setting gives the policies these object features and the simulated object pose (privileged information; §6.1–6.9).

This is a finite-horizon POMDP with |S| = 3 hidden difficulties × attempt count, |A| = 3, and 6 observation symbols.

## 4. Tasks and data

**Shelf pick-and-place (main task).** A Franka arm (DROID setup) in a MuJoCo twin of a real kitchen picks an object off
a shelf and places it at a target. A scripted expert does the grasping, so the help decision is studied separately from
the low-level policy. Failures come from the scene itself and from injected faults: *nominal*, *pose error*,
*place error* and *weak grip*. Training objects: banana, drumstick, duster, egg, sponge, tape, tomato, waffle, wooden
ball. Held out: the **orange** (similar to the training objects) and the **metal spoon** (hard, almost always
infeasible).

**Counterfactual trees.** From every start we play out *every* action sequence up to three attempts (both A and D at
every node) and record outcomes and frames at each node. A help policy then only chooses a path through the tree, and
its reward is computed exactly. There are 1,265 trees (start × fault condition). Starts of training objects are split
60/15/25 into train/calibration/test by start, so a start never appears in two splits; held-out objects are test only.
The test set has 488 trees: 149 easy, 99 recoverable, 240 infeasible.
"Infeasible" is relative to this robot and its two approaches, not to physics: across all trees, infeasible starts fail
mostly because the grasp pose is out of reach (50%) or the grasp closes on nothing (39%); slips (8%) and placement
misses (3%) are rare.

![Example starts and tree](../help_eval/expert/difficulty_examples.png)

*Figure 0a. One easy, one recoverable and one infeasible start (the 12.8 cm, 500 g tape roll) from the training split (scene camera at the end of each
try; green = success, red = failure). Figure 0b (`reports/help_eval/expert/tree_example.png`) draws the recoverable
start's full tree. TODO (team): keep one of these as the paper's first figure if space allows.*

**Objects too big to grasp (held out).** To test whether a policy recognizes an infeasible object from its looks, we add
three unseen objects that are wider than the gripper's 8 cm opening: the orange scaled to 3× (14.9 cm), the wooden ball
at 3× (14.9 cm, 0.95 kg) and the tomato at 2× (16 cm), each scaled at constant density. None of them is ever seen in
training, and the policies are not told their size (π0.5's instruction still says "the orange"). The 3× orange is the
sharpest test: it looks like the held-out orange, only bigger, so it separates judging size from recognizing the object.
Trees use the main set's settings (115 per object), and their start poses and targets are those of the tomato, egg and
drumstick starts (the same seeds), so each big object appears exactly where a familiar object stood: only the object
changes. None of the nominal starts succeeds. Results are in §6.0.

**Drawer opening (second task).** A mobile manipulator pulls a drawer open, with up to three pulls per episode; faults
include stuck, locked, hard and weak grip. These are logged runs (one path per episode), not full trees. 67 test
episodes.

**Learned low-level policy (pi0.5).** We fine-tuned pi0.5 with LoRA on scripted demonstrations for both tasks (shelf:
7,000 steps; drawer: 5,000 steps). The drawer policy opens the drawer in 8 of 9 nominal checks; the shelf policy
succeeds in only 5 of 30 episodes. We use these runs to show that the help pipeline works on a learned policy (§7.4),
not to rank methods. The shelf policy was undertrained (about 1.2 passes over the data with LoRA), so for §7.5 we
fully fine-tuned π0.5 on the same 1,033 shelf demonstrations on four H100 GPUs (8,000 steps at batch 128, with an
exponential moving average of the weights, decay 0.99; final training loss 0.0018) and collected 420 new π0.5 trees
from it (§7.5). It is still weak in closed loop: its first attempt succeeds on 41 of 330 starts of normal-size objects
(12%), from 23% to 30% on the tomato, egg and wooden ball down to 3% on the banana, and never on the tape or the
metal spoon.

## 5. Methods

All learned components are fit on the training split; thresholds, k, and calibration are tuned on the calibration split
separately for each cost setting; everything is scored on the test split.

**What the policies may use.** In the main, vision-only setting a policy sees the two camera frames at each decision
point, the robot's own joints and gripper, and the outcome and failure phase of each attempt. The privileged variants
also use the object's size, mass and friction and its simulated pose; they are marked below and reported in §6.1–6.9.

**Simple baselines.**

- **B1 never ask:** always continue (attempt first, then adjust).
- **B2 always ask:** ask immediately.
- **B3 ask after k failures:** k tuned on calibration (k = 2 at default costs).
- **B4 random:** ask at random, at the same rate as Ours.

**Success predictors (value functions).** V_k = P(success if the robot keeps going without asking | what it has seen
so far), recomputed before every attempt.

- **V0:** logistic regression on hand-built features: object size, mass and friction, start and target position, the
  attempt count, the past failure types, the last failure's phase, and how far the object has moved. Platt-scaled on the
  calibration split.
- **V1:** a 5-member MLP ensemble on frozen DINOv2 ViT-S/14 embeddings of the two cameras plus proprioception and
  history, Platt-scaled.

**Value-function policies.**

- **B5:** threshold V0 once at the start, then never ask.
- **B6′ (main baseline, vision only):** before every attempt, ask if V1_k < τ, otherwise continue. This is the
  proposal's "learned success predictor" approach, with the image-based predictor. **B6** is the same rule with V0
  (privileged).
- **B7 myopic expected utility:** continue iff 10·V − c_fail·(1 − V) > −c_help. At the default costs this never asks,
  because it only looks one attempt ahead.

**B9 offline RL (fitted Q-iteration).** Q_k(x, a) for k = 2, 1, 0 by ridge regression on the training trees'
transitions, using the same features as V0; Q(ask) = −c_help. This is our "help policy trained with RL".

**Ours: belief POMDP.**

1. *Prior:* a multinomial logistic regression predicts P(d) from the start (the *difficulty head*). In the main,
   vision-only method (**Ours-vision**, listed as A9 in the result files) its input is the DINOv2 embedding of the two
   start frames reduced with PCA, with the PCA size and weight penalty chosen by calibration-split likelihood, as for V1.
   The privileged version (**Ours**) uses the start state's features (object size, mass, friction, start and target).
2. *Observation model:* P(outcome | d, action, k) is counted from the training trees, with additive smoothing.
3. *Belief update:* Bayes' rule after each attempt.
4. *Planning:* exact value iteration over the belief, for the remaining attempts, over {attempt, adjust, ask}.

**B8 QMDP** uses the same belief but assumes the difficulty becomes known after one step.

**Oracles.** **O1** knows the true difficulty (one-hot prior). **O2** knows every outcome in the tree (the best any
policy can do).

**Ablations.** A1 uniform prior; A2 training-frequency prior (same for every start); A3 outcomes collapsed to
success/failure; A4 no adjust action; A5 image prior with fixed settings (32 components, penalty 3); A7 observation
model that also conditions on the previous attempt's outcome (§6.5); A8 image prior plus the V1 score (above or below
its median) in each failure observation.

### 5.1 Methods that use π0.5's own uncertainty

With a learned policy, the robot can also ask the policy how unsure it is. We record two signals at every decision
point, both from the current observation and both costing about one inference call:

- **Chunk spread.** π0.5 generates an action chunk by flow matching from random noise. We sample N chunks from the
  same observation (N = 5 in the existing trees, 8–16 in the new ones) and take the standard deviation across samples
  of the arm actions over the steps that will be executed, averaged over steps and joints. High spread means the
  policy has no single plan for this scene. This is the action-uncertainty signal of FIPER (Römer et al., 2025) and of
  ensemble disagreement (Menda et al., 2018).
- **Internals probe.** The hidden activations of π0.5's vision-language backbone for the same observation, pooled
  over tokens from a few layers, reduced with PCA, and fed to a small MLP ensemble that predicts success. This is the
  approach of SAFE (Gu et al., 2025).

From these we fit calibrated success predictors on the training trees: P(success | spread), P(success | probe) and
P(success | both), Platt-scaled on the calibration split.

**VLA threshold baselines.** All ask before an attempt if the predictor is below a threshold τ tuned on calibration.

- **B10 learned spread threshold:** P(success | spread) < τ.
- **B11 raw spread threshold:** spread > τ, with no learned model.
- **B12 conformal threshold:** τ chosen by split conformal prediction on the calibration split so that, among
  attempts the robot makes, at most a fraction ε fail (ε = 0.1, 0.2), the way KnowNo (Ren et al., 2023) and SAFE set
  their thresholds.
- **B13 probe threshold:** P(success | probe) < τ.
- **B14 spread + probe threshold:** P(success | both) < τ. **The main VLA baseline.**
- **B9′ fitted Q with VLA features:** B9 with the spread and probe score added to its state.

**Ours-VLA.** The belief planner of §5, with the uncertainty signals added to its observations. After each failed
attempt the observation is the failure type together with the binned predictor score at the next decision point (low,
medium or high, at calibration-split quantiles), and P(observation | d, action, k) is counted from the training trees
as before. The score at the first decision point, before any attempt, also updates the start-state prior, which itself comes from
the start images as in Ours-vision, never from object metadata. A6 (§7.2) is
the spread-only version of this, with two bins. Unlike the thresholds, the planner remembers earlier attempts: two
uncertain failures in a row move the belief toward infeasible, and the planner also chooses *how* to retry.

The question §7.5 tests: **with the same π0.5 signals, does a belief updated after every attempt beat thresholding a
success predictor?** The expert results (§6.2, §6.9) suggest most of the gain may come from the signals rather than the
planning; a tie between Ours-VLA and B14 would support that.

**Statistics.** Mean reward per episode with 95% bootstrap CIs (10,000 resamples; Efron & Tibshirani, 1993); differences between methods are
paired by test start.

## 6. Results

### 6.0 Main result: from camera images only

*TODO (team): renumber §6.0–6.9 in the final pass.*

At the default costs (c_help = 3, c_fail = 0.5), on the 488 test starts, with no object features:

| Method | Reward (95% CI) | Success | Help |
|---|---|---|---|
| O2 clairvoyant (knows every outcome) | 3.49 | | |
| O1 knows the difficulty | 2.43 [1.85, 3.00] | 0.43 | 0.57 |
| **Ours-vision (belief POMDP, image prior)** | **1.17 [0.58, 1.78]** | 0.37 | 0.63 |
| A5 same, untuned image prior | 1.12 [0.53, 1.73] | 0.37 | 0.63 |
| **B6′ threshold on the image success predictor V1** | **0.76 [0.20, 1.32]** | 0.31 | 0.69 |
| B1 never ask | 0.60 [−0.02, 1.22] | 0.36 | 0.64 |
| B3 ask after two failures | 0.59 [0.01, 1.18] | 0.33 | 0.67 |
| B2 always ask | −3.00 | 0.00 | 1.00 |
| *Privileged reference:* Ours with object features | 1.37 [0.79, 1.97] | 0.37 | 0.63 |
| *Privileged reference:* B6 with object features | 1.00 [0.42, 1.59] | 0.35 | 0.65 |

Paired differences: Ours-vision − B6′ = +0.41 [+0.11, +0.73]; − never ask = +0.57 [+0.20, +0.94]; − ask after two
failures = +0.58 [+0.26, +0.90]. Giving up the object features costs the planner 0.20 [−0.45, +0.06].

**Over the cost grid** (`reports/help_eval/expert/summary.md`, "Vision only"), the result depends on the cost of a
failed attempt. With c_fail = 0.5, Ours-vision beats B6′ at every help cost (+0.31 to +0.72, every CI above zero). With
c_fail = 1 they tie (−0.08 to +0.33, every CI includes zero). With c_fail = 2, B6′ is ahead (by 0.15 to 0.38;
significant only at c_help = 1). The reason is visible in the predictors: V1, the image-based success predictor, is the
best predictor we have (AUROC 0.85 at the first attempt, against 0.75 for the feature-based V0), and B6′ consults it
before every attempt. The planner uses the images only for its starting guess; after a failure it sees only the failure
type. When failed attempts are expensive, re-reading the scene before the second attempt is worth more than the
planner's model of how attempts fail. Adding the binned V1 score to the planner's failure observations (A8) did not
close this gap, because after a failure V1 is almost always near zero (median 0.018), so a two-level split carries
little information. §5.1's π0.5 version uses richer, policy-level signals for the same purpose.

**How this result was reached, for transparency.** The image prior with fixed settings (A5) was evaluated first. Ours-
vision differs only in choosing the prior's PCA size and penalty on the calibration split, a change made after seeing
A5 lose to B6′ at high failure costs on the test set. We therefore confirmed it on data that played no part in it.

| Test set | n | Ours-vision | B6′ | Ours-vision − B6′ (95% CI) | Cost settings ahead / behind (significant) |
|---|---|---|---|---|---|
| Split 0 (main) | 488 | 1.17 | 0.76 | +0.41 [+0.11, +0.73] | 5 / 1 |
| Split 1 | 473 | 1.25 | 0.75 | +0.49 [+0.09, +0.89] | 9 / 0 |
| Split 2 | 473 | 0.97 | 0.94 | +0.03 [−0.31, +0.37] | 3 / 0 |
| Split 3 | 479 | 0.98 | 0.54 | +0.44 [+0.09, +0.79] | 5 / 0 |
| Split 4 | 500 | 0.85 | 0.54 | +0.31 [−0.03, +0.66] | 0 / 5 |
| **Fresh starts** | **880** | **1.00** | **0.53** | **+0.47 [+0.22, +0.72]** | **9 / 0** |

- **Other splits** (`reports/help_eval/expert_split*/summary.md`): Ours-vision is ahead of B6′ at the default costs on
  all five splits, significantly on three. Over the 75 split × cost settings it is significantly ahead in 22 and
  significantly behind in 6, all six with the highest failure cost (c_fail = 2; five on split 4).
- **Fresh starts** (`reports/help_eval/expert_fresh_frames/summary.md`): the 880 trees of §6.7 were re-collected with
  camera frames (same seeds, identical outcomes) and scored with every model fit and tuned on the original trees only.
  Ours-vision beats B6′ by +0.47 [+0.22, +0.72] at the default costs and is ahead at all 15 cost settings (by +0.03 to
  +0.78; significantly in 9, never significantly behind). It is level with the privileged planner that sees the object
  features (+0.17 [−0.05, +0.38]) and beats never asking (+0.93 [+0.66, +1.20]). Its one bad group is the metal spoon
  (−0.82 [−0.89, −0.74] against B6′).

So the trade-off at high failure costs seen on the main split is real on some splits but not on unseen starts; at low
and moderate failure costs the gain is consistent.

**Objects too big to grasp** (`reports/help_eval/expert_big/summary.md`; 115 starts each, all infeasible, scored with
the models of the main split). The best possible policy asks at once (−3 per episode). No method does: at the default
costs a first attempt costs only 0.5, so every method tries at least once. What separates them is how quickly they give
up.

| Method | Reward | Failed attempts per episode: 3× orange / 2× tomato / 3× wooden ball |
|---|---|---|
| Ours-vision | −3.78 | 1.00 / 2.22 / 1.47 |
| B6′ (image success predictor) | −3.93 | 1.57 / 2.17 / 1.83 |
| B6 (object features) | −4.42 | 2.97 / 2.59 / 2.97 |
| Ours (object features) | −4.51 | 3.00 / 3.00 / 3.00 |
| B1 never ask | −4.50 | 3.00 / 3.00 / 3.00 |

Ours-vision − B6′ = +0.14 [+0.10, +0.19]; Ours-vision − Ours with object features = +0.73 [+0.69, +0.78]. On the 3×
orange, Ours-vision asks after exactly one failure on all 115 starts. The methods given the object's size and mass do
not recognize these objects as hopeless, even though their size is far outside the training range. The 2× tomato is
the hardest case for both image methods.

### 6.1 With privileged object features: shelf, scripted expert, default costs

*Sections 6.1–6.9 give the policies the object's size, mass and friction (and V0 the simulated object pose). They were
the original main results and remain the most thoroughly checked.*


| Method | Reward (95% CI) | Success | Asks | Failed attempts / ep | Ours − method (95% CI) |
|---|---|---|---|---|---|
| O2 clairvoyant | 3.49 [2.93, 4.06] | | | | |
| O1 difficulty oracle | 2.43 [1.85, 3.00] | 0.43 | 0.57 | 0.33 | |
| **Ours (belief POMDP)** | **1.37 [0.79, 1.97]** | 0.37 | 0.63 | 0.83 | — |
| B8 QMDP | 1.38 [0.79, 1.99] | 0.38 | 0.62 | 0.88 | −0.01 [−0.14, +0.12] |
| **B6 V_k threshold** | **1.00 [0.42, 1.59]** | 0.35 | 0.65 | 0.84 | +0.37 [+0.00, +0.75] |
| B5 V0 at start only | 0.99 [0.43, 1.56] | 0.34 | 0.66 | 0.76 | +0.38 [−0.03, +0.80] |
| B9 fitted Q (RL) | 0.93 [0.33, 1.54] | 0.35 | 0.65 | 1.21 | +0.44 [+0.21, +0.67] |
| B6′ V1 threshold (images) | 0.76 [0.20, 1.32] | 0.31 | 0.69 | 0.56 | +0.61 [+0.30, +0.94] |
| B1 never ask | 0.60 [−0.02, 1.22] | 0.36 | 0.64 | 1.89 | +0.77 [+0.37, +1.17] |
| B7 myopic EU | 0.60 [−0.01, 1.23] | 0.36 | 0.64 | 1.89 | +0.77 [+0.37, +1.16] |
| B3 ask after 2 failures | 0.59 [0.01, 1.18] | 0.33 | 0.67 | 1.32 | +0.78 [+0.44, +1.14] |
| B4 random | −0.28 [−0.73, 0.19] | 0.26 | 0.74 | 1.15 | +1.65 [+1.31, +1.99] |
| B2 always ask | −3.00 | 0.00 | 1.00 | 0.00 | +4.37 [+3.79, +4.96] |

"Asks" counts forced asks too (after a third failure or a terminal failure). Half the test starts are infeasible, so
every method must ask often; what separates them is how many failed attempts they spend before asking, and whether they
find the success on recoverable starts.

**C1: a learned predictor beats the simple rules.** Holds. B6 (1.00) and Ours (1.37) both beat never asking (0.60),
always asking (−3.00) and asking after two failures (0.59). Ours beats never asking by +0.77 [0.37, 1.17]. Ours gets
almost the same success rate as never asking (0.37 vs 0.36) with less than half the failed attempts (0.83 vs 1.89).

**C2: a structured belief beats thresholding the value function.** Borderline. Ours − B6 = +0.37 [0.00, 0.75] at the
default costs. Over the 15 cost settings the CI excludes zero in 5 (four of them with the cheapest failure cost,
c_fail = 0.5, and two with the highest help cost, c_help = 8) and Ours is never significantly worse than B6 (Figure 2).
Borderline on this split alone, but the difference is positive on all five data splits we tried and significant on
880 fresh starts collected afterwards (+0.28 [0.05, 0.53]; §6.7).

**C3: offline RL.** Fitted Q-iteration (0.93) beats the simple rules but not Ours (+0.44 [0.21, 0.67] for Ours), even
though it sees the same features and the same training trees. This gap is the least robust of the three: Ours stays
ahead on every other split and on the fresh starts, but not significantly (§6.6), so the safe claim is that offline
RL does not beat the belief planner.

![Figure 1](../help_eval/expert/success_vs_help.png)

*Figure 1. Success rate against help rate as the help cost varies (privileged features, c_fail = 0.5). At every help
cost, Ours both asks less and succeeds more often than the other methods: it lies above and to the left of them.*

![Figure 2](../help_eval/expert/ours_minus_b6_heatmap.png)

*Figure 2. Ours − B6 reward over the cost grid, with 95% paired CIs.*

### 6.2 Where the gain comes from (ablations)

| Variant | Reward | Ours − variant (95% CI) |
|---|---|---|
| Ours | 1.37 | — |
| B8 QMDP (no information-gathering lookahead) | 1.38 | −0.01 [−0.14, +0.12] |
| A7 + previous outcome (§6.5) | 1.40 | −0.03 [−0.28, +0.22] |
| A3 success/failure only (no failure types) | 1.37 | −0.00 [−0.16, +0.15] |
| A5 image prior instead of feature prior | 1.12 | +0.25 [+0.00, +0.51] |
| A4 no adjust action | 0.56 | +0.81 [+0.52, +1.12] |
| A1 uniform prior | 0.23 | +1.14 [+0.84, +1.45] |
| A2 frequency prior (same for every start) | 0.19 | +1.19 [+0.89, +1.50] |

- **The start-state prior matters most.** Without a per-start prior (A1, A2) Ours falls below never asking.
- **Choosing how to retry matters.** Without the adjust action (A4) the reward drops by 0.81.
- **Lookahead and failure types do not.** QMDP and the success/failure-only model tie Ours.

So the honest headline is *"a learned prior plus Bayes updates over difficulty, with a choice of retry strategy, beats
thresholding a success predictor"*, not *"planning ahead helps"*.

### 6.3 The success predictors

| Predictor | Split | AUROC before attempt 1 | before attempt 2 | before attempt 3 |
|---|---|---|---|---|
| V0 (features) | in distribution | 0.75 | 0.74 | 0.79 |
| V1 (images) | in distribution | 0.85 | 0.77 | 0.70 |
| V0 | orange (held out) | 0.74 | 0.69 | 0.75 |
| V1 | orange (held out) | 0.73 | 0.65 | 0.62 |

V1 ranks starts better than V0 before the first attempt (0.85 vs 0.75), but B6′ with V1 earns less than B6 with V0
(0.76 vs 1.00): it asks more often (voluntary ask rate 0.63 vs 0.51). On the orange, both predictors are badly
over-confident about failure: the true success rate before the first attempt is 0.67, and V0's calibration error is
0.37 (Figure 4). The difficulty head is 64% accurate in distribution but only 17% on the orange, which it mostly calls
infeasible.

![Figure 4](../help_eval/expert/reliability_v0_v1.png)

*Figure 4. Reliability diagrams for V0 and V1 on the test split.*

### 6.4 An example episode, and a failure mode

![Figure 3](../help_eval/expert/example_episode.png)

*Figure 3. Two test starts played by Ours (frames, belief, Q values) with B6's decision at the same points.*

(a) On a recoverable orange start, Ours's prior is split between recoverable and infeasible, and the planner prefers
to *adjust* first. The adjusted approach succeeds (+10). B6 sees V_k = 0.29 > τ, attempts the default grasp, fails,
adjusts, fails, and ends up asking (−4).

(b) On a recoverable drumstick start, the default grasp is *unreachable*. Ours's belief moves toward "recoverable",
but it keeps choosing *attempt*, repeating the same unreachable grasp three times (−4.5). B6, which continues by
adjusting after a failure, succeeds on its second try (+9.5).

The reason is a modelling choice. Ours's observation model P(outcome | d, a, k) does not depend on *which* failure
came before. In training, after an unreachable first attempt on a recoverable start, adjusting succeeds 8 of 71 times
and repeating succeeds 1 of 71. But averaged over all histories, the model estimates P(success | recoverable, second
attempt) at 0.29 for repeating and 0.15 for adjusting, so it repeats. This also explains why failure types do not help
in the A3 ablation: they update the belief about difficulty, but never inform which retry to choose.

### 6.5 Fixing it: conditioning on the previous outcome (A7)

A7 replaces P(o | d, a, k) with P(o | d, a, k, o_prev), where o_prev is the previous attempt's outcome. To cope with
sparse histories, each conditional distribution is shrunk toward the pooled one with a pseudo-count strength tuned on
the calibration split (from {0.5, 1, 2, 5, 10, 25}; 0.5 is chosen in 13 of 15 settings). Belief updates and planning
carry o_prev along; nothing else changes.

| c_help, c_fail | A7 | A7 − Ours (95% CI) | A7 − B6 (95% CI) |
|---|---|---|---|
| 3, 0.5 (default) | 1.40 | +0.03 [−0.22, +0.28] | **+0.40 [+0.04, +0.78]** |
| 3, 1 | 1.06 | +0.25 [+0.06, +0.47] | +0.52 [+0.20, +0.86] |
| 3, 2 | 0.51 | +0.37 [+0.21, +0.56] | +0.37 [+0.06, +0.69] |
| 8, 2 | −2.56 | +0.60 [+0.32, +0.92] | +0.78 [+0.35, +1.23] |

Over all 15 cost settings (full table in `reports/help_eval/expert/summary.md`):

- **A7 beats B6 in 14 of 15**, with the CI excluding zero (the exception is c_help = 1, c_fail = 2: +0.20
  [−0.06, +0.45]). This turns C2 from borderline into a clear result.
- **A7 beats Ours in 8 of 15** and is never significantly worse. Its gains come at higher failure costs: at
  c_fail = 0.5 it ties Ours.
- At the default costs, A7 acts differently from Ours on 86 of 488 test starts. It earns more on 21 (16 of them
  recoverable: it finds the adjust that works) and less on 35 (19 infeasible, 10 easy, 6 recoverable). Counting
  successes: A7 wins 11 that Ours loses and loses 9 that Ours wins; most other differences are one failed attempt
  (±0.5). The net is a tie.
- It does not rescue the drumstick episode in Figure 3b: it adjusts first, fails, and asks (−3.5 instead of −4.5).

**Caveat.** We designed A7 after looking at a test episode (Figure 3b). The evidence that motivates it (adjust 8/71
vs. repeat 1/71 after "unreachable") is from the training split, and its one hyperparameter is tuned on calibration,
but the choice to try it was informed by the test set. We therefore tested it again on fresh starts collected after
the change (§6.7), where it holds up.

### 6.6 Robustness across costs

Across the 15 cost settings (`reports/help_eval/expert/summary.md`, second table) the picture at the default costs
holds. Ours is never significantly worse than B6, and beats never asking in all 15 settings. Among the methods
without oracle knowledge, QMDP is the closest competitor: it is the best other method in 14 of 15 settings and
within ±0.04 of Ours in most. Ours is significantly behind the best other method in only two settings, both with the
highest failure cost (c_fail = 2): B6′ at c_help = 1 (−0.25 [−0.47, −0.02]) and QMDP at c_help = 3 (−0.23 [−0.41,
−0.07]). A7, the variant of §6.5, earns the highest reward of any non-oracle method in 14 of 15 settings on the
original test set and in 14 of 15 on the fresh starts of §6.7.

Two comparisons are less settled than the default-cost table suggests (`reports/help_eval/expert_splits.md`, §6.7):

- **Ours vs. offline RL (B9).** Ours is ahead on every test set we tried, but significantly only on the main split
  (+0.44 [0.21, 0.67]). On the other four splits the gap is +0.03 to +0.28 with CIs that include zero, and on the
  fresh starts it is +0.17 [−0.04, +0.37]. We therefore claim only that B9 does not beat Ours.
- **Ours vs. QMDP.** They tie on the main split; Ours is ahead on split 1 (+0.17 [0.03, 0.33]) and behind on the
  fresh starts (−0.21 [−0.34, −0.08], significantly in 7 of 15 cost settings). The lookahead of the full POMDP does
  not reliably help, consistent with the A-series ablations.

![Figure 5](../help_eval/robustness.png)

*Figure 5. The three key paired differences at the default costs on each of five data splits and on the 880 fresh
starts.*

### 6.7 Confirmation: other data splits and fresh starts

The main result uses one random 60/15/25 split of the training objects' starts. We checked two ways that it is not an
accident of that split or of our own choices.

**Other splits.** Re-running everything with four other split seeds (`reports/help_eval/expert_splits.md`):

| Split | Test n | Ours | A7 | B6 | B1 | Ours − B6 (95% CI) | A7 − Ours (95% CI) |
|---|---|---|---|---|---|---|---|
| 0 (main) | 488 | 1.37 | 1.40 | 1.00 | 0.60 | +0.37 [+0.00, +0.75] | +0.03 [−0.22, +0.28] |
| 1 | 473 | 1.38 | 1.50 | 0.85 | 0.60 | +0.53 [+0.16, +0.91] | +0.12 [−0.11, +0.34] |
| 2 | 473 | 1.05 | 0.94 | 0.84 | 0.68 | +0.22 [−0.09, +0.53] | −0.12 [−0.29, +0.04] |
| 3 | 479 | 0.81 | 0.99 | 0.31 | 0.17 | +0.50 [+0.18, +0.83] | +0.18 [−0.02, +0.39] |
| 4 | 500 | 0.83 | 0.67 | 0.31 | 0.31 | +0.52 [+0.06, +0.99] | −0.16 [−0.36, +0.03] |

- Ours beats B6 on every split (significant on 4 of 5 at the default costs), and is never significantly worse than
  B6 in any of the 75 split × cost settings.
- Ours beats never asking on every split.
- A7 versus Ours depends on the split: ahead on three, behind on two, never significant at the default costs. On
  split 4 it is significantly worse than Ours in 2 of 15 cost settings.

**Fresh starts.** After all the analysis above, we collected 880 new trees (20 new starts per object × 4 fault
conditions, from seeds disjoint from the original data) and scored every method on them, with all models fit and
tuned on the original train and calibration splits only (`reports/help_eval/expert_fresh/summary.md`). Nothing was
fit, tuned or inspected on these trees before scoring.

| Method | Reward (95% CI) | Ours − method (95% CI) |
|---|---|---|
| O1 difficulty oracle | 2.34 [1.91, 2.77] | −1.51 [−1.79, −1.23] |
| A7 (+ previous outcome) | 1.21 [0.77, 1.65] | −0.38 [−0.56, −0.20] |
| B8 QMDP | 1.04 [0.61, 1.47] | −0.21 [−0.34, −0.08] |
| **Ours** | **0.83 [0.40, 1.26]** | — |
| B9 fitted Q | 0.66 [0.22, 1.10] | +0.17 [−0.04, +0.37] |
| **B6 V_k threshold** | **0.55 [0.13, 0.97]** | +0.28 [+0.05, +0.53] |
| B3 ask after 2 failures | 0.26 [−0.16, 0.69] | +0.57 [+0.34, +0.81] |
| B1 never ask | 0.07 [−0.38, 0.51] | +0.76 [+0.51, +1.01] |
| B2 always ask | −3.00 | +3.83 [+3.40, +4.26] |

- **C1 and C2 hold on unseen data.** Ours beats B6 by +0.28 [0.05, 0.53], significantly in 11 of 15 cost settings
  and never significantly worse.
- **A7 holds up.** It beats B6 in all 15 cost settings and Ours in 14 of 15 (+0.38 [0.20, 0.56] at the default
  costs), so the post-hoc fix of §6.5 generalizes to starts collected after it was designed.
- QMDP, which tied Ours on the original test set, is ahead of it here (+0.21 [0.08, 0.34]), so we do not claim the
  full POMDP planner is better than QMDP.
- Rewards are lower overall than on the original test set (Ours 0.83 vs 1.37), but the ordering of methods is the
  same.
- **Scoring on trees equals running live.** We re-collected 220 of the fresh trees (5 starts per object and fault
  condition) in a separate run: all 2,278 attempt outcomes were identical. The simulator is deterministic given the
  start seed, so a policy scored on a tree gets exactly the episode it would have produced in the simulator.

### 6.8 Where the difference comes from: recoverable starts

Splitting the default-cost reward by the hidden difficulty shows where the methods differ. Original test set (488) and
fresh starts (880); success rate and failed attempts per episode in parentheses:

| Difficulty | n (orig / fresh) | B1 never ask | B6 V_k threshold | Ours | A7 |
|---|---|---|---|---|---|
| Easy | 149 / 255 | +10.00 / +10.00 | +10.00 / +10.00 | +9.99 / +9.71 | +9.40 / +9.64 |
| Recoverable | 99 / 181 | −0.97 / −2.54 | −1.35 / −2.51 | +0.31 / −0.55 | +1.46 / +1.38 |
| — success rate | | 0.26 / 0.15 | 0.20 / 0.12 | 0.33 / 0.26 | 0.41 / 0.40 |
| Infeasible | 240 / 444 | −4.58 / −4.57 | −3.62 / −3.64 | −3.54 / −3.71 | −3.59 / −3.71 |
| — failed attempts | | 2.87 / 2.88 | 1.03 / 1.16 | 0.96 / 1.30 | 1.01 / 1.30 |

- **Infeasible starts: no difference between the learned methods.** B6, Ours and A7 all ask after about one failed
  attempt, saving almost two failed attempts per episode over never asking. Thresholding a success predictor is
  already good at *giving up*.
- **Easy starts: no difference.** Every method succeeds; Ours and A7 occasionally ask or adjust unnecessarily
  (up to 4% of easy starts lose their success).
- **Recoverable starts: all of the gap.** Ours finds the success on 33% of them (26% fresh) against 20% (12%) for B6,
  because it picks *adjust* when the evidence points to "recoverable" rather than always following the default
  retry order. A7, which also uses the previous failure type, raises this to 41% (40%).

So the value of the belief model is not in deciding *when to ask*, where a calibrated success predictor does as well,
but in deciding *how to keep trying* before asking. This matches the ablations: removing the adjust action (A4) or the
per-start prior (A1, A2) hurts most.

### 6.9 The size of the gain, in plain terms

Mean rewards are small for every method because half the starts are infeasible, where the best possible outcome is
to ask at once (−3). Two views make the differences easier to judge (`reports/help_eval/plain_numbers.md`).

**Share of the possible gain.** We rescale each method's reward so that never asking is 0% and the difficulty oracle
O1 (our planner told the true difficulty) is 100%:

| Method | Original test (488) | Fresh (880) |
|---|---|---|
| B3 ask after 2 failures | −1% | 8% |
| B9 fitted Q | 18% | 26% |
| **B6 V_k threshold** | **22%** | **21%** |
| **Ours** | **42%** | **34%** |
| B8 QMDP | 42% | 43% |
| A7 + previous outcome | 44% | 50% |

Thresholding the success predictor recovers about a fifth of the possible gain on both sets. The belief planner
recovers a third to two fifths, and the best variants about half. Every real method stays far from the oracle: knowing
the difficulty is worth more than anything the methods infer.

**Start by start.** Comparing Ours and B6 on each start (default costs):

| | Original test (488) | Fresh (880) |
|---|---|---|
| Same reward | 336 | 614 |
| Small difference, < 5 reward (the same end result, more or fewer failed attempts): Ours ahead / behind | 54 / 50 | 73 / 133 |
| Big difference, ≥ 5 reward (one succeeds, the other does not): Ours ahead / behind | 31 / 17 | 40 / 20 |
| Total difference (per start) | +182 (+0.37) | +250 (+0.28) |

The two methods behave identically on about 70% of starts. The whole gain comes from the few dozen starts where one
of them finishes the task and the other does not, and Ours wins about two thirds of those. The small differences
cancel on the original test set and go against Ours on the fresh starts, where it more often spends one extra failed
attempt before asking. A7 widens the big-difference margin on the fresh starts to 63 / 19.

## 7. Second task and the learned policy

### 7.1 Drawer, scripted planner

Every method except always ask and ask-after-k is within 0.4 reward of the clairvoyant (Ours 5.87, B6 5.80, never ask
5.78, clairvoyant 6.18), so this task cannot separate the methods. Ours beats never asking by a small but
significant +0.09 [+0.04, +0.14].

That gain relies on the drawer's travel, which the simulator reports: the planner bins each failed pull by how far the
drawer moved (a locked drawer stops at about 8 mm, a stuck one at 19–20 mm), and V0 also takes it as a feature. With
outcomes reduced to success or failure (A3), the planner never asks voluntarily at the default costs and ties never
asking (5.78); with costlier failures it falls below it (c_help = 3: 4.90 vs. 5.25 at c_fail = 1, 4.06 vs. 4.19 at
c_fail = 2). A real robot could estimate the pull distance from its gripper's position while holding the handle; we
did not test that.

### 7.2 pi0.5 on the drawer

29 test episodes. At the default costs every learned method, Ours included, behaves like never asking (6.22), because
the drawer policy usually succeeds on a re-pull. Asking after two failures is much worse (4.55; Ours − B3 =
+1.67 [+0.28, +3.48]). With c_fail = 2, Ours and QMDP beat never asking by +0.21 [0.00, 0.41]; without the drawer's travel (A3) that
gain disappears (4.31, the same as never asking).

### 7.3 pi0.5 on the shelf

21 test starts, 17 of them infeasible, because the fine-tuned shelf policy rarely succeeds. Here the belief planner
does badly: it asks at almost every start, but about half the time only after a failed attempt (−3.24), while asking right away gives −3.00
and fitted Q gives −2.19. With this few successes, neither the prior nor the observation model can be trained well.

### 7.4 Takeaway

The pipeline runs end to end on a learned VLA policy: collect trees, fit the predictors, score every method. With 21–29
test episodes, the results are too noisy to rank methods.

### 7.5 π0.5 with its own uncertainty signals

**Data** (`data/shelf_pnp/pi05_trees/full1`, `reports/help_eval/pi05_full1/summary.md`). 420 trees from the fully
fine-tuned π0.5 (§4): 30 nominal starts for each of the nine training objects, the orange, the metal spoon and the
three objects too big to grasp, collected on the Iris cluster (one policy server and 6 simulator workers per GPU).
The actions are *continue* (π0.5 goes on from where it is) and *reset* (open the gripper, back out, return the arm
home, then π0.5 again); both are played out at every decision point. At every decision point we log the camera frames,
the chunk spread over N = 5 sampled chunks, and the pooled backbone activations (2,048 numbers). Because π0.5 samples
its actions, each branch is one draw, not a fixed outcome. Train/calibration/test split by start as in §4, held-out
objects in test only: 162 / 36 / 222 trees. The test set has 15 easy, 8 recoverable and 199 infeasible starts.

**The signals carry information, but there is little success to find.** Only 4% of test decision points lead to a
success if the robot keeps going. The calibrated predictors rank them reasonably: AUROC 0.71 for P(success | spread),
0.69 for the probe and 0.69 for both together (824 decision points). The image predictor V1 reaches 0.73 before the
first attempt on the training objects.

**Help decisions at the default costs** (c_help = 3, c_fail = 0.5):

| Method | Signal | Decision rule | Reward (95% CI) | Success | Help |
|---|---|---|---|---|---|
| O2 clairvoyant | oracle | | −1.68 | | |
| O1 difficulty oracle | oracle | belief planner | −1.76 [−2.25, −1.24] | 0.10 | 0.90 |
| **B14** | spread + probe | threshold | **−2.75 [−3.16, −2.30]** | 0.06 | 0.94 |
| B9 | state | offline RL | −2.76 [−3.25, −2.24] | 0.08 | 0.92 |
| B13 | probe | threshold | −2.85 [−3.34, −2.30] | 0.09 | 0.91 |
| B6′ | camera images (V1) | threshold | −2.91 [−3.35, −2.43] | 0.07 | 0.93 |
| B10 | spread | learned threshold | −2.94 [−3.45, −2.38] | 0.09 | 0.91 |
| B9′ | state + VLA signals | offline RL | −2.96 [−3.41, −2.47] | 0.07 | 0.93 |
| B2 always ask | none | fixed rule | −3.00 | 0.00 | 1.00 |
| B12 (ε = 0.1, 0.2) | spread | conformal threshold | −3.00 | 0.00 | 1.00 |
| B3 ask after two failures | none | fixed rule | −3.02 [−3.52, −2.47] | 0.08 | 0.92 |
| Ours-vision (A9) | images + failure history | belief update + planning | −3.03 [−3.50, −2.52] | 0.07 | 0.93 |
| **Ours-VLA** | spread + probe + failure history | belief update + planning | **−3.03 [−3.49, −2.54]** | 0.07 | 0.93 |
| B11 | spread | raw threshold | −3.13 [−3.67, −2.55] | 0.09 | 0.91 |
| B1 never ask | none | fixed rule | −3.25 [−3.79, −2.63] | 0.10 | 0.90 |

Paired differences: Ours-VLA − B14 = −0.28 [−0.52, −0.01], and Ours-VLA is behind B14 at all 15 cost settings
(significantly in 13). Ours-VLA − never ask = +0.21 [−0.14, +0.51]; Ours-vision − B6′ = −0.12 [−0.34, +0.12]. The
conformal rule B12 cannot reach a failure rate of 10% or 20% among the attempts it allows, so it always asks.

**Why the thresholds win here.** With this policy, trying again almost never pays. Its first attempt succeeds on 12%
of the normal-size starts, and continuing after a failed first attempt adds only two successes in 330 starts; a reset
helps more (65 of the 330 starts have some successful path), but it is the right choice on too few starts to learn
when. So the best a help policy can do is try once where the start looks promising and then ask, which is what a
well-tuned threshold does: B14 asks on its own in 92% of test episodes, after 0.84 failed attempts on average. The
belief planner, whose observation model is counted from only 162 training trees with a handful of successes, keeps
trying more often (65% voluntary asks, 1.55 failed attempts per episode) and pays for it. Among the 222 test starts,
only 23 are not infeasible; on a test set like this, every method's reward is set mostly by how fast it gives up.

**Not the gripper command.** On the nine objects it ever picks up (all normal-size objects but the tape and the metal
spoon), 41 of 270 first attempts succeed; 71 carry the object and place it off target, 75 time out without grasping,
63 close on the object but lose it before lifting it, 17 slip and 3 push it off the shelf. The grasp losses looked like
a problem we had found and fixed for the drawer policy: π0.5's state reports the jaws' position, not its last command,
so right after a close the next chunk sees open jaws and may command open again. We added a gripper latch that holds a
close for one second (`HELP_PI05_GRIP_HOLD=15` in `helpsim/pi05_shelf.py`; on replayed expert episodes it changes no
outcome) and re-collected all 420 trees with it (run `full1_latch`). It did not help: first-attempt success on the same
nine objects fell to 34 of 270 (13%), grasp losses rose to 78 and off-shelf pushes to 5. The weak grasps come from the
policy itself, so the latch is off by default and every π0.5 number in this report is from the trees without it.

### 7.6 π0.5 executing 16 steps per chunk (main π0.5 result in the paper)

After the trees above we swept how many steps of each 32-step chunk π0.5 executes before querying again, on first
attempts only (episodes with one attempt, 30 starts for each of the nine objects it picks up; runs `sweep_e*` on Iris):
executing 2, 4, 8, 16 or 32 steps gives 3% (6/189), 6% (17/270), 13% (36/270), 23% (63/270) and 26% (57/220) success;
checkpoint 1999 at 8 steps gives 9%. Sixteen is the setting our group's π0.5 recipes use (H32/K16), and with short
execution each query draws fresh noise and can switch modes mid-grasp. We chose 16 from this sweep, before collecting
trees with it and without looking at any help result, and re-collected all 420 trees (run `full1_e16`, same checkpoint,
same starts, data/shelf_pnp/pi05_trees/full1_e16; report `reports/help_eval/pi05_e16/summary.md`).

- First attempts succeed on 48 of 330 normal-size starts (41 at 8 steps); after a failed first attempt, continuing
  recovers 6 starts (2) and a reset 26 (20); 89 starts have some successful path (65). Test set: 17 easy, 17
  recoverable, 188 infeasible (15, 8, 199).
- Ours-VLA − B14 at default costs: +0.10 [−0.19, +0.40] (−0.28 [−0.52, −0.01] at 8 steps). Over the 15 costs: ahead
  at 14, tied at c_help 8 / c_fail 0.5, significantly ahead at 7 (every c_fail = 2, and c_fail = 1 at c_help 1 and 2),
  never behind. Ours-VLA fails less before asking (1.36 vs. 1.56 failed attempts per episode).
- Vision only: A9 − B6′ = −0.06 [−0.37, +0.27] (−0.12 at 8 steps); Ours-VLA − B6′ = −0.15 [−0.41, +0.15]. The image
  prior without tuning (A5) and with the image score (A8) are ahead of B6′ at several costs, but A9 is the method we fixed
  in advance, so we report the tie.
- AUROC of the VLA success predictors: spread 0.70, probe 0.58, both 0.58.

We also started a continuation of training to 12,000 steps (`full2`) but cancelled it: it could not get four GPUs in
time. Longer training remains untested; our group's notes report that, on their tasks, more steps alone did not fix
grasp failures and that the best checkpoint was often not the last.

## 8. Limitations

- The main result uses a scripted expert, not a learned policy. Our fully fine-tuned π0.5 succeeds on only 12% of
  first attempts and rarely recovers, which leaves a help policy little to decide (§7.5); the belief planner's
  advantage depends on retries that sometimes work.
- In the vision-only setting the planner looks at the images only before the first attempt; on some splits it trails
  the image-based threshold when failed attempts are expensive (§6.0), though not on the fresh starts. Feeding a
  calibrated per-attempt signal into the observation model (A8, Ours-VLA) did not fix this in our data.
- The too-big objects are scaled copies of kitchen objects; real large objects also differ in shape and texture.
- Difficulty labels are defined by outcomes within three attempts.
- Simulation only. The kitchen asset set has no cups; held-out generalisation is tested with the orange and the metal
  spoon only.
- Scoring is on recorded trees. This matches live execution in our simulator, which we found to be deterministic
  (§6.7), but a real robot would not be.
- Training needs counterfactual trees. The planner itself runs on ordinary episodes (the start's features and each
  try's outcome), but its difficulty labels, and therefore its prior and outcome table, come from playing every start
  out every possible way. That is cheap in simulation and impossible on a real robot, where a start can't be replayed.
- The fitted model is specific to this setup. The prior uses start and target positions on this shelf, and the outcome
  table describes this arm with this controller. A new object in the same setup gets a sensible prior (the features are
  physical, not object names), but a new shelf, kitchen or robot would need the model relearned. The method's structure
  transfers; its numbers do not.
- The help policy is fixed after training. It does not improve with experience, and it does not adapt if the low-level
  policy gets better or worse.
- Ours's observation model ignores the previous failure type when choosing the next action (§6.4). A7 fixes this.
  It was designed after looking at a test episode (§6.5), then confirmed on fresh starts (§6.7), but its advantage
  over Ours varies across data splits.
- The help cost is a constant; a real person's cost depends on context.

## 9. Conclusion and future work

Learned help policies clearly beat fixed rules such as never asking or asking after two failures. From camera images
alone, a belief over the task's hidden difficulty beats thresholding an image-based success predictor: by 0.41 reward
per episode on the main test set, on all five data splits, and by 0.47 on 880 starts collected after the analysis,
where it is ahead at every cost setting. Where we analyzed the gain in detail (with object features, §6.8), it does
not come from deciding *when* to give up, which a calibrated success predictor already does well, but from deciding
*how* to keep trying: the planner picks the retry that the evidence favors and so finds the success on more of the
recoverable starts. From the images it also gives up quickly on objects too big to grasp, which the same planner
given the object's size and mass does not.

The picture changes with a weak base policy. With our fully fine-tuned π0.5, which succeeds on 12% of first attempts
and almost never on a retry, there is little to gain from trying again, and a threshold on the policy's own uncertainty
signals (spread plus an internals probe) does slightly better than the planner using the same signals. Help-seeking and
the base policy cannot be studied apart: a planner that reasons about retries pays off only when retries sometimes work.

### What's next

Ordered roughly from cheapest to most ambitious. Items 1–4 could be done with the data we already have.

1. **Longer histories in the observation model.** A7 conditions on the previous outcome; conditioning on the previous
   action as well, with the same back-off to the simpler model when data is thin, is the natural next step. Check it on
   the fresh starts, as we did for A7.
2. **A fully learned observation model from the policy's own features.** §5.1 bins a predictor's score into a few
   symbols and counts them. The next step is to model P(features | difficulty) directly, without bins, as in SAFE (Gu et
   al., 2025) and VLAConf (Huang et al., 2026), and to use evidence from *during* an attempt rather than only at its
   boundaries.
3. **Guarantees on the ask decision.** Combine the belief with conformal calibration (Angelopoulos & Bates, 2021; Ren et
   al., 2023) so that, for example, the rate of "asked although the robot would have succeeded" is bounded.
4. **Learning without counterfactual trees.** Treat difficulty as a hidden variable and fit the prior and outcome
   table to ordinary logged episodes, one path each, with expectation-maximization (Dempster et al., 1977). This removes
   the need to replay starts and is what a real robot would require. Our trees make it testable: hide all but one path
   per start, fit with EM, and compare with the model fitted on full labels.
5. **Transfer to new settings.** Replace the shelf-specific position features with image or policy features that carry
   across scenes (item 2), and measure how much data a new shelf, kitchen or robot needs before the planner beats the
   simple rules again.
6. **A help policy that keeps learning.** The outcome table is a set of counts, so it can be updated after every
   episode (a Dirichlet posterior), and the prior refit periodically; in a new place the robot would start from the
   training model and improve with use. Two complications. First, censoring: once the robot asks, it never learns
   whether another try would have worked, so a policy that asks too early stops learning about exactly those starts.
   Occasional exploration fixes this, for example Thompson sampling over the model's uncertainty (Russo et al., 2017),
   or asking the helper to say what was wrong. Second, the target moves: each time a person finishes the task, that is
   a demonstration that can improve the low-level policy (Hoque et al., 2021; H. Liu et al., 2022), which changes the
   outcome table. A robot that learns from help should need to ask less over time, and its help policy has to keep up.
7. **An INSPECT action.** Let the robot pay a small cost to gather information before acting (a closer look, a light
   touch). This is where full POMDP planning should beat QMDP, which undervalues pure information gathering (Rosenthal
   & Veloso, 2011); in our current problem every action either acts or ends the episode, so QMDP loses nothing.
8. **A realistic cost of asking.** Our help cost is a constant. In practice it depends on whether a person is nearby,
   how busy they are and how often the robot has already asked (Rosenthal & Veloso, 2011; Hoque et al., 2022; Banerjee
   et al., 2026). Making it part of the state is a small change to the POMDP.
9. **Richer help than "a person finishes the task".** A person could instead give a hint (which approach to try) or a
   diagnosis, as in work on asking what to request (Nguyen et al., 2021) and on corrective dialogue (Pathak & Krishna,
   2026). This makes the ask action an information-gathering action rather than an episode-ending one.
10. **Learned policies and real robots.** Run the best methods of §7.5 closed-loop rather than on recorded trees, and
   move to a real robot, where outcomes are not repeatable and the counterfactual trees can only be approximated.
11. **Stopping during an attempt.** Spread and probe can be computed at every chunk, not only between attempts. A
   policy that can stop and ask partway through a failing attempt (before it knocks the object off the shelf) would
   save time and avoid damage; this adds a stop action at each chunk, with the attempt boundaries as before.
12. **How much sampling the spread needs.** Measure how predictor quality and reward change with the number of sampled
   chunks N, and whether the probe alone (one forward pass, no extra samples) is enough. This sets the inference cost
   of asking well.
13. **Signals that carry across tasks.** Train the probe on one task (shelf) and test it on another (drawer). If it
   transfers, a new task needs only a few trees to fit the observation model, which links to items 4 and 5.

## References

Ordered by first author. Years are the arXiv year; a venue is given where we are sure of it.

- Agia, C., et al. (2024). *Unpacking Failure Modes of Generative Policies: Runtime Monitoring of Consistency and Progress*. CoRL 2024. arXiv:2410.04640.
- Ahn, M., et al. (2022). *Do As I Can, Not As I Say: Grounding Language in Robotic Affordances*. CoRL 2022. arXiv:2204.01691.
- Andukuri, C., et al. (2024). *STaR-GATE: Teaching Language Models to Ask Clarifying Questions*. arXiv:2403.19154.
- Angelopoulos, A. N. and Bates, S. (2021). *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. arXiv:2107.07511.
- Banerjee, R., et al. (2026). *A Human-in-the-Loop Confidence-Aware Failure Recovery Framework for Modular Robot Policies*. HRI 2026. arXiv:2602.10289.
- Black, K., et al. (2024). *π0: A Vision-Language-Action Flow Model for General Robot Control*. arXiv:2410.24164.
- Chen, M., et al. (2018). *Trust-Aware Decision Making for Human-Robot Collaboration: Model Learning and Planning*. arXiv:1801.04099.
- Chung, J. J., Milliken, L., Hollinger, G. A. and Tumer, K. (2017). *When to Ask for Help: Introspection in Multi-Robot Teams*. workshop paper. https://jenjenchung.github.io/anthropomorphic/Papers/Chung2017ask.pdf
- Dempster, A. P., Laird, N. M. and Rubin, D. B. (1977). *Maximum Likelihood from Incomplete Data via the EM Algorithm*. Journal of the Royal Statistical Society B 39.
- Du, Y., et al. (2023). *Vision-Language Models as Success Detectors*. arXiv:2303.07280.
- Duan, J., et al. (2024). *AHA: A Vision-Language-Model for Detecting and Reasoning Over Failures in Robotic Manipulation*. ICLR 2025. arXiv:2410.00371.
- Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Ernst, D., Geurts, P. and Wehenkel, L. (2005). *Tree-Based Batch Mode Reinforcement Learning*. JMLR 6 (fitted Q-iteration).
- Farid, A., et al. (2022). *Failure Prediction with Statistical Guarantees for Vision-Based Robot Control*. arXiv:2202.05894.
- Geifman, Y. and El-Yaniv, R. (2017). *Selective Classification for Deep Neural Networks*. NeurIPS 2017. arXiv:1705.08500.
- Gu, Q., et al. (2025). *SAFE: Multitask Failure Detection for Vision-Language-Action Models*. arXiv:2506.09937.
- Guo, C., et al. (2017). *On Calibration of Modern Neural Networks*. ICML 2017. arXiv:1706.04599.
- Hong, S., et al. (2026). *Hindsight Unlocks Robot Test-Time Compute*. arXiv:2611.39882.
- Hoque, R., et al. (2021). *ThriftyDAgger: Budget-Aware Novelty and Risk Gating for Interactive Imitation Learning*. ICRA 2022. arXiv:2109.08273.
- Hoque, R., et al. (2022). *Fleet-DAgger: Interactive Robot Fleet Learning with Scalable Human Supervision*. CoRL 2022. arXiv:2206.14349.
- Huang, D., et al. (2026). *VLAConf: Calibrated Task-Success Confidence for Vision-Language-Action Models*. arXiv:2605.29605.
- Javdani, S., et al. (2015). *Shared Autonomy via Hindsight Optimization*. RSS 2015. arXiv:1503.07619.
- Jiang, Y., et al. (2026). *Learning When a Robot Should Ask For Help: Adaptive Intervention Requests in Human-Robot Teaming*. arXiv:2611.31925.
- Kadavath, S., et al. (2022). *Language Models (Mostly) Know What They Know*. arXiv:2207.05221.
- Kaelbling, L. P., Littman, M. L. and Cassandra, A. R. (1998). *Planning and Acting in Partially Observable Stochastic Domains*. Artificial Intelligence 101.
- Kuhn, L., et al. (2022). *CLAM: Selective Clarification for Ambiguous Questions with Generative Language Models*. arXiv:2212.07769.
- Kuhn, L., et al. (2023). *Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation*. ICLR 2023. arXiv:2302.09664.
- Lakshminarayanan, B., et al. (2016). *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*. NeurIPS 2017. arXiv:1612.01474.
- Liang, K., et al. (2024). *Introspective Planning: Aligning Robots' Uncertainty with Inherent Task Ambiguity*. NeurIPS 2024. arXiv:2402.06529.
- Lin, S., et al. (2022). *Teaching Models to Express Their Uncertainty in Words*. arXiv:2205.14334.
- Littman, M. L., Cassandra, A. R. and Kaelbling, L. P. (1995). *Learning Policies for Partially Observable Environments: Scaling Up*. ICML 1995 (introduces QMDP).
- Liu, H., et al. (2022). *Robot Learning on the Job: Human-in-the-Loop Autonomy and Learning During Deployment*. RSS 2023. arXiv:2211.08416.
- Liu, H., et al. (2023). *Model-Based Runtime Monitoring with Interactive Imitation Learning*. ICRA 2024. arXiv:2310.17552.
- Liu, Z., et al. (2023). *REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction*. CoRL 2023. arXiv:2306.15724.
- Ma, Y. J., et al. (2024). *Vision Language Models are In-Context Value Learners*. ICLR 2025. arXiv:2411.04549.
- Madras, D., et al. (2017). *Predict Responsibly: Improving Fairness and Accuracy by Learning to Defer*. NeurIPS 2018. arXiv:1711.06664.
- Mangalindan, D. H., et al. (2024). *When To Seek Help: Trust-Aware Assistance Seeking in Human-Supervised Autonomy*. arXiv:2410.20496.
- Menda, K., et al. (2018). *EnsembleDAgger: A Bayesian Approach to Safe Imitation Learning*. IROS 2019. arXiv:1807.08364.
- Mozannar, H. and Sontag, D. (2020). *Consistent Estimators for Learning to Defer to an Expert*. ICML 2020. arXiv:2006.01862.
- Mullen, J. F. and Manocha, D. (2024). *LBAP: Improved Uncertainty Alignment of LLM Planners using Bayesian Inference*. arXiv:2403.13198.
- Navasardyan, Z., et al. (2026). *FailBench: How Reliable are VLMs at Judging Robot Task Success?*. arXiv:2609.03611.
- Nguyen, K. and Daumé, H. (2019). *Help, Anna! Visual Navigation with Natural Multimodal Assistance via Retrospective Curiosity-Encouraging Imitation Learning*. EMNLP 2019. arXiv:1909.01871.
- Nguyen, K., et al. (2018). *Vision-based Navigation with Language-based Assistance via Imitation Learning with Indirect Intervention*. CVPR 2019. arXiv:1812.04155.
- Nguyen, K., et al. (2021). *A Framework for Learning to Request Rich and Contextually Useful Information from Humans*. arXiv:2110.08258.
- Oquab, M., et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision*. arXiv:2304.07193.
- Pacaud, P., et al. (2025). *Guardian: Detecting Robotic Manipulation Failures with Vision-Language Models*. arXiv:2512.01946.
- Pathak, E. and Krishna, L. (2026). *When Should a Failing Robot Ask? Initiating Corrective Human-Robot Dialogue from Audited Sensor Evidence*. arXiv:2609.21942.
- Physical Intelligence, et al. (2025). *π0.5: a Vision-Language-Action Model with Open-World Generalization*. arXiv:2504.16054.
- Platt, J. (1999). *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods*. Advances in Large Margin Classifiers (Platt scaling).
- Quach, V., et al. (2023). *Conformal Language Modeling*. ICLR 2024. arXiv:2306.10193.
- Ramrakhya, R., et al. (2025). *Grounding Multimodal LLMs to Embodied Agents that Ask for Help with Reinforcement Learning*. arXiv:2504.00907.
- Ren, A. Z., et al. (2023). *Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners*. CoRL 2023. arXiv:2307.01928.
- Rosenthal, S. and Veloso, M. (2011). *Modeling Humans as Observation Providers using POMDPs*. RO-MAN 2011. http://www.rosenthalphd.com/papers/Rosenthal_ROMAN11.pdf
- Römer, R., et al. (2025). *Failure Prediction at Runtime for Generative Robot Policies*. NeurIPS 2025. arXiv:2510.09459.
- Russo, D., et al. (2017). *A Tutorial on Thompson Sampling*. arXiv:1707.02038.
- Shangguan, Z., et al. (2026). *Introspective Features for Failure Prediction in Vision-Language-Action Models*. arXiv:2612.06308.
- Singh, S., et al. (2026). *SeeQ: Training Generalist Value Functions for Long-Horizon Robotic Manipulation*. arXiv:2609.22085.
- Trinh, T., et al. (2026). *HiL-Bench (Human-in-Loop Benchmark): Do Agents Know When to Ask for Help?*. arXiv:2604.09408.
- Wang, J., et al. (2025). *CoFineLLM: Conformal Finetuning of LLMs for Language-Instructed Robot Planning*. arXiv:2511.06575.
- Wen, B., et al. (2024). *Know Your Limits: A Survey of Abstention in Large Language Models*. arXiv:2407.18418.
- Xu, C., et al. (2025). *Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure Detection for Imitation Learning Policies*. RSS 2025. arXiv:2503.08558.
- Zhang, J. and Cho, K. (2016). *Query-Efficient Imitation Learning for End-to-End Autonomous Driving*. AAAI 2017. arXiv:1605.06450.
- Zhang, M. J. Q. and Choi, E. (2023). *Clarify When Necessary: Resolving Ambiguity Through Interaction with LMs*. arXiv:2311.09469.
- Zollo, T. P. and Zemel, R. (2025). *Confidence Calibration in Vision-Language-Action Models*. arXiv:2507.17383.

## Appendix A: Scope of the experiments

What we ran, how big each experiment is, what it is used for, and what we deliberately left out. The claims C1–C4 are
defined in `SCOPE.md`.

**The decision problem (fixed for every experiment).** Up to 3 attempts; actions attempt, adjust, ask; reward +10 for
an unaided success, −c_help for asking, −c_fail per failed attempt, −5 extra for knocking the object off the shelf.
Defaults c_help = 3, c_fail = 0.5; every result is also computed on the 15-setting grid c_help ∈ {1, 2, 3, 5, 8} ×
c_fail ∈ {0.5, 1, 2}.

| Experiment | Low-level policy | Data | Size | What it supports | Status |
|---|---|---|---|---|---|
| **Main result** | Scripted expert | Shelf counterfactual trees (Nov 14) | 1,265 trees; split 60/15/25 by start; 488 test trees (149 easy, 99 recoverable, 240 infeasible) | C1, C2, C3; §6.1–6.6 | Done; re-run from scratch Nov 28, identical |
| Ablations A1–A5, A7 | Scripted expert | Same test trees | 488 | Where the gain comes from; §6.2, §6.5 | Done |
| Other data splits | Scripted expert | Same trees, 4 more split seeds | 473–500 test trees each | C2 is not one split's accident; §6.7 | Done |
| Fresh starts | Scripted expert | New shelf trees (Nov 29), seeds disjoint from the original data | 880 trees (20 starts × 11 objects × 4 fault conditions), 8,994 attempts | Untouched confirmation of C2 and A7; §6.7 | Done; on Drive |
| Difficulty breakdown | Scripted expert | Test + fresh trees | 488 + 880 | The gain is on recoverable starts; §6.8 | Done |
| Plain-numbers views | Scripted expert | Test + fresh trees | 488 + 880 | Share of possible gain, start-by-start counts; §6.9 | Done |
| Determinism check | Scripted expert | 220 fresh starts re-collected | 2,278 attempts | Scoring on trees equals live execution in our simulator | Done; all identical |
| Drawer | Scripted planner | Logged drawer runs (one path per episode) | 67 test episodes | Second task; cannot separate methods; §7.1 | Done |
| π0.5 drawer | π0.5, LoRA, 5,000 steps | Drawer help runs | 29 test episodes | C4: pipeline runs on a learned policy; §7.2 | Done |
| π0.5 shelf | π0.5, LoRA, 7,000 steps | Shelf trees from the learned policy | 21 test starts (17 infeasible) | C4; too weak to rank methods; §7.3 | Done |

**Methods compared (13 plus oracles).** B1 never ask, B2 always ask, B3 ask after k failures, B4 random at matched help
rate; B5 predict once, B6 threshold on V0 (main baseline), B6′ threshold on V1, B7 myopic expected utility; B9 fitted
Q-iteration; Ours (belief POMDP, exact value iteration); B8 QMDP; A7 (Ours with the previous outcome); oracles O1
(knows the difficulty) and O2 (knows every outcome).

**Protocol.** Everything learned is fit on train; thresholds, k and calibration are tuned on calibration separately for
each cost setting; test (and the fresh starts) are used only for scoring. 95% bootstrap CIs with 10,000 resamples,
paired by start.

**Deliberately out of scope** (see `SCOPE.md` §5): more π0.5 training or data collection; a CNN/RNN help policy trained
with RL (B9 covers the RL comparison); the INSPECT action; new tasks or objects (the kitchen asset set has no cups);
real-robot deployment; closed-loop runs beyond the determinism check; V1 on the drawer (no image features for the drawer
frames).

**Known gaps a reader may ask about.** The main result uses a scripted expert, not a learned policy. Difficulty is
defined by outcomes within three attempts. Held-out generalization is two objects (orange, metal spoon). A7 was designed
after inspecting a test episode and is reported as a confirmed ablation, not as the main method.

## Appendix B: Reproducing the numbers

```bash
source env.sh
$PY scripts/help_eval.py --trees data/shelf_pnp/20261114_tree --family expert --out reports/help_eval/expert
$PY scripts/example_episode.py --trees data/shelf_pnp/20261114_tree --out reports/help_eval/expert \
    --key expert/nominal/orange/29008 --key expert/nominal/drumstick/22006
for s in 1 2 3 4; do
    $PY scripts/help_eval.py --trees data/shelf_pnp/20261114_tree --family expert --seed $s \
        --out reports/help_eval/expert_split$s
done
$PY scripts/split_summary.py --out reports/help_eval/expert_splits.md
$PY scripts/robustness_figure.py --out reports/help_eval/robustness.png      # after fresh_eval below
$PY scripts/difficulty_breakdown.py --trees data/shelf_pnp/20261114_tree \
    --fresh data/shelf_pnp/20261129_fresh_tree --out reports/help_eval/difficulty_breakdown.md
for m in nominal pose_error place_error weak_grip; do       # fresh trees, about 40 minutes in all
    $PY scripts/collect_shelf_pnp.py --tree --no-render --seed0 20500 --episodes 20 --workers 8 --mode $m \
        --out data/shelf_pnp/20261129_fresh_tree/$m
done
$PY scripts/fresh_eval.py --trees data/shelf_pnp/20261114_tree --fresh data/shelf_pnp/20261129_fresh_tree \
    --out reports/help_eval/expert_fresh
$PY scripts/difficulty_figures.py --trees data/shelf_pnp/20261114_tree --out reports/help_eval/expert
$PY scripts/plain_numbers.py --trees data/shelf_pnp/20261114_tree \
    --fresh data/shelf_pnp/20261129_fresh_tree --out reports/help_eval/plain_numbers.md
# determinism check (see the script's docstring for the re-collection loop)
$PY scripts/compare_trees.py --a /tmp/repeat_tree --b data/shelf_pnp/20261129_fresh_tree
# vision only (§6.0): the fresh trees re-collected with frames, and the objects too big to grasp
# (data/shelf_pnp/20261205_big_tree/after.sh collects both and runs scripts/embed_trees.py on them)
$PY scripts/fresh_eval.py --trees data/shelf_pnp/20261114_tree --fresh data/shelf_pnp/20261129_fresh_tree_frames \
    --no-scaled --out reports/help_eval/expert_fresh_frames
$PY scripts/fresh_eval.py --trees data/shelf_pnp/20261114_tree --fresh data/shelf_pnp/20261205_big_tree \
    --out reports/help_eval/expert_big
# pi0.5 (§7.5): trees from scripts/cluster/help_rollouts.sbatch, then
$PY scripts/embed_trees.py --trees data/shelf_pnp/pi05_trees/full1 --family pi05
$PY scripts/help_eval.py --trees data/shelf_pnp/pi05_trees/full1 --family pi05 --out reports/help_eval/pi05_full1
# 16 steps per chunk (§7.6): first-attempt sweep, then trees on Iris (scripts/cluster/help_rollouts.sbatch)
#   KIND=episodes EXEC=16 MAXATT=1 SAMPLES=0 SHARDS=3 RUN=sweep_e16 sbatch help_rollouts.sbatch
#   KIND=trees EXEC=16 SHARDS=15 OBJECTS="..." RUN=full1_e16 sbatch help_rollouts.sbatch   (6 jobs, objects split)
$PY scripts/embed_trees.py --trees data/shelf_pnp/pi05_trees/full1_e16 --family pi05
$PY scripts/help_eval.py --trees data/shelf_pnp/pi05_trees/full1_e16 --family pi05 --out reports/help_eval/pi05_e16
```

Data and checkpoints: the team Drive folder (see the team handoff doc). The trees are in its `data/` folder:
`shelf_pnp_droid_20261114_tree` (local `data/shelf_pnp/20261114_tree`) and `shelf_pnp_droid_20261129_fresh_tree`
(local `data/shelf_pnp/20261129_fresh_tree`). The evaluation needs only numpy, scipy and
matplotlib, plus the trees.
