# Task list

Updated 2026-12-05. This is the Markdown copy of Darin's claude.ai task list, and from now on it is the live list.
To claim a task, put your name after `owner:` and commit. When it's done, change `[ ]` to `[x]` and add a line saying
what you did. 7 of 27 tasks are done; everything left is writing, the code check, and submitting by Dec 8.

Background for every task is in [`TEAM_GUIDE.md`](../TEAM_GUIDE.md). The report draft is
[`reports/final/report.md`](../reports/final/report.md).

## Access (Darin)

- [ ] **Share the write-ups with the team** (due Nov 29, **blocking**, owner: _____)
  - The claude.ai pages can't be opened by teammates, so their content is now in the repo: TEAM_GUIDE.md (the handoff doc), docs/EXPLAINER.md (the explainer) and this file (the task list). Send teammates the GitHub link.
  - *Done when:* Every teammate has the repo link.
- [ ] **Give teammates write access to the GitHub repo** (due Nov 29, **blocking**, owner: _____)
  - The repo is public, so anyone can read it. To edit the report and this task list, teammates need write access: GitHub → Settings → Collaborators → Add people.
  - *Done when:* Every teammate can open the report draft on GitHub.
- [ ] **Confirm teammates can download the Drive data** (owner: _____)
  - The Drive folder is set to anyone-with-the-link can view: pi0.5 checkpoints (17.8 GB) and data (5.8 GB). Only needed by someone rerunning pi0.5 or the simulator.

## Check the results

- [x] **Re-run the main evaluation and check it reproduces**
  - scripts/help_eval.py --family expert, compared with reports/help_eval/expert/summary.md.
  - *Done Nov 28: matched exactly.*
- [ ] **Read the scoring code (a person, not an AI)** (due Nov 29, **blocking**, owner: _____)
  - helpsim/help/trees.py: rollout and best_value. helpsim/help/policies.py: never_ask, always_ask, ask_after, v_threshold (B6) and BeliefPlanner (Ours). Every number so far comes from code written with an AI assistant, so this is the most important check left.
  - *Done when:* You can explain how one episode is scored, and any bug found is fixed and the evaluation re-run.
- [ ] **Recompute never-ask and always-ask by hand on 5 test trees** (due Nov 29, owner: _____)
  - Pick 5 trees from data/shelf_pnp/20261114_tree, follow each rule through trees.jsonl with the default costs (+10, -3, -0.5), and compare with the code's per-start rewards.
  - *Done when:* Your 5 numbers match the code's.
- [ ] **Review the A7 change** (due Nov 30, owner: _____)
  - Commit 72b08d5: ObservationModel(prev=...) and how the previous outcome is passed through BeliefPlanner (helpsim/help/policies.py), plus the A7 block in scripts/help_eval.py.
  - *Done when:* Someone besides the author has read it and agrees nothing in it learns from test data.
- [x] **Check the results on other data splits and on fresh starts**
  - Four more train/cal/test splits (reports/help_eval/expert_splits.md) and 880 new starts scored with nothing tuned on them (reports/help_eval/expert_fresh).
  - *Done Nov 29: both claims and A7 hold (report section 6.7).*
- [x] **Upload the fresh trees to Drive** (due Nov 30)
  - Done 2026-11-29: all 932 files are in the team folder as data/shelf_pnp_droid_20261129_fresh_tree, next to shelf_pnp_droid_20261114_tree, and rclone check found no differences. Download it to data/shelf_pnp/20261129_fresh_tree to rerun scripts/fresh_eval.py.
  - *Done Nov 29: all 932 files on Drive, checksums match.*

## Write the report

- [x] **Make the four report figures**
  - Success vs. help rate, the Ours - B6 heatmap, the example episode, and the predictors' reliability diagram, all in reports/help_eval/expert/.
  - *Done Nov 28.*
- [x] **Write report draft 1**
  - reports/final/report.md: problem, data, methods, results, ablations, A7, other experiments, limitations. Sections marked TODO still need people.
  - *Done Nov 28.*
- [ ] **Find the report format and page limit** (due Nov 30, **blocking**, owner: _____)
  - Check the CS 238 course page or Ed. The template and cutting depend on it.
  - *Done when:* The format, page limit and submission place are posted here or in the team chat.
- [ ] **Check the course AI policy and write a disclosure** (due Dec 2, **blocking**, owner: _____)
  - The code, analysis and draft text were written with an AI assistant (Claude). Check what CS 238 allows and requires, and add a short statement to the report of how AI tools were used.
  - *Done when:* The policy is checked and the report has a disclosure that meets it.
- [ ] **Move the draft into the required template** (due Dec 1, owner: _____)
  - Start from reports/final/report.md and the PNGs in reports/help_eval/expert/. Overleaf if the course wants LaTeX.
  - *Done when:* The draft builds in the required format with all figures.
- [ ] **Agree the headline: a modest gain from the difficulty guess, not from planning** (due Dec 1, owner: _____)
  - Learned methods clearly beat the simple rules. The gain of Ours over B6 is modest (report 6.9), and QMDP does as well as full planning (6.2). So the abstract and intro should claim 'a learned guess about difficulty, updated after each try, beats thresholding a success predictor', not 'POMDP planning helps'. See the explainer's 'Is this enough?' section.
  - *Done when:* The team agrees, and the abstract and intro say it that way.
- [ ] **Write the introduction (section 1)** (due Dec 2, owner: _____)
  - Two paragraphs of motivation. The contributions list is already in the draft.
- [ ] **Write related work with real citations (section 2)** (due Dec 2, owner: _____)
  - Report section 2 now has an outline and the References section has a verified reference list; docs/READING_GUIDE.md summarizes each paper and says how it relates to our project. What's left: turn the outline into prose (about 3 paragraphs) and cut the list to what the page limit allows.
- [ ] **Agree how to present A7** (due Dec 2, owner: _____)
  - A7 was designed after looking at a test episode, then held up on 880 fresh starts (report section 6.7), though its lead over Ours varies across data splits. Decide: main text as a confirmed ablation, or the appendix.
  - *Done when:* The team has decided and the draft matches.
- [x] **Write the cost-robustness paragraph (section 6.6)** (due Dec 3)
  - From the second table in reports/help_eval/expert/summary.md. The draft lists the points to make.
  - *Drafted Nov 29 by Claude, with Figure 5. Give it a read..*
- [ ] **Write the takeaway caption for Figure 1** (due Dec 3, owner: _____)
  - Success rate vs. help rate as the help cost changes.
- [ ] **Write the conclusion and future work (section 9)** (due Dec 4, owner: _____)
  - Two short paragraphs. Future work ideas are listed in the draft.
- [ ] **Add authors and who did what** (due Dec 4, owner: _____)
- [ ] **Cut to the page limit and check every number** (due Dec 4, owner: _____)
  - Every number in the report must match the files in reports/help_eval/: the summary.md files, expert_splits.md, difficulty_breakdown.md and plain_numbers.md.
  - *Done when:* The report fits the limit and a second person has checked the numbers.
- [ ] **Read the new analysis sections (6.6–6.9)** (due Dec 1, owner: _____)
  - Added Nov 29: cost robustness and Figure 5, the split and fresh-start checks, and the breakdown by difficulty (the gain is all on recoverable starts). C3 was restated as 'offline RL does not beat Ours'. Added Nov 30: section 6.9, the gain in plain terms. Ours and B6 tie on about 70% of starts; where one finishes the task and the other doesn't, Ours wins 31 vs 17 (fresh: 40 vs 20). B6 gets about a fifth of the possible gain, Ours a third to two fifths.
  - *Done when:* A teammate agrees with the wording or has fixed it.

## Optional

- [x] **Check that live runs match the recorded trees** (due Dec 6, optional)
  - On Nov 29 we scored every method on 880 fresh starts, but from recorded simulator trees. What's left: replay a few policies live on some of those starts and confirm the outcomes match, to rule out simulator nondeterminism. Needs simulator access (the private xemb-vla repo).
  - *Done Nov 29: 220 re-collected trees matched in all 2,278 outcomes (reports/help_eval/determinism.md).*
- [ ] **Run A7 on the drawer and pi0.5 data** (due Dec 6, optional, owner: _____)
  - For completeness. Unlikely to change the story, since those sets can't rank the methods.

## Submit

- [ ] **Final read-through and submit** (due Dec 8, **blocking**, owner: _____)
  - *Done when:* The report is submitted.
