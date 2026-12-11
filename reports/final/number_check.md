# Number check: reports/final/paper/main.tex

Checked on 2026-12-07 against `reports/help_eval/*/summary.md` and `results.json`, `reports/help_eval/difficulty_breakdown.md`,
`reports/help_eval/determinism.md`, `reports/final/report.md`, and counts recomputed from the trees in `data/shelf_pnp/`
(scripts in the session scratchpad, numpy/json only). Paths below are relative to `reports/help_eval/` unless they
start with `reports/` or `data/`. "Derived" means computed from results.json values, as explained in the row.

## Mismatches and unsourced numbers

1. **Table III (line 341), Ours (object features), Orange 3x: 3.00.** Source gives 2.99. One of the 115 orange starts is
   pushed off the shelf after two failed attempts, so the planner makes 344 failed attempts over 115 starts = 2.991. Evidence:
   `expert_big/results.json` costs["3,0.5"]: Ours fails 2.99710 (= 1034/345), off_shelf 0.00290 (= 1/345), Ours − B1 on
   orange@3 = −0.0391 (= −4.5/115), on tomato@2 and wooden_ball@3 = 0.
2. **Line 326, "the privileged planner fails three times on every start".** True for 344 of 345 starts. The other start
   ends after two failures with the object off the shelf (same evidence as item 1).
3. **Line 235, "asking on 63% of starts, half of which are infeasible".** The wording is ambiguous. Infeasible starts
   are 240 of 488 test starts (49%). But Ours-vision asks on 306 starts (help 0.627), and all 240 infeasible starts end in
   an ask, so 78% of the starts it asks on are infeasible, not half. If the sentence means the asked-on starts, it is
   wrong.
4. **Line 191, "1,033 expert demonstrations": UNSOURCED.** The only source is `reports/final/report.md:178`, which states the
   number but does not derive it. Applying the filter in `scripts/to_lerobot.py` (training objects, success, render_every
   = 1, reproduced ≠ False) to every `episodes.jsonl` under `data/shelf_pnp/pi05_demos/` gives 1,087 demos (all
   files present, no duplicate seeds). The 54-demo difference is not explained.

Rounding notes (not counted as mismatches). Two forest-plot error-bar lengths were computed from the rounded CI ends. From
the unrounded results.json values:
- Split 0 (line 307): upper − center = 0.3145, which rounds to 0.31; the paper has 0.32 (0.73 − 0.41).
- Too big to grasp (line 309): upper − center = 0.0420, which rounds to 0.04; the paper has 0.05 (0.19 − 0.14).

Both differences are under 0.01 and cannot be seen in the figure.

Not independently verifiable (no raw data in the repo; matches report.md): the sweep percentages 3/6/13/23/26% (line 194,
report.md:726) and the latch figure of 34 of 270 (line 403, report.md:718).

## Full table

| paper location (line) | number as written | source file:line | source value | status |
|---|---|---|---|---|
| Abstract (44) | 488 held-out starts | expert/summary.md:3 | test 488 | OK |
| Abstract (44-45) | +0.41 [0.11, 0.73] | expert/summary.md:84 (A9 − B6') | +0.41 [+0.11, +0.73] | OK |
| Abstract (45) | +0.47 [0.22, 0.72] | expert_fresh_frames/summary.md:30 | +0.47 [+0.22, +0.72] | OK |
| Abstract (45) | 880 starts | expert_fresh_frames/summary.md:3 | 880 fresh trees | OK |
| V (180) | 220 trees re-collected | determinism.md:1-3 | 220 trees | OK |
| V (180) | 2,278 attempt outcomes | determinism.md:3 | 2278/2278 identical | OK |
| V (181) | 1,265 trees | expert/summary.md:3; data/shelf_pnp/20261114_tree | 636+141+488 = 1265; 1265 unique trees | OK |
| V (182) | split 60/15/25 | expert/summary.md:3 | training-object trees 636/141/258 of 1035 (61/14/25%) | OK |
| V (182-183) | 488 test trees (149 / 99 / 240) | expert/summary.md:3 | 488; easy 149, recoverable 99, infeasible 240 | OK |
| V (185) | 473–500 test trees | expert_split1..4/summary.md:3 | 473, 473, 479, 500 | OK |
| V (185) | 880 fresh trees | expert_fresh_frames/summary.md:3; data/shelf_pnp/20261129_fresh_tree | 880 | OK |
| V (186) | 20 new starts per object and fault condition | data/shelf_pnp/20261129_fresh_tree | 80 per object × 11 objects = 20 × 4 conditions | OK |
| V (188) | 14.9 cm (orange 3×) | reports/final/report.md:162 | 14.9 cm | OK |
| V (189) | 115 starts each | expert_big/summary.md:3; data/shelf_pnp/20261205_big_tree | 115 per object, 345 in all | OK |
| V (191) | 1,033 demonstrations | reports/final/report.md:178 | 1,033 (not derived); to_lerobot.py filter on local demos gives 1,087 | UNSOURCED |
| V (191-192) | 8,000 steps, batch 128, four H100, EMA 0.99 | reports/final/report.md:178-179 | same | OK |
| V (192) | 420 trees, 30 starts × 14 objects | data/shelf_pnp/pi05_trees/full1_e16 | 420 trees, 14 objects × 30 | OK |
| V (194) | sweep 2/4/8/16/32 steps: 3, 6, 13, 23, 26% | reports/final/report.md:726 | 6/189 = 3.2%, 17/270 = 6.3%, 36/270 = 13.3%, 63/270 = 23.3%, 57/220 = 25.9% | OK (report.md only) |
| V (195) | 420 earlier trees with 8 steps | data/shelf_pnp/pi05_trees/full1 | 420 trees | OK |
| VI-A (232) | 1.17 vs 0.76 | expert/summary.md:17, 23 | 1.17; 0.76 | OK |
| VI-A (233) | +0.41 [0.11, 0.73] | expert/summary.md:84 | +0.41 [+0.11, +0.73] | OK |
| VI-A (233) | never ask +0.57 [0.20, 0.94] | expert/summary.md:84 (A9 − never ask) | +0.57 [+0.20, +0.94] | OK |
| VI-A (234) | ask after two failures +0.58 [0.26, 0.90] | expert/summary.md:84 (A9 − ask after k), :7 k_B3 = 2 | +0.58 [+0.26, +0.90] | OK |
| VI-A (234) | object features cost 0.20 [−0.45, 0.06] | expert/summary.md:84 (A9 − Ours) | −0.20 [−0.45, +0.06] | OK |
| VI-A (235) | success 0.37 vs 0.36 | expert/summary.md:17, 24 | 0.37; 0.36 | OK |
| VI-A (235) | asks on 63% | expert/results.json A9 help | 0.627 (306/488) | OK |
| VI-A (235) | "half of which are infeasible" | expert/summary.md:3; results.json | 240/488 = 49% of starts; 240/306 = 78% of asked-on starts | MISMATCH (ambiguous) |
| Table I caption (239) | 488 test starts | expert/summary.md:3 | 488 | OK |
| Table I (247) | O2 3.49 | expert/summary.md:11 | 3.49 | OK |
| Table I (248) | O1 2.43 [1.85, 3.00], 0.43, 0.57 | expert/summary.md:12 | 2.43 [1.85, 3.00], 0.43, 0.57 | OK |
| Table I (249) | Ours-vision 1.17 [0.58, 1.78], 0.37, 0.63 | expert/summary.md:17 | 1.17 [0.58, 1.78], 0.37, 0.63 | OK |
| Table I (250) | B6' 0.76 [0.20, 1.32], 0.31, 0.69 | expert/summary.md:23 | 0.76 [0.20, 1.32], 0.31, 0.69 | OK |
| Table I (251) | B1 0.60 [−0.02, 1.22], 0.36, 0.64 | expert/summary.md:24 | 0.60 [−0.02, 1.22], 0.36, 0.64 | OK |
| Table I (252) | B3 0.59 [0.01, 1.18], 0.33, 0.67 | expert/summary.md:27 | 0.59 [0.01, 1.18], 0.33, 0.67 | OK |
| Table I (253) | B2 −3.00, 0.00, 1.00 | expert/summary.md:32 | −3.00, 0.00, 1.00 | OK |
| Table I (256) | Ours 1.37 [0.79, 1.97], 0.37, 0.63 | expert/summary.md:16 | 1.37 [0.79, 1.97], 0.37, 0.63 | OK |
| Table I (257) | B6 1.00 [0.42, 1.59], 0.35, 0.65 | expert/summary.md:20 | 1.00 [0.42, 1.59], 0.35, 0.65 | OK |
| VI-A (263) | c_fail = 0.5: +0.31 to +0.72, every CI above zero | expert/summary.md:78, 81, 84, 87, 90 | +0.31, +0.35, +0.41, +0.51, +0.72; all lower bounds > 0 | OK |
| VI-A (264) | c_fail = 1: tie | expert/summary.md:79, 82, 85, 88, 91 | −0.08 to +0.33, every CI includes 0 | OK |
| VI-A (264) | c_fail = 2: B6' ahead by 0.15–0.38, significant once | expert/summary.md:80, 83, 86, 89, 92 | −0.38, −0.15, −0.22, −0.26, −0.31; significant only at c_help = 1 [−0.65, −0.11] | OK |
| VI-A (265) | V1 AUROC 0.85 | expert/summary.md:101 | 0.850 | OK |
| VI-B (271-272) | leads on all five splits at default, significantly on three | expert*/summary.md:84 (vision grid, 3/0.5) | +0.41*, +0.49*, +0.03, +0.44*, +0.31 (* CI > 0) | OK |
| VI-B (272) | 75 settings: ahead 22, behind 6, all at c_fail = 2 | expert, expert_split1..4 summary.md:78-92 (counted) | ahead 5+9+3+5+0 = 22; behind 1+0+0+0+5 = 6, all at c_fail = 2 | OK |
| VI-B (273) | fresh +0.47 [0.22, 0.72] | expert_fresh_frames/summary.md:80 | +0.47 [+0.22, +0.72] | OK |
| VI-B (273) | fresh: leads at all 15, significant at 9, never behind | expert_fresh_frames/summary.md:74-88 (counted) | 15/15 positive; 9 with CI > 0; none with CI < 0 | OK |
| VI-B (274) | metal spoon −0.82 [−0.89, −0.74] | expert_fresh_frames/summary.md:31 | −0.82 [−0.89, −0.74] | OK |
| Table II (286) | Split 0: 488, 1.17/0.76, +0.41 [+0.11, +0.73], 5/1 | expert/summary.md:3, 84, 78-92 | 488; 1.17/0.76; +0.41 [+0.11, +0.73]; 5/1 | OK |
| Table II (287) | Split 1: 473, 1.25/0.75, +0.49 [+0.09, +0.89], 9/0 | expert_split1/summary.md:3, 15, 23, 84 | 473; 1.25/0.75; +0.49 [+0.09, +0.89]; 9/0 | OK |
| Table II (288) | Split 2: 473, 0.97/0.94, +0.03 [−0.31, +0.37], 3/0 | expert_split2/summary.md:3, 18, 19, 84 | 473; 0.97/0.94; +0.03 [−0.31, +0.37]; 3/0 | OK |
| Table II (289) | Split 3: 479, 0.98/0.54, +0.44 [+0.09, +0.79], 5/0 | expert_split3/summary.md:3, 14, 21, 84 | 479; 0.98/0.54; +0.44 [+0.09, +0.79]; 5/0 | OK |
| Table II (290) | Split 4: 500, 0.85/0.54, +0.31 [−0.03, +0.66], 0/5 | expert_split4/summary.md:3, 14, 21, 84 | 500; 0.85/0.54; +0.31 [−0.03, +0.66]; 0/5 | OK |
| Table II (291) | Fresh: 880, 1.00/0.53, +0.47 [+0.22, +0.72], 9/0 | expert_fresh_frames/summary.md:3, 15, 20, 74-88 | 880; 1.00/0.53; +0.47 [+0.22, +0.72]; 9/0 | OK |
| Fig. 2 (307) | Split 0 (0.41, +0.32, −0.30) | expert/results.json vision_only A9 − B6' | 0.4119, +0.3145, −0.2982 | OK (rounding: +0.31 from unrounded values) |
| Fig. 2 (307) | Split 1 (0.49, +0.40, −0.40) | expert_split1/results.json | 0.4905, +0.4006, −0.3964 | OK |
| Fig. 2 (307) | Split 2 (0.03, +0.34, −0.34) | expert_split2/results.json | 0.0296, +0.3414, −0.3415 | OK |
| Fig. 2 (308) | Split 3 (0.44, +0.35, −0.35) | expert_split3/results.json | 0.4374, +0.3549, −0.3486 | OK |
| Fig. 2 (308) | Split 4 (0.31, +0.35, −0.34) | expert_split4/results.json | 0.3120, +0.3520, −0.3440 | OK |
| Fig. 2 (308) | Fresh (0.47, +0.25, −0.25) | expert_fresh_frames/results.json | 0.4699, +0.2546, −0.2455 | OK |
| Fig. 2 (309) | Too big (0.14, +0.05, −0.04) | expert_big/results.json | 0.1449, +0.0420, −0.0435 | OK (rounding: +0.04 from unrounded values) |
| Fig. 2 (312) | pi0.5 (−0.06, +0.33, −0.31) | pi05_e16/results.json vision_only A9 − B6' | −0.0631, +0.3333, −0.3064 | OK |
| VI-C (322) | first attempt costs 0.5 | default c_fail | 0.5 | OK |
| VI-C (323) | asks after exactly one failure on all 115 tripled-orange starts | expert_big/results.json (derived: A9 − B1 on orange@3 = +1.000, B1 = −4.5, A9 off_shelf 0) | A9 orange reward −3.500 → exactly 1.00 failed attempt on every start | OK |
| VI-C (324) | 1.56 vs 1.85 failed attempts | expert_big/summary.md:14, 16 | 1.56; 1.85 | OK |
| VI-C (324) | +0.14 [0.10, 0.19] | expert_big/summary.md:30 | +0.14 [+0.10, +0.19] | OK |
| VI-C (326) | privileged planner fails three times on every start | expert_big/results.json Ours fails, off_shelf | 2.997 failed attempts per start (344 starts with 3, one orange start with 2 then off the shelf) | MISMATCH (344 of 345) |
| Table III caption (330) | 115 starts each, best reward −3 | expert_big/summary.md:3, 13 | 115; O2 −3.00 | OK |
| Table III (338) | Ours-vision −3.78; 1.00 / 2.22 / 1.47 | expert_big/summary.md:14; derived from results.json A9 − B1 per group | −3.78; 1.000 / 2.217 / 1.470 | OK |
| Table III (339) | B6' −3.93; 1.57 / 2.17 / 1.83 | expert_big/summary.md:16; derived (A9 − B6' per group) | −3.93; 1.565 / 2.165 / 1.826 | OK |
| Table III (340) | B6 −4.42; 2.97 / 2.59 / 2.97 | expert_big/summary.md:18; derived (A9 − B6 per group) | −4.42; 2.965 / 2.591 / 2.974 | OK |
| Table III (341) | Ours −4.51; 3.00 / 3.00 / 3.00 | expert_big/summary.md:23; results.json Ours fails 1034/345, Ours − B1 per group | −4.51; **2.99** / 3.00 / 3.00 | MISMATCH (orange 2.99) |
| Table III (342) | B1 −4.50; 3.00 / 3.00 / 3.00 | expert_big/summary.md:19 | −4.50; fails 3.00, off shelf 0 | OK |
| VI-D (348-349) | object features: +0.37 [0.00, 0.75] | expert/summary.md:20, 44 | +0.37 [+0.00, +0.75] (results.json lower 0.0010) | OK |
| VI-D (349) | positive on all five splits, significant on four | expert*/summary.md B6 row "Ours − method" (expert:20, split1:21, split2:22, split3:24, split4:25) | +0.37*, +0.53*, +0.22 [−0.09, +0.53], +0.50*, +0.52* | OK |
| VI-D (349) | fresh +0.28 [0.05, 0.53] | expert_fresh_frames/summary.md:42 | +0.28 [+0.05, +0.53] | OK |
| VI-D (351) | A1 0.23 | expert/summary.md:29 | 0.23 | OK |
| VI-D (351) | A2 0.19 | expert/summary.md:30 | 0.19 | OK |
| VI-D (351) | Ours 1.37; both priors below never asking | expert/summary.md:16, 24 | 1.37; B1 0.60 > 0.23, 0.19 | OK |
| VI-D (351) | A4 0.56 | expert/summary.md:28 | 0.56 | OK |
| VI-D (352) | QMDP 1.38 | expert/summary.md:14 | 1.38 | OK |
| VI-D (352) | B9 0.93 | expert/summary.md:22 | 0.93 | OK |
| VI-D (353) | infeasible: ask after about one failure | difficulty_breakdown.md:13, 21 | B6 1.03 / 1.16, Ours 0.96 / 1.30 | OK |
| VI-D (354-355) | recoverable success 33% (26%) vs 20% (12%) | difficulty_breakdown.md:12, 20 | Ours 0.33 / 0.26; B6 0.20 / 0.12 | OK |
| VI-E (359-360) | 48 of 330 first attempts succeed | data/shelf_pnp/pi05_trees/full1_e16 (counted) | 48 of 330 normal-size starts | OK |
| VI-E (360) | 89 starts have some successful path | full1_e16 (counted) | 89 | OK |
| VI-E (360-361) | 17 easy, 17 recoverable, 188 infeasible | pi05_e16/summary.md:3 | 17 / 17 / 188 | OK |
| VI-E (361-362) | AUROC 0.70 vs 0.58 | pi05_e16/summary.md:143, 144 | 0.698; 0.584 | OK |
| VI-E (362) | +0.10 [−0.19, +0.40] | pi05_e16/summary.md:94, 111 | +0.10 [−0.19, +0.40] | OK |
| VI-E (362) | leads at 14 of 15 | pi05_e16/summary.md:105-119; results.json 8,0.5 diff 0.0 | 14 positive, one exactly 0.00 | OK |
| VI-E (363) | significant at 7 (every c_fail = 2; c_fail = 1 with c_help ≤ 2) | pi05_e16/summary.md:105-119 | CI > 0 at (1,1), (2,1), (1,2), (2,2), (3,2), (5,2), (8,2) = 7 | OK |
| VI-E (364) | 1.36 vs 1.56 failed attempts | pi05_e16/summary.md:23, 29 | 1.36; 1.56 | OK |
| VI-E (365) | Ours-vision − B6' −0.06 [−0.37, +0.27] | pi05_e16/summary.md:72 | −0.06 [−0.37, +0.27] | OK |
| VI-E (367) | 8 steps: 65 starts with a successful path | data/shelf_pnp/pi05_trees/full1 (counted) | 65 | OK |
| VI-E (367) | 8 test starts recoverable | pi05_full1/summary.md:3 | 8 | OK |
| VI-E (368) | Ours-VLA trails B14 at every cost | pi05_full1/summary.md:105-119 | all 15 negative (−0.22 to −1.16) | OK |
| VI-E (368) | −0.28 [−0.52, −0.01] | pi05_full1/summary.md:94, 111 | −0.28 [−0.52, −0.01] | OK |
| VI-E (369) | B12 always asks at 10% / 20% | pi05_e16/summary.md:39-40; pi05_full1/summary.md:30-31 | eps 0.1 / 0.2, help 1.00 in both | OK |
| Table IV caption (373) | 222 test starts | pi05_e16/summary.md:3 | test 222 | OK |
| Table IV (381) | O1 −1.31 [−1.87, −0.73]; −1.76 | pi05_e16/summary.md:12; pi05_full1/summary.md:12 | same | OK |
| Table IV (382) | B6' −2.27 [−2.75, −1.75]; −2.91 | pi05_e16:16; pi05_full1:22 | same | OK |
| Table IV (383) | Ours-vision −2.34 [−2.90, −1.75]; −3.03 | pi05_e16:18 (A9); pi05_full1:34 | same | OK |
| Table IV (384) | Ours-VLA −2.42 [−2.97, −1.85]; −3.03 | pi05_e16:23; pi05_full1:35 | same | OK |
| Table IV (385) | B10 −2.43 [−2.91, −1.90]; −2.94 | pi05_e16:24; pi05_full1:23 | same | OK |
| Table IV (386) | B14 −2.52 [−3.07, −1.93]; −2.75 | pi05_e16:29; pi05_full1:16 | same | OK |
| Table IV (387) | B13 −2.52 [−3.07, −1.93]; −2.85 | pi05_e16:28; pi05_full1:20 | same | OK |
| Table IV (388) | B1 −2.72 [−3.35, −2.06]; −3.25 | pi05_e16:32; pi05_full1:38 | same | OK |
| Table IV (389) | B2 / B12 −3.00; −3.00 | pi05_e16:38-40; pi05_full1:29-31 | −3.00 | OK |
| VII (401) | 15% first-attempt success | full1_e16 (counted) | 48/330 = 14.5% | OK |
| VII (403) | 34 vs 41 of 270 | 41: data/shelf_pnp/pi05_trees/full1 (counted; nine objects, tape and spoon 0); 34: reports/final/report.md:718 | 41 of 270; 34 of 270 (latch trees not in repo) | OK (34 from report.md only) |
| VII (406) | two real and three scaled held-out objects | V (175-189) | orange, spoon; 3 scaled | OK |
| VIII (415) | +0.41 | expert/summary.md:84 | +0.41 | OK |
| VIII (415) | +0.47 on 880 fresh starts | expert_fresh_frames/summary.md:3, 80 | +0.47; 880 | OK |

Counts: 110 rows; 106 OK (two with rounding notes, two backed only by report.md), 3 MISMATCH, 1 UNSOURCED.
