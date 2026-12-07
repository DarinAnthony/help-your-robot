"""Score the help policies on fresh shelf trees that no analysis has looked at (a confirmation of the expert results).

    source env.sh
    $PY scripts/collect_shelf_pnp.py --tree --no-render --seed0 20500 --episodes 20 --mode <mode> \
        --out data/shelf_pnp/20261129_fresh_tree/<mode>          # for each of the four modes
    $PY scripts/fresh_eval.py --trees data/shelf_pnp/20261114_tree --fresh data/shelf_pnp/20261129_fresh_tree \
        --out reports/help_eval/expert_fresh

Everything is fit and tuned exactly as in ``scripts/help_eval.py`` on the original trees (same folds: train fit, cal
tuning, separately per cost setting); nothing is fit or tuned on the fresh trees, which are only scored. The fresh
starts use seeds 20500 + 1000 k + i, disjoint from the original 20000 + 1000 k + i (i < 40). The image methods (V1,
B6', A5: vision only) are added when both tree sets have embeddings (scripts/embed_trees.py); the frames come from
re-collecting the fresh trees with rendering (data/shelf_pnp/20261129_fresh_tree_frames: same seeds, same outcomes).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpsim.help import policies as P  # noqa: E402
from helpsim.help.trees import DIFFICULTIES, FAMILIES, Costs, assign_folds, best_value, load_trees  # noqa: E402
from help_eval import C_FAIL, C_HELP, DEFAULT, PREV_STRENGTHS, TAUS, group, paired, score, summarize, tune  # noqa: E402

OURS, A7, B6 = "Ours belief POMDP", "A7 Ours + previous outcome", "B6 Vk threshold"
A5, B6I = "A5 Ours, image prior", "B6' V1_k threshold (images)"
A9 = "A9 Ours, tuned image prior (vision only)"     # the vision-only planner (prior tuned on cal, as V1 is)
EMB = "dinov2_vits14.npz"


def methods_for(train, cal, c, V, head, obs, spec, V1=None, head_img=None, head_img9=None):
    k_best, _ = tune(cal, P.ask_after, [1, 2], c)
    tau6, _ = tune(cal, lambda g: P.v_threshold(V, g), TAUS, c)
    make7 = lambda g: P.BeliefPlanner(P.ObservationModel(spec, prev=g).fit(train), head, c)
    s7, _ = tune(cal, make7, PREV_STRENGTHS, c)
    onehot = lambda t: np.eye(3)[DIFFICULTIES.index(t.difficulty)]
    img, tuned_img = {}, {}
    if V1 is not None:
        tau6i, _ = tune(cal, lambda g: P.v_threshold(V1, g), TAUS, c)
        img = {B6I: P.v_threshold(V1, tau6i), A5: P.BeliefPlanner(obs, head_img, c),
               A9: P.BeliefPlanner(obs, head_img9, c)}
        tuned_img = {"tau_B6'": float(tau6i)}
    return img, {
        "B1 never ask": P.never_ask,
        "B2 always ask": P.always_ask,
        f"B3 ask after k={k_best}": P.ask_after(k_best),
        B6: P.v_threshold(V, tau6),
        "B7 myopic EU": P.myopic(V, c),
        "B8 QMDP": P.BeliefPlanner(obs, head, c, mode="qmdp"),
        "B9 fitted Q": P.FittedQ(c).fit(train),
        OURS: P.BeliefPlanner(obs, head, c),
        A7: make7(s7),
        "O1 difficulty oracle": P.BeliefPlanner(obs, onehot, c),
    }, {"tau_B6": float(tau6), "k_B3": k_best, "prev_strength_A7": float(s7), **tuned_img}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trees", type=Path, required=True, help="the original trees (fit and tune)")
    p.add_argument("--fresh", type=Path, required=True, help="the fresh trees (score only)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quick", action="store_true", help="only the default costs")
    p.add_argument("--no-scaled", action="store_true", help="drop the scaled-up objects (orange@3, ...) from the fresh trees")
    a = p.parse_args()
    spec = FAMILIES["expert"]
    old = load_trees(a.trees, "expert")
    assign_folds(old, seed=0)
    train = [t for t in old if t.fold == "train"]
    cal = [t for t in old if t.fold == "cal"]
    fresh = load_trees(a.fresh, "expert")
    if a.no_scaled:
        fresh = [t for t in fresh if "@" not in t.object]
    seen = {(t.object, t.seed) for t in old}
    overlap = sum((t.object, t.seed) in seen for t in fresh)
    if overlap:
        raise SystemExit(f"{overlap} fresh trees share a start with the original trees")
    V = P.ValueModel().fit(train, cal)
    head = P.DifficultyHead().fit(train)
    obs = P.ObservationModel(spec).fit(train)
    V1 = head_img = head_img9 = None
    if (a.trees / EMB).exists() and (a.fresh / EMB).exists():
        emb = P.Embeddings(a.trees / EMB, a.fresh / EMB)
        V1, head_img = P.ImageValueModel(emb).fit(train, cal), P.ImageDifficultyHead(emb).fit(train)
        head_img9 = P.ImageDifficultyHead(emb).fit(train, cal)
        print(f"image methods on (V1 PCA {V1.n_pc}, l2 {V1.l2})", flush=True)
    rng_vis = np.random.default_rng(11)
    rng = np.random.default_rng(0)
    res = {"n_fresh": len(fresh), "groups": {g: sum(group(t) == g for t in fresh) for g in sorted({group(t) for t in fresh})},
           "difficulty": {d: sum(t.difficulty == d for t in fresh) for d in DIFFICULTIES}, "costs": {}}
    grid = [DEFAULT] if a.quick else [(h, f) for h in C_HELP for f in C_FAIL]
    for c_help, c_fail in grid:
        c = Costs(c_help, c_fail)
        img, methods, tuned = methods_for(train, cal, c, V, head, obs, spec, V1, head_img, head_img9)
        o2 = {t.key: best_value(t, c) for t in fresh}
        rows = {n: score(fresh, pol, c) for n, pol in methods.items()}
        summ = {n: summarize(r, o2, rng) for n, r in rows.items()}
        summ["O2 clairvoyant"] = {"reward": float(np.mean(list(o2.values())))}
        # image methods on their own rng, after everything else, so the earlier methods' numbers are unchanged
        rows_img = {n: score(fresh, pol, c) for n, pol in img.items()}
        summ.update({n: summarize(r, o2, rng_vis) for n, r in rows_img.items()})
        res["costs"][f"{c_help},{c_fail}"] = {
            "c_help": c_help, "c_fail": c_fail, "tuned": tuned, "methods": summ,
            "ours_minus": {n: paired(rows[OURS], r, rng) for n, r in rows.items() if n != OURS},
            "a7_minus": {n: paired(rows[A7], rows[n], rng) for n in (B6, OURS, "B8 QMDP")},
            **({"vision_only": {n: paired(rows_img[A9], {**rows, **rows_img}[n], rng_vis)
                                for n in (B6I, "B1 never ask", B6, OURS, A5)}} if img else {})}
        print(f"c_help {c_help} c_fail {c_fail}: Ours {summ[OURS]['reward']:.2f}  A7 {summ[A7]['reward']:.2f}  "
              f"B6 {summ[B6]['reward']:.2f}  B1 {summ['B1 never ask']['reward']:.2f}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    (a.out / "summary.md").write_text(summary_md(res))
    print(f"wrote {a.out}/summary.md")


def ci(d: dict) -> str:
    return f"{d['diff']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


def summary_md(res: dict) -> str:
    c = res["costs"][f"{DEFAULT[0]},{DEFAULT[1]}"]
    L = ["# Help-policy evaluation on fresh expert trees (fit and tuned on the original trees, scored here only)", "",
         f"{res['n_fresh']} fresh trees. Groups: {res['groups']}. Difficulty: {res['difficulty']}.", "",
         f"## Default costs (c_help = {DEFAULT[0]}, c_fail = {DEFAULT[1]})", "", f"Tuned on the original cal split: {c['tuned']}", "",
         "| method | reward (95% CI) | success | help | voluntary ask | fails/ep | regret | Ours − method (95% CI) |",
         "|---|---|---|---|---|---|---|---|"]
    for n, s in sorted(c["methods"].items(), key=lambda kv: -kv[1]["reward"]):
        if n.startswith("O2"):
            L.append(f"| {n} | {s['reward']:.2f} | | | | | 0 | |")
            continue
        d = c["ours_minus"].get(n, {}).get("all")
        L.append(f"| {n} | {s['reward']:.2f} [{s['reward_ci'][0]:.2f}, {s['reward_ci'][1]:.2f}] | {s['success']:.2f} | "
                 f"{s['help']:.2f} | {s['voluntary_ask']:.2f} | {s['fails']:.2f} | {s['regret']:.2f} | {ci(d) if d else '—'} |")
    if "vision_only" in c:
        L += ["", "## Vision only at default costs: A9 (tuned image prior) − other methods, per group", "",
              "| group | n | A9 − B6' | A9 − never ask | A9 − B6 (object features) | A9 − Ours (object features) |",
              "|---|---|---|---|---|---|"]
        v = c["vision_only"]
        for g in ["all"] + sorted(res["groups"]):
            L.append(f"| {g} | {v[B6I][g]['n']} | {ci(v[B6I][g])} | {ci(v['B1 never ask'][g])} | {ci(v[B6][g])} | "
                     f"{ci(v[OURS][g])} |")
    L += ["", "## Per group at default costs: Ours − B6, A7 − B6, A7 − Ours", "",
          "| group | n | Ours − B6 | A7 − B6 | A7 − Ours |", "|---|---|---|---|---|"]
    for g in ["all"] + sorted(res["groups"]):
        o6, a6, ao = c["ours_minus"][B6][g], c["a7_minus"][B6][g], c["a7_minus"][OURS][g]
        L.append(f"| {g} | {o6['n']} | {ci(o6)} | {ci(a6)} | {ci(ao)} |")
    if len(res["costs"]) > 1:
        L += ["", "## Over the cost grid", "", "| c_help | c_fail | Ours | A7 | B6 | Ours − B6 | A7 − B6 | A7 − Ours |",
              "|---|---|---|---|---|---|---|---|"]
        for cc in res["costs"].values():
            m = cc["methods"]
            L.append(f"| {cc['c_help']} | {cc['c_fail']} | {m[OURS]['reward']:.2f} | {m[A7]['reward']:.2f} | {m[B6]['reward']:.2f} | "
                     f"{ci(cc['ours_minus'][B6]['all'])} | {ci(cc['a7_minus'][B6]['all'])} | {ci(cc['a7_minus'][OURS]['all'])} |")
    if len(res["costs"]) > 1 and all("vision_only" in cc for cc in res["costs"].values()):
        L += ["", "## Vision only over the cost grid", "",
              "| c_help | c_fail | A9 | A5 | B6' | A9 − B6' | A9 − never ask | A9 − Ours (object features) |",
              "|---|---|---|---|---|---|---|---|"]
        for cc in res["costs"].values():
            m, v = cc["methods"], cc["vision_only"]
            L.append(f"| {cc['c_help']} | {cc['c_fail']} | {m[A9]['reward']:.2f} | {m[A5]['reward']:.2f} | {m[B6I]['reward']:.2f} | "
                     f"{ci(v[B6I]['all'])} | {ci(v['B1 never ask']['all'])} | {ci(v[OURS]['all'])} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
