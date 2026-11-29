"""Default-cost reward, success rate and failed attempts by hidden difficulty (report section 6.8).

    source env.sh
    $PY scripts/difficulty_breakdown.py --trees data/shelf_pnp/20261114_tree \
        --fresh data/shelf_pnp/20261129_fresh_tree --out reports/help_eval/difficulty_breakdown.md

Models are fit on the original train split and tuned on cal exactly as in scripts/help_eval.py (fold seed 0, A7's
back-off strength 0.5 as tuned there at the default costs), then scored on the original test split and on the fresh
trees.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpsim.help import policies as P  # noqa: E402
from helpsim.help.trees import DIFFICULTIES, FAMILIES, Costs, assign_folds, load_trees, rollout  # noqa: E402
from help_eval import DEFAULT, PREV_STRENGTHS, TAUS, tune  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trees", type=Path, required=True)
    p.add_argument("--fresh", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    spec, c = FAMILIES["expert"], Costs(*DEFAULT)
    old = load_trees(a.trees, "expert")
    assign_folds(old, seed=0)
    train = [t for t in old if t.fold == "train"]
    cal = [t for t in old if t.fold == "cal"]
    sets = {"original test": [t for t in old if t.fold == "test"], "fresh": load_trees(a.fresh, "expert")}
    V = P.ValueModel().fit(train, cal)
    head = P.DifficultyHead().fit(train)
    tau, _ = tune(cal, lambda g: P.v_threshold(V, g), TAUS, c)
    make7 = lambda g: P.BeliefPlanner(P.ObservationModel(spec, prev=g).fit(train), head, c)
    s7, _ = tune(cal, make7, PREV_STRENGTHS, c)
    pols = {"B1 never ask": P.never_ask, "B6 V_k threshold": P.v_threshold(V, tau),
            "Ours": P.BeliefPlanner(P.ObservationModel(spec).fit(train), head, c), "A7": make7(s7)}
    L = ["# Reward by hidden difficulty at the default costs", "",
         f"c_help = {c.c_help}, c_fail = {c.c_fail}; B6 threshold {tau:.2f}, A7 back-off strength {s7:g} (tuned on cal).", "",
         "Each cell: reward (success rate, failed attempts per episode).", ""]
    for name, ts in sets.items():
        L += [f"## {name}", "", "| difficulty | n | " + " | ".join(pols) + " |", "|---|---|" + "---|" * len(pols)]
        for d in DIFFICULTIES:
            sub = [t for t in ts if t.difficulty == d]
            cells = []
            for pol in pols.values():
                rs = [rollout(t, pol, c) for t in sub]
                cells.append(f"{np.mean([r['reward'] for r in rs]):+.2f} ({np.mean([r['success'] for r in rs]):.2f}, "
                             f"{np.mean([r['fails'] for r in rs]):.2f})")
            L.append(f"| {d} | {len(sub)} | " + " | ".join(cells) + " |")
        L.append("")
    a.out.write_text("\n".join(L))
    print(a.out.read_text())


if __name__ == "__main__":
    main()
