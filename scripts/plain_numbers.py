"""Two easier-to-read views of the default-cost results (report section 6.9).

    source env.sh
    $PY scripts/plain_numbers.py --trees data/shelf_pnp/20261114_tree \
        --fresh data/shelf_pnp/20261129_fresh_tree --out reports/help_eval/plain_numbers.md

1. Share of the possible gain: (method - never ask) / (difficulty oracle O1 - never ask), so never asking is 0% and a
   planner told the true difficulty is 100%.
2. Start by start: on how many starts two methods earn the same reward, differ a little (failed attempts only), or
   differ a lot (one finishes the task and the other does not).

Methods are fit on the original train split and tuned on cal exactly as in scripts/fresh_eval.py (fold seed 0), then
scored on the original test split and on the fresh trees.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpsim.help import policies as P  # noqa: E402
from helpsim.help.trees import FAMILIES, Costs, assign_folds, load_trees, rollout  # noqa: E402
from help_eval import DEFAULT  # noqa: E402
from fresh_eval import A7, B6, OURS, methods_for  # noqa: E402

NEVER, O1 = "B1 never ask", "O1 difficulty oracle"
BIG = 5.0  # a reward gap this large means one method succeeded and the other did not
PAIRS = ((OURS, B6), (A7, B6), (A7, OURS))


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
    sets = {"Original test": [t for t in old if t.fold == "test"], "Fresh": load_trees(a.fresh, "expert")}
    V = P.ValueModel().fit(train, cal)
    head = P.DifficultyHead().fit(train)
    pols, tuned = methods_for(train, cal, c, V, head, P.ObservationModel(spec).fit(train), spec)

    runs = {}
    for name, ts in sets.items():
        rs = {m: [rollout(t, pol, c) for t in ts] for m, pol in pols.items()}
        runs[name] = {m: (np.array([r["reward"] for r in v]), np.array([r["success"] for r in v])) for m, v in rs.items()}

    L = ["# Plain-language views of the default-cost results", "",
         f"c_help = {c.c_help}, c_fail = {c.c_fail}. Tuned on cal: {tuned}.", "",
         "## Share of the possible gain", "",
         "(method − never ask) / (O1 difficulty oracle − never ask). Mean reward in parentheses.", "",
         "| method | " + " | ".join(f"{n} ({len(sets[n])})" for n in sets) + " |", "|---|" + "---|" * len(sets)]
    shown = [m for m in pols if m not in ("B2 always ask", "B7 myopic EU")]
    for m in shown:
        cells = []
        for n in sets:
            r = {k: v[0].mean() for k, v in runs[n].items()}
            cells.append(f"{100 * (r[m] - r[NEVER]) / (r[O1] - r[NEVER]):.0f}% ({r[m]:+.2f})")
        L.append(f"| {m} | " + " | ".join(cells) + " |")

    L += ["", "## Start by start", "",
          f"Small: the rewards differ by less than {BIG:g} (the same end result, more or fewer failed attempts). "
          f"Big: they differ by {BIG:g} or more (one method succeeds and the other does not, or knocks the object off).",
          "", "| comparison | set | n | same | small: ahead / behind (net) | big: ahead / behind (net) | total (per start) | "
          "successes |", "|---|---|---|---|---|---|---|---|"]
    for x, y in PAIRS:
        for n in sets:
            (rx, sx), (ry, sy) = runs[n][x], runs[n][y]
            d = rx - ry
            small, big = np.abs(d) < BIG, np.abs(d) >= BIG
            def part(mask):
                return (f"{int(((d > 1e-9) & mask).sum())} / {int(((d < -1e-9) & mask).sum())} "
                        f"({d[mask].sum():+.1f})")
            L.append(f"| {x.split()[0]} vs {y.split()[0]} | {n} | {len(d)} | {int((np.abs(d) <= 1e-9).sum())} | "
                     f"{part(small)} | {part(big)} | {d.sum():+.1f} ({d.mean():+.2f}) | {int(sx.sum() - sy.sum()):+d} |")
    a.out.write_text("\n".join(L) + "\n")
    print(a.out.read_text())


if __name__ == "__main__":
    main()
