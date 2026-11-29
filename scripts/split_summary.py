"""How much the expert results depend on the train/cal/test split: one row per split seed.

    source env.sh
    for s in 1 2 3 4; do
        $PY scripts/help_eval.py --trees data/shelf_pnp/20261114_tree --family expert --seed $s \
            --out reports/help_eval/expert_split$s
    done
    $PY scripts/split_summary.py --out reports/help_eval/expert_splits.md

Split 0 is ``reports/help_eval/expert`` (the main result). For each split: default-cost rewards, the paired differences
Ours − B6, A7 − B6, A7 − Ours and Ours − B1, and over the 15 cost settings how often each difference is significantly
positive or negative (95% paired bootstrap CI excluding 0).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports" / "help_eval"
O, A, B6, B1 = "Ours belief POMDP", "A7 Ours + previous outcome", "B6 Vk threshold", "B1 never ask"


def diffs(cc: dict) -> dict:
    """Paired differences as {name: (diff, lo, hi)}; A7 − Ours is the negation of the stored Ours − A7."""
    om = cc["ours_minus"]
    ao = om[A]["all"]
    return {"Ours − B6": om[B6]["all"], "A7 − B6": cc["a7"]["minus_b6"]["all"],
            "A7 − Ours": {"diff": -ao["diff"], "ci": [-ao["ci"][1], -ao["ci"][0]]}, "Ours − B1": om[B1]["all"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    runs = [(0, ROOT / "expert")] + sorted((int(d.name[len("expert_split"):]), d) for d in ROOT.glob("expert_split*") if d.is_dir())
    names = ["Ours − B6", "A7 − B6", "A7 − Ours", "Ours − B1"]
    L = ["# Expert results across train/cal/test splits", "",
         "Split 0 is the main result (`reports/help_eval/expert`). Same trees, same code; only `--seed` (the 60/15/25 split of the",
         "training objects' starts) changes. Held-out objects are always test.", "",
         "## Default costs (c_help = 3, c_fail = 0.5)", "",
         "| split | test n | Ours | A7 | B6 | B9 | B1 | " + " | ".join(names) + " |",
         "|---|---|---|---|---|---|---|" + "---|" * len(names)]
    grid = []
    for s, d in runs:
        r = json.loads((d / "results.json").read_text())
        cc = r["costs"]["3,0.5"]
        m = cc["methods"]
        ds = diffs(cc)
        L.append(f"| {s} | {r['folds']['test']} | {m[O]['reward']:.2f} | {m[A]['reward']:.2f} | {m[B6]['reward']:.2f} | "
                 f"{m['B9 fitted Q']['reward']:.2f} | {m[B1]['reward']:.2f} | " +
                 " | ".join(f"{ds[n]['diff']:+.2f} [{ds[n]['ci'][0]:+.2f}, {ds[n]['ci'][1]:+.2f}]" for n in names) + " |")
        counts = {n: [0, 0] for n in names}
        for c in r["costs"].values():
            for n, x in diffs(c).items():
                counts[n][0] += x["ci"][0] > 0
                counts[n][1] += x["ci"][1] < 0
        grid.append((s, len(r["costs"]), counts))
    L += ["", "## Over the cost grid: settings where the difference is significantly positive / negative", "",
          "| split | settings | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for s, n_set, counts in grid:
        L.append(f"| {s} | {n_set} | " + " | ".join(f"{counts[n][0]} / {counts[n][1]}" for n in names) + " |")
    a.out.write_text("\n".join(L) + "\n")
    print(a.out.read_text())


if __name__ == "__main__":
    main()
