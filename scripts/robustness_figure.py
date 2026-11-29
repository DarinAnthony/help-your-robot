"""Robustness figure for the report: the key paired differences on every split and on the fresh starts.

    source env.sh
    $PY scripts/robustness_figure.py --out reports/help_eval/robustness.png

Reads ``reports/help_eval/expert`` (split 0), ``expert_split*`` and ``expert_fresh`` (scripts/help_eval.py,
scripts/fresh_eval.py). One panel per difference (Ours − B6, A7 − B6, A7 − Ours) at the default costs, one row per test
set, with 95% paired bootstrap CIs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from help_eval import GRID, INK, INK2, SERIES, SURFACE, _style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "reports" / "help_eval"
O, A, B6 = "Ours belief POMDP", "A7 Ours + previous outcome", "B6 Vk threshold"


def split_diffs(r: dict) -> dict:
    cc = r["costs"]["3,0.5"]
    ao = cc["ours_minus"][A]["all"]
    return {"Ours − B6": cc["ours_minus"][B6]["all"], "A7 − B6": cc["a7"]["minus_b6"]["all"],
            "A7 − Ours": {"diff": -ao["diff"], "ci": [-ao["ci"][1], -ao["ci"][0]]}}


def fresh_diffs(r: dict) -> dict:
    cc = r["costs"]["3,0.5"]
    return {"Ours − B6": cc["ours_minus"][B6]["all"], "A7 − B6": cc["a7_minus"][B6]["all"], "A7 − Ours": cc["a7_minus"][O]["all"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = [("split 0 (main)", split_diffs(json.loads((ROOT / "expert" / "results.json").read_text())),
             json.loads((ROOT / "expert" / "results.json").read_text())["folds"]["test"])]
    for d in sorted(ROOT.glob("expert_split*")):
        if d.is_dir():
            r = json.loads((d / "results.json").read_text())
            rows.append((f"split {d.name[len('expert_split'):]}", split_diffs(r), r["folds"]["test"]))
    fr = json.loads((ROOT / "expert_fresh" / "results.json").read_text())
    rows.append(("fresh starts", fresh_diffs(fr), fr["n_fresh"]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["Ours − B6", "A7 − B6", "A7 − Ours"]
    colors = [SERIES[0], SERIES[2], SERIES[3]]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True, facecolor=SURFACE)
    ys = list(range(len(rows)))[::-1]
    for ax, n, col in zip(axes, names, colors):
        _style(ax)
        ax.axvline(0, color=INK2, linewidth=1)
        for y, (label, ds, _) in zip(ys, rows):
            d = ds[n]
            fresh = label.startswith("fresh")
            ax.plot(d["ci"], [y, y], color=col, linewidth=2.2 if fresh else 1.6, solid_capstyle="butt")
            ax.plot([d["diff"]], [y], marker="D" if fresh else "o", markersize=7 if fresh else 6, color=col,
                    markeredgecolor=SURFACE, markeredgewidth=1)
        ax.set_title(n, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("reward difference (95% CI)", fontsize=8.5, color=INK2)
        ax.axhline(0.5, color=GRID, linewidth=1, linestyle="--")
    axes[0].set_yticks(ys, [f"{lab}  (n={n})" for lab, _, n in rows], fontsize=8.5, color=INK)
    lo = min(min(r[1][n]["ci"][0] for r in rows) for n in names)
    hi = max(max(r[1][n]["ci"][1] for r in rows) for n in names)
    for ax in axes:
        ax.set_xlim(lo - 0.1, hi + 0.1)
    fig.suptitle("Paired differences at the default costs (c_help = 3, c_fail = 0.5): five data splits and 880 fresh starts",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(a.out, dpi=160, facecolor=SURFACE)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
