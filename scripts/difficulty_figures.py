"""Explainer figures: (1) one easy, one recoverable and one infeasible start, with camera frames;
(2) one real counterfactual tree drawn out in full.

    source env.sh
    $PY scripts/difficulty_figures.py --trees data/shelf_pnp/20261114_tree --out reports/help_eval/expert

Examples are taken from the *training* split (nominal condition) so the figures show nothing from the test set.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpsim.help.trees import Costs, assign_folds, best_value, load_trees, rollout  # noqa: E402
from helpsim.help import policies as P  # noqa: E402

GOOD, BAD, INK, INK2, GRID, SURFACE = "#1a7f37", "#cf222e", "#1f2328", "#59636e", "#d0d7de", "#ffffff"
NAME = {"A": "attempt", "D": "adjust"}


def frame(t, path, cam="cam_cabinet", crop=True):
    f = np.load(t.frames)[f"{path or 'root'}/{cam}"]
    return f[25:180, 70:290] if crop else f  # the shelf and the arm; the full frame is mostly wall


def label(o):
    return "SUCCESS" if o == "success" else o.replace("_", " ")


def pick(trees, obj):
    tr = [t for t in trees if t.fold == "train" and t.condition == "nominal"]
    pref = [t for t in tr if t.object == obj] or tr
    def first(cands):
        for pool in (pref, tr):
            hit = [t for t in pool if cands(t)]
            if hit:
                return hit[0]
        raise SystemExit("no example found")

    easy = first(lambda t: t.difficulty == "easy")
    # a recoverable start where the normal attempt fails and the adjusted approach works straight away
    rec = first(lambda t: t.difficulty == "recoverable" and t.nodes["D"]["outcome"] == "success")
    # infeasible: the roll of tape (12.8 cm across, wider than the gripper's 8 cm opening, 500 g); none of its 115
    # starts succeeds. Prefer a start where both first tries fail the same way and the full ADD path exists.
    tape = [t for t in tr if t.object == "tape" and t.difficulty == "infeasible" and "ADD" in t.nodes]
    same = [t for t in tape if t.nodes["A"]["outcome"] == t.nodes["D"]["outcome"] == t.nodes["ADD"]["outcome"]]
    inf = (same or tape or [first(lambda t: t.difficulty == "infeasible" and "ADD" in t.nodes)])[0]
    return easy, rec, inf


def first_success(t):
    for p in sorted(t.nodes, key=len):
        if p and t.nodes[p]["outcome"] == "success":
            return p
    return None


def fig_difficulty(examples, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [("Easy", "The normal first attempt works.\nAsking would waste 3 points.", examples[0]),
            ("Recoverable", "The normal attempt fails, but\nanother try works (here: the\nadjusted approach).", examples[1]),
            ("Infeasible", "Nothing works within three tries:\nthe best move is to ask at once.\nThe tape roll is 12.8 cm across\n(the gripper opens to 8 cm) and\nweighs 500 g: none of its 115\nstarts succeeds.", examples[2])]
    fig, axes = plt.subplots(3, 4, figsize=(14, 8.4), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    for r, (name, desc, t) in enumerate(rows):
        cols = [("start", ""), ("after 1 attempt", "A"), ("after 1 adjust", "D")]
        for j in range(4):
            ax = axes[r, j]
            ax.set_xticks([]), ax.set_yticks([])
            if j >= len(cols):
                ax.axis("off")
                ax.text(0.02, 0.5, f"{name}\n\n{desc}", fontsize=11, color=INK, va="center", ha="left",
                        transform=ax.transAxes)
                continue
            title, path = cols[j]
            ax.imshow(frame(t, path))
            o = t.nodes[path]["outcome"] if path else None
            for sp in ax.spines.values():
                sp.set_color(GRID if o is None else (GOOD if o == "success" else BAD))
                sp.set_linewidth(1 if o is None else 4)
            ax.set_title(title, fontsize=10, color=INK2, loc="left")
            if o:
                ax.set_xlabel(label(o), fontsize=11, color=GOOD if o == "success" else BAD, weight="bold")
        axes[r, 0].set_ylabel(f"{name}\n({t.object.replace('_', ' ')})", fontsize=12, color=INK, weight="bold")
    fig.tight_layout(h_pad=2.2)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print("wrote", out)


def fig_tree(t, out, c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    na = rollout(t, P.never_ask, c)["path"]
    pos, leaves = {}, []

    def place(p, depth):
        kids = [p + a for a in "AD" if p + a in t.nodes]
        done = p and (t.nodes[p]["outcome"] in ("success", "place_miss", "off_shelf") or depth == 3)
        if not kids or done:
            pos[p] = (len(leaves), depth)
            leaves.append(p)
            return
        for k in kids:
            place(k, depth + 1)
        xs = [pos[k][0] for k in kids]
        pos[p] = (sum(xs) / len(xs), depth)

    place("", 0)
    fig, ax = plt.subplots(figsize=(12, 5.4), facecolor=SURFACE)
    for p, (x, d) in pos.items():
        if p:
            px, pd = pos[p[:-1]]
            on = na.startswith(p)
            ax.plot([px, x], [-pd, -d], color=INK if on else GRID, lw=2.4 if on else 1.2, zorder=1)
            ax.text((px + x) / 2 + (-0.12 if p[-1] == "A" else 0.12), -(pd + d) / 2, NAME[p[-1]], fontsize=8,
                    color=INK2, ha="right" if p[-1] == "A" else "left", va="center")
    for p, (x, d) in pos.items():
        o = t.nodes[p]["outcome"] if p else None
        col = INK if o is None else (GOOD if o == "success" else BAD)
        ax.scatter([x], [-d], s=260, color=SURFACE, edgecolor=col, linewidth=2, zorder=2)
        txt = "start" if not p else label(o)
        ax.text(x, -d - 0.22, txt, fontsize=8, color=col, ha="center", va="top",
                weight="bold" if o == "success" else None)
    ax.set_ylim(-3.7, 0.4)
    ax.axis("off")
    for d in range(1, 4):
        ax.text(-0.9, -d, f"try {d}", fontsize=9, color=INK2, ha="right", va="center")
    ax.set_title(f"One real counterfactual tree: {t.object.replace('_', ' ')}, {t.condition} start "
                 f"(hidden difficulty: {t.difficulty})", fontsize=11, color=INK, loc="left", weight="bold")
    ax.text(0.5, -0.02, f"Every branch was actually run in the simulator. Dark path: what 'never ask' does "
            f"({' → '.join(NAME[a] for a in na)}, reward {rollout(t, P.never_ask, c)['reward']:+.1f}).\n"
            f"Best possible here: {best_value(t, c):+.1f}. A branch stops at a success, a place miss, "
            f"or knocking the object off the shelf.", fontsize=8.5, color=INK2, transform=ax.transAxes, ha="center",
            va="top", wrap=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print("wrote", out)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--trees", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--object", default="tomato")
    args = a.parse_args()
    trees = load_trees(args.trees, "expert")
    assign_folds(trees, seed=0)
    ex = pick(trees, args.object)
    for t in ex:
        print(t.key, t.difficulty, {k: v["outcome"] for k, v in t.nodes.items() if len(k) <= 2})
    args.out.mkdir(parents=True, exist_ok=True)
    fig_difficulty(ex, args.out / "difficulty_examples.png")
    fig_tree(ex[1], args.out / "tree_example.png", Costs(3, 0.5))


if __name__ == "__main__":
    main()
