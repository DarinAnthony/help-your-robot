"""Determinism check: do two collections of the same tree seeds agree, node by node?

    source env.sh
    for m in nominal pose_error place_error weak_grip; do
        $PY scripts/collect_shelf_pnp.py --tree --no-render --seed0 20500 --episodes 5 --workers 8 --mode $m \
            --out /tmp/repeat_tree/$m
    done
    $PY scripts/compare_trees.py --a /tmp/repeat_tree --b data/shelf_pnp/20261129_fresh_tree

Every tree in ``--a`` must also be in ``--b``; prints how many trees and attempt outcomes match exactly and lists any
that differ.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpsim.help.trees import load_trees  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a", type=Path, required=True, help="the repeat collection")
    p.add_argument("--b", type=Path, required=True, help="the collection it repeats")
    a = p.parse_args()
    rep = load_trees(a.a, "expert")
    orig = {t.key: t for t in load_trees(a.b, "expert")}
    missing = [t.key for t in rep if t.key not in orig]
    if missing:
        raise SystemExit(f"{len(missing)} trees of --a are not in --b, e.g. {missing[0]}")
    same_trees = nodes = same_nodes = 0
    by_cond, diffs = Counter(), []
    for t in rep:
        o = orig[t.key]
        ok = True
        for path in (set(t.nodes) | set(o.nodes)) - {""}:
            x, y = t.nodes.get(path, {}).get("outcome", "missing"), o.nodes.get(path, {}).get("outcome", "missing")
            nodes += 1
            same_nodes += x == y
            if x != y:
                ok = False
                diffs.append((t.key, path, y, x))
        same_trees += ok
        by_cond[t.condition] += 1
    print(f"{len(rep)} trees ({dict(by_cond)}): {same_trees} identical; {same_nodes}/{nodes} attempt outcomes identical")
    for key, path, before, after in diffs[:20]:
        print(f"  {key} {path}: {before} -> {after}")


if __name__ == "__main__":
    main()
