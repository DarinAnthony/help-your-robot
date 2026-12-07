"""Re-record the scripted expert's trees with every step kept: the robot's state at 15 Hz and both cameras at 1 Hz.

    collect_traj.py --old data/shelf_pnp_droid_20261114_tree --out DIR --shard I --shards N [--limit M]

Same starts, modes and random streams as the recorded trees. Per tree: ``traj_<seed>.npz`` with ``rows/<key>`` (every
tick, branches one after another), ``frames/<camera>`` (JPEG bytes), ``frame_tick``, ``decision/<path or root>/<camera>``; and a line in ``trees.jsonl`` with
the new nodes (``tick``: the rows' length when the node's attempt ended) and ``same``: whether every outcome equals the
recorded tree's. Restartable: a seed already written is skipped.
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpsim.tasks.shelf_pnp import ShelfPnP  # noqa: E402
from scripts.collect_shelf_pnp import MODES  # noqa: E402


def jpeg(img):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(img).save(b, "JPEG", quality=92)
    return np.frombuffer(b.getvalue(), np.uint8)


p = argparse.ArgumentParser()
p.add_argument("--old", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--shard", type=int, default=0)
p.add_argument("--shards", type=int, default=1)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--every", type=int, default=15, help="a frame every N ticks (15 Hz)")
a = p.parse_args()
todo = []
for f in sorted(a.old.rglob("trees.jsonl")):
    for line in f.read_text().splitlines():
        if line:
            r = json.loads(line)
            todo.append((r["mode"], r["split"], r["object"], r["seed"], {n["path"]: n["outcome"] for n in r["nodes"]}))
todo = todo[a.shard * len(todo) // a.shards:(a.shard + 1) * len(todo) // a.shards]
todo = todo[:a.limit] if a.limit else todo
env, key = None, None
for mode, split, obj, seed, old in todo:
    d = a.out / mode / split / obj
    d.mkdir(parents=True, exist_ok=True)
    dst = d / f"traj_{seed:05d}.npz"
    if dst.exists():
        continue
    t0 = time.time()
    if key != (mode, obj):
        env, key = ShelfPnP(obj, render=True, render_every=a.every, **MODES[mode]), (mode, obj)
    env.reset(np.random.default_rng(seed))
    start = env.start_obj[0].tolist()
    nodes, dec = env.run_tree(seed)
    same = {n["path"]: n["outcome"] for n in nodes} == old
    out = {f"rows/{k}": np.asarray(v) for k, v in env.rec.rows.items()}
    out["frame_tick"] = np.asarray(env.rec.frame_tick)
    for cam, frames in env.rec.frames.items():
        js = [jpeg(x) for x in frames]
        out[f"frames/{cam}"], out[f"len/{cam}"] = np.concatenate(js), np.array([len(j) for j in js])
    for path, cams in dec.items():          # the decision frames, for the methods that see only decision points
        for cam, img in cams.items():
            out[f"decision/{path or 'root'}/{cam}"] = jpeg(img)
    tmp = d / f".tmp_{seed:05d}.npz"
    np.savez_compressed(tmp, **out)
    with open(d / f"trees_s{a.shard}.jsonl", "a") as log:
        log.write(json.dumps({"seed": seed, "object": obj, "split": split, "mode": mode, "start_obj_pos": start,
                              "target": env.target.tolist(), "same": same, "nodes": nodes}) + "\n")
    tmp.rename(dst)
    n_diff = sum(old.get(n["path"]) != n["outcome"] for n in nodes)
    print(f"{mode} {obj} {seed}: {len(env.rec.rows['t'])} ticks, {len(env.rec.frame_tick)} frames, outcomes that differ {n_diff} of "
          f"{len(nodes) - 1}, {dst.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f}s", flush=True)
