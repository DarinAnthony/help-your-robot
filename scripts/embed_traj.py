"""DINOv2 features of the re-recorded expert trees (collect_traj.py): both cameras at 1 Hz and at the decision points.

    embed_traj.py --traj DIR       run again to pick up new trees

Writes ``<DIR>/dinov2_vits14.npz`` (decision frames, the format of embed_trees.py), ``trees.jsonl`` beside each tree's
shard logs, and per tree ``emb_<seed>.npz``: ``emb`` (frames, 2, 768) and ``tick`` (frames,).
"""
import argparse
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_trees import CAMERAS, embed, load_model  # noqa: E402


def img(b):
    return np.asarray(Image.open(io.BytesIO(b.tobytes())))


def read(f):
    z = np.load(f)
    cams = []
    for c in CAMERAS:
        cut = np.cumsum(z[f"len/{c}"])[:-1]
        cams.append([img(b) for b in np.split(z[f"frames/{c}"], cut)])
    paths = sorted({k.split("/")[1] for k in z.files if k.startswith("decision/")})
    dec = [img(z[f"decision/{p}/{c}"]) for p in paths for c in CAMERAS]
    return f, np.stack([x for pair in zip(*cams) for x in pair] + dec), z["frame_tick"], paths


p = argparse.ArgumentParser()
p.add_argument("--traj", type=Path, required=True)
a = p.parse_args()
model, mean, std = load_model("cuda")
files = sorted(a.traj.rglob("traj_*.npz"))
todo = [f for f in files if not (f.parent / f.name.replace("traj_", "emb_")).exists()]
with ThreadPoolExecutor(8) as ex:
    for s in range(0, len(todo), 16):
        for f, x, tick, paths in ex.map(read, todo[s:s + 16]):
            e = np.concatenate([embed(model, mean, std, b, "cuda") for b in np.array_split(x, max(1, len(x) // 128))])
            e = e.reshape(-1, 2, 768).astype(np.float16)
            np.savez(f.parent / f.name.replace("traj_", "emb_"), emb=e[:len(tick)], tick=tick, dec=e[len(tick):], paths=np.array(paths))
        print(min(s + 16, len(todo)), "of", len(todo), flush=True)
keys, emb, same, n = [], [], 0, 0
for d in sorted({f.parent for f in files}):
    rows = {}
    for g in sorted(d.glob("trees_s*.jsonl")):
        for line in g.read_text().splitlines():
            r = json.loads(line)
            if (d / f"traj_{r['seed']:05d}.npz").exists():
                rows[r["seed"]] = r
    (d / "trees.jsonl").write_text("".join(json.dumps(rows[s]) + "\n" for s in sorted(rows)))
    for s, r in rows.items():
        z = np.load(d / f"emb_{s:05d}.npz")
        n, same = n + 1, same + r["same"]
        for q, e in zip(z["paths"].tolist(), z["dec"]):
            keys.append(f"expert/{r['mode']}/{r['object']}/{s}|{'' if q == 'root' else q}")
            emb.append(e)
np.savez(a.traj / "dinov2_vits14.npz", keys=np.array(keys), emb=np.stack(emb), cameras=np.array(CAMERAS))
print(f"{n} trees, {same} with every outcome as recorded before; {len(keys)} decision frames")
