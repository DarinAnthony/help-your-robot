"""pi0.5's two signals (chunk spread, backbone features) at the scripted expert's decision points.

    pi05_on_expert.py run   --traj DIR --ckpt-root DIR --root DIR --exp NAME --shard I --shards N [--limit M]   (GPU, openpi)
    pi05_on_expert.py score --traj DIR --exp NAME --demos help_sources.jsonl... --out FILE

pi0.5 does not act here: it gets the observation it would get (both decision frames, joints, gripper, the prompt that
names the object), as ``ShelfRollout.spread`` does, and the signals predict whether the script's attempt succeeds.
``run`` writes ``pi05_<exp>_<seed>.npz`` next to each ``traj_<seed>.npz`` (``<path or root>/features``, ``<path>/chunks``).
``score`` fits B10-B14 and Ours-VLA with help_eval.py's own code and folds; next to them B6', A9 and never ask.
Starts that are in pi0.5's fine-tuning demos are also scored apart: the demos are the successful expert episodes.
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
TERMINAL = ("success", "off_shelf", "place_miss")


def records(traj):
    for f in sorted(traj.rglob("trees_s*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if (f.parent / f"traj_{r['seed']:05d}.npz").exists():
                yield f.parent, r


def run(a):
    from PIL import Image
    from openpi.policies import policy_config
    from helpsim.pi05_features import FeaturePolicy
    import openpi_run

    a.task, a.repo, a.steps, a.batch_size, a.full, a.fsdp, a.ema = "shelf", "help/shelf_pi05", 10_000, 32, True, 1, None
    a.log_interval, a.num_workers, a.resume, a.overwrite, a.save_interval, a.keep_period, a.step = 50, 0, False, False, 1000, 0, None
    cfg = openpi_run.build(a)
    policy = FeaturePolicy(policy_config.create_trained_policy(cfg, openpi_run.checkpoint(cfg, None)))
    todo = [(d, r) for d, r in records(a.traj) if r["seed"] % a.shards == a.shard]
    todo = [(d, r) for d, r in todo if not (d / f"pi05_{a.exp}_{r['seed']:05d}.npz").exists()]
    todo = todo[:a.limit] if a.limit else todo
    for i, (d, r) in enumerate(todo):
        t0, z, out = time.time(), np.load(d / f"traj_{r['seed']:05d}.npz"), {}
        for n in r["nodes"]:
            if n["depth"] >= 3 or n["outcome"] in TERMINAL:
                continue
            q = n["path"] or "root"
            ext, wrist = (np.asarray(Image.open(io.BytesIO(z[f"decision/{q}/{c}"].tobytes()))) for c in ("cam_cabinet", "wrist_camera"))
            s = n["state"]
            o = {"observation/state": np.array([*s["arm_qpos"], s["gripper_pos"]], np.float32), "observation/exterior": ext,
                 "observation/wrist": wrist, "prompt": f"put the {r['object'].replace('_', ' ')} on the shelf"}
            first = policy.infer({**o, "__features__": 1})
            out[f"{q}/features"] = first["features"].astype(np.float16)
            out[f"{q}/chunks"] = np.stack([first["actions"]] + [policy.infer(o)["actions"] for _ in range(a.samples - 1)]).astype(np.float32)
        tmp = d / f".tmp_{a.exp}_{r['seed']:05d}.npz"
        np.savez(tmp, **out)
        tmp.rename(d / f"pi05_{a.exp}_{r['seed']:05d}.npz")
        if i < 3 or i % 20 == 0:
            print(f"{i + 1} of {len(todo)}: {len(out) // 2} decision points, {ext.shape}, {time.time() - t0:.1f}s", flush=True)


def score(a):
    import help_eval as H
    from helpsim.help import policies as P, vla as VLA
    from helpsim.help.trees import FAMILIES, Costs, assign_folds, load_trees, rollout

    trees, C, rng = load_trees(a.traj, "expert"), Costs(), np.random.default_rng(0)
    assign_folds(trees, seed=0)
    for t in trees:
        t.frames = str(Path(t.frames).parent / f"pi05_{a.exp}_{t.seed:05d}.npz")
        z = np.load(t.frames)
        for k in z.files:
            q, what = k.split("/")
            if what == "chunks":
                t.nodes["" if q == "root" else q]["state"]["spread"] = {VLA.SPREAD_KEY: float(z[k][:, :8, :7].std(0).mean())}
    tr, cal, te = ([t for t in trees if t.fold == f] for f in ("train", "cal", "test"))
    emb, spec = P.Embeddings(a.traj / "dinov2_vits14.npz"), FAMILIES["expert"]
    head = P.ImageDifficultyHead(emb).fit(tr, cal)
    V1 = P.ImageValueModel(emb).fit(tr, cal)
    th = lambda m: P.v_threshold(m, H.tune(cal, lambda q: P.v_threshold(m, q), H.TAUS, C)[0])
    pol = {"never ask": P.never_ask, "B6' image threshold": th(V1),
           "Ours-vision (A9)": P.BeliefPlanner(P.ObservationModel(spec).fit(tr), head, C)}      # before the scores are attached
    vla = H.vla_setup(tr, cal, te, spec, head)
    M = vla["M"]
    pol |= {"B10 spread threshold": th(M["spread"]), "B13 probe threshold": th(M["probe"]), "B14 spread + probe threshold": th(M["both"]),
            "Ours-VLA": P.BeliefPlanner(vla["obs"], vla["prior"], C)}
    demo = set()
    for f in a.demos:
        for line in f.read_text().splitlines():
            s = json.loads(line)["source"]
            demo.add((s[0].split("/")[-1], s[1]))
    seen = np.array([(t.object, t.seed) in demo for t in te])
    R = {n: np.array([rollout(t, p, C)["reward"] for t in te]) for n, p in pol.items()}
    ref = R["B14 spread + probe threshold"]
    out = {"exp": a.exp, "n_train_cal_test": [len(tr), len(cal), len(te)], "test_starts_in_pi05_demos": int(seen.sum()), "setup": vla["info"],
           "predictors": H.vla_predictor_metrics(vla, te),
           "rows": {n: {"test": float(r.mean()), "ci": H.boot_ci(r, rng), "b14_minus": float((ref - r).mean()), "b14_minus_ci": H.boot_ci(ref - r, rng),
                        "starts_in_demos": float(r[seen].mean()), "starts_not_in_demos": float(r[~seen].mean())} for n, r in R.items()}}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


p = argparse.ArgumentParser()
p.add_argument("stage", choices=("run", "score"))
p.add_argument("--traj", type=Path, required=True)
p.add_argument("--exp", required=True)
p.add_argument("--root")
p.add_argument("--ckpt-root")
p.add_argument("--shard", type=int, default=0)
p.add_argument("--shards", type=int, default=1)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--samples", type=int, default=5)
p.add_argument("--demos", type=Path, nargs="*", default=[])
p.add_argument("--out", type=Path)
if __name__ == "__main__":
    a = p.parse_args()
    {"run": run, "score": score}[a.stage](a)
