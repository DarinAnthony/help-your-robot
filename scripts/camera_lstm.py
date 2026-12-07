"""Camera LSTM: a help policy that reads the decision frames (frozen DINOv2) and is trained on the episode reward itself.

    camera_lstm.py cv    --trees DIR --family expert|pi05 --out DIR      choose settings on train + cal starts
    camera_lstm.py final --trees DIR --family expert|pi05 --out DIR [--wandb NAME]
                                                                          train the choice on train + cal; log test

Input at each decision point: the PCA of both cameras' embeddings, arm joints, gripper, attempt history (the inputs of
B6') and the action just taken. One LSTM reads the decision points of an episode in order, the hidden state carried from
attempt to attempt. Output: probabilities over the two actions and ask. Every branch of a tree was played out, so the
policy's expected reward on a tree is exact and differentiable: that is the training objective (plus ``sub`` times the
mean value of the later decision points, so that rarely reached ones are trained too). ``memory=False`` resets the hidden
state at every attempt. The policy is the mean output of SEEDS networks, acting greedily.

``loss``: "reward1" / "reward3" add an entropy bonus that starts at 1 / 3 and falls to 0. (The first version had a fixed
0.1: the policy became certain of "try" within 10 epochs, the gradient vanished, and it never asked before the first
attempt, even on its training trees.) "points" regresses the return of each action under the network's own greedy
continuation, read off the tree, and asks when both are below -c_help. "double" is "points" with double Q-learning: two
networks, each trained on its own half of the starts, and the other one picks the continuation in its targets, so no
network picks with noise that it has memorised.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from help_eval import TAUS, boot_ci, group, tune  # noqa: E402
from helpsim.help import policies as P  # noqa: E402
from helpsim.help import vla as VLA  # noqa: E402
from helpsim.help.trees import (FAMILIES, MAX_ATTEMPTS, Costs, assign_folds, load_trees, outcome_reward,  # noqa: E402
                                rollout, view)

C, K, SEEDS = Costs(), 5, 3
GRID = [dict(loss=q, n_pc=a, hidden=b, wd=0.01, sub=0.3, memory=m) for q, a, b, m in
        itertools.product(("points", "reward1", "reward3", "double"), (16, 64), (32, 128), (True, False))]
EPOCHS, EVERY = 200, 10
if os.environ.get("GRID") == "wide":       # larger and longer, and "points" with as many networks as "double" (6)
    EPOCHS = 400
    GRID = [dict(loss=q, n_pc=a, hidden=b, wd=0.01, sub=0.3, memory=m, seeds=s) for (q, s), a, b, m in
            itertools.product((("double", 3), ("points", 6)), (64, 128), (128, 256), (True, False))]
PATHS = [(), (0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1)]          # decision points, children of i: 2i+1, 2i+2


def load(root, family):
    trees = load_trees(root, family)
    if family == "pi05":
        VLA.normalize_spread(trees)
    assign_folds(trees, seed=0)
    return trees, P.Embeddings(root / "dinov2_vits14.npz")


def tensors(trees, emb, family):
    """Per tree and decision point: camera embedding, other inputs, reward / done / allowed per action, reachable."""
    acts, N = FAMILIES[family]["actions"], len(trees)
    S = np.zeros((N, 7, len(P.proprio_history(view(trees[0], ""))) + 2), np.float32)
    E = np.zeros((N, 7, len(emb.get(trees[0], ""))), np.float32)
    R, D, A, ok = np.zeros((N, 7, 2), np.float32), np.ones((N, 7, 2), bool), np.zeros((N, 7, 2), bool), np.zeros((N, 7), bool)
    for i, t in enumerate(trees):
        for j, p in enumerate(PATHS):
            path = "".join(acts[a] for a in p)
            if path not in t.nodes or any(t.terminal(t.nodes[path[:m + 1]]["outcome"]) for m in range(len(path))):
                continue
            ok[i, j] = True
            E[i, j] = emb.get(t, path)
            S[i, j] = np.r_[P.proprio_history(view(t, path)), np.eye(2)[p[-1]] if p else np.zeros(2)]
            for a, x in enumerate(acts):
                if x in t.actions(path):
                    A[i, j, a] = True
                    R[i, j, a], D[i, j, a] = outcome_reward(t.nodes[path + x]["outcome"], C, t.spec["terminal_fail"])
    return dict(E=E, S=S, R=torch.tensor(R), D=torch.tensor(D), A=torch.tensor(A), ok=torch.tensor(ok),
                start=torch.tensor([zlib.crc32(f"{t.object}/{t.seed}".encode()) for t in trees]))


class Net(nn.Module):
    def __init__(self, n_in, hidden, memory, points, layers=1):
        super().__init__()
        self.points = points
        self.inp = nn.Sequential(nn.Dropout(0.1), nn.Linear(n_in, hidden), nn.Tanh(), nn.Dropout(0.3))
        self.cell, self.drop, self.out = nn.LSTMCell(hidden, hidden), nn.Dropout(0.3), nn.Linear(hidden, 3)
        self.memory = memory
        self.upper = nn.ModuleList(nn.LSTMCell(hidden, hidden) for _ in range(layers - 1))

    def forward(self, x, A):
        z, hs = self.inp(x), []
        for j in range(7):
            prev = hs[(j - 1) // 2] if j and self.memory else None
            st = [self.cell(z[:, j], prev and prev[0])]
            for i, cell in enumerate(self.upper, 1):
                st.append(cell(self.drop(st[-1][0]), prev and prev[i]))
            hs.append(st)
        logit = self.out(self.drop(torch.stack([h[-1][0] for h in hs], 1)))
        allowed = torch.cat([A, torch.ones_like(A[:, :, :1])], 2)
        if self.points:          # returns in points; ask is worth -c_help
            logit = torch.cat([5 * logit[:, :, :2], torch.full_like(logit[:, :, :1], -C.c_help)], 2)
            return logit.masked_fill(~allowed, -1e9)
        return logit.masked_fill(~allowed, -1e9).softmax(-1)          # action 0, action 1, ask


def values(p, d):
    """Expected reward from every decision point under action probabilities p (N, 7, 3)."""
    v = [None] * 7
    for j in reversed(range(7)):
        q = []
        for a in (0, 1):
            nxt = v[2 * j + 1 + a] if j < 3 else torch.full_like(p[:, 0, 0], -C.c_help)
            q.append(d["R"][:, j, a] + torch.where(d["D"][:, j, a], torch.zeros_like(nxt), nxt))
        v[j] = p[:, j, 0] * q[0] + p[:, j, 1] * q[1] - C.c_help * p[:, j, 2]
    return torch.stack(v, 1)


def points_loss(q, d, ok, pick=None):
    v = values(torch.nn.functional.one_hot((q.detach() if pick is None else pick).argmax(-1), 3).float(), d)
    nxt = torch.full((len(q), 7, 2), -C.c_help)
    for j in range(3):
        nxt[:, j, 0], nxt[:, j, 1] = v[:, 2 * j + 1], v[:, 2 * j + 2]
    target = d["R"] + torch.where(d["D"], torch.zeros_like(nxt), nxt)
    return (((q[:, :, :2] - target) / 5) ** 2)[d["A"] & ok[..., None]].mean()


def greedy(p, d):
    return values(torch.nn.functional.one_hot(p.argmax(-1), 3).float(), d)[:, 0].numpy()


class Prep:
    def __init__(self, d, n_pc):
        ok = d["ok"].numpy()
        self.pca = P.PCA(n_pc).fit(d["E"][ok])
        self.mu, self.sd = d["S"][ok].mean(0), d["S"][ok].std(0) + 1e-3

    def __call__(self, d):
        N = len(d["S"])
        z = self.pca(d["E"].reshape(N * 7, -1)).reshape(N, 7, -1)
        x = np.concatenate([z / np.sqrt(z.shape[-1] / 16), (d["S"] - self.mu) / self.sd], -1).clip(-6, 6)
        return torch.tensor(x * d["ok"].numpy()[..., None], dtype=torch.float32)


def train(fit, others, cfg, epochs=EPOCHS, on_eval=None):
    """Returns, per set in ``others``, the greedy reward of every tree at every checkpoint (checkpoints, N)."""
    prep = Prep(fit, cfg["n_pc"])
    x, xs = prep(fit), [prep(o) for o in others]
    nets, opts, double = [], [], cfg["loss"] == "double"
    ids, inv = fit["start"].unique(return_inverse=True)
    halves = [(torch.randperm(len(ids), generator=torch.Generator().manual_seed(s)) % 2)[inv] for s in range(SEEDS)]
    for s in range(cfg.get("seeds", SEEDS) * (1 + double)):
        torch.manual_seed(s)
        nets.append(Net(x.shape[-1], cfg["hidden"], cfg["memory"], cfg["loss"] in ("points", "double"), cfg.get("layers", 1)))
        opts.append(torch.optim.AdamW(nets[-1].parameters(), lr=cfg.get("lr", 2e-3), weight_decay=cfg["wd"]))
    curves, g = [[] for _ in others], torch.Generator().manual_seed(0)
    later = fit["ok"].float().clone()
    later[:, 0] = 0
    for ep in range(1, epochs + 1):
        for i, (net, opt) in enumerate(zip(nets, opts)):
            net.train()
            order = torch.randperm(len(x), generator=g)
            if double:
                nets[i ^ 1].eval()
                order = order[halves[i // 2][order] == i % 2]
            for b in order.split(64):
                d = {k: fit[k][b] for k in ("R", "D", "A")}
                p = net(x[b], d["A"])
                if net.points:
                    with torch.no_grad():
                        pick = nets[i ^ 1](x[b], d["A"]) if double else None
                    loss = points_loss(p, d, fit["ok"][b], pick)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    continue
                v = values(p, d)
                ent_c = float(cfg["loss"][-1]) * (1 - ep / EPOCHS)
                ent = -(p * (p + 1e-9).log()).sum(-1)[fit["ok"][b]].mean()
                loss = -v[:, 0].mean() - cfg["sub"] * (v * later[b]).sum() / later[b].sum().clamp(min=1) - ent_c * ent
                opt.zero_grad()
                loss.backward()
                opt.step()
        if ep % EVERY == 0:
            with torch.no_grad():
                for net in nets:
                    net.eval()
                for i, (o, xo) in enumerate(zip(others, xs)):
                    curves[i].append(greedy(torch.stack([n(xo, o["A"]) for n in nets]).mean(0), o))
            if on_eval:
                on_eval(ep, [c[-1] for c in curves])
    return [np.array(c) for c in curves], nets, prep


def fold_of(pool, rep):
    """Folds by start (object, seed), so a start seen under several conditions stays together; stratified by object."""
    rng, out = np.random.default_rng(2000 + rep), {}
    for o in sorted({t.object for t in pool}):
        seeds = sorted({t.seed for t in pool if t.object == o})
        off = rng.integers(K)
        out.update({(o, seeds[i]): (j + off) % K for j, i in enumerate(rng.permutation(len(seeds)))})
    return np.array([out[(t.object, t.seed)] for t in pool])


def job(a):
    root, family, rep, f, g = a
    torch.set_num_threads(1)
    trees, emb = load(root, family)
    pool = [t for t in trees if t.fold != "test"]
    fo = fold_of(pool, rep)
    held, rest = [t for t, x in zip(pool, fo) if x == f], [t for t, x in zip(pool, fo) if x != f]
    if g >= 0:
        return a, train(tensors(rest, emb, family), [tensors(held, emb, family)], GRID[g])[0][0]
    # the repository's vision-only methods on the same folds: B6' and Ours-vision (A9)
    starts = sorted({(t.object, t.seed) for t in rest})
    pick = np.random.default_rng(3000 + rep * K + f).permutation(len(starts))[:round(len(starts) * 0.2)]
    cs = {starts[i] for i in pick}
    cal, tr = [t for t in rest if (t.object, t.seed) in cs], [t for t in rest if (t.object, t.seed) not in cs]
    V1 = P.ImageValueModel(emb).fit(tr, cal)
    tau, _ = tune(cal, lambda q: P.v_threshold(V1, q), TAUS, C)
    pol = {"B6' image threshold": P.v_threshold(V1, tau),
           "Ours-vision (A9)": P.BeliefPlanner(P.ObservationModel(FAMILIES[family]).fit(tr), P.ImageDifficultyHead(emb).fit(tr, cal), C),
           "never ask": P.never_ask, "ask after 2": P.ask_after(2)}
    return a, {n: np.array([rollout(t, p, C)["reward"] for t in held]) for n, p in pol.items()}


def cv(a):
    jobs = [(a.trees, a.family, r, f, g) for g in range(-1, len(GRID)) for r in range(a.repeats) for f in range(K)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = {x[2:]: y for x, y in ex.map(job, jobs)}
    folds = [(r, f) for r in range(a.repeats) for f in range(K)]
    L = [np.stack([res[(r, f, g)] for g in range(len(GRID))]) for r, f in folds]          # (settings, checkpoints, held)
    M = np.concatenate(L, -1).mean(-1)
    best = lambda m: tuple(int(i) for i in np.unravel_index(np.argmax(m), m.shape))
    g, e = best(M)
    base = {n: np.concatenate([res[(r, f, -1)][n] for r, f in folds]) for n in res[(0, 0, -1)]}
    mem = np.array([c["memory"] for c in GRID])

    def honest(sel):          # choose on the other folds of the repeat, score on the fold left out
        out = []
        for i, (r, f) in enumerate(folds):
            m = np.concatenate([L[j] for j, (r2, f2) in enumerate(folds) if r2 == r and f2 != f], -1).mean(-1)
            m[~sel] = -99
            gi, ei = best(m)
            out.append(L[i][gi, ei])
        return np.concatenate(out)
    rows = {"camera LSTM": honest(mem), "no memory": honest(~mem), **base}
    rng = np.random.default_rng(0)
    n = len(base["never ask"]) // a.repeats
    gm, em = best(np.where(mem[:, None], M, -99))
    gn, en = best(np.where(~mem[:, None], M, -99))
    out = {"n_starts": n, "repeats": a.repeats, "lstm": {"g": gm, "cfg": GRID[gm], "epochs": (em + 1) * EVERY, "cv": float(M[gm, em])},
           "no_memory": {"g": gn, "cfg": GRID[gn], "epochs": (en + 1) * EVERY, "cv": float(M[gn, en])},
           "out_of_fold": {k: float(v.mean()) for k, v in rows.items()},
           "lstm_minus_by_repeat": {k: [[round(float(d.mean()), 2)] + [round(x, 2) for x in boot_ci(d, rng)] for d in
                                        (rows["camera LSTM"] - v).reshape(a.repeats, -1)] for k, v in rows.items() if k != "camera LSTM"},
           "curve_lstm": M[gm].round(3).tolist(), "best_per_setting": [[GRID[i], round(float(M[i].max()), 3)] for i in range(len(GRID))]}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cv.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "best_per_setting"}, indent=1))


def final(a):
    ch = json.loads((a.out / "cv.json").read_text())
    trees, emb = load(a.trees, a.family)
    pool, te = [t for t in trees if t.fold != "test"], [t for t in trees if t.fold == "test"]
    dp, dt = tensors(pool, emb, a.family), tensors(te, emb, a.family)
    grp, rng, out, R = np.array([group(t) for t in te]), np.random.default_rng(0), {}, {}
    for name in ("lstm", "no_memory"):
        c, run = ch[name], None
        if a.wandb:
            import wandb
            run = wandb.init(project="help-your-robot", name=f"{a.wandb}-{name}", reinit=True,
                             config={**c["cfg"], "family": a.family, "chosen_epochs": c["epochs"], "chosen_on": "train+cal folds, never test"})
        log = lambda ep, r: run.log({"epoch": ep, "train_reward": r[0].mean(), "test_reward": r[1].mean(),
                                     **{f"test/{g}": r[1][grp == g].mean() for g in sorted(set(grp))}}) if run else None
        (tr, tc), _, _ = train(dp, [dp, dt], c["cfg"], on_eval=log)
        i = c["epochs"] // EVERY - 1
        R[name] = tc[i]
        out[name] = {"cfg": c["cfg"], "epochs": c["epochs"], "train": float(tr[i].mean()), "test": float(tc[i].mean()), "ci": boot_ci(tc[i], rng),
                     "by_group": {g: float(tc[i][grp == g].mean()) for g in sorted(set(grp))},
                     "train_curve": tr.mean(1).round(2).tolist(), "test_curve": tc.mean(1).round(2).tolist()}
        if run:
            run.summary["test_reward_at_chosen_epoch"] = out[name]["test"]
            out[name]["url"] = run.url
            run.finish()
    # the repository's vision-only methods, fit as in help_eval.py, for paired differences
    trn, cal = [t for t in trees if t.fold == "train"], [t for t in trees if t.fold == "cal"]
    V1 = P.ImageValueModel(emb).fit(trn, cal)
    tau, _ = tune(cal, lambda q: P.v_threshold(V1, q), TAUS, C)
    pol = {"B6'": P.v_threshold(V1, tau), "A9": P.BeliefPlanner(P.ObservationModel(FAMILIES[a.family]).fit(trn),
                                                                P.ImageDifficultyHead(emb).fit(trn, cal), C), "never": P.never_ask}
    for n, p in pol.items():
        r = np.array([rollout(t, p, C)["reward"] for t in te])
        out[n] = {"test": float(r.mean()), "lstm_minus": float((R["lstm"] - r).mean()), "ci": boot_ci(R["lstm"] - r, rng)}
    d = R["lstm"] - R["no_memory"]
    out["lstm_minus_no_memory"] = {"diff": float(d.mean()), "ci": boot_ci(d, rng)}
    (a.out / "final.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def check(a):
    """The tensor scoring equals trees.rollout: never ask, ask after 1, and a fixed arbitrary rule."""
    trees, emb = load(a.trees, a.family)
    d, acts = tensors(trees, emb, a.family), FAMILIES[a.family]["actions"]
    for rule in (lambda p: 0 if not p else 1, lambda p: 2 if p else 0, lambda p: 2 if p == (0, 1) else 0):
        pr = torch.zeros(len(trees), 7, 3)
        for j, p in enumerate(PATHS):
            pr[:, j, rule(p)] = 1
        pol = lambda v: (acts + ("ask",))[rule(tuple(acts.index(x) for x in v["path"]))]
        ref = np.array([rollout(t, pol, C)["reward"] for t in trees])
        print("max difference to rollout", float(np.abs(greedy(pr, d) - ref).max()), "mean", float(ref.mean()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("check", "cv", "final"))
    p.add_argument("--trees", type=Path, required=True)
    p.add_argument("--family", choices=("expert", "pi05"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--wandb", default="")
    a = p.parse_args()
    {"check": check, "cv": cv, "final": final}[a.stage](a)
