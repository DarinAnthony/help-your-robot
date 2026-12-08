"""camera_lstm.py's double Q-learning LSTM at larger sizes and many more epochs: every network of every fold in one batch.

    lstm_gpu.py --trees DIR --family expert|pi05 --out DIR --setting I [--epochs 5000]        one setting of GRID, one GPU

Same inputs (camera PCA, joints, gripper, attempt history, last action), folds, losses and dropout as camera_lstm.py.
Trained together: 2 repeats x 5 folds of the train + cal starts, plus one fit on all of them that is scored on test;
3 pairs of networks each. ``--family pi05`` uses GRID_PI05: ``inputs`` "vla" is what B14 reads (pi0.5's spread and backbone
features, attempt history), "cam" the camera LSTM's, "both" all of them. It adds one fit per training object with that
object left out, and scores ``beta``: an action is worth the networks' mean minus beta times their standard deviation, so
the policy asks where its networks disagree. Writes ``s<I>.npz``: ``cv`` (checkpoints, betas, repeats, pool), ``obj``,
``train`` and ``test`` (checkpoints, betas, trees), rewards per tree.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_lstm as L  # noqa: E402

GRID = [dict(n_pc=64, layers=l, hidden=h, lr=lr, memory=m) for (l, h, lr) in
        ((3, 256, 5e-4), (3, 256, 2e-3), (1, 256, 5e-4), (1, 128, 2e-3)) for m in (True, False)]
GRID_PI05 = [dict(inputs=i, n_pc=p, layers=l, hidden=h, lr=5e-4, memory=True) for i in ("vla", "cam", "both") for p in (16, 64)
             for l, h in ((1, 32), (1, 256), (3, 256))]
PAIRS, REPEATS, BATCH, BETAS = 3, 2, 64, (0.0, 1.0, 2.0)


class Nets(torch.nn.Module):
    """M independent networks (camera_lstm.Net with ``layers`` stacked cells), run level by level down the tree."""

    def __init__(self, M, n_in, H, layers, memory):
        super().__init__()
        u = lambda *s, k: torch.nn.Parameter((torch.rand(M, *s) * 2 - 1) / math.sqrt(k))
        self.wi, self.bi = u(n_in, H, k=n_in), u(1, H, k=n_in)
        self.W, self.b = torch.nn.ParameterList(u(2 * H, 4 * H, k=H) for _ in range(layers)), torch.nn.ParameterList(u(1, 4 * H, k=H) for _ in range(layers))
        self.wo, self.bo = u(H, 2, k=H), u(1, 2, k=H)
        self.H, self.memory = H, memory

    def forward(self, x, A):          # x (M, B, 7, F), A (M, B, 7, 2) -> returns of the 2 actions and ask
        M, B = x.shape[:2]
        drop = lambda t, p: torch.nn.functional.dropout(t, p, self.training)
        z = drop(torch.tanh(torch.baddbmm(self.bi, drop(x, 0.1).reshape(M, B * 7, -1), self.wi)), 0.3).view(M, B, 7, -1)
        out, st = [], None
        for lo, n in ((0, 1), (1, 2), (3, 4)):
            inp, new = z[:, :, lo:lo + n].reshape(M, B * n, -1), []
            for i, (W, b) in enumerate(zip(self.W, self.b)):
                if st is None or not self.memory:
                    h = c = torch.zeros(M, B * n, self.H)
                else:          # children 2i+1, 2i+2 start from their parent's state
                    h, c = (s.view(M, B, n // 2, -1).repeat_interleave(2, 2).view(M, B * n, -1) for s in st[i])
                g, j, f, o = torch.baddbmm(b, torch.cat([inp, h], -1), W).chunk(4, -1)
                c = torch.sigmoid(f) * c + torch.sigmoid(g) * torch.tanh(j)
                h = torch.sigmoid(o) * torch.tanh(c)
                new.append((h, c))
                inp = drop(h, 0.3)
            st = new
            out.append((5 * torch.baddbmm(self.bo, inp, self.wo)).view(M, B, n, 2))
        q = torch.cat(out, 2).masked_fill(~A, -1e9)
        return torch.cat([q, torch.full_like(q[..., :1], -L.C.c_help)], -1)


def returns(choice, d):
    """The value of every decision point (..., 7) when the action ``choice`` (..., 7) is taken there, and the actions' returns."""
    ask, v, qs = -L.C.c_help, [None] * 7, [None] * 7
    d = {k: d[k].expand(*choice.shape, 2) for k in ("R", "D")}
    for j in reversed(range(7)):
        q = torch.stack([d["R"][..., j, a] + (~d["D"][..., j, a]) * (v[2 * j + 1 + a] if j < 3 else ask) for a in (0, 1)], -1)
        qs[j] = q
        v[j] = torch.where(choice[..., j] == 2, torch.full_like(q[..., 0], ask), q.gather(-1, choice[..., j, None].clamp(max=1))[..., 0])
    return torch.stack(v, -1), torch.stack(qs, -2)


def main(a):
    torch.set_default_device("cuda")
    cfg = (GRID if a.family == "expert" else GRID_PI05)[a.setting]
    trees, emb = L.load(a.trees, a.family)
    pool, te = [t for t in trees if t.fold != "test"], [t for t in trees if t.fold == "test"]
    cpu = torch.device("cpu")
    with cpu:
        al = L.tensors(pool + te, emb, a.family)
    n, N = len(pool), len(trees)
    fits = [(r, f, L.fold_of(pool, r) != f) for r in range(REPEATS) for f in range(L.K)] 
    obj = np.array([t.object for t in pool])
    fits += [(-2, o, obj != o) for o in sorted(set(obj))] if a.family == "pi05" else []
    fits += [(-1, -1, np.ones(n, bool))]
    if a.family == "pi05":          # B14's inputs
        probe, acts, al2 = L.VLA.Probe(), L.FAMILIES["pi05"]["actions"], dict(al)
        al2["E"], al2["S"] = np.zeros((N, 7, 2048), np.float32), np.zeros((N, 7, 1), np.float32)
        for i, t in enumerate(pool + te):
            for j, p in enumerate(L.PATHS):
                if al["ok"][i, j]:
                    path = "".join(acts[k] for k in p)
                    al2["E"][i, j] = probe.get(t, path)
                    al2["S"][i, j] = np.log(L.VLA.spread_of(L.view(t, path)) + 1e-4)
        al["S"] = al["S"][..., 8:] if cfg["inputs"] == "vla" else al["S"]          # without the joints and gripper
    X = []
    for _, _, use in fits:          # PCA and scaling from each fit's own training starts
        idx = np.flatnonzero(use)
        with cpu:
            prep = lambda q: L.Prep({"E": q["E"][idx], "S": q["S"][idx], "ok": q["ok"][torch.tensor(idx)]}, cfg["n_pc"])(q)
            x = prep(al)
            if cfg.get("inputs", "cam") != "cam":
                x = torch.cat([x[..., cfg["n_pc"]:] if cfg["inputs"] == "vla" else x, prep(al2)], -1)
            X.append(x)
    X = torch.stack([x.cuda() for x in X])
    D = {k: al[k].cuda() for k in ("R", "D", "A", "ok")}
    torch.manual_seed(a.setting)
    starts = al["start"].cpu().numpy()[:n]
    own, fit_of = [], []          # networks 2p and 2p+1 are a pair: each trains on one half of the fit's starts
    for i, (_, _, use) in enumerate(fits):
        ids, inv = np.unique(starts, return_inverse=True)
        for p in range(PAIRS):
            half = (np.random.default_rng(p).permutation(len(ids)) % 2)[inv]
            for h in (0, 1):
                own.append(torch.tensor(np.flatnonzero(use & (half == h))))
                fit_of.append(i)
    M, fit_of = len(own), torch.tensor(fit_of)
    size = torch.tensor([len(o) for o in own])
    steps = max(1, int(size.float().mean().item() / BATCH))
    pad = torch.stack([torch.cat([o, o.new_zeros(N - len(o))]) for o in own])
    real = torch.arange(N)[None] < size[:, None]
    net = Nets(M, X.shape[-1], cfg["hidden"], cfg["layers"], cfg["memory"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.01, fused=True)
    pair, t0, hist, per = torch.arange(M) ^ 1, time.time(), {"cv": [], "obj": [], "train": [], "test": []}, None
    for ep in range(1, a.epochs + 1):
        order = pad.gather(1, torch.rand(M, N).masked_fill(~real, 2.0).argsort(1))          # each network's own starts, shuffled
        net.train()
        for s in range(steps):
            b = order[:, s * BATCH:(s + 1) * BATCH]
            x, d = X[fit_of[:, None], b], {k: v[b] for k, v in D.items()}
            with torch.no_grad():          # the partner picks the continuation (evaluation mode, as in camera_lstm.py)
                net.eval()
                inv = [p.data for p in net.parameters()]
                for p in net.parameters():
                    p.data = p.data[pair]
                pick = net(x, d["A"]).argmax(-1)
                for p, o in zip(net.parameters(), inv):
                    p.data = o
                net.train()
                target = returns(pick, d)[1]
            m = d["A"] & d["ok"][..., None]
            loss = ((((net(x, d["A"])[..., :2] - target) / 5) ** 2) * m).sum((1, 2, 3)) / m.sum((1, 2, 3))
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
        if ep % a.every == 0:
            net.eval()
            with torch.no_grad():
                q = torch.cat([net(X[fit_of, lo:lo + 256], D["A"][lo:lo + 256].expand(M, -1, -1, -1)) for lo in range(0, N, 256)], 1)
                q = q.view(len(fits), 2 * PAIRS, N, 7, 3)
                r = torch.stack([returns((q.mean(1) - be * q.std(1)).argmax(-1), D)[0][..., 0] for be in BETAS]).cpu().numpy()  # (betas, fits, trees)
            cv, ob = np.zeros((len(BETAS), REPEATS, n), np.float32), np.zeros((len(BETAS), n), np.float32)
            for i, (rep, _, use) in enumerate(fits[:-1]):
                if rep >= 0:
                    cv[:, rep, ~use] = r[:, i, :n][:, ~use]
                else:
                    ob[:, ~use] = r[:, i, :n][:, ~use]
            for k, v in (("cv", cv), ("obj", ob), ("train", r[:, -1, :n]), ("test", r[:, -1, n:])):
                hist[k].append(v.astype(np.float32))
            if ep % (10 * a.every) == 0 or ep == a.every:
                print(f"{cfg} epoch {ep}: train {r[0, -1, :n].mean():.2f} held-out starts {cv.mean((1, 2)).round(2)} objects {ob.mean(1).round(2)}, {time.time() - t0:.0f}s", flush=True)
                a.out.mkdir(parents=True, exist_ok=True)
                np.savez(a.out / f"s{a.setting}.npz", cfg=json.dumps(cfg), every=a.every, steps=steps, **{k: np.stack(v) for k, v in hist.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trees", type=Path, required=True)
    p.add_argument("--family", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--setting", type=int, required=True)
    p.add_argument("--epochs", type=int, default=5000)
    p.add_argument("--every", type=int, default=20)
    main(p.parse_args())
