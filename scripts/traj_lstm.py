"""The camera LSTM reading the whole trajectory: every second of every attempt, not only the decision points.

    traj_lstm.py --traj DIR --out DIR --setting I [--epochs 400]        one setting of GRID, one GPU

Data: the re-recorded expert trees (collect_traj.py, embed_traj.py). One LSTM reads an episode as one sequence, its state
carried from attempt to attempt. Each second of an attempt is a step: both cameras (PCA of DINOv2) and the robot's own
readings at 5 Hz (joints, joint targets minus joints, gripper opening and command, gripper-tip position). The decision
point is the step after it, with camera_lstm.py's inputs. The object's pose and the script's phase are never used.
``traj=False`` drops the steps between decision points; ``memory=False`` resets the state at every attempt.
Double Q-learning, folds, test fit and output format as in lstm_gpu.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_lstm as L  # noqa: E402
from lstm_gpu import PAIRS, REPEATS, returns  # noqa: E402

GRID = [dict(traj=t, memory=m, lr=lr, n_pc=128, hidden=256) for lr in (2e-3, 5e-4) for t in (True, False) for m in (True, False)]
BATCH, HZ = 64, 15
SUB = (-10, -5, 0)          # ticks before each frame at which the robot's readings are taken (5 Hz)


def sequences(trees, root):
    """Per tree and decision point, the steps of the attempt that led there: frame embeddings and robot readings."""
    acts, out = L.FAMILIES["expert"]["actions"], []
    for t in trees:
        d = Path(t.frames).parent
        z, e = np.load(d / f"traj_{t.seed:05d}.npz"), np.load(d / f"emb_{t.seed:05d}.npz")
        r = {k: z[f"rows/{k}"] for k in ("arm_qpos", "arm_target", "gripper_pos", "gripper_ctrl", "tcp_pos")}
        P = np.c_[r["arm_qpos"], (r["arm_target"] - r["arm_qpos"]) * 10, r["gripper_pos"], r["gripper_ctrl"] / 255, r["tcp_pos"]]
        span, prev = {}, 0
        for n in t.nodes.values():          # depth first: an attempt's ticks follow the node recorded before it
            assert n["tick"] >= prev
            span[n["path"]], prev = (prev, n["tick"]), n["tick"]
        for j, p in enumerate(L.PATHS):
            path = "".join(acts[a] for a in p)
            if not p or path not in span:
                out.append((np.zeros((0, 1536), np.float16), np.zeros((0, P.shape[1] * len(SUB)), np.float32)))
                continue
            lo, hi = span[path]
            f = np.flatnonzero((e["tick"] >= lo) & (e["tick"] < hi))
            k = e["tick"][f]
            out.append((e["emb"][f].reshape(len(f), 1536), np.concatenate([P[np.clip(k + s, lo, hi - 1)] for s in SUB], 1).astype(np.float32)))
    return out


class Nets(torch.nn.Module):
    def __init__(self, M, n_step, n_dec, H, memory):
        super().__init__()
        u = lambda *s, k: torch.nn.Parameter((torch.rand(M, *s) * 2 - 1) / k ** 0.5)
        self.ws, self.bs, self.wd, self.bd = u(n_step, H, k=n_step), u(1, H, k=n_step), u(n_dec, H, k=n_dec), u(1, H, k=n_dec)
        self.W, self.b, self.wo, self.bo = u(2 * H, 4 * H, k=H), u(1, 4 * H, k=H), u(H, 2, k=H), u(1, 2, k=H)
        self.H, self.memory = H, memory

    def cell(self, x, h, c):
        i, j, f, o = torch.baddbmm(self.b, torch.cat([x, h], -1), self.W).chunk(4, -1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(j)
        return torch.sigmoid(o) * torch.tanh(c), c

    def forward(self, s, mask, x, A):          # s (M, B, 7, T, F), mask (M, B, 7, T), x (M, B, 7, G)
        M, B, _, T = mask.shape
        drop = lambda t, p: torch.nn.functional.dropout(t, p, self.training)
        emb = lambda t, w, b: drop(torch.tanh(torch.baddbmm(b, drop(t, 0.1).reshape(M, -1, t.shape[-1]), w)), 0.3).view(*t.shape[:-1], -1)
        x, s, out, h = emb(x, self.wd, self.bd), emb(s, self.ws, self.bs) if T else None, [], None
        for lo, n in ((0, 1), (1, 2), (3, 4)):
            if h is None or not self.memory:
                h = c = torch.zeros(M, B * n, self.H)
            else:
                h, c = (v.view(M, B, n // 2, -1).repeat_interleave(2, 2).view(M, B * n, -1) for v in (h, c))
            for t in range(T if lo else 0):
                h2, c2 = self.cell(s[:, :, lo:lo + n, t].reshape(M, B * n, -1), h, c)
                m = mask[:, :, lo:lo + n, t].reshape(M, B * n, 1)
                h, c = torch.where(m, h2, h), torch.where(m, c2, c)
            h, c = self.cell(x[:, :, lo:lo + n].reshape(M, B * n, -1), h, c)
            out.append((5 * torch.baddbmm(self.bo, drop(h, 0.3), self.wo)).view(M, B, n, 2))
        q = torch.cat(out, 2).masked_fill(~A, -1e9)
        return torch.cat([q, torch.full_like(q[..., :1], -L.C.c_help)], -1)


def main(a):
    cfg, t0 = GRID[a.setting], time.time()
    trees, emb = L.load(a.traj, "expert")
    pool, te = [t for t in trees if t.fold != "test"], [t for t in trees if t.fold == "test"]
    al, n, N = L.tensors(pool + te, emb, "expert"), len(pool), len(trees)
    fits = [(r, f, L.fold_of(pool, r) != f) for r in range(REPEATS) for f in range(L.K)] + [(-1, -1, np.ones(n, bool))]
    seq = sequences(pool + te, a.traj)
    size = np.array([len(s[0]) for s in seq])
    T = int(size.max()) if cfg["traj"] else 0
    print(f"{len(pool)} train + cal, {len(te)} test; seconds per attempt: median {np.median(size[size > 0])}, longest {size.max()}", flush=True)
    owner, where = np.repeat(np.arange(len(seq)), size), np.concatenate([T - m + np.arange(m) for m in size])          # right-aligned
    E, R = np.concatenate([s[0] for s in seq]).astype(np.float32), np.concatenate([s[1] for s in seq])
    X, S = [], []
    for _, _, use in fits:          # PCA and scaling from each fit's own training starts
        idx = np.flatnonzero(use)
        prep = L.Prep({"E": al["E"][idx], "S": al["S"][idx], "ok": al["ok"][torch.tensor(idx)]}, cfg["n_pc"])
        X.append(prep(al).cuda())
        if T:
            mine = np.isin(owner // 7, idx)
            mu, sd = R[mine].mean(0), R[mine].std(0) + 1e-3
            v = np.concatenate([prep.pca(E) / np.sqrt(cfg["n_pc"] / 16), (R - mu) / sd], 1).clip(-6, 6).astype(np.float16)
            s = np.zeros((N * 7, T, v.shape[1]), np.float16)
            s[owner, where] = v
            S.append(torch.tensor(s.reshape(N, 7, T, -1)).cuda())
    torch.set_default_device("cuda")
    X, S = torch.stack(X), torch.stack(S) if T else torch.zeros(len(fits), N, 7, 0, 1)
    mask = torch.zeros(N * 7, T, dtype=torch.bool)
    if T:
        mask[torch.tensor(owner), torch.tensor(where)] = True
    mask = mask.view(N, 7, T)
    D = {k: al[k].cuda() for k in ("R", "D", "A", "ok")}
    torch.manual_seed(a.setting)
    starts, own, fit_of = al["start"].cpu().numpy()[:n], [], []
    ids, inv = np.unique(starts, return_inverse=True)
    for i, (_, _, use) in enumerate(fits):
        for p in range(PAIRS):
            half = (np.random.default_rng(p).permutation(len(ids)) % 2)[inv]
            for h in (0, 1):
                own.append(torch.tensor(np.flatnonzero(use & (half == h))))
                fit_of.append(i)
    M, fit_of, num = len(own), torch.tensor(fit_of), torch.tensor([len(o) for o in own])
    steps = max(1, int(num.float().mean().item() / BATCH))
    pad = torch.stack([torch.cat([o, o.new_zeros(N - len(o))]) for o in own])
    real = torch.arange(N)[None] < num[:, None]
    net = Nets(M, S.shape[-1], X.shape[-1], cfg["hidden"], cfg["memory"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.01, fused=True)
    pair, hist = torch.arange(M) ^ 1, {"cv": [], "train": [], "test": []}
    run = lambda b: net(S[fit_of[:, None], b].float(), mask[b], X[fit_of[:, None], b], D["A"][b])
    for ep in range(1, a.epochs + 1):
        order = pad.gather(1, torch.rand(M, N).masked_fill(~real, 2.0).argsort(1))
        for s in range(steps):
            b = order[:, s * BATCH:(s + 1) * BATCH]
            d = {k: v[b] for k, v in D.items()}
            with torch.no_grad():          # the partner network picks the continuation
                net.eval()
                keep = [p.data for p in net.parameters()]
                for p in net.parameters():
                    p.data = p.data[pair]
                target = returns(run(b).argmax(-1), d)[1]
                for p, o in zip(net.parameters(), keep):
                    p.data = o
                net.train()
            m = d["A"] & d["ok"][..., None]
            loss = ((((run(b)[..., :2] - target) / 5) ** 2) * m).sum((1, 2, 3)) / m.sum((1, 2, 3))
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
        if ep % a.every == 0:
            net.eval()
            with torch.no_grad():
                q = torch.cat([run(torch.arange(lo, min(N, lo + 128)).expand(M, -1)) for lo in range(0, N, 128)], 1)
                r = returns(q.view(len(fits), 2 * PAIRS, N, 7, 3).mean(1).argmax(-1), D)[0][..., 0].cpu().numpy()
            cv = np.zeros((REPEATS, n), np.float32)
            for i, (rep, _, use) in enumerate(fits[:-1]):
                cv[rep, ~use] = r[i, :n][~use]
            for k, v in (("cv", cv), ("train", r[-1, :n]), ("test", r[-1, n:])):
                hist[k].append(v.astype(np.float32))
            if ep % (5 * a.every) == 0 or ep == a.every:
                print(f"{cfg} epoch {ep}: train {r[-1, :n].mean():.2f} held-out {cv.mean():.2f} test {r[-1, n:].mean():.2f}, {time.time() - t0:.0f}s", flush=True)
                a.out.mkdir(parents=True, exist_ok=True)
                np.savez(a.out / f"s{a.setting}.npz", cfg=json.dumps(cfg), every=a.every, steps=steps, **{k: np.stack(v) for k, v in hist.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--traj", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--setting", type=int, required=True)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--every", type=int, default=10)
    main(p.parse_args())
