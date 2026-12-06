"""Help policies that use pi0.5's own uncertainty (report §5.1): chunk spread and an internals probe.

Every decision point of a pi0.5 tree (``scripts/pi05_rollouts.py trees --samples N`` against a ``--features`` server)
records the spread of N sampled chunks (node state ``spread``) and the backbone's pooled prefix features (the tree's
frame archive, ``<path or root>/features``, 2048 numbers).

- ``SignalModel``: P(success of the default continuation | signal, attempt index), Platt-scaled on cal. ``kind`` is
  ``spread`` (log spread: logistic regression), ``probe`` (PCA of the features: a bootstrap MLP ensemble, PCA size and
  penalty by cal likelihood, as SAFE does) or ``both``.
- ``attach_scores``: writes a model's out-of-fold score at every node into ``state["spread"][key]``, so the belief
  planner's observation model can bin it (``ObservationModel(spread_key=key, spread_bins=3)``).
- ``ScorePrior``: the start-state prior from the images (A9's head), updated with the root's score bin: Ours-VLA's prior.
- ``raw_threshold`` (B11), ``conformal_tau`` (B12) and ``FittedQ`` features with the VLA scores (B9').

None of these see the object's identity, size, mass or pose.
"""

from __future__ import annotations

import numpy as np

from helpsim.help.models import MLP, Logistic, Platt
from helpsim.help.policies import PCA, proprio_history
from helpsim.help.trees import DIFFICULTIES, MAX_ATTEMPTS, Tree, decision_points, default_action, default_success, view

SPREAD_KEY = "arm_std_exec"


def normalize_spread(trees: list[Tree]) -> None:
    """pi0.5 shelf trees keep the spread next to the node's state; the observation model reads it from the state."""
    for t in trees:
        for n in t.nodes.values():
            if "spread" in n and isinstance(n.get("state"), dict):
                n["state"]["spread"] = n.pop("spread")


def has_signals(trees: list[Tree]) -> bool:
    return any((n.get("state") or {}).get("spread") for t in trees for n in t.nodes.values())


class Probe:
    """The backbone features of each decision point, read from the trees' frame archives (cached per tree)."""

    def __init__(self):
        self._cache = {}

    def get(self, tree: Tree, path: str) -> np.ndarray | None:
        if tree.key not in self._cache:
            z = np.load(tree.frames) if tree.frames else {}
            self._cache[tree.key] = {k[:-len("/features")]: np.asarray(z[k], np.float32)
                                     for k in getattr(z, "files", []) if k.endswith("/features")}
        return self._cache[tree.key].get(path or "root")

    def has(self, trees: list[Tree]) -> bool:
        return any(self.get(t, "") is not None for t in trees[:20])


def spread_of(v: dict) -> float | None:
    return ((v["state"].get("spread") or {}).get(SPREAD_KEY))


class SignalModel:
    def __init__(self, kind: str, probe: Probe | None = None, pc_grid: tuple = (8, 16, 32, 64),
                 l2_grid: tuple = (1.0, 3.0, 10.0, 30.0, 100.0), members: int = 5, hidden: int = 32):
        assert kind in ("spread", "probe", "both")
        self.kind, self.probe, self.pc_grid, self.l2_grid = kind, probe, pc_grid, l2_grid
        self.members, self.hidden = members, hidden
        self.cache = {}

    def _parts(self, v):
        k = np.eye(MAX_ATTEMPTS)[v["k"]]
        s = spread_of(v)
        sp = np.array([np.log(s + 1e-4) if s is not None else self.s_fill])
        f = self.probe.get(v["tree"], v["path"]) if self.kind != "spread" else None
        return k, sp, f

    def _raw(self, trees):
        K, S, F, y = [], [], [], []
        for t, path, v in decision_points(trees):
            k, sp, f = self._parts(v)
            if self.kind != "spread" and f is None:
                continue
            K.append(k), S.append(sp), F.append(f), y.append(default_success(t, path))
        return np.array(K), np.array(S), (np.array(F) if self.kind != "spread" else None), np.array(y, int)

    def _x(self, K, S, Z):
        if self.kind == "spread":
            return np.c_[S, K]
        return np.c_[Z, K] if self.kind == "probe" else np.c_[Z, S, K]

    @staticmethod
    def _ens(models, X):
        return np.mean([m.predict_proba(X) for m in models], 0)

    def fit(self, train: list[Tree], cal: list[Tree], fixed: tuple | None = None) -> "SignalModel":
        vals = [np.log(s + 1e-4) for _, _, v in decision_points(train) if (s := spread_of(v)) is not None]
        self.s_fill = float(np.median(vals)) if vals else 0.0
        K, S, F, y = self._raw(train)
        Kc, Sc, Fc, yc = self._raw(cal)
        self.cal_trees = cal
        if self.kind == "spread":
            self.lr = Logistic(1.0).fit(self._x(K, S, None), y, 2)
            self.platt = Platt().fit(self.lr.predict_proba(self._x(Kc, Sc, None))[:, 1], yc)
            return self
        self.pca = PCA(max(self.pc_grid)).fit(F)
        Z, Zc = self.pca(F), self.pca(Fc)
        rng = np.random.default_rng(0)
        boots = [rng.integers(0, len(y), len(y)) for _ in range(self.members)]
        grid = [fixed] if fixed else [(n, l2) for n in self.pc_grid for l2 in self.l2_grid]
        best, self.nll = None, {}
        for n_pc, l2 in grid:
            X, Xc = self._x(K, S, Z[:, :n_pc]), self._x(Kc, Sc, Zc[:, :n_pc])
            models = [MLP(self.hidden, l2, seed=i).fit(X[b], y[b]) for i, b in enumerate(boots)]
            p = np.clip(self._ens(models, Xc), 1e-6, 1 - 1e-6)
            self.nll[(n_pc, l2)] = nll = float(-(yc * np.log(p) + (1 - yc) * np.log(1 - p)).mean())
            if best is None or nll < best[0]:
                best = (nll, n_pc, l2, models, p)
        _, self.n_pc, self.l2, self.models, p = best
        self.platt = Platt().fit(p, yc)
        return self

    def clone_fit(self, train: list[Tree]) -> "SignalModel":
        """Refit on other trees with the selected hyperparameters (for out-of-fold scores)."""
        m = SignalModel(self.kind, self.probe, members=self.members, hidden=self.hidden)
        return m.fit(train, self.cal_trees, fixed=None if self.kind == "spread" else (self.n_pc, self.l2))

    def __call__(self, v: dict) -> float:
        key = (v["tree"].key, v["path"])
        if key not in self.cache:
            k, sp, f = self._parts(v)
            if self.kind == "spread":
                p = self.lr.predict_proba(self._x(k[None], sp[None], None))[:, 1]
            elif f is None:
                p = np.array([0.5])
            else:
                p = self._ens(self.models, self._x(k[None], sp[None], self.pca(f)[:, :self.n_pc]))
            self.cache[key] = float(self.platt(p)[0])
        return self.cache[key]


def attach_scores(model: SignalModel, train: list[Tree], others: list[Tree], key: str, folds: int = 5) -> None:
    """``state["spread"][key]`` at every decision node: out-of-fold on train (refit on the other folds), the model's
    own score elsewhere. Root nodes too, for ``ScorePrior``."""
    starts = sorted({(t.object, t.seed) for t in train})
    order = np.random.default_rng(0).permutation(len(starts))
    fold_of = {starts[i]: j % folds for j, i in enumerate(order)}
    for f in range(folds):
        m = model.clone_fit([t for t in train if fold_of[(t.object, t.seed)] != f])
        _write(m, [t for t in train if fold_of[(t.object, t.seed)] == f], key)
    _write(model, others, key)


def _write(m, trees, key):
    for t in trees:
        for path, n in t.nodes.items():
            if len(path) < MAX_ATTEMPTS and not t.terminal(n["outcome"]):
                n["state"].setdefault("spread", {})[key] = m(view(t, path))


class ScorePrior:
    """P(d | start images, root score bin) ∝ P(d | images) P(bin | d), the second counted on train (smoothed)."""

    def __init__(self, image_head, key: str, thresholds: np.ndarray, alpha: float = 1.0):
        self.head, self.key, self.thr, self.alpha = image_head, key, np.asarray(thresholds), alpha

    def _bin(self, tree: Tree) -> int | None:
        s = (tree.nodes[""]["state"].get("spread") or {}).get(self.key)
        return None if s is None else int(np.searchsorted(self.thr, s))

    def fit(self, train: list[Tree]) -> "ScorePrior":
        n = np.full((len(DIFFICULTIES), len(self.thr) + 1), self.alpha)
        for t in train:
            b = self._bin(t)
            if b is not None:
                n[DIFFICULTIES.index(t.difficulty), b] += 1
        self.lik = n / n.sum(1, keepdims=True)
        return self

    def __call__(self, tree: Tree) -> np.ndarray:
        p = np.asarray(self.head(tree), float)
        b = self._bin(tree)
        if b is not None:
            p = p * self.lik[:, b]
        return p / p.sum()


def raw_threshold(tau: float):
    """B11: ask before an attempt if pi0.5's spread is above tau (no learned model)."""
    def policy(v):
        s = spread_of(v)
        return "ask" if s is not None and s > tau else default_action(v)
    return policy


def spread_grid(cal: list[Tree], n: int = 41) -> list[float]:
    vals = [s for _, _, v in decision_points(cal) if (s := spread_of(v)) is not None]
    return list(np.quantile(vals, np.linspace(0, 1, n))) + [np.inf] if vals else [np.inf]


def conformal_tau(model, cal: list[Tree], eps: float) -> float:
    """B12: the smallest tau such that, on cal decision points with score >= tau, at most a fraction eps of the
    default continuations fail (KnowNo / SAFE-style split calibration). Asking whenever the score is below tau."""
    pts = sorted(((model(v), default_success(t, p)) for t, p, v in decision_points(cal)), key=lambda x: -x[0])
    tau, fails = 1.0 + 1e-9, 0
    for i, (s, ok) in enumerate(pts, 1):
        fails += not ok
        if fails / i <= eps:
            tau = s
    return float(tau)


def vla_features(models: dict):
    """B9': the robot's own state and history plus the VLA scores (replaces the hand features in FittedQ)."""
    return lambda v: np.r_[proprio_history(v), [m(v) for m in models.values()]]
