"""The checks HANDOFF.md asks for on the pi0.5-signal baselines (T1, T3-T9), default costs.

    vla_checks.py --trees <pi05 trees> --results <help_eval.py --out of the same trees> --out DIR
    vla_checks.py --drawer <pi05 drawer runs> --out DIR

Shelf: AUROC of each spread field, the probe with shuffled labels, how often B12's attempts fail, B14 against B10 and B13,
Ours-VLA with 2 score bins instead of 3; ``predictors.png`` (T7) and ``success_vs_failures_vla.png`` (T8, from results.json).
Drawer: B10-B12 on the spread (T9). Fit on train, tuned on cal; nothing is chosen on test. Writes ``vla_checks.json``.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import help_eval as H  # noqa: E402
from helpsim.help import policies as P, vla as VLA  # noqa: E402
from helpsim.help.trees import (FAMILIES, Costs, assign_folds, decision_points, default_success, load_drawer_trees,  # noqa: E402
                                load_trees, rollout)

C = Costs()


def quality(m, test):
    pts = list(decision_points(test))
    return H.calibration_metrics(np.array([default_success(t, p) for t, p, _ in pts], int), np.array([m(v) for _, _, v in pts]))


def spread_fields(tr, cal, te, keys):
    out, keep = {}, VLA.SPREAD_KEY
    for k in keys:
        VLA.SPREAD_KEY = k
        m = VLA.SignalModel("spread").fit(tr, cal)
        q, qc = quality(m, te), quality(m, cal)
        out[k] = {"test_auroc": q["auroc"], "test_ece": q["ece"], "cal_nll": qc["nll"]}
    VLA.SPREAD_KEY = keep
    return out


class Shuffled(VLA.SignalModel):
    seed = 0

    def _raw(self, trees):
        *x, y = super()._raw(trees)
        return (*x, np.random.default_rng(self.seed).permutation(y))


def tried(m, tau, te):
    """The decision points B12 would try at, and how often the default continuation from there fails."""
    y = [default_success(t, p) for t, p, v in decision_points(te) if m(v) >= tau]
    return {"tau": tau, "n_try": len(y), "fail_rate": float(1 - np.mean(y)) if y else None}


def thresholds(models, main, cal):
    tuned = {n: H.tune(cal, lambda q: P.v_threshold(m, q), H.TAUS, C)[0] for n, m in models.items()}
    pol = {n: P.v_threshold(m, tuned[n]) for n, m in models.items()}
    raw = H.tune(cal, VLA.raw_threshold, VLA.spread_grid(cal), C)[0]
    pol["B11"] = VLA.raw_threshold(raw)
    eps = {e: VLA.conformal_tau(main, cal, e) for e in (0.1, 0.2)}
    return pol | {f"B12 (eps={e})": P.v_threshold(main, t) for e, t in eps.items()}, eps


def rows(pol, te, ref):
    rng, R = np.random.default_rng(0), {n: np.array([rollout(t, p, C)["reward"] for t in te]) for n, p in pol.items()}
    return {n: {"reward": float(r.mean()), "ci": H.boot_ci(r, rng), f"{ref}_minus": float((R[ref] - r).mean()),
                "minus_ci": H.boot_ci(R[ref] - r, rng)} for n, r in R.items()}


def predictors_png(models, te, out, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(models), figsize=(2.7 * len(models), 3.3), facecolor=H.SURFACE, sharey=True)
    q = {n: quality(m, te) for n, m in models.items()}
    top = max(max(r[0] for r in s["reliability"]) for s in q.values())
    top = min(1.0, max(top, max(max(r[1] for r in s["reliability"]) for s in q.values())) * 1.1)
    for ax, (n, s) in zip(axes, q.items()):
        H._style(ax)
        ax.plot([0, top], [0, top], color=H.INK2, linewidth=1, linestyle=(0, (3, 3)))
        x, y, k = np.array(s["reliability"]).T
        ax.plot(x, y, color=H.SERIES[0], linewidth=1.5, zorder=3)
        ax.scatter(x, y, s=14 + 90 * k / k.max(), color=H.SERIES[0], edgecolor=H.SURFACE, linewidth=1.5, zorder=4)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_title(f"{n}\nAUROC {s['auroc']:.2f}, ECE {s['ece']:.3f}", color=H.INK, fontsize=9.5, loc="left")
        ax.set_xlabel("predicted P(success)", color=H.INK, fontsize=9)
    axes[0].set_ylabel("observed success rate", color=H.INK, fontsize=9)
    fig.suptitle(f"Success predictors on every test decision point ({name}); dot area = number of points", color=H.INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "predictors.png", dpi=160)
    return {n: {k: s[k] for k in ("n", "base_rate", "auroc", "ece") if k in s} for n, s in q.items()}


def success_vs_failures(costs, out, name):
    """T8. Every episode the robot does not finish ends in an ask, so help rate = 1 - success and the planned plot of one
    against the other is a straight line. The methods differ in how many failed attempts they spend per success."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 4.6), facecolor=H.SURFACE)
    H._style(ax)
    for color, (m, lab), mk in zip(H.SERIES + ["#7a5cc9"], ((H.OURS_VLA, "Ours-VLA (belief planner, spread + probe)"), (H.B14, "B14 spread + probe threshold"),
                                                           ("B13 probe threshold", "B13 probe threshold"), ("B10 learned spread threshold", "B10 spread threshold"),
                                                           ("B6' V1_k threshold (images)", "B6' image threshold")), "osD^v"):
        pts = [(costs[f"{H.DEFAULT[0]},{c}"]["methods"][m], c) for c in H.C_FAIL]
        ax.plot([s["fails"] for s, _ in pts], [s["success"] for s, _ in pts], color=color, linewidth=1.5, marker=mk, markersize=8,
                markerfacecolor=color if m == H.OURS_VLA else "none", markeredgewidth=1.6, label=lab)
        if m == H.OURS_VLA:
            for s, c in pts:
                ax.annotate(f"c_fail {c:g}", (s["fails"], s["success"]), textcoords="offset points", xytext=(7, -11), fontsize=8, color=H.INK2)
    ax.set_xlim(left=-0.05)
    ax.set_ylim(0, 0.15)
    ax.set_xlabel("failed attempts per episode", color=H.INK, fontsize=10)
    ax.set_ylabel("autonomous success rate (= 1 - help rate)", color=H.INK, fontsize=10)
    ax.set_title(f"Success vs. failed attempts as a failure gets more expensive ({name})", color=H.INK, fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=H.INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "success_vs_failures_vla.png", dpi=160)


p = argparse.ArgumentParser()
p.add_argument("--trees", type=Path)
p.add_argument("--results", type=Path)
p.add_argument("--drawer", type=Path)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
trees = load_drawer_trees(a.drawer, "pi05_drawer_*") if a.drawer else load_trees(a.trees, "pi05")
if not a.drawer:
    VLA.normalize_spread(trees)
assign_folds(trees, seed=0)
tr, cal, te = ([t for t in trees if t.fold == f] for f in ("train", "cal", "test"))
keys = ["arm_std_exec", "arm_std_chunk", "grip_std_exec"] + (["base_std_exec"] if a.drawer else [])
out = {"folds": [len(tr), len(cal), len(te)], "spread_fields": spread_fields(tr, cal, te, keys)}
if a.drawer:
    m = VLA.SignalModel("spread").fit(tr, cal)
    pol, eps = thresholds({"B10": m}, m, cal)
    out |= {"rows": rows(pol | {"B1 never ask": P.never_ask, "B2 always ask": P.always_ask}, te, "B10"), "B12_on_test": {e: tried(m, t, te) for e, t in eps.items()}}
else:
    emb, spec = P.Embeddings(a.trees / "dinov2_vits14.npz"), FAMILIES["pi05"]
    head = P.ImageDifficultyHead(emb).fit(tr, cal)
    vla = H.vla_setup(tr, cal, te, spec, head)
    M = vla["M"]
    shuffled = []
    for Shuffled.seed in range(10):
        shuffled.append(quality(Shuffled("probe", M["probe"].probe).fit(tr, cal, fixed=(M["probe"].n_pc, M["probe"].l2)), te)["auroc"])
    pol, eps = thresholds({"B10": M["spread"], "B13": M["probe"], "B14": M["both"]}, vla["main"], cal)
    two = P.ObservationModel(spec, spread_key="p_vla", spread_bins=2).fit(tr)
    pol |= {"Ours-VLA, 3 bins": P.BeliefPlanner(vla["obs"], vla["prior"], C), "Ours-VLA, 2 bins": P.BeliefPlanner(two, vla["prior"], C),
            "Ours-VLA, 3 bins, root score not in the prior": P.BeliefPlanner(vla["obs"], vla["prior"].head, C)}
    out |= {"rows": rows(pol, te, "B14"), "probe_shuffled_labels_auroc": shuffled, "B12_on_test": {e: tried(vla["main"], t, te) for e, t in eps.items()},
            "predictors": predictors_png({"V0 (object facts)": P.ValueModel().fit(tr, cal), "V1 (images)": P.ImageValueModel(emb).fit(tr, cal),
                                          "pi0.5 spread": M["spread"], "pi0.5 probe": M["probe"], "spread + probe": M["both"]}, te, a.out, a.trees.name)}
    success_vs_failures(json.loads((a.results / "results.json").read_text())["costs"], a.out, a.trees.name)
(a.out / "vla_checks.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
