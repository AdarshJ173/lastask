"""Figures from the committed result CSVs (Phase 1, Phase 1b, LastAsk).

    python figs/make_figs.py
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from style import setup, save, SERIES, LABEL, TEXT, TEXT2

setup()
ORDER = ["bitcut", "passive", "grpo_sub", "es_sub", "grpo_full", "placebo"]


def med_curve(d, learner, K, kind="compressible"):
    x = d[(d.kind == kind) & (d.K == K) & (d.learner == learner)]
    g = x.groupby("checkpoint").greedy.median()
    return g.index.values, g.values


def calls_to(d, learner, K, thr=0.9):
    x = d[(d.kind == "compressible") & (d.K == K) & (d.learner == learner)]
    out = []
    for s, y in x.groupby("seed"):
        y = y.sort_values("checkpoint")
        hit = y[y.greedy >= thr]
        out.append(hit.checkpoint.iloc[0] if len(hit) else np.inf)
    out = np.array(out)
    return (np.median(out) if np.sum(np.isfinite(out)) >= 3 else np.inf), out


def fig_curves(d):
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.05), sharey=True)
    for ax, K in zip(axes, [4, 8, 16, 32]):
        for L in ORDER:
            x, y = med_curve(d, L, K)
            ax.plot(x, 100 * y, color=SERIES[L], lw=1.4 if L != "bitcut" else 2.0,
                    ls="--" if L == "placebo" else "-", label=LABEL[L])
        ax.axhline(90, color=TEXT2, lw=0.7, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 64, 256, 1024, 4096])
        ax.set_xticklabels(["16", "64", "256", "1k", "4k"])
        ax.set_title(f"K = {K}", color=TEXT)
        ax.set_xlabel("verifier calls")
    axes[0].set_ylabel("held-out greedy accuracy (%)")
    axes[0].set_ylim(0, 102)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False,
               handlelength=1.6, columnspacing=1.0)
    save(fig, "fig_p1b_curves")


def fig_calls(d):
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    Ks = [4, 8, 16, 32]
    offs = np.linspace(-0.27, 0.27, 5)
    for o, L in zip(offs, ORDER[:5]):
        for i, K in enumerate(Ks):
            m, _ = calls_to(d, L, K)
            if np.isfinite(m):
                ax.plot(i + o, m, "o", ms=5, color=SERIES[L], mec="white", mew=0.6)
            else:
                ax.plot(i + o, 6000, "^", ms=5, mfc="white", mec=SERIES[L], mew=1.1)
        ax.plot([], [], "o", color=SERIES[L], label=LABEL[L])
    ax.axhline(4096, color=TEXT2, lw=0.7, ls=":")
    ax.text(-0.45, 4096, "budget", va="top", ha="left", fontsize=6.5, color=TEXT2)
    ax.set_yscale("log", base=2)
    ax.set_yticks([16, 64, 256, 1024, 4096])
    ax.set_yticklabels(["16", "64", "256", "1k", "4k"])
    ax.set_ylim(12, 9000)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"K={k}" for k in Ks])
    ax.set_ylabel("median calls to 90% (log)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False,
              fontsize=6.5, handletextpad=0.2, columnspacing=0.8)
    ax.text(0.99, 0.02, "open triangle: not reached in 4,096 calls", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6, color=TEXT2)
    save(fig, "fig_p1b_calls")


def fig_collapse(d1, d1b):
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    for d, ls, tag in [(d1, "-", "Phase 1: 256 particles, 3 MH moves"),
                       (d1b, "-", "Phase 1b: 1,024 particles, 10 MH moves")]:
        pass
    x, y = med_curve(d1, "bitcut", 32)
    ax.plot(x, 100 * y, color="#6a4ce2", lw=1.8, label="BitCut, 256 particles (Phase 1)")
    x, y = med_curve(d1b, "bitcut", 32)
    ax.plot(x, 100 * y, color=SERIES["bitcut"], lw=2.0, label="BitCut, 1,024 particles (Phase 1b)")
    x, y = med_curve(d1b, "passive", 32)
    ax.plot(x, 100 * y, color=SERIES["passive"], lw=1.4, label="Passive Bayes (Phase 1b)")
    ax.axhline(90, color=TEXT2, lw=0.7, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 64, 256, 1024, 4096])
    ax.set_xticklabels(["16", "64", "256", "1k", "4k"])
    ax.set_xlabel("verifier calls (K = 32)")
    ax.set_ylabel("held-out greedy accuracy (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right", frameon=False, fontsize=6.5)
    save(fig, "fig_p1_collapse")


def fig_lastask():
    names = {"dense": "Ordinary net", "prune12": "Top-12", "prune8": "Top-8",
             "shrink0.5": "Halve weights", "robust10": "LastAsk \u03bb=0.1",
             "robust30": "LastAsk \u03bb=0.3"}
    # label offsets (points) and alignment, chosen so labels do not collide
    offs = {"100k": {"dense": (0, 7, "center"), "prune12": (0, 7, "center"),
                     "prune8": (6, -10, "left"), "shrink0.5": (7, -1, "left"),
                     "robust10": (7, 2, "left"), "robust30": (-7, -2, "right")},
            "1m": {"dense": (0, 7, "center"), "prune12": (0, 7, "center"),
                   "prune8": (-7, -1, "right"), "shrink0.5": (7, -6, "left"),
                   "robust10": (7, 2, "left"), "robust30": (0, -12, "center")}}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3))
    for ax, ds in zip(axes, ["100k", "1m"]):
        s = pd.read_csv(f"summary-{ds}.csv").groupby("mode")[["accuracy", "asks"]].mean()
        for m, lab in names.items():
            a, q = s.loc[m, "accuracy"] * 100, s.loc[m, "asks"]
            lastask = m.startswith("robust")
            ax.plot(q, a, "o", ms=6.5 if lastask else 5,
                    color=SERIES["bitcut"] if lastask else "#8a8a8a", mec="white", mew=0.6, zorder=3)
            dx, dy, ha = offs[ds][m]
            ax.annotate(lab, (q, a), xytext=(dx, dy), textcoords="offset points", fontsize=6.6,
                        ha=ha, va="center", color=TEXT if lastask else TEXT2)
        prior = s.loc["prior", "accuracy"] * 100
        lo = s.loc[list(names), "accuracy"].min() * 100
        hi = s.loc[list(names), "accuracy"].max() * 100
        ax.set_ylim(lo - 0.35 * (hi - lo) - 0.05, hi + 0.35 * (hi - lo) + 0.05)
        ax.set_xlim(1.0, 7.0)
        ax.text(0.98, 0.04, f"no-feedback prior: {prior:.1f}% at 0 asks (off scale)",
                transform=ax.transAxes, ha="right", fontsize=6.2, color=TEXT2)
        ax.set_xlabel("mean binary ratings read (of 16)")
        ax.set_title(f"MovieLens {ds.upper()}", color=TEXT)
    axes[0].set_ylabel("accuracy vs withheld rating (%)")
    save(fig, "fig_lastask")


def fig_p4(d4):
    """Phase 4: per-seed calls to 90% at 4-call resolution; faint lines are the Phase 1b sqrt(2) grid."""
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    Ks = [8, 16, 32]
    grid = sorted({int(round(16 * 2 ** (j / 2))) for j in range(9)})
    for g in grid:
        ax.axhline(g, color=TEXT2, lw=0.4, alpha=0.35, zorder=0)
    for i, K in enumerate(Ks):
        meds = {}
        for o, L in ((-0.15, "bitcut"), (0.15, "passive")):
            _, per = calls_to(d4, L, K)
            jit = np.linspace(-0.05, 0.05, len(per))
            ax.plot(i + o + jit, per, "o", ms=3.6, color=SERIES[L], mec="white", mew=0.5, alpha=0.9)
            meds[L] = np.median(per)
            ax.plot([i + o - 0.1, i + o + 0.1], [meds[L]] * 2, color=SERIES[L], lw=2.0)
        ax.text(i, 470, f"{meds['passive'] / meds['bitcut']:.2f}\u00d7", ha="center", fontsize=7, color=TEXT)
    ax.plot([], [], "o", color=SERIES["bitcut"], label=LABEL["bitcut"])
    ax.plot([], [], "o", color=SERIES["passive"], label=LABEL["passive"])
    ax.set_yscale("log", base=2)
    ax.set_yticks([16, 32, 64, 128, 256])
    ax.set_yticklabels(["16", "32", "64", "128", "256"])
    ax.set_ylim(20, 640)
    ax.grid(False)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"K={k}" for k in Ks])
    ax.set_ylabel("calls to 90% per seed (log)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False,
              fontsize=6.5, handletextpad=0.2)
    ax.text(0.99, 0.02, "bars: medians; faint lines: Phase 1b checkpoints", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6, color=TEXT2)
    save(fig, "fig_p4_calls")


if __name__ == "__main__":
    d1 = pd.read_csv("results/runs.csv")
    d1b = pd.read_csv("results/runs_1b.csv")
    fig_curves(d1b)
    fig_calls(d1b)
    fig_collapse(d1, d1b)
    fig_lastask()
    fig_p4(pd.read_csv("results/runs_4.csv"))
    print("ok")
