"""Phase 2 figures (Qwen2.5-0.5B-Instruct on GSM8K). Run from the repo root:
    python figs/phase2_figs.py
Reads results/phase2/{diagnose.json, oracle_summary.json, curves.csv, transfer.json, theta_norms.json}.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import setup, save, SERIES, LABEL, TEXT, TEXT2, GRID
import matplotlib.pyplot as plt

R = Path("results/phase2")


def fig_ceiling():
    d = json.loads((R / "diagnose.json").read_text())
    rows = [  # (label, value, kind)
        ("One sampled answer (T = 1)", 0.35462, "ref"),
        ("Greedy decoding, base model", 610 / 1319, "ref"),
        ("Pick by base log-prob (θ = 0)", d["K8_sd3"]["test_base"], "base"),
        ("Pick, adapter fit on all labels, K = 8", d["K8_sd3"]["test_map"], "map"),
        ("Pick, adapter fit on all labels, K = 32", d["K32_sd3"]["test_map"], "map"),
        ("Pick, adapter fit on all labels, K = 64*", d["K64_sd3"]["test_map"], "map"),
        ("Some answer of the 8 is correct", d["answers"]["test_any_correct"], "ref"),
    ][::-1]
    col = {"ref": "#8a8a8a", "base": "#f47230", "map": "#257de0"}
    fig, ax = plt.subplots(figsize=(6.9, 2.35))
    y = np.arange(len(rows))
    for i, (lab, v, k) in enumerate(rows):
        ax.plot([0.3, v], [i, i], color=GRID, lw=1.0, zorder=1)
        ax.scatter([v], [i], s=34, color=col[k], zorder=3, edgecolor="white", linewidth=1.2)
        ax.text(v + 0.006, i, f"{100 * v:.1f}%", va="center", fontsize=7.5, color=TEXT)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0.3, 0.78)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.set_xlabel("GSM8K test accuracy (1,319 problems)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_p2_ceiling")


def fig_curves():
    import pandas as pd
    df = pd.read_csv(R / "curves.csv")
    o = json.loads((R / "oracle_summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.4), sharey=True)
    for ax, K in zip(axes, (8, 32)):
        ax.axhline(o[f"{K}/test"]["base"], color=TEXT2, lw=0.9, ls=(0, (3, 2)))
        for n in ("bitcut", "passive", "grpo_sub", "es_sub", "placebo"):
            s = df[(df.K == K) & (df.learner == n)].sort_values("checkpoint")
            ax.fill_between(s.checkpoint, s.greedy_min, s.greedy_max, color=SERIES[n], alpha=0.12, lw=0)
            ax.plot(s.checkpoint, s.greedy_med, color=SERIES[n], lw=1.5, label=LABEL[n])
        ax.set_xscale("log", base=2)
        ax.set_title(f"K = {K}", color=TEXT)
        ax.set_xlabel("verifier calls")
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.02))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    axes[0].set_ylabel("test pick accuracy")
    axes[1].text(0.98, 0.04, "dashed: base model, no adapter", transform=axes[1].transAxes,
                 ha="right", va="bottom", fontsize=7, color=TEXT2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.09))
    save(fig, "fig_p2_curves")


def fig_transfer():
    t = json.loads((R / "transfer.json").read_text())
    nm = json.loads((R / "theta_norms.json").read_text())
    rows = [("Base model (no adapter)", "base", "#8a8a8a"),
            ("Adapter fit on all labels", "oracle", "#f47230"),
            ("BitCut adapter, scale 0.5", "bitcut_a0.5", "#257de0"),
            ("BitCut adapter, scale 1", "bitcut_a1", "#257de0"),
            ("BitCut adapter, scale 2", "bitcut_a2", "#257de0")][::-1]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for i, (lab, k, c) in enumerate(rows):
        v = t[k]["acc"]
        ax.plot([0, v], [i, i], color=GRID, lw=1.0, zorder=1)
        ax.scatter([v], [i], s=34, color=c, zorder=3, edgecolor="white", linewidth=1.2)
        ax.text(v + 0.012, i, f"{100 * v:.1f}%  (|θ| {nm[k]:.0f})", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 0.72)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.set_xlabel("greedy GSM8K test accuracy")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_p2_transfer")


if __name__ == "__main__":
    setup()
    fig_ceiling()
    fig_curves()
    fig_transfer()
