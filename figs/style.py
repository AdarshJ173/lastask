"""Shared figure style: one palette, thin marks, recessive axes (paper is light mode)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = {  # fixed order, validated categorical slots (light mode)
    "bitcut": "#257de0", "passive": "#f47230", "grpo_sub": "#00b894",
    "es_sub": "#f2a600", "grpo_full": "#ee7fac", "placebo": "#8a8a8a",
}
LABEL = {"bitcut": "BitCut (active Bayes)", "passive": "Passive Bayes",
         "grpo_sub": "GRPO (subspace)", "es_sub": "ES (subspace)",
         "grpo_full": "GRPO (full)", "placebo": "Shuffled-reward placebo"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def setup():
    plt.rcParams.update({
        "font.family": "FreeSerif", "font.size": 8.5, "axes.titlesize": 9,
        "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 1.6, "figure.dpi": 200,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def save(fig, name, outdir="figs/out"):
    import os
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{outdir}/{name}.{ext}", dpi=220 if ext == "png" else None)
    plt.close(fig)
