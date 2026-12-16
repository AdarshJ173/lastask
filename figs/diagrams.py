"""Architecture and data-flow diagrams (drawn, not data).

    python figs/diagrams.py
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, save, TEXT, TEXT2

setup()
plt.rcParams["axes.grid"] = False
BLUE, BLUEF = "#257de0", "#e8f1fc"
ORANGE, ORANGEF = "#f47230", "#fdeee6"
GREEN, GREENF = "#008a17", "#e5f4e8"
GRAY, GRAYF = "#8a8a8a", "#f3f3f3"


def box(ax, x, y, w, h, title, body="", ec=GRAY, fc=GRAYF, fs=7.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                lw=1.0, ec=ec, fc=fc))
    if body:
        ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=fs,
                fontweight="bold", color=TEXT)
        ax.text(x + w / 2, y + h - 0.064, body, ha="center", va="top", fontsize=fs - 1.3,
                color=TEXT2, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=TEXT)


def arrow(ax, p, q, text="", rad=0.0, color=TEXT2, off=(0, 0.012), ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.9,
                                 color=color, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=1, shrinkB=1))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha=ha,
                va="bottom", fontsize=5.9, color=TEXT2, style="italic")


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


def architecture():
    fig, ax = canvas(7.16, 2.9)
    # left column: frozen model side
    box(ax, 0.01, 0.62, 0.20, 0.33, "Frozen base model",
        "Qwen2.5-0.5B-Instruct\nno weights change\nexcept a K-dim adapter\nΔW = Σₖ θₖ uₖvₖᵀ on every\nmlp.down_proj (K ≤ 64)")
    box(ax, 0.01, 0.10, 0.20, 0.38, "Candidate pool",
        "8 sampled answers per\nprompt (T = 1)\nbase score b = c·mean log p\nfeature g = ∂ mean log p / ∂θ\none backward gives\nall 8 answers' g")
    arrow(ax, (0.11, 0.62), (0.11, 0.48), "sample once", off=(0.01, -0.01), ha="left")
    # middle: posterior
    box(ax, 0.30, 0.55, 0.22, 0.40, "Particle posterior",
        "M = 1,024 particles θₘ ∈ ℝᴷ\nprior N(0, 3²I)\nq = 0.02 + 0.96·softmax(b + ⟨θ, g⟩)ₐ\nexact Bayes reweight per check\nESS < M/2 → resample +\n10 adaptive MH moves", ec=BLUE, fc=BLUEF)
    box(ax, 0.30, 0.10, 0.22, 0.33, "BALD query choice",
        "score every unasked\n(prompt, answer) pair by\nH[E q] − E H[q]\n(expected bits)\nask the best one", ec=BLUE, fc=BLUEF)
    arrow(ax, (0.21, 0.29), (0.30, 0.27), "b, g")
    arrow(ax, (0.41, 0.55), (0.41, 0.43), "particles", off=(0.01, -0.01), ha="left")
    # right: verifier and outputs
    box(ax, 0.62, 0.10, 0.17, 0.33, "Verifier",
        "one binary check\n\"is answer a to\nprompt x correct?\"\n(person, prover,\nunit test, robot)", ec=ORANGE, fc=ORANGEF)
    arrow(ax, (0.52, 0.27), (0.62, 0.27), "1 query")
    arrow(ax, (0.705, 0.43), (0.52, 0.72), "1 bit (y ∈ {0,1})", rad=0.25, off=(0.03, 0.02))
    box(ax, 0.62, 0.62, 0.17, 0.33, "Stop receipt",
        "stop when no unasked\ncheck is worth\n≥ 0.01 bits, or at\nthe call budget;\nledger of every bit", ec=GREEN, fc=GREENF)
    arrow(ax, (0.52, 0.80), (0.62, 0.80), "max info")
    box(ax, 0.85, 0.36, 0.14, 0.42, "Deployed model",
        "base + posterior\nmean θ̄ in the\nadapter\n\nmeasured: pick\naccuracy, greedy\naccuracy (McNemar)", ec=GREEN, fc=GREENF)
    arrow(ax, (0.79, 0.78), (0.85, 0.66))
    fig.text(0.5, 0.015, "No backpropagation through the learner: the only gradients are the fixed features g, computed once.",
             ha="center", fontsize=6.4, color=TEXT2)
    save(fig, "fig_architecture")


def dataflow():
    fig, ax = canvas(7.16, 2.2)
    y0, h = 0.56, 0.38
    xs = [0.008 + 0.166 * i for i in range(6)]
    w = 0.142
    items = [("GSM8K", "train: 4,608 rows\n(pool 4,096 + val 512)\ntest: 1,319 rows", GRAY, GRAYF),
             ("gpu.py gen", "greedy baseline on test\n8 samples per prompt\nT=1, top-p 1, top-k 0\n400 new tokens", ORANGE, ORANGEF),
             ("Verifier", "last \\boxed{} or last\nnumber vs gold;\nlabels y for all\n47,416 answers", ORANGE, ORANGEF),
             ("gpu.py feats", "per-answer sum log p,\nlength, and gradient\nG ∈ ℝ⁶⁴ of mean\nlog p wrt adapter", ORANGE, ORANGEF),
             ("feats.npz", "the whole world the\nCPU learners see\n(rebuilt by gpu.py,\nnot committed)", GRAY, GRAYF),
             ("CPU learners", "BitCut, passive Bayes,\nGRPO, ES, placebo\npre-registered seeds\nand budgets", BLUE, BLUEF)]
    for x, (t, b, ec, fc) in zip(xs, items):
        box(ax, x, y0, w, h, t, b, ec=ec, fc=fc, fs=7.0)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w, y0 + h / 2), (b, y0 + h / 2))
    box(ax, xs[4], 0.04, w, 0.36, "Report", "PREREGISTRATION\ncriteria P1 to P4\nscored by script\n→ RESULTS.md", GREEN, GREENF, fs=7.0)
    box(ax, xs[5], 0.04, w, 0.36, "gpu.py evalt", "load θ into the real\nmodel, greedy on test,\nMcNemar vs base\n(transfer test T)", ORANGE, ORANGEF, fs=7.0)
    arrow(ax, (xs[5] + 0.03, y0), (xs[4] + w / 2, 0.40), "runs.csv", rad=-0.1, off=(-0.02, 0.0))
    arrow(ax, (0.93, y0), (0.93, 0.38), "θ (JSON)", off=(0.005, 0.0), ha="left")
    ax.text(0.01, 0.30, "GPU (one RTX 4090)", fontsize=6.4, color=ORANGE)
    ax.text(0.01, 0.21, "CPU (NumPy)", fontsize=6.4, color=BLUE)
    ax.text(0.01, 0.12, "data / outputs", fontsize=6.4, color=GRAY)
    save(fig, "fig_dataflow")


def receipt():
    fig, ax = plt.subplots(figsize=(3.45, 1.35))
    C, R = 7, 6
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.plot([C - R, C + R], [0.5, 0.5], color=BLUE, lw=5, solid_capstyle="butt", alpha=0.35)
    ax.plot([C], [0.5], "o", color=BLUE, ms=6)
    ax.text(C, 0.78, "C = bias + read votes = 7", ha="center", fontsize=6.8, color=TEXT)
    ax.text(C, 0.13, "every completion lies in [C − R, C + R] = [1, 13]", ha="center", fontsize=6.8, color=TEXT2)
    ax.text(-0.4, 0.5, "decision\nboundary", fontsize=6.2, color=TEXT2, va="center", ha="right")
    ax.set_xlim(-4, 15); ax.set_ylim(0, 1); ax.set_yticks([])
    ax.grid(False); ax.spines["left"].set_visible(False)
    ax.set_xlabel("final score after all 16 answers")
    save(fig, "fig_receipt")


if __name__ == "__main__":
    architecture(); dataflow(); receipt(); print("ok")
