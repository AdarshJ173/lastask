"""Apply the pre-registered kill criteria to results/runs.csv."""
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "results"
LEARNERS = ["bitcut", "passive", "grpo_sub", "grpo_full", "es_sub", "placebo"]
INF = float("inf")


def load(path):
    runs = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("calls", "greedy", "sampled", "loglik_bits", "base_greedy", "base_sampled",
                      "bits_per_call", "amplification", "total_bits"):
                r[k] = float(r[k])
            runs[r["kind"], int(r["K"]), r["learner"], int(r["seed"])].append(r)
    return runs


def c90(rows):
    hit = [r["calls"] for r in rows if r["greedy"] >= 0.9]
    return min(hit) if hit else INF


def fmt(x):
    return "not reached" if x == INF else f"{x:.0f}"


def main(path=OUT / "runs.csv", p3_rule="max"):
    runs = load(path)
    worlds = sorted({(k, K) for k, K, _, _ in runs}, key=lambda t: (t[0] != "compressible", t[0], t[1]))
    seeds = sorted({s for *_, s in runs})
    med = {}
    lines = ["| World | " + " | ".join(LEARNERS) + " |", "|---" * (len(LEARNERS) + 1) + "|"]
    acc_lines = list(lines)
    for kind, K in worlds:
        cells, accs = [], []
        for L in LEARNERS:
            cs = [c90(runs[kind, K, L, s]) for s in seeds]
            med[kind, K, L] = float(np.median(cs))
            cells.append(f"{fmt(med[kind, K, L])} ({sum(c < INF for c in cs)}/{len(cs)})")
            accs.append(f"{np.median([runs[kind, K, L, s][-1]['greedy'] for s in seeds]) * 100:.1f}%")
        lines.append(f"| {kind} K={K} | " + " | ".join(cells) + " |")
        acc_lines.append(f"| {kind} K={K} | " + " | ".join(accs) + " |")
    print("Median calls to 90% held-out greedy accuracy (seeds that reached it):")
    print("\n".join(lines))
    print("\nMedian held-out greedy accuracy at the end of the budget (or at BitCut's stop):")
    print("\n".join(acc_lines))

    print("\nStage 0 (zero-bit) elicitation gain, base greedy minus base sampled:")
    for kind, K in worlds:
        r = [runs[kind, K, "bitcut", s][0] for s in seeds]
        print(f"  {kind} K={K}: greedy {np.mean([x['base_greedy'] for x in r])*100:.1f}%, "
              f"sampled {np.mean([x['base_sampled'] for x in r])*100:.1f}%")

    comp = [K for kind, K in worlds if kind == "compressible" and K >= 8]

    def ratio(K, other):
        b, o = med["compressible", K, "bitcut"], med["compressible", K, other]
        if b == INF:
            return 0.0
        return (4096 if o == INF else o) / b

    p1 = all(ratio(K, "grpo_sub") >= 3 and ratio(K, "es_sub") >= 2 for K in comp)
    p2 = all(ratio(K, "passive") >= 1.5 for K in comp)
    lookup_end = [runs["lookup", 8, L, s][-1]["greedy"] for L in LEARNERS for s in seeds]
    placebo_gain = [r["greedy"] - r["base_greedy"] for (k, K, L, s), rows in runs.items()
                    if L == "placebo" for r in rows]
    if p3_rule == "median":  # Phase 1b wording
        med_gain = {}
        for (k, K, L, s), rows in runs.items():
            if L == "placebo":
                med_gain.setdefault((k, K), []).append(rows[-1]["greedy"] - rows[-1]["base_greedy"])
        worst = max(float(np.median(v)) for v in med_gain.values())
        print(f"Phase 1b P3: largest per-world median placebo change at end {worst*100:+.1f} points")
        p3 = max(lookup_end) < 0.155 and worst <= 0.03
    else:
        p3 = max(lookup_end) < 0.155 and max(placebo_gain) <= 0.03
    amps = {}
    for K in comp:
        a = []
        for s in seeds:
            rows = runs["compressible", K, "bitcut", s]
            hit = [r for r in rows if r["greedy"] >= 0.9]
            a.append(hit[0]["amplification"] if hit else float("nan"))
        amps[K] = a
    p4 = all(np.nanmedian(a) > 1 if np.any(np.isfinite(a)) else False for a in amps.values())

    print("\nRatios (baseline calls / BitCut calls; 4096 used as a lower bound when not reached):")
    for K in comp:
        print(f"  K={K}: vs grpo_sub {ratio(K,'grpo_sub'):.2f}x (need 3), vs es_sub {ratio(K,'es_sub'):.2f}x (need 2), "
              f"vs passive {ratio(K,'passive'):.2f}x (need 1.5)")
    print(f"\nLookup: best end accuracy of any learner {max(lookup_end)*100:.1f}% (must be < 15.5%). "
          f"Largest placebo gain over base at any checkpoint {max(placebo_gain)*100:+.1f} points "
          f"({'Phase 1 limit +3' if p3_rule == 'max' else 'reported only; Phase 1b scores the median'}).")
    print("BitCut amplification at its 90% checkpoint, per seed:",
          {K: [round(x, 2) for x in a] for K, a in amps.items()})
    print("\nVERDICT")
    print(f"  P1 main claim (>=3x GRPO-sub, >=2x ES at every K>=8): {'PASS' if p1 else 'FAIL'}")
    print(f"  P2 active choice (>=1.5x passive at every K>=8):       {'PASS' if p2 else 'FAIL'}")
    print(f"  P3 controls (lookup at chance, placebo no gain):        {'PASS' if p3 else 'FAIL'}")
    print(f"  P4 amplification > 1 at BitCut's 90% point:            {'PASS' if p4 else 'FAIL'}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(Path(args[0]) if args else OUT / "runs.csv", *(args[1:2]))
