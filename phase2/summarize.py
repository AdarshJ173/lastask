"""Compact Phase 2 outputs that are small enough to commit.

Reads results/phase2/{runs.csv, tuning.csv, oracle.json, evalt.json} and
writes runs_compact.csv (no theta column, rounded) and transfer.json
(greedy GSM8K test accuracy per adapter and an exact one-sided McNemar test
against the base model). Run from the repo root after phase2_run and
gpu.py evalt:  python phase2/summarize.py
"""
import json
from math import comb
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "results" / "phase2"
df = pd.read_csv(OUT / "runs.csv").drop(columns=["theta", "cfg", "split"])
for c in ("greedy", "sampled", "loglik_bits", "base_greedy", "bits_per_call", "amplification"):
    df[c] = df[c].round(5)
df.to_csv(OUT / "runs_compact.csv", index=False)

ev = OUT / "evalt.json"
if ev.exists():
    res = json.loads(ev.read_text())
    base = res["base"]
    out = {}
    for name, corr in res.items():
        b = sum(1 for x, y in zip(base, corr) if not x and y)   # adapter right, base wrong
        c = sum(1 for x, y in zip(base, corr) if x and not y)   # base right, adapter wrong
        n = b + c
        p = sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n if n else 1.0
        out[name] = dict(acc=sum(corr) / len(corr), correct=sum(corr), n=len(corr),
                         gained=b, lost=c, mcnemar_one_sided_p=p)
        print(f"{name:12s} acc {out[name]['acc']:.4f}  +{b} -{c}  p={p:.4g}")
    (OUT / "transfer.json").write_text(json.dumps(out, indent=1))
