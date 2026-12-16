"""Average the committed MovieLens 1M results (summary-1m.csv) over the three user splits.

Reads only the aggregate file that study.py + summarize.py wrote; no ratings needed.
"""
import csv
from collections import defaultdict
from pathlib import Path

ROWS = [("dense", "Ordinary network, exact stop"),
        ("prune8", "Keep 8 largest weights, exact stop"),
        ("robust10", "LastAsk (lambda = 0.1), exact stop"),
        ("robust30", "LastAsk (lambda = 0.3), exact stop")]

path = Path(__file__).resolve().parent.parent / "summary-1m.csv"
acc, asks, eps = defaultdict(list), defaultdict(list), defaultdict(int)
with open(path) as f:
    for r in csv.DictReader(f):
        acc[r["mode"]].append(float(r["accuracy"]))
        asks[r["mode"]].append(float(r["asks"]))
        eps[r["mode"]] += int(r["episodes"])

mean = lambda v: sum(v) / len(v)
print(f"MovieLens 1M, {eps['dense']:,} test episodes per model, 3 user splits")
print("Decision: will this person rate the target movie 4 or 5 stars?\n")
print(f"{'model':38} {'ratings read':>13} {'accuracy':>9}")
print(f"{'Ordinary network, read all 16':38} {16:>13.2f} {100*mean(acc['dense']):>8.2f}%")
for mode, name in ROWS:
    bar = "#" * round(mean(asks[mode]) * 2)
    print(f"{name:38} {mean(asks[mode]):>13.2f} {100*mean(acc[mode]):>8.2f}%  {bar}")
