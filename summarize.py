"""Publish aggregate statistics, not individual histories."""
import csv
from collections import defaultdict
import numpy as np


def summarize(name):
    groups = defaultdict(list)
    pairs = defaultdict(dict)
    with open(name+'.csv') as f:
        rows = csv.reader(f)
        header = next(rows)
        for seed, mode, row, *values in rows:
            metrics = np.array(values,float)
            groups[seed,mode].append(metrics)
            pairs[int(row),int(seed)][mode] = metrics
    with open('summary-'+name+'.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed','mode','episodes']+header[3:])
        for (seed,mode),values in groups.items():
            writer.writerow([seed,mode,8*len(values),*np.mean(values,axis=0)])
    print(name,'accuracy, asks, random, hindsight, zero, all, fixed8_disagree, fixed8_accuracy, changed, positive, truth')
    for mode in sorted(next(iter(pairs.values()))):
        print(mode,np.mean([d[mode] for d in pairs.values()],axis=0).round(5))
    # Resample users, including all their appearances across splits as a block.
    for a,b in [('robust10','dense'),('robust10','prune8'),('robust10','prior'),('robust30','dense')]:
        per_user = defaultdict(list)
        for (u,_),d in pairs.items():
            per_user[u].append((d[a]-d[b])[:2])
        sums = np.array([np.sum(v,axis=0) for v in per_user.values()])
        n = np.array([len(v) for v in per_user.values()])
        rng = np.random.default_rng(980)
        draws = []
        for _ in range(2000):
            i = rng.integers(len(n),size=len(n))
            draws.append(sums[i].sum(0)/n[i].sum())
        print(a,b,'delta accuracy, asks',sums.sum(0)/n.sum(),'percentiles',np.percentile(draws,[2.5,97.5],axis=0))


if __name__ == '__main__':
    for name in ['100k','1m']:
        summarize(name)
