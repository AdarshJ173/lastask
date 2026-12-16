"""Run the pre-registered Phase 2 experiment on the real-LM world.

    python -m bitcut.phase2_run oracle   # full-supervision ceiling per K
    python -m bitcut.phase2_run tune     # baselines tuned on the validation split
    python -m bitcut.phase2_run main     # test: learner seeds 0-4
    python -m bitcut.phase2_run report   # apply PREREGISTRATION.md Phase 2 criteria
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv, json, sys, time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from .realworld import RealWorld, evaluate, oracle_theta
from .run import build, GRIDS, CHECKPOINTS

OUT = Path(os.environ.get("LASTASK_RESULTS", Path(__file__).resolve().parent.parent / "results" / "phase2"))
KS = [8, 32]
BUDGET_BAYES, BUDGET_BASE = 2048, 4096
BIG = dict(M=1024, mh_steps=10)
TUNE_SEEDS, TEST_SEEDS = [100, 101], [0, 1, 2, 3, 4]
NAMES = ["bitcut", "passive", "grpo_sub", "es_sub", "placebo"]


@lru_cache(maxsize=None)
def world(K, split):
    return RealWorld(K, split=split)


def target(K, split):
    o = json.loads((OUT / "oracle.json").read_text())[f"{K}/{split}"]
    return o["base"] + 0.5 * (o["oracle"] - o["base"])


def run_one(job):
    K, name, seed, cfg, split = job
    w = world(K, split)
    budget = BUDGET_BAYES if name in ("bitcut", "passive") else BUDGET_BASE
    learner = build(name, w, seed, cfg)
    base = evaluate(w, 0.0)
    cps = [c for c in CHECKPOINTS if c <= budget]
    rows, t0, nxt = [], time.time(), 0
    while nxt < len(cps):
        if learner.calls >= cps[nxt] or learner.stopped:
            m = evaluate(w, learner.delta_test())
            bits = float(np.mean(learner.bits)) if learner.bits else 0.0
            gain = m["loglik_bits"] - base["loglik_bits"]
            th = learner.post.mean() if hasattr(learner, "post") else learner.theta
            rows.append(dict(K=K, learner=name, seed=seed, split=split, cfg=json.dumps(cfg),
                             checkpoint=cps[nxt], calls=learner.calls, **m, base_greedy=base["greedy"],
                             bits_per_call=bits, amplification=gain / bits if bits > 0 else float("nan"),
                             stopped=int(learner.stopped), seconds=round(time.time() - t0, 1),
                             theta=json.dumps([round(float(t), 5) for t in th])))
            nxt += 1
            continue
        learner.step()
    return rows


def calls_to(rows, tgt):
    hit = [r["calls"] for r in rows if r["greedy"] >= tgt]
    return min(hit) if hit else float("inf")


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def oracle(_):
    res = {}
    for K in KS:
        th = oracle_theta(world(K, "test"))
        for split in ("val", "test"):
            w = world(K, split)
            res[f"{K}/{split}"] = dict(base=evaluate(w, 0.0)["greedy"],
                                       oracle=evaluate(w, w.g_sub(w.x_test) @ th)["greedy"],
                                       theta=th.tolist(), theta_model=w.to_model(th).tolist())
            print(K, split, res[f"{K}/{split}"]["base"], res[f"{K}/{split}"]["oracle"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "oracle.json").write_text(json.dumps(res, indent=1))


def tune(procs):
    grids = {k: GRIDS[k] for k in ("grpo_sub", "es_sub")}
    jobs = [(K, n, s, cfg, "val") for K in KS for n, g in grids.items() for cfg in g for s in TUNE_SEEDS]
    with Pool(procs) as pool:
        results = pool.map(run_one, jobs, chunksize=1)
    _write(OUT / "tuning.csv", [r for res in results for r in res])
    best = {}
    for K in KS:
        for n, g in grids.items():
            scored = []
            for cfg in g:
                runs = [res for res, j in zip(results, jobs) if j[0] == K and j[1] == n and j[3] == cfg]
                c = np.mean([min(calls_to(r, target(K, "val")), 10 * BUDGET_BASE) for r in runs])
                acc = np.mean([x["greedy"] for r in runs for x in r])
                scored.append((c, -acc, cfg))
            c, nacc, cfg = min(scored, key=lambda t: (t[0], t[1]))
            best[f"{n}/{K}"] = cfg
            print(K, n, cfg, c, round(-nacc, 4), flush=True)
    (OUT / "tuned.json").write_text(json.dumps(best, indent=1))


def main(procs):
    best = json.loads((OUT / "tuned.json").read_text())
    jobs = []
    for K in KS:
        for s in TEST_SEEDS:
            jobs += [(K, "bitcut", s, BIG, "test"), (K, "passive", s, BIG, "test")]
            jobs += [(K, n, s, best[f"{n}/{K}"], "test") for n in ("grpo_sub", "es_sub")]
            jobs.append((K, "placebo", s, best[f"grpo_sub/{K}"], "test"))
    jobs.sort(key=lambda j: (j[1] not in ("bitcut", "passive"), -j[0]))
    with Pool(procs) as pool:
        results = pool.map(run_one, jobs, chunksize=1)
    _write(OUT / "runs.csv", [r for res in results for r in res])


def report(_):
    import pandas as pd
    df = pd.read_csv(OUT / "runs.csv")
    lines, verdict = [], {}
    for K in KS:
        tgt = target(K, "test")
        o = json.loads((OUT / "oracle.json").read_text())[f"{K}/test"]
        gate = o["oracle"] - o["base"] >= 0.02
        lines.append(f"K={K}: base pick {o['base']:.4f}, oracle {o['oracle']:.4f}, target {tgt:.4f}, signal gate {'PASS' if gate else 'FAIL'}")
        med = {}
        for n in NAMES:
            sub = df[(df.K == K) & (df.learner == n)]
            c = [calls_to(g.to_dict("records"), tgt) for _, g in sub.groupby("seed")]
            med[n] = float(np.median(c))
            fin = sub[sub.checkpoint == sub.checkpoint.max()]
            lines.append(f"  {n:9s} median calls to target {med[n]:>7}  final pick acc median {fin.greedy.median():.4f}"
                         f"  amplification median {fin.amplification.median():.2f}")
        lb = lambda x: x if np.isfinite(x) else BUDGET_BASE
        r1 = min(lb(med["grpo_sub"]), lb(med["es_sub"])) / med["bitcut"]
        r2 = lb(med["passive"]) / med["bitcut"]
        pl = df[(df.K == K) & (df.learner == "placebo")]
        pl = pl[pl.checkpoint == pl.checkpoint.max()]
        dpl = float((pl.greedy - pl.base_greedy).median())
        bc = df[(df.K == K) & (df.learner == "bitcut")]
        amp = float(bc[bc.checkpoint == bc.checkpoint.max()].amplification.median())
        verdict[K] = dict(gate=gate, P1=gate and r1 >= 5, P2=gate and r2 >= 1.5, P3=dpl <= 0.005, P4=amp > 1)
        lines.append(f"  P1 best-baseline/bitcut = {r1:.2f} (>=5, baselines not reached counted as {BUDGET_BASE}, a lower bound)")
        lines.append(f"  P2 passive/bitcut = {r2:.2f} (>=1.5)")
        lines.append(f"  P3 placebo median change {dpl:+.4f} (<= +0.005)")
        lines.append(f"  P4 bitcut amplification {amp:.2f} (> 1)")
        lines.append("  " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in verdict[K].items()))
    txt = "\n".join(lines)
    print(txt)
    (OUT / "report.txt").write_text(txt + "\n")


if __name__ == "__main__":
    procs = int(os.environ.get("PROCS", os.cpu_count()))
    {"oracle": oracle, "tune": tune, "main": main, "report": report}[sys.argv[1]](procs)
