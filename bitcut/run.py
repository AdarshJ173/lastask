"""Run the pre-registered Phase 1 experiment.

    python -m bitcut.run tune      # baseline tuning on seeds 100, 101
    python -m bitcut.run main      # test seeds 0-4, every world and learner
    python -m bitcut.report        # apply the kill criteria
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv, itertools, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from .env import make_world, evaluate
from .core import BitCut, Passive
from .baselines import GRPO, ES

BUDGET = 4096
CHECKPOINTS = sorted({int(round(16 * 2 ** (j / 2))) for j in range(17)})  # 16 .. 4096
OUT = Path(__file__).resolve().parent.parent / "results"
KS = [4, 8, 16, 32]
TUNE_SEEDS = [100, 101]
TEST_SEEDS = [0, 1, 2, 3, 4]
GRIDS = {
    "grpo_sub": [dict(lr=lr, G=G) for lr in (0.01, 0.03, 0.1, 0.3) for G in (4, 8)],
    "grpo_full": [dict(lr=lr, G=G, full=True) for lr in (0.01, 0.03, 0.1, 0.3) for G in (4, 8)],
    "es_sub": [dict(sigma=s, lr=lr) for s in (0.3, 1.0) for lr in (0.03, 0.1, 0.3)],
}
WORLDS = [("compressible", K) for K in KS] + [("lookup", 8), ("misspecified", 16)]


def build(name, world, seed, cfg):
    cfg = {k: v for k, v in cfg.items() if k not in ("budget", "checkpoints")}
    if name.startswith("bitcut"):
        return BitCut(world, seed=seed, **cfg)
    if name.startswith("passive"):
        return Passive(world, seed=seed, **cfg)
    if name in ("grpo_sub", "grpo_full"):
        return GRPO(world, seed=seed, **cfg)
    if name == "placebo":
        return GRPO(world, seed=seed, shuffle=True, **cfg)
    if name == "es_sub":
        return ES(world, seed=seed, **cfg)
    raise ValueError(name)


def run_one(job):
    kind, K, name, seed, cfg = job
    world = make_world(K, kind, seed)
    learner = build(name, world, seed, cfg)
    base = evaluate(world, 0.0)
    cps = [c for c in cfg.get("checkpoints", CHECKPOINTS) if c <= cfg.get("budget", BUDGET)]
    rows, t0, nxt = [], time.time(), 0
    while nxt < len(cps):
        if learner.calls >= cps[nxt] or learner.stopped:
            m = evaluate(world, learner.delta_test())
            bits = float(np.mean(learner.bits)) if learner.bits else 0.0
            gain = m["loglik_bits"] - base["loglik_bits"]
            rows.append(dict(kind=kind, K=K, learner=name, seed=seed, cfg=json.dumps(cfg),
                             checkpoint=cps[nxt], calls=learner.calls, **m,
                             base_greedy=base["greedy"], base_sampled=base["sampled"],
                             bits_per_call=bits, total_bits=float(np.sum(learner.bits)),
                             amplification=gain / bits if bits > 0 else float("nan"),
                             stopped=int(learner.stopped),
                             flops=int(getattr(learner, "forward_flops", 0) or
                                       getattr(getattr(learner, "post", None), "forward_flops", 0)),
                             seconds=round(time.time() - t0, 2)))
            nxt += 1
            continue
        learner.step()
    return rows


def calls_to(rows, target=0.9):
    hit = [r["calls"] for r in rows if r["greedy"] >= target]
    return min(hit) if hit else float("inf")


def _write(path, rows):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def tune(procs):
    jobs = [("compressible", K, name, s, cfg) for K in KS for name, grid in GRIDS.items()
            for cfg in grid for s in TUNE_SEEDS]
    with Pool(procs) as pool:
        results = pool.map(run_one, jobs)
    rows = [r for res in results for r in res]
    _write(OUT / "tuning.csv", rows)
    best = {}
    for K in KS:
        for name, grid in GRIDS.items():
            scored = []
            for cfg in grid:
                runs = [res for res, j in zip(results, jobs) if j[1] == K and j[2] == name and j[4] == cfg]
                c = np.mean([min(calls_to(r), 10 * BUDGET) for r in runs])
                acc = np.mean([x["greedy"] for r in runs for x in r])
                scored.append((c, -acc, cfg))
            c, nacc, cfg = min(scored, key=lambda t: (t[0], t[1]))
            best[f"{name}/{K}"] = cfg
            print(K, name, cfg, "mean calls-to-90:", c, "mean acc:", round(-nacc, 3), flush=True)
    (OUT / "tuned.json").write_text(json.dumps(best, indent=1))


def main(procs):
    best = json.loads((OUT / "tuned.json").read_text())
    jobs = []
    for kind, K in WORLDS:
        for s in TEST_SEEDS:
            jobs += [(kind, K, "bitcut", s, {}), (kind, K, "passive", s, {})]
            for name in ("grpo_sub", "grpo_full", "es_sub"):
                jobs.append((kind, K, name, s, best[f"{name}/{K}"]))
            jobs.append((kind, K, "placebo", s, best[f"grpo_sub/{K}"]))
    # slowest jobs first
    jobs.sort(key=lambda j: (j[2] not in ("bitcut", "passive"), -j[1]))
    with Pool(procs) as pool:
        results = pool.map(run_one, jobs, chunksize=1)
    _write(OUT / "runs.csv", [r for res in results for r in res])


def main_1b(procs):
    """Phase 1b: pre-registered re-test, see PREREGISTRATION.md."""
    best = json.loads((OUT / "tuned.json").read_text())
    big = dict(M=1024, mh_steps=10, budget=2048)
    jobs = []
    for kind, K in WORLDS:
        for s in (10, 11, 12, 13, 14):
            jobs += [(kind, K, "bitcut", s, big), (kind, K, "passive", s, big)]
            for name in ("grpo_sub", "grpo_full", "es_sub"):
                jobs.append((kind, K, name, s, best[f"{name}/{K}"]))
            jobs.append((kind, K, "placebo", s, best[f"grpo_sub/{K}"]))
    jobs.sort(key=lambda j: (j[2] not in ("bitcut", "passive"), -j[1]))
    with Pool(procs) as pool:
        results = pool.map(run_one, jobs, chunksize=1)
    _write(OUT / "runs_1b.csv", [r for res in results for r in res])


def phase4(procs):
    """Phase 4: P2 at 4-call resolution on new seeds, see PREREGISTRATION.md."""
    cfg = dict(M=1024, mh_steps=10, budget=768, checkpoints=list(range(16, 769, 4)))
    jobs = [("compressible", K, name, s, cfg) for K in (32, 16, 8)
            for name in ("bitcut", "passive") for s in (20, 21, 22, 23, 24)]
    jobs.sort(key=lambda j: (j[2] != "bitcut", -j[1]))
    with Pool(procs) as pool:
        results = pool.map(run_one, jobs, chunksize=1)
    _write(OUT / "runs_4.csv", [r for res in results for r in res])


if __name__ == "__main__":
    procs = int(os.environ.get("PROCS", os.cpu_count()))
    {"tune": tune, "main": main, "main_1b": main_1b, "phase4": phase4}[sys.argv[1]](procs)
