"""Exploratory follow-ups, run AFTER the pre-registered test was scored.
Nothing here can rescue a pre-registered criterion; it only tells us what
to pre-register next.

    python -m bitcut.explore particles   # E1: 4x particles, 10 MH moves
    python -m bitcut.explore grid        # E2: wider baseline grid
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, sys
from multiprocessing import Pool
from .run import run_one, _write, calls_to, OUT, TEST_SEEDS, TUNE_SEEDS

BIG = dict(M=1024, mh_steps=10, budget=1024)


def particles(procs):
    jobs = [("compressible", K, name, s, BIG) for K in (32, 16, 8)
            for name in ("bitcut_m1024", "passive_m1024") for s in TEST_SEEDS]
    with Pool(procs) as pool:
        res = pool.map(run_one, jobs, chunksize=1)
    _write(OUT / "explore_particles.csv", [r for x in res for r in x])


def grid(procs):
    """Wider grid, tuned on the tuning seeds, then scored on test seeds."""
    grids = {
        "grpo_sub": [dict(lr=lr, G=G, prompts=P) for lr in (0.3, 1.0, 3.0) for G in (4, 8, 16) for P in (1, 2, 4)],
        "es_sub": [dict(sigma=s, lr=lr, pairs=pr) for s in (1.0, 3.0) for lr in (0.3, 1.0, 3.0) for pr in (4, 8)],
    }
    best = {}
    with Pool(procs) as pool:
        for K in (8, 16, 32):
            for name, g in grids.items():
                jobs = [("compressible", K, name, s, cfg) for cfg in g for s in TUNE_SEEDS]
                res = pool.map(run_one, jobs)
                score = lambda cfg: sum(min(calls_to(r), 40960) for r, j in zip(res, jobs) if j[4] == cfg)
                best[f"{name}/{K}"] = min(g, key=score)
                print(K, name, best[f"{name}/{K}"], flush=True)
        (OUT / "explore_tuned.json").write_text(json.dumps(best, indent=1))
        jobs = [("compressible", K, name, s, best[f"{name}/{K}"]) for K in (8, 16, 32)
                for name in grids for s in TEST_SEEDS]
        res = pool.map(run_one, jobs)
    rows = [r for x in res for r in x]
    for r in rows:
        r["learner"] = r["learner"] + "_wide"
    _write(OUT / "explore_grid.csv", rows)


if __name__ == "__main__":
    procs = int(os.environ.get("PROCS", os.cpu_count()))
    {"particles": particles, "grid": grid}[sys.argv[1]](procs)
