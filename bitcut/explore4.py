"""Exploratory look at the Phase 1b P2 failure (active choice only 1.4-2x
over passive). Seeds 300-302 are new and are NOT the seeds of any scored
test. Nothing here changes a past verdict; it only decides what Phase 4
pre-registers.

    python -m bitcut.explore4
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool
from .run import run_one, _write, OUT

BIG = dict(M=1024, mh_steps=10, budget=512)
VARIANTS = {
    "bitcut": dict(BIG),
    "bitcut_c1024": dict(BIG, n_cand=1024),
    "bitcut_epig": dict(BIG, acq="epig"),
    "passive": dict(BIG),
}

if __name__ == "__main__":
    jobs = [("compressible", K, name, s, cfg) for K in (32, 16, 8)
            for name, cfg in VARIANTS.items() for s in (300, 301, 302)]
    jobs.sort(key=lambda j: (j[2] != "bitcut_epig", -j[1]))
    with Pool(int(os.environ.get("PROCS", os.cpu_count()))) as pool:
        res = pool.map(run_one, jobs, chunksize=1)
    _write(OUT / "explore4.csv", [r for x in res for r in x])
