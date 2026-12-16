"""Build the adapters for transfer test T (PREREGISTRATION.md, Phase 2).

Reads results/phase2/runs.csv and oracle.json and writes
results/phase2/theta_evalt.json: the base model (all zeros), the final
BitCut posterior mean at K = 32, seed 0, in model units at alpha 0.5, 1
and 2, and the oracle adapter. Run from the repo root:
    python phase2/make_theta.py
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bitcut.realworld import RealWorld

OUT = Path(__file__).resolve().parent.parent / "results" / "phase2"
w = RealWorld(32)
df = pd.read_csv(OUT / "runs.csv")
r = df[(df.K == 32) & (df.learner == "bitcut") & (df.seed == 0)]
r = r[r.checkpoint == r.checkpoint.max()].iloc[0]
th = w.to_model(np.array(json.loads(r.theta)))
oracle = json.loads((OUT / "oracle.json").read_text())["32/test"]["theta_model"]
spec = {"base": [0.0] * 32, "bitcut_a0.5": (0.5 * th).tolist(), "bitcut_a1": th.tolist(),
        "bitcut_a2": (2 * th).tolist(), "oracle": oracle}
(OUT / "theta_evalt.json").write_text(json.dumps(spec))
print("bitcut K=32 seed 0 checkpoint", int(r.checkpoint), "norm", float(np.linalg.norm(th)))
