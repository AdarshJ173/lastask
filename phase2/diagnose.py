"""Post-hoc diagnostic for Phase 2 (NOT pre-registered; run after the gate failed).

Asks whether the random adapter subspace carries any signal about which of
the 8 sampled answers is correct, separately from whether a learner finds it:
- in-sample pool pick accuracy of the MAP adapter (if this does not beat the
  base, the subspace cannot express the preference at all);
- held-out pick accuracy for K = 8, 32, 64 and a weak prior (sd 30);
- AUC of the base score and of base + <theta, g> for telling correct from
  wrong answers within informative test prompts.
Writes results/phase2/diagnose.json.  python phase2/diagnose.py
"""
import os, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bitcut.realworld import RealWorld, evaluate, oracle_theta

OUT = Path(os.environ.get("LASTASK_RESULTS", Path(__file__).resolve().parent.parent / "results" / "phase2"))


def pick(w, x, th):
    s = w.base_scores(x) + w.g_sub(x) @ th
    y = w._y[x]
    return float(y[np.arange(len(x)), s.argmax(1)].mean())


def auc(w, x, th):
    s = w.base_scores(x) + w.g_sub(x) @ th
    y = w._y[x]
    inf = (y.sum(1) > 0) & (y.sum(1) < 8)
    s, y = s[inf], y[inf]
    s = s - s.mean(1, keepdims=True)          # within-prompt ranking only
    pos, neg = s[y == 1], s[y == 0]
    r = np.argsort(np.argsort(np.r_[pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)))


res = {}
for K in (8, 32, 64):
    w = RealWorld(K)
    for sd in (3.0, 30.0):
        th = oracle_theta(w, prior_sd=sd)
        z = np.zeros(K)
        res[f"K{K}_sd{sd:g}"] = dict(
            pool_base=pick(w, w.x_pool, z), pool_map=pick(w, w.x_pool, th),
            test_base=pick(w, w.x_test, z), test_map=pick(w, w.x_test, th),
            auc_base=auc(w, w.x_test, z), auc_map=auc(w, w.x_test, th),
            theta_norm=float(np.linalg.norm(th)))
        print(K, sd, {k: round(v, 4) for k, v in res[f"K{K}_sd{sd:g}"].items()}, flush=True)
y = w._y
res["answers"] = dict(n_prompts=int(y.shape[0]), frac_correct=float(y.mean()),
                      test_any_correct=float((y[w.x_test].sum(1) > 0).mean()),
                      test_informative=float(((y[w.x_test].sum(1) > 0) & (y[w.x_test].sum(1) < 8)).mean()))
(OUT / "diagnose.json").write_text(json.dumps(res, indent=1))
