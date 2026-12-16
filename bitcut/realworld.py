"""Phase 2 world built from real Qwen2.5-0.5B-Instruct answers to GSM8K.

Each prompt has A = 8 answers sampled from the base model at T = 1. A
learner's policy over those 8 answers is
    softmax( c * meanlogp_0(a | x)  +  <theta, g(x, a)> )
where meanlogp_0 is the base model's mean per-token log-prob of the answer
and g is the gradient of that mean log-prob with respect to the K-dim
adapter (phase2/gpu.py), divided by a per-feature scale s so the features
have unit spread on the pool. c is set so the base scores have unit
within-prompt spread on the pool. Neither uses any label.

A verifier call reveals whether one (prompt, answer) pair is correct, using
the GSM8K reference answer. The model-units adapter for a learned theta is
theta / (c * s) (see to_model).
"""
from pathlib import Path
import numpy as np

A = 8
N_POOL, N_VAL = 4096, 512
import os
DEFAULT = Path(os.environ.get("LASTASK_FEATS", Path(__file__).resolve().parent.parent / "results" / "phase2" / "feats.npz"))


class RealWorld:
    def __init__(self, K, path=DEFAULT, split="test"):
        d = np.load(path)
        test = d["test"].astype(bool)
        meanlp = d["Bsum"] / np.maximum(d["L"], 1)
        g = d["G"][..., :K].astype(np.float64) / np.maximum(d["L"], 1)[..., None]
        tr = np.where(~test)[0]
        pool, val, te = tr[:N_POOL], tr[N_POOL:N_POOL + N_VAL], np.where(test)[0]
        self.c = 1.0 / np.median(meanlp[pool].std(1) + 1e-9)
        self.s = g[pool].reshape(-1, K).std(0) + 1e-12
        self.K, self.kind, self.seed = K, "gsm8k", 0
        self._B = self.c * meanlp
        self._G = g / self.s
        self._y = d["y"].astype(int)
        self.x_pool = pool
        self.x_test = te if split == "test" else val
        self.y_pool = self._y  # verify() indexes by pool position below

    def g_sub(self, x):
        return self._G[x]

    def base_scores(self, x):
        return self._B[x]

    def verify(self, idx, a, pool=True):
        return self._y[self.x_pool[np.asarray(idx)], np.asarray(a)].astype(int)

    def to_model(self, theta):
        return np.asarray(theta) / (self.c * self.s)


def evaluate(world, delta_test):
    """Pick accuracy among the 8 sampled answers (greedy over the policy),
    sampled pass@1 within the 8, and mean log2 P(policy picks a correct
    answer) over informative prompts (at least one right and one wrong)."""
    x = world.x_test
    s = world.base_scores(x) + delta_test
    y = world._y[x]
    p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    pc = (p * y).sum(1)
    inf = (y.sum(1) > 0) & (y.sum(1) < A)
    return dict(greedy=float(y[np.arange(len(x)), s.argmax(1)].mean()),
                sampled=float(pc.mean()),
                loglik_bits=float(np.log2(np.clip(pc[inf], 1e-12, None)).mean()))


def oracle_theta(world, prior_sd=3.0, eps=0.02, iters=3000, lr=0.05):
    """MAP adapter fitted on every label of the 4,096-prompt pool (32,768
    checks): the best this adapter class can do with full supervision."""
    G, B = world.g_sub(world.x_pool), world.base_scores(world.x_pool)
    Y = world._y[world.x_pool].astype(float)
    th = np.zeros(world.K)
    m = np.zeros_like(th); v = np.zeros_like(th)
    for t in range(1, iters + 1):
        s = B + G @ th
        p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        q = eps + (1 - 2 * eps) * p
        dq = Y / q - (1 - Y) / (1 - q)                    # dlog-lik / dq, (n, A)
        w = (1 - 2 * eps) * dq * p                        # chain rule through softmax
        grad = np.einsum("na,nak->k", w, G) - np.einsum("n,na,nak->k", w.sum(1), p, G)
        grad -= th / prior_sd**2
        m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad**2
        th = th + lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return th
