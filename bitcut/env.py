"""Controlled toy world for the BitCut Phase 1 kill test.

A frozen "base model" scores A candidate answers for each prompt x. A
learner may only add an adapter term <theta, g(x, a)> with theta in a
K-dimensional basis (subspace learners) or in the full F-dimensional
feature space (full learners). A binary verifier says whether one
(prompt, answer) pair is correct. Everything is exact and cheap, so the
number of verifier calls a learner needs is the only scarce resource.

Rule types
  compressible: the correct answer is argmax_a <theta*, g(x, a)> for a
                hidden dense unit direction theta* inside the K-dim basis.
                Its description length grows with K.
  lookup:       the correct answer is an independent random label per
                prompt. Nothing generalises, so held-out accuracy must
                stay at chance for every honest learner.
  misspecified: like compressible, but a fraction of theta*'s energy lies
                outside the learner's basis (exploratory arm).
"""
from dataclasses import dataclass
import numpy as np

A = 8          # answers per prompt
F = 128        # full adapter feature dimension
DX = 32        # prompt dimension
LAMBDA = 0.35  # latent skill of the base model (weight on the true rule)
MU = 1.0       # base model's off-subspace bias (cannot be cancelled in-subspace)
N_POOL = 4096  # training prompts learners may query
N_TEST = 2000  # fresh held-out prompts


def _orth(rng, n, k):
    q, _ = np.linalg.qr(rng.normal(size=(n, k)))
    return q[:, :k]


@dataclass
class World:
    K: int
    kind: str
    seed: int
    W: np.ndarray        # (A, F, DX) answer feature maps
    P: np.ndarray        # (F, K) learner basis, orthonormal columns
    theta_full: np.ndarray  # (F,) hidden rule in full space (unit norm)
    noise_full: np.ndarray  # (F,) base model bias direction, orthogonal to P
    x_pool: np.ndarray
    x_test: np.ndarray
    y_pool: np.ndarray   # correct answer index per pool prompt
    y_test: np.ndarray

    # ---- features -------------------------------------------------------
    def g_full(self, x):
        """(n, A, F) features of every answer for prompts x (n, DX)."""
        return np.einsum("afd,nd->naf", self.W, x) / np.sqrt(DX)

    def g_sub(self, x):
        """(n, A, K) subspace features."""
        return self.g_full(x) @ self.P

    def base_scores(self, x):
        gf = self.g_full(x)
        return LAMBDA * gf @ self.theta_full + MU * gf @ self.noise_full

    def verify(self, idx, a, pool=True):
        """The verifier: 1 if answer a is correct for prompt idx, else 0."""
        y = self.y_pool if pool else self.y_test
        return (np.asarray(a) == y[idx]).astype(int)


def make_world(K, kind="compressible", seed=0, off_basis=0.3):
    rng = np.random.default_rng([seed, K, {"compressible": 0, "lookup": 1, "misspecified": 2}[kind]])
    W = rng.normal(size=(A, F, DX)).astype(np.float64)
    P = _orth(rng, F, K)
    direction = rng.normal(size=K)
    direction /= np.linalg.norm(direction)
    theta_full = P @ direction
    perp = rng.normal(size=F)
    perp -= P @ (P.T @ perp)
    if kind == "misspecified":
        perp_unit = perp / np.linalg.norm(perp)
        theta_full = np.sqrt(1 - off_basis**2) * theta_full + off_basis * perp_unit
        # base bias direction: orthogonal to both the basis and the rule
        noise = rng.normal(size=F)
        noise -= P @ (P.T @ noise)
        noise -= perp_unit * (perp_unit @ noise)
    else:
        noise = perp
    noise /= np.linalg.norm(noise)
    x_pool = rng.normal(size=(N_POOL, DX))
    x_test = rng.normal(size=(N_TEST, DX))
    w = World(K, kind, seed, W, P, theta_full, noise, x_pool, x_test, None, None)
    if kind == "lookup":
        w.y_pool = rng.integers(A, size=N_POOL)
        w.y_test = rng.integers(A, size=N_TEST)
    else:
        w.y_pool = np.argmax(w.g_full(x_pool) @ theta_full, axis=1)
        w.y_test = np.argmax(w.g_full(x_test) @ theta_full, axis=1)
    return w


def softmax(s, axis=-1):
    s = s - s.max(axis=axis, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=axis, keepdims=True)


def evaluate(world, delta_test):
    """Held-out metrics for a policy whose scores are base + delta_test.

    delta_test: (N_TEST, A) adapter contribution on the held-out prompts.
    Returns greedy accuracy (the Stage-0 placebo-stripped metric), sampled
    pass@1 at temperature 1, and mean log2-likelihood of the correct answer.
    """
    s = world.base_scores(world.x_test) + delta_test
    p = softmax(s)
    pc = p[np.arange(N_TEST), world.y_test]
    return dict(greedy=float((s.argmax(1) == world.y_test).mean()),
                sampled=float(pc.mean()),
                loglik_bits=float(np.log2(np.clip(pc, 1e-12, None)).mean()))
