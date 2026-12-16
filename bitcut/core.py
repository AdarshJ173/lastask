"""BitCut engine: a particle posterior over a small adapter, updated by exact
Bayes from single binary checks, with BALD query choice and a bit ledger.

Changes from the sketch it came from, each for a stated reason:
- Each check is a (prompt, answer) pair. The sketch scored a particle by its
  own pass rate, but a verifier judges one concrete answer, so the
  likelihood must be about that answer.
- After resampling we run Metropolis-Hastings moves on the full data
  likelihood. Plain jitter (as in the sketch) is not a valid posterior move
  and inflates uncertainty every time it fires.
- The stop rule is a Bayesian receipt ("no check is worth more than
  `stop_bits`"), not a worst-case proof like LastAsk's interval. It is
  named honestly so nobody mistakes it for a certificate.
"""
import numpy as np

LOG2 = np.log(2.0)


def h2(p):
    """Binary entropy in bits."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def _softmax_over_answers(s):
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


class Posterior:
    """Weighted particles over theta in R^K with a Gaussian prior."""

    def __init__(self, K, M=256, prior_sd=3.0, eps=0.02, mh_steps=3, seed=0):
        self.rng = np.random.default_rng(seed)
        self.K, self.M, self.prior_sd, self.eps, self.mh_steps = K, M, prior_sd, eps, mh_steps
        self.theta = self.rng.normal(0, prior_sd, size=(M, K))
        self.logw = np.full(M, -np.log(M))
        self.G, self.B, self.a, self.y = [], [], [], []
        self.forward_flops = 0
        self.resamples = 0
        self.accept = []

    # ---- model --------------------------------------------------------
    def q(self, G, B, theta):
        """P(check passes) for every answer: (n, A, m) for G (n,A,K), B (n,A)."""
        s = B[:, :, None] + np.einsum("nak,mk->nam", G, theta)
        self.forward_flops += G.size * theta.shape[0]
        return self.eps + (1 - 2 * self.eps) * _softmax_over_answers(s)

    def weights(self):
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def mean(self):
        return self.weights() @ self.theta

    def ess(self):
        w = self.weights()
        return 1.0 / np.sum(w * w)

    # ---- queries ------------------------------------------------------
    def bald(self, G, B):
        """Expected information (bits) of checking each (prompt, answer)."""
        q = self.q(G, B, self.theta)                    # (n, A, M)
        w = self.weights()
        qbar = q @ w                                    # (n, A)
        return h2(qbar) - h2(q) @ w, qbar

    def epig(self, G, B, Gt, Bt):
        """Expected predictive information gain (bits) of checking each
        (prompt, answer) about which answer is right on target prompts
        (Gt, Bt), averaged over targets. Targets are unlabelled pool prompts."""
        w = self.weights()
        q = self.q(G, B, self.theta).reshape(-1, self.M)            # (C, M) pass prob
        s = Bt[:, :, None] + np.einsum("tak,mk->tam", Gt, self.theta)
        s = s - s.max(1, keepdims=True); P = np.exp(s); P /= P.sum(1, keepdims=True)  # (T, A, M)
        Pw = P * w                                                 # weight once
        py1 = q @ w                                                # (C,)
        pstar = Pw.sum(2)                                          # (T, A)
        J1 = np.einsum("cm,tam->cta", q, Pw)                       # P(y=1, y*=j)
        J0 = pstar[None] - J1                                      # P(y=0, y*=j)
        def term(J, py):
            J = np.clip(J, 1e-15, None)
            return (J * np.log2(J / (np.clip(py, 1e-15, None)[:, None, None] * np.clip(pstar, 1e-15, None)[None]))).sum(2)
        I = term(J1, py1) + term(J0, 1 - py1)                       # (C, T)
        return I.mean(1).reshape(G.shape[0], G.shape[1]), (q @ w).reshape(G.shape[0], G.shape[1])

    def predictive(self, G, B, a):
        """Posterior predictive P(pass) for answer a of each prompt."""
        q = self.q(G, B, self.theta)
        return q[np.arange(len(a)), a] @ self.weights()

    # ---- updates ------------------------------------------------------
    def _loglik_all(self, theta):
        if not self.y:
            return np.zeros(theta.shape[0])
        G, B = np.stack(self.G), np.stack(self.B)
        a, y = np.array(self.a), np.array(self.y)
        q = self.q(G, B, theta)[np.arange(len(a)), a]   # (n, m)
        return (y[:, None] * np.log(q) + (1 - y[:, None]) * np.log1p(-q)).sum(0)

    def _logprior(self, theta):
        return -0.5 * np.sum(theta * theta, axis=1) / self.prior_sd**2

    def observe(self, g, b, a, y):
        """Exact Bayes update from one check: answer a to a prompt with
        features g (A, K) and base scores b (A,), verdict y in {0, 1}."""
        q = self.q(g[None], b[None], self.theta)[0, a]
        self.logw += np.log(q) if y else np.log1p(-q)
        self.logw -= np.logaddexp.reduce(self.logw)
        self.G.append(g); self.B.append(b); self.a.append(int(a)); self.y.append(int(y))
        if self.ess() < self.M / 2:
            self._resample_move()

    def _resample_move(self):
        self.resamples += 1
        w = self.weights()
        # systematic resampling
        u = (self.rng.random() + np.arange(self.M)) / self.M
        idx = np.minimum(np.searchsorted(np.cumsum(w), u), self.M - 1)
        self.theta = self.theta[idx]
        self.logw = np.full(self.M, -np.log(self.M))
        cov = np.cov(self.theta.T).reshape(self.K, self.K) + 1e-6 * np.eye(self.K)
        L = np.linalg.cholesky((2.38**2 / self.K) * cov)
        cur = self._loglik_all(self.theta) + self._logprior(self.theta)
        for _ in range(self.mh_steps):
            prop = self.theta + self.rng.normal(size=self.theta.shape) @ L.T
            new = self._loglik_all(prop) + self._logprior(prop)
            ok = np.log(self.rng.random(self.M)) < new - cur
            self.theta[ok], cur[ok] = prop[ok], new[ok]
            self.accept.append(float(ok.mean()))


class BitCut:
    """Active learner: ask the check with the highest expected information."""

    name = "bitcut"

    def __init__(self, world, seed=0, M=256, n_cand=128, stop_bits=0.01, active=True, mh_steps=3,
                 acq="bald", n_target=64):
        self.world, self.active, self.acq, self.n_target = world, active, acq, n_target
        self.post = Posterior(world.K, M=M, seed=seed, mh_steps=mh_steps)
        self.rng = np.random.default_rng(seed + 7_000)
        self.n_cand, self.stop_bits = n_cand, stop_bits
        self.Gpool = world.g_sub(world.x_pool)
        self.Bpool = world.base_scores(world.x_pool)
        self.Gtest = world.g_sub(world.x_test)
        self.calls, self.bits, self.stopped, self.receipts = 0, [], False, []

    def step(self):
        """Spend one verifier call (or stop). Returns calls spent (0 or 1)."""
        if self.stopped:
            return 0
        idx = self.rng.choice(len(self.Gpool), self.n_cand, replace=False)
        G, B = self.Gpool[idx], self.Bpool[idx]
        if self.active:
            info, qbar = self.post.bald(G, B)
            best = float(info.max())                               # stop rule stays BALD
            if self.acq == "epig":
                t = self.rng.choice(len(self.Gpool), self.n_target, replace=False)
                info, _ = self.post.epig(G, B, self.Gpool[t], self.Bpool[t])
            i, a = np.unravel_index(np.argmax(info), info.shape)
            if best < self.stop_bits:
                self.stopped = True
                self.receipts.append(dict(calls=self.calls, best_bits=best))
                return 0
            q = float(qbar[i, a])
        else:
            i = 0
            s = B[0] + G[0] @ self.post.mean()
            p = np.exp(s - s.max()); p /= p.sum()
            a = int(self.rng.choice(len(p), p=p))
            q = float(self.post.predictive(G[:1], B[:1], np.array([a]))[0])
        y = int(self.world.verify(idx[i], a))
        self.bits.append(float(h2(q)))
        self.post.observe(G[i], B[i], a, y)
        self.calls += 1
        return 1

    def delta_test(self):
        return self.Gtest @ self.post.mean()


class Passive(BitCut):
    name = "passive"

    def __init__(self, world, seed=0, **kw):
        super().__init__(world, seed=seed, active=False, **kw)
