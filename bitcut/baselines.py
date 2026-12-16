"""Baselines that buy the same verifier checks: GRPO (subspace and full),
antithetic evolution strategies, and a shuffled-reward placebo."""
import numpy as np
from .core import h2


class Adam:
    def __init__(self, n, lr, b1=0.9, b2=0.999):
        self.m, self.v, self.t, self.lr, self.b1, self.b2 = np.zeros(n), np.zeros(n), 0, lr, b1, b2

    def ascend(self, theta, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1**self.t)
        vh = self.v / (1 - self.b2**self.t)
        return theta + self.lr * mh / (np.sqrt(vh) + 1e-8)


def _policy(s):
    p = np.exp(s - s.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


class _Base:
    def __init__(self, world, seed, full):
        self.world, self.full = world, full
        self.rng = np.random.default_rng(seed + 9_000)
        gf = world.g_full if full else world.g_sub
        self.Gpool, self.Gtest = gf(world.x_pool), gf(world.x_test)
        self.Bpool = world.base_scores(world.x_pool)
        self.theta = np.zeros(self.Gpool.shape[-1])
        self.calls, self.bits, self.stopped = 0, [], False
        self.forward_flops = 0

    def delta_test(self):
        return self.Gtest @ self.theta

    def _scores(self, idx, theta):
        self.forward_flops += self.Gpool[idx].size
        return self.Bpool[idx] + self.Gpool[idx] @ theta


class GRPO(_Base):
    """Group-relative policy gradient on the adapter, sampled answers at T=1."""
    name = "grpo_sub"

    def __init__(self, world, seed=0, lr=0.1, G=8, prompts=2, full=False, shuffle=False):
        super().__init__(world, seed, full)
        self.G, self.prompts, self.shuffle = G, prompts, shuffle
        self.opt = Adam(self.theta.size, lr)
        if full:
            self.name = "grpo_full"
        if shuffle:
            self.name = "placebo"

    def step(self):
        idx = self.rng.choice(len(self.Gpool), self.prompts, replace=False)
        p = _policy(self._scores(idx, self.theta))                 # (P, A)
        acts = np.array([self.rng.choice(p.shape[1], self.G, p=pi) for pi in p])
        r = np.array([self.world.verify(np.full(self.G, i), a) for i, a in zip(idx, acts)], float)
        self.bits += list(h2(np.take_along_axis(p, acts, 1)).ravel())
        if self.shuffle:  # zero-information placebo: same pipeline, rewards permuted
            r = self.rng.permutation(r.ravel()).reshape(r.shape)
        adv = r - r.mean(1, keepdims=True)
        sd = r.std(1, keepdims=True)
        adv = np.where(sd > 0, adv / (sd + 1e-8), 0.0)
        grad = np.zeros_like(self.theta)
        for j, i in enumerate(idx):
            g = self.Gpool[i]                                    # (A, D)
            score_grad = g[acts[j]] - p[j] @ g                   # (G, D)
            grad += adv[j] @ score_grad
        self.theta = self.opt.ascend(self.theta, grad / (self.G * self.prompts))
        self.calls += self.G * self.prompts
        return self.G * self.prompts


class ES(_Base):
    """Antithetic evolution strategies; fitness = pass rate of greedy answers."""
    name = "es_sub"

    def __init__(self, world, seed=0, sigma=0.3, lr=0.1, pairs=4, prompts=4):
        super().__init__(world, seed, full=False)
        self.sigma, self.pairs, self.prompts = sigma, pairs, prompts
        self.opt = Adam(self.theta.size, lr)

    def _fitness(self, idx, theta):
        s = self._scores(idx, theta)
        a = s.argmax(1)
        p = _policy(s)[np.arange(len(idx)), a]
        self.bits += list(h2(p))
        return self.world.verify(idx, a).mean()

    def step(self):
        grad = np.zeros_like(self.theta)
        for _ in range(self.pairs):
            e = self.rng.normal(size=self.theta.shape)
            idx = self.rng.choice(len(self.Gpool), self.prompts, replace=False)
            fp = self._fitness(idx, self.theta + self.sigma * e)
            fm = self._fitness(idx, self.theta - self.sigma * e)
            grad += (fp - fm) * e
        self.theta = self.opt.ascend(self.theta, grad / (2 * self.sigma * self.pairs))
        n = 2 * self.pairs * self.prompts
        self.calls += n
        return n
