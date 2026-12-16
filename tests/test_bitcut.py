import unittest
import numpy as np
from bitcut.env import make_world, evaluate, A, N_TEST
from bitcut.core import Posterior, BitCut, h2
from bitcut.baselines import GRPO, ES


class TestWorld(unittest.TestCase):
    def test_rule_is_in_basis_and_verifier_exact(self):
        w = make_world(8, "compressible", 3)
        self.assertAlmostEqual(np.linalg.norm(w.P.T @ w.theta_full), 1.0, places=9)
        self.assertTrue(np.all(w.verify(np.arange(5), w.y_pool[:5]) == 1))
        # the rule written in the adapter basis, scaled up, solves held-out
        d = w.g_sub(w.x_test) @ (w.P.T @ w.theta_full) * 1e3
        self.assertGreater(evaluate(w, d)["greedy"], 0.99)

    def test_lookup_is_chance(self):
        w = make_world(8, "lookup", 3)
        self.assertLess(abs(evaluate(w, 0.0)["greedy"] - 1 / A), 0.03)


class TestPosterior(unittest.TestCase):
    def test_single_update_is_exact_bayes(self):
        w = make_world(4, "compressible", 1)
        p = Posterior(4, M=64, seed=0)
        th0, lw0 = p.theta.copy(), p.logw.copy()
        g, b = w.g_sub(w.x_pool[:1])[0], w.base_scores(w.x_pool[:1])[0]
        s = b[None, :] + th0 @ g.T
        soft = np.exp(s - s.max(1, keepdims=True)); soft /= soft.sum(1, keepdims=True)
        q = 0.02 + 0.96 * soft[:, 2]
        p.observe(g, b, 2, 1)
        if p.resamples == 0:
            expect = lw0 + np.log(q)
            expect -= np.logaddexp.reduce(expect)
            np.testing.assert_allclose(p.logw, expect, atol=1e-10)

    def test_bald_bounds(self):
        w = make_world(8, "compressible", 2)
        p = Posterior(8, M=64, seed=0)
        info, qbar = p.bald(w.g_sub(w.x_pool[:20]), w.base_scores(w.x_pool[:20]))
        self.assertTrue(np.all(info >= -1e-12))
        self.assertTrue(np.all(info <= h2(qbar) + 1e-12))
        self.assertTrue(np.all(info <= 1.0))


class TestLearnersSpendCalls(unittest.TestCase):
    def test_call_accounting(self):
        w = make_world(4, "compressible", 5)
        for L in [BitCut(w, seed=0), GRPO(w, seed=0), ES(w, seed=0), GRPO(w, seed=0, shuffle=True)]:
            spent = sum(L.step() for _ in range(3))
            self.assertEqual(spent, L.calls)
            self.assertEqual(len(L.bits), L.calls)
            self.assertEqual(L.delta_test().shape, (N_TEST, A))


if __name__ == "__main__":
    unittest.main()
