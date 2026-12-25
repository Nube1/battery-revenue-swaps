"""Checks of the observed-price dispatch code against cases with known answers."""
import unittest
import numpy as np
import run_markets as M

net = lambda o, w: o[0] - w * o[1]


class MarketTests(unittest.TestCase):
    def test_repeating_day_equals_hindsight(self):
        """With identical days there is nothing to forecast, so all policies must agree."""
        h = np.arange(48); day = 60 + 50 * np.sin(h / 48 * 4 * np.pi) + .3 * h
        train, test = np.tile(day, 360), np.tile(day, 90); m = M.estimate(train); best = net(M.hindsight(test, 20.), 20.)
        for lag in (0, 1):
            self.assertAlmostEqual(net(M.feasible(test, train[-1], m, 20., lag), 20.), best, places=6)

    def test_flat_prices_idle(self):
        p = np.full(48 * 5, 50.)
        self.assertEqual(M.hindsight(p, 20.).tolist(), [0, 0])

    def test_clock_by_hand(self):
        p = np.zeros(48); p[20:28], p[34:42] = 10, 100
        g, x = M.clock(p)
        self.assertAlmostEqual(g, 4 * 100 * M.ETA - 4 * 10 / M.ETA); self.assertAlmostEqual(x, 4)
        self.assertEqual(M.best_clock(np.tile(p, 3))[1], 34)

    @unittest.skipUnless(all((M.ROOT / "data" / "prices" / s["file"]).exists() for s in M.COUNTRIES.values()),
                         "price files not present; see data/prices/README.md")
    def test_probabilities(self):
        for spec in M.COUNTRIES.values():
            _, q, P = M.load(spec["file"]); tr, _ = M.split(q, P[:, 0], 2022 * 4 + 3); _, _, t = M.estimate(tr)
            self.assertTrue(np.allclose(t.sum(2), 1) and (t >= 0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
