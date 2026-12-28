import unittest

import numpy as np
import pandas as pd

from app.indicators import adx, session_vwap


def mk(rows, start="2024-01-02 14:00", vol=None):
    t = pd.date_range(start, periods=len(rows), freq="5min", tz="UTC")
    o, h, l, c = zip(*rows)
    return pd.DataFrame({"time": t, "open": o, "high": h, "low": l, "close": c,
                         "tick_volume": vol if vol is not None else 1})


class TestVwap(unittest.TestCase):
    def test_exact(self):
        df = mk([(10, 12, 8, 10), (10, 15, 9, 12), (12, 12, 12, 12)], vol=[1, 3, 6])
        v = session_vwap(df)
        tp = [10.0, 12.0, 12.0]
        self.assertAlmostEqual(v[0], 10.0)
        self.assertAlmostEqual(v[1], (10 * 1 + 12 * 3) / 4)
        self.assertAlmostEqual(v[2], (10 * 1 + 12 * 3 + 12 * 6) / 10)

    def test_resets_at_1700_et(self):
        # kış: 17:00 ET = 22:00 UTC. 21:55 eski gün, 22:00 yeni gün
        df = mk([(10, 10, 10, 10), (10, 10, 10, 10), (20, 20, 20, 20), (20, 20, 20, 20)], start="2024-01-02 21:50", vol=[1, 1, 1, 1])
        v = session_vwap(df)
        self.assertAlmostEqual(v[1], 10.0)
        self.assertAlmostEqual(v[2], 20.0)          # sıfırlandı: 10'larla karışmaz
        self.assertAlmostEqual(v[3], 20.0)

    def test_causal(self):
        rng = np.random.default_rng(0)
        c = 100 + np.cumsum(rng.normal(0, 0.2, 400))
        df = mk([(x, x + 0.1, x - 0.1, x) for x in c], vol=rng.integers(1, 50, 400))
        a = session_vwap(df)
        m = df.copy()
        m.loc[300:, ["open", "high", "low", "close"]] *= 2
        b = session_vwap(m)
        np.testing.assert_allclose(a[:300], b[:300])

    def test_zero_volume_safe(self):
        df = mk([(10, 11, 9, 10)] * 3, vol=[0, 0, 0])
        self.assertTrue(np.isfinite(session_vwap(df)).all())


class TestAdx(unittest.TestCase):
    def test_trend_vs_noise(self):
        rng = np.random.default_rng(1)
        up = 100 + np.arange(300) * 0.5 + rng.normal(0, 0.05, 300)
        flat = 100 + rng.normal(0, 0.5, 300)
        mkr = lambda c: mk([(x, x + 0.2, x - 0.2, x) for x in c])
        self.assertGreater(adx(mkr(up)).iloc[-1], 40)
        self.assertLess(adx(mkr(flat)).iloc[-1], 25)

    def test_bounds_and_causal(self):
        rng = np.random.default_rng(2)
        c = 100 + np.cumsum(rng.normal(0, 0.3, 500))
        df = mk([(x, x + 0.2, x - 0.2, x) for x in c])
        a = adx(df)
        self.assertTrue(((a >= 0) & (a <= 100)).all())
        m = df.copy()
        m.loc[400:, ["open", "high", "low", "close"]] += 50
        np.testing.assert_allclose(a[:400], adx(m)[:400])


if __name__ == "__main__":
    unittest.main()
