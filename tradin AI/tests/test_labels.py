import unittest
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from app.config import Config, ConfigError
from app.features import build_features, feature_columns
from app.labels import label_features, simulate_trades
from app.symbols import get_spec
from app.synthetic import SyntheticProvider

SPEC = get_spec("XAUUSD")
B0 = (100.0, 100.5, 99.5, 100.0)


def mkb(rows, spread=0, drop=()):
    t = pd.date_range("2024-01-02", periods=len(rows), freq="5min", tz="UTC")
    o, h, l, c = zip(*rows)
    df = pd.DataFrame({"time": t, "open": o, "high": h, "low": l, "close": c, "tick_volume": 1, "spread": spread})
    return df.drop(index=list(drop)).reset_index(drop=True) if drop else df


def sim(rows, side=1, sl=1.0, tp=2.0, horizon=4, spread=0, slip=0.0, drop=()):
    r = simulate_trades(mkb(rows, spread, drop), np.array([0]), side, np.array([sl]), np.array([tp]),
                        SPEC, horizon, slip)
    return r.iloc[0]


class TestLong(unittest.TestCase):
    def test_tp(self):
        r = sim([B0, (100, 100.8, 99.6, 100.5), (100.5, 102.5, 100.2, 102.0), B0, B0])
        self.assertEqual((r.out, r.bars, bool(r.fast), bool(r.valid)), (1, 2, False, True))
        self.assertAlmostEqual(r.r, 2.0)

    def test_sl(self):
        r = sim([B0, (100, 100.8, 99.6, 100.5), (100.5, 100.6, 98.9, 99.0), B0, B0])
        self.assertEqual((r.out, r.bars), (-1, 2))
        self.assertAlmostEqual(r.r, -1.0)

    def test_same_bar_sl_first_and_fast(self):
        r = sim([B0, (100, 102.5, 98.5, 100), B0, B0, B0])
        self.assertEqual((r.out, r.bars, bool(r.fast)), (-1, 1, True))

    def test_tp_in_entry_bar_is_fast(self):
        r = sim([B0, (100, 102.1, 99.5, 102), B0, B0, B0])
        self.assertEqual((r.out, bool(r.fast)), (1, True))

    def test_timeout(self):
        r = sim([B0, (100, 100.5, 99.5, 100.2), (100.2, 100.6, 99.8, 100.3), (100.3, 100.7, 99.9, 100.4), B0], horizon=3)
        self.assertEqual((r.out, r.bars, bool(r.fast)), (0, 3, False))
        self.assertAlmostEqual(r.r, 0.4)

    def test_gap_sl_and_tp(self):
        r = sim([B0, (100, 100.5, 99.5, 100.0), (97.0, 97.5, 96.5, 97.0), B0, B0])
        self.assertAlmostEqual(r.r, -3.0)                      # açılıştan çıkış
        r = sim([B0, (100, 100.5, 99.5, 100.0), (103.0, 103.5, 102.5, 103.0), B0, B0])
        self.assertAlmostEqual(r.r, 3.0)

    def test_slippage_on_sl(self):
        r = sim([B0, (100, 100.8, 99.6, 100.5), (100.5, 100.6, 98.9, 99.0), B0, B0], slip=50)
        self.assertAlmostEqual(r.r, -1.5)

    def test_spread_long(self):
        # spread 20 puan = 0.20: giriş 100.2, TP 102.2
        rows = [B0, (100, 100.8, 99.6, 100.5), (100.5, 102.1, 100.2, 101.0), B0, B0]
        self.assertNotEqual(sim(rows, spread=20, horizon=3).out, 1)           # 102.1 < 102.2: TP yok
        rows[2] = (100.5, 102.3, 100.2, 101.0)
        r = sim(rows, spread=20)
        self.assertEqual(r.out, 1)
        self.assertAlmostEqual(r.r, 2.0)


class TestShort(unittest.TestCase):
    def test_tp_sl(self):
        r = sim([B0, (100, 100.2, 99.0, 99.2), (99.2, 99.9, 97.5, 98.0), B0, B0], side=-1)
        self.assertEqual((r.out, r.bars), (1, 2))
        self.assertAlmostEqual(r.r, 2.0)
        r = sim([B0, (100, 100.2, 99.0, 99.2), (99.2, 101.2, 99.0, 100.5), B0, B0], side=-1)
        self.assertEqual(r.out, -1)
        self.assertAlmostEqual(r.r, -1.0)

    def test_spread_short(self):
        # giriş bid=100; kapanış ask=bid+0.2: TP 98 için low <= 97.8, SL 101 için high >= 100.8
        base = [B0, (100, 100.2, 99.0, 99.2), (99.2, 99.9, 97.9, 98.5), B0, B0]
        self.assertNotEqual(sim(base, side=-1, spread=20).out, 1)
        base[2] = (99.2, 99.9, 97.7, 98.5)
        self.assertEqual(sim(base, side=-1, spread=20).out, 1)
        base[2] = (99.2, 100.8, 99.0, 100.0)
        self.assertEqual(sim(base, side=-1, spread=20).out, -1)


class TestValidity(unittest.TestCase):
    def test_not_enough_future(self):
        r = sim([B0, (100, 100.5, 99.5, 100.2), (100.2, 100.6, 99.8, 100.3)], horizon=4)
        self.assertFalse(r.valid)
        self.assertTrue(np.isnan(r.r))

    def test_gap_before_exit_invalid_after_exit_valid(self):
        rows = [B0, (100, 100.5, 99.5, 100.2), (100.2, 100.6, 99.8, 100.3), (100.3, 100.7, 99.9, 100.4), B0]
        self.assertFalse(sim(rows, drop=(2,), horizon=4).valid)                      # boşluk, hâlâ açık
        rows2 = [B0, (100, 100.5, 99.5, 100.2), (100.2, 102.6, 99.8, 102.5), (100.3, 100.7, 99.9, 100.4), B0]
        self.assertTrue(sim(rows2, drop=(3,), horizon=4).valid)                      # boşluktan önce TP
        self.assertFalse(sim(rows, drop=(1,), horizon=4).valid)                      # giriş boşluğu

    def test_bad_params(self):
        with self.assertRaises(ValueError):
            sim([B0] * 5, side=0)
        with self.assertRaises(ValueError):
            sim([B0] * 5, horizon=1)
        self.assertFalse(sim([B0] * 5, sl=0.0).valid)


class TestInvariants(unittest.TestCase):
    def test_mirror_symmetry(self):
        rng = np.random.default_rng(5)
        n = 3000
        c = 100 + np.cumsum(rng.normal(0, 0.3, n))
        o = np.concatenate([[100], c[:-1]])
        h = np.maximum(o, c) + np.abs(rng.normal(0, 0.2, n))
        l = np.minimum(o, c) - np.abs(rng.normal(0, 0.2, n))
        t = pd.date_range("2024-01-02", periods=n, freq="5min", tz="UTC")
        a = pd.DataFrame({"time": t, "open": o, "high": h, "low": l, "close": c, "tick_volume": 1, "spread": 0})
        m = a.copy()
        m["open"], m["high"], m["low"], m["close"] = 200 - o, 200 - l, 200 - h, 200 - c
        idx = np.arange(0, n - 60, 3)
        sl = np.full(len(idx), 1.0)
        for slip in (0.0, 20.0):
            x = simulate_trades(a, idx, 1, sl, 2 * sl, SPEC, 24, slip)
            y = simulate_trades(m, idx, -1, sl, 2 * sl, SPEC, 24, slip)
            np.testing.assert_array_equal(x["out"], y["out"])
            np.testing.assert_allclose(x["r"], y["r"], atol=1e-9)
            np.testing.assert_array_equal(x["bars"], y["bars"])
        self.assertGreater((x["out"] == 1).sum(), 50)
        self.assertGreater((x["out"] == -1).sum(), 50)

    def test_r_bounds_no_slip(self):
        rng = np.random.default_rng(1)
        n = 2000
        c = 100 + np.cumsum(rng.normal(0, 0.3, n))
        o = np.concatenate([[100], c[:-1]])
        t = pd.date_range("2024-01-02", periods=n, freq="5min", tz="UTC")
        a = pd.DataFrame({"time": t, "open": o, "high": np.maximum(o, c) + 0.1, "low": np.minimum(o, c) - 0.1,
                          "close": c, "tick_volume": 1, "spread": 10})
        idx = np.arange(0, n - 60)
        for side in (1, -1):
            r = simulate_trades(a, idx, side, np.full(len(idx), 1.0), np.full(len(idx), 2.0), SPEC, 24)
            tp = r[r["out"] == 1]["r"]
            self.assertTrue((tp <= 2.0 + 1e-9).all())          # spread maliyeti R'yi küçültür
            self.assertTrue((tp > 1.5).all())


class TestLabelFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s, e = datetime(2022, 1, 3, tzinfo=timezone.utc), datetime(2022, 4, 1, tzinfo=timezone.utc)
        p = SyntheticProvider(11)
        cls.fr = {tf: p.fetch("XAUUSD", tf, s, e) for tf in ("5m", "4H", "2H", "1H")}
        cls.f = build_features(cls.fr, SPEC)
        cls.lab = label_features(cls.f, cls.fr["5m"], SPEC)

    def test_columns_and_alignment(self):
        L = self.lab
        for c in ("lab_long_out", "lab_short_r", "lab_trend", "lab_entry_time", "lab_long_fast"):
            self.assertIn(c, L.columns)
        v = L[L["lab_long_valid"]]
        self.assertEqual(set(v["lab_long_out"].unique()) - {-1, 0, 1}, set())
        self.assertTrue((v["lab_entry_time"] == v["meta_open_time"] + pd.Timedelta(minutes=5)).all())
        self.assertGreater(len(v) / len(L), 0.8)
        self.assertFalse(v["lab_long_r"].isna().any())

    def test_labels_not_features(self):
        self.assertEqual(feature_columns(self.lab), feature_columns(self.f))
        self.assertFalse(any(c.startswith("lab_") for c in feature_columns(self.lab)))

    def test_sane_rates(self):
        L = self.lab[self.lab["lab_long_valid"]]
        tp, sl = (L["lab_long_out"] == 1).mean(), (L["lab_long_out"] == -1).mean()
        self.assertTrue(0.05 < tp < 0.5, tp)
        self.assertTrue(0.2 < sl < 0.9, sl)
        self.assertTrue(set(self.lab.loc[self.lab["lab_trend_valid"], "lab_trend"]) <= {-1, 0, 1})
        self.assertGreater(self.lab["lab_trend"].abs().sum(), 100)

    def test_misaligned_rejected(self):
        bad = self.f.copy()
        bad["meta_open_time"] = bad["meta_open_time"] + pd.Timedelta(minutes=1)
        with self.assertRaises(ValueError):
            label_features(bad, self.fr["5m"], SPEC)


class TestRoutineWindowConfig(unittest.TestCase):
    def test_defaults_and_validation(self):
        c = Config().validate()
        self.assertEqual((c.routine_start_et, c.routine_end_et), ("08:00", "17:00"))
        for bad in (Config(routine_start_et="8:00"), Config(routine_end_et="25:00"),
                    Config(routine_start_et="17:00", routine_end_et="08:00")):
            with self.assertRaises(ConfigError):
                bad.validate()


if __name__ == "__main__":
    unittest.main()
