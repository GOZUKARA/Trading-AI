import unittest

import numpy as np
import pandas as pd

from app.patterns import (CAP_ATR, detect_fvg, detect_ob, detect_patterns, detect_wm,
                          pattern_features)
from app.ten_am import NY_CLOCK, TenAmStrategy, ny_to_utc, to_ny
from app.timeframes import TF_MINUTES

START = "2024-01-02"
FLAT = (100.0, 100.5, 99.5, 100.0)


def mk(rows, tf="5m"):
    t = pd.date_range(START, periods=len(rows), freq=f"{TF_MINUTES[tf]}min", tz="UTC")
    o, h, l, c = zip(*rows)
    return pd.DataFrame({"time": t, "open": o, "high": h, "low": l, "close": c,
                         "tick_volume": 1, "spread": 10})


def from_closes(closes, warm=40, base=100.0):
    rows = [(base, base + 0.3, base - 0.3, base)] * warm
    prev = base
    for c in closes:
        rows.append((prev, max(prev, c) + 0.3, min(prev, c) - 0.3, c))
        prev = c
    return mk(rows)


def avail_of(df, i, tf="5m"):
    return df["time"].iloc[i] + pd.Timedelta(minutes=TF_MINUTES[tf])


class TestFvg(unittest.TestCase):
    def test_bullish_fvg(self):
        df = mk([FLAT] * 40 + [(100, 103, 100, 102.9), (103, 104, 102, 103.5), (103.5, 104, 103, 103.2)])
        z = detect_fvg(df, "5m")
        self.assertEqual(len(z), 1)
        kind, d, bot, top, av, end = z[0]
        self.assertEqual((kind, d, bot, top), ("fvg", 1, 100.5, 102.0))
        self.assertEqual(pd.Timestamp(av, tz="UTC"), avail_of(df, 41))   # 3. mumun KAPANIŞI

    def test_no_fvg_when_overlap(self):
        df = mk([FLAT] * 50)
        self.assertEqual(detect_fvg(df, "5m"), [])

    def test_bearish_fvg(self):
        df = mk([FLAT] * 40 + [(100, 100, 97, 97.1), (97, 98, 96, 96.5)])
        z = detect_fvg(df, "5m")
        self.assertEqual([(x[0], x[1], x[2], x[3]) for x in z], [("fvg", -1, 98.0, 99.5)])

    def test_ifvg_on_close_through(self):
        df = mk([FLAT] * 40 + [(100, 103, 100, 102.9), (103, 104, 102, 103.5),
                               (103.5, 103.6, 101.0, 101.5), (101.5, 101.6, 99.0, 100.0)])
        z = {(x[0], x[1]): x for x in detect_fvg(df, "5m")}               # (tür, yön)
        self.assertEqual(z[("fvg", 1)][5], avail_of(df, 43).value)       # FVG, inversiyon kapanışında biter
        ifvg = z[("ifvg", -1)]
        self.assertEqual((ifvg[2], ifvg[3]), (100.5, 102.0))
        self.assertEqual(ifvg[4], avail_of(df, 43).value)

    def test_wick_through_is_not_inversion(self):
        df = mk([FLAT] * 40 + [(100, 103, 100, 102.9), (103, 104, 102, 103.5),
                               (103.5, 103.6, 99.0, 101.5)])           # fitil deldi, kapanış içeride
        kinds = [x[0] for x in detect_fvg(df, "5m")]
        self.assertEqual(kinds, ["fvg"])


class TestOb(unittest.TestCase):
    def test_bullish_ob(self):
        df = mk([FLAT] * 40 + [(100.4, 100.6, 99.4, 99.6), (99.6, 104, 99.5, 103.8)])
        z = detect_ob(df, "5m")
        self.assertEqual(len(z), 1)
        kind, d, bot, top, av, end = z[0]
        self.assertEqual((kind, d, bot, top), ("ob", 1, 99.4, 100.6))
        self.assertEqual(pd.Timestamp(av, tz="UTC"), avail_of(df, 41))   # itki kapanışı

    def test_ob_invalidated(self):
        df = mk([FLAT] * 40 + [(100.4, 100.6, 99.4, 99.6), (99.6, 104, 99.5, 103.8),
                               (103, 103.2, 98, 99.0)])
        z = detect_ob(df, "5m")[0]
        self.assertEqual(z[5], avail_of(df, 42).value)

    def test_bearish_ob(self):
        df = mk([FLAT] * 40 + [(99.6, 100.6, 99.4, 100.4), (100.4, 100.5, 96, 96.2)])
        z = detect_ob(df, "5m")
        self.assertEqual([(x[1], x[2], x[3]) for x in z], [(-1, 99.4, 100.6)])

    def test_no_ob_without_impulse(self):
        df = mk([FLAT] * 40 + [(100.4, 100.6, 99.4, 99.6), (99.6, 100.4, 99.5, 100.3)])
        self.assertEqual(detect_ob(df, "5m"), [])


class TestWM(unittest.TestCase):
    W = [99, 98, 97, 96, 95, 96, 97, 98, 99, 100.5, 99, 98, 97, 96, 95, 96, 97, 98, 99, 100, 101, 102, 103]

    def test_w(self):
        ev = detect_wm(from_closes(self.W), "5m")
        self.assertEqual(len(ev), 1)
        d, av, neck, stop, target = ev[0]
        self.assertEqual(d, 1)
        self.assertAlmostEqual(neck, 100.8)
        self.assertAlmostEqual(stop, 94.7)
        self.assertAlmostEqual(target, neck + (neck - stop))

    def test_m_mirror(self):
        ev = detect_wm(from_closes([200 - x for x in self.W]), "5m")
        self.assertEqual([e[0] for e in ev], [-1])

    def test_w_breaks_neckline_only_on_close(self):
        w = self.W[:19] + [100.0, 100.5, 100.6]              # boyun çizgisi (100.8) kırılmıyor
        self.assertEqual(detect_wm(from_closes(w), "5m"), [])

    def test_failed_if_low_broken_first(self):
        w = self.W[:15] + [94, 93, 100.9, 102]               # önce dip kırıldı
        self.assertEqual(detect_wm(from_closes(w), "5m"), [])


class TestFeatures(unittest.TestCase):
    def test_zone_state_over_time(self):
        rows = [FLAT] * 40 + [(100, 103, 100, 102.9), (103, 104, 102, 103.5),
                              (103.5, 103.6, 101.0, 101.5), (101.5, 101.6, 99.0, 100.0)]
        pf = pattern_features({"5m": mk(rows)}, zone_tfs=("5m",), wm_tfs=())
        r = lambda i, c: pf.loc[i, f"p5_{c}"]
        self.assertEqual(r(41, "fvg_sup_in"), 0.0)
        self.assertGreater(r(41, "fvg_sup_dist"), 0.0)       # bölgenin üstünde
        self.assertLess(r(41, "fvg_sup_dist"), CAP_ATR)
        self.assertEqual(r(42, "fvg_sup_in"), 1.0)           # fiyat bölge içinde
        self.assertEqual(r(43, "fvg_sup_dist"), CAP_ATR)     # FVG öldü
        self.assertLess(r(43, "ifvg_res_dist"), CAP_ATR)     # IFVG direnç doğdu
        self.assertEqual(r(40, "fvg_sup_dist"), CAP_ATR)     # henüz yok (3. mum kapanmadı)
        self.assertEqual(r(40, "ifvg_res_dist"), CAP_ATR)

    def test_wm_feature_age_and_dir(self):
        df = from_closes(TestWM.W)
        pf = pattern_features({"5m": df}, zone_tfs=(), wm_tfs=("5m",))
        ev = detect_wm(df, "5m")
        b = df.index[df["time"] + pd.Timedelta(minutes=5) == pd.Timestamp(ev[0][1], tz="UTC")][0]
        self.assertEqual(pf.loc[b, "p5_wm_dir"], 1.0)
        self.assertEqual(pf.loc[b - 1, "p5_wm_dir"], 0.0)

    def test_detect_patterns_tables(self):
        zones, wm = detect_patterns({"5m": from_closes(TestWM.W)}, wm_tfs=("5m",))
        self.assertEqual(len(wm), 1)
        self.assertTrue({"tf", "kind", "dir", "bottom", "top", "avail", "end"} <= set(zones.columns))


class TestTenAmClock(unittest.TestCase):
    def test_ny_time(self):
        self.assertEqual(to_ny(pd.Timestamp("2024-01-16 15:00", tz="UTC")), pd.Timestamp("2024-01-16 10:00", tz="UTC"))
        self.assertEqual(to_ny(pd.Timestamp("2024-07-16 14:00", tz="UTC")), pd.Timestamp("2024-07-16 10:00", tz="UTC"))
        self.assertEqual(ny_to_utc(pd.Timestamp("2024-07-16 10:00", tz="UTC")), pd.Timestamp("2024-07-16 14:00", tz="UTC"))

    def test_strategy_waits_for_rules(self):
        with self.assertRaises(NotImplementedError):
            TenAmStrategy()


if __name__ == "__main__":
    unittest.main()
