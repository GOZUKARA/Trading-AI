import unittest
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from app.features import build_features, feature_columns
from app.symbols import SPECS, get_spec
from app.synthetic import SyntheticProvider

U = timezone.utc
START, END = datetime(2022, 1, 3, tzinfo=U), datetime(2022, 4, 1, tzinfo=U)
TFS = ("5m", "4H", "2H", "1H", "30m", "15m", "1m")
_cache = {}


def frames(symbol="XAUUSD", end=END):
    key = (symbol, end)
    if key not in _cache:
        p = SyntheticProvider(11)
        _cache[key] = {tf: p.fetch(symbol, tf, START, end) for tf in TFS}
    return {k: v.copy() for k, v in _cache[key].items()}


class TestFeatures(unittest.TestCase):
    def test_shape_no_nan_sorted(self):
        f = build_features(frames(), get_spec("XAUUSD"))
        self.assertGreater(len(f), 5000)
        self.assertFalse(f.isna().any().any())
        self.assertTrue(f["time"].is_monotonic_increasing)
        self.assertEqual(f["time"].iloc[0].tzinfo is not None, True)
        cols = feature_columns(f)
        self.assertTrue(all(np.isfinite(f[cols]).all()))
        self.assertTrue(any(c.startswith("m1_") for c in cols))

    def test_groups(self):
        f = build_features(frames(), get_spec("XAUUSD"))
        tr = feature_columns(f, "trend")
        self.assertTrue(tr and all(c.split("_")[0] in ("h4", "h2", "h1", "p4h", "p1h") for c in tr))
        with self.assertRaises(ValueError):
            feature_columns(f, "x")
        self.assertFalse(any(c.startswith(("raw_", "meta_")) for c in feature_columns(f)))

    def test_pattern_columns_and_activity(self):
        from app.patterns import detect_patterns
        f = build_features(frames(), get_spec("XAUUSD"))
        for c in ("p5_fvg_sup_dist", "p1h_ob_res_in", "p4h_ifvg_sup_dist", "p5_wm_dir", "p15_wm_age"):
            self.assertIn(c, f.columns)
        self.assertGreater(f["p5_fvg_sup_in"].sum() + f["p5_fvg_res_in"].sum(), 50)
        self.assertGreater(f["p1h_fvg_sup_dist"].nunique(), 20)
        zones, wm = detect_patterns(frames())
        self.assertTrue({"fvg", "ifvg", "ob"} <= set(zones["kind"]))
        self.assertGreater(len(wm), 0)
        self.assertFalse(build_features(frames(), get_spec("XAUUSD"), with_patterns=False).columns.str.startswith("p5_").any())

    def test_decision_time_is_bar_close(self):
        f = build_features(frames(), get_spec("XAUUSD"))
        d = (f["time"] - f["meta_open_time"]).unique()
        self.assertEqual(list(d), [pd.Timedelta(minutes=5)])

    def test_no_lookahead_future_mutation(self):
        """Gelecek verisini bozunca geçmiş özellikler DEĞİŞMEMELİ."""
        spec = get_spec("XAUUSD")
        full = build_features(frames(), spec)
        cut = pd.Timestamp("2022-03-01 12:00", tz="UTC")
        fr = frames()
        for tf, df in fr.items():
            m = df["time"] >= cut
            for c in ("open", "high", "low", "close"):
                df.loc[m, c] = df.loc[m, c] * 1.7
            df.loc[m, "tick_volume"] = 99999
        mut = build_features(fr, spec)
        a = full[full["time"] <= cut].reset_index(drop=True)
        b = mut[mut["time"] <= cut].reset_index(drop=True)
        self.assertGreater(len(a), 3000)
        pd.testing.assert_frame_equal(a, b)

    def test_no_lookahead_truncation(self):
        spec = get_spec("XAUUSD")
        full = build_features(frames(), spec)
        cut = pd.Timestamp("2022-03-10 08:00", tz="UTC")
        fr = frames()
        # kesik veri: yalnızca karar anına dek TAMAMLANMIŞ barlar
        from app.timeframes import TF_MINUTES
        tr = {tf: df[df["time"] + pd.Timedelta(minutes=TF_MINUTES[tf]) <= cut].reset_index(drop=True)
              for tf, df in fr.items()}
        part = build_features(tr, spec)
        a = full[full["time"] <= cut].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, part.reset_index(drop=True))

    def test_htf_uses_only_closed_bars(self):
        """5m karar anında kullanılan 1H değeri, en son KAPANMIŞ 1H bardan gelmeli."""
        spec = get_spec("XAUUSD")
        fr = frames()
        f = build_features(fr, spec)
        from app.features import tf_block
        blk = tf_block(fr["1H"], "h1", "htf")
        blk["avail"] = fr["1H"]["time"] + pd.Timedelta(hours=1)
        row = f.iloc[3000]
        last = blk[blk["avail"] <= row["time"]].iloc[-1]
        self.assertAlmostEqual(row["h1_rsi"], last["h1_rsi"], places=12)
        nxt = blk[blk["avail"] > row["time"]].iloc[0]
        self.assertNotEqual(row["h1_rsi"], nxt["h1_rsi"])

    def test_eurusd_and_scale_free(self):
        g = build_features(frames("XAUUSD"), get_spec("XAUUSD"))
        e = build_features(frames("EURUSD"), get_spec("EURUSD"))
        self.assertGreater(len(e), 5000)
        self.assertTrue(0.5 < e["raw_close"].median() < 2.0)
        # ölçekten bağımsız: dist_e20 iki sembolde aynı mertebede
        self.assertLess(abs(g["h1_dist_e20"].std() / e["h1_dist_e20"].std() - 1), 1.0)

    def test_missing_tf_and_bad_order(self):
        spec = get_spec("XAUUSD")
        fr = frames(); del fr["4H"]
        with self.assertRaises(ValueError):
            build_features(fr, spec)
        fr = frames(); fr["5m"] = fr["5m"].iloc[::-1]
        with self.assertRaises(ValueError):
            build_features(fr, spec)

    def test_optional_context(self):
        fr = frames()
        for k in ("30m", "15m", "1m"):
            del fr[k]
        f = build_features(fr, get_spec("XAUUSD"))
        self.assertFalse(any(c.startswith(("m30_", "m15_", "m1_")) for c in f.columns))


class TestSymbols(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(set(SPECS), {"XAUUSD", "EURUSD"})
        with self.assertRaises(ValueError):
            get_spec("NAS100")

    def test_synthetic_eurusd_valid(self):
        from app.data_store import clean_ohlc
        df = SyntheticProvider(1).fetch("EURUSD", "1H", START, datetime(2022, 2, 1, tzinfo=U))
        self.assertEqual(clean_ohlc(df)[1], 0)
        self.assertTrue(0.8 < df["close"].mean() < 1.5)
        with self.assertRaises(ValueError):
            SyntheticProvider(1).fetch("NAS100", "1H", START, END)

    def test_multi_symbol_connect(self):
        from tests.test_mt5_client import FakeMt5
        from app.mt5_client import Mt5Provider
        p = Mt5Provider(FakeMt5()); p.connect(symbols=("XAUUSD", "EURUSD"))
        self.assertEqual(p.symbols, ("XAUUSD", "EURUSD"))


if __name__ == "__main__":
    unittest.main()
