import unittest

import numpy as np
import pandas as pd

from app.backtest import BtConfig
from app.compare import INFO, compare_strategies, format_compare, r_stats, verdict
from app.features import build_features
from app.strategies import (DccParams, ZoneParams, dcc_signals, pfg_signals, random_signals, session_open,
                            sr_distances, zone_signals)
from app.symbols import get_spec
from app.timeframes import TF_MINUTES
from tests.helpers_data import make_frames

EUR = get_spec("EURUSD")
CFG = BtConfig(window_et=None)


class TestZoneSignals(unittest.TestCase):
    COLS = ["h4_e20_e50", "h1_e20_e50", "e5_lo_wick", "e5_up_wick", "e5_body", "p5_wm_dir"] + \
           [f"{p}_{k}_{s}_in" for p, k in (("p1h", "ob"), ("p1h", "fvg"), ("p5", "ifvg"), ("p5", "ob"), ("p5", "fvg")) for s in ("sup", "res")]

    def row(self, **kw):
        d = {c: 0.0 for c in self.COLS}
        d.update(kw)
        return d

    def test_rules(self):
        rows = [
            self.row(h4_e20_e50=1, h1_e20_e50=1, p1h_ob_sup_in=1, e5_lo_wick=0.5, e5_body=0.3),       # long
            self.row(h4_e20_e50=1, h1_e20_e50=1, p1h_ob_sup_in=1, e5_lo_wick=0.2, e5_body=0.3),       # fitil yetersiz
            self.row(h4_e20_e50=1, h1_e20_e50=-1, p1h_ob_sup_in=1, e5_lo_wick=0.5, e5_body=0.3),      # HTF uyumsuz
            self.row(h4_e20_e50=1, h1_e20_e50=1, e5_lo_wick=0.5, e5_body=0.3),                        # bölge yok
            self.row(h4_e20_e50=-1, h1_e20_e50=-1, p5_ifvg_res_in=1, e5_up_wick=0.6, e5_body=-0.2),   # short
            self.row(h4_e20_e50=1, h1_e20_e50=1, p5_fvg_sup_in=1, p5_wm_dir=1),                       # W tetikleyici
            self.row(h4_e20_e50=-1, h1_e20_e50=-1, p1h_fvg_res_in=1, p5_wm_dir=-1),                   # M tetikleyici
            self.row(h4_e20_e50=1, h1_e20_e50=1, p1h_ob_sup_in=1, e5_lo_wick=0.5, e5_body=-0.3),      # kırmızı mum
        ]
        got = zone_signals(pd.DataFrame(rows)).tolist()
        self.assertEqual(got, [1, 0, 0, 0, -1, 1, -1, 0])

    def test_wick_param(self):
        df = pd.DataFrame([self.row(h4_e20_e50=1, h1_e20_e50=1, p1h_ob_sup_in=1, e5_lo_wick=0.3, e5_body=0.2)])
        self.assertEqual(zone_signals(df, ZoneParams(wick_min=0.25))[0], 1)
        self.assertEqual(zone_signals(df, ZoneParams(wick_min=0.4))[0], 0)


def pfg_case(signs, bias=1, closes=None, adx=25.0, highs=None, lows=None, **kw):
    """signs: EMA9-EMA20 işareti dizisi. Tetik seviyesi 10.0 (long: high, short: low)."""
    n = len(signs)
    e20 = np.full(n, 10.0)
    e9 = 10.0 + 0.1 * np.asarray(signs, float)
    c = np.asarray(closes if closes is not None else [10.0] * n, float)
    h = np.asarray(highs if highs is not None else [10.0] * n, float)
    l = np.asarray(lows if lows is not None else [10.0] * n, float)
    b = np.full(n, bias, float) if np.isscalar(bias) else np.asarray(bias, float)
    a = np.full(n, adx) if np.isscalar(adx) else np.asarray(adx, float)
    return pfg_signals(b, e9, e20, h, l, c, a, DccParams(**kw))


class TestPfg(unittest.TestCase):
    S = [-1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1]          # bar 5 = FLIP (tetik mumu)
    C = [9, 9, 9, 9, 9, 10, 9.5, 10.5, 11, 11.5, 12, 12]    # bar 7 ilk kırılış

    def test_long_go_once(self):
        out = pfg_case(self.S, closes=self.C)
        self.assertEqual(np.nonzero(out)[0].tolist(), [7])
        self.assertEqual(out[7], 1)                         # 8,9,10 de tetik üstünde ama yeni sinyal yok

    def test_adx_gate(self):
        self.assertEqual(pfg_case(self.S, closes=self.C, adx=15.0).sum(), 0)
        late = [15.0] * 7 + [25.0] * 5                      # ADX sonradan yükselirse GO o zaman
        out = pfg_case(self.S, closes=self.C, adx=late)
        self.assertEqual(np.nonzero(out)[0].tolist(), [7])
        out = pfg_case(self.S, closes=self.C, adx=[15.0] * 8 + [25.0] * 4)
        self.assertEqual(np.nonzero(out)[0].tolist(), [8])

    def test_min_pull(self):
        seq = [1, -1, 1, 1, 1, 1]
        cl = [10, 9, 10, 9.5, 10.5, 11]
        self.assertEqual(pfg_case(seq, closes=cl, min_pull_bars=2).sum(), 0)
        self.assertEqual(np.nonzero(pfg_case(seq, closes=cl, min_pull_bars=1))[0].tolist(), [4])

    def test_wait_expiry(self):
        self.assertEqual(pfg_case(self.S, closes=self.C, max_wait_bars=1).sum(), 0)      # GO 2 bar sonra
        self.assertEqual(pfg_case(self.S, closes=self.C, max_wait_bars=2).sum(), 1)

    def test_bias_flip_resets(self):
        out = pfg_case(self.S, closes=self.C, bias=[1] * 6 + [-1] * 6)      # bar 6'da bias döndü: tetik iptal
        self.assertEqual(out.sum(), 0)
        out = pfg_case(self.S, closes=self.C, bias=[1] * 6 + [0] * 6)       # bias kayboldu
        self.assertEqual(out.sum(), 0)

    def test_repull_cancels_trigger(self):
        seq = [-1, -1, -1, 1, -1, 1, 1, 1, 1]               # flip(3) -> tekrar pull(4) -> tek barlık pull yetmez
        out = pfg_case(seq, closes=[9, 9, 9, 10, 9, 10, 10.5, 11, 12], min_pull_bars=2)
        self.assertEqual(out.sum(), 0)

    def test_short_mirror(self):
        s = [1, 1, 1, 1, 1, -1, -1, -1, -1]                 # short: pull = EMA9 üstte, flip aşağı
        cl = [11, 11, 11, 11, 11, 10, 10.5, 9.5, 9]
        out = pfg_case(s, bias=-1, closes=cl)
        self.assertEqual(np.nonzero(out)[0].tolist(), [7])
        self.assertEqual(out[7], -1)

    def test_trigger_uses_flip_candle_extreme(self):
        out = pfg_case(self.S, closes=[9, 9, 9, 9, 9, 10, 10.4, 10.6, 11, 11, 11, 11],
                       highs=[10, 10, 10, 10, 10, 10.5, 10.5, 10.7, 11, 11, 11, 11])
        self.assertEqual(np.nonzero(out)[0].tolist(), [7])   # tetik yüksek=10.5; 6. bar kapanış 10.4 kırmadı


class TestLocationAndOpen(unittest.TestCase):
    def test_sr_distance_window(self):
        t = pd.date_range("2024-01-02", periods=41, freq="2h", tz="UTC")
        lows = [105.0] * 10 + [100.0] + [105.0] * 30
        df2h = pd.DataFrame({"time": t, "open": 106.0, "high": 110.0, "low": lows, "close": 106.0})
        dec = pd.date_range("2024-01-02", periods=1200, freq="5min", tz="UTC")
        ns = dec.as_unit("ns").asi8
        ds, dr = sr_distances(df2h, ns, np.full(len(dec), 101.0), k=3, lookback=5)
        av = t[13] + pd.Timedelta(hours=2)                  # p+k barı kapanınca bilinir
        i0 = int(np.searchsorted(dec, av))
        self.assertTrue(np.isinf(ds[i0 - 1]))               # teyitten önce bilinmez
        self.assertAlmostEqual(ds[i0], 1.0)
        i1 = int(np.searchsorted(dec, av + pd.Timedelta(hours=10)))
        self.assertAlmostEqual(ds[i1 - 1], 1.0)
        self.assertTrue(np.isinf(ds[i1]))                   # ömür bitti
        self.assertTrue(np.isinf(dr).all() or (dr[~np.isinf(dr)] >= 0).all())

    def test_session_open(self):
        t = pd.date_range("2024-01-02 21:50", periods=6, freq="5min", tz="UTC")        # 22:00 UTC = 17:00 ET (kış)
        e = pd.DataFrame({"time": t, "open": [1, 2, 3, 4, 5, 6.0]})
        so = session_open(e)
        self.assertEqual(so.tolist(), [1, 1, 3, 3, 3, 3])


class TestDcc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fr = make_frames(12000, seed=3, mu=0.0006)
        cls.feat = build_features(cls.fr, EUR)
        cls.sig = dcc_signals(cls.fr, cls.feat)

    def test_shape_and_values(self):
        self.assertEqual(len(self.sig), len(self.feat))
        self.assertTrue(set(np.unique(self.sig)) <= {-1, 0, 1})
        self.assertGreater((self.sig != 0).sum(), 10)

    def test_uptrend_gives_only_longs(self):
        fr = make_frames(12000, seed=5, mu=0.0003, flip=0.0)
        s = dcc_signals(fr, build_features(fr, EUR))
        self.assertGreater((s == 1).sum(), 20)
        self.assertEqual((s == -1).sum(), 0)

    def test_no_lookahead_mutation(self):
        cut = self.feat["time"].iloc[int(len(self.feat) * 0.7)]
        fr = {k: v.copy() for k, v in self.fr.items()}
        for df in fr.values():
            m = df["time"] >= cut
            for c in ("open", "high", "low", "close"):
                df.loc[m, c] = df.loc[m, c] * 1.7
            df.loc[m, "tick_volume"] = 99999
        keep = (self.feat["time"] <= cut).to_numpy()
        for p in (DccParams(), DccParams(use_location=True), DccParams(open_rule="with")):
            np.testing.assert_array_equal(dcc_signals(self.fr, self.feat, p)[keep], dcc_signals(fr, self.feat, p)[keep])

    def test_no_lookahead_truncation(self):
        cut = self.feat["time"].iloc[int(len(self.feat) * 0.7)]
        tr = {tf: df[df["time"] + pd.Timedelta(minutes=TF_MINUTES[tf]) <= cut].reset_index(drop=True) for tf, df in self.fr.items()}
        keep = (self.feat["time"] <= cut).to_numpy()
        for p in (DccParams(), DccParams(use_location=True)):
            part = dcc_signals(tr, self.feat[keep].reset_index(drop=True), p)
            np.testing.assert_array_equal(dcc_signals(self.fr, self.feat, p)[keep], part)

    def test_filters_only_remove_signals(self):
        base = self.sig
        for p in (DccParams(use_location=True), DccParams(open_rule="with"), DccParams(open_rule="against"), DccParams(adx_min=40)):
            f = dcc_signals(self.fr, self.feat, p)
            self.assertTrue(((f == 0) | (f == base)).all())
            self.assertLessEqual((f != 0).sum(), (base != 0).sum())
        w, a = dcc_signals(self.fr, self.feat, DccParams(open_rule="with")), dcc_signals(self.fr, self.feat, DccParams(open_rule="against"))
        self.assertFalse(((w != 0) & (a != 0)).any())            # aynı sinyal iki kurala birden uymaz

    def test_zone_signals_len(self):
        z = zone_signals(self.feat)
        self.assertEqual(len(z), len(self.feat))
        self.assertGreater((z != 0).sum(), 20)


class TestRandomSignals(unittest.TestCase):
    def test_rate_seed(self):
        a = random_signals(20000, 0.05, 1)
        self.assertTrue(np.array_equal(a, random_signals(20000, 0.05, 1)))
        self.assertFalse(np.array_equal(a, random_signals(20000, 0.05, 2)))
        self.assertAlmostEqual((a != 0).mean(), 0.05, delta=0.01)
        self.assertAlmostEqual((a == 1).sum() / (a != 0).sum(), 0.5, delta=0.06)


class TestCompare(unittest.TestCase):
    def test_r_stats(self):
        s = r_stats(np.array([1.0] * 60 + [-1.0] * 40))
        self.assertAlmostEqual(s["mean_r"], 0.2)
        self.assertTrue(s["ci_lo"] < 0.2 < s["ci_hi"])
        self.assertGreater(s["p_pos"], 0.9)
        z = r_stats(np.array([]))
        self.assertEqual(z["n"], 0)

    def test_verdict_logic(self):
        good = {"n": 60, "ci_lo": 0.1}
        self.assertEqual(verdict(good, 0.0), "KENAR KANITI VAR")
        self.assertEqual(verdict(good, 0.5), "kanıt yok")                 # kontrol daha iyi/eşit
        self.assertEqual(verdict({"n": 10, "ci_lo": 0.5}, 0.0), "kanıt yok")
        self.assertEqual(verdict({"n": 60, "ci_lo": -0.1}, -0.2), "kanıt yok")

    def test_random_walk_no_strategy_has_evidence(self):
        fr = make_frames(12000, seed=9, mu=0.0)
        df = build_features(fr, EUR)
        sig = {"DCC (2H konum / 1H yön / 5m PFG)": dcc_signals(fr, df), "Bölge + fitil (OB/FVG/IFVG/M&W)": zone_signals(df)}
        cr = compare_strategies(df, fr["5m"], EUR, sig, CFG, start_row=int(len(df) * 0.4))
        t = cr.table
        self.assertEqual(len(t), 3)
        self.assertIn("Rastgele (kontrol)", set(t["strateji"]))
        self.assertTrue((t.loc[t["strateji"] != "Rastgele (kontrol)", "hukum"] == "kanıt yok").all())
        self.assertTrue(t["R_ci_alt"].is_monotonic_decreasing)
        rep = format_compare(cr, CFG)
        for w in ("Ortak kurallar", "Giriş:", "Artı:", "Eksi:", "kontrol", "kanıt yok"):
            self.assertIn(w, rep)

    def test_control_profits_on_trending_regime_and_is_flagged(self):
        """Kalıcı trend rejiminde 2R/1R ödül yapısı yönden bağımsız kâr getirir; kontrol bunu görünür kılmalı."""
        fr = make_frames(12000, seed=3, mu=0.0006)
        df = build_features(fr, EUR)
        cr = compare_strategies(df, fr["5m"], EUR, {"Bölge + fitil (OB/FVG/IFVG/M&W)": zone_signals(df)}, CFG,
                                start_row=int(len(df) * 0.4))
        ctrl = cr.table[cr.table["strateji"] == "Rastgele (kontrol)"].iloc[0]
        self.assertEqual(ctrl["hukum"], "kontrol (kıyas)")
        self.assertGreater(ctrl["ort_R"], 0.0)

    def test_info_complete(self):
        for k, v in INFO.items():
            self.assertTrue({"giris", "artı", "eksi"} <= set(v), k)

    def test_tuple_signal_with_confidence(self):
        fr = make_frames(9000, seed=2)
        df = build_features(fr, EUR)
        s = zone_signals(df)
        cr = compare_strategies(df, fr["5m"], EUR, {"X": (s, np.full(len(df), 0.6))}, CFG, start_row=100)
        self.assertEqual(len(cr.table), 2)


if __name__ == "__main__":
    unittest.main()
