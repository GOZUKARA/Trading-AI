import unittest

import numpy as np
import pandas as pd

from app.backtest import BtConfig
from app.features import build_features
from app.labels import label_features
from app.news import Calendar, NewsFilter
from app.risk import RiskEngine, SymbolLimits
from app.routine import NAMES, run_routine, wick_analysis
from app.symbols import get_spec
from app.train import trade_stats
from tests.helpers_data import make_frames

EUR = get_spec("EURUSD")
LIM = SymbolLimits.from_spec(EUR)


class StubModel:
    thr_long, thr_short = 0.4, 0.4

    def __init__(self, side=1, p=0.6):
        self.side, self.p = side, p

    def predict(self, df):
        return pd.DataFrame({"p_long": self.p, "p_short": self.p, "p_up": 0.5, "p_down": 0.2, "signal": np.int8(self.side)}, index=df.index)


def news_for(t, event_dt=None):
    ev = pd.DataFrame({"time": [pd.Timestamp(event_dt)] if event_dt is not None else [], "currency": ["USD"] * (event_dt is not None),
                       "importance": [3] * (event_dt is not None), "event": ["NFP"] * (event_dt is not None)})
    return NewsFilter(Calendar(ev, t - pd.Timedelta(days=30), t + pd.Timedelta(days=30)))


class TestWick(unittest.TestCase):
    def test_numbers(self):
        b = pd.DataFrame({"open": [10, 10.0], "high": [10.5, 12.0], "low": [9.0, 8.0], "close": [10, 11.0]})
        w = wick_analysis(b, 1)
        self.assertAlmostEqual(w["upper"], 0.25)
        self.assertAlmostEqual(w["lower"], 0.5)
        self.assertAlmostEqual(w["adverse"], 0.25)
        self.assertTrue(w["ok"])
        s = wick_analysis(b, -1)
        self.assertAlmostEqual(s["adverse"], 0.5)

    def test_sweep_and_veto_and_zero_range(self):
        prior = [(10, 10.5, 9.0, 10)] * 12
        b = pd.DataFrame(prior + [(9.8, 10.0, 8.5, 9.9)], columns=["open", "high", "low", "close"])
        self.assertTrue(wick_analysis(b, 1)["sweep"])                              # dibi aldı, üstünde kapandı
        self.assertFalse(wick_analysis(b, -1)["sweep"])
        big = pd.DataFrame([(10, 10.1, 9.9, 10.0)] * 3 + [(10, 13, 9.9, 10.05)], columns=["open", "high", "low", "close"])
        self.assertFalse(wick_analysis(big, 1)["ok"])                              # ters (üst) fitil büyük
        flat = pd.DataFrame([(10, 10, 10, 10)] * 3, columns=["open", "high", "low", "close"])
        self.assertEqual((wick_analysis(flat, 1)["upper"], wick_analysis(flat, 1)["lower"]), (0.0, 0.0))


class TestRoutine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fr = make_frames(12000, seed=3, mu=0.0006)
        cls.feat = build_features(cls.fr, EUR)
        cls.t = pd.Timestamp(cls.feat["time"].iloc[-1])
        cls.cfg = BtConfig(window_et=None)

    def frames(self, benign_wick=True, side=1):
        fr = {k: v.copy() for k, v in self.fr.items()}
        if benign_wick:
            i = fr["5m"].index[-1]
            o = float(fr["5m"].loc[i, "open"])
            fr["5m"].loc[i, ["open", "close", "high", "low"]] = [o, o + side * 0.0004, o + side * 0.0004 + (0.00002 if side == 1 else 0) , o - 0.00002] if side == 1 \
                else [o, o - 0.0004, o + 0.00002, o - 0.0004 - 0.00002]
        return fr

    def go(self, model=None, news="clear", frames=None, cfg=None, engine=None, **kw):
        news = news_for(self.t) if news == "clear" else news
        return run_routine("EURUSD", EUR, frames or self.frames(), model if model is not None else StubModel(), news, cfg or self.cfg,
                           5000.0, engine or RiskEngine(), LIM, feat=self.feat, min_sim_trades=10**9, **kw)

    def names(self, r):
        return [x.name for x in r.tasks]

    def test_no_model_vetoes_everything(self):
        r = run_routine("EURUSD", EUR, self.fr, None, None, self.cfg, 5000.0, RiskEngine(), LIM, feat=self.feat)
        self.assertFalse(r.approved)
        self.assertEqual(r.tasks[0].status, "veto")
        self.assertIn("model yok", r.tasks[0].detail)
        self.assertEqual({x.status for x in r.tasks[1:]}, {"atla"})

    def test_stale_data(self):
        r = self.go(now=self.t + pd.Timedelta(hours=1))
        self.assertFalse(r.approved)
        self.assertIn("veri eski", r.tasks[0].detail)
        r = self.go(now=self.t + pd.Timedelta(minutes=2))
        self.assertNotIn("veri eski", r.tasks[0].detail)

    def test_window(self):
        out = BtConfig(window_et=("00:00", "00:01"))
        r = self.go(cfg=out)
        self.assertEqual(r.tasks[0].status, "atla")
        self.assertEqual(r.reasons, ["pencere dışı"])
        self.assertFalse(r.approved)

    def test_no_signal(self):
        r = self.go(model=StubModel(side=0))
        self.assertFalse(r.approved)
        self.assertEqual(r.tasks[0].status, "bilgi")
        self.assertEqual(r.tasks[1].status, "ok")                                   # haber yine okunur
        self.assertEqual([x.status for x in r.tasks[2:]], ["atla"] * 4)
        self.assertEqual(r.reasons, ["sinyal yok"])

    def test_news_missing_and_block(self):
        r = self.go(news=None)
        self.assertEqual(r.tasks[1].status, "veto")
        self.assertFalse(r.approved)
        r = self.go(news=None, require_news=False)
        self.assertEqual(r.tasks[1].status, "bilgi")
        r = self.go(news=news_for(self.t, self.t + pd.Timedelta(hours=1)))
        self.assertEqual(r.tasks[1].status, "veto")
        self.assertIn("NFP", r.tasks[1].detail)
        self.assertFalse(r.approved)
        r = self.go(news=news_for(self.t, self.t + pd.Timedelta(hours=5)))
        self.assertEqual(r.tasks[1].status, "ok")
        self.assertIn("sonraki yasak", r.tasks[1].detail)

    def test_adverse_wick_veto(self):
        fr = self.frames(benign_wick=False)
        i = fr["5m"].index[-1]
        o = float(fr["5m"].loc[i, "open"])
        fr["5m"].loc[i, ["open", "close", "high", "low"]] = [o, o, o + 0.0020, o - 0.00001]      # uzun üst fitil
        r = self.go(frames=fr)
        self.assertEqual(r.tasks[2].status, "veto")
        self.assertIn("ret mumu", r.tasks[2].detail)
        self.assertFalse(r.approved)
        self.assertIsNone(r.proposal)

    def test_happy_path_long_and_short(self):
        for side in (1, -1):
            r = self.go(model=StubModel(side=side), frames=self.frames(side=side))
            self.assertTrue(r.approved, [(x.name, x.status, x.detail) for x in r.tasks])
            p = r.proposal
            self.assertEqual((p["side"], p["entry_time"]), (side, self.t))
            self.assertTrue(side * (p["entry"] - p["sl"]) > 0 and side * (p["tp"] - p["entry"]) > 0)
            self.assertAlmostEqual(p["tp_dist"] / p["sl_dist"], self.cfg.rr)
            self.assertTrue(p["lots"] > 0 and p["risk_pct"] <= 2.0)
            self.assertEqual(self.names(r), NAMES)
            self.assertEqual([x.status for x in r.tasks if x.status == "veto"], [])

    def test_simulation_veto_matches_stats(self):
        feat, fr = self.feat, self.frames()
        sub = label_features(feat.iloc[-3000:].reset_index(drop=True), fr["5m"], EUR)
        st = trade_stats(sub, np.ones(len(sub), dtype=int))
        r = run_routine("EURUSD", EUR, fr, StubModel(), news_for(self.t), self.cfg, 5000.0, RiskEngine(), LIM, feat=feat, min_sim_trades=5)
        sim = r.tasks[4]
        self.assertEqual(sim.status, "veto" if st["mean_r"] <= 0 else "ok")
        self.assertEqual(sim.data["n"], st["n"])
        self.assertEqual(r.approved, st["mean_r"] > 0 and r.tasks[2].status == "ok" and r.tasks[5].status == "ok")

    def test_risk_veto(self):
        eng = RiskEngine()
        eng.register_close("x", -200.0, self.t, 5000.0)
        r = self.go(engine=eng)
        self.assertEqual(r.tasks[5].status, "veto")
        self.assertIn("günlük", r.tasks[5].detail)
        self.assertFalse(r.approved)
        self.assertTrue(any("günlük" in x for x in r.reasons))

    def test_insufficient_history(self):
        fr = {k: v.iloc[:200].copy() for k, v in self.fr.items()}
        r = run_routine("EURUSD", EUR, fr, StubModel(), None, self.cfg, 5000.0, RiskEngine(), LIM, feat=pd.DataFrame())
        self.assertEqual(r.tasks[0].status, "veto")


if __name__ == "__main__":
    unittest.main()
