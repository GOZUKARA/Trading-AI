import tempfile
import unittest

import numpy as np
import pandas as pd

from app.backtest import BtConfig, Stream, backtest_model, format_backtest, in_window, run_backtest
from app.features import build_features
from app.labels import label_features
from app.models import HybridModel
from app.news import NewsFilter, load_calendar
from app.risk import RiskLimits
from app.symbols import get_spec
from tests.helpers_data import make_frames
from tests.test_news_time import CLK, write_csv

GOLD, EUR = get_spec("XAUUSD"), get_spec("EURUSD")
T0 = pd.Timestamp("2024-01-02 14:00", tz="UTC")          # 09:00 ET (kış)


def gold_bars(n=60, start=T0, price=100.0, spread=0, mods=None):
    t = pd.date_range(start, periods=n, freq="5min", tz="UTC")
    rows = [(price, price + 0.5, price - 0.5, price)] * n
    rows = [dict(zip(("open", "high", "low", "close"), r)) for r in rows]
    for i, kw in (mods or {}).items():
        rows[i].update(kw)
    df = pd.DataFrame(rows)
    df.insert(0, "time", t)
    df["tick_volume"], df["spread"] = 1, spread
    return df


def feats(bars, atr=1.0):
    return pd.DataFrame({"time": bars["time"] + pd.Timedelta(minutes=5), "meta_open_time": bars["time"],
                         "raw_atr": atr, "raw_close": bars["close"]})


def stream(bars, signal_idx, side=1, spec=GOLD, symbol=None, atr=1.0):
    sig = np.zeros(len(bars), int)
    for i in np.atleast_1d(signal_idx):
        sig[i] = side
    return Stream(symbol or spec.name, spec, feats(bars, atr), bars, sig)


TP_BAR = {12: dict(high=103.2, close=103.0)}
SL_BAR = {12: dict(low=98.0, close=98.2)}


class TestExactNumbers(unittest.TestCase):
    def test_tp_trade(self):
        res = run_backtest([stream(gold_bars(mods=TP_BAR), 10)], BtConfig(window_et=None))
        t = res.trades.iloc[0]
        self.assertEqual((t["reason"], t["lots"]), ("TP", 0.25))
        self.assertAlmostEqual(t["pnl"], 75.0)
        self.assertAlmostEqual(t["risk_usd"], 37.5)
        self.assertAlmostEqual(t["risk_pct"], 0.75)
        self.assertAlmostEqual(res.metrics["final_equity"], 5075.0)
        self.assertEqual(t["hold_min"], 10.0)
        self.assertEqual(t["entry_time"], T0 + pd.Timedelta(minutes=55))

    def test_sl_trade(self):
        res = run_backtest([stream(gold_bars(mods=SL_BAR), 10)], BtConfig(window_et=None))
        t = res.trades.iloc[0]
        self.assertEqual(t["reason"], "SL")
        self.assertAlmostEqual(t["pnl"], -37.5)
        self.assertAlmostEqual(res.metrics["final_equity"], 4962.5)
        self.assertAlmostEqual(res.metrics["max_dd_pct"], 0.75)

    def test_short_trade(self):
        bars = gold_bars(mods={12: dict(low=96.8, close=97.0)})
        res = run_backtest([stream(bars, 10, side=-1)], BtConfig(window_et=None))
        t = res.trades.iloc[0]
        self.assertEqual(t["reason"], "TP")
        self.assertAlmostEqual(t["pnl"], 75.0)

    def test_spread_makes_tp_harder_and_commission_costs(self):
        # long giriş = ask: spread 0.20 ise TP 103.2 olur; bar yüksek=103.1 -> TP yalnızca spread=0'da vurur
        mods = {12: dict(high=103.1, close=100.0)}
        base = run_backtest([stream(gold_bars(mods=mods), 10)], BtConfig(window_et=None)).trades.iloc[0]
        sp = run_backtest([stream(gold_bars(mods=mods, spread=20), 10)], BtConfig(window_et=None)).trades.iloc[0]
        self.assertEqual((base["reason"], sp["reason"]), ("TP", "ZAMAN"))
        self.assertLess(sp["pnl"], base["pnl"])
        co = run_backtest([stream(gold_bars(mods=TP_BAR), 10)], BtConfig(window_et=None, commission_per_lot=7.0)).trades.iloc[0]
        # komisyon risk hesabına girer: (150+7) zarar/lot -> 37.5/157 -> 0.23 lot; kâr = 0.23*(300-7)
        self.assertEqual(co["lots"], 0.23)
        self.assertAlmostEqual(co["pnl"], 0.23 * (300 - 7.0))
        self.assertLessEqual(co["risk_usd"], 37.5 + 1e-9)

    def test_time_exit_min_hold(self):
        res = run_backtest([stream(gold_bars(), 10)], BtConfig(window_et=None, horizon=6))
        t = res.trades.iloc[0]
        self.assertEqual(t["reason"], "ZAMAN")
        self.assertGreaterEqual(t["hold_min"], 5.0)
        self.assertEqual(res.metrics["manual_minhold_violations"], 0)

    def test_fast_exit_flagged(self):
        bars = gold_bars(mods={11: dict(high=103.5, close=103.0)})       # giriş barında TP
        res = run_backtest([stream(bars, 10)], BtConfig(window_et=None))
        self.assertTrue(res.trades.iloc[0]["fast"])
        self.assertEqual(res.metrics["fast_trades"], 1)


class TestFilters(unittest.TestCase):
    def test_window(self):
        self.assertTrue(in_window(pd.Timestamp("2024-01-02 13:00", tz="UTC"), ("08:00", "17:00")))    # 08:00 ET
        self.assertFalse(in_window(pd.Timestamp("2024-01-02 12:59", tz="UTC"), ("08:00", "17:00")))
        self.assertFalse(in_window(pd.Timestamp("2024-01-02 22:00", tz="UTC"), ("08:00", "17:00")))   # 17:00 ET dışarıda
        self.assertTrue(in_window(pd.Timestamp("2024-07-02 12:00", tz="UTC"), ("08:00", "17:00")))    # yaz 08:00 ET
        self.assertTrue(in_window(pd.Timestamp("2024-01-02 03:00", tz="UTC"), None))

    def test_outside_window_skipped(self):
        bars = gold_bars(start=pd.Timestamp("2024-01-02 03:00", tz="UTC"), mods=TP_BAR)
        res = run_backtest([stream(bars, 10)], BtConfig())
        self.assertEqual(res.metrics["n"], 0)
        self.assertEqual(res.skipped.get("pencere dışı"), 1)

    def test_news_block_and_release(self):
        d = tempfile.mkdtemp()
        p = write_csv(d, ["2024.01.02 17:30,USD,3,NFP"], rng=("2024.01.01 00:00", "2024.02.01 00:00"))   # 15:30 UTC
        news = NewsFilter(load_calendar(p, CLK))
        bars = gold_bars(n=140, start=pd.Timestamp("2024-01-02 13:00", tz="UTC"),
                         mods={67: dict(high=103.2, close=103.0), 4 * 12 + 12 + 5: dict(high=103.2, close=103.0)})
        i_blocked = 12                                    # 14:00 UTC: haberden 1.5 sa önce
        i_ok = 84                                         # 20:00 UTC: haberden 4.5 sa sonra
        res = run_backtest([stream(bars, [i_blocked, i_ok])], BtConfig(news=news))
        self.assertEqual(res.skipped.get("haber yasağı"), 1)
        self.assertEqual(res.metrics["n"], 1)
        self.assertGreater(res.trades.iloc[0]["entry_time"], pd.Timestamp("2024-01-02 19:30", tz="UTC"))
        self.assertTrue(all(not news.is_blocked(t) for t in res.trades["entry_time"]))

    def test_news_off_warns(self):
        res = run_backtest([stream(gold_bars(mods=TP_BAR), 10)], BtConfig(window_et=None))
        self.assertIn("haber filtresi KAPALI", format_backtest(res))

    def test_one_position_per_symbol(self):
        bars = gold_bars(mods=TP_BAR)
        res = run_backtest([stream(bars, [10, 11])], BtConfig(window_et=None))
        self.assertEqual(res.metrics["n"], 1)
        self.assertEqual(res.skipped.get("açık pozisyon var"), 1)

    def test_risk_rejection_counted(self):
        bars = gold_bars(mods={12: dict(low=98.0, close=98.2), 40: dict(low=98.0, close=98.2)})
        cfg = BtConfig(window_et=None, risk=RiskLimits(max_daily_loss_pct=0.5))
        res = run_backtest([stream(bars, [10, 30])], cfg)
        self.assertEqual(res.metrics["n"], 1)
        self.assertTrue(any(k.startswith("risk:") for k in res.skipped))

    def test_invalid_simulation_skipped(self):
        bars = gold_bars(n=12)
        res = run_backtest([stream(bars, 10)], BtConfig(window_et=None))
        self.assertEqual(res.metrics["n"], 0)
        self.assertEqual(sum(v for k, v in res.skipped.items() if k.startswith("simulasyon")), 1)

    def test_misaligned_signal(self):
        bars = gold_bars()
        st = stream(bars, 10)
        st.signal = st.signal[:-3]
        with self.assertRaises(ValueError):
            run_backtest([st])


class TestSharedAccount(unittest.TestCase):
    def eur_bars(self):
        t = pd.date_range(T0, periods=60, freq="5min", tz="UTC")
        df = pd.DataFrame({"time": t, "open": 1.1, "high": 1.1005, "low": 1.0995, "close": 1.1, "tick_volume": 1, "spread": 0})
        df.loc[12, ["high", "close"]] = [1.1032, 1.1030]
        return df

    def test_two_symbols_share_equity_and_limits(self):
        g, e = gold_bars(mods=TP_BAR), self.eur_bars()
        sg, se = stream(g, 10), stream(e, 10, spec=EUR, atr=0.001)
        both = run_backtest([sg, se], BtConfig(window_et=None))
        self.assertEqual(both.metrics["n"], 2)
        self.assertEqual(set(both.trades["symbol"]), {"XAUUSD", "EURUSD"})
        one = run_backtest([sg, se], BtConfig(window_et=None, risk=RiskLimits(max_open_positions=1)))
        self.assertEqual(one.metrics["n"], 1)
        self.assertTrue(any("açık pozisyon limiti" in k for k in one.skipped))
        # 1 lot EURUSD'de 0.0015*100000=150 zarar/lot -> 0.25 lot
        self.assertAlmostEqual(both.trades[both.trades.symbol == "EURUSD"].iloc[0]["lots"], 0.25)


class TestInvariants(unittest.TestCase):
    def test_random_signals_rules_hold(self):
        fr = make_frames(9000, seed=7, mu=0.0)
        df = build_features(fr, EUR)
        rng = np.random.default_rng(1)
        sig = np.where(rng.random(len(df)) < 0.03, rng.choice([-1, 1], len(df)), 0)
        res = run_backtest([Stream("EURUSD", EUR, df, fr["5m"], sig)], BtConfig(window_et=None))
        tr = res.trades
        self.assertGreater(len(tr), 40)
        self.assertLessEqual(tr["risk_pct"].max(), 2.0 + 1e-9)
        self.assertAlmostEqual(res.metrics["final_equity"], 5000 + tr["pnl"].sum())
        ordered = tr.sort_values("exit_time")
        self.assertTrue(np.allclose(ordered["equity_after"].to_numpy(), 5000 + ordered["pnl"].cumsum().to_numpy()))
        tr = tr.sort_values("entry_time")
        self.assertTrue((tr["entry_time"].iloc[1:].to_numpy() >= tr["exit_time"].iloc[:-1].to_numpy()).all())   # çakışma yok
        self.assertEqual(res.metrics["manual_minhold_violations"], 0)
        self.assertTrue((tr["sl"] != tr["entry"]).all() and (tr["tp"] != tr["entry"]).all())
        self.assertTrue(((tr["side"] * (tr["entry"] - tr["sl"]) > 0) & (tr["side"] * (tr["tp"] - tr["entry"]) > 0)).all())

    def test_trained_model_on_planted_edge_makes_money_oos(self):
        fr = make_frames(12000, seed=3, mu=0.0006)
        df = label_features(build_features(fr, EUR), fr["5m"], EUR)
        cut = int(len(df) * 0.6)
        m = HybridModel(params={"n_estimators": 25, "num_leaves": 7, "max_depth": 3, "min_samples_leaf": 80}).fit(
            df.iloc[:cut], min_trades=20)
        oos = df.iloc[cut + 144:].reset_index(drop=True)
        res = backtest_model(oos, fr["5m"], EUR, m, BtConfig(window_et=None))
        self.assertGreater(res.metrics["n"], 20)
        self.assertGreater(res.metrics["final_equity"], 5000)
        self.assertLessEqual(res.metrics["risk_max_pct"], 2.0)
        rep = format_backtest(res)
        for w in ("işlem", "Bakiye", "Risk/işlem", "5 dk kuralı", "Atlanan"):
            self.assertIn(w, rep)

    def test_empty(self):
        res = run_backtest([stream(gold_bars(), [])], BtConfig(window_et=None))
        self.assertEqual(res.metrics["n"], 0)
        self.assertIn("İşlem yok", format_backtest(res))


if __name__ == "__main__":
    unittest.main()
