import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.backtest import BtConfig, run_backtest
from app.charts import save_trade_report, trade_chart, trade_summary
from tests.test_backtest import TP_BAR, gold_bars, stream

T0 = pd.Timestamp("2024-01-02 14:00", tz="UTC")


def walk(n=300, seed=0, start=T0, price=100.0):
    rng = np.random.default_rng(seed)
    c = price + np.cumsum(rng.normal(0, 0.3, n))
    o = np.concatenate([[price], c[:-1]])
    return pd.DataFrame({"time": pd.date_range(start, periods=n, freq="5min", tz="UTC"), "open": o,
                         "high": np.maximum(o, c) + 0.1, "low": np.minimum(o, c) - 0.1, "close": c,
                         "tick_volume": 1, "spread": 0})


def trade(bars, i=100, side=1, done=True, **kw):
    e = float(bars["open"].iloc[i])
    t = {"symbol": "XAUUSD", "side": side, "entry_time": bars["time"].iloc[i], "entry": e,
         "sl": e - side * 1.5, "tp": e + side * 3.0, "lots": 0.07, "risk_usd": 35.0, "risk_pct": 0.7, "conf": 0.62}
    if done:
        t.update({"exit_time": bars["time"].iloc[i + 10] + pd.Timedelta(minutes=5), "exit": e + side * 3.0, "reason": "TP",
                  "pnl": 70.0, "r": 2.0, "hold_min": 55.0, "fast": False})
    t.update(kw)
    return t


def is_png(p):
    return Path(p).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


class TestChart(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.bars = walk()

    def test_closed_trade_png(self):
        p = trade_chart(self.bars, trade(self.bars), self.d / "a.png")
        self.assertTrue(p.exists() and is_png(p))
        self.assertGreater(p.stat().st_size, 15000)
        img = plt.imread(p)
        self.assertGreaterEqual(img.shape[1], 1000)
        self.assertEqual(plt.get_fignums(), [])                       # bellek sızıntısı yok

    def test_short_and_proposal(self):
        for side in (1, -1):
            self.assertTrue(is_png(trade_chart(self.bars, trade(self.bars, side=side), self.d / f"s{side}.png")))
        prop = trade(self.bars, done=False)
        p = trade_chart(self.bars, prop, self.d / "prop.png")
        self.assertTrue(is_png(p))

    def test_edges_of_data(self):
        self.assertTrue(is_png(trade_chart(self.bars, trade(self.bars, i=2), self.d / "start.png")))            # öncesi az
        end = trade(self.bars, i=len(self.bars) - 12)
        self.assertTrue(is_png(trade_chart(self.bars, end, self.d / "end.png")))                               # sonrası az
        last = trade(self.bars, i=len(self.bars) - 1, done=False)
        self.assertTrue(is_png(trade_chart(self.bars, last, self.d / "last.png")))                             # öneri, son bar

    def test_eurusd_precision_and_no_mutation(self):
        b = walk(price=1.1)
        b[["open", "high", "low", "close"]] = b[["open", "high", "low", "close"]] / 100
        b[["open", "high", "low", "close"]] += 1.1 - 0.01
        before = b.copy()
        e = float(b["open"].iloc[100])
        t = {"symbol": "EURUSD", "side": 1, "entry_time": b["time"].iloc[100], "entry": e, "sl": e - 0.0015, "tp": e + 0.003}
        trade_chart(b, t, self.d / "eur.png")
        pd.testing.assert_frame_equal(b, before)
        self.assertIn("1.1", trade_summary(t))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            trade_chart(self.bars, trade(self.bars, side=0), self.d / "x.png")
        bad = trade(self.bars, entry_time=T0 - pd.Timedelta(days=3))
        with self.assertRaises(ValueError):
            trade_chart(self.bars, bad, self.d / "y.png")
        self.assertFalse((self.d / "y.png").exists())

    def test_no_future_in_proposal_chart(self):
        """Öneri grafiğinde giriş barı ve sonrası çizilmemeli (gelecek bilgisi yok)."""
        import app.charts as ch
        seen = {}
        orig = ch._candles
        ch._candles = lambda ax, df, x0: (seen.update(last=df["time"].iloc[-1]), orig(ax, df, x0))[1]
        try:
            trade_chart(self.bars, trade(self.bars, i=150, done=False), self.d / "p.png")
        finally:
            ch._candles = orig
        self.assertEqual(seen["last"], self.bars["time"].iloc[149])                 # son kapanmış bar
        with self.assertRaises(ValueError):
            trade_chart(self.bars, trade(self.bars, i=0, done=False), self.d / "q.png")      # geçmiş yok


class TestSummary(unittest.TestCase):
    def test_closed(self):
        b = walk()
        s = trade_summary(trade(b), notes=["1H yön yukarı", "PFG: GO"])
        for w in ("XAUUSD LONG işlemi", "SL", "TP", "1:2.0", "Lot 0.07", "%0.70", "güveni %62", "TP, +70$", "+2.00R", "Neden: 1H yön yukarı; PFG: GO"):
            self.assertIn(w, s)

    def test_proposal_and_short_and_fast(self):
        b = walk()
        s = trade_summary(trade(b, side=-1, done=False))
        self.assertIn("SHORT ÖNERİSİ (henüz açılmadı)", s)
        self.assertNotIn("Sonuç", s)
        f = trade_summary(trade(b, fast=True, hold_min=5.0))
        self.assertIn("5 dk içinde çıktı", f)

    def test_loss(self):
        b = walk()
        s = trade_summary(trade(b, reason="SL", pnl=-35.0, r=-1.0))
        self.assertIn("SL, -35$ (-1.00R)", s)


class TestReport(unittest.TestCase):
    def test_from_backtest(self):
        bars = gold_bars(n=120, mods={12: dict(high=103.2, close=103.0), 52: dict(low=98.0, close=98.2)})
        res = run_backtest([stream(bars, [10, 50])], BtConfig(window_et=None))
        self.assertEqual(res.metrics["n"], 2)
        d = Path(tempfile.mkdtemp())
        out = save_trade_report(res.trades, bars, d)
        self.assertEqual(len(out), 2)
        for p, txt in out:
            self.assertTrue(is_png(p) and "XAUUSD" in txt)
        ex = save_trade_report(res.trades, bars, d / "ex", max_charts=2, select="extremes")
        self.assertEqual(len(ex), 2)
        joined = " ".join(t for _, t in ex)
        self.assertIn("TP, +75$", joined)
        self.assertIn("SL, -", joined)
        with self.assertRaises(ValueError):
            save_trade_report(res.trades, bars, d, select="x")
        self.assertEqual(save_trade_report(res.trades.iloc[0:0], bars, d), [])


if __name__ == "__main__":
    unittest.main()
