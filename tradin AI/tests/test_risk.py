import unittest
from collections import namedtuple

import numpy as np
import pandas as pd

from app.risk import (Position, RiskEngine, RiskLimits, SymbolLimits, can_close_manually,
                      earliest_manual_exit, risk_pct_for_confidence, trading_day)
from app.symbols import get_spec

GOLD = SymbolLimits.from_spec(get_spec("XAUUSD"))
EUR = SymbolLimits.from_spec(get_spec("EURUSD"))
TS = pd.Timestamp("2024-03-12 14:00", tz="UTC")


def eng(**kw):
    return RiskEngine(RiskLimits(**kw))


def long_gold(e, equity=5000.0, entry=2000.0, sl=1995.0, tp=2010.0, **kw):
    return e.assess(TS, GOLD, 1, entry, sl, tp, equity, **kw)


class TestSizing(unittest.TestCase):
    def test_gold_lot_floor(self):
        d = long_gold(eng())
        # zarar/lot = 5 * 100 = 500; hedef %0.75 = 37.5 -> 0.075 -> 0.07 lot
        self.assertTrue(d.approved)
        self.assertAlmostEqual(d.lots, 0.07)
        self.assertAlmostEqual(d.risk_usd, 35.0)
        self.assertAlmostEqual(d.risk_pct, 0.7)
        self.assertAlmostEqual(d.rr, 2.0)

    def test_eurusd_pip_value(self):
        d = eng().assess(TS, EUR, 1, 1.1000, 1.0980, 1.1040, 5000.0, target_risk_pct=1.0)
        # 20 pip = 0.0020 * 100000 = 200/lot; %1 = 50 -> 0.25 lot
        self.assertAlmostEqual(d.lots, 0.25)
        self.assertAlmostEqual(d.risk_usd, 50.0)

    def test_short(self):
        d = eng().assess(TS, GOLD, -1, 2000.0, 2005.0, 1990.0, 5000.0)
        self.assertTrue(d.approved)
        self.assertAlmostEqual(d.lots, 0.07)

    def test_cap_enforced(self):
        d = long_gold(eng(), target_risk_pct=5.0)
        self.assertTrue(d.approved)
        self.assertLessEqual(d.risk_pct, 2.0 + 1e-9)
        self.assertTrue(any("tavan" in n for n in d.notes))

    def test_slippage_and_commission_raise_cost(self):
        base = long_gold(eng())
        slip = long_gold(eng(slip_points=100))          # 1.0 fiyat kayması
        comm = long_gold(eng(commission_per_lot=7.0))
        self.assertLess(slip.lots, base.lots)
        self.assertLessEqual(comm.lots, base.lots)
        self.assertLessEqual(slip.risk_pct, 0.75 + 1e-9)

    def test_confidence_mapping(self):
        lim = RiskLimits()
        self.assertEqual(risk_pct_for_confidence(0.4, lim), 0.75)
        self.assertEqual(risk_pct_for_confidence(0.9, lim), 1.0)
        mid = risk_pct_for_confidence(0.625, lim)
        self.assertTrue(0.75 < mid < 1.0)
        self.assertEqual(risk_pct_for_confidence(float("nan"), lim), 0.75)


class TestMandatory(unittest.TestCase):
    def test_sl_tp_required_and_sides(self):
        e = eng()
        for kw, word in (({"sl": None}, "SL zorunlu"), ({"tp": None}, "TP zorunlu"),
                         ({"sl": float("nan")}, "SL zorunlu"), ({"sl": 2005.0}, "SL yanlış"),
                         ({"tp": 1990.0}, "TP yanlış"), ({"tp": 2002.0}, "risk/ödül")):
            d = long_gold(e, **kw)
            self.assertFalse(d.approved, kw)
            self.assertTrue(any(word in r for r in d.reasons), (kw, d.reasons))
            self.assertEqual(d.lots, 0.0)

    def test_bad_inputs(self):
        e = eng()
        self.assertFalse(long_gold(e, equity=0).approved)
        self.assertFalse(long_gold(e, equity=float("nan")).approved)
        self.assertFalse(long_gold(e, entry=-1).approved)
        self.assertFalse(e.assess(TS, GOLD, 0, 2000.0, 1995.0, 2010.0, 5000.0).approved)
        self.assertFalse(e.assess(TS, GOLD, 1, 2000.0, "x", 2010.0, 5000.0).approved)
        self.assertFalse(long_gold(e, target_risk_pct=0).approved)

    def test_broker_min_stop(self):
        g = SymbolLimits.from_spec(get_spec("XAUUSD"), stops_level_points=1000)   # 10.0
        d = eng().assess(TS, g, 1, 2000.0, 1995.0, 2010.0, 5000.0)
        self.assertFalse(d.approved)

    def test_invalid_limits(self):
        for bad in (dict(target_max_pct=3.0), dict(max_risk_pct=2.5), dict(target_min_pct=0)):
            with self.assertRaises(ValueError):
                RiskEngine(RiskLimits(**bad))


class TestMinLot(unittest.TestCase):
    def test_reject_when_min_lot_over_cap(self):
        d = long_gold(eng(), equity=200.0)               # min lot riski $5 = %2.5 > %2
        self.assertFalse(d.approved)

    def test_allow_above_target_within_cap(self):
        d = long_gold(eng(), equity=400.0)               # $5 = %1.25 <= %2
        self.assertTrue(d.approved)
        self.assertEqual(d.lots, 0.01)
        self.assertTrue(d.above_target)
        self.assertLessEqual(d.risk_pct, 2.0)


class TestMargin(unittest.TestCase):
    def test_margin_caps_lots(self):
        # çok dar SL -> büyük lot; marjin %50 * 5000 = 2500; 1 lot = 2000$ -> en çok 1.25 lot
        d = long_gold(eng(), sl=1999.8, tp=2000.5)
        self.assertTrue(d.approved)
        self.assertAlmostEqual(d.lots, 1.25)
        self.assertLessEqual(d.margin_usd, 2500.0 + 1e-6)
        self.assertTrue(any("marjin" in n for n in d.notes))

    def test_broker_margin_override(self):
        d = long_gold(eng(), sl=1999.8, tp=2000.5, margin_per_lot=4000.0)
        self.assertAlmostEqual(d.lots, 0.62)

    def test_open_margin_counts(self):
        e = eng()
        e.register_open(Position("a", "XAUUSD", 1, 1.0, 10.0, 2000.0, TS))
        d = long_gold(e, sl=1999.8, tp=2000.5)
        self.assertTrue(d.approved)
        self.assertLessEqual(d.lots, 0.25 + 1e-9)       # kalan marjin 500 / 2000


class TestDailyAndOpenLimits(unittest.TestCase):
    def test_daily_loss_budget_shrinks_then_blocks(self):
        e = eng()
        e.register_close("x", -140.0, TS, 5000.0)         # %2.8 kayıp; limit %3 = 150 -> bütçe 10
        d = long_gold(e)
        self.assertTrue(d.approved)
        self.assertAlmostEqual(d.lots, 0.02)                # 10$ bütçe / 500$ lot başı zarar
        self.assertLessEqual(d.risk_usd, 10.0 + 1e-9)
        e.register_close("y", -20.0, TS, 5000.0)
        d2 = long_gold(e)
        self.assertFalse(d2.approved)
        self.assertTrue(any("günlük" in r for r in d2.reasons))

    def test_day_rolls_at_1700_et(self):
        self.assertNotEqual(trading_day(pd.Timestamp("2024-01-16 21:59", tz="UTC")),
                            trading_day(pd.Timestamp("2024-01-16 22:00", tz="UTC")))     # kış: 17:00 ET = 22:00 UTC
        self.assertNotEqual(trading_day(pd.Timestamp("2024-07-16 20:59", tz="UTC")),
                            trading_day(pd.Timestamp("2024-07-16 21:00", tz="UTC")))     # yaz: 21:00 UTC
        e = eng()
        e.register_close("x", -200.0, pd.Timestamp("2024-01-16 20:00", tz="UTC"), 5000.0)
        self.assertFalse(e.assess(pd.Timestamp("2024-01-16 21:00", tz="UTC"), GOLD, 1, 2000., 1995., 2010., 5000.).approved)
        self.assertTrue(e.assess(pd.Timestamp("2024-01-16 22:30", tz="UTC"), GOLD, 1, 2000., 1995., 2010., 5000.).approved)

    def test_max_positions(self):
        e = eng(max_open_positions=1)
        e.register_open(Position("a", "XAUUSD", 1, 0.01, 1.0, 20.0, TS))
        d = long_gold(e)
        self.assertFalse(d.approved)
        self.assertTrue(any("pozisyon" in r for r in d.reasons))
        e.register_close("a", 0.0, TS, 5000.0)
        self.assertTrue(long_gold(e).approved)

    def test_open_risk_cap(self):
        e = eng()
        e.register_open(Position("a", "XAUUSD", 1, 0.3, 149.0, 100.0, TS))    # limit %3 = 150
        d = long_gold(e)                                       # kalan bütçe 1$ < min lot riski 5$
        self.assertFalse(d.approved)
        self.assertEqual(d.lots, 0.0)


class TestProperties(unittest.TestCase):
    def test_random_never_exceeds_cap_or_step(self):
        rng = np.random.default_rng(3)
        for _ in range(3000):
            eq = float(rng.uniform(300, 50000))
            sym, entry = (GOLD, float(rng.uniform(1500, 3000))) if rng.random() < .5 else (EUR, float(rng.uniform(0.9, 1.3)))
            sd = entry * float(rng.uniform(0.0003, 0.01))
            side = int(rng.choice([1, -1]))
            e = eng(slip_points=float(rng.uniform(0, 30)), commission_per_lot=float(rng.uniform(0, 8)))
            tgt = float(rng.uniform(0.2, 4.0))
            d = e.assess(TS, sym, side, entry, entry - side * sd, entry + side * sd * rng.uniform(1, 4), eq, target_risk_pct=tgt)
            if not d.approved:
                continue
            self.assertLessEqual(d.risk_pct, 2.0 + 1e-6)
            self.assertLessEqual(d.margin_usd, 0.5 * eq + 1e-6)
            self.assertGreaterEqual(d.lots, sym.volume_min - 1e-12)
            self.assertAlmostEqual(d.lots / sym.volume_step, round(d.lots / sym.volume_step), places=6)
            if not d.above_target:
                self.assertLessEqual(d.risk_pct, min(tgt, 2.0) + 1e-6)


class TestMinHold(unittest.TestCase):
    def test_min_hold(self):
        t0 = pd.Timestamp("2024-03-12 14:00", tz="UTC")
        self.assertEqual(earliest_manual_exit(t0), t0 + pd.Timedelta(minutes=5))
        self.assertFalse(can_close_manually(t0, t0 + pd.Timedelta(minutes=4, seconds=59)))
        self.assertTrue(can_close_manually(t0, t0 + pd.Timedelta(minutes=5)))


class TestMt5Limits(unittest.TestCase):
    def test_symbol_limits_and_margin(self):
        from tests.test_mt5_client import FakeMt5
        from app.mt5_client import Mt5Error, Mt5Provider
        Info = namedtuple("Info", "trade_contract_size point volume_min volume_step volume_max trade_stops_level")

        class M(FakeMt5):
            ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 1
            def symbol_info(self, s): return Info(100.0, 0.01, 0.01, 0.01, 50.0, 30) if s == "XAUUSD" else None
            def order_calc_margin(self, t, s, v, p): return p * 100 / 100 if t == 0 else None

        p = Mt5Provider(M()); p.connect()
        lim = p.symbol_limits("XAUUSD")
        self.assertEqual((lim.contract_size, lim.volume_max, lim.stops_level_points), (100.0, 50.0, 30.0))
        self.assertEqual(p.margin_per_lot("XAUUSD", 1, 2000.0), 2000.0)
        self.assertIsNone(p.margin_per_lot("XAUUSD", -1, 2000.0))
        with self.assertRaises(Mt5Error):
            p.symbol_limits("YOK")


if __name__ == "__main__":
    unittest.main()
