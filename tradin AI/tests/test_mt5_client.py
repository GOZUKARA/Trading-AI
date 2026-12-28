import unittest
from collections import namedtuple
from datetime import datetime, timedelta, timezone

import numpy as np

from app.mt5_client import CHUNK_BARS, Mt5Error, Mt5Provider

U = timezone.utc
Acc = namedtuple("Acc", "login server leverage balance trade_mode")
Tick = namedtuple("Tick", "time")
DT = [("time", "<i8"), ("open", "<f8"), ("high", "<f8"), ("low", "<f8"), ("close", "<f8"),
      ("tick_volume", "<u8"), ("spread", "<i4"), ("real_volume", "<u8")]


class FakeMt5:
    TIMEFRAME_M1, TIMEFRAME_M5, TIMEFRAME_M15, TIMEFRAME_M30 = 1, 5, 15, 30
    TIMEFRAME_H1, TIMEFRAME_H2, TIMEFRAME_H4 = 60, 120, 240
    ACCOUNT_TRADE_MODE_DEMO = 0

    def __init__(self, init_ok=True, sym_ok=True, trade_mode=0, bars=None, tick=None):
        self.init_ok, self.sym_ok, self.trade_mode = init_ok, sym_ok, trade_mode
        self.bars, self.tick = bars, tick
        self.init_kwargs, self.calls, self.down = None, [], False

    def initialize(self, **kw): self.init_kwargs = kw; return self.init_ok
    def last_error(self): return (-1, "fake hata")
    def symbol_select(self, s, e): return self.sym_ok
    def shutdown(self): self.down = True
    def account_info(self): return Acc(1, "Demo", 100, 5000.0, self.trade_mode)
    def symbol_info_tick(self, s): return self.tick

    def copy_rates_range(self, sym, tf, a, b):
        self.calls.append((tf, a, b))
        if self.bars is None:
            return None
        lo, hi = a.timestamp(), b.timestamp()
        return np.array([x for x in self.bars if lo <= x[0] <= hi], dtype=DT)


def bars(start_epoch, n, step=300):
    return [(start_epoch + i * step, 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 10, 20, 0) for i in range(n)]


class TestMt5(unittest.TestCase):
    def test_active_terminal_connect(self):
        m = FakeMt5(); p = Mt5Provider(m)
        acc = p.connect(use_active=True)
        self.assertEqual(m.init_kwargs, {})
        self.assertTrue(acc["is_demo"])

    def test_explicit_connect_passes_creds(self):
        m = FakeMt5(); p = Mt5Provider(m)
        p.connect(server="S", login=5, password="pw", use_active=False, path="C:/t.exe")
        self.assertEqual(m.init_kwargs, {"login": 5, "password": "pw", "server": "S", "path": "C:/t.exe"})

    def test_explicit_missing_creds(self):
        with self.assertRaises(Mt5Error):
            Mt5Provider(FakeMt5()).connect(server="S", login=0, password="", use_active=False)

    def test_init_fail_no_password_leak(self):
        m = FakeMt5(init_ok=False)
        with self.assertRaises(Mt5Error) as cx:
            Mt5Provider(m).connect(server="S", login=5, password="GIZLI", use_active=False)
        self.assertNotIn("GIZLI", str(cx.exception))

    def test_symbol_fail_shuts_down(self):
        m = FakeMt5(sym_ok=False)
        with self.assertRaises(Mt5Error):
            Mt5Provider(m).connect()
        self.assertTrue(m.down)

    def test_live_flag(self):
        p = Mt5Provider(FakeMt5(trade_mode=2))
        self.assertFalse(p.connect()["is_demo"])

    def test_fetch_requires_connection(self):
        with self.assertRaises(Mt5Error):
            Mt5Provider(FakeMt5()).fetch("XAUUSD", "5m", datetime(2024, 1, 1, tzinfo=U), datetime(2024, 1, 2, tzinfo=U))

    def test_fetch_offset_and_incomplete_bar(self):
        s = datetime(2024, 1, 2, 0, 0, tzinfo=U)
        off = 3
        # broker zamanı = UTC + 3 saat
        data = bars(int((s + timedelta(hours=off)).timestamp()), 12)
        m = FakeMt5(bars=data); p = Mt5Provider(m, offset_hours=off); p.connect()
        now = s + timedelta(minutes=57)   # 12. bar (55-60) henüz bitmedi
        df = p.fetch("XAUUSD", "5m", s, s + timedelta(hours=1), now=now)
        self.assertEqual(df["time"].iloc[0], s)             # UTC'ye çevrildi
        self.assertEqual(len(df), 11)                       # bitmemiş bar atıldı
        self.assertEqual(df["time"].iloc[-1], s + timedelta(minutes=50))

    def test_fetch_dst_clock(self):
        from app.timeutil import BrokerClock
        s = datetime(2024, 7, 2, 0, 0, tzinfo=U)                 # yaz: sunucu = UTC+3
        data = bars(int((s + timedelta(hours=3)).timestamp()), 6)
        m = FakeMt5(bars=data); p = Mt5Provider(m, clock=BrokerClock(2.0, True)); p.connect()
        df = p.fetch("XAUUSD", "5m", s, s + timedelta(hours=1), now=s + timedelta(days=1))
        self.assertEqual(df["time"].iloc[0], s)
        self.assertEqual(len(df), 6)

    def test_fetch_error_and_empty(self):
        s = datetime(2024, 1, 2, tzinfo=U)
        m = FakeMt5(bars=None); p = Mt5Provider(m); p.connect()
        with self.assertRaises(Mt5Error):
            p.fetch("XAUUSD", "5m", s, s + timedelta(hours=1))
        m.bars = []
        self.assertTrue(p.fetch("XAUUSD", "5m", s, s + timedelta(hours=1)).empty)

    def test_chunking(self):
        s = datetime(2024, 1, 1, tzinfo=U)
        m = FakeMt5(bars=[]); p = Mt5Provider(m); p.connect()
        p.fetch("XAUUSD", "5m", s, s + timedelta(minutes=5 * CHUNK_BARS * 2 + 5))
        self.assertEqual(len(m.calls), 3)

    def test_server_offset_detect(self):
        now = 1_700_000_000.0
        p = Mt5Provider(FakeMt5(tick=Tick(int(now + 3 * 3600))))
        self.assertEqual(p.detect_server_offset(now=now), 3.0)
        p = Mt5Provider(FakeMt5(tick=Tick(int(now - 40 * 3600))))      # bayat tick
        self.assertIsNone(p.detect_server_offset(now=now))
        self.assertIsNone(Mt5Provider(FakeMt5(tick=None)).detect_server_offset(now=now))

    def test_naive_rejected(self):
        p = Mt5Provider(FakeMt5(bars=[])); p.connect()
        with self.assertRaises(ValueError):
            p.fetch("XAUUSD", "5m", datetime(2024, 1, 1), datetime(2024, 1, 2))


if __name__ == "__main__":
    unittest.main()
