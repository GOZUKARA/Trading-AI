import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import Config, ConfigError, load_config, save_config
from app.news import Calendar, NewsError, NewsFilter, load_calendar
from app.timeutil import BrokerClock, us_dst_bounds

T = lambda s: pd.Timestamp(s, tz="UTC")
CLK = BrokerClock(2.0, True)


class TestClock(unittest.TestCase):
    def test_winter_summer(self):
        self.assertEqual(CLK.from_utc(T("2024-01-16 12:00")), T("2024-01-16 14:00"))
        self.assertEqual(CLK.from_utc(T("2024-07-16 12:00")), T("2024-07-16 15:00"))

    def test_bounds_2024(self):
        s, e = us_dst_bounds(2024)
        self.assertEqual((s, e), (T("2024-03-10"), T("2024-11-03")))

    def test_roundtrip_midweek_series(self):
        days = pd.date_range("2024-01-02 10:00", "2024-12-20 10:00", freq="7D", tz="UTC")  # hep Salı
        s = pd.Series(days)
        pd.testing.assert_series_equal(CLK.to_utc(CLK.from_utc(s)), s)

    def test_fixed_clock(self):
        f = BrokerClock(3.0, False)
        self.assertEqual(f.from_utc(T("2024-01-16 12:00")), T("2024-01-16 15:00"))
        self.assertEqual(f.from_utc(T("2024-07-16 12:00")), T("2024-07-16 15:00"))

    def test_naive_rejected(self):
        with self.assertRaises(ValueError):
            CLK.to_utc(pd.Timestamp("2024-01-01"))


def write_csv(tmp, rows, rng=("2024.01.01 00:00", "2024.12.31 00:00"), head="time,currency,importance,event"):
    p = Path(tmp) / "n.csv"
    p.write_text(f"#range,{rng[0]},{rng[1]}\n{head}\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return p


class TestNews(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        # NFP: 2024-03-08 13:30 UTC (kış, sunucu 15:30)
        self.p = write_csv(self.tmp, [
            '2024.03.08 15:30,USD,3,"Non-Farm Payrolls, Mar"',
            "2024.03.08 16:00,EUR,3,Euro olayi",
            "2024.03.12 15:30,USD,2,Orta olay",
        ])
        self.cal = load_calendar(self.p, CLK)
        self.f = NewsFilter(self.cal)          # USD, önem>=3

    def test_server_to_utc(self):
        self.assertEqual(self.cal.events["time"].iloc[0], T("2024-03-08 13:30"))
        self.assertIn("Non-Farm Payrolls, Mar", self.cal.events["event"].iloc[0])

    def test_boundaries(self):
        e = T("2024-03-08 13:30")
        h = pd.Timedelta(hours=4)
        self.assertFalse(self.f.is_blocked(e - h - pd.Timedelta(minutes=1)))   # 4:01 önce serbest
        self.assertTrue(self.f.is_blocked(e - h))                              # tam 4:00 yasak
        self.assertTrue(self.f.is_blocked(e - h + pd.Timedelta(minutes=1)))    # 3:59 önce yasak
        self.assertTrue(self.f.is_blocked(e + h - pd.Timedelta(minutes=1)))
        self.assertTrue(self.f.is_blocked(e + h))
        self.assertFalse(self.f.is_blocked(e + h + pd.Timedelta(minutes=1)))

    def test_filters(self):
        self.assertFalse(self.f.is_blocked(T("2024-03-12 13:30")))             # orta önem
        self.assertTrue(self.f.is_blocked(T("2024-03-08 14:00")))                  # NFP yakın
        f2 = NewsFilter(self.cal, min_importance=2)
        self.assertTrue(f2.is_blocked(T("2024-03-12 13:30")))
        f3 = NewsFilter(self.cal, currencies=("EUR",))
        self.assertTrue(f3.is_blocked(T("2024-03-08 14:00")))                  # EUR 14:00 UTC

    def test_uncovered_is_blocked(self):
        b, why = self.f.check(T("2025-06-01 12:00"))
        self.assertTrue(b)
        self.assertIn("kapsam", why)
        self.assertTrue(self.f.is_blocked(T("2023-06-01 12:00")))

    def test_reason(self):
        b, why = self.f.check(T("2024-03-08 12:00"))
        self.assertTrue(b)
        self.assertIn("Non-Farm", why)

    def test_mask_equals_scalar(self):
        idx = pd.date_range("2024-03-07", "2024-03-14", freq="5min", tz="UTC")
        m = self.f.blocked_mask(idx)
        sample = np.random.default_rng(0).choice(len(idx), 200, replace=False)
        for i in sample:
            self.assertEqual(bool(m[i]), self.f.is_blocked(idx[i]))
        self.assertTrue(m.any() and not m.all())

    def test_next_block_start(self):
        self.assertEqual(self.f.next_block_start(T("2024-03-01 00:00")), T("2024-03-08 09:30"))
        self.assertIsNone(self.f.next_block_start(T("2024-03-09 00:00")))

    def test_span(self):
        self.assertTrue(self.f.span_blocked(T("2024-03-08 05:00"), T("2024-03-08 09:35")))
        self.assertFalse(self.f.span_blocked(T("2024-03-08 05:00"), T("2024-03-08 09:29")))
        self.assertFalse(self.f.span_blocked(T("2024-03-08 17:31"), T("2024-03-08 20:00")))
        self.assertTrue(self.f.span_blocked(T("2024-03-08 17:29"), T("2024-03-08 20:00")))

    def test_no_events_matching(self):
        f = NewsFilter(self.cal, currencies=("JPY",))
        self.assertFalse(f.is_blocked(T("2024-03-08 14:00")))
        self.assertTrue(f.is_blocked(T("2030-01-01")))                         # kapsam dışı hâlâ yasak

    def test_naive_rejected(self):
        with self.assertRaises(ValueError):
            self.f.check(pd.Timestamp("2024-03-08 14:00"))

    def test_bad_files(self):
        d = Path(self.tmp)
        with self.assertRaises(NewsError):
            load_calendar(d / "yok.csv", CLK)
        (d / "a.csv").write_text("time,currency,importance,event\n", encoding="utf-8")
        with self.assertRaises(NewsError):
            load_calendar(d / "a.csv", CLK)                                    # #range yok
        for rows in (["2024.03.08 15:30,USD,9,x"], ["2024.03.08 15:30,US1,3,x"],
                     ["bozuk,USD,3,x"], ["2024.03.08 15:30,USD,abc,x"], ["tek,sutun"]):
            with self.assertRaises(NewsError):
                load_calendar(write_csv(self.tmp, rows), CLK)
        with self.assertRaises(NewsError):
            load_calendar(write_csv(self.tmp, [], head="a,b,c,d"), CLK)
        with self.assertRaises(NewsError):
            load_calendar(write_csv(self.tmp, [], rng=("2024.12.31 00:00", "2024.01.01 00:00")), CLK)

    def test_empty_calendar_ok(self):
        cal = load_calendar(write_csv(self.tmp, []), CLK)
        self.assertFalse(NewsFilter(cal).is_blocked(T("2024-06-03 12:00")))

    def test_huge_file_rejected(self):
        import app.news as n
        old, n.MAX_FILE_BYTES = n.MAX_FILE_BYTES, 10
        try:
            with self.assertRaises(NewsError):
                load_calendar(self.p, CLK)
        finally:
            n.MAX_FILE_BYTES = old

    def test_summer_event_dst(self):
        p = write_csv(self.tmp, ["2024.07.05 16:30,USD,3,NFP yaz"], rng=("2024.06.01 00:00", "2024.08.01 00:00"))
        cal = load_calendar(p, CLK)
        self.assertEqual(cal.events["time"].iloc[0], T("2024-07-05 13:30"))   # yaz: +3


class TestConfigNews(unittest.TestCase):
    def test_clock_and_roundtrip(self):
        d = Path(tempfile.mkdtemp())
        with self.assertRaises(ConfigError):
            Config().clock()
        cfg = Config(broker_utc_offset_hours=2.0, news_currencies=("USD", "EUR"))
        cfg2 = load_config(save_config(cfg, d / "c.json"))
        self.assertEqual(cfg2.news_currencies, ("USD", "EUR"))
        self.assertEqual(cfg2.clock(), BrokerClock(2.0, True))

    def test_validation(self):
        for bad in (Config(news_min_importance=5), Config(news_currencies=()),
                    Config(news_currencies=("usd",)), Config(broker_us_dst="evet")):
            with self.assertRaises(ConfigError):
                bad.validate()


if __name__ == "__main__":
    unittest.main()
