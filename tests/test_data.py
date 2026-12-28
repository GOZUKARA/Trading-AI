import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import Config, ConfigError
from app.data_store import DataStore, clean_ohlc
from app.synthetic import SyntheticProvider
from app.timeframes import OHLC_COLS, resample_ohlc, validate_tf

U = timezone.utc


def dt(*a):
    return datetime(*a, tzinfo=U)


class TestTimeframes(unittest.TestCase):
    def test_validate(self):
        for bad in ("../x", "3m", "", "5M"):
            with self.assertRaises(ValueError):
                validate_tf(bad)

    def test_resample_values(self):
        t = pd.date_range("2024-01-02", periods=10, freq="1min", tz="UTC")
        df = pd.DataFrame({"time": t, "open": range(10, 20), "high": range(20, 30),
                           "low": range(0, 10), "close": range(11, 21),
                           "tick_volume": [1] * 10, "spread": [10] * 10})
        r = resample_ohlc(df, "5m")
        self.assertEqual(len(r), 2)
        self.assertEqual(r.loc[0, ["open", "high", "low", "close", "tick_volume"]].tolist(),
                         [10, 24, 0, 15, 5])
        self.assertEqual(r.loc[1, ["open", "close"]].tolist(), [15, 20])


class TestSynthetic(unittest.TestCase):
    def test_valid_deterministic_no_weekend(self):
        p = SyntheticProvider(1)
        a = p.fetch("XAUUSD", "5m", dt(2022, 3, 1), dt(2022, 3, 15))
        b = SyntheticProvider(1).fetch("XAUUSD", "5m", dt(2022, 3, 1), dt(2022, 3, 15))
        pd.testing.assert_frame_equal(a, b)
        clean, dropped = clean_ohlc(a)
        self.assertEqual(dropped, 0)
        self.assertFalse((a["time"].dt.weekday == 5).any())
        self.assertGreater(len(a), 1000)

    def test_prefix_stable(self):
        p = SyntheticProvider(3)
        short = p.fetch("XAUUSD", "1H", dt(2022, 3, 1), dt(2022, 3, 8))
        long = p.fetch("XAUUSD", "1H", dt(2022, 3, 1), dt(2022, 3, 20))
        pd.testing.assert_frame_equal(short, long.iloc[:len(short)].reset_index(drop=True))

    def test_naive_rejected(self):
        with self.assertRaises(ValueError):
            SyntheticProvider().fetch("XAUUSD", "5m", datetime(2022, 3, 1), datetime(2022, 3, 2))


class TestStore(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.p = SyntheticProvider(7)
        self.s = DataStore(self.root, self.p)

    def test_incremental_equals_full(self):
        self.s.update("XAUUSD", "5m", dt(2022, 3, 1), dt(2022, 3, 8))
        inc = self.s.update("XAUUSD", "5m", dt(2022, 3, 1), dt(2022, 3, 15))
        full = self.p.fetch("XAUUSD", "5m", dt(2022, 3, 1), dt(2022, 3, 15))
        pd.testing.assert_frame_equal(inc, full)

    def test_idempotent(self):
        a = self.s.update("XAUUSD", "1H", dt(2022, 3, 1), dt(2022, 3, 8))
        b = self.s.update("XAUUSD", "1H", dt(2022, 3, 1), dt(2022, 3, 8))
        pd.testing.assert_frame_equal(a, b)

    def test_backfill(self):
        self.s.update("XAUUSD", "1H", dt(2022, 3, 8), dt(2022, 3, 15))
        got = self.s.update("XAUUSD", "1H", dt(2022, 3, 1), dt(2022, 3, 15))
        full = self.p.fetch("XAUUSD", "1H", dt(2022, 3, 1), dt(2022, 3, 15))
        pd.testing.assert_frame_equal(got, full)

    def test_roundtrip_load(self):
        a = self.s.update("XAUUSD", "4H", dt(2022, 3, 1), dt(2022, 3, 15))
        pd.testing.assert_frame_equal(self.s.load("XAUUSD", "4H"), a)

    def test_clean_drops_bad_rows(self):
        t = pd.date_range("2024-01-02", periods=4, freq="5min", tz="UTC")
        df = pd.DataFrame({"time": t, "open": [10, 10, 10, np.nan], "high": [11, 9, 11, 11],
                           "low": [9, 8, 9, 9], "close": [10, 10, 10, 10],
                           "tick_volume": [1] * 4, "spread": [1] * 4})
        out, dropped = clean_ohlc(df)
        self.assertEqual((len(out), dropped), (2, 2))

    def test_dupes_and_order(self):
        t = pd.to_datetime(["2024-01-02 00:05", "2024-01-02 00:00", "2024-01-02 00:05"], utc=True)
        df = pd.DataFrame({"time": t, "open": [1, 1, 2], "high": [3, 3, 3], "low": [0.5] * 3,
                           "close": [2, 2, 2], "tick_volume": [1] * 3, "spread": [1] * 3})
        out, _ = clean_ohlc(df)
        self.assertTrue(out["time"].is_monotonic_increasing)
        self.assertEqual(len(out), 2)
        self.assertEqual(out.loc[1, "open"], 2)   # son kayıt kazanır

    def test_missing_columns(self):
        with self.assertRaises(ValueError):
            clean_ohlc(pd.DataFrame({"time": [1]}))

    def test_path_traversal_rejected(self):
        for sym in ("../evil", "XAU/USD", "xauusd", ""):
            with self.assertRaises(ValueError):
                self.s.load(sym, "5m")
        with self.assertRaises(ValueError):
            self.s.load("XAUUSD", "../5m")

    def test_naive_dates_rejected(self):
        with self.assertRaises(ValueError):
            self.s.update("XAUUSD", "5m", datetime(2022, 3, 1), dt(2022, 3, 8))


class TestConfigOffset(unittest.TestCase):
    def test_offset(self):
        Config(broker_utc_offset_hours=3).validate()
        Config(broker_utc_offset_hours=None).validate()
        with self.assertRaises(ConfigError):
            Config(broker_utc_offset_hours=30).validate()


if __name__ == "__main__":
    unittest.main()
