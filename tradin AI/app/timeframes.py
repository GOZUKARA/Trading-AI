"""Zaman dilimi tanımları ve OHLC resample."""
from __future__ import annotations

import pandas as pd

TF_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1H": 60, "2H": 120, "4H": 240}
OHLC_COLS = ["time", "open", "high", "low", "close", "tick_volume", "spread"]


def validate_tf(tf: str) -> int:
    if tf not in TF_MINUTES:
        raise ValueError(f"desteklenmeyen zaman dilimi: {tf!r}")
    return TF_MINUTES[tf]


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "time": pd.Series(dtype="datetime64[ns, UTC]"),
        "open": pd.Series(dtype="float64"), "high": pd.Series(dtype="float64"),
        "low": pd.Series(dtype="float64"), "close": pd.Series(dtype="float64"),
        "tick_volume": pd.Series(dtype="int64"), "spread": pd.Series(dtype="int64"),
    })


def resample_ohlc(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Küçük zaman diliminden büyüğe. Bin başı UTC gün başına hizalı."""
    m = validate_tf(tf)
    if df.empty:
        return empty_frame()
    r = df.set_index("time").resample(f"{m}min", origin="start_day", closed="left", label="left")
    out = r.agg({"open": "first", "high": "max", "low": "min", "close": "last",
                 "tick_volume": "sum", "spread": "mean"})
    out = out.dropna(subset=["open"]).reset_index()
    out["spread"] = out["spread"].round().astype("int64")
    out["tick_volume"] = out["tick_volume"].astype("int64")
    return out[OHLC_COLS]
