"""Ek göstergeler: ADX (Wilder) ve günlük sıfırlanan VWAP. EMA/ATR için features.py'ye bak.
Hepsi nedensel: bar i değeri yalnızca <= i verisini kullanır."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ten_am import to_ny


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    up, dn = h.diff(), -l.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    a = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0.0)


def trading_day_key(times: pd.Series) -> pd.Series:
    """İşlem günü: New York 17:00 döngüsü (risk motoruyla aynı)."""
    return (to_ny(times) - pd.Timedelta(hours=17)).dt.floor("D")


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """Tipik fiyat * hacim, işlem günü başında sıfırlanır. Hacim = tick hacmi (CFD'de gerçek hacim yok)."""
    tp = (df["high"] + df["low"] + df["close"]) / 3
    v = df["tick_volume"].astype("float64").clip(lower=1.0)
    key = trading_day_key(df["time"])
    return (tp * v).groupby(key).cumsum() / v.groupby(key).cumsum()
