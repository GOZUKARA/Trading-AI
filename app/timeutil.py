"""Broker sunucu saati <-> UTC. Çoğu XAUUSD brokeri: GMT+2 kış, GMT+3 yaz (ABD DST kuralı)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd


def _nth_sunday(year: int, month: int, n: int) -> date:
    first = 1 + (6 - date(year, month, 1).weekday()) % 7
    return date(year, month, first + 7 * (n - 1))


def us_dst_bounds(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """ABD DST: Mart 2. pazar -> Kasım 1. pazar (UTC gün başı; hafta sonu piyasa kapalı)."""
    return (pd.Timestamp(_nth_sunday(year, 3, 2), tz="UTC"),
            pd.Timestamp(_nth_sunday(year, 11, 1), tz="UTC"))


@dataclass(frozen=True)
class BrokerClock:
    base_hours: float = 2.0      # kış (DST dışı) ofseti
    us_dst: bool = True          # yazın +1 saat

    def _offsets(self, idx: pd.DatetimeIndex) -> np.ndarray:
        off = np.full(len(idx), float(self.base_hours))
        if self.us_dst and len(idx):
            for y in idx.year.unique():
                s, e = us_dst_bounds(int(y))
                off[(idx >= s) & (idx < e)] += 1.0
        return off

    def _shift(self, x, sign: int, offset_from_labels: bool):
        scalar = not isinstance(x, (pd.Series, pd.DatetimeIndex))
        idx = pd.DatetimeIndex([x] if scalar else x)
        if idx.tz is None:
            raise ValueError("tz-aware (UTC) zaman gerekli")
        idx = idx.tz_convert("UTC")
        off = self._offsets(idx)          # etiket zamanından da tahmin edilir (hafta içi doğru)
        res = idx + sign * pd.to_timedelta(off, unit="h")
        if scalar:
            return res[0]
        return pd.Series(res, index=x.index, name=x.name) if isinstance(x, pd.Series) else res

    def dst_active(self, ts) -> bool:
        """Bu UTC anında yaz saati (ABD kuralı) aktif mi?"""
        if not self.us_dst:
            return False
        return bool(self._offsets(pd.DatetimeIndex([pd.Timestamp(ts).tz_convert("UTC")]))[0] > self.base_hours)

    def from_utc(self, x):
        """UTC -> sunucu saati (UTC etiketiyle)."""
        return self._shift(x, +1, False)

    def to_utc(self, x):
        """Sunucu saati (UTC etiketli) -> gerçek UTC."""
        return self._shift(x, -1, True)


def base_from_detected(detected_hours: float, now_utc, us_dst: bool = True) -> float:
    """MT5'ten tespit edilen GÜNCEL ofseti (yazın DST dahil) kış/baz ofsetine çevir."""
    now = pd.Timestamp(now_utc)
    cur = BrokerClock(0.0, us_dst).from_utc(now) - now.tz_convert("UTC")
    return float(detected_hours) - cur.total_seconds() / 3600.0
