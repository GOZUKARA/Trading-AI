"""Haber takvimi (MT5'ten MQL5 script ile CSV) ve ±N saat işlem yasağı. Güvenli taraf: şüphede ENGELLE."""
from __future__ import annotations

import csv
import io
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import constants as c
from .timeutil import BrokerClock

MAX_FILE_BYTES = 20 * 1024 * 1024
_FMT = "%Y.%m.%d %H:%M"
HEADER = ["time", "currency", "importance", "event"]


class NewsError(ValueError):
    pass


def default_calendar_path() -> Path:
    """MQL5 script FILE_COMMON ile buraya yazar."""
    base = os.environ.get("APPDATA") or str(Path.home())
    return Path(base) / "MetaQuotes" / "Terminal" / "Common" / "Files" / "xau_news.csv"


@dataclass
class Calendar:
    events: pd.DataFrame          # time (UTC), currency, importance, event
    cov_start: pd.Timestamp       # UTC
    cov_end: pd.Timestamp         # UTC


def _parse_time(s: str) -> pd.Timestamp:
    try:
        return pd.Timestamp(datetime.strptime(s.strip(), _FMT), tz="UTC")   # sunucu saati, UTC etiketli
    except ValueError as e:
        raise NewsError(f"geçersiz zaman: {s!r}") from e


def load_calendar(path: Path, clock: BrokerClock) -> Calendar:
    path = Path(path)
    if not path.exists():
        raise NewsError("haber dosyası yok")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise NewsError("haber dosyası çok büyük")
    text = path.read_bytes().decode("utf-8", errors="replace").lstrip("\ufeff")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines or not lines[0].startswith("#range,"):
        raise NewsError("kapsam satırı (#range) yok")
    parts = lines[0].split(",")
    if len(parts) != 3:
        raise NewsError("kapsam satırı bozuk")
    cov_s, cov_e = _parse_time(parts[1]), _parse_time(parts[2])
    if cov_e <= cov_s:
        raise NewsError("kapsam aralığı geçersiz")
    rows = list(csv.reader(io.StringIO("\n".join(lines[1:]))))
    if not rows or [h.strip() for h in rows[0]] != HEADER:
        raise NewsError("başlık satırı geçersiz")
    recs = []
    for r in rows[1:]:
        if len(r) < 4:
            raise NewsError(f"bozuk satır: {r!r}")
        cur = r[1].strip().upper()
        if len(cur) != 3 or not cur.isalpha():
            raise NewsError(f"geçersiz para birimi: {r[1]!r}")
        try:
            imp = int(r[2])
        except ValueError as e:
            raise NewsError(f"geçersiz önem: {r[2]!r}") from e
        if imp not in (0, 1, 2, 3):
            raise NewsError(f"geçersiz önem: {imp}")
        recs.append((_parse_time(r[0]), cur, imp, ",".join(r[3:]).strip()[:200]))
    ev = pd.DataFrame(recs, columns=["time", "currency", "importance", "event"])
    if ev.empty:
        ev = pd.DataFrame({"time": pd.Series(dtype="datetime64[ns, UTC]"), "currency": pd.Series(dtype=str),
                           "importance": pd.Series(dtype="int64"), "event": pd.Series(dtype=str)})
    else:
        ev["time"] = clock.to_utc(ev["time"])
        ev = ev.drop_duplicates(["time", "currency", "event"]).sort_values("time").reset_index(drop=True)
    return Calendar(ev, clock.to_utc(cov_s), clock.to_utc(cov_e))


def _ns(x) -> np.ndarray:
    return pd.DatetimeIndex(x).as_unit("ns").asi8


class NewsFilter:
    def __init__(self, cal: Calendar, block_hours: float = c.NEWS_BLOCK_HOURS,
                 min_importance: int = 3, currencies: tuple = ("USD",)) -> None:
        if block_hours <= 0:
            raise ValueError("block_hours > 0 olmalı")
        ev = cal.events
        ev = ev[(ev["importance"] >= min_importance) & (ev["currency"].isin(currencies))]
        ev = ev.sort_values("time").reset_index(drop=True)
        self._t = _ns(ev["time"]) if len(ev) else np.array([], dtype="int64")
        self._names = ev["event"].tolist()
        self._block = int(block_hours * 3600 * 1e9)
        self._cs, self._ce = _ns([cal.cov_start])[0], _ns([cal.cov_end])[0]

    def _nearest(self, ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(self._t)
        if n == 0:
            return np.full(len(ns), np.iinfo("int64").max), np.zeros(len(ns), dtype=int)
        pos = np.searchsorted(self._t, ns)
        li, ri = np.clip(pos - 1, 0, n - 1), np.clip(pos, 0, n - 1)
        dl, dr = np.abs(ns - self._t[li]), np.abs(ns - self._t[ri])
        return np.where(dl <= dr, dl, dr), np.where(dl <= dr, li, ri)

    def blocked_mask(self, times) -> np.ndarray:
        ns = _ns(times)
        dist, _ = self._nearest(ns)
        uncovered = (ns < self._cs) | (ns > self._ce)
        return (dist <= self._block) | uncovered

    def check(self, ts) -> tuple[bool, str]:
        ts = pd.Timestamp(ts)
        if ts.tzinfo is None:
            raise ValueError("UTC tz-aware zaman gerekli")
        ns = _ns([ts])
        if ns[0] < self._cs or ns[0] > self._ce:
            return True, "takvim kapsamı dışı"
        dist, idx = self._nearest(ns)
        if dist[0] <= self._block:
            when = pd.Timestamp(int(self._t[idx[0]]), tz="UTC")
            return True, f"haber ±{self._block / 3.6e12:g}sa: {self._names[idx[0]]} @ {when:%Y-%m-%d %H:%M} UTC"
        return False, ""

    def is_blocked(self, ts) -> bool:
        return self.check(ts)[0]

    def next_block_start(self, ts) -> pd.Timestamp | None:
        """Sonraki yasak pencerenin başlangıcı (işlemi bundan önce kapatmak için)."""
        ns = _ns([pd.Timestamp(ts)])[0]
        i = np.searchsorted(self._t, ns + self._block, side="right")
        if i >= len(self._t):
            return None
        return pd.Timestamp(int(self._t[i]) - self._block, tz="UTC")

    def span_blocked(self, start, end) -> bool:
        """[start, end] aralığı herhangi bir yasak pencereyle kesişiyor mu (veya kapsam dışı mı)?"""
        s, e = _ns([pd.Timestamp(start)])[0], _ns([pd.Timestamp(end)])[0]
        if s < self._cs or e > self._ce:
            return True
        i = np.searchsorted(self._t, s - self._block, side="left")   # t >= s-block
        return bool(i < len(self._t) and self._t[i] <= e + self._block)
