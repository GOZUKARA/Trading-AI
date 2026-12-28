"""Yerel veri önbelleği. Parquet (pyarrow varsa) yoksa csv.gz. Pickle YOK (güvenlik)."""
from __future__ import annotations

import importlib.util
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from .timeframes import OHLC_COLS, empty_frame, validate_tf

_SYMBOL_RE = re.compile(r"^[A-Z0-9]{3,12}$")


class Provider(Protocol):
    def fetch(self, symbol: str, tf: str, start: datetime, end: datetime) -> pd.DataFrame: ...


def _utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        raise ValueError("tarih UTC tz-aware olmalı")
    return dt.astimezone(timezone.utc)


def clean_ohlc(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Doğrula + temizle. (temiz_df, atılan_satır_sayısı)."""
    missing = set(OHLC_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"eksik kolon: {sorted(missing)}")
    if df.empty:
        return empty_frame(), 0
    d = df[OHLC_COLS].copy()
    d["time"] = pd.to_datetime(d["time"], utc=True)
    n0 = len(d)
    d = d.dropna()
    px = d[["open", "high", "low", "close"]].astype("float64")
    ok = (np.isfinite(px).all(axis=1) & (px["low"] > 0) & (px["high"] >= px["low"])
          & (px["high"] >= px["open"]) & (px["high"] >= px["close"])
          & (px["low"] <= px["open"]) & (px["low"] <= px["close"]))
    d = d[ok]
    dropped = n0 - len(d)
    d = d.drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)
    d["tick_volume"] = d["tick_volume"].astype("int64")
    d["spread"] = d["spread"].astype("int64")
    return d, dropped


class DataStore:
    def __init__(self, root: Path, provider: Provider | None = None) -> None:
        self.root = Path(root)
        self.provider = provider
        self._parquet = importlib.util.find_spec("pyarrow") is not None

    def _path(self, symbol: str, tf: str, ext: str) -> Path:
        if not _SYMBOL_RE.match(symbol):
            raise ValueError(f"geçersiz sembol: {symbol!r}")
        validate_tf(tf)
        return self.root / f"{symbol}_{tf}{ext}"

    def load(self, symbol: str, tf: str) -> pd.DataFrame | None:
        pq, gz = self._path(symbol, tf, ".parquet"), self._path(symbol, tf, ".csv.gz")
        if pq.exists() and self._parquet:
            df = pd.read_parquet(pq)
        elif gz.exists():
            df = pd.read_csv(gz)
        else:
            return None
        return clean_ohlc(df)[0]

    def save(self, symbol: str, tf: str, df: pd.DataFrame) -> Path:
        df, _ = clean_ohlc(df)
        self.root.mkdir(parents=True, exist_ok=True)
        final = self._path(symbol, tf, ".parquet" if self._parquet else ".csv.gz")
        tmp = final.with_name("tmp_" + final.name)
        try:
            df.to_parquet(tmp, index=False) if self._parquet else df.to_csv(tmp, index=False)
            os.replace(tmp, final)
        finally:
            if tmp.exists():
                tmp.unlink()
        return final

    def update(self, symbol: str, tf: str, start: datetime, end: datetime | None = None) -> pd.DataFrame:
        if self.provider is None:
            raise RuntimeError("provider yok")
        start = _utc(start)
        end = _utc(end) if end else datetime.now(timezone.utc)
        old = self.load(symbol, tf)
        if old is None or old.empty or start < old["time"].iloc[0]:
            fetch_start = start
        else:
            fetch_start = old["time"].iloc[-1].to_pydatetime()
        new = self.provider.fetch(symbol, tf, fetch_start, end)
        parts = [x for x in (old, new) if x is not None and not x.empty]
        merged, _ = clean_ohlc(pd.concat(parts, ignore_index=True)) if parts else (empty_frame(), 0)
        self.save(symbol, tf, merged)
        return merged
