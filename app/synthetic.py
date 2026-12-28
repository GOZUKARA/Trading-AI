"""Sentetik XAUUSD verisi. SADECE test/duman testi. Gerçek eğitimde kullanılmaz."""
from __future__ import annotations

import zlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .symbols import SymbolSpec, get_spec
from .timeframes import OHLC_COLS, TF_MINUTES, empty_frame, resample_ohlc, validate_tf

ANCHOR = pd.Timestamp("2022-01-01", tz="UTC")


class SyntheticProvider:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._cache: dict[str, tuple[pd.Timestamp, pd.DataFrame]] = {}

    def _m1(self, end: pd.Timestamp, spec: SymbolSpec) -> pd.DataFrame:
        cached = self._cache.get(spec.name)
        if cached and end <= cached[0]:
            return cached[1]
        cover = end.normalize() + pd.Timedelta(days=1)
        df = self._build_m1(cover - pd.Timedelta(days=1), spec)
        self._cache[spec.name] = (cover, df)
        return df

    def _build_m1(self, end: pd.Timestamp, spec: SymbolSpec) -> pd.DataFrame:
        sym_seed = zlib.crc32(spec.name.encode())
        days = pd.date_range(ANCHOR.normalize(), end.normalize(), freq="D", tz="UTC")
        parts = []
        for d in days:
            rng = np.random.default_rng([self.seed, sym_seed, int(d.value // 86_400_000_000_000)])
            vol = spec.synthetic_vol * float(np.exp(rng.normal(0, 0.4)))
            drift = rng.normal(0, vol * 0.02)
            r = rng.normal(drift, vol, 1440)
            hn = np.abs(rng.normal(0, vol * 0.5, 1440))
            ln = np.abs(rng.normal(0, vol * 0.5, 1440))
            tv = rng.integers(20, 400, 1440)
            sp = rng.integers(spec.synthetic_spread[0], spec.synthetic_spread[1], 1440)
            idx = pd.date_range(d, periods=1440, freq="1min", tz="UTC")
            wd = d.weekday()   # 5=Cts 6=Paz
            open_mask = np.full(1440, wd < 5)
            if wd == 4:
                open_mask[22 * 60:] = False
            if wd == 6:
                open_mask[22 * 60:] = True
            parts.append(pd.DataFrame({"time": idx, "r": r * open_mask, "hn": hn, "ln": ln,
                                       "tv": tv, "sp": sp, "open_": open_mask}))
        df = pd.concat(parts, ignore_index=True)
        close = spec.synthetic_base * np.exp(df["r"].cumsum().to_numpy())
        open_ = np.concatenate([[spec.synthetic_base], close[:-1]])
        out = pd.DataFrame({
            "time": df["time"], "open": open_, "close": close,
            "high": np.maximum(open_, close) * (1 + df["hn"].to_numpy()),
            "low": np.minimum(open_, close) * (1 - df["ln"].to_numpy()),
            "tick_volume": df["tv"].astype("int64"), "spread": df["sp"].astype("int64"),
        })
        return out[df["open_"].to_numpy()][OHLC_COLS].reset_index(drop=True)

    def fetch(self, symbol: str, tf: str, start: datetime, end: datetime) -> pd.DataFrame:
        m = validate_tf(tf)
        spec = get_spec(symbol)
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("start/end UTC tz-aware olmalı")
        start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
        if start < ANCHOR:
            raise ValueError("sentetik veri 2022-01-01 öncesini desteklemez")
        if end <= start:
            return empty_frame()
        m1 = self._m1(end, spec)
        floor = start.floor(f"{m}min")
        m1 = m1[(m1["time"] >= floor) & (m1["time"] < end)]
        out = m1 if m == 1 else resample_ohlc(m1, tf)
        out = out[(out["time"] >= start) & (out["time"] < end)]
        # eksik (bitmemiş) son bar: end'e sığmayanı at
        out = out[out["time"] + pd.Timedelta(minutes=m) <= end]
        return out.reset_index(drop=True)
