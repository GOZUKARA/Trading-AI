"""Özellik üretimi. KURAL: karar anı = 5m barın KAPANIŞI. Yalnızca o ana dek TAMAMLANMIŞ barlar kullanılır.
Tüm özellikler ölçekten bağımsız (ATR/getiri bazlı): XAUUSD ve EURUSD aynı kodu kullanır."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .symbols import SymbolSpec
from .timeframes import TF_MINUTES, validate_tf

DIRECTION_PREFIX = {"4H": "h4", "2H": "h2", "1H": "h1"}
CONTEXT_PREFIX = {"30m": "m30", "15m": "m15", "1m": "m1"}
WARM_HTF = 60
WARM_5M = 200
RAW_PREFIX, META_PREFIX, LAB_PREFIX = "raw_", "meta_", "lab_"


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50.0) / 100.0


def _safe_div(a, b):
    return a / b.replace(0, np.nan)


def tf_block(df: pd.DataFrame, prefix: str, level: str = "htf") -> pd.DataFrame:
    """Tek zaman diliminin özellikleri. Satır = o barın kapanışında bilinenler."""
    a = atr(df)
    c, o, h, l = df["close"], df["open"], df["high"], df["low"]
    rng = (h - l)
    out = pd.DataFrame(index=df.index)
    out["ret_1"] = np.log(c / c.shift(1))
    out["ret_3"] = np.log(c / c.shift(3))
    e20, e50 = ema(c, 20), ema(c, 50)
    out["dist_e20"] = _safe_div(c - e20, a)
    out["e20_e50"] = _safe_div(e20 - e50, a)
    out["e20_slope"] = _safe_div(e20 - e20.shift(3), a)
    out["rsi"] = rsi(c)
    out["atr_pct"] = a / c
    out["body"] = _safe_div(c - o, rng)
    if level in ("htf", "entry"):
        hh, ll = h.rolling(20).max(), l.rolling(20).min()
        out["range_pos"] = _safe_div(c - ll, hh - ll)
        out["brk_hi"] = _safe_div(c - h.shift(1).rolling(20).max(), a)
        out["brk_lo"] = _safe_div(c - l.shift(1).rolling(20).min(), a)
    out = out.replace([np.inf, -np.inf], np.nan)
    warm = WARM_5M if level == "entry" else WARM_HTF
    out.iloc[:warm] = np.nan
    out.columns = [f"{prefix}_{x}" for x in out.columns]
    return out


def build_features(frames: dict[str, pd.DataFrame], spec: SymbolSpec, with_patterns: bool = True) -> pd.DataFrame:
    """frames: '5m','4H','2H','1H' zorunlu; '30m','15m','1m' opsiyonel.
    Dönüş: satır başına 5m bar kapanışı. 'time' = karar anı (UTC)."""
    for k in ("5m", *DIRECTION_PREFIX):
        if k not in frames or frames[k].empty:
            raise ValueError(f"eksik zaman dilimi: {k}")
    for k, v in frames.items():
        validate_tf(k)
        if not v["time"].is_monotonic_increasing or v["time"].duplicated().any():
            raise ValueError(f"{k}: zaman sıralı ve tekil olmalı")

    e = frames["5m"].reset_index(drop=True)
    base = tf_block(e, "e5", level="entry")
    base["time"] = e["time"] + pd.Timedelta(minutes=TF_MINUTES["5m"])     # kapanış anı
    base["meta_open_time"] = e["time"]
    a5 = atr(e)
    base["raw_close"], base["raw_atr"], base["raw_spread"] = e["close"], a5, e["spread"]

    # 5m'e özgü
    h, l, c, o = e["high"], e["low"], e["close"], e["open"]
    rng = (h - l)
    base["e5_up_wick"] = _safe_div(h - np.maximum(o, c), rng)
    base["e5_lo_wick"] = _safe_div(np.minimum(o, c) - l, rng)
    base["e5_atr_ratio"] = _safe_div(a5, a5.rolling(50).mean())
    v = e["tick_volume"].astype("float64")
    base["e5_vol_z"] = _safe_div(v - v.rolling(48).mean(), v.rolling(48).std())
    base["e5_spread_atr"] = _safe_div(e["spread"] * spec.point, a5)
    base["e5_ret_6"] = np.log(c / c.shift(6))
    base["e5_ret_12"] = np.log(c / c.shift(12))
    t = base["time"]
    hr = t.dt.hour + t.dt.minute / 60
    base["tod_sin"], base["tod_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    base["dow"] = t.dt.dayofweek.astype("float64")
    base["sess_asia"] = ((hr >= 0) & (hr < 7)).astype("float64")
    base["sess_london"] = ((hr >= 7) & (hr < 13)).astype("float64")
    base["sess_ny"] = ((hr >= 13) & (hr < 21)).astype("float64")
    base = base.replace([np.inf, -np.inf], np.nan)
    base = base.iloc[WARM_5M:].reset_index(drop=True)          # ısınma satırlarını at

    # üst zaman dilimleri: yalnızca kapanmış barlar (avail = açılış + süre <= karar anı)
    for tf, pre in {**DIRECTION_PREFIX, **{k: v for k, v in CONTEXT_PREFIX.items() if k in frames}}.items():
        df = frames[tf].reset_index(drop=True)
        blk = tf_block(df, pre, level="htf" if tf in DIRECTION_PREFIX else "ctx")
        blk["avail"] = df["time"] + pd.Timedelta(minutes=TF_MINUTES[tf])
        base = pd.merge_asof(base.sort_values("time"), blk.sort_values("avail"),
                             left_on="time", right_on="avail", direction="backward").drop(columns="avail")

    if with_patterns:
        from .patterns import pattern_features      # geç import (döngüsel bağımlılık)
        base = base.merge(pattern_features(frames), on="time", how="left")

    base = base.dropna().reset_index(drop=True)
    cols = ["time"] + [x for x in base.columns if x != "time"]
    return base[cols]


def feature_columns(df: pd.DataFrame, group: str = "entry") -> list[str]:
    """group='trend': yalnızca 4H/2H/1H. 'entry': hepsi (raw_/meta_/time hariç)."""
    cols = [x for x in df.columns if x != "time" and not x.startswith((RAW_PREFIX, META_PREFIX, LAB_PREFIX))]
    if group == "trend":
        trend_pre = set(DIRECTION_PREFIX.values()) | {"p4h", "p1h"}
        return [x for x in cols if x.split("_")[0] in trend_pre]
    if group == "entry":
        return cols
    raise ValueError(f"bilinmeyen grup: {group!r}")
