"""Etiketleme: işlemi ileri sararak SL/TP'ye ilk değeni bulur. (Etiketler GELECEĞİ kullanır; özellik DEĞİLDİR.)
Varsayımlar (muhafazakâr):
- Karar 5m bar kapanışında; giriş SONRAKİ barın AÇILIŞINDA (long: ask = open+spread, short: bid = open).
- Aynı barda hem SL hem TP görünürse SL önce sayılır.
- Açılış boşluğu SL/TP'yi aştıysa çıkış açılış fiyatından (kayma dahil).
- Süre dolarsa horizon son barın kapanışında çıkış (0 etiketi).
- Giriş barında (5 dk içinde) SL/TP vurursa 'fast' = min 5 dk kuralı ihlali (bayraklı, etiketten ATILMAZ).
- Hafta sonu/seans arası boşlukta açık işlem = geçersiz (valid=False)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .symbols import SymbolSpec

STEP_NS = 5 * 60 * 10**9
LABEL_PREFIX = "lab_"


def _ns(ts) -> np.ndarray:
    return pd.DatetimeIndex(ts).as_unit("ns").asi8


def simulate_trades(bars: pd.DataFrame, dec_idx: np.ndarray, side: int, sl_dist: np.ndarray,
                    tp_dist: np.ndarray, spec: SymbolSpec, horizon: int = 48,
                    slip_points: float = 0.0) -> pd.DataFrame:
    """bars: 5m OHLC (+spread points). dec_idx: karar barı indeksi. side: +1 long, -1 short."""
    if side not in (1, -1):
        raise ValueError("side +1 veya -1 olmalı")
    if horizon < 2:
        raise ValueError("horizon >= 2 olmalı (min 5 dk kuralı)")
    O, H, L, C = (bars[x].to_numpy("float64") for x in ("open", "high", "low", "close"))
    SP = bars["spread"].to_numpy("float64") * spec.point
    T = _ns(bars["time"])
    nb = len(bars)
    dec_idx = np.asarray(dec_idx, dtype=np.int64)
    sl_dist, tp_dist = np.asarray(sl_dist, "float64"), np.asarray(tp_dist, "float64")
    n = len(dec_idx)
    j0 = dec_idx + 1
    ok = (dec_idx >= 0) & (j0 < nb)
    j0c = np.clip(j0, 0, nb - 1)
    valid = ok & ((T[j0c] - T[np.clip(dec_idx, 0, nb - 1)]) == STEP_NS)
    valid &= np.isfinite(sl_dist) & np.isfinite(tp_dist) & (sl_dist > 0) & (tp_dist > 0)
    entry = O[j0c] + (SP[j0c] if side == 1 else 0.0)
    sl_p, tp_p = entry - side * sl_dist, entry + side * tp_dist
    slip = slip_points * spec.point

    alive = valid.copy()
    out = np.zeros(n, dtype=np.int8)
    exit_p = np.full(n, np.nan)
    held = np.zeros(n, dtype=np.int64)
    exit_idx = np.full(n, -1, dtype=np.int64)

    for s in range(horizon):
        k = j0 + s
        inb = k < nb
        gone = alive & ~inb                      # yeterli ileri veri yok
        valid &= ~gone
        alive &= inb
        kc = np.clip(k, 0, nb - 1)
        if s >= 1:
            gap = alive & ((T[kc] - T[np.clip(kc - 1, 0, nb - 1)]) != STEP_NS)
            valid &= ~gap
            alive &= ~gap
        o, h, l, sp = O[kc], H[kc], L[kc], SP[kc]
        if side == 1:
            sl_hit, tp_hit = l <= sl_p, h >= tp_p
            gap_sl, gap_tp = o <= sl_p, o >= tp_p
            gap_px, sl_px, tp_px = o, sl_p - slip, tp_p
        else:
            sl_hit, tp_hit = (h + sp) >= sl_p, (l + sp) <= tp_p
            gap_sl, gap_tp = (o + sp) >= sl_p, (o + sp) <= tp_p
            gap_px, sl_px, tp_px = o + sp, sl_p + slip, tp_p
        hit_sl = alive & sl_hit
        hit_tp = alive & ~sl_hit & tp_hit
        out[hit_sl], out[hit_tp] = -1, 1
        exit_p[hit_sl] = np.where(gap_sl, gap_px, sl_px)[hit_sl]
        exit_p[hit_tp] = np.where(gap_tp, gap_px, tp_px)[hit_tp]
        done = hit_sl | hit_tp
        held[done], exit_idx[done] = s + 1, kc[done]
        alive &= ~done

    last = np.clip(j0 + horizon - 1, 0, nb - 1)
    exit_p[alive] = (C[last] + (SP[last] if side == -1 else 0.0))[alive]
    held[alive], exit_idx[alive] = horizon, last[alive]

    r = side * (exit_p - entry) / sl_dist
    r[~valid] = np.nan
    out[~valid] = 0
    return pd.DataFrame({"out": out, "r": r, "bars": held, "fast": (held == 1) & (out != 0) & valid,
                         "valid": valid, "entry": entry, "sl": sl_p, "tp": tp_p, "exit": exit_p, "exit_idx": exit_idx})


def trend_labels(bars: pd.DataFrame, dec_idx: np.ndarray, thr_price: np.ndarray, horizon: int) -> pd.DataFrame:
    """+1/-1: horizon sonra kapanış |değişim| >= eşik; 0: yatay. Zaman boşluğu çok büyükse geçersiz."""
    C, T, nb = bars["close"].to_numpy("float64"), _ns(bars["time"]), len(bars)
    j = dec_idx + horizon
    ok = j < nb
    jc = np.clip(j, 0, nb - 1)
    ok &= (T[jc] - T[dec_idx]) <= horizon * STEP_NS + 2 * 3600 * 10**9
    fut = C[jc] - C[dec_idx]
    y = np.where(fut >= thr_price, 1, np.where(fut <= -thr_price, -1, 0))
    return pd.DataFrame({"trend": np.where(ok, y, 0).astype("int8"), "trend_valid": ok})


def label_features(features: pd.DataFrame, bars: pd.DataFrame, spec: SymbolSpec, sl_atr: float = 1.5,
                   rr: float = 2.0, horizon: int = 48, slip_points: float = 0.0,
                   trend_horizon: int = 144, trend_thr: float = 1.0) -> pd.DataFrame:
    """features (build_features çıktısı) + etiket kolonları ('lab_' önekli, model girdisi değil)."""
    bars = bars.reset_index(drop=True)
    bt = _ns(bars["time"])
    dec_idx = np.searchsorted(bt, _ns(features["meta_open_time"]))
    if (dec_idx >= len(bt)).any() or (bt[dec_idx] != _ns(features["meta_open_time"])).any():
        raise ValueError("features, bars ile hizalı değil")
    sl_dist = sl_atr * features["raw_atr"].to_numpy("float64")
    tp_dist = rr * sl_dist
    lab = pd.DataFrame(index=features.index)
    for name, side in (("long", 1), ("short", -1)):
        res = simulate_trades(bars, dec_idx, side, sl_dist, tp_dist, spec, horizon, slip_points)
        for col in ("out", "r", "bars", "fast", "valid"):
            lab[f"{LABEL_PREFIX}{name}_{col}"] = res[col].to_numpy()
    if "h1_atr_pct" in features:
        thr = trend_thr * features["h1_atr_pct"].to_numpy() * features["raw_close"].to_numpy()
    else:
        thr = trend_thr * features["raw_atr"].to_numpy() * np.sqrt(trend_horizon)
    tl = trend_labels(bars, dec_idx, thr, trend_horizon)
    lab[f"{LABEL_PREFIX}trend"], lab[f"{LABEL_PREFIX}trend_valid"] = tl["trend"].to_numpy(), tl["trend_valid"].to_numpy()
    lab[f"{LABEL_PREFIX}entry_time"] = bars["time"].reindex(dec_idx + 1).to_numpy()
    return pd.concat([features, lab], axis=1)
