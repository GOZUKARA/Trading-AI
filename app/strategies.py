"""Kural tabanlı strateji sinyalleri (+1 long, -1 short, 0 yok), features satırlarıyla hizalı. Hepsi nedensel.
SL/TP backtest'te ortak: SL = sl_atr * ATR(5m), TP = rr * SL (resimdeki 'ATR = SL' notu)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import atr, ema
from .indicators import adx, session_vwap
from .timeframes import TF_MINUTES


@dataclass
class DccParams:
    """DCC STRATEGY (kullanıcı görseli).
    1H DIRECTION: EMA9 > EMA20 = LONG, EMA9 < EMA20 = SHORT.
    5M PFG: PULL (fiyat 1H yönüne ters çeker) -> FLIP (5m EMA9, EMA20'yi bias yönünde keser; o mum = tetik mumu)
            -> GO (kapanış tetik mumunun ucunu kırar + 1H ADX > 20).
    2H LOCATION (görselde: major destek/direnç + açılış fiyatı): AYRINTI BELİRSİZ -> varsayılan KAPALI.
    'VARSAYIM' işaretli alanlar görselde yok."""
    adx_min: float = 20.0            # görsel: 1H ADX > 20
    min_pull_bars: int = 2           # VARSAYIM: flip öncesi en az N bar ters tarafta
    max_wait_bars: int = 12          # VARSAYIM: flip'ten sonra GO için en çok N bar
    use_location: bool = False       # 2H major destek/direnç yakınlığı şartı
    sr_pivot_k: int = 3              # VARSAYIM: 2H pivot teyit barı
    sr_lookback_2h: int = 40         # VARSAYIM: pivotun geçerlilik süresi (2H bar)
    sr_tol_atr: float = 1.0          # VARSAYIM: seviyeye en çok 1 x ATR(2H) uzaklık
    open_rule: str = "off"           # 'off' | 'with' (long: fiyat > açılış) | 'against' (long: fiyat < açılış). Anlamı BELİRSİZ


@dataclass
class ZoneParams:
    wick_min: float = 0.4          # fitil / mum aralığı oranı (ret mumu)


def _asof(dec_time: pd.Series, df: pd.DataFrame, tf: str, cols: dict) -> dict:
    """Üst zaman diliminin KAPANMIŞ barlarından karar anına değer taşı. cols: ad -> Series (df ile hizalı)."""
    blk = pd.DataFrame({"avail": df["time"] + pd.Timedelta(minutes=TF_MINUTES[tf]), **cols}).sort_values("avail")
    m = pd.merge_asof(pd.DataFrame({"time": dec_time}), blk, left_on="time", right_on="avail", direction="backward")
    return {k: m[k].to_numpy() for k in cols}


def pfg_signals(bias, e9, e20, h, l, c, adx1h, p: DccParams) -> np.ndarray:
    """PULL -> FLIP -> GO durum makinesi (5m bar kapanışı). Bias değişince sıfırlanır; her flip en çok 1 sinyal."""
    n = len(c)
    out = np.zeros(n, dtype="int8")
    cur, pull, armed, trig, lvl = 0, 0, False, -1, np.nan
    for i in range(n):
        b = int(bias[i]) if np.isfinite(bias[i]) else 0
        if b != cur:
            cur, pull, armed = b, 0, False
        if b == 0:
            continue
        if (e9[i] < e20[i]) if b == 1 else (e9[i] > e20[i]):          # PULL (EMA9 ters tarafta)
            pull, armed = pull + 1, False
            continue
        if armed:                                                       # FLIP oldu; GO bekleniyor
            if i - trig > p.max_wait_bars:
                armed = False
            elif ((c[i] > lvl) if b == 1 else (c[i] < lvl)) and adx1h[i] > p.adx_min:
                out[i], armed, pull = b, False, 0
                continue
        elif pull >= p.min_pull_bars:                                   # FLIP: bu mum tetik mumu
            armed, trig, lvl, pull = True, i, (h[i] if b == 1 else l[i]), 0
        else:
            pull = 0
    return out


def sr_distances(df2h: pd.DataFrame, dec_ns: np.ndarray, dec_close: np.ndarray, k: int, lookback: int):
    """2H pivot dip/tepe seviyelerine uzaklık (fiyat birimi). Pivot, p+k barı kapanınca bilinir. Yoksa inf."""
    from .patterns import _pivots
    n = len(dec_ns)
    ds, dr = np.full(n, np.inf), np.full(n, np.inf)
    t = pd.DatetimeIndex(df2h["time"]).as_unit("ns").asi8
    m_ns = 120 * 60 * 10**9
    for low, dist in ((True, ds), (False, dr)):
        col = df2h["low" if low else "high"]
        for pv in _pivots(col.reset_index(drop=True), k, low):
            if pv + k >= len(t):
                continue
            av = t[pv + k] + m_ns
            a, b = np.searchsorted(dec_ns, av, "left"), np.searchsorted(dec_ns, av + lookback * m_ns, "left")
            if a < b:
                dist[a:b] = np.minimum(dist[a:b], np.abs(dec_close[a:b] - float(col.iloc[pv])))
    return ds, dr


def session_open(e: pd.DataFrame) -> np.ndarray:
    """İşlem gününün (NY 17:00) ilk 5m barının açılışı; gün içinde sabit (nedensel)."""
    from .indicators import trading_day_key
    return e.groupby(trading_day_key(e["time"]))["open"].transform("first").to_numpy()


def dcc_signals(frames: dict, feat: pd.DataFrame, p: DccParams | None = None) -> np.ndarray:
    p = p or DccParams()
    e = frames["5m"].reset_index(drop=True)
    c, h, l = e["close"].to_numpy(), e["high"].to_numpy(), e["low"].to_numpy()
    dec = e["time"] + pd.Timedelta(minutes=5)
    e9, e20 = ema(e["close"], 9).to_numpy(), ema(e["close"], 20).to_numpy()
    f1 = frames["1H"].reset_index(drop=True)
    x = _asof(dec, f1, "1H", {"bias": np.sign(ema(f1["close"], 9) - ema(f1["close"], 20)), "adx": adx(f1)})
    sig = pfg_signals(x["bias"], e9, e20, h, l, c, x["adx"], p)
    if p.use_location:
        f2 = frames["2H"].reset_index(drop=True)
        atr2 = _asof(dec, f2, "2H", {"atr": atr(f2)})["atr"]
        ds, dr = sr_distances(f2, pd.DatetimeIndex(dec).as_unit("ns").asi8, c, p.sr_pivot_k, p.sr_lookback_2h)
        near = np.where(sig == 1, ds <= p.sr_tol_atr * atr2, np.where(sig == -1, dr <= p.sr_tol_atr * atr2, False))
        sig = np.where(near, sig, 0).astype("int8")
    if p.open_rule != "off":
        op = session_open(e)
        up = c > op if p.open_rule == "with" else c < op
        ok = np.where(sig == 1, up, np.where(sig == -1, ~up & (c != op), False))
        sig = np.where(ok, sig, 0).astype("int8")
    s = pd.Series(sig, index=pd.DatetimeIndex(dec))
    return s.reindex(pd.DatetimeIndex(feat["time"])).fillna(0).to_numpy().astype("int8")


def zone_signals(feat: pd.DataFrame, p: ZoneParams | None = None) -> np.ndarray:
    """HTF yönü (4H+1H EMA20>EMA50) + aktif destek/direnç bölgesi içinde + 5m ret fitili veya yeni W/M."""
    p = p or ZoneParams()
    sup = sum(feat[c] for c in ("p1h_ob_sup_in", "p1h_fvg_sup_in", "p5_ifvg_sup_in", "p5_ob_sup_in", "p5_fvg_sup_in")) > 0
    res = sum(feat[c] for c in ("p1h_ob_res_in", "p1h_fvg_res_in", "p5_ifvg_res_in", "p5_ob_res_in", "p5_fvg_res_in")) > 0
    bias_up = (feat["h4_e20_e50"] > 0) & (feat["h1_e20_e50"] > 0)
    bias_dn = (feat["h4_e20_e50"] < 0) & (feat["h1_e20_e50"] < 0)
    trig_up = ((feat["e5_lo_wick"] >= p.wick_min) & (feat["e5_body"] > 0)) | (feat["p5_wm_dir"] == 1)
    trig_dn = ((feat["e5_up_wick"] >= p.wick_min) & (feat["e5_body"] < 0)) | (feat["p5_wm_dir"] == -1)
    return np.where(bias_up & sup & trig_up, 1, np.where(bias_dn & res & trig_dn, -1, 0)).astype("int8")


def random_signals(n: int, rate: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.where(rng.random(n) < rate, rng.choice([-1, 1], n), 0).astype("int8")
