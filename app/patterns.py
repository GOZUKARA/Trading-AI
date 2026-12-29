"""Kalıp tespiti: FVG, IFVG, Order Block, M&W. Sadece KAPANMIŞ barlarla (sızıntısız).
Tanımlar (varyasyon çoktur; bu projedeki net tanımlar):
- FVG: 3 mum boşluğu. Boğa: low[i] > high[i-2]; bölge [high[i-2], low[i]]. Ayı: tersi. Min boyut = min_atr * ATR.
- IFVG: FVG'nin bir MUM KAPANIŞI ile karşı yönde delinmesi; aynı bölge ters yönde (destek<->direnç) olur.
- OB: yapı kıran güçlü itkiden (gövde >= impulse_atr*ATR ve son N barın zirvesini/dibini kapanışla kıran) önceki
  son ters renkli mum. Bölge = o mumun high-low aralığı. Kapanışla delinirse geçersiz.
- M/W: pivotlu çift tepe/dip. Dip farkı <= tol*ATR, boyun çizgisi >= 1 ATR yukarıda; sinyal = boyun çizgisinin
  KAPANIŞLA kırılması. W=+1 (boğa), M=-1 (ayı).
Bölge ömrü sınırlı (LIFETIME_BARS)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import atr
from .timeframes import TF_MINUTES, validate_tf

LIFETIME_BARS = {"1m": 600, "5m": 288, "15m": 192, "30m": 144, "1H": 120, "2H": 84, "4H": 60}
PREFIX = {"1m": "p1", "5m": "p5", "15m": "p15", "30m": "p30", "1H": "p1h", "2H": "p2h", "4H": "p4h"}
ZONE_TFS = ("5m", "1H", "4H")
WM_TFS = ("5m", "15m", "1H")
KINDS = ("fvg", "ifvg", "ob")
CAP_ATR = 10.0
WM_LIFE_BARS = 24
WARM_DET = 30
_NS_MIN = 60 * 10**9


def _ns(ts) -> np.ndarray:
    return pd.DatetimeIndex(ts).as_unit("ns").asi8


def _arrays(df: pd.DataFrame):
    return tuple(df[x].to_numpy("float64") for x in ("open", "high", "low", "close"))


def detect_fvg(df: pd.DataFrame, tf: str, min_atr: float = 0.2) -> list[tuple]:
    o, h, l, c = _arrays(df)
    n = len(df)
    out: list[tuple] = []
    if n < 3:
        return out
    a = atr(df).to_numpy()
    m_ns, life = TF_MINUTES[tf] * _NS_MIN, LIFETIME_BARS[tf]
    avail = _ns(df["time"]) + m_ns
    idx = np.arange(2, n)
    bull = (l[2:] > h[:-2]) & ((l[2:] - h[:-2]) >= min_atr * a[2:])
    bear = (h[2:] < l[:-2]) & ((l[:-2] - h[2:]) >= min_atr * a[2:])
    for i in idx[(bull | bear) & (idx >= WARM_DET)]:
        if bull[i - 2]:
            d, bot, top = 1, h[i - 2], l[i]
        else:
            d, bot, top = -1, h[i], l[i - 2]
        cap = avail[i] + life * m_ns
        w = c[i + 1:i + 1 + life]
        inv = np.nonzero(w < bot)[0] if d == 1 else np.nonzero(w > top)[0]
        if inv.size == 0:
            out.append(("fvg", d, bot, top, avail[i], cap))
            continue
        j = i + 1 + inv[0]
        out.append(("fvg", d, bot, top, avail[i], min(avail[j], cap)))
        cap2 = avail[j] + life * m_ns
        w2 = c[j + 1:j + 1 + life]
        inv2 = np.nonzero(w2 > top)[0] if d == 1 else np.nonzero(w2 < bot)[0]
        end2 = min(avail[j + 1 + inv2[0]], cap2) if inv2.size else cap2
        out.append(("ifvg", -d, bot, top, avail[j], end2))
    return out


def detect_ob(df: pd.DataFrame, tf: str, impulse_atr: float = 1.5, lookback: int = 5,
              brk: int = 10, use_body: bool = False) -> list[tuple]:
    o, h, l, c = _arrays(df)
    n = len(df)
    out: list[tuple] = []
    if n < brk + 2:
        return out
    a = atr(df).to_numpy()
    a_prev = np.concatenate([[np.nan], a[:-1]])
    body = np.abs(c - o)
    hh = pd.Series(h).shift(1).rolling(brk).max().to_numpy()
    ll = pd.Series(l).shift(1).rolling(brk).min().to_numpy()
    strong = body >= impulse_atr * a_prev
    bull_imp = (c > o) & strong & (c > hh)
    bear_imp = (c < o) & strong & (c < ll)
    m_ns, life = TF_MINUTES[tf] * _NS_MIN, LIFETIME_BARS[tf]
    avail = _ns(df["time"]) + m_ns
    seen: set = set()
    for j in np.nonzero((bull_imp | bear_imp) & (np.arange(n) >= WARM_DET))[0]:
        d = 1 if bull_imp[j] else -1
        i = next((k for k in range(j - 1, max(j - lookback, 0) - 1, -1)
                  if (c[k] < o[k] if d == 1 else c[k] > o[k])), None)
        if i is None or (d, i) in seen:
            continue
        seen.add((d, i))
        bot, top = (min(o[i], c[i]), max(o[i], c[i])) if use_body else (l[i], h[i])
        cap = avail[j] + life * m_ns
        w = c[j + 1:j + 1 + life]
        inv = np.nonzero(w < bot)[0] if d == 1 else np.nonzero(w > top)[0]
        end = min(avail[j + 1 + inv[0]], cap) if inv.size else cap
        out.append(("ob", d, bot, top, avail[j], end))
    return out


def detect_supply_demand(df: pd.DataFrame, tf: str, impulse_atr: float = 1.5, max_base: int = 4, base_body_atr: float = 0.5) -> list[tuple]:
    """Supply/Demand: güçlü bir itkiden (gövde >= impulse_atr*ATR) hemen önceki küçük gövdeli 'taban' mumları.
    Demand = yukarı itki öncesi taban (alıcıların girdiği bölge); Supply = aşağı itki öncesi taban. Bölge = taban mumlarının
    high-low aralığı. İtki kapanışı tabanın ötesinde olmalı. Taban dışında kapanışla delinirse geçersiz. Nedensel."""
    o, h, l, c = _arrays(df)
    n = len(df)
    out: list[tuple] = []
    if n < WARM_DET + 5:
        return out
    a = atr(df).to_numpy()
    a_prev = np.concatenate([[np.nan], a[:-1]])
    body = np.abs(c - o)
    m_ns, life = TF_MINUTES[tf] * _NS_MIN, LIFETIME_BARS[tf]
    avail = _ns(df["time"]) + m_ns
    seen: set = set()
    for j in np.nonzero((body >= impulse_atr * a_prev) & (np.arange(n) >= WARM_DET))[0]:
        d = 1 if c[j] > o[j] else -1
        base, k = [], j - 1
        while k >= 0 and len(base) < max_base and body[k] <= base_body_atr * a_prev[k]:
            base.append(k)
            k -= 1
        if not base:
            continue
        bot, top = min(l[i] for i in base), max(h[i] for i in base)
        if (d == 1 and c[j] <= top) or (d == -1 and c[j] >= bot) or (d, min(base)) in seen:
            continue
        seen.add((d, min(base)))
        cap = avail[j] + life * m_ns
        w = c[j + 1:j + 1 + life]
        inv = np.nonzero(w < bot)[0] if d == 1 else np.nonzero(w > top)[0]
        out.append(("demand" if d == 1 else "supply", d, bot, top, avail[j], min(avail[j + 1 + inv[0]], cap) if inv.size else cap))
    return out


def detect_sd_zones(frames: dict, tfs=("5m", "1H")) -> pd.DataFrame:
    """Supply/Demand bölgeleri, detect_patterns zones tablosuyla AYNI şemada (model özelliklerine girmez)."""
    rows = []
    for tf in tfs:
        if tf in frames and not frames[tf].empty:
            validate_tf(tf)
            rows += [(tf, *r) for r in detect_supply_demand(frames[tf], tf)]
    z = pd.DataFrame(rows, columns=["tf", "kind", "dir", "bottom", "top", "avail_ns", "end_ns"])
    z["avail"] = pd.to_datetime(z["avail_ns"], unit="ns", utc=True)
    if len(z):
        z["end"] = pd.to_datetime(z["end_ns"], unit="ns", utc=True)
    return z


def _pivots(series: pd.Series, k: int, low: bool) -> np.ndarray:
    if low:
        left = series.shift(1).rolling(k).min()
        right = series.iloc[::-1].shift(1).rolling(k).min().iloc[::-1]
        p = (series < left) & (series <= right)
    else:
        left = series.shift(1).rolling(k).max()
        right = series.iloc[::-1].shift(1).rolling(k).max().iloc[::-1]
        p = (series > left) & (series >= right)
    return np.nonzero(p.to_numpy())[0]


def detect_wm(df: pd.DataFrame, tf: str, k: int = 3, tol_atr: float = 0.35, min_h_atr: float = 1.0,
              min_sep: int = 8, max_sep: int = 60, maxwait: int = 30) -> list[tuple]:
    """Dönüş: (dir, avail_ns, neckline, stop_ref, target). Pivot, p+k barında teyit edilir."""
    o, h, l, c = _arrays(df)
    n = len(df)
    out: list[tuple] = []
    if n < 3 * k + 5:
        return out
    a = atr(df).to_numpy()
    m_ns = TF_MINUTES[tf] * _NS_MIN
    avail = _ns(df["time"]) + m_ns
    seen: set = set()
    for d in (1, -1):                       # 1: W (dipler), -1: M (tepeler)
        piv = _pivots(pd.Series(l if d == 1 else h), k, low=(d == 1))
        piv = piv[piv >= WARM_DET]
        for ix, p2 in enumerate(piv):
            c2 = p2 + k
            if c2 + 1 >= n:
                continue
            for p1 in piv[max(0, ix - 3):ix][::-1]:
                sep = p2 - p1
                if not (min_sep <= sep <= max_sep):
                    continue
                if d == 1:
                    e1, e2 = l[p1], l[p2]
                    ext = min(e1, e2)
                    if l[p1:p2 + 1].min() < ext:
                        continue
                    neck = h[p1:p2 + 1].max()
                    if neck - max(e1, e2) < min_h_atr * a[p2]:
                        continue
                    if (c[p2 + 1:c2 + 1] > neck).any():
                        continue
                else:
                    e1, e2 = h[p1], h[p2]
                    ext = max(e1, e2)
                    if h[p1:p2 + 1].max() > ext:
                        continue
                    neck = l[p1:p2 + 1].min()
                    if min(e1, e2) - neck < min_h_atr * a[p2]:
                        continue
                    if (c[p2 + 1:c2 + 1] < neck).any():
                        continue
                if abs(e1 - e2) > tol_atr * a[p2]:
                    continue
                w = c[c2 + 1:c2 + 1 + maxwait]
                brk = (w > neck) if d == 1 else (w < neck)
                bad = (w < ext) if d == 1 else (w > ext)
                if not brk.any():
                    break
                fb = int(np.argmax(brk))
                if bad.any() and int(np.argmax(bad)) < fb:
                    break
                b = c2 + 1 + fb
                if (d, b) not in seen:
                    seen.add((d, b))
                    out.append((d, avail[b], neck, ext, neck + d * abs(neck - ext)))
                break
    return sorted(out, key=lambda x: x[1])


def detect_patterns(frames: dict[str, pd.DataFrame], zone_tfs=ZONE_TFS, wm_tfs=WM_TFS):
    zrows, wrows = [], []
    for tf in zone_tfs:
        if tf in frames and not frames[tf].empty:
            validate_tf(tf)
            for r in detect_fvg(frames[tf], tf) + detect_ob(frames[tf], tf):
                zrows.append((tf, *r))
    for tf in wm_tfs:
        if tf in frames and not frames[tf].empty:
            validate_tf(tf)
            for r in detect_wm(frames[tf], tf):
                wrows.append((tf, *r))
    zones = pd.DataFrame(zrows, columns=["tf", "kind", "dir", "bottom", "top", "avail_ns", "end_ns"])
    wm = pd.DataFrame(wrows, columns=["tf", "dir", "avail_ns", "neckline", "stop_ref", "target"])
    for df in (zones, wm):
        df["avail"] = pd.to_datetime(df["avail_ns"], unit="ns", utc=True)
    if len(zones):
        zones["end"] = pd.to_datetime(zones["end_ns"], unit="ns", utc=True)
    return zones, wm


def _zone_feats(zones, tf, dec_ns, dec_close, safe_atr) -> dict[str, np.ndarray]:
    feats, n, pre = {}, len(dec_ns), PREFIX[tf]
    for kind in KINDS:
        z = zones[(zones["tf"] == tf) & (zones["kind"] == kind)] if len(zones) else zones
        sd, rd = np.full(n, np.inf), np.full(n, np.inf)
        si, ri = np.zeros(n, bool), np.zeros(n, bool)
        if len(z):
            for d, bot, top, av, en in zip(z["dir"], z["bottom"], z["top"], z["avail_ns"], z["end_ns"]):
                s, e = np.searchsorted(dec_ns, av, "left"), np.searchsorted(dec_ns, en, "left")
                if s >= e:
                    continue
                cs = dec_close[s:e]
                if d == 1:
                    sd[s:e] = np.minimum(sd[s:e], np.maximum(cs - top, 0.0))
                    si[s:e] |= (cs <= top) & (cs >= bot)
                else:
                    rd[s:e] = np.minimum(rd[s:e], np.maximum(bot - cs, 0.0))
                    ri[s:e] |= (cs >= bot) & (cs <= top)
        for side, dist, inn in (("sup", sd, si), ("res", rd, ri)):
            feats[f"{pre}_{kind}_{side}_dist"] = np.where(np.isfinite(dist), np.clip(dist / safe_atr, 0, CAP_ATR), CAP_ATR)
            feats[f"{pre}_{kind}_{side}_in"] = inn.astype("float64")
    return feats


def _wm_feats(wm, tf, dec_ns, dec_close, safe_atr) -> dict[str, np.ndarray]:
    pre, n = PREFIX[tf], len(dec_ns)
    ev = wm[wm["tf"] == tf] if len(wm) else wm
    if len(ev) == 0:
        return {f"{pre}_wm_dir": np.zeros(n), f"{pre}_wm_age": np.ones(n), f"{pre}_wm_neck": np.zeros(n)}
    av = ev["avail_ns"].to_numpy()
    idx = np.searchsorted(av, dec_ns, "right") - 1
    ic = np.clip(idx, 0, None)
    life = WM_LIFE_BARS * TF_MINUTES[tf] * _NS_MIN
    age = dec_ns - av[ic]
    ok = (idx >= 0) & (age <= life)
    d = np.where(ok, ev["dir"].to_numpy()[ic], 0).astype("float64")
    neck = np.where(ok, np.clip(d * (dec_close - ev["neckline"].to_numpy()[ic]) / safe_atr, -CAP_ATR, CAP_ATR), 0.0)
    return {f"{pre}_wm_dir": d, f"{pre}_wm_age": np.where(ok, age / life, 1.0), f"{pre}_wm_neck": neck}


def pattern_features(frames: dict[str, pd.DataFrame], zone_tfs=ZONE_TFS, wm_tfs=WM_TFS) -> pd.DataFrame:
    """Her 5m barın kapanışı (karar anı) için kalıp özellikleri."""
    if "5m" not in frames or frames["5m"].empty:
        raise ValueError("5m gerekli")
    e = frames["5m"].reset_index(drop=True)
    dec_time = e["time"] + pd.Timedelta(minutes=5)
    dec_ns, dec_close = _ns(dec_time), e["close"].to_numpy("float64")
    a5 = atr(e).to_numpy()
    safe = np.where(a5 > 0, a5, np.nan)
    zones, wm = detect_patterns(frames, zone_tfs, wm_tfs)
    cols: dict[str, np.ndarray] = {}
    for tf in zone_tfs:
        if tf in frames and not frames[tf].empty:
            cols.update(_zone_feats(zones, tf, dec_ns, dec_close, safe))
    for tf in wm_tfs:
        if tf in frames and not frames[tf].empty:
            cols.update(_wm_feats(wm, tf, dec_ns, dec_close, safe))
    return pd.DataFrame({"time": dec_time, **cols})
