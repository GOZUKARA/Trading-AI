"""Analiz sahnesi: yapı (BOS/MSS), likidite (BSL/SSL + süpürme), aktif bölgeler (FVG/IFVG/OB) ve konfluanstan işlem fikri
(yön, giriş, SL, TP, R:R). Hepsi NEDENSEL: yalnızca karar barına kadar olan veriyi kullanır.
Dürüstlük: konfluans fikri backtest'te KANITLANMAMIŞTIR; model/strateji doğrulaması ayrıdır. 'Senaryo yolu' tahmin değil çizimdir."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import atr, ema
from .patterns import _pivots

STEP = pd.Timedelta(minutes=5)
WINDOW = 120
PAD = 40
GREEN, RED, TEAL, BLUE, ORANGE, PURPLE, WHITE = "#2ebd85", "#f6465d", "#26c6da", "#4c8dff", "#ff9f43", "#a37cf0", "#e6e8ec"


@dataclass
class Item:
    kind: str           # structure | liquidity | sweep | zone | trade | path
    label: str
    x0: float
    x1: float
    y0: float
    y1: float = 0.0
    color: str = WHITE
    caption: str = ""
    points: list | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Idea:
    side: int
    entry: float
    sl: float
    tp: float
    rr: float
    entry_type: str
    reasons: list
    score: int
    source: str
    tp_source: str
    tradable: bool = True
    blocked: str = ""
    lots: float | None = None
    risk_usd: float | None = None
    risk_pct: float | None = None


@dataclass
class Scene:
    bars: pd.DataFrame
    items: list
    idea: Idea | None
    title: str
    decision_time: pd.Timestamp
    atr: float
    verdict: str = ""


# ---------------- yapı ----------------
def structure(bars: pd.DataFrame, k: int = 3):
    """Dönüş: (olaylar, salınımlar). BOS = trend yönünde kapanışla kırılım; MSS = trende ters kırılım (yapı kırılması)."""
    h, l, c = (bars[x].to_numpy("float64") for x in ("high", "low", "close"))
    ph, pl = set(_pivots(pd.Series(h), k, False).tolist()), set(_pivots(pd.Series(l), k, True).tolist())
    last_h = last_l = None
    trend, ev, sw = 0, [], []
    for i in range(len(c)):
        p = i - k
        if p >= 0:
            if p in ph:
                last_h = [h[p], p, False]
                sw.append(("H", p, h[p], i))
            if p in pl:
                last_l = [l[p], p, False]
                sw.append(("L", p, l[p], i))
        if last_h and not last_h[2] and c[i] > last_h[0]:
            ev.append({"kind": "BOS" if trend >= 0 else "MSS", "dir": 1, "level": last_h[0], "from": last_h[1], "at": i})
            last_h[2], trend = True, 1
        if last_l and not last_l[2] and c[i] < last_l[0]:
            ev.append({"kind": "BOS" if trend <= 0 else "MSS", "dir": -1, "level": last_l[0], "from": last_l[1], "at": i})
            last_l[2], trend = True, -1
    return ev, sw


# ---------------- likidite ----------------
def liquidity(bars: pd.DataFrame, k: int = 3, lookback: int = 150, max_each: int = 3, sweep_recent: int = 40):
    """BSL/SSL: henüz alınmamış salınım tepe/dipleri. Süpürme: fitil seviyeyi aştı, kapanış geri döndü."""
    h, l, c = (bars[x].to_numpy("float64") for x in ("high", "low", "close"))
    n = len(c)
    lo_i = max(0, n - lookback)
    bsl, ssl, sweeps = [], [], []
    for p in _pivots(pd.Series(h), k, False):
        if p < lo_i or p + k >= n:
            continue
        later = h[p + 1:]
        if later.max() < h[p] and h[p] > c[-1]:
            bsl.append({"price": h[p], "from": int(p)})
        j = np.nonzero(later > h[p])[0]
        if len(j):
            jj = p + 1 + int(j[0])
            if c[jj] < h[p] and jj >= n - sweep_recent and jj > p + k:
                sweeps.append({"kind": "BSL", "price": h[p], "at": jj, "extreme": h[jj]})
    for p in _pivots(pd.Series(l), k, True):
        if p < lo_i or p + k >= n:
            continue
        later = l[p + 1:]
        if later.min() > l[p] and l[p] < c[-1]:
            ssl.append({"price": l[p], "from": int(p)})
        j = np.nonzero(later < l[p])[0]
        if len(j):
            jj = p + 1 + int(j[0])
            if c[jj] > l[p] and jj >= n - sweep_recent and jj > p + k:
                sweeps.append({"kind": "SSL", "price": l[p], "at": jj, "extreme": l[jj]})
    bsl = sorted(bsl, key=lambda x: x["price"])[:max_each]
    ssl = sorted(ssl, key=lambda x: -x["price"])[:max_each]
    return bsl, ssl, sorted(sweeps, key=lambda x: -x["at"])[:3]


# ---------------- bölgeler ----------------
def active_zones(zones: pd.DataFrame, t: pd.Timestamp, close: float, atr_v: float, max_per: int = 2, max_dist_atr: float = 8.0):
    if zones is None or len(zones) == 0:
        return []
    ns = pd.DatetimeIndex([t]).as_unit("ns").asi8[0]
    z = zones[(zones["avail_ns"] <= ns) & (zones["end_ns"] > ns)].copy()
    if z.empty:
        return []
    mid = (z["bottom"] + z["top"]) / 2
    z["dist"] = np.where((close >= z["bottom"]) & (close <= z["top"]), 0.0, np.minimum((z["bottom"] - close).abs(), (z["top"] - close).abs()))
    z = z[z["dist"] <= max_dist_atr * atr_v]
    out = []
    for (kind, d), g in z.groupby(["kind", "dir"]):
        out += g.sort_values("dist").head(max_per).to_dict("records")
    return sorted(out, key=lambda r: r["dist"])


ZONE_STYLE = {("fvg", 1): ("Bullish FVG", TEAL), ("fvg", -1): ("Bearish FVG", RED), ("ifvg", 1): ("Bullish IFVG", ORANGE),
              ("ifvg", -1): ("Bearish IFVG", ORANGE), ("ob", 1): ("Bullish OB", BLUE), ("ob", -1): ("Bearish OB", PURPLE),
              ("demand", 1): ("Demand (talep)", "#7ed957"), ("supply", -1): ("Supply (arz)", "#ff6b81")}


# ---------------- işlem fikri ----------------
def make_idea(bars: pd.DataFrame, events, bsl, ssl, sweeps, zones, atr_v: float, htf_bias: int = 0, model_side: int | None = None,
              spread_price: float = 0.0, min_score: int = 3, min_rr: float = 1.5, sl_atr: float = 1.5, rr: float = 2.0) -> tuple[Idea | None, int, list]:
    """Konfluans: yapı + üst zaman dilimi + likidite süpürme + bölge. Model yönü varsa yön ondan, konfluans doğrulama olur."""
    n = len(bars)
    c = float(bars["close"].iloc[-1])
    reasons, score = [], 0
    rec = [e for e in events if e["at"] >= n - 60]
    if rec:
        e = rec[-1]
        score += e["dir"]
        reasons.append(f"son yapı: {e['kind']} {'yukarı' if e['dir'] == 1 else 'aşağı'}")
    if htf_bias:
        score += htf_bias
        reasons.append(f"1H/4H EMA yönü {'yukarı' if htf_bias == 1 else 'aşağı'}")
    if sweeps:
        s = sweeps[0]
        d = 1 if s["kind"] == "SSL" else -1
        score += d
        reasons.append(f"{s['kind']} süpürüldü ({s['price']:.5g})")
    inside = [z for z in zones if z["dist"] <= 0.3 * atr_v]
    zs = sum(z["dir"] for z in inside)
    if inside and zs != 0:
        score += int(np.sign(zs))
        reasons.append(f"fiyat {ZONE_STYLE[(inside[0]['kind'], inside[0]['dir'])][0]} bölgesinde")
    side = int(model_side) if model_side else (1 if score >= min_score else -1 if score <= -min_score else 0)
    src = "model" if model_side else "konfluans"
    if side == 0:
        return None, score, reasons

    aligned = [z for z in zones if z["dir"] == side and z["dist"] <= 2.0 * atr_v and
               ((side == 1 and z["top"] <= c + 0.3 * atr_v) or (side == -1 and z["bottom"] >= c - 0.3 * atr_v))]
    zin = next((z for z in aligned if z["dist"] <= 0.3 * atr_v), None)
    if zin or not aligned:
        entry, etype = c + (spread_price if side == 1 else 0.0), "piyasa"
        ref_zone = zin
    else:
        ref_zone = aligned[0]
        entry = ref_zone["top"] if side == 1 else ref_zone["bottom"]
        etype = "limit (bölge kenarı)"
    cand = []
    if ref_zone is not None:
        cand.append((ref_zone["bottom"] - 0.25 * atr_v) if side == 1 else (ref_zone["top"] + 0.25 * atr_v))
    sw = [s for s in sweeps if (s["kind"] == "SSL") == (side == 1)]
    if sw:
        cand.append(sw[0]["extreme"] - side * 0.25 * atr_v)
    cand += [x["price"] - side * 0.25 * atr_v for x in (ssl if side == 1 else bsl)]
    ok = [x for x in cand if 0.8 * atr_v <= side * (entry - x) <= 4.0 * atr_v]
    sl = max(ok) if (ok and side == 1) else (min(ok) if ok else entry - side * sl_atr * atr_v)
    risk = abs(entry - sl)
    opp = [x["price"] for x in (bsl if side == 1 else ssl) if side * (x["price"] - entry) >= min_rr * risk]
    if opp:
        tp = min(opp) if side == 1 else max(opp)
        tp_src = f"karşı likidite ({'BSL' if side == 1 else 'SSL'} {tp:.5g})"
    else:
        tp, tp_src = entry + side * rr * risk, f"{rr:g}R hedefi (uygun likidite yok)"
    return Idea(side, entry, sl, tp, abs(tp - entry) / risk, etype, reasons, score, src, tp_src), score, reasons


def htf_bias(frames: dict, t: pd.Timestamp) -> int:
    """1H ve 4H (kapanmış barlar) EMA20/EMA50 aynı yönde ise ±1, aksi 0."""
    s = []
    for tf, m in (("1H", 60), ("4H", 240)):
        df = frames.get(tf)
        if df is None or len(df) < 60:
            return 0
        d = df[df["time"] + pd.Timedelta(minutes=m) <= t]
        if len(d) < 60:
            return 0
        s.append(np.sign(ema(d["close"], 20).iloc[-1] - ema(d["close"], 50).iloc[-1]))
    return int(s[0]) if s[0] == s[1] else 0


# ---------------- sahne ----------------
def build_scene(bars: pd.DataFrame, zones: pd.DataFrame | None, frames: dict | None = None, decision_idx: int | None = None,
                model_side: int | None = None, spread_price: float = 0.0, window: int = WINDOW, symbol: str = "",
                min_score: int = 3) -> Scene:
    """bars: 5m OHLC. decision_idx: karar barı (varsayılan son). Sonrasındaki barlar KULLANILMAZ."""
    di = len(bars) - 1 if decision_idx is None else decision_idx
    b = bars.iloc[:di + 1].reset_index(drop=True)
    t = b["time"].iloc[-1] + STEP                                   # karar anı = son barın kapanışı
    a = float(atr(b).iloc[-1])
    ev, sw = structure(b)
    bsl, ssl, sweeps = liquidity(b)
    az = active_zones(zones, t, float(b["close"].iloc[-1]), a)
    az = [z for z in az if (z["top"] - z["bottom"]) <= 6 * a]                    # devasa bölgeler grafiği boğar
    bias = htf_bias(frames, t) if frames else 0
    idea, score, reasons = make_idea(b, ev, bsl, ssl, sweeps, az, a, bias, model_side, spread_price, min_score=min_score)
    lo = max(0, len(b) - window)
    w = b.iloc[lo:].reset_index(drop=True)
    n = len(w)
    rx = lambda i: float(max(0, i - lo))
    items: list[Item] = []
    for e in [e for e in ev if e["at"] >= lo + 5][-4:]:
        items.append(Item("structure", e["kind"], rx(e["from"]), rx(e["at"]), e["level"], color=GREEN if e["dir"] == 1 else RED,
                          caption=f"Yapı: {e['kind']} {'yukarı' if e['dir'] == 1 else 'aşağı'} ({e['level']:.5g})", extra={"dir": e["dir"]}))
    for x, name in ((bsl, "Buyside Liquidity"), (ssl, "Sellside Liquidity")):
        for q in x:
            items.append(Item("liquidity", f"{name} {q['price']:.5g}", rx(q["from"]), n - 1 + PAD, q["price"], color=BLUE,
                              caption=f"Likidite: {name} {q['price']:.5g}"))
    for s in sweeps[:1]:                                              # yalnızca en son süpürme
        items.append(Item("sweep", f"{s['kind']} süpürüldü", rx(s["at"]), rx(s["at"]), s["extreme"], color=ORANGE,
                          caption=f"{s['kind']} süpürüldü: fitil {s['price']:.5g} seviyesini aldı, kapanış geri döndü", extra={"kind": s["kind"]}))
    t0 = pd.DatetimeIndex(w["time"]).as_unit("ns").asi8
    seen = set()
    for z in az:
        if (z["kind"], z["dir"]) in seen or len(seen) >= 4:
            continue
        seen.add((z["kind"], z["dir"]))
        name, col = ZONE_STYLE[(z["kind"], z["dir"])]
        x0 = float(max(0, np.searchsorted(t0, z["avail_ns"]) - 1))
        items.append(Item("zone", f"{name} ({z['tf']})", x0, n - 1 + PAD, z["bottom"], z["top"], color=col,
                          caption=f"Bölge: {name} {z['bottom']:.5g}-{z['top']:.5g} ({z['tf']})"))
    verdict = f"Net yön yok (konfluans skoru {score:+d}; gerekli ±{min_score}). İşlem fikri üretilmedi."
    if idea:
        x_in = float(n) if idea.entry_type.startswith("limit") else float(n)
        items.append(Item("trade", f"{'LONG' if idea.side == 1 else 'SHORT'} · R:R {idea.rr:.2f}", x_in, x_in + 30, idea.entry, color=GREEN,
                          caption=f"İşlem fikri: {'LONG' if idea.side == 1 else 'SHORT'}, giriş {idea.entry:.5g} ({idea.entry_type}), SL {idea.sl:.5g}, TP {idea.tp:.5g}",
                          extra={"idea": idea}))
        r, rw = abs(idea.entry - idea.sl), abs(idea.tp - idea.entry)
        c0 = float(w["close"].iloc[-1])
        pts = [(n - 1, c0), (n + 4, idea.entry), (n + 9, idea.entry - idea.side * 0.3 * r), (n + 16, idea.entry + idea.side * 0.5 * rw),
               (n + 21, idea.entry + idea.side * 0.35 * rw), (n + 29, idea.tp)]
        items.append(Item("path", "Örnek senaryo yolu (tahmin değil)", n - 1, n + 29, c0, color=WHITE, points=pts,
                          caption="Kesikli çizgi örnek bir yol çizimidir, fiyat tahmini DEĞİLDİR"))
        verdict = (f"{'LONG ▲' if idea.side == 1 else 'SHORT ▼'}  giriş {idea.entry:.5g} ({idea.entry_type}) · SL {idea.sl:.5g} "
                   f"({abs(idea.sl - idea.entry) / idea.entry * 100:.2f}%) · TP {idea.tp:.5g} ({abs(idea.tp - idea.entry) / idea.entry * 100:.2f}%) · R:R {idea.rr:.2f}")
    order = {"structure": 0, "liquidity": 1, "sweep": 2, "zone": 3, "trade": 4, "path": 5}
    items.sort(key=lambda it: order[it.kind])
    return Scene(w, items, idea, f"{symbol} 5m analiz — {t:%d.%m.%Y %H:%M} UTC", t, a, verdict)


def describe_scene(scene: Scene) -> list[str]:
    """Çizilenleri düz Türkçe cümlelere döker (piyasa özeti)."""
    if scene.bars is None or scene.bars.empty:
        return []
    c = float(scene.bars["close"].iloc[-1])
    notes = []
    st = [i for i in scene.items if i.kind == "structure"]
    if st:
        e = st[-1]
        notes.append(f"Son yapı: {e.label} {'yukarı' if e.extra.get('dir') == 1 else 'aşağı'} ({e.y0:.5g} seviyesi kırıldı).")
    zs = [i for i in scene.items if i.kind == "zone"]
    inside = [z for z in zs if z.y0 <= c <= z.y1]
    for z in inside[:2]:
        notes.append(f"Fiyat şu an {z.label} bölgesinin içinde ({z.y0:.5g}-{z.y1:.5g}).")
    near = sorted((z for z in zs if z not in inside), key=lambda z: min(abs(z.y0 - c), abs(z.y1 - c)))[:2]
    for z in near:
        notes.append(f"Yakın bölge: {z.label} {z.y0:.5g}-{z.y1:.5g} (fiyata {min(abs(z.y0 - c), abs(z.y1 - c)):.5g} uzak).")
    liq = [i for i in scene.items if i.kind == "liquidity"]
    up = sorted((i.y0 for i in liq if i.y0 > c))
    dn = sorted((i.y0 for i in liq if i.y0 < c), reverse=True)
    if up or dn:
        notes.append("Likidite: " + ("üstte (BSL) %.5g" % up[0] if up else "üstte yok") + ", " + ("altta (SSL) %.5g" % dn[0] if dn else "altta yok") + ".")
    sw = [i for i in scene.items if i.kind == "sweep"]
    if sw:
        notes.append(f"Son likidite süpürmesi: {sw[0].label}.")
    return notes
