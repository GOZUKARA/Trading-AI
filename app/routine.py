"""Günlük görev hattı (her 5m bar kapanışında, sırayla): 1 grafik tara, 2 haber oku, 3 mum fitil izle, 4 stop koy,
5 simüle et, 6 risk hesapla. Saf fonksiyon: MT5'i bilmez, test edilebilir.
Durumlar: ok | bilgi | veto (işlemi durdurur) | atla (üstteki bir kapı kapalı olduğu için çalışmadı).
VETO kuralları: model yok/veri eski/geçmiş yetersiz, haber (takvim yok dahil), ters fitil (ret mumu), son dönem simülasyonu
kârsız (yeterli işlem varsa), risk reddi. Pencere dışı = tüm görevler atlanır."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import BtConfig, in_window
from .charts import trade_summary
from .labels import label_features
from .news import NewsFilter
from .risk import RiskEngine, SymbolLimits, risk_pct_for_confidence
from .symbols import SymbolSpec
from .train import trade_stats

NAMES = ["1. Grafik tara", "2. Haber oku", "3. Mum fitil izle", "4. Stop koy", "5. Simüle et", "6. Risk hesapla"]
TASK_NAMES = NAMES
ADVERSE_MAX = 0.5          # ters fitil / mum aralığı bu orana ulaşırsa ret mumu sayılır (VARSAYIM)


@dataclass
class Task:
    name: str
    status: str
    detail: str
    data: dict = field(default_factory=dict)


@dataclass
class RoutineResult:
    tasks: list = field(default_factory=list)
    proposal: dict | None = None
    approved: bool = False
    reasons: list = field(default_factory=list)
    chart: Path | None = None
    summary: str = ""
    notes: list = field(default_factory=list)      # piyasa özeti (FVG/OB/likidite... düz Türkçe)
    guide: list = field(default_factory=list)      # 'şimdi ne yapmalıyım'

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)


def wick_analysis(bars: pd.DataFrame, side: int, sweep_lookback: int = 10, adverse_max: float = ADVERSE_MAX) -> dict:
    """Son kapanmış mumun fitilleri. adverse = işleme TERS taraftaki fitil (long için üst). Süpürme: fitil önceki
    dibi/tepeyi aldı, kapanış geri döndü."""
    last = bars.iloc[-1]
    rng = float(last["high"] - last["low"])
    if rng <= 0:
        return {"upper": 0.0, "lower": 0.0, "adverse": 0.0, "ok": True, "sweep": False}
    upper = float((last["high"] - max(last["open"], last["close"])) / rng)
    lower = float((min(last["open"], last["close"]) - last["low"]) / rng)
    adverse = upper if side == 1 else lower
    prev = bars.iloc[-1 - sweep_lookback:-1]
    sweep = False
    if len(prev):
        sweep = bool((side == 1 and last["low"] < prev["low"].min() and last["close"] > prev["low"].min()) or
                     (side == -1 and last["high"] > prev["high"].max() and last["close"] < prev["high"].max()))
    return {"upper": upper, "lower": lower, "adverse": adverse, "ok": adverse < adverse_max, "sweep": sweep}


def run_routine(symbol: str, spec: SymbolSpec, frames: dict, model, news: NewsFilter | None, cfg: BtConfig, equity: float,
                engine: RiskEngine, limits: SymbolLimits, *, feat: pd.DataFrame | None = None, now=None, min_sim_trades: int = 30,
                require_news: bool = True, margin_per_lot: float | None = None, stale_min: float = 10.0, sim_rows: int = 3000,
                wick_max: float = ADVERSE_MAX) -> RoutineResult:
    out = RoutineResult()

    def pad(why: str) -> None:
        for i in range(len(out.tasks), 6):
            out.tasks.append(Task(NAMES[i], "atla", why))

    def add(i: int, status: str, detail: str, data: dict | None = None) -> None:
        out.tasks.append(Task(NAMES[i], status, detail, data or {}))
        if status == "veto":
            out.reasons.append(detail)

    # ---- hazırlık kapıları (1. görevde) ----
    if model is None:
        add(0, "veto", "model yok: önce 'Eğit' ile modeli eğitin")
        pad("model yok")
        return out
    if feat is None or len(feat) == 0 or "5m" not in frames or len(frames["5m"]) < 50:
        add(0, "veto", "yeterli geçmiş veri yok")
        pad("veri yok")
        return out
    row = feat.iloc[-1]
    t = pd.Timestamp(row["time"])
    if now is not None and pd.Timestamp(now) - t > timedelta(minutes=stale_min):
        add(0, "veto", f"veri eski (son bar {t:%d.%m %H:%M} UTC)")
        pad("veri eski")
        return out
    if not in_window(t, cfg.window_et):
        out.tasks.append(Task(NAMES[0], "atla", f"pencere dışı {cfg.window_et[0]}-{cfg.window_et[1]} ET"))
        out.reasons.append("pencere dışı")
        pad("pencere dışı")
        return out

    sub = feat.iloc[-sim_rows:].reset_index(drop=True)
    preds = model.predict(sub)
    pred = preds.iloc[-1]
    side = int(pred["signal"])

    def news_task() -> None:
        if news is None:
            if require_news:
                add(1, "veto", "Haber takvimi yok: MT5'te NewsExport.mq5 çalıştırın (güvenli taraf: işlem yok)")
            else:
                add(1, "bilgi", "haber filtresi KAPALI (takvim yok)")
            return
        blocked, why = news.check(t)
        if blocked:
            add(1, "veto", why)
            return
        nxt = news.next_block_start(t)
        add(1, "ok", "Haber yasağı yok" + (f"; sonraki yasak başlangıcı {nxt:%d.%m %H:%M} UTC" if nxt is not None else ""))

    # ---- 1. grafik tara ----
    if side == 0:
        add(0, "bilgi", "sinyal yok")
        out.reasons.append("sinyal yok")
        news_task()                                    # haber yine okunur
        pad("sinyal yok")
        return out
    p = float(pred["p_long"] if side == 1 else pred["p_short"])
    trend = float(pred["p_up"] - pred["p_down"]) * side
    add(0, "ok", f"{'LONG' if side == 1 else 'SHORT'} sinyali, model olasılığı %{100 * p:.0f}, trend uyumu {trend:+.2f}")
    # ---- 2. haber oku ----
    news_task()
    # ---- 3. mum fitil izle ----
    bars = frames["5m"]
    w = wick_analysis(bars, side, adverse_max=wick_max)
    wtxt = f"{'üst' if side == 1 else 'alt'} (ters) fitil %{100 * w['adverse']:.0f}" + (", likidite süpürme" if w["sweep"] else "")
    if w["ok"]:
        add(2, "ok", wtxt, w)
    else:
        add(2, "veto", f"ret mumu: {wtxt}", w)
    # ---- 4. stop koy ----
    last = bars.iloc[-1]
    sl_dist = cfg.sl_atr * float(row["raw_atr"])
    if not np.isfinite(sl_dist) or sl_dist <= 0:
        add(3, "veto", "ATR geçersiz: SL kurulamadı")
        entry = sl = tp = np.nan
    else:
        entry = float(last["close"]) + (float(last["spread"]) * spec.point if side == 1 else 0.0)     # tahmini: sonraki açılış
        sl, tp = entry - side * sl_dist, entry + side * cfg.rr * sl_dist
        add(3, "ok", f"Giriş ~{entry:.5g}, SL {sl:.5g} ({cfg.sl_atr:g} x ATR), TP {tp:.5g} (1:{cfg.rr:g})",
            {"entry": entry, "sl": sl, "tp": tp, "sl_dist": sl_dist, "tp_dist": cfg.rr * sl_dist})
    # ---- 5. simüle et (son dönem, aynı kurallarla) ----
    lab = label_features(sub, bars, spec, sl_atr=cfg.sl_atr, rr=cfg.rr, horizon=cfg.horizon, slip_points=cfg.slip_points)
    st = trade_stats(lab, preds["signal"].to_numpy())
    txt = f"Son {len(sub)} bar: {st['n']} işlem, kazanç %{100 * (st['win_rate'] if st['n'] else 0):.0f}, ort. R {st['mean_r']:+.2f}"
    if st["n"] < min_sim_trades:
        add(4, "bilgi", txt + " (yeterli işlem yok, eşik uygulanmadı)", st)
    elif st["mean_r"] <= 0:
        add(4, "veto", txt + " (kârsız)", st)
    else:
        add(4, "ok", txt, st)
    # ---- 6. risk hesapla ----
    if np.isfinite(sl_dist) and sl_dist > 0:
        lo = min([x for x in (getattr(model, "thr_long", None), getattr(model, "thr_short", None)) if x is not None], default=0.55)
        tgt = risk_pct_for_confidence(p, engine.lim, lo, min(lo + 0.2, 0.95))
        d = engine.assess(t, limits, side, entry, sl, tp, equity, target_risk_pct=tgt, margin_per_lot=margin_per_lot)
        if d.approved:
            add(5, "ok", f"Lot {d.lots:g}, risk {d.risk_usd:.0f}$ (%{d.risk_pct:.2f}), marjin {d.margin_usd:.0f}$" + (f" [{'; '.join(d.notes)}]" if d.notes else ""),
                {"lots": d.lots})
        else:
            add(5, "veto", "Risk reddi: " + "; ".join(d.reasons))
    else:
        out.tasks.append(Task(NAMES[5], "atla", "SL yok"))
    if not any(x.status == "veto" for x in out.tasks):
        out.proposal = {"symbol": symbol, "side": side, "entry_time": t, "entry": entry, "sl": sl, "tp": tp, "sl_dist": sl_dist,
                        "tp_dist": cfg.rr * sl_dist, "lots": d.lots, "risk_usd": d.risk_usd, "risk_pct": d.risk_pct,
                        "margin_usd": d.margin_usd, "rr": d.rr, "conf": p}
        out.approved = True
        out.summary = trade_summary(out.proposal, [out.tasks[0].detail, out.tasks[2].detail, out.tasks[4].detail])
    return out
