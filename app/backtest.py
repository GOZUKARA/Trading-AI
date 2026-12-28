"""Backtest: tek HESAP (5000$), birden çok sembol, 5m barlar. Kurallar canlıdaki ile aynı kod yolundan:
SL/TP zorunlu, risk motoru (lot, %2 tavan, marjin, günlük limit), haber yasağı (±4 sa), günlük pencere (ET),
spread/kayma/komisyon, min 5 dk. Çıkışlar labels.simulate_trades ile (etiketlerle birebir aynı mantık).
Varsayımlar: özkaynak = gerçekleşmiş bakiye (yüzen kâr/zarar sayılmaz), swap yok, sembol başına tek açık işlem,
çıkış zamanı = çıkış barının kapanışı (muhafazakâr)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import constants as c
from .labels import simulate_trades
from .news import NewsFilter
from .risk import Position, RiskEngine, RiskLimits, SymbolLimits, risk_pct_for_confidence
from .symbols import SymbolSpec
from .ten_am import to_ny

STEP = pd.Timedelta(minutes=5)


@dataclass
class BtConfig:
    start_equity: float = c.ACCOUNT_START_USD
    sl_atr: float = 1.5
    rr: float = 2.0
    horizon: int = 48
    slip_points: float = 0.0
    commission_per_lot: float = 0.0
    window_et: tuple | None = ("08:00", "17:00")      # yalnızca bu saatlerde YENİ işlem; None = 7/24
    max_pos_per_symbol: int = 1
    risk: RiskLimits = field(default_factory=RiskLimits)
    news: NewsFilter | None = None
    limits: dict | None = None                         # sembol -> SymbolLimits (MT5'ten gerçek değerler)


@dataclass
class Stream:
    symbol: str
    spec: SymbolSpec
    df: pd.DataFrame            # build_features çıktısı (time, meta_open_time, raw_atr gerekli)
    bars: pd.DataFrame          # 5m OHLC + spread
    signal: np.ndarray          # +1 / -1 / 0 (df ile hizalı)
    conf: np.ndarray | None = None
    conf_lo: float = 0.55
    conf_hi: float = 0.70


@dataclass
class BtResult:
    trades: pd.DataFrame
    metrics: dict
    skipped: dict
    equity_curve: pd.DataFrame
    config: BtConfig


def _hm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def in_window(ts: pd.Timestamp, window) -> bool:
    if window is None:
        return True
    ny = to_ny(ts)
    mins = ny.hour * 60 + ny.minute
    return _hm(window[0]) <= mins < _hm(window[1])


def _prepare(stream: Stream, cfg: BtConfig, sid: int) -> list[dict]:
    df, bars = stream.df.reset_index(drop=True), stream.bars.reset_index(drop=True)
    sig = np.asarray(stream.signal)
    if len(sig) != len(df):
        raise ValueError("signal df ile hizalı değil")
    idx = np.nonzero(sig != 0)[0]
    if len(idx) == 0:
        return []
    bt = pd.DatetimeIndex(bars["time"]).as_unit("ns").asi8
    dec = np.searchsorted(bt, pd.DatetimeIndex(df["meta_open_time"].iloc[idx]).as_unit("ns").asi8)
    sl_dist = cfg.sl_atr * df["raw_atr"].to_numpy()[idx]
    recs: list[dict] = []
    for side in (1, -1):
        m = sig[idx] == side
        if not m.any():
            continue
        res = simulate_trades(bars, dec[m], side, sl_dist[m], cfg.rr * sl_dist[m], stream.spec, cfg.horizon, cfg.slip_points)
        for k, i in enumerate(idx[m]):
            conf = None if stream.conf is None else float(stream.conf[i])
            row = res.iloc[k]
            ex_i = int(row["exit_idx"])
            recs.append({"sid": sid, "symbol": stream.symbol, "side": side, "time": df["time"].iloc[i], "valid": bool(row["valid"]),
                         "entry": row["entry"], "sl": row["sl"], "tp": row["tp"], "exit": row["exit"], "r": row["r"],
                         "out": int(row["out"]), "bars": int(row["bars"]), "fast": bool(row["fast"]), "conf": conf,
                         "exit_time": (bars["time"].iloc[ex_i] + STEP) if ex_i >= 0 else pd.NaT,
                         "conf_lo": stream.conf_lo, "conf_hi": stream.conf_hi, "sl_dist": abs(row["entry"] - row["sl"])})
    return sorted(recs, key=lambda r: (r["time"], r["sid"]))


def run_backtest(streams: list[Stream], cfg: BtConfig | None = None) -> BtResult:
    cfg = cfg or BtConfig()
    if abs(cfg.risk.slip_points - cfg.slip_points) > 1e-12 or abs(cfg.risk.commission_per_lot - cfg.commission_per_lot) > 1e-12:
        cfg.risk.slip_points, cfg.risk.commission_per_lot = cfg.slip_points, cfg.commission_per_lot   # tutarlılık
    eng = RiskEngine(cfg.risk)
    recs = sorted((r for k, s in enumerate(streams) for r in _prepare(s, cfg, k)), key=lambda r: (r["time"], r["sid"]))
    limits = {s.symbol: (cfg.limits or {}).get(s.symbol) or SymbolLimits.from_spec(s.spec) for s in streams}
    equity, open_pos, trades, skipped, pid = cfg.start_equity, [], [], Counter(), 0
    curve = [(recs[0]["time"] if recs else pd.Timestamp("1970-01-01", tz="UTC"), equity)]

    def close_until(t):
        nonlocal equity
        for p in sorted([p for p in open_pos if p["exit_time"] <= t], key=lambda p: p["exit_time"]):
            open_pos.remove(p)
            equity += p["pnl"]
            eng.register_close(p["id"], p["pnl"], p["exit_time"], equity)
            trades[p["tidx"]]["equity_after"] = equity
            curve.append((p["exit_time"], equity))

    for r in recs:
        t = r["time"]
        close_until(t)
        if not r["valid"]:
            skipped["simulasyon_gecersiz (boşluk/veri sonu)"] += 1
            continue
        if not in_window(t, cfg.window_et):
            skipped["pencere dışı"] += 1
            continue
        if cfg.news is not None:
            blocked, why = cfg.news.check(t)
            if blocked:
                skipped["haber yasağı" if "haber" in why else "takvim kapsamı dışı"] += 1
                continue
        if sum(1 for p in open_pos if p["symbol"] == r["symbol"]) >= cfg.max_pos_per_symbol:
            skipped["açık pozisyon var"] += 1
            continue
        lim = cfg.risk
        tgt = None
        if r["conf"] is not None:
            tgt = risk_pct_for_confidence(r["conf"], lim, r["conf_lo"], r["conf_hi"])
        d = eng.assess(t, limits[r["symbol"]], r["side"], r["entry"], r["sl"], r["tp"], equity, target_risk_pct=tgt)
        if not d.approved:
            skipped["risk: " + d.reasons[0]] += 1
            continue
        pnl = r["side"] * (r["exit"] - r["entry"]) * limits[r["symbol"]].contract_size * d.lots - cfg.commission_per_lot * d.lots
        pid += 1
        eng.register_open(Position(f"p{pid}", r["symbol"], r["side"], d.lots, d.risk_usd, d.margin_usd, t))
        reason = "TP" if r["out"] == 1 else ("SL" if r["out"] == -1 else "ZAMAN")
        trades.append({"id": f"p{pid}", "symbol": r["symbol"], "side": r["side"], "entry_time": t, "exit_time": r["exit_time"],
                       "lots": d.lots, "entry": r["entry"], "sl": r["sl"], "tp": r["tp"], "exit": r["exit"], "reason": reason,
                       "r": r["r"], "pnl": pnl, "risk_usd": d.risk_usd, "risk_pct": d.risk_pct, "rr_plan": d.rr,
                       "fast": r["fast"], "hold_min": (r["exit_time"] - t).total_seconds() / 60, "conf": r["conf"],
                       "equity_after": np.nan})
        open_pos.append({"id": f"p{pid}", "symbol": r["symbol"], "exit_time": r["exit_time"], "pnl": pnl, "tidx": len(trades) - 1})
        skipped["işlem açıldı"] += 1
    close_until(pd.Timestamp("2262-01-01", tz="UTC"))
    tr = pd.DataFrame(trades)
    ec = pd.DataFrame(curve, columns=["time", "equity"])
    return BtResult(tr, compute_metrics(tr, ec, cfg), dict(skipped), ec, cfg)


def compute_metrics(tr: pd.DataFrame, ec: pd.DataFrame, cfg: BtConfig) -> dict:
    s0 = cfg.start_equity
    if tr.empty:
        return {"n": 0, "final_equity": s0, "return_pct": 0.0, "max_dd_pct": 0.0}
    pnl = tr["pnl"].to_numpy()
    eq = np.concatenate([[s0], ec["equity"].to_numpy()[1:]]) if len(ec) > 1 else np.array([s0])
    peak = np.maximum.accumulate(eq)
    gl = -pnl[pnl < 0].sum()
    t0, t1 = tr["entry_time"].min(), tr["exit_time"].max()
    days = max((t1 - t0).total_seconds() / 86400, 1.0)
    daily = tr.groupby(tr["exit_time"].dt.date)["pnl"].sum() / s0
    loss_streak = cur = 0
    for x in pnl:
        cur = cur + 1 if x < 0 else 0
        loss_streak = max(loss_streak, cur)
    timeouts = tr[tr["reason"] == "ZAMAN"]
    return {"n": len(tr), "win_rate": float((pnl > 0).mean()), "avg_r": float(tr["r"].mean()),
            "expectancy_usd": float(pnl.mean()), "pf": float(pnl[pnl > 0].sum() / gl) if gl > 0 else float("inf"),
            "final_equity": float(s0 + pnl.sum()), "return_pct": float(pnl.sum() / s0 * 100),
            "max_dd_pct": float(((peak - eq) / peak).max() * 100),
            "sharpe_daily": float(daily.mean() / daily.std(ddof=1) * np.sqrt(252)) if len(daily) > 2 and daily.std(ddof=1) > 0 else float("nan"),
            "trades_per_day": float(len(tr) / days), "max_loss_streak": loss_streak, "avg_hold_min": float(tr["hold_min"].mean()),
            "risk_max_pct": float(tr["risk_pct"].max()), "risk_mean_pct": float(tr["risk_pct"].mean()),
            "fast_trades": int(tr["fast"].sum()), "fast_rate": float(tr["fast"].mean()),
            "manual_minhold_violations": int((timeouts["hold_min"] < c.MIN_TRADE_SECONDS / 60).sum()),
            "days": days}


def backtest_model(df: pd.DataFrame, bars: pd.DataFrame, spec: SymbolSpec, model, cfg: BtConfig | None = None,
                   symbol: str | None = None) -> BtResult:
    """Eğitilmiş HybridModel sinyalleriyle tek sembol backtest. Güven -> risk % (hedef aralığında)."""
    pr = model.predict(df)
    sig = pr["signal"].to_numpy()
    conf = np.where(sig == 1, pr["p_long"], np.where(sig == -1, pr["p_short"], np.nan))
    lo = min(x for x in (model.thr_long, model.thr_short) if x is not None) if (model.thr_long is not None or model.thr_short is not None) else 0.55
    st = Stream(symbol or spec.name, spec, df, bars, sig, conf, conf_lo=lo, conf_hi=min(lo + 0.2, 0.95))
    return run_backtest([st], cfg)


def format_backtest(res: BtResult) -> str:
    m = res.metrics
    if m["n"] == 0:
        return "İşlem yok. Nedenler: " + ", ".join(f"{k}={v}" for k, v in res.skipped.items())
    L = [f"{m['n']} işlem, {m['days']:.0f} gün, günde {m['trades_per_day']:.2f} işlem.",
         f"Bakiye: {res.config.start_equity:,.0f}$ -> {m['final_equity']:,.0f}$ ({m['return_pct']:+.1f}%). Maks. düşüş: %{m['max_dd_pct']:.1f}.",
         f"Kazanç oranı %{m['win_rate'] * 100:.0f}, ort. R {m['avg_r']:+.2f}, PF {m['pf']:.2f}, beklenti {m['expectancy_usd']:+.1f}$/işlem, "
         f"ardışık en çok {m['max_loss_streak']} kayıp.",
         f"Risk/işlem: ort. %{m['risk_mean_pct']:.2f}, en yüksek %{m['risk_max_pct']:.2f} (tavan %{res.config.risk.max_risk_pct:g}).",
         f"5 dk kuralı: elle/zaman kapanışı ihlali {m['manual_minhold_violations']}; borsa SL/TP ile 5 dk içinde çıkan {m['fast_trades']} (%{m['fast_rate'] * 100:.1f}).",
         "Atlanan: " + ", ".join(f"{k}={v}" for k, v in sorted(res.skipped.items(), key=lambda x: -x[1]))]
    if res.config.news is None:
        L.append("UYARI: haber filtresi KAPALI.")
    return "\n".join(L)
