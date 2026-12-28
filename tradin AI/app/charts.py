"""İşlem grafikleri (giriş/SL/TP/çıkış, EMA9/EMA20) ve kısa metin özeti. Yalnızca matplotlib (Agg), pencere açmaz.
Grafik GEÇMİŞ barlarla çizilir; öneri/senaryo grafiğinde gelecek boş bırakılır (sızıntı yok)."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .features import ema  # noqa: E402

STEP = pd.Timedelta(minutes=5)
GREEN, RED, GREY = "#2e9e5b", "#d64545", "#6b7280"


def _get(t, k, default=None):
    v = t.get(k, default) if hasattr(t, "get") else getattr(t, k, default)
    return default if (v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT) else v


def trade_summary(t, notes: list | None = None) -> str:
    """Kısa Türkçe özet. t: backtest işlem satırı veya öneri sözlüğü (exit_time yoksa 'öneri')."""
    side = int(_get(t, "side"))
    entry, sl, tp = float(_get(t, "entry")), float(_get(t, "sl")), float(_get(t, "tp"))
    risk_d, rew_d = abs(entry - sl), abs(tp - entry)
    dec = 5 if entry < 50 else 2
    f = lambda x: f"{x:.{dec + (3 if entry < 50 else 0)}f}" if entry < 50 else f"{x:.2f}"
    done = _get(t, "exit_time") is not None
    head = f"{_get(t, 'symbol', '')} {'LONG' if side == 1 else 'SHORT'} " + ("işlemi" if done else "ÖNERİSİ (henüz açılmadı)")
    L = [f"{head}. Giriş {f(entry)}, SL {f(sl)} ({f(risk_d)} uzak), TP {f(tp)} ({f(rew_d)} uzak), risk/ödül 1:{rew_d / risk_d:.1f}."]
    if _get(t, "lots") is not None:
        L.append(f"Lot {float(_get(t, 'lots')):g}, risk {float(_get(t, 'risk_usd', 0)):.0f}$ (%{float(_get(t, 'risk_pct', 0)):.2f}).")
    if _get(t, "conf") is not None:
        L.append(f"Model güveni %{100 * float(_get(t, 'conf')):.0f}.")
    if done and _get(t, "pnl") is not None:
        r = _get(t, "r")
        L.append(f"Sonuç: {_get(t, 'reason', '?')}, {float(_get(t, 'pnl')):+.0f}$" + (f" ({float(r):+.2f}R)" if r is not None else "")
                 + f", süre {float(_get(t, 'hold_min', 0)):.0f} dk." + (" 5 dk içinde çıktı (borsa SL/TP)." if _get(t, "fast", False) else ""))
    if notes:
        L.append("Neden: " + "; ".join(notes) + ".")
    return " ".join(L)


def _candles(ax, df: pd.DataFrame, x0: int) -> None:
    x = np.arange(len(df)) + x0
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    up = c >= o
    col = np.where(up, GREEN, RED)
    ax.vlines(x, l, h, colors=col, linewidth=0.9, zorder=2)
    body = np.maximum(np.abs(c - o), (h.max() - l.min()) * 0.0015)
    ax.bar(x, body, bottom=np.minimum(o, c), width=0.7, color=col, zorder=3)


def trade_chart(bars: pd.DataFrame, trade, out_path, before: int = 48, after: int = 24, notes: list | None = None,
                horizon: int = 48) -> Path:
    """bars: 5m OHLC. trade: entry_time, side, entry, sl, tp (+ opsiyonel exit_time, exit, reason, pnl, lots...)."""
    bars = bars.reset_index(drop=True)
    side = int(_get(trade, "side"))
    if side not in (1, -1):
        raise ValueError("side +1/-1 olmalı")
    times = bars["time"]
    t_in = pd.Timestamp(_get(trade, "entry_time"))
    i0 = int(times.searchsorted(t_in))
    t_out = _get(trade, "exit_time")
    done = t_out is not None
    live_edge = (not done) and len(bars) > 0 and t_in == times.iloc[-1] + STEP       # canlı öneri: giriş barı henüz oluşmadı
    if live_edge:
        i0 = len(bars)
    elif i0 >= len(bars) or times.iloc[i0] != t_in:
        raise ValueError("giriş zamanı barlarda yok")
    i1 = int(times.searchsorted(pd.Timestamp(t_out) - STEP)) if done else i0
    lo = max(0, i0 - before)
    hi = min(len(bars), i1 + after + 1) if done else i0          # öneri: yalnızca giriş ÖNCESİ kapanmış barlar
    if hi <= lo:
        raise ValueError("grafik için yeterli geçmiş bar yok")
    view = bars.iloc[lo:hi]
    e9, e20 = ema(bars["close"], 9).iloc[lo:hi], ema(bars["close"], 20).iloc[lo:hi]      # nedensel (geçmişten)
    entry, sl, tp = float(_get(trade, "entry")), float(_get(trade, "sl")), float(_get(trade, "tp"))

    fig = plt.figure(figsize=(10, 6.6), dpi=110)
    try:
        ax = fig.add_axes([0.07, 0.25, 0.9, 0.67])
        _candles(ax, view, lo)
        ax.plot(np.arange(lo, hi), e9.to_numpy(), color="#2563eb", linewidth=1.0, label="EMA9", zorder=4)
        ax.plot(np.arange(lo, hi), e20.to_numpy(), color="#f59e0b", linewidth=1.0, label="EMA20", zorder=4)
        x_end = (i1 if done else i0 + horizon) + 0.5
        ax.add_patch(plt.Rectangle((i0 - 0.5, min(entry, tp)), x_end - i0 + 0.5, abs(tp - entry), color=GREEN, alpha=0.13, zorder=1))
        ax.add_patch(plt.Rectangle((i0 - 0.5, min(entry, sl)), x_end - i0 + 0.5, abs(entry - sl), color=RED, alpha=0.13, zorder=1))
        rr = abs(tp - entry) / abs(entry - sl)
        ax.set_xlim(lo - 1, hi if done else i0 + horizon)
        xr = ax.get_xlim()[1]
        for y, lab, col in ((tp, f"TP {tp:.5g} (+{rr:.1f}R)", GREEN), (entry, f"Giriş {entry:.5g}", GREY), (sl, f"SL {sl:.5g} (-1R)", RED)):
            ax.axhline(y, color=col, linewidth=1.0, linestyle="--", zorder=2)
            ax.text(xr, y, lab + " ", color=col, fontsize=8, va="bottom", ha="right", zorder=5,
                    bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.0))
        ax.scatter([i0], [entry], marker="^" if side == 1 else "v", s=110, color="black", zorder=6, label="Giriş")
        if done and _get(trade, "exit") is not None:
            win = float(_get(trade, "pnl", 0)) > 0
            ax.scatter([i1], [float(_get(trade, "exit"))], marker="o", s=70, color=GREEN if win else RED, edgecolor="black", zorder=6, label="Çıkış")
        ys = np.concatenate([view["low"].to_numpy(), view["high"].to_numpy(), [sl, tp]])
        pad = (ys.max() - ys.min()) * 0.05
        ax.set_ylim(ys.min() - pad, ys.max() + pad)
        step = max(1, (hi - lo) // 8)
        ticks = list(range(lo, hi, step))
        ax.set_xticks(ticks)
        ax.set_xticklabels([times.iloc[i].strftime("%d.%m %H:%M") for i in ticks], rotation=0, fontsize=7)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(alpha=0.15)
        ax.legend(loc="upper left", fontsize=7, ncol=4, frameon=False)
        sym = _get(trade, "symbol", "")
        ttl = f"{sym} {'LONG' if side == 1 else 'SHORT'}" + ("" if done else "  — ÖNERİ")
        if done and _get(trade, "pnl") is not None:
            ttl += f"   {float(_get(trade, 'pnl')):+.0f}$" + (f" ({float(_get(trade, 'r')):+.2f}R)" if _get(trade, "r") is not None else "")
        ax.set_title(ttl + "   [saatler UTC]", fontsize=11, loc="left")
        import textwrap
        fig.text(0.07, 0.17, "\n".join(textwrap.wrap(trade_summary(trade, notes), 125)), fontsize=8.5, va="top", ha="left")
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name("tmp_" + out.name)
        fig.savefig(tmp, format="png")
        os.replace(tmp, out)
    finally:
        plt.close(fig)
    return out


def save_trade_report(trades: pd.DataFrame, bars: pd.DataFrame, out_dir, max_charts: int = 30, select: str = "first",
                      prefix: str = "islem") -> list[tuple[Path, str]]:
    """select: 'first' (zaman sırasıyla ilk N) | 'extremes' (en iyi ve en kötü N/2)."""
    if trades.empty:
        return []
    tr = trades.reset_index(drop=True)
    if select == "extremes":
        k = max(1, max_charts // 2)
        order = tr["pnl"].sort_values()
        idx = list(order.index[:k]) + [i for i in order.index[::-1][:k] if i not in order.index[:k]]
    elif select == "first":
        idx = list(tr.sort_values("entry_time").index[:max_charts])
    else:
        raise ValueError("select 'first' veya 'extremes'")
    out = []
    for n, i in enumerate(idx):
        row = tr.loc[i]
        p = Path(out_dir) / f"{prefix}_{n + 1:03d}_{row['symbol']}_{pd.Timestamp(row['entry_time']):%Y%m%d_%H%M}.png"
        out.append((trade_chart(bars, row, p), trade_summary(row)))
    return out
