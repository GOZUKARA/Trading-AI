"""Sahneyi animasyonlu GIF olarak çizer (videodaki gibi adım adım): yapı -> likidite -> süpürme -> bölgeler -> işlem kutusu -> senaryo yolu.
Yalnızca matplotlib + Pillow (exe'ye gömülür, ek kurulum yok). Qt tarafı GIF'i QMovie ile oynatır."""
from __future__ import annotations

import os
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from .overlay import BLUE, GREEN, ORANGE, RED, WHITE, Item, Scene  # noqa: E402

BG, GRID, UP, DN = "#0e1116", "#1b2029", "#2ebd85", "#f6465d"
STEPS = {"structure": 3, "liquidity": 3, "sweep": 3, "zone": 3, "trade": 6, "path": 8}


def _candles(ax, w):
    x = np.arange(len(w))
    o, h, l, c = (w[k].to_numpy() for k in ("open", "high", "low", "close"))
    col = np.where(c >= o, UP, DN)
    ax.vlines(x, l, h, colors=col, linewidth=0.8, zorder=2)
    ax.bar(x, np.maximum(np.abs(c - o), (h.max() - l.min()) * 0.0015), bottom=np.minimum(o, c), width=0.7, color=col, zorder=3)


def _draw_item(ax, it: Item, p: float, xr: float) -> None:
    """p: 0..1 ilerleme."""
    a = max(0.05, min(1.0, p))
    if it.kind == "structure":
        x1 = it.x0 + (it.x1 - it.x0) * p
        ax.plot([it.x0, x1], [it.y0, it.y0], color=it.color, linewidth=1.2, linestyle=(0, (4, 3)), alpha=0.9, zorder=4)
        if p >= 0.99:
            ax.text((it.x0 + it.x1) / 2, it.y0, it.label, color=it.color, fontsize=8, fontweight="bold", ha="center",
                    va="bottom" if it.extra.get("dir") == 1 else "top", zorder=6)
    elif it.kind == "liquidity":
        x1 = it.x0 + (it.x1 - it.x0) * p
        ax.plot([it.x0, x1], [it.y0, it.y0], color=it.color, linewidth=1.1, alpha=0.9, zorder=4)
        if p >= 0.99:
            ax.text(xr, it.y0, it.label + " ", color=it.color, fontsize=7.5, ha="right", va="bottom", zorder=6)
    elif it.kind == "sweep":
        ax.scatter([it.x0], [it.y0], s=30 + 170 * a, facecolors="none", edgecolors=it.color, linewidths=1.6, alpha=a, zorder=6)
        if p >= 0.99:
            ax.text(it.x0, it.y0, " " + it.label, color=it.color, fontsize=8, fontweight="bold", va="bottom" if it.extra["kind"] == "BSL" else "top", zorder=6)
    elif it.kind == "zone":
        ax.add_patch(plt.Rectangle((it.x0, it.y0), it.x1 - it.x0, it.y1 - it.y0, color=it.color, alpha=0.28 * a, zorder=1))
        ax.plot([it.x0, it.x1], [it.y1, it.y1], color=it.color, linewidth=0.8, alpha=a, zorder=4)
        ax.plot([it.x0, it.x1], [it.y0, it.y0], color=it.color, linewidth=0.8, alpha=a, zorder=4)
        if p >= 0.99:
            ax.text(it.x0 + 1, it.y1, it.label, color=it.color, fontsize=7.5, va="top", zorder=6)
    elif it.kind == "trade":
        idea = it.extra["idea"]
        x0, x1 = it.x0, it.x1
        ax.add_patch(plt.Rectangle((x0, min(idea.entry, idea.tp)), x1 - x0, abs(idea.tp - idea.entry), color=GREEN, alpha=0.30 * a, zorder=1))
        ax.add_patch(plt.Rectangle((x0, min(idea.entry, idea.sl)), x1 - x0, abs(idea.entry - idea.sl), color=RED, alpha=0.30 * a, zorder=1))
        ax.plot([x0, x1], [idea.entry, idea.entry], color=WHITE, linewidth=1.0, alpha=a, zorder=5)
        if p >= 0.99:
            pc = lambda v: abs(v - idea.entry) / idea.entry * 100
            ax.text(x0 + 1, idea.tp, f"Hedef {'+' if idea.side == 1 else '-'}{pc(idea.tp):.2f}% @ {idea.tp:.5g}", color="white", fontsize=8, fontweight="bold",
                    va="top" if idea.side == 1 else "bottom", bbox=dict(facecolor=GREEN, alpha=0.85, edgecolor="none", pad=2), zorder=7)
            ax.text(x0 + 1, idea.sl, f"Stop {'-' if idea.side == 1 else '+'}{pc(idea.sl):.2f}% @ {idea.sl:.5g}", color="white", fontsize=8, fontweight="bold",
                    va="bottom" if idea.side == 1 else "top", bbox=dict(facecolor=RED, alpha=0.85, edgecolor="none", pad=2), zorder=7)
            ax.text(x0 + 1, idea.entry, it.label + f"  · giriş {idea.entry:.5g}", color="white", fontsize=8.5, fontweight="bold", va="center",
                    bbox=dict(facecolor="#2b3340", alpha=0.95, edgecolor="none", pad=2), zorder=7)
    elif it.kind == "path":
        pts = np.array(it.points, float)
        seg = max(2, int(np.ceil(len(pts) * p)))
        ax.plot(pts[:seg, 0], pts[:seg, 1], color=WHITE, linewidth=1.6, linestyle=(0, (3, 3)), zorder=6)
        if p >= 0.99:
            ax.text(pts[1, 0], pts[1, 1], "  " + it.label, color=WHITE, fontsize=7, alpha=0.8, va="top", zorder=7)


def _frame(scene: Scene, upto: int, prog: float, caption: str, size, dpi) -> Image.Image:
    w = scene.bars
    n = len(w)
    fig = plt.figure(figsize=size, dpi=dpi, facecolor=BG)
    try:
        ax = fig.add_axes([0.05, 0.19, 0.84, 0.72], facecolor=BG)
        _candles(ax, w)
        xr = n - 1 + 40
        ys = [w["low"].min(), w["high"].max()]
        for it in scene.items:
            ys += [it.y0] + ([it.y1] if it.y1 else []) + ([p[1] for p in it.points] if it.points else [])
        pad = (max(ys) - min(ys)) * 0.04
        ax.set_xlim(-1, xr)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
        for i, it in enumerate(scene.items):
            if i < upto:
                _draw_item(ax, it, 1.0, xr)
            elif i == upto and prog > 0:
                _draw_item(ax, it, prog, xr)
        ax.yaxis.tick_right()
        ax.tick_params(colors="#9aa4b2", labelsize=8)
        ax.grid(color=GRID, linewidth=0.6)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_xticks([])
        fig.text(0.05, 0.955, scene.title, color=WHITE, fontsize=11, fontweight="bold", va="center")
        fig.text(0.05, 0.115, "\n".join(w2 for ln in caption.split("\n") for w2 in (textwrap.wrap(ln, 118) or [""])), color="#c8d0dc", fontsize=8.8, va="top")
        fig.text(0.05, 0.02, "Analiz çizimidir; yatırım tavsiyesi veya fiyat tahmini değildir. Kanıtlanmamış fikirler işlem sinyali değildir.", color="#6b7686", fontsize=7)
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    finally:
        plt.close(fig)


def render_gif(scene: Scene, path, fps: int = 8, size=(9.0, 5.6), dpi: int = 90, colors: int = 72) -> Path:
    """Adım adım çizim animasyonu. Dönüş: GIF yolu."""
    frames: list[Image.Image] = []
    intro = "Grafik analiz ediliyor: yapı, likidite ve bölgeler adım adım çizilecek..."
    frames += [_frame(scene, -1, 0.0, intro, size, dpi)] * 5
    for i, it in enumerate(scene.items):
        k = STEPS.get(it.kind, 3)
        for s in range(1, k + 1):
            frames.append(_frame(scene, i, s / k, it.caption, size, dpi))
    final = scene.verdict
    if scene.idea:
        final += "\nNeden: " + "; ".join(scene.idea.reasons[:4]) + f". Hedef: {scene.idea.tp_source}."
        if scene.idea.lots is not None:
            final += f"  Lot {scene.idea.lots:g}, risk {scene.idea.risk_usd:.0f}$ (%{scene.idea.risk_pct:.2f})."
        if not scene.idea.tradable:
            final += f"\nİŞLEM ÖNERİLMEZ: {scene.idea.blocked}"
    last = _frame(scene, len(scene.items), 0.0, final, size, dpi)
    frames += [last] * 16
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=colors) for f in frames]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp_" + path.name)
    pal[0].save(tmp, format="GIF", save_all=True, append_images=pal[1:], duration=int(1000 / fps), loop=0, optimize=True, disposal=1)
    os.replace(tmp, path)
    return path


def render_png(scene: Scene, path, size=(9.0, 5.6), dpi: int = 100) -> Path:
    """Son durum (tüm çizimler) tek PNG."""
    cap = scene.verdict + (("\nNeden: " + "; ".join(scene.idea.reasons[:4])) if scene.idea else "")
    im = _frame(scene, len(scene.items), 0.0, cap, size, dpi)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="PNG")
    return path
