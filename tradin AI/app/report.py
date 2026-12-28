"""Rapor: Excel (.xlsx, canlı formüllü) ve PDF (Türkçe karakter destekli). Sunucu/komut satırı gerekmez.
xlsx: Arial, toplamlar formüldür (işlem satırlarından hesaplanır), girdi hücreleri mavi/sarı, varsayımlar sayfada.
pdf: DejaVu Sans (matplotlib ile birlikte gelir; ş, ğ, İ, ı doğru basılır)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.chart import LineChart, Reference  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

from .backtest import BtConfig, BtResult  # noqa: E402
from .compare import INFO, CompareResult  # noqa: E402

DISCLAIMER = ("Geçmiş veya simüle performans gelecekteki sonuçların garantisi değildir. Bu rapor yatırım tavsiyesi değildir. "
              "Sentetik veriyle üretilen sonuçlar gerçek piyasa performansı hakkında bilgi vermez.")


@dataclass
class ReportData:
    title: str = "Yapay Zeka Trading Raporu"
    data_note: str = ""
    backtest: BtResult | None = None
    compare: CompareResult | None = None
    train_text: str = ""
    folds: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)
    trade_charts: list = field(default_factory=list)          # (png_yolu, özet_metin)
    generated: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))


def default_assumptions(cfg: BtConfig) -> list[str]:
    r = cfg.risk
    return [
        f"Başlangıç bakiyesi {cfg.start_equity:,.0f}$, kaldıraç 1:{r.leverage:g}.",
        f"SL = {cfg.sl_atr:g} x ATR(5m), TP = {cfg.rr:g} x SL. En uzun işlem süresi {cfg.horizon * 5} dk.",
        f"Risk: hedef %{r.target_min_pct:g}-{r.target_max_pct:g}, tavan %{r.max_risk_pct:g}; lot aşağı yuvarlanır.",
        f"VARSAYIM: günlük kayıp limiti %{r.max_daily_loss_pct:g}, toplam açık risk %{r.max_open_risk_pct:g}, "
        f"en çok {r.max_open_positions} pozisyon, marjin kullanımı %{r.max_margin_usage_pct:g}, min risk/ödül {r.min_rr:g}.",
        ("Haber yasağı: yüksek önemli haberden 4 saat önce/sonra YENİ işlem yok." if cfg.news is not None
         else "UYARI: haber filtresi KAPALI."),
        (f"Yeni işlem penceresi: {cfg.window_et[0]}-{cfg.window_et[1]} (New York saati)." if cfg.window_et else "İşlem penceresi: 7/24."),
        f"Maliyet: kayma {cfg.slip_points:g} puan, komisyon {cfg.commission_per_lot:g}$/lot, spread bar verisinden.",
        "Özkaynak = gerçekleşmiş bakiye (yüzen kâr/zarar sayılmaz); swap yok; çıkış zamanı = çıkış barının kapanışı.",
        "Min 5 dk kuralı: elle/zaman kapanışı yasak; borsa SL/TP muaf, 5 dk içinde çıkanlar 'hızlı çıkış' olarak ayrıca sayılır.",
        "Kural parametreleri (DCC pull/flip süreleri, konum filtresi vb.) kullanıcı görselinde olmayan yerlerde VARSAYIMDIR.",
        DISCLAIMER,
    ]


def _num(x):
    return None if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)) else (float(x) if isinstance(x, (np.floating, np.integer)) else x)


def _naive_utc(ts):
    t = pd.Timestamp(ts)
    return t.tz_convert("UTC").tz_localize(None).to_pydatetime() if t.tzinfo else t.to_pydatetime()


# ======================= XLSX =======================
_HDR_FILL = PatternFill("solid", fgColor="1F3A5F")
_KEY_FILL = PatternFill("solid", fgColor="FFFF00")


def _put(ws, r, c, v, bold=False, color=None, fmt=None, fill=None, wrap=False, italic=False):
    cell = ws.cell(row=r, column=c, value=v)
    cell.font = Font(name="Arial", size=10, bold=bold, color=color, italic=italic)
    if fmt:
        cell.number_format = fmt
    if fill:
        cell.fill = fill
    if wrap:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    return cell


def _header(ws, r, labels):
    for j, lab in enumerate(labels, 1):
        c = _put(ws, r, j, lab, bold=True, color="FFFFFF", fill=_HDR_FILL, wrap=True)
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")


def _widths(ws, caps=None, default_cap=48):
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        m = max((len(str(c.value)) for c in col if c.value is not None and not str(c.value).startswith("=")), default=8)
        ws.column_dimensions[letter].width = min(max(10, m + 2), (caps or {}).get(letter, default_cap))


TRADE_COLS = ["Sıra", "Sembol", "Yön", "Giriş (UTC)", "Çıkış (UTC)", "Lot", "Giriş fiyatı", "SL", "TP", "Çıkış fiyatı", "Neden",
              "R", "Kâr/Zarar ($)", "Risk ($)", "Risk (%)", "Hızlı çıkış", "Süre (dk)", "Bakiye ($)", "Tepe ($)", "Düşüş (%)"]


def build_xlsx(data: ReportData, path) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        raise ValueError("dosya uzantısı .xlsx olmalı")
    res = data.backtest
    cfg = res.config if res else BtConfig()
    wb = Workbook()
    wsO, wsI = wb.active, wb.create_sheet("Islemler")
    wsO.title = "Ozet"
    wsC, wsA, wsE, wsV = (wb.create_sheet(n) for n in ("Karsilastirma", "Atlanan", "Egitim", "Varsayimlar"))

    # --- Varsayimlar (girdi hücreleri) ---
    _put(wsV, 1, 1, "Varsayımlar ve girdiler", bold=True)
    _put(wsV, 2, 1, "Mavi + sarı hücre = girdi. Bakiye/özet formülleri B3'ü kullanır; diğerleri bilgi amaçlıdır.", italic=True)
    _put(wsV, 3, 1, "Başlangıç bakiyesi ($)")
    _put(wsV, 3, 2, cfg.start_equity, color="0000FF", fmt="$#,##0", fill=_KEY_FILL)
    info = [("SL (x ATR)", cfg.sl_atr, "0.00"), ("Risk/Ödül (TP = x SL)", cfg.rr, "0.00"),
            ("Risk tavanı", cfg.risk.max_risk_pct / 100, "0.00%"), ("Hedef risk (min)", cfg.risk.target_min_pct / 100, "0.00%"),
            ("Hedef risk (maks)", cfg.risk.target_max_pct / 100, "0.00%"), ("Günlük kayıp limiti (VARSAYIM)", cfg.risk.max_daily_loss_pct / 100, "0.00%")]
    for i, (lab, v, f) in enumerate(info, 4):
        _put(wsV, i, 1, lab)
        _put(wsV, i, 2, v, color="0000FF", fmt=f)
    r0 = 4 + len(info) + 1
    _put(wsV, r0, 1, "Varsayımlar ve kurallar", bold=True)
    for i, a in enumerate(data.assumptions or default_assumptions(cfg), r0 + 1):
        _put(wsV, i, 1, "• " + a, wrap=True)
        wsV.merge_cells(start_row=i, start_column=1, end_row=i, end_column=6)
        wsV.row_dimensions[i].height = 30 if len(a) > 90 else 16
    wsV.column_dimensions["A"].width = 38
    wsV.column_dimensions["B"].width = 14

    # --- Islemler ---
    tr = pd.DataFrame() if res is None else res.trades
    n = len(tr)
    _header(wsI, 1, TRADE_COLS)
    if n:
        tr = tr.sort_values("exit_time").reset_index(drop=True)
        for k, t in tr.iterrows():
            r = k + 2
            vals = [k + 1, t["symbol"], "LONG" if t["side"] == 1 else "SHORT", _naive_utc(t["entry_time"]), _naive_utc(t["exit_time"]),
                    float(t["lots"]), float(t["entry"]), float(t["sl"]), float(t["tp"]), float(t["exit"]), t["reason"],
                    _num(t["r"]), float(t["pnl"]), float(t["risk_usd"]), float(t["risk_pct"]) / 100, "EVET" if t["fast"] else "",
                    float(t["hold_min"])]
            fm = [None, None, None, "yyyy-mm-dd hh:mm", "yyyy-mm-dd hh:mm", "0.00", "0.00000", "0.00000", "0.00000", "0.00000", None,
                  "0.00", "$#,##0.00;($#,##0.00);-", "$#,##0.00", "0.00%", None, "0"]
            for j, (v, f) in enumerate(zip(vals, fm), 1):
                _put(wsI, r, j, v, fmt=f, color="0000FF" if j >= 6 and j != 11 and j != 16 else None)
            prev = "Varsayimlar!$B$3" if k == 0 else f"R{r - 1}"
            _put(wsI, r, 18, f"={prev}+M{r}", fmt="$#,##0.00")
            _put(wsI, r, 19, f"=MAX(R{r},{'Varsayimlar!$B$3' if k == 0 else f'S{r - 1}'})", fmt="$#,##0.00")
            _put(wsI, r, 20, f"=IF(S{r}>0,(S{r}-R{r})/S{r},0)", fmt="0.00%")
    wsI.freeze_panes = "A2"
    _widths(wsI, default_cap=22)

    # --- Ozet (formüller) ---
    _put(wsO, 1, 1, data.title, bold=True)
    _put(wsO, 2, 1, f"Oluşturma: {data.generated}. " + (data.data_note or ""), italic=True, color="C00000" if data.data_note else None)
    _header(wsO, 4, ["Gösterge", "Değer", "Açıklama"])
    if n:
        rng = lambda col: f"Islemler!${col}$2:${col}${n + 1}"
        rows = [
            ("İşlem sayısı", f"=COUNT({rng('M')})", "0", "Kapanan işlem sayısı"),
            ("Kazanç oranı", f"=IF(B5=0,0,COUNTIF({rng('M')},\">0\")/B5)", "0.0%", "Kârlı işlem / toplam"),
            ("Toplam kâr/zarar ($)", f"=SUM({rng('M')})", "$#,##0.00;($#,##0.00);-", "Spread/kayma/komisyon dahil"),
            ("Başlangıç bakiyesi ($)", "=Varsayimlar!$B$3", "$#,##0", "Varsayimlar sayfasından"),
            ("Son bakiye ($)", "=B8+B7", "$#,##0.00", "Başlangıç + toplam"),
            ("Getiri", "=IF(B8=0,0,B7/B8)", "0.0%", "Toplam kâr / başlangıç"),
            ("Profit factor", f"=IF(SUMIF({rng('M')},\"<0\")=0,\"-\",SUMIF({rng('M')},\">0\")/-SUMIF({rng('M')},\"<0\"))", "0.00", "Brüt kâr / brüt zarar"),
            ("Ortalama R", f"=AVERAGE({rng('L')})", "0.00", "İşlem başına risk katı"),
            ("Beklenti ($/işlem)", f"=AVERAGE({rng('M')})", "$#,##0.00;($#,##0.00);-", ""),
            ("Maks. düşüş", f"=MAX({rng('T')})", "0.00%", "Kapanan işlem bakiyesi üzerinden"),
            ("En yüksek işlem riski", f"=MAX({rng('O')})", "0.00%", "Tavan %2"),
            ("Ortalama işlem riski", f"=AVERAGE({rng('O')})", "0.00%", "Hedef %0.75-1"),
            ("Hızlı çıkış (≤5 dk, borsa SL/TP)", f"=COUNTIF({rng('P')},\"EVET\")", "0", "5 dk kuralına takılan, önlenemeyen"),
            ("Elle/zaman kapanışı 5 dk altı", f"=COUNTIFS({rng('K')},\"ZAMAN\",{rng('Q')},\"<5\")", "0", "0 olmalı"),
            ("Ortalama süre (dk)", f"=AVERAGE({rng('Q')})", "0.0", ""),
        ]
        for i, (lab, f, nf, note) in enumerate(rows, 5):
            _put(wsO, i, 1, lab)
            _put(wsO, i, 2, f, fmt=nf)
            _put(wsO, i, 3, note, italic=True)
        ch = LineChart()
        ch.title = "Bakiye ($)"
        ch.roundedCorners = False
        ch.legend = None
        ch.height, ch.width = 8, 16
        ch.add_data(Reference(wsI, min_col=18, min_row=1, max_row=n + 1), titles_from_data=True)
        ch.set_categories(Reference(wsI, min_col=1, min_row=2, max_row=n + 1))
        ch.x_axis.delete = False
        ch.y_axis.delete = False
        ch.title.overlay = False
        wsO.add_chart(ch, "E4")
    else:
        _put(wsO, 5, 1, "İşlem yok.")
        if res is not None:
            _put(wsO, 6, 1, "Nedenler: " + ", ".join(f"{k}={v}" for k, v in res.skipped.items()), wrap=True)
    wsO.column_dimensions["A"].width = 34
    wsO.column_dimensions["B"].width = 16
    wsO.column_dimensions["C"].width = 36

    # --- Karsilastirma ---
    if data.compare is not None:
        t = data.compare.table
        _header(wsC, 1, ["Strateji", "Sinyal", "İşlem", "Getiri (%)", "Maks. düşüş (%)", "PF", "Kazanç oranı", "Ort. R",
                         "R %95 alt", "R %95 üst", "P(R>0)", "Hızlı çıkış (%)", "Hüküm"])
        keys = ["strateji", "sinyal", "n", "getiri_%", "maks_dusus_%", "pf", "kazanc_orani", "ort_R", "R_ci_alt", "R_ci_ust", "p_pozitif", "hizli_cikis_%", "hukum"]
        fm = [None, "0", "0", "0.0", "0.0", "0.00", "0.0%", "0.00", "0.00", "0.00", "0.00", "0.0", None]
        for i, (_, row) in enumerate(t.iterrows(), 2):
            for j, (k, f) in enumerate(zip(keys, fm), 1):
                _put(wsC, i, j, _num(row[k]), fmt=f, bold=(k == "hukum" and row[k].startswith("KENAR")))
        r = len(t) + 4
        _put(wsC, r, 1, "Değerler Python'da hesaplanmış sabit değerlerdir (bootstrap güven aralığı Excel formülüyle üretilemez).", italic=True)
        for name in t["strateji"]:
            inf = INFO.get(name, {})
            r += 2
            _put(wsC, r, 1, name, bold=True)
            for lab in ("giris", "artı", "eksi"):
                r += 1
                _put(wsC, r, 1, {"giris": "Giriş", "artı": "Artı", "eksi": "Eksi"}[lab] + ": " + inf.get(lab, "-"), wrap=True)
                wsC.merge_cells(start_row=r, start_column=1, end_row=r, end_column=10)
                wsC.row_dimensions[r].height = 30
    else:
        _put(wsC, 1, 1, "Karşılaştırma verisi yok.")
    _widths(wsC, {"A": 36}, 16)

    # --- Atlanan ---
    _header(wsA, 1, ["Sonuç / neden", "Adet"])
    for i, (k, v) in enumerate(sorted((res.skipped if res else {}).items(), key=lambda x: -x[1]), 2):
        _put(wsA, i, 1, k)
        _put(wsA, i, 2, int(v), fmt="0")
    wsA.column_dimensions["A"].width = 52

    # --- Egitim ---
    _put(wsE, 1, 1, "Eğitim raporu", bold=True)
    r = 2
    for line in (data.train_text or "Eğitim raporu verilmedi.").splitlines():
        _put(wsE, r, 1, line, wrap=True)
        wsE.merge_cells(start_row=r, start_column=1, end_row=r, end_column=8)
        wsE.row_dimensions[r].height = 30 if len(line) > 110 else 16
        r += 1
    if data.folds:
        r += 1
        _header(wsE, r, ["Dilim", "Eğitim satırı", "İşlem", "Ort. R", "AUC long", "AUC short", "Süre (sn)"])
        for f in data.folds:
            r += 1
            for j, (k, fmt) in enumerate((("fold", "0"), ("train_rows", "0"), ("n", "0"), ("mean_r", "0.00"), ("auc_long", "0.000"),
                                          ("auc_short", "0.000"), ("secs", "0.0")), 1):
                _put(wsE, r, j, _num(f.get(k)), fmt=fmt)
    wsE.column_dimensions["A"].width = 16

    wb.calculation.fullCalcOnLoad = True
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp_" + path.name)
    wb.save(tmp)
    os.replace(tmp, path)
    return path


# ======================= PDF =======================
_FONTS_DONE = False


def _fonts():
    global _FONTS_DONE
    if _FONTS_DONE:
        return
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(d / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(d / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu", boldItalic="DejaVu-Bold")
    _FONTS_DONE = True


def equity_png(res: BtResult, out_path) -> Path | None:
    tr = res.trades
    if tr.empty:
        return None
    t = tr.sort_values("exit_time")
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=120)
    try:
        x = np.arange(0, len(t) + 1)
        y = np.concatenate([[res.config.start_equity], res.config.start_equity + t["pnl"].cumsum().to_numpy()])
        ax.plot(x, y, color="#1f3a5f", linewidth=1.5)
        ax.axhline(res.config.start_equity, color="#6b7280", linestyle="--", linewidth=0.8)
        ax.fill_between(x, res.config.start_equity, y, where=y >= res.config.start_equity, color="#2e9e5b", alpha=0.15)
        ax.fill_between(x, res.config.start_equity, y, where=y < res.config.start_equity, color="#d64545", alpha=0.15)
        ax.set_xlabel("İşlem sırası (kapanışa göre)", fontsize=8)
        ax.set_ylabel("Bakiye ($)", fontsize=8)
        ax.set_title("Bakiye eğrisi", fontsize=10, loc="left")
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=8)
        fig.tight_layout()
        out = Path(out_path)
        fig.savefig(out, format="png")
    finally:
        plt.close(fig)
    return out


def build_pdf(data: ReportData, path) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise ValueError("dosya uzantısı .pdf olmalı")
    _fonts()
    st = {"h1": ParagraphStyle("h1", fontName="DejaVu-Bold", fontSize=16, leading=20, spaceAfter=6),
          "h2": ParagraphStyle("h2", fontName="DejaVu-Bold", fontSize=12, leading=15, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#1f3a5f")),
          "p": ParagraphStyle("p", fontName="DejaVu", fontSize=8.8, leading=11.5, spaceAfter=3),
          "small": ParagraphStyle("small", fontName="DejaVu", fontSize=7.8, leading=10, textColor=colors.HexColor("#374151")),
          "warn": ParagraphStyle("warn", fontName="DejaVu-Bold", fontSize=9, leading=12, textColor=colors.HexColor("#c00000"), spaceAfter=4)}
    P = lambda txt, s="p": Paragraph(escape(str(txt)), st[s])
    res = data.backtest
    cfg = res.config if res else BtConfig()
    story = [P(data.title, "h1"), P(f"Oluşturma: {data.generated}", "small")]
    if data.data_note:
        story.append(P(data.data_note, "warn"))

    def table(rows, widths, header=True, font=7.8):
        t = Table([[Paragraph(escape(str(c)), ParagraphStyle("c", fontName="DejaVu-Bold" if (header and i == 0) else "DejaVu", fontSize=font, leading=font + 2))
                    for c in r] for i, r in enumerate(rows)], colWidths=widths, repeatRows=1 if header else 0)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9ca3af")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb") if header else colors.white),
                               ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
        return t

    if res is not None:
        m = res.metrics
        story.append(P("Backtest sonucu", "h2"))
        if m["n"]:
            fmt = lambda k, f: f.format(m[k]) if k in m and m[k] == m[k] else "-"
            rows = [["Gösterge", "Değer", "Gösterge", "Değer"],
                    ["İşlem sayısı", f"{m['n']}", "Kazanç oranı", f"%{m['win_rate'] * 100:.0f}"],
                    ["Başlangıç → son bakiye", f"{cfg.start_equity:,.0f}$ → {m['final_equity']:,.0f}$", "Getiri", f"%{m['return_pct']:+.1f}"],
                    ["Maks. düşüş", f"%{m['max_dd_pct']:.1f}", "Profit factor", fmt("pf", "{:.2f}")],
                    ["Ortalama R", f"{m['avg_r']:+.2f}", "Beklenti ($/işlem)", f"{m['expectancy_usd']:+.1f}"],
                    ["İşlem riski (ort. / en yüksek)", f"%{m['risk_mean_pct']:.2f} / %{m['risk_max_pct']:.2f}", "Ardışık en çok kayıp", f"{m['max_loss_streak']}"],
                    ["Hızlı çıkış (≤5 dk, borsa SL/TP)", f"{m['fast_trades']} (%{m['fast_rate'] * 100:.1f})", "Elle/zaman <5 dk ihlali", f"{m['manual_minhold_violations']}"]]
            story.append(table(rows, [4.6 * cm, 4.1 * cm, 4.6 * cm, 3.7 * cm]))
            import tempfile
            png = equity_png(res, Path(tempfile.mkdtemp()) / "eq.png")
            if png:
                story += [Spacer(1, 6), Image(str(png), width=16 * cm, height=6.4 * cm)]
        else:
            story.append(P("İşlem açılmadı."))
        if res.skipped:
            story += [P("İşlem akışı: açılan ve atlanan sinyaller", "h2"),
                      table([["Sonuç / neden", "Adet"]] + [[k, v] for k, v in sorted(res.skipped.items(), key=lambda x: -x[1])], [13 * cm, 3 * cm])]

    if data.compare is not None:
        t = data.compare.table
        story.append(P("Strateji karşılaştırması", "h2"))
        rows = [["Strateji", "İşlem", "Getiri %", "Maks.düşüş %", "Ort. R", "R %95 aralık", "Hüküm"]]
        for _, r in t.iterrows():
            rows.append([r["strateji"], int(r["n"]), f"{r['getiri_%']:+.1f}", f"{r['maks_dusus_%']:.1f}", f"{r['ort_R']:+.2f}",
                         f"{r['R_ci_alt']:+.2f} .. {r['R_ci_ust']:+.2f}", r["hukum"]])
        story.append(table(rows, [4.2 * cm, 1.2 * cm, 1.6 * cm, 2.4 * cm, 1.4 * cm, 3.0 * cm, 2.8 * cm]))
        for name in t["strateji"]:
            inf = INFO.get(name, {})
            story.append(KeepTogether([P(name, "h2")] + [P(f"{lab}: {inf.get(k, '-')}") for lab, k in (("Giriş", "giris"), ("Artı", "artı"), ("Eksi", "eksi"))]))
        story.append(P("Hüküm: strateji, rastgele kontrolden ve sıfırdan istatistiksel olarak ayrışmıyorsa 'kanıt yok'. Kontrol de kârlıysa kâr piyasa rejiminden gelir.", "small"))

    if data.train_text:
        story.append(P("Eğitim raporu", "h2"))
        story += [P(line) for line in data.train_text.splitlines() if line.strip()]

    if data.trade_charts:
        story.append(P("İşlem grafikleri", "h2"))
        for p, summary in data.trade_charts:
            w, h = ImageReader(str(p)).getSize()
            story.append(KeepTogether([Image(str(p), width=16 * cm, height=16 * cm * h / w), P(summary, "small"), Spacer(1, 6)]))

    story.append(P("Varsayımlar ve uyarılar", "h2"))
    story += [P("• " + a) for a in (data.assumptions or default_assumptions(cfg))]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("DejaVu", 7)
        canvas.setFillColor(colors.HexColor("#6b7280"))
        canvas.drawString(1.8 * cm, 1.0 * cm, "Yatırım tavsiyesi değildir. Simülasyon sonuçları gerçek performans garantisi vermez.")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Sayfa {doc.page}")
        canvas.restoreState()

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp_" + path.name)
    SimpleDocTemplate(str(tmp), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                      title=data.title, author="XAU AI").build(story, onFirstPage=footer, onLaterPages=footer)
    os.replace(tmp, path)
    return path
