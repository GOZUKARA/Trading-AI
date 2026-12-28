import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from app.backtest import BtConfig, Stream, run_backtest
from app.charts import save_trade_report
from app.compare import compare_strategies
from app.report import DISCLAIMER, ReportData, build_pdf, build_xlsx, default_assumptions, equity_png
from app.risk import RiskLimits
from app.strategies import zone_signals
from tests.helpers_data import make_frames
from tests.test_backtest import gold_bars, stream

RECALC = Path("/mnt/skills/public/xlsx/scripts/recalc.py")


def sample_result():
    bars = gold_bars(n=260, mods={12: dict(high=103.2, close=103.0), 52: dict(low=98.0, close=98.2),
                                  92: dict(high=103.2, close=103.0), 132: dict(low=98.0, close=98.2), 172: dict(high=103.2, close=103.0),
                                  194: dict(high=103.5, close=103.0)})
    res = run_backtest([stream(bars, [10, 50, 90, 130, 170, 192])], BtConfig(window_et=None))
    return res, bars


def recalc(path):
    r = subprocess.run([sys.executable, str(RECALC), str(path), "90"], capture_output=True, text=True, timeout=150,
                       cwd=str(RECALC.parent.parent))
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"error": r.stdout + r.stderr}


class TestXlsx(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res, cls.bars = sample_result()
        cls.d = Path(tempfile.mkdtemp())
        cls.path = build_xlsx(ReportData(backtest=cls.res, data_note="SENTETİK TEST VERİSİ", train_text="Satır 1\nSatır 2",
                                         folds=[{"fold": 0, "train_rows": 100, "n": 5, "mean_r": 0.1, "auc_long": 0.55, "auc_short": float("nan"), "secs": 1.2}]),
                              cls.d / "r.xlsx")

    def test_structure_fonts_formulas(self):
        wb = load_workbook(self.path)
        self.assertEqual(wb.sheetnames, ["Ozet", "Islemler", "Karsilastirma", "Atlanan", "Egitim", "Varsayimlar"])
        self.assertEqual(wb["Islemler"].max_row, 1 + self.res.metrics["n"])
        o = wb["Ozet"]
        for r in range(5, 20):
            self.assertTrue(str(o.cell(r, 2).value).startswith("="), f"B{r} formül olmalı")        # sabit sonuç yok
        for ws in wb:
            for row in ws.iter_rows():
                for c in row:
                    if c.value is not None:
                        self.assertEqual(c.font.name, "Arial")
        v = wb["Varsayimlar"]["B3"]
        self.assertEqual((v.font.color.rgb, v.fill.fgColor.rgb), ("000000FF", "00FFFF00"))             # girdi: mavi + sarı
        self.assertEqual(len(wb["Ozet"]._charts), 1)
        self.assertTrue(wb.calculation.fullCalcOnLoad)

    def test_dates_naive_and_sorted(self):
        ws = load_workbook(self.path)["Islemler"]
        ex = [ws.cell(r, 5).value for r in range(2, ws.max_row + 1)]
        self.assertTrue(all(isinstance(x, pd.Timestamp.__mro__[1]) or hasattr(x, "year") for x in ex))
        self.assertTrue(all(x.tzinfo is None for x in ex))
        self.assertEqual(ex, sorted(ex))

    @unittest.skipUnless(RECALC.exists() and shutil.which("soffice"), "LibreOffice yok")
    def test_recalc_matches_python_metrics(self):
        p = self.d / "calc.xlsx"
        shutil.copy(self.path, p)
        out = recalc(p)
        self.assertEqual(out.get("status"), "success", out)
        self.assertEqual(out.get("total_errors"), 0, out)
        o = load_workbook(p, data_only=True)["Ozet"]
        m = self.res.metrics
        got = {o.cell(r, 1).value: o.cell(r, 2).value for r in range(5, 20)}
        self.assertEqual(got["İşlem sayısı"], m["n"])
        self.assertAlmostEqual(got["Kazanç oranı"], m["win_rate"], places=6)
        self.assertAlmostEqual(got["Son bakiye ($)"], m["final_equity"], places=4)
        self.assertAlmostEqual(got["Getiri"] * 100, m["return_pct"], places=4)
        self.assertAlmostEqual(got["Profit factor"], m["pf"], places=6)
        self.assertAlmostEqual(got["Ortalama R"], m["avg_r"], places=6)
        self.assertAlmostEqual(got["Maks. düşüş"] * 100, m["max_dd_pct"], places=4)
        self.assertAlmostEqual(got["En yüksek işlem riski"] * 100, m["risk_max_pct"], places=6)
        self.assertEqual(got["Hızlı çıkış (≤5 dk, borsa SL/TP)"], m["fast_trades"])
        self.assertEqual(got["Elle/zaman kapanışı 5 dk altı"], m["manual_minhold_violations"])

    @unittest.skipUnless(RECALC.exists() and shutil.which("soffice"), "LibreOffice yok")
    def test_start_equity_input_drives_formulas(self):
        p = self.d / "edit.xlsx"
        wb = load_workbook(self.path)
        wb["Varsayimlar"]["B3"] = 10000
        wb.save(p)
        self.assertEqual(recalc(p).get("total_errors"), 0)
        o = load_workbook(p, data_only=True)["Ozet"]
        self.assertAlmostEqual(o["B9"].value, 10000 + self.res.trades["pnl"].sum(), places=4)

    def test_zero_trades_and_bad_ext(self):
        empty = run_backtest([stream(gold_bars(), [])], BtConfig(window_et=None))
        p = build_xlsx(ReportData(backtest=empty), self.d / "e.xlsx")
        wb = load_workbook(p)
        self.assertEqual(wb["Ozet"]["A5"].value, "İşlem yok.")
        build_xlsx(ReportData(), self.d / "none.xlsx")                       # backtest hiç yok
        with self.assertRaises(ValueError):
            build_xlsx(ReportData(), self.d / "x.csv")

    def test_compare_sheet(self):
        fr = make_frames(9000, seed=9, mu=0.0)
        from app.features import build_features
        from app.symbols import get_spec
        spec = get_spec("EURUSD")
        df = build_features(fr, spec)
        cr = compare_strategies(df, fr["5m"], spec, {"Bölge + fitil (OB/FVG/IFVG/M&W)": zone_signals(df)}, BtConfig(window_et=None), start_row=int(len(df) * .4))
        p = build_xlsx(ReportData(compare=cr), self.d / "c.xlsx")
        ws = load_workbook(p)["Karsilastirma"]
        self.assertEqual(ws.cell(1, 1).value, "Strateji")
        names = {ws.cell(r, 1).value for r in range(2, 2 + len(cr.table))}
        self.assertIn("Rastgele (kontrol)", names)
        self.assertTrue(any("Giriş:" in str(c.value) for row in ws.iter_rows() for c in row if c.value))


class TestPdf(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res, cls.bars = sample_result()
        cls.d = Path(tempfile.mkdtemp())
        charts = save_trade_report(cls.res.trades, cls.bars, cls.d / "ch", max_charts=3)
        cls.data = ReportData(backtest=cls.res, data_note="SENTETİK TEST VERİSİ", trade_charts=charts,
                              train_text="Veri: 100 satır. Süre (sn): toplam=1.0\nGerçek kenar var mı: HAYIR (model işlem açmamalı).")
        cls.path = build_pdf(cls.data, cls.d / "r.pdf")

    def test_valid_pdf_with_turkish_and_images(self):
        from pypdf import PdfReader
        rd = PdfReader(str(self.path))
        self.assertGreaterEqual(len(rd.pages), 2)
        text = "\n".join(p.extract_text() for p in rd.pages)
        for w in ("Backtest sonucu", "Maks. düşüş", "Gerçek kenar var mı", "İşlem grafikleri", "SENTETİK", "Varsayımlar", "ş", "ğ"):
            self.assertIn(w, text)
        self.assertIn("garantisi değildir", text)
        n_img = sum(len(p.images) for p in rd.pages)
        self.assertGreaterEqual(n_img, 1 + 3)                                   # bakiye eğrisi + 3 işlem grafiği
        fonts = {f for p in rd.pages for f in (p.get("/Resources", {}).get("/Font", {}) or {})}
        self.assertTrue(fonts)
        self.assertIn("DejaVu", self.path.read_bytes().decode("latin-1"))

    def test_xml_special_chars_are_literal(self):
        d = ReportData(title="A & B <i>x</i>", train_text="1 < 2 & 3 > 2 <b>kalın değil</b>", assumptions=["a<b & c"])
        p = build_pdf(d, self.d / "x.pdf")
        from pypdf import PdfReader
        t = "\n".join(pg.extract_text() for pg in PdfReader(str(p)).pages)
        self.assertIn("A & B <i>x</i>", t)
        self.assertIn("<b>kalın değil</b>", t)

    def test_minimal_and_bad_ext(self):
        p = build_pdf(ReportData(), self.d / "min.pdf")
        self.assertEqual(p.read_bytes()[:5], b"%PDF-")
        with self.assertRaises(ValueError):
            build_pdf(ReportData(), self.d / "x.txt")

    def test_equity_png(self):
        p = equity_png(self.res, self.d / "eq.png")
        self.assertEqual(p.read_bytes()[:4], b"\x89PNG")
        empty = run_backtest([stream(gold_bars(), [])], BtConfig(window_et=None))
        self.assertIsNone(equity_png(empty, self.d / "eq2.png"))


class TestAssumptions(unittest.TestCase):
    def test_content(self):
        a = " ".join(default_assumptions(BtConfig()))
        for w in ("5,000", "1:100", "ATR", "VARSAYIM", "haber filtresi KAPALI", "08:00-17:00", "5 dk", "garantisi değildir"):
            self.assertIn(w, a)
        cfg = BtConfig(window_et=None, risk=RiskLimits(max_daily_loss_pct=2.0))
        a2 = " ".join(default_assumptions(cfg))
        self.assertIn("7/24", a2)
        self.assertIn("%2", a2)
        self.assertIn(DISCLAIMER, default_assumptions(cfg))


if __name__ == "__main__":
    unittest.main()
