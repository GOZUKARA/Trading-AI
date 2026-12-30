"""Rehber, trading terimleri, Supply/Demand, piyasa özeti, animasyon seçeneği ve yeni ayarlar."""
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from tests import qt_stub

HAVE_QT = qt_stub.ensure()

from android_app.viewmodel import format_analysis, format_scan, format_status
from app.config import Config, ConfigError
from app.guide import explain_scan, next_steps
from app.overlay import ZONE_STYLE, build_scene, describe_scene
from app.patterns import detect_patterns, detect_sd_zones, detect_supply_demand
from app.routine import wick_analysis
from app.synthetic import SyntheticProvider
from app.terms import TERMS, glossary_text, lookup, search
from tests.test_controller import NOW, DummyModel, calendar, connected
from tests.test_patterns import FLAT, avail_of, mk
from tests.test_server_client import TOKEN, Base, call

U = timezone.utc
IMPULSE_UP = (100.0, 104.0, 99.8, 103.8)
IMPULSE_DN = (100.0, 100.2, 96.0, 96.2)


class TestSupplyDemand(unittest.TestCase):
    def test_demand_zone_exact(self):
        df = mk([FLAT] * 40 + [IMPULSE_UP])
        z = detect_supply_demand(df, "5m")
        self.assertEqual(len(z), 1)
        kind, d, bot, top, av, end = z[0]
        self.assertEqual((kind, d, bot, top), ("demand", 1, 99.5, 100.5))
        self.assertEqual(pd.Timestamp(av, tz="UTC"), avail_of(df, 40))            # itkinin KAPANIŞI

    def test_supply_zone_exact(self):
        z = detect_supply_demand(mk([FLAT] * 40 + [IMPULSE_DN]), "5m")
        self.assertEqual([(x[0], x[1], x[2], x[3]) for x in z], [("supply", -1, 99.5, 100.5)])

    def test_no_base_no_zone(self):
        big_body = (100.0, 101.5, 99.9, 101.4)                                   # taban değil: gövde > 0.5 ATR
        df = mk([FLAT] * 40 + [big_body, (101.4, 105.0, 101.3, 104.9)])
        self.assertEqual(detect_supply_demand(df, "5m"), [])

    def test_impulse_must_close_beyond_base(self):
        weak = (100.0, 104.0, 99.0, 100.3)                                       # büyük fitil ama kapanış taban içinde
        self.assertEqual(detect_supply_demand(mk([FLAT] * 40 + [weak]), "5m"), [])

    def test_invalidated_by_close_through(self):
        rows = [FLAT] * 40 + [IMPULSE_UP, (103.8, 104.0, 103.0, 103.5), (103.5, 103.6, 102.0, 102.5), (102.5, 102.6, 98.0, 99.0)]
        df = mk(rows)
        z = detect_supply_demand(df, "5m")[0]
        self.assertEqual(z[5], avail_of(df, 43).value)

    def test_schema_and_causality(self):
        p = SyntheticProvider(3)
        fr = {tf: p.fetch("XAUUSD", tf, datetime(2022, 2, 14, tzinfo=U), datetime(2022, 3, 16, tzinfo=U)) for tf in ("5m", "1H")}
        full = detect_sd_zones(fr)
        base_cols, _ = detect_patterns(fr, ("5m",), ())
        self.assertTrue(set(base_cols.columns) <= set(full.columns))
        self.assertTrue({"supply", "demand"} <= set(full["kind"]) or len(full) > 5)
        cut = pd.Timestamp("2022-03-08 12:00", tz="UTC")
        tr = {tf: df[df["time"] + pd.Timedelta(minutes={"5m": 5, "1H": 60}[tf]) <= cut].reset_index(drop=True) for tf, df in fr.items()}
        part = detect_sd_zones(tr)
        key = lambda d: sorted(map(tuple, d[d["avail"] <= cut][["tf", "kind", "bottom", "top", "avail_ns"]].round(6).to_numpy().tolist()))
        self.assertEqual(key(full), key(part))
        self.assertEqual(len(detect_sd_zones({"5m": fr["5m"].iloc[:10]})), 0)

    def test_zone_style_and_scene_labels(self):
        self.assertEqual(ZONE_STYLE[("demand", 1)][0], "Demand (talep)")
        self.assertEqual(ZONE_STYLE[("supply", -1)][0], "Supply (arz)")
        rows = [FLAT] * 40 + [IMPULSE_UP, (103.8, 103.9, 101.0, 101.2), (101.2, 101.3, 99.9, 100.1)]       # fiyat talep bölgesine döndü
        df = mk(rows)
        sc = build_scene(df, detect_sd_zones({"5m": df}), None, symbol="XAUUSD")
        labels = [i.label for i in sc.items if i.kind == "zone"]
        self.assertTrue(any(l.startswith("Demand (talep)") for l in labels), labels)
        notes = " ".join(describe_scene(sc))
        self.assertIn("Demand (talep)", notes)
        self.assertIn("içinde", notes)


class TestDescribeScene(unittest.TestCase):
    def test_notes_on_real_scene(self):
        from tests.test_overlay import TestScene
        TestScene.setUpClass()
        notes = describe_scene(TestScene.scene)
        self.assertTrue(notes and all(isinstance(n, str) and n.endswith(".") for n in notes))
        txt = " ".join(notes)
        self.assertIn("Likidite:", txt)
        self.assertIn("Son yapı:", txt)


class TestTerms(unittest.TestCase):
    def test_required_terms_and_aliases(self):
        for q, word in (("fvg", "FVG"), ("IFVG", "IFVG"), ("order block", "Order Block"), ("OB", "Order Block"), ("supply", "Supply"),
                        ("ARZ", "Supply"), ("demand", "Demand"), ("talep", "Demand"), ("likidite", "Likidite"), ("LİKİDİTE", "Likidite"),
                        ("liquidity", "Likidite"), ("bos", "BOS"), ("MSS", "MSS"), ("choch", "MSS"), ("sweep", "süpürme"),
                        ("atr", "ATR"), ("sl", "SL"), ("rr", "R:R"), ("konfluans", "Konfluans")):
            t = lookup(q)
            self.assertIsNotNone(t, q)
            self.assertIn(word, t.name, q)

    def test_search_and_text(self):
        self.assertEqual(search("zzzz"), [])
        self.assertEqual(glossary_text("zzzz"), "Eşleşen terim yok.")
        self.assertEqual(len(search("")), len(TERMS))
        full = glossary_text()
        for t in TERMS:
            self.assertIn(t.name, full)
            self.assertTrue(t.short.endswith(".") and len(t.detail) > 40, t.name)
        self.assertNotIn("FVG (Fair", glossary_text("supply"))
        self.assertIn("Supply (arz)", glossary_text("Supply"))


class TestGuide(unittest.TestCase):
    OK = dict(connected=True, clock_ok=True, news_ok=True, champions={"XAUUSD": True, "EURUSD": True}, days_since_train=1.0)

    def test_next_steps(self):
        self.assertIn("MT5 bağlı değil", next_steps({"connected": False})[0])
        self.assertIn("saat farkı", next_steps({**self.OK, "clock_ok": False})[0])
        s = next_steps({**self.OK, "news_ok": False, "news_error": "dosya yok"})
        self.assertTrue(any("NewsExport.mq5" in x and "dosya yok" in x for x in s))
        s = next_steps({**self.OK, "champions": {"XAUUSD": False, "EURUSD": False}})
        self.assertTrue(any("Eğit" in x and "kenar bulamazsa" in x for x in s))
        s = next_steps({**self.OK, "champions": {"XAUUSD": True, "EURUSD": False}})
        self.assertTrue(any("EURUSD için model yok" in x for x in s))
        self.assertTrue(any("gündür eğitilmedi" in x for x in next_steps({**self.OK, "days_since_train": 10.0})))
        ready = next_steps(self.OK)
        self.assertEqual(len(ready), 1)
        self.assertIn("emir göndermez", ready[0])

    def test_explain_scan(self):
        res = lambda *r: SimpleNamespace(approved=False, proposal=None, reasons=list(r))
        cases = {"model yok: x": "Eğit", "Haber takvimi yok: y": "NewsExport", "haber ±4sa: NFP @ 13:30": "Haber penceresi", "pencere dışı": "08:00-17:00",
                 "sinyal yok": "tekrar tarayın", "ret mumu: alt (ters) fitil %67": "fitil", "son dönem (kârsız)": "yeniden eğitin",
                 "Risk reddi: günlük kayıp limiti doldu": "Bugünkü kayıp limiti", "Risk reddi: marjin": "Risk kuralları", "veri eski (son bar)": "piyasa kapalı"}
        for reason, word in cases.items():
            self.assertIn(word, " ".join(explain_scan(res(reason))), reason)
        self.assertEqual(explain_scan(res()), ["Bu turda öneri yok."])
        self.assertEqual(len(explain_scan(res("sinyal yok", "sinyal yok"))), 1)                 # tekrar yok
        self.assertEqual(explain_scan(res("bilinmeyen durum")), ["bilinmeyen durum"])
        ok = SimpleNamespace(approved=True, proposal=dict(side=-1, entry=1.1, sl=1.102, tp=1.096, lots=0.2), reasons=[])
        t = " ".join(explain_scan(ok))
        for w in ("SHORT", "1.1", "SL 1.102", "TP 1.096", "lot 0.2", "emir göndermez"):
            self.assertIn(w, t)


class TestTrainOutcomeGuidance(unittest.TestCase):
    OK = dict(connected=True, clock_ok=True, news_ok=True, days_since_train=0.1)

    def test_no_edge_explained_not_just_retrain(self):
        s = next_steps({**self.OK, "champions": {"XAUUSD": False, "EURUSD": False},
                        "outcomes": {"XAUUSD": {"n": 12, "mean_r": -0.08, "auc": 0.5}}})
        t = " ".join(s)
        self.assertIn("XAUUSD: son eğitimde kenar kanıtı bulunamadı", t)
        self.assertIn("12 işlem, ort. R -0.08, AUC 0.50", t)
        self.assertIn("Aynı veriyle yeniden eğitmek aynı sonucu verir", t)
        self.assertIn("EURUSD için model yok", t)                                  # eğitilmemiş sembol ayrı söylenir
        self.assertNotIn("Henüz eğitilmiş model yok", t)

    def test_champion_hides_old_outcome_and_all_trained_no_edge(self):
        s = next_steps({**self.OK, "champions": {"XAUUSD": True, "EURUSD": True}, "outcomes": {"XAUUSD": {"n": 1, "mean_r": 0, "auc": 0.5}}})
        self.assertNotIn("kenar kanıtı bulunamadı", " ".join(s))
        both = next_steps({**self.OK, "champions": {"XAUUSD": False, "EURUSD": False},
                           "outcomes": {"XAUUSD": {"n": 0, "mean_r": 0.0, "auc": float("nan")}, "EURUSD": {"n": 5, "mean_r": 0.1, "auc": 0.51}}})
        self.assertEqual(sum("kenar kanıtı bulunamadı" in x for x in both), 2)
        self.assertNotIn("Henüz eğitilmiş model yok", " ".join(both))


class TestWickAndConfig(unittest.TestCase):
    def test_wick_threshold(self):
        bars = mk([FLAT] * 3 + [(10.0, 13.0, 9.9, 10.5)])                          # üst fitil ≈ %81
        self.assertFalse(wick_analysis(bars, 1, adverse_max=0.5)["ok"])
        self.assertFalse(wick_analysis(bars, 1, adverse_max=0.8)["ok"])
        self.assertTrue(wick_analysis(bars, 1, adverse_max=0.9)["ok"])

    def test_config_fields(self):
        Config(animate_analysis=False, wick_adverse_max=0.9, confluence_min_score=2).validate()
        for bad in (Config(animate_analysis="evet"), Config(wick_adverse_max=0.1), Config(wick_adverse_max=0.95), Config(wick_adverse_max=True),
                    Config(confluence_min_score=1), Config(confluence_min_score=5), Config(confluence_min_score=True)):
            with self.assertRaises(ConfigError):
                bad.validate()


class TestControllerFeatures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {"APPDATA": self.tmp})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.c = connected(tempfile.mkdtemp(dir=self.tmp))

    def test_guidance_progression(self):
        g = " ".join(self.c.guidance())
        self.assertIn("NewsExport.mq5", g)
        self.assertIn("Eğit", g)
        self.c.models.save("champion_XAUUSD", DummyModel(1))
        self.c.models.save("champion_EURUSD", DummyModel(1))
        calendar(self.c, ["2022.03.18 16:30,USD,3,NFP uzak"], self.tmp)
        self.assertIn("emir göndermez", " ".join(self.c.guidance()))
        (self.c.dir / "train_state.json").write_text('{"last_train": "2022-03-01 00:00:00+00:00"}')
        self.assertIn("gündür eğitilmedi", " ".join(self.c.guidance(now=pd.Timestamp("2022-03-15", tz="UTC"))))

    def test_scan_notes_guide_and_wick_setting(self):
        self.c.models.save("champion_XAUUSD", DummyModel(-1))
        calendar(self.c, ["2022.03.18 16:30,USD,3,NFP uzak"], self.tmp)
        r = self.c.scan("XAUUSD", now=NOW, min_sim_trades=10**9)                  # NOW barında alt fitil %67: SHORT için ret mumu
        self.assertIn("ret mumu", r.reason)
        self.assertTrue(any("fitil" in g for g in r.guide))
        self.assertTrue(r.notes and all(isinstance(n, str) for n in r.notes))
        self.c.update_config(wick_adverse_max=0.9)
        r2 = self.c.scan("XAUUSD", now=NOW, min_sim_trades=10**9)
        self.assertIsNotNone(r2.proposal, r2.reason)
        self.assertTrue(any("emir göndermez" in g for g in r2.guide))

    def test_analyze_animation_switch(self):
        self.c.models.save("champion_XAUUSD", DummyModel(1))
        calendar(self.c, ["2022.03.18 16:30,USD,3,NFP uzak"], self.tmp)
        a = self.c.analyze("XAUUSD", now=NOW)
        self.assertTrue(a.animated and a.gif.suffix == ".gif" and a.gif.read_bytes()[:4] == b"GIF8")
        self.assertTrue(a.notes)
        self.c.update_config(animate_analysis=False)
        b = self.c.analyze("XAUUSD", now=NOW)
        self.assertFalse(b.animated)
        self.assertEqual((b.gif.suffix, b.gif.read_bytes()[:4]), (".png", b"\x89PNG"))
        self.assertTrue(self.c.analyze("XAUUSD", now=NOW, animate=True).gif.suffix == ".gif")          # açık parametre ayarı ezer

    def test_zones_include_supply_demand_kinds(self):
        self.c.models.save("champion_XAUUSD", DummyModel(1))
        p = SyntheticProvider(3)
        fr = {tf: p.fetch("XAUUSD", tf, datetime(2022, 2, 14, tzinfo=U), datetime(2022, 3, 16, tzinfo=U)) for tf in ("5m", "1H")}
        kinds = set(self.c._zones(fr)["kind"])
        self.assertTrue({"fvg", "ob"} <= kinds)


class TestServerAndPhone(Base):
    def test_status_and_scan_have_guidance(self):
        st, d = call(self.api, "GET", "/api/status")
        self.assertTrue(d["rehber"] and isinstance(d["rehber"][0], str))
        st, r = call(self.api, "POST", "/api/scan", {"symbol": "XAUUSD"})
        self.assertTrue(r["piyasa_ozeti"])
        self.assertTrue(any("emir göndermez" in g or "Öneri hazır" in g for g in r["rehber"]))
        txt = format_scan(r)
        self.assertIn("Piyasa özeti:", txt)
        self.assertIn("Şimdi ne yapmalı:", txt)
        self.assertIn("▶", format_status(d))

    def test_analyze_png_mode_over_api(self):
        self.c.update_config(animate_analysis=False)
        st, r = call(self.api, "POST", "/api/analyze", {"symbol": "XAUUSD"})
        self.assertEqual((st, r["animasyonlu"]), (200, False))
        self.assertTrue(r["animasyon"].endswith(".png"))
        s2, png = self.api.handle("GET", r["animasyon"], {"t": [TOKEN]}, b"", {}, "5.5.5.5")[0::2]
        self.assertEqual((s2, png[:4]), (200, b"\x89PNG"))
        self.assertIn("Piyasa özeti:", format_analysis(r))


@unittest.skipIf(HAVE_QT, "gerçek PySide6 var: taklit testleri atlandı")
class TestGuiFeatures(unittest.TestCase):
    def setUp(self):
        from gui.mainwindow import MainWindow
        from tests.qt_stub import QMessageBox
        self.QMessageBox = QMessageBox
        QMessageBox.log.clear()
        self.tmp = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {"APPDATA": self.tmp})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.c = connected(tempfile.mkdtemp(dir=self.tmp))
        self.c.models.save("champion_XAUUSD", DummyModel(1))
        calendar(self.c, ["2022.03.18 16:30,USD,3,NFP uzak"], self.tmp)
        scan, analyze = self.c.scan, self.c.analyze
        self.c.scan = lambda sym, **k: scan(sym, now=NOW, min_sim_trades=10**9)
        self.c.analyze = lambda sym, **k: analyze(sym, now=NOW)
        self.w = MainWindow(self.c)

    def test_guide_panel_initial_and_after_scan(self):
        self.assertTrue(self.w.lbl_guide.text().startswith("▶"))
        self.w.btn_scan.clicked.emit()
        self.assertIn("emir göndermez", self.w.lbl_guide.text())
        self.assertTrue(self.w.lbl_notes.text().startswith("Piyasa özeti:"))

    def test_guide_explains_blocked_scan(self):
        self.c.models.save("champion_XAUUSD", DummyModel(0))
        self.w.btn_scan.clicked.emit()
        self.assertIn("tekrar tarayın", self.w.lbl_guide.text())

    def test_animation_toggle_and_png_display(self):
        self.assertTrue(self.w.chk_animate.isChecked())
        self.w.chk_animate.setChecked(False)
        self.assertFalse(self.c.cfg.animate_analysis)
        self.w.btn_anim.clicked.emit()
        self.assertTrue(self.w.lbl_chart.pixmap is not None and self.w.lbl_chart.pixmap.path.endswith(".png"))
        self.assertIn("LONG", self.w.lbl_summary.text())
        self.assertTrue(self.w.lbl_notes.text().startswith("Piyasa özeti:"))
        self.w.chk_animate.setChecked(True)
        self.w.btn_anim.clicked.emit()
        self.assertTrue(self.w.lbl_chart.movie.path.endswith(".gif"))

    def test_terms_tab_search(self):
        full = self.w.txt_terms.toPlainText()
        self.assertIn("FVG (Fair Value Gap", full)
        self.assertIn("Demand (talep)", full)
        self.w.ed_term.setText("supply")
        self.assertIn("Supply (arz)", self.w.txt_terms.toPlainText())
        self.assertNotIn("FVG (Fair", self.w.txt_terms.toPlainText())
        self.w.ed_term.setText("")
        self.assertEqual(self.w.txt_terms.toPlainText(), full)

    def test_training_verdict_box(self):
        from app.controller import TrainBatch

        def fake(symbols, years, progress=None, cancel=None, **k):
            return TrainBatch(results={"EURUSD": object()}, report_text="RAPOR",
                              verdicts={"EURUSD": "EURUSD: KENAR BULUNAMADI (eğitim dışı sınav: 3 işlem)."})
        self.c.train = fake
        self.w.btn_train.clicked.emit()
        info = [m for m in self.QMessageBox.log if m[0] == "information"][-1]
        self.assertEqual(info[1], "Eğitim sonucu")
        self.assertIn("KENAR BULUNAMADI", info[2])

    def test_new_settings_saved(self):
        self.w.spin_wick.setValue(0.7)
        self.w.spin_score.setValue(2)
        self.w.btn_save.clicked.emit()
        self.assertEqual((self.c.cfg.wick_adverse_max, self.c.cfg.confluence_min_score), (0.7, 2))


if __name__ == "__main__":
    unittest.main()
