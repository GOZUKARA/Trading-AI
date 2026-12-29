"""GUI bağlantı testleri PySide6 TAKLİDİYLE (tests/qt_stub.py). Gerçek Qt çizimini/kaymasını DOĞRULAMAZ; yalnızca
'butona basınca doğru denetleyici çağrısı, doğru metin, hata kutusu' mantığını sınar. Gerçek Qt varsa atlanır."""
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

from tests import qt_stub

HAVE_QT = qt_stub.ensure()

from app.controller import ControllerError, TrainBatch
from app.train import TrainingCancelled
from tests.test_controller import NOW, DummyModel, FakeBroker, calendar, connected, make_ctrl

if not HAVE_QT:
    import gui.mainwindow as mw
    from gui.login import LoginDialog
    from gui.mainwindow import MainWindow
    from gui.workers import Worker
    from tests.qt_stub import QDesktopServices, QFileDialog, QLabel, QMessageBox

SKIP = unittest.skipIf(HAVE_QT, "gerçek PySide6 var: taklit testleri atlandı")


@SKIP
class TestStub(unittest.TestCase):
    def test_strict(self):
        with self.assertRaises(AttributeError):
            QLabel().setTextt("x")


@SKIP
class TestLogin(unittest.TestCase):
    def test_connect_flow_and_confirm_clock(self):
        c = make_ctrl()
        d = LoginDialog(c)
        d.chk_active.setChecked(False)
        d.ed_server.setText("Srv")
        d.ed_login.setText("123")
        d.ed_pass.setText("pw")
        d.chk_remember.setChecked(True)
        self.assertFalse(d.btn_ok.isEnabled())
        d.btn_connect.clicked.emit()
        self.assertEqual(c.brokers[0].args["login"], 123)
        self.assertEqual(c.brokers[0].args["server"], "Srv")
        self.assertIn("Bağlandı", d.lbl_status.text())
        self.assertIn("DEMO", d.lbl_status.text())
        self.assertTrue(d.btn_connect.isEnabled() and d.btn_ok.isEnabled())
        self.assertFalse(d.chk_live.isVisible())
        d.spin_offset.setValue(3.0)
        d.btn_ok.clicked.emit()
        self.assertEqual(d.exec(), 1)
        self.assertEqual(c.cfg.broker_utc_offset_hours, 3.0)

    def test_failure_message(self):
        c = make_ctrl(fail=True)
        d = LoginDialog(c)
        d.chk_active.setChecked(False)
        d.btn_connect.clicked.emit()
        self.assertIn("MT5 bağlantısı kurulamadı", d.lbl_status.text())
        self.assertTrue(d.btn_connect.isEnabled())
        self.assertFalse(d.btn_ok.isEnabled())

    def test_live_requires_explicit_acknowledgement(self):
        d = LoginDialog(make_ctrl(demo=False))
        d.btn_connect.clicked.emit()
        self.assertIn("CANLI HESAP", d.lbl_status.text())
        self.assertTrue(d.chk_live.isVisible())
        self.assertFalse(d.btn_ok.isEnabled())
        d.chk_live.setChecked(True)
        self.assertTrue(d.btn_ok.isEnabled())

    def test_active_terminal_toggle_and_saved_password(self):
        tmp = tempfile.mkdtemp()
        c = make_ctrl(tmp)
        c.connect(server="S", login=5, password="SAKLI", use_active=False, remember=True)
        d = LoginDialog(c)
        self.assertEqual(d.ed_pass.text(), "SAKLI")
        self.assertTrue(d.chk_remember.isChecked())
        d.chk_active.setChecked(True)
        self.assertFalse(d.ed_server.isEnabled() or d.ed_pass.isEnabled())
        d.chk_active.setChecked(False)
        self.assertTrue(d.ed_server.isEnabled())


@SKIP
class TestMain(unittest.TestCase):
    def setUp(self):
        QMessageBox.log.clear()
        QDesktopServices.opened.clear()
        QMessageBox.question_answer = QMessageBox.StandardButton.No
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

    def boxes(self, kind):
        return [m for m in QMessageBox.log if m[0] == kind]

    def test_structure(self):
        self.assertEqual([t for _, t in self.w.tabs.tabs], ["Canlı", "Eğitim", "Telefon", "Terimler", "Ayarlar", "Hakkında"])
        self.assertIn("şampiyon model var", self.w.lbl_status.text())
        self.assertIn("DEMO", self.w.statusBar().msg)

    def test_scan_click_fills_six_tasks(self):
        self.w.btn_scan.clicked.emit()
        statuses = [self.w.tbl.item(i, 1).text() for i in range(6)]
        self.assertEqual(statuses, ["✔ tamam", "✔ tamam", "✔ tamam", "✔ tamam", "ℹ bilgi", "✔ tamam"])
        self.assertIn("ÖNERİSİ", self.w.lbl_summary.text())
        self.assertIsNotNone(self.w.lbl_chart.pixmap)
        self.assertTrue(self.w.btn_scan.isEnabled())

    def test_scan_error_shows_message_box(self):
        def boom(sym, **k): raise ControllerError("Önce MT5'e bağlanın")
        self.c.scan = boom
        self.w.btn_scan.clicked.emit()
        self.assertEqual(self.boxes("critical")[-1], ("critical", "Hata", "Önce MT5'e bağlanın"))
        self.assertTrue(self.w.btn_scan.isEnabled())

    def test_unexpected_error_is_friendly_not_traceback(self):
        def boom(sym, **k): raise RuntimeError("kötü şey")
        self.c.scan = boom
        self.w.btn_scan.clicked.emit()
        self.assertIn("Beklenmeyen hata: kötü şey", self.boxes("critical")[-1][2])

    def test_animated_analysis_click(self):
        self.w.btn_anim.clicked.emit()
        self.assertIn("LONG", self.w.lbl_summary.text())
        self.assertIn("Neden:", self.w.lbl_summary.text())
        m = self.w.lbl_chart.movie
        self.assertTrue(m.started and m.path.endswith(".gif") and Path(m.path).exists())
        self.assertTrue(self.w.btn_anim.isEnabled())

    def test_analysis_error(self):
        def boom(sym, **k): raise ControllerError("Analiz için yeterli veri yok")
        self.c.analyze = boom
        self.w.btn_anim.clicked.emit()
        self.assertEqual(self.boxes("critical")[-1][2], "Analiz için yeterli veri yok")
        self.assertTrue(self.w.btn_anim.isEnabled())

    def test_train_button_progress_and_report(self):
        calls = {}

        def fake(symbols, years, progress=None, cancel=None, **k):
            calls.update(symbols=symbols, years=years)
            for s, f in (("EURUSD: veri 5m", 0.1), ("EURUSD: walk-forward 1/2", 0.55), ("EURUSD: bitti", 1.0)):
                progress(s, f)
            return TrainBatch(results={"EURUSD": object()}, report_text="RAPOR METNİ", promoted={"EURUSD": False})
        self.c.train = fake
        vals, orig = [], self.w.bar.setValue
        self.w.bar.setValue = lambda v: (vals.append(v), orig(v))
        self.w.spin_years.setValue(3)
        self.w.btn_train.clicked.emit()
        self.assertEqual(calls["years"], 3)
        self.assertEqual(calls["symbols"], ["XAUUSD", "EURUSD"])
        self.assertEqual(self.c.cfg.years_train, 3)
        self.assertEqual(vals, [0, 10, 55, 100, 100])
        self.assertEqual(self.w.txt_report.toPlainText(), "RAPOR METNİ")
        self.assertTrue(self.w.btn_train.isEnabled() and self.w.btn_report.isEnabled())
        self.assertFalse(self.w.btn_cancel.isEnabled())

    def test_train_cancel_and_error(self):
        def cancelled(symbols, years, progress=None, cancel=None, **k): raise TrainingCancelled()
        self.c.train = cancelled
        self.w.btn_train.clicked.emit()
        self.assertEqual(self.w.lbl_stage.text(), "İptal edildi.")
        self.assertEqual(self.boxes("critical"), [])
        self.assertTrue(self.w.btn_train.isEnabled())

        def fail(symbols, years, progress=None, cancel=None, **k): raise ControllerError("EURUSD 5m verisi alınamadı: x")
        self.c.train = fail
        self.w.btn_train.clicked.emit()
        self.assertIn("verisi alınamadı", self.boxes("critical")[-1][2])

    def test_cancel_button_sets_flag(self):
        self.w.worker = Worker(lambda p, c: None)
        self.w.btn_cancel.clicked.emit()
        self.assertTrue(self.w.worker._cancel)
        self.assertEqual(self.w.lbl_stage.text(), "İptal ediliyor...")

    def test_report_button(self):
        self.c.last_results = {"EURUSD": object()}
        self.c.build_report = lambda s, **k: (Path("/r/rapor.pdf"), Path("/r/rapor.xlsx"))
        self.w.btn_report.clicked.emit()
        info = self.boxes("information")[-1]
        self.assertIn("rapor.pdf", info[2])
        self.assertIn("rapor.xlsx", info[2])
        self.assertEqual(len(QDesktopServices.opened), 1)

    def test_settings_save_and_validation(self):
        self.w.spin_risk.setValue(1.0)
        self.w.ed_start.setText("09:00")
        self.w.ed_ccy.setText("usd, eur")
        self.w.cmb_imp.setCurrentIndex(1)
        self.w.btn_save.clicked.emit()
        c = self.c.cfg
        self.assertEqual((c.risk_pct, c.routine_start_et, c.news_currencies, c.news_min_importance), (1.0, "09:00", ("USD", "EUR"), 2))
        self.assertIn("kaydedildi", self.boxes("information")[-1][2])
        self.w.ed_start.setText("18:00")
        self.w.btn_save.clicked.emit()
        self.assertIn("Ayar geçersiz", self.boxes("critical")[-1][2])
        self.assertEqual(self.c.cfg.routine_start_et, "09:00")

    def test_browse_calendar_and_weekly_toggle(self):
        QFileDialog.next_path = "C:/x/haber.csv"
        self.w.btn_cal.clicked.emit()
        self.assertEqual(self.w.ed_cal.text(), "C:/x/haber.csv")
        self.w.chk_weekly.setChecked(True)
        self.assertEqual(self.c.cfg.auto_retrain_days, 7)
        self.w.chk_weekly.setChecked(False)
        self.assertEqual(self.c.cfg.auto_retrain_days, 0)

    def test_auto_scan_once_per_bar(self):
        class FakeDT:
            now_value = datetime(2022, 3, 15, 14, 5, 10, tzinfo=timezone.utc)

            @classmethod
            def now(cls, tz=None): return cls.now_value
        n = []
        self.w.on_scan = lambda: n.append(1)
        old, mw.datetime = mw.datetime, FakeDT
        try:
            self.w.chk_auto.setChecked(True)
            self.w.timer.timeout.emit()
            self.w.timer.timeout.emit()                       # aynı bar: tekrar yok
            FakeDT.now_value = datetime(2022, 3, 15, 14, 7, 10, tzinfo=timezone.utc)
            self.w.timer.timeout.emit()                       # bar kapanışı değil
            FakeDT.now_value = datetime(2022, 3, 15, 14, 10, 6, tzinfo=timezone.utc)
            self.w.timer.timeout.emit()                       # yeni bar
        finally:
            mw.datetime = old
        self.assertEqual(len(n), 2)

    def test_retrain_prompt_asks_once_and_obeys_answer(self):
        n = []
        self.w.on_train = lambda: n.append(1)
        self.c.retrain_due = lambda now=None: True
        self.w.timer.timeout.emit()                           # cevap: Hayır
        self.assertEqual(n, [])
        QMessageBox.question_answer = QMessageBox.StandardButton.Yes
        self.w.timer.timeout.emit()                           # bir kez sorulmuştu: tekrar sormaz
        self.assertEqual(len(self.boxes("question")), 1)
        w2 = MainWindow(self.c)
        w2.on_train = lambda: n.append(2)
        w2.timer.timeout.emit()
        self.assertEqual(n, [2])

    def test_close_event(self):
        class Ev:
            ok = False
            def accept(self): self.ok = True
        ev = Ev()
        self.w.closeEvent(ev)
        self.assertTrue(ev.ok)
        self.assertFalse(self.w.timer.active)
        self.assertIsNone(self.c.provider)


@SKIP
class TestEntry(unittest.TestCase):
    def test_data_dir_and_compile(self):
        import main
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(os.environ, {"APPDATA": t}):
            d = main.data_dir()
            self.assertEqual(d, Path(t) / "XauAI")
            self.assertTrue(d.is_dir())


if __name__ == "__main__":
    unittest.main()
