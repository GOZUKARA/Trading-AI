"""Ana pencere: Canlı (6 görev), Eğitim ('Eğit' butonu), Ayarlar, Hakkında."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl, Qt
from PySide6.QtGui import QDesktopServices, QMovie, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QProgressBar, QPushButton, QSpinBox,
                               QTabWidget, QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget)

from app.controller import ControllerError
from app.routine import NAMES as TASK_NAMES
from app.terms import glossary_text
from .workers import Worker

log = logging.getLogger("xauai")
STATUS_TXT = {"ok": "✔ tamam", "veto": "✖ DURDU", "atla": "– atlandı", "bilgi": "ℹ bilgi"}
STYLE = """
QPushButton { padding: 8px 14px; font-weight: bold; }
QPushButton:disabled { color: #8a8a8a; }
QGroupBox { font-weight: bold; margin-top: 8px; }
QTabBar::tab { padding: 8px 16px; }
"""
ABOUT = ("Bu uygulama yatırım tavsiyesi vermez. Geçmiş ve simüle sonuçlar gelecekteki performansı garanti etmez.\n\n"
         "• Şu an uygulama emir GÖNDERMEZ: yalnızca işlem ÖNERİSİ, grafik ve risk hesabı üretir.\n"
         "• Her öneride SL ve TP zorunludur; işlem başı risk en çok %2 (hedef %0.75-1).\n"
         "• Yüksek önemli haberlerden 4 saat önce ve sonra yeni işlem önerilmez. Haber takvimi yoksa öneri üretilmez.\n"
         "• Model kenar kanıtı bulamazsa şampiyon model olmaz ve öneri verilmez; bu normaldir.\n"
         "• Eğitim verisi MT5'ten gelir; hiçbir dış yapay zeka servisine veri gönderilmez.")


class MainWindow(QMainWindow):
    def __init__(self, ctrl, bridge=None) -> None:
        super().__init__()
        self.ctrl, self.bridge, self.worker, self._last_bar = ctrl, bridge, None, None
        self.setWindowTitle("XAU/EUR Yapay Zeka Trading Asistanı")
        self.setStyleSheet(STYLE)
        self.resize(1000, 720)
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.tabs.addTab(self._build_live(), "Canlı")
        self.tabs.addTab(self._build_train(), "Eğitim")
        self.tabs.addTab(self._build_phone(), "Telefon")
        self.tabs.addTab(self._build_terms(), "Terimler")
        self.tabs.addTab(self._build_settings(), "Ayarlar")
        self.tabs.addTab(self._build_about(), "Hakkında")
        self.timer = QTimer(self)
        self.timer.setInterval(20000)
        self.timer.timeout.connect(self.on_timer)
        self.timer.start()
        self.refresh_status()

    def _guarded(self, fn):
        """Ağır işler ekran ve telefon arasında ORTAK kilitle sıralanır."""
        def run(prog, cancel):
            if not self.ctrl.op_lock.acquire(blocking=False):
                raise ControllerError("Başka bir işlem sürüyor (telefon veya bu ekran). Bitince tekrar deneyin.")
            try:
                return fn(prog, cancel)
            finally:
                self.ctrl.op_lock.release()
        return run

    # ---------------- Canlı ----------------
    def _build_live(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        grp = QGroupBox("Sıradaki adım")
        gl = QVBoxLayout()
        self.lbl_guide = QLabel("")
        self.lbl_guide.setWordWrap(True)
        gl.addWidget(self.lbl_guide)
        grp.setLayout(gl)
        top = QHBoxLayout()
        self.cmb_symbol = QComboBox()
        self.cmb_symbol.addItems(list(self.ctrl.cfg.symbols))
        self.btn_scan = QPushButton("Tara (6 görev)")
        self.btn_scan.setToolTip("Grafik, haber, mum fitili, stop, simülasyon ve risk kontrollerini sırayla çalıştırır.")
        self.btn_anim = QPushButton("Analizi çiz")
        self.btn_anim.setToolTip("Yapı, likidite, FVG/IFVG/OB/Supply/Demand bölgelerini çizer; yön, giriş, SL ve TP söyler.")
        self.chk_animate = QCheckBox("Animasyonlu çizim")
        self.chk_animate.setChecked(self.ctrl.cfg.animate_analysis)
        self.chk_animate.setToolTip("Kapalıysa aynı çizimler tek resim olarak gösterilir (daha hızlı).")
        self.chk_auto = QCheckBox("Her 5 dk otomatik tara")
        for x in (self.cmb_symbol, self.btn_scan, self.btn_anim, self.chk_animate, self.chk_auto):
            top.addWidget(x)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.tbl = QTableWidget()
        self.tbl.setRowCount(len(TASK_NAMES))
        self.tbl.setColumnCount(3)
        self.tbl.setHorizontalHeaderLabels(["Görev", "Durum", "Ayrıntı"])
        self.tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.lbl_notes = QLabel("")
        self.lbl_notes.setWordWrap(True)
        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        self.lbl_chart = QLabel("")
        self.lbl_chart.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(grp)
        lay.addLayout(top)
        for x in (self.lbl_status, self.tbl, self.lbl_notes, self.lbl_summary, self.lbl_chart):
            lay.addWidget(x)
        self.btn_scan.clicked.connect(self.on_scan)
        self.btn_anim.clicked.connect(self.on_analyze)
        self.chk_animate.toggled.connect(self.on_animate_toggle)
        self._movie = None
        self._fill_tasks([])
        return w

    def on_animate_toggle(self, on: bool) -> None:
        try:
            self.ctrl.update_config(animate_analysis=bool(on))
        except ControllerError as e:
            self._error(str(e))

    def _set_notes(self, notes) -> None:
        self.lbl_notes.setText("Piyasa özeti:\n• " + "\n• ".join(notes) if notes else "")

    def _set_guide(self, lines) -> None:
        self.lbl_guide.setText("\n".join("▶ " + x for x in lines))

    def _fill_tasks(self, tasks) -> None:
        by = {t.name: t for t in tasks}
        for i, name in enumerate(TASK_NAMES):
            t = by.get(name)
            self.tbl.setItem(i, 0, QTableWidgetItem(name))
            self.tbl.setItem(i, 1, QTableWidgetItem(STATUS_TXT.get(t.status, t.status) if t else "-"))
            self.tbl.setItem(i, 2, QTableWidgetItem(t.detail if t else ""))

    def refresh_status(self) -> None:
        a = self.ctrl.account or {}
        sym = self.cmb_symbol.currentText()
        info = self.ctrl.champion_info(sym) if sym else None
        if sym and self.ctrl.has_champion(sym):
            model = "şampiyon model var" + (f" (eğitim: {info['trained_at'][:16]})" if info else "")
        else:
            model = "ŞAMPİYON MODEL YOK: Eğitim sekmesinden eğitin"
        bal = f"bakiye {a['balance']:,.2f}$, " if a else ""
        self.statusBar().showMessage(f"{'DEMO' if a.get('is_demo', True) else 'CANLI'} hesap {a.get('login', '-')}")
        self.lbl_status.setText(f"{bal}{sym}: {model}")
        self._set_guide(self.ctrl.guidance())

    def on_scan(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        sym = self.cmb_symbol.currentText()
        self.btn_scan.setEnabled(False)
        self.lbl_summary.setText("Taranıyor...")
        self.worker = Worker(self._guarded(lambda prog, cancel: self.ctrl.scan(sym)), self)
        self.worker.done.connect(self._scan_done)
        self.worker.failed.connect(self._scan_failed)
        self.worker.start()

    def _scan_done(self, r) -> None:
        self.btn_scan.setEnabled(True)
        self._fill_tasks(r.tasks)
        self.lbl_summary.setText(r.summary if r.proposal else f"Öneri yok: {r.reason}")
        pix = QPixmap(str(r.chart)) if r.chart else None
        if pix is not None and not pix.isNull():
            self.lbl_chart.setPixmap(pix.scaledToWidth(900, Qt.TransformationMode.SmoothTransformation))
        else:
            self.lbl_chart.setText("")
        self.refresh_status()
        self._set_notes(r.notes)
        if r.guide:
            self._set_guide(r.guide)

    def _scan_failed(self, msg: str) -> None:
        self.btn_scan.setEnabled(True)
        self.lbl_summary.setText(msg)
        self._error(msg)

    def on_analyze(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        sym = self.cmb_symbol.currentText()
        self.btn_anim.setEnabled(False)
        self.lbl_summary.setText("Grafik analiz ediliyor ve çiziliyor...")
        self.worker = Worker(self._guarded(lambda prog, cancel: self.ctrl.analyze(sym)), self)
        self.worker.done.connect(self._analyze_done)
        self.worker.failed.connect(self._analyze_failed)
        self.worker.start()

    def _analyze_done(self, r) -> None:
        self.btn_anim.setEnabled(True)
        self.lbl_summary.setText(r.summary)
        self._set_notes(r.notes)
        if r.gif and str(r.gif).lower().endswith(".gif"):
            self._movie = QMovie(str(r.gif))                  # referans tutulmalı (çöp toplanmasın)
            self.lbl_chart.setMovie(self._movie)
            self._movie.start()
        elif r.gif:
            pix = QPixmap(str(r.gif))
            if not pix.isNull():
                self.lbl_chart.setPixmap(pix.scaledToWidth(900, Qt.TransformationMode.SmoothTransformation))

    def _analyze_failed(self, msg: str) -> None:
        self.btn_anim.setEnabled(True)
        self.lbl_summary.setText(msg)
        self._error(msg)

    def on_timer(self) -> None:
        now = datetime.now(timezone.utc)
        if self.chk_auto.isChecked() and now.minute % 5 == 0 and now.second >= 5:
            bar = now.replace(second=0, microsecond=0)
            if bar != self._last_bar and not (self.worker is not None and self.worker.isRunning()):
                self._last_bar = bar
                self.on_scan()
        if self.ctrl.retrain_due() and not getattr(self, "_asked_retrain", False):
            self._asked_retrain = True
            if QMessageBox.question(self, "Yeniden eğitim", "Yeniden eğitim zamanı geldi. Şimdi eğitelim mi?") == QMessageBox.StandardButton.Yes:
                self.tabs.setCurrentIndex(1)
                self.on_train()

    # ---------------- Eğitim ----------------
    def _build_train(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        self.spin_years = QSpinBox()
        self.spin_years.setRange(1, 10)
        self.spin_years.setValue(self.ctrl.cfg.years_train)
        self.spin_years.setSuffix(" yıl geçmiş veri")
        self.btn_train = QPushButton("Eğit")
        self.btn_cancel = QPushButton("İptal")
        self.btn_cancel.setEnabled(False)
        self.btn_report = QPushButton("Rapor oluştur (PDF + Excel)")
        self.btn_report.setEnabled(False)
        for x in (self.spin_years, self.btn_train, self.btn_cancel, self.btn_report):
            row.addWidget(x)
        self.chk_weekly = QCheckBox("Her hafta otomatik yeniden eğit (sormadan eğitmez, önce onay ister)")
        self.chk_weekly.setChecked(self.ctrl.cfg.auto_retrain_days > 0)
        self.lbl_stage = QLabel("Hazır. 'Eğit' MT5'ten veriyi çeker, modeli eğitir ve dürüst bir eğitim-dışı testle raporlar.")
        self.lbl_stage.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.txt_report = QTextEdit()
        self.txt_report.setReadOnly(True)
        lay.addLayout(row)
        for x in (self.chk_weekly, self.lbl_stage, self.bar, self.txt_report):
            lay.addWidget(x)
        self.btn_train.clicked.connect(self.on_train)
        self.btn_cancel.clicked.connect(self.on_cancel)
        self.btn_report.clicked.connect(self.on_report)
        self.chk_weekly.toggled.connect(self.on_weekly)
        return w

    def on_weekly(self, on: bool) -> None:
        try:
            self.ctrl.update_config(auto_retrain_days=7 if on else 0)
        except ControllerError as e:
            self._error(str(e))

    def on_train(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self._error("Başka bir işlem sürüyor.")
            return
        years, syms = self.spin_years.value(), list(self.ctrl.cfg.symbols)
        try:
            self.ctrl.update_config(years_train=years)
        except ControllerError as e:
            self._error(str(e))
            return
        self.btn_train.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.btn_report.setEnabled(False)
        self.bar.setValue(0)
        self.txt_report.setPlainText("")
        self.worker = Worker(self._guarded(lambda prog, cancel: self.ctrl.train(syms, years, progress=prog, cancel=cancel)), self)
        self.worker.progress.connect(self._train_progress)
        self.worker.done.connect(self._train_done)
        self.worker.failed.connect(self._train_failed)
        self.worker.start()

    def _train_progress(self, stage: str, frac: float) -> None:
        self.lbl_stage.setText(stage)
        self.bar.setValue(int(max(0.0, min(1.0, frac)) * 100))

    def _train_done(self, batch) -> None:
        self.btn_train.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.btn_report.setEnabled(bool(batch.results))
        self.bar.setValue(100)
        self.lbl_stage.setText("Eğitim bitti.")
        self.txt_report.setPlainText(batch.report_text)
        if batch.verdicts:
            QMessageBox.information(self, "Eğitim sonucu", "\n\n".join(batch.verdicts.values()))
        self.refresh_status()

    def _train_failed(self, msg: str) -> None:
        self.btn_train.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.lbl_stage.setText(msg)
        if msg != "İptal edildi.":
            self._error(msg)

    def on_cancel(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            self.lbl_stage.setText("İptal ediliyor...")

    def on_report(self) -> None:
        syms = list(self.ctrl.last_results)
        self.btn_report.setEnabled(False)
        self.lbl_stage.setText("Rapor hazırlanıyor...")
        self.worker = Worker(self._guarded(lambda prog, cancel: [self.ctrl.build_report(s) for s in syms]), self)
        self.worker.done.connect(self._report_done)
        self.worker.failed.connect(self._report_failed)
        self.worker.start()

    def _report_done(self, files) -> None:
        self.btn_report.setEnabled(True)
        self.lbl_stage.setText("Rapor hazır.")
        paths = [str(p) for pair in files for p in pair]
        QMessageBox.information(self, "Rapor hazır", "Oluşturulan dosyalar:\n" + "\n".join(paths))
        if paths:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(paths[0]).parent)))

    def _report_failed(self, msg: str) -> None:
        self.btn_report.setEnabled(True)
        self.lbl_stage.setText(msg)
        self._error(msg)

    # ---------------- Terimler ----------------
    def _build_terms(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.ed_term = QLineEdit()
        self.ed_term.setPlaceholderText("Terim ara: fvg, ifvg, order block, supply, demand, likidite, bos, mss...")
        self.txt_terms = QTextEdit()
        self.txt_terms.setReadOnly(True)
        self.txt_terms.setPlainText(glossary_text())
        lay.addWidget(self.ed_term)
        lay.addWidget(self.txt_terms)
        self.ed_term.textChanged.connect(self.on_term_search)
        return w

    def on_term_search(self, text: str) -> None:
        self.txt_terms.setPlainText(glossary_text(text))

    # ---------------- Telefon ----------------
    def _build_phone(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.chk_phone = QCheckBox("Telefon uygulamasının bağlanmasına izin ver")
        self.chk_phone.setChecked(bool(self.bridge and self.bridge.running))
        self.lbl_phone = QLabel("")
        self.lbl_phone.setWordWrap(True)
        self.ed_code = QLineEdit()
        self.ed_code.setReadOnly(True)
        self.btn_copy = QPushButton("Bağlantı kodunu kopyala")
        self.btn_newtoken = QPushButton("Token'ı yenile (telefon bağlantısı kesilir)")
        help_ = QLabel("Telefonda uygulamayı açıp bu kodu yapıştırın. Telefon dışarıdan bağlanacaksa bilgisayara ve telefona Tailscale "
                       "(ücretsiz) kurun; kod otomatik olarak Tailscale adresini kullanır. Windows güvenlik duvarı sorarsa 'Özel ağlar'a izin verin. "
                       "Sunucuyu doğrudan internete açmayın.")
        help_.setWordWrap(True)
        for x in (self.chk_phone, self.lbl_phone, self.ed_code, self.btn_copy, self.btn_newtoken, help_):
            lay.addWidget(x)
        self.chk_phone.toggled.connect(self.on_phone_toggle)
        self.btn_copy.clicked.connect(self.on_copy_code)
        self.btn_newtoken.clicked.connect(self.on_new_token)
        self.refresh_phone()
        return w

    def refresh_phone(self) -> None:
        b = self.bridge
        if b is None:
            self.lbl_phone.setText("Telefon bağlantısı bu sürümde kapalı.")
            self.ed_code.setText("")
        elif b.running:
            self.lbl_phone.setText("Sunucu AÇIK. Adres(ler): " + ", ".join(b.urls() or [f"(IP bulunamadı) port {b.port}"]))
            self.ed_code.setText(b.pairing_code())
        else:
            self.lbl_phone.setText("Sunucu kapalı: telefon bağlanamaz.")
            self.ed_code.setText("")
        self.btn_copy.setEnabled(bool(b and b.running))
        self.btn_newtoken.setEnabled(bool(b and b.running))

    def on_phone_toggle(self, on: bool) -> None:
        if self.bridge is None:
            return
        try:
            self.bridge.start() if on else self.bridge.stop()
            self.ctrl.update_config(bridge_enabled=bool(on))
        except OSError as e:
            self._error(f"Sunucu başlatılamadı (port {self.bridge.port} dolu olabilir): {e}")
            self.chk_phone.setChecked(False)
        except ControllerError as e:
            self._error(str(e))
        self.refresh_phone()

    def on_copy_code(self) -> None:
        QApplication.clipboard().setText(self.ed_code.text())
        self.statusBar().showMessage("Bağlantı kodu kopyalandı")

    def on_new_token(self) -> None:
        if self.bridge and QMessageBox.question(self, "Token", "Token yenilenecek; telefon uygulaması yeniden bağlanmalı. Devam edilsin mi?") == QMessageBox.StandardButton.Yes:
            self.bridge.regenerate_token()
            self.refresh_phone()

    # ---------------- Ayarlar ----------------
    def _build_settings(self) -> QWidget:
        c = self.ctrl.cfg
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        self.spin_risk = QDoubleSpinBox()
        self.spin_risk.setRange(0.1, 2.0)
        self.spin_risk.setDecimals(2)
        self.spin_risk.setSingleStep(0.05)
        self.spin_risk.setSuffix(" % (işlem başı hedef; tavan 2)")
        self.spin_risk.setValue(c.risk_pct)
        self.ed_start, self.ed_end = QLineEdit(), QLineEdit()
        self.ed_start.setText(c.routine_start_et)
        self.ed_end.setText(c.routine_end_et)
        self.cmb_imp = QComboBox()
        self.cmb_imp.addItems(["1 (düşük)", "2 (orta)", "3 (yüksek)"])
        self.cmb_imp.setCurrentIndex(c.news_min_importance - 1)
        self.ed_ccy = QLineEdit()
        self.ed_ccy.setText(",".join(c.news_currencies))
        self.ed_cal = QLineEdit()
        self.ed_cal.setText(c.news_calendar_path)
        self.ed_cal.setPlaceholderText("Boş: MetaQuotes\\Terminal\\Common\\Files\\xau_news.csv")
        self.btn_cal = QPushButton("Gözat")
        self.spin_off = QDoubleSpinBox()
        self.spin_off.setRange(-12.0, 14.0)
        self.spin_off.setDecimals(1)
        self.spin_off.setSingleStep(0.5)
        self.spin_off.setValue(c.broker_utc_offset_hours if c.broker_utc_offset_hours is not None else 2.0)
        self.chk_dst = QCheckBox("Yazın +1 saat (ABD kuralı)")
        self.chk_dst.setChecked(c.broker_us_dst)
        self.spin_wick = QDoubleSpinBox()
        self.spin_wick.setRange(0.2, 0.9)
        self.spin_wick.setDecimals(2)
        self.spin_wick.setSingleStep(0.05)
        self.spin_wick.setValue(c.wick_adverse_max)
        self.spin_wick.setToolTip("Ters yöndeki fitil mum aralığının bu oranına ulaşırsa 'ret mumu' sayılır ve öneri durdurulur.")
        self.spin_score = QSpinBox()
        self.spin_score.setRange(2, 4)
        self.spin_score.setValue(c.confluence_min_score)
        self.spin_score.setToolTip("Analiz çiziminde işlem fikri için gereken konfluans skoru (yapı, 1H/4H yön, süpürme, bölge).")
        form.addRow("Risk", self.spin_risk)
        form.addRow("Ret mumu eşiği (ters fitil oranı)", self.spin_wick)
        form.addRow("Konfluans skoru (işlem fikri için)", self.spin_score)
        form.addRow("Günlük pencere başı (New York, HH:MM)", self.ed_start)
        form.addRow("Günlük pencere sonu (New York, HH:MM)", self.ed_end)
        form.addRow("Haber: en düşük önem", self.cmb_imp)
        form.addRow("Haber para birimleri (virgülle)", self.ed_ccy)
        form.addRow("Haber dosyası (CSV)", self.ed_cal)
        form.addRow("", self.btn_cal)
        form.addRow("Broker saati (kış, UTC'ye göre)", self.spin_off)
        form.addRow("", self.chk_dst)
        help_ = QLabel("Haber takvimi için MT5'te MetaEditor ile 'mql5/NewsExport.mq5' dosyasını derleyip bir grafiğe sürükleyin. "
                       "Dosya yoksa güvenlik için hiçbir öneri üretilmez.")
        help_.setWordWrap(True)
        self.btn_save = QPushButton("Ayarları kaydet")
        grp = QGroupBox("Ayarlar")
        grp.setLayout(form)
        for x in (grp, help_, self.btn_save):
            lay.addWidget(x)
        self.btn_cal.clicked.connect(self.on_browse_cal)
        self.btn_save.clicked.connect(self.on_save_settings)
        return w

    def on_browse_cal(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Haber dosyası seç", "", "CSV (*.csv)")
        if path:
            self.ed_cal.setText(path)

    def on_save_settings(self) -> None:
        try:
            self.ctrl.update_config(
                risk_pct=self.spin_risk.value(), routine_start_et=self.ed_start.text().strip(), routine_end_et=self.ed_end.text().strip(),
                news_min_importance=self.cmb_imp.currentIndex() + 1,
                news_currencies=tuple(x.strip().upper() for x in self.ed_ccy.text().split(",") if x.strip()),
                news_calendar_path=self.ed_cal.text().strip(), broker_utc_offset_hours=self.spin_off.value(),
                broker_us_dst=self.chk_dst.isChecked(), wick_adverse_max=self.spin_wick.value(),
                confluence_min_score=self.spin_score.value())
        except ControllerError as e:
            self._error(str(e))
            return
        QMessageBox.information(self, "Ayarlar", "Ayarlar kaydedildi.")

    # ---------------- Hakkında ----------------
    def _build_about(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lab = QLabel(ABOUT)
        lab.setWordWrap(True)
        lay.addWidget(lab)
        return w

    # ---------------- ortak ----------------
    def _error(self, msg: str) -> None:
        QMessageBox.critical(self, "Hata", msg)

    def closeEvent(self, event) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait()
        self.timer.stop()
        if self.bridge is not None:
            self.bridge.stop()
        self.ctrl.disconnect()
        event.accept()
