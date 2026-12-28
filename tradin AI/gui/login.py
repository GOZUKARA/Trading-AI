"""İlk açılış: MT5 bağlantı bilgileri (veya açık terminal) + broker saat farkı onayı."""
from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QDialog, QDoubleSpinBox, QFormLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout)

from .workers import Worker


class LoginDialog(QDialog):
    def __init__(self, ctrl, parent=None) -> None:
        super().__init__(parent)
        self.ctrl, self.worker, self.result = ctrl, None, None
        cfg = ctrl.cfg
        self.setWindowTitle("MetaTrader 5 Bağlantısı")
        self.chk_active = QCheckBox("Açık MetaTrader 5 terminalini kullan (şifre gerekmez)")
        self.chk_active.setChecked(cfg.use_active_terminal)
        self.ed_server, self.ed_login = QLineEdit(), QLineEdit()
        self.ed_pass, self.ed_path = QLineEdit(), QLineEdit()
        self.ed_server.setText(cfg.mt5_server)
        self.ed_login.setText(str(cfg.mt5_login) if cfg.mt5_login else "")
        self.ed_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_path.setText(cfg.mt5_path)
        self.ed_path.setPlaceholderText("Boş bırakılabilir: terminal64.exe yolu")
        self.chk_remember = QCheckBox("Şifreyi bu bilgisayarda şifreli sakla (Windows hesabına bağlı)")
        saved = ctrl.saved_password()
        if saved:
            self.ed_pass.setText(saved)
            self.chk_remember.setChecked(True)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.btn_connect = QPushButton("Bağlan")
        self.spin_offset = QDoubleSpinBox()
        self.spin_offset.setRange(-12.0, 14.0)
        self.spin_offset.setDecimals(1)
        self.spin_offset.setSingleStep(0.5)
        self.spin_offset.setSuffix(" saat (kış, UTC'ye göre)")
        self.spin_offset.setValue(cfg.broker_utc_offset_hours if cfg.broker_utc_offset_hours is not None else 2.0)
        self.chk_dst = QCheckBox("Yazın +1 saat (ABD yaz saati kuralı; çoğu broker böyle)")
        self.chk_dst.setChecked(cfg.broker_us_dst)
        self.lbl_clock = QLabel("Broker sunucu saati, haber yasağının doğru çalışması için gerekli. Bağlandıktan sonra doğrulayın.")
        self.lbl_clock.setWordWrap(True)
        self.chk_live = QCheckBox("Bunun CANLI hesap olduğunu anlıyorum (öneriler gerçek bakiyeye göre hesaplanır)")
        self.chk_live.setVisible(False)
        self.btn_ok = QPushButton("Onayla ve devam")
        self.btn_ok.setEnabled(False)

        form = QFormLayout()
        form.addRow("Sunucu", self.ed_server)
        form.addRow("Hesap no", self.ed_login)
        form.addRow("Şifre", self.ed_pass)
        form.addRow("MT5 yolu", self.ed_path)
        lay = QVBoxLayout(self)
        for w in (self.chk_active, ):
            lay.addWidget(w)
        lay.addLayout(form)
        for w in (self.chk_remember, self.btn_connect, self.lbl_status, self.lbl_clock, self.spin_offset, self.chk_dst,
                  self.chk_live, self.btn_ok):
            lay.addWidget(w)
        self.chk_active.toggled.connect(self._toggle_active)
        self.chk_live.toggled.connect(self._update_ok)
        self.btn_connect.clicked.connect(self.on_connect)
        self.btn_ok.clicked.connect(self.on_ok)
        self._toggle_active(self.chk_active.isChecked())

    def _toggle_active(self, active: bool) -> None:
        for w in (self.ed_server, self.ed_login, self.ed_pass, self.chk_remember):
            w.setEnabled(not active)

    def _update_ok(self, *_args) -> None:
        live = bool(self.result and self.result["live"])
        self.btn_ok.setEnabled(self.result is not None and (not live or self.chk_live.isChecked()))

    def on_connect(self) -> None:
        self.btn_connect.setEnabled(False)
        self.lbl_status.setText("Bağlanıyor...")
        kw = dict(server=self.ed_server.text(), login=self.ed_login.text(), password=self.ed_pass.text(), path=self.ed_path.text(),
                  use_active=self.chk_active.isChecked(), remember=self.chk_remember.isChecked())
        self.worker = Worker(lambda prog, cancel: self.ctrl.connect(**kw), self)
        self.worker.done.connect(self._connected)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _failed(self, msg: str) -> None:
        self.btn_connect.setEnabled(True)
        self.lbl_status.setText(msg)
        self.result = None
        self._update_ok()

    def _connected(self, r: dict) -> None:
        self.result = r
        a = r["account"]
        self.btn_connect.setEnabled(True)
        self.lbl_status.setText(f"Bağlandı: hesap {a['login']}, {a['server']}, bakiye {a['balance']:,.2f}$, kaldıraç 1:{a['leverage']}, "
                                f"{'DEMO' if a['is_demo'] else 'CANLI HESAP'}")
        if r["live"]:
            self.chk_live.setVisible(True)
        if r["detected_offset"] is not None:
            base = self.ctrl.suggest_base_offset(r["detected_offset"], self.chk_dst.isChecked())
            self.spin_offset.setValue(base)
            self.lbl_clock.setText(f"Tahmin edilen broker saati: UTC{base:+g} (kış). Lütfen doğrulayın.")
        else:
            self.lbl_clock.setText("Piyasa kapalı olduğu için saat farkı tahmin edilemedi. Broker'ınızın sunucu saatini elle girin.")
        self._update_ok()

    def on_ok(self) -> None:
        self.ctrl.confirm_broker_clock(self.spin_offset.value(), self.chk_dst.isChecked())
        self.accept()
