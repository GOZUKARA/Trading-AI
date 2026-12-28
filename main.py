"""Çift tıkla açılan uygulama girişi. Konsol yok: hatalar günlük dosyasına yazılır ve pencerede gösterilir."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


def data_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home())
    d = Path(base) / "XauAI"
    d.mkdir(parents=True, exist_ok=True)
    return d


def selftest(skip=(), strict=False) -> list[str]:
    """Paketlenmiş exe'nin gerekli her parçasını gerçekten çalıştırır (GitHub derlemesinde eksik modülü yakalar).
    Dönüş: hata listesi (boşsa sağlam). strict: lightgbm/pyarrow da zorunlu."""
    import importlib.util
    fails: list[str] = []

    def step(name, fn, optional=False):
        if name in skip or (optional and not strict and importlib.util.find_spec(name.split(".")[0]) is None):
            return
        try:
            fn()
        except Exception as e:                        # noqa: BLE001
            fails.append(f"{name}: {type(e).__name__}: {e}")

    def qt():
        from PySide6.QtWidgets import QApplication, QLabel
        app = QApplication.instance() or QApplication([])
        QLabel("x")
        assert app is not None

    def sk():
        import numpy as np
        from sklearn.ensemble import HistGradientBoostingClassifier
        X = np.random.default_rng(0).normal(size=(200, 4))
        HistGradientBoostingClassifier(max_iter=5).fit(X, (X[:, 0] > 0).astype(int)).predict_proba(X)

    def reports():
        import tempfile
        from pathlib import Path
        from app.report import ReportData, build_pdf, build_xlsx
        d = Path(tempfile.mkdtemp())
        build_pdf(ReportData(title="Sınama: şğıİöüç"), d / "a.pdf")
        build_xlsx(ReportData(), d / "a.xlsx")

    def anim():
        import tempfile
        from datetime import datetime, timezone
        from pathlib import Path
        from app.animate import render_gif
        from app.overlay import build_scene
        from app.patterns import detect_patterns
        from app.synthetic import SyntheticProvider
        u = timezone.utc
        p = SyntheticProvider(1)
        fr = {tf: p.fetch("XAUUSD", tf, datetime(2022, 2, 14, tzinfo=u), datetime(2022, 2, 28, tzinfo=u)) for tf in ("5m", "1H", "4H")}
        zones, _ = detect_patterns(fr, ("5m", "1H"), ())
        sc = build_scene(fr["5m"], zones, fr, model_side=1)
        assert render_gif(sc, Path(tempfile.mkdtemp()) / "a.gif").exists()

    def feats():
        from datetime import datetime, timezone
        from app.features import build_features
        from app.symbols import get_spec
        from app.synthetic import SyntheticProvider
        u = timezone.utc
        p = SyntheticProvider(1)
        fr = {tf: p.fetch("EURUSD", tf, datetime(2022, 1, 3, tzinfo=u), datetime(2022, 3, 20, tzinfo=u)) for tf in ("5m", "15m", "1H", "2H", "4H")}
        assert len(build_features(fr, get_spec("EURUSD"))) > 100

    def bridge():
        import json
        import tempfile
        import urllib.request
        from app.controller import AppController
        from server import BridgeServer
        c = AppController(tempfile.mkdtemp())
        b = BridgeServer(c, 0, "127.0.0.1")
        b.start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{b.port}/api/status", headers={"Authorization": f"Bearer {b.token}"})
            assert json.loads(urllib.request.urlopen(req, timeout=10).read())["bagli"] is False
        finally:
            b.stop()

    def dpapi():
        if sys.platform != "win32":
            return                                    # yalnızca Windows'ta anlamlı (CI'da gerçek DPAPI sınanır)
        import tempfile
        from pathlib import Path
        from app.secrets_store import SecretsStore
        st = SecretsStore(Path(tempfile.mkdtemp()) / "s.bin")
        st.save("gizli-şifre-ğüş")
        assert st.load() == "gizli-şifre-ğüş"
        assert b"gizli" not in (Path(st.path)).read_bytes()

    def mt5():
        import MetaTrader5  # noqa: F401  (yalnızca içe aktarma; terminal gerekmez)

    step("PySide6", qt)
    step("MetaTrader5", mt5)
    step("DPAPI (şifre saklama)", dpapi)
    step("sklearn", sk)
    step("raporlar (reportlab/openpyxl/DejaVu)", reports)
    step("animasyon (matplotlib/Pillow)", anim)
    step("özellikler (pandas/numpy)", feats)
    step("köprü sunucusu", bridge)
    step("lightgbm", lambda: __import__("lightgbm"), optional=True)
    step("pyarrow", lambda: __import__("pyarrow"), optional=True)
    return fails


def main() -> int:
    if "--selftest" in sys.argv:
        import tempfile
        res = selftest(strict=True)
        out = Path(tempfile.gettempdir()) / "xauai_selftest.txt"
        out.write_text("SELFTEST OK\n" if not res else "SELFTEST HATA\n" + "\n".join(res) + "\n", encoding="utf-8")
        return 0 if not res else 1
    d = data_dir()
    logging.basicConfig(filename=str(d / "xauai.log"), level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if sys.stderr is None:                      # pencereli (konsolsuz) exe'de stderr/stdout yok
        sys.stderr = open(os.devnull, "w")
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

    app = QApplication(sys.argv)

    def hook(exc_type, exc, tb):
        logging.error("yakalanmamış hata", exc_info=(exc_type, exc, tb))
        QMessageBox.critical(None, "Beklenmeyen hata", f"{exc}\n\nAyrıntı: {d / 'xauai.log'}")

    sys.excepthook = hook
    from app.controller import AppController
    from gui.login import LoginDialog
    from gui.mainwindow import MainWindow

    ctrl = AppController(d)
    dlg = LoginDialog(ctrl)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return 0
    bridge = None
    if ctrl.cfg.bridge_enabled:
        from server import BridgeServer
        bridge = BridgeServer(ctrl, ctrl.cfg.bridge_port)
        try:
            bridge.start()
        except OSError as e:                         # port dolu: uygulama yine açılır, Telefon sekmesinden yeniden denenir
            logging.warning("köprü sunucusu başlamadı: %s", e)
    win = MainWindow(ctrl, bridge)
    win.show()
    code = app.exec()
    ctrl.disconnect()
    return code


if __name__ == "__main__":
    sys.exit(main())
