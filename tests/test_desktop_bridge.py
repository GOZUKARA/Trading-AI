"""PC uygulaması: gömülü köprü sunucusu, ortak kilit, Telefon sekmesi, kendi kendine sınama, paketleme dosyaları."""
import json
import os
import socket
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from tests import qt_stub

HAVE_QT = qt_stub.ensure()

import main as desktop
import server
from android_app.apiclient import parse_pairing
from app.config import Config, ConfigError
from app.controller import ControllerError
from tests.test_controller import NOW, DummyModel, calendar, connected, make_ctrl

ROOT = Path(__file__).resolve().parent.parent


def status(b, token=None, port=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port or b.port}/api/status", headers={"Authorization": f"Bearer {token or b.token}"})
    return urllib.request.urlopen(req, timeout=10)


class TestAddresses(unittest.TestCase):
    def test_filter_and_tailscale_first(self):
        infos = [(0, 0, 0, "", ("192.168.1.20", 0)), (0, 0, 0, "", ("100.101.5.6", 0)), (0, 0, 0, "", ("127.0.0.1", 0)),
                 (0, 0, 0, "", ("169.254.3.3", 0))]
        sock = mock.MagicMock()
        sock.__enter__.return_value.getsockname.return_value = ("192.168.1.20", 5)
        with mock.patch("server.socket.getaddrinfo", return_value=infos), mock.patch("server.socket.socket", return_value=sock):
            self.assertEqual(server.local_addresses(), ["100.101.5.6", "192.168.1.20"])

    def test_no_network(self):
        with mock.patch("server.socket.getaddrinfo", side_effect=OSError), mock.patch("server.socket.socket", side_effect=OSError):
            self.assertEqual(server.local_addresses(), [])


class TestBridge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.c = connected(tempfile.mkdtemp(dir=self.tmp))
        self.b = server.BridgeServer(self.c, 0, "127.0.0.1")
        self.addCleanup(self.b.stop)

    def test_lifecycle(self):
        self.assertFalse(self.b.running)
        self.b.start()
        self.b.start()                                        # tekrar başlatma zararsız
        self.assertTrue(self.b.running and self.b.port > 0)
        self.assertEqual(status(self.b).status, 200)
        port = self.b.port
        self.b.stop()
        self.b.stop()
        self.assertFalse(self.b.running)
        with self.assertRaises(urllib.error.URLError):
            status(self.b, port=port)

    def test_port_in_use(self):
        self.b.start()
        other = server.BridgeServer(self.c, self.b.port, "127.0.0.1")
        with self.assertRaises(OSError):
            other.start()
        self.assertFalse(other.running)

    def test_token_persists_and_regenerates(self):
        t = self.b.token
        self.assertEqual(server.BridgeServer(self.c, 0).token, t)
        self.b.start()
        new = self.b.regenerate_token()
        self.assertNotEqual(new, t)
        self.assertEqual(server.BridgeServer(self.c, 0).token, new)
        with self.assertRaises(urllib.error.HTTPError) as cx:
            status(self.b, token=t)
        self.assertEqual(cx.exception.code, 401)
        self.assertEqual(status(self.b).status, 200)

    def test_pairing_code(self):
        with mock.patch("server.local_addresses", return_value=["100.64.0.9", "192.168.1.2"]):
            self.b.port = 8765
            code = self.b.pairing_code()
            self.assertEqual(code, f"http://100.64.0.9:8765|{self.b.token}")
            self.assertEqual(parse_pairing(code), ("http://100.64.0.9:8765", self.b.token))
        with mock.patch("server.local_addresses", return_value=[]):
            self.assertTrue(self.b.pairing_code().startswith("http://BILGISAYAR_IP:8765|"))

    def test_shared_lock_between_desktop_and_phone(self):
        self.assertIs(self.b.api.lock, self.c.op_lock)
        self.c.models.save("champion_XAUUSD", DummyModel(1))
        self.b.start()
        self.c.op_lock.acquire()                              # ekran ağır bir işte
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{self.b.port}/api/scan", data=b'{"symbol":"XAUUSD"}', method="POST",
                                         headers={"Authorization": f"Bearer {self.b.token}", "Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as cx:
                urllib.request.urlopen(req, timeout=10)
            self.assertEqual(cx.exception.code, 409)
        finally:
            self.c.op_lock.release()


class TestConfigBridge(unittest.TestCase):
    def test_validation(self):
        Config(bridge_port=8765, bridge_enabled=False).validate()
        for bad in (Config(bridge_port=80), Config(bridge_port=70000), Config(bridge_port=True), Config(bridge_enabled="evet")):
            with self.assertRaises(ConfigError):
                bad.validate()


class FakeBridge:
    def __init__(self, fail=False):
        self.running, self.port, self.fail, self.token = False, 8765, fail, "tok"
        self.calls = []

    def start(self):
        self.calls.append("start")
        if self.fail:
            raise OSError("port dolu")
        self.running = True

    def stop(self):
        self.calls.append("stop")
        self.running = False

    def urls(self): return ["http://100.64.0.9:8765"]
    def pairing_code(self): return "http://100.64.0.9:8765|tok"
    def regenerate_token(self): self.calls.append("regen")


@unittest.skipIf(HAVE_QT, "gerçek PySide6 var: taklit testleri atlandı")
class TestPhoneTab(unittest.TestCase):
    def setUp(self):
        from gui.mainwindow import MainWindow
        from tests.qt_stub import QMessageBox, _Clip
        self.MainWindow, self.QMessageBox, self.Clip = MainWindow, QMessageBox, _Clip
        QMessageBox.log.clear()
        QMessageBox.question_answer = QMessageBox.StandardButton.No
        self.env = mock.patch.dict(os.environ, {"APPDATA": tempfile.mkdtemp()})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.c = connected(tempfile.mkdtemp())

    def win(self, bridge):
        return self.MainWindow(self.c, bridge)

    def test_tabs_and_initial_state(self):
        b = FakeBridge()
        b.running = True
        w = self.win(b)
        self.assertEqual([t for _, t in w.tabs.tabs], ["Canlı", "Eğitim", "Telefon", "Terimler", "Ayarlar", "Hakkında"])
        self.assertIn("Sunucu AÇIK", w.lbl_phone.text())
        self.assertEqual(w.ed_code.text(), "http://100.64.0.9:8765|tok")
        self.assertTrue(w.btn_copy.isEnabled())

    def test_toggle_start_stop_persists_setting(self):
        b = FakeBridge()
        w = self.win(b)
        self.assertIn("kapalı", w.lbl_phone.text())
        self.assertFalse(w.btn_copy.isEnabled())
        w.chk_phone.setChecked(True)
        self.assertEqual(b.calls, ["start"])
        self.assertTrue(self.c.cfg.bridge_enabled)
        self.assertEqual(w.ed_code.text(), "http://100.64.0.9:8765|tok")
        w.chk_phone.setChecked(False)
        self.assertEqual(b.calls, ["start", "stop"])
        self.assertFalse(self.c.cfg.bridge_enabled)
        self.assertEqual(w.ed_code.text(), "")

    def test_port_busy_shows_message_and_unchecks(self):
        w = self.win(FakeBridge(fail=True))
        w.chk_phone.setChecked(True)
        self.assertIn("port 8765 dolu olabilir", [m for m in self.QMessageBox.log if m[0] == "critical"][-1][2])
        self.assertFalse(w.chk_phone.isChecked())

    def test_copy_and_new_token(self):
        b = FakeBridge()
        b.running = True
        w = self.win(b)
        w.btn_copy.clicked.emit()
        self.assertEqual(self.Clip.text, "http://100.64.0.9:8765|tok")
        w.btn_newtoken.clicked.emit()                          # cevap: Hayır
        self.assertNotIn("regen", b.calls)
        self.QMessageBox.question_answer = self.QMessageBox.StandardButton.Yes
        w.btn_newtoken.clicked.emit()
        self.assertIn("regen", b.calls)

    def test_no_bridge_and_close_stops_it(self):
        w = self.win(None)
        self.assertIn("kapalı", w.lbl_phone.text())
        w.chk_phone.setChecked(True)                           # köprü yoksa hata vermez
        b = FakeBridge()
        b.running = True
        w2 = self.win(b)

        class Ev:
            def accept(self): pass
        w2.closeEvent(Ev())
        self.assertIn("stop", b.calls)

    def test_guarded_worker_respects_shared_lock(self):
        w = self.win(None)
        self.assertEqual(w._guarded(lambda p, c: "tamam")(None, None), "tamam")
        self.assertTrue(self.c.op_lock.acquire(blocking=False))     # kilit serbest bırakıldı
        self.c.op_lock.release()
        self.c.op_lock.acquire()                                    # telefon meşgul
        try:
            with self.assertRaises(ControllerError) as cx:
                w._guarded(lambda p, c: "x")(None, None)
            self.assertIn("Başka bir işlem sürüyor", str(cx.exception))
        finally:
            self.c.op_lock.release()


class TestSelftestAndPackaging(unittest.TestCase):
    def test_selftest_core_parts_work(self):
        from tests.test_models_train import FakeBackend
        with mock.patch("app.secrets_store.DpapiBackend", FakeBackend):          # Linux'ta DPAPI yok; Windows CI'da gerçeği sınanır
            self.assertEqual(desktop.selftest(skip=("PySide6", "MetaTrader5")), [])

    def test_selftest_reports_failures(self):
        from tests.test_models_train import FakeBackend
        with mock.patch("app.report.build_pdf", side_effect=RuntimeError("font yok")), mock.patch("app.secrets_store.DpapiBackend", FakeBackend):
            res = desktop.selftest(skip=("PySide6", "MetaTrader5", "sklearn", "animasyon (matplotlib/Pillow)", "özellikler (pandas/numpy)", "köprü sunucusu"))
        self.assertEqual(len(res), 1)
        self.assertIn("font yok", res[0])

    def test_strict_requires_optional_modules(self):
        import importlib.util
        if importlib.util.find_spec("lightgbm") is None:
            res = desktop.selftest(skip=("PySide6", "MetaTrader5", "sklearn", "raporlar (reportlab/openpyxl/DejaVu)", "animasyon (matplotlib/Pillow)",
                                         "özellikler (pandas/numpy)", "köprü sunucusu"), strict=True)
            self.assertTrue(any(r.startswith("lightgbm") for r in res))

    def test_spec_and_installer_files(self):
        code = compile((ROOT / "xauai.spec").read_text(encoding="utf-8"), "xauai.spec", "exec")
        self.assertIsNotNone(code)
        spec = (ROOT / "xauai.spec").read_text(encoding="utf-8")
        for rel in ("main.py", "mql5/NewsExport.mq5", "README_KURULUM.md"):
            self.assertTrue((ROOT / rel).exists(), rel)
            self.assertIn(rel, spec)
        self.assertIn("console=False", spec)
        self.assertIn('name="XauAI"', spec)
        iss = (ROOT / "installer.iss").read_text(encoding="utf-8")
        self.assertIn("dist\\XauAI\\*", iss)
        self.assertIn("OutputBaseFilename=XauAI-Setup", iss)

    def test_workflows_are_valid(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML yok")
        for name in ("windows.yml", "android.yml"):
            wf = yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))
            self.assertIn("workflow_dispatch", wf[True] if True in wf else wf["on"])          # elle çalıştırılabilir
            steps = next(iter(wf["jobs"].values()))["steps"]
            self.assertTrue(any("upload-artifact" in str(s.get("uses", "")) for s in steps))
        win = (ROOT / ".github" / "workflows" / "windows.yml").read_text(encoding="utf-8")
        for needle in ("windows-latest", "pyinstaller xauai.spec", "--selftest", "requirements-pc.txt", "installer.iss"):
            self.assertIn(needle, win)

    def test_requirements_cover_imports(self):
        req = (ROOT / "requirements-pc.txt").read_text(encoding="utf-8").lower()
        for pkg in ("metatrader5", "pyside6", "scikit-learn", "pandas", "numpy", "matplotlib", "reportlab", "openpyxl", "pillow", "pyinstaller"):
            self.assertIn(pkg, req)


class TestPairingParse(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_pairing("  http://1.2.3.4:8765|abc \n"), ("http://1.2.3.4:8765", "abc"))
        self.assertEqual(parse_pairing("http://x:1", "tok"), ("http://x:1", "tok"))
        self.assertEqual(parse_pairing("a|b|c"), ("a", "b|c"))
        self.assertEqual(parse_pairing("", ""), ("", ""))


if __name__ == "__main__":
    unittest.main()
