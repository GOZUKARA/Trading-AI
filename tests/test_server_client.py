import json
import os
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import server
from android_app import apiclient
from android_app.apiclient import ApiClient, ApiError, normalize_url
from android_app.viewmodel import format_analysis, format_job, format_scan, format_status, format_tasks
from app.controller import ControllerError, TrainBatch
from app.train import TrainingCancelled
from tests.test_controller import NOW, DummyModel, calendar, connected

TOKEN = "t" * 8 + "OKENsecret1234567"


def call(api, method, path, payload=None, token=TOKEN, query=None, ip="9.9.9.9", raw=None):
    body = raw if raw is not None else (json.dumps(payload).encode() if payload is not None else b"")
    h = {"Authorization": f"Bearer {token}"} if token else {}
    st, ct, data = api.handle(method, path, query or {}, body, h, ip)
    return st, (json.loads(data) if ct.startswith("application/json") else data)


class Base(unittest.TestCase):
    def setUp(self):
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
        self.api = server.Api(self.c, TOKEN)


class TestAuth(Base):
    def test_token_rules(self):
        self.assertEqual(call(self.api, "GET", "/api/status", token=None)[0], 401)
        self.assertEqual(call(self.api, "GET", "/api/status", token="yanlis")[0], 401)
        self.assertEqual(call(self.api, "GET", "/api/status")[0], 200)
        st, _, _ = self.api.handle("GET", "/api/status", {}, b"", {"authorization": f"bearer {TOKEN}"}, "1.1.1.1")
        self.assertEqual(st, 200)
        # sorgu parametresiyle token YALNIZCA dosyalarda geçerli
        self.assertEqual(self.api.handle("GET", "/api/status", {"t": [TOKEN]}, b"", {}, "1.1.1.1")[0], 401)
        with self.assertRaises(ValueError):
            server.Api(self.c, "kisa")

    def test_lockout_and_reset(self):
        for _ in range(3):
            call(self.api, "GET", "/api/status", token="x", ip="5.5.5.5")
        self.assertEqual(call(self.api, "GET", "/api/status", ip="5.5.5.5")[0], 200)       # başarı sayacı sıfırlar
        self.assertNotIn("5.5.5.5", self.api.fails)
        for _ in range(server.MAX_FAILS):
            call(self.api, "GET", "/api/status", token="x", ip="6.6.6.6")
        st, body = call(self.api, "GET", "/api/status", ip="6.6.6.6")                       # doğru token bile kilitli
        self.assertEqual(st, 429)
        self.assertEqual(call(self.api, "GET", "/api/status", ip="7.7.7.7")[0], 200)        # başka IP etkilenmez


class TestEndpoints(Base):
    def test_status(self):
        st, d = call(self.api, "GET", "/api/status")
        self.assertEqual(st, 200)
        self.assertTrue(d["bagli"] and d["hesap"]["demo"] and d["saat_farki_onayli"] and d["haber_takvimi_var"])
        self.assertEqual(d["sampiyon"], {"XAUUSD": True, "EURUSD": False})
        self.assertEqual(d["is"]["state"], "idle")
        self.assertNotIn(TOKEN, json.dumps(d))

    def test_scan_and_file_download(self):
        st, d = call(self.api, "POST", "/api/scan", {"symbol": "XAUUSD"})
        self.assertEqual(st, 200)
        self.assertEqual(len(d["gorevler"]), 6)
        self.assertTrue(d["onay"], d["neden"])
        o = d["oneri"]
        self.assertTrue(all(np.isfinite(o[k]) for k in ("entry", "sl", "tp", "lots")))
        self.assertIsInstance(o["entry_time"], str)
        self.assertTrue(d["grafik"].startswith("/files/charts/"))
        st, png = self.api.handle("GET", d["grafik"], {"t": [TOKEN]}, b"", {}, "2.2.2.2")[0::2]
        self.assertEqual((st, png[:4]), (200, b"\x89PNG"))
        self.assertEqual(self.api.handle("GET", d["grafik"], {}, b"", {}, "2.2.2.2")[0], 401)

    def test_analyze(self):
        st, d = call(self.api, "POST", "/api/analyze", {"symbol": "XAUUSD"})
        self.assertEqual(st, 200)
        self.assertEqual(d["fikir"]["side"], 1)
        self.assertTrue(d["fikir"]["tradable"] and d["fikir"]["lots"] > 0)
        self.assertIn("LONG", d["ozet"])
        s2, gif = self.api.handle("GET", d["animasyon"], {"t": [TOKEN]}, b"", {}, "3.3.3.3")[0::2]
        self.assertEqual((s2, gif[:4]), (200, b"GIF8"))

    def test_bad_requests(self):
        self.assertEqual(call(self.api, "POST", "/api/scan", {"symbol": "GBPUSD"})[0], 400)
        self.assertEqual(call(self.api, "POST", "/api/scan", {})[0], 400)
        self.assertEqual(call(self.api, "POST", "/api/scan", raw=b"{bozuk")[0], 400)
        self.assertEqual(call(self.api, "POST", "/api/scan", raw=b"[1,2]")[0], 400)
        self.assertEqual(call(self.api, "POST", "/api/scan", raw=b"x" * (server.MAX_BODY + 1))[0], 413)
        self.assertEqual(call(self.api, "GET", "/api/yok")[0], 404)
        self.assertEqual(call(self.api, "GET", "/api/scan")[0], 405)
        self.assertEqual(call(self.api, "POST", "/api/status")[0], 405)

    def test_error_mapping_does_not_leak(self):
        def boom(sym, **k): raise ControllerError("Önce MT5'e bağlanın")
        self.c.scan = boom
        st, d = call(self.api, "POST", "/api/scan", {"symbol": "XAUUSD"})
        self.assertEqual((st, d["hata"]), (400, "Önce MT5'e bağlanın"))
        def crash(sym, **k): raise RuntimeError("DB parolası=abc123 /home/x")
        self.c.scan = crash
        st, d = call(self.api, "POST", "/api/scan", {"symbol": "XAUUSD"})
        self.assertEqual(st, 500)
        self.assertNotIn("abc123", json.dumps(d))
        self.assertTrue(self.api.lock.acquire(blocking=False))                           # kilit sızdırılmadı
        self.api.lock.release()

    def test_report_endpoint(self):
        d = self.c.dir / "raporlar"
        d.mkdir(exist_ok=True)
        (d / "rapor_x.pdf").write_bytes(b"%PDF-1.4 test")
        (d / "rapor_x.xlsx").write_bytes(b"PK test")
        self.c.build_report = lambda s, **k: (d / "rapor_x.pdf", d / "rapor_x.xlsx")
        st, r = call(self.api, "POST", "/api/report", {"symbol": "EURUSD"})
        self.assertEqual((st, r["pdf"], r["xlsx"]), (200, "/files/raporlar/rapor_x.pdf", "/files/raporlar/rapor_x.xlsx"))
        s2, ct, b = self.api.handle("GET", r["pdf"], {"t": [TOKEN]}, b"", {}, "4.4.4.4")
        self.assertEqual((s2, ct, b[:5]), (200, "application/pdf", b"%PDF-"))
        def no_train(s, **k): raise ControllerError("Rapor için önce bu sembolü eğitin")
        self.c.build_report = no_train
        self.assertIn("eğitin", call(self.api, "POST", "/api/report", {"symbol": "EURUSD"})[1]["hata"])


class TestFileSafety(Base):
    def get(self, path):
        return self.api.handle("GET", path, {"t": [TOKEN]}, b"", {}, "8.8.8.8")[0]

    def test_traversal_and_whitelist(self):
        (self.c.dir / "charts").mkdir(exist_ok=True)
        (self.c.dir / "charts" / "ok.png").write_bytes(b"\x89PNG")
        (self.c.dir / "charts" / "ok.gif").write_bytes(b"GIF8")
        self.assertEqual(self.get("/files/charts/ok.png"), 200)
        for bad in ("/files/charts/../config.json", "/files/charts/..%2fconfig.json", "/files/charts/%2e%2e", "/files/charts/ok.gif",
                    "/files/models/x.model", "/files/charts/.png", "/files/charts/a/b.png", "/files/charts/", "/files/charts/ok.png/x",
                    "/files/charts/config.json", "/files/charts/a b.png"):
            self.assertEqual(self.get(bad), 404, bad)
        self.assertEqual(self.api.handle("POST", "/files/charts/ok.png", {"t": [TOKEN]}, b"", {}, "8.8.8.8")[0], 405)

    def test_symlink_escape_blocked(self):
        d = self.c.dir / "charts"
        d.mkdir(exist_ok=True)
        secret = Path(self.tmp) / "gizli.png"
        secret.write_bytes(b"SECRET")
        try:
            os.symlink(secret, d / "link.png")
        except OSError:
            self.skipTest("sembolik bağ yok")
        self.assertEqual(self.get("/files/charts/link.png"), 404)


class TestTrainJob(Base):
    def wait(self, state, timeout=6.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            d = call(self.api, "GET", "/api/job")[1]
            if d["state"] == state:
                return d
            time.sleep(0.02)
        self.fail(f"iş '{state}' durumuna gelmedi: {d}")

    def test_job_completes_with_progress_and_report(self):
        def fake(symbols, years, progress=None, cancel=None, **k):
            self.seen = (symbols, years)
            progress("EURUSD: veri 5m", 0.2)
            progress("EURUSD: bitti", 1.0)
            return TrainBatch(report_text="RAPOR")
        self.c.train = fake
        st, d = call(self.api, "POST", "/api/train", {"years": 3})
        self.assertEqual((st, d["is_no"]), (202, 1))
        j = self.wait("done")
        self.assertEqual((j["report"], j["progress"], j["stage"]), ("RAPOR", 1.0, "bitti"))
        self.assertEqual(self.seen, (["XAUUSD", "EURUSD"], 3))
        self.assertEqual(call(self.api, "POST", "/api/scan", {"symbol": "XAUUSD"})[0], 200)      # kilit bırakıldı

    def test_busy_cancel_and_recover(self):
        go = threading.Event()

        def slow(symbols, years, progress=None, cancel=None, **k):
            progress("çalışıyor", 0.4)
            while not cancel():
                if go.wait(0.01):
                    break
            if cancel():
                raise TrainingCancelled()
            return TrainBatch(report_text="x")
        self.c.train = slow
        self.assertEqual(call(self.api, "POST", "/api/train", {})[0], 202)
        j = self.wait("running")
        self.assertEqual(call(self.api, "POST", "/api/train", {})[0], 409)
        self.assertEqual(call(self.api, "POST", "/api/scan", {"symbol": "XAUUSD"})[0], 409)
        self.assertEqual(call(self.api, "POST", "/api/analyze", {"symbol": "XAUUSD"})[0], 409)
        self.assertEqual(call(self.api, "POST", "/api/report", {"symbol": "XAUUSD"})[0], 409)
        self.assertEqual(call(self.api, "GET", "/api/status")[0], 200)                       # durum sorgusu bloklanmaz
        self.assertEqual(call(self.api, "POST", "/api/job/cancel", {})[0], 200)
        self.wait("cancelled")
        self.assertEqual(call(self.api, "POST", "/api/job/cancel", {})[0], 409)              # çalışan iş yok
        self.assertEqual(call(self.api, "POST", "/api/scan", {"symbol": "XAUUSD"})[0], 200)

    def test_failures_and_validation(self):
        def bad(symbols, years, progress=None, cancel=None, **k): raise ControllerError("EURUSD 5m verisi alınamadı: x")
        self.c.train = bad
        call(self.api, "POST", "/api/train", {})
        self.assertIn("alınamadı", self.wait("failed")["error"])
        def crash(symbols, years, progress=None, cancel=None, **k): raise RuntimeError("gizli ayrıntı")
        self.c.train = crash
        call(self.api, "POST", "/api/train", {})
        j = self.wait("failed")
        self.assertNotIn("gizli", j["error"])
        for payload in ({"years": 0}, {"years": 11}, {"years": "2"}, {"years": True}, {"symbols": []}, {"symbols": ["GBPUSD"]}, {"symbols": "XAUUSD"}):
            self.assertEqual(call(self.api, "POST", "/api/train", payload)[0], 400, payload)


class TestJsonable(unittest.TestCase):
    def test_conversions(self):
        o = server.jsonable({"a": np.float64("nan"), "b": np.int64(3), "c": pd.Timestamp("2024-01-02 03:04", tz="UTC"), "d": [np.bool_(True), float("inf")],
                             "e": Path("/x/y.png"), "f": pd.NaT})
        self.assertEqual(o, {"a": None, "b": 3, "c": "2024-01-02T03:04:00+00:00", "d": [True, None], "e": "y.png", "f": None})
        json.dumps(o, allow_nan=False)


class TestClientOverSocket(Base):
    def setUp(self):
        super().setUp()
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(self.api))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.cl = ApiClient(self.url, TOKEN, timeout=60)

    def test_end_to_end(self):
        st = self.cl.status()
        self.assertTrue(st["bagli"])
        r = self.cl.scan("XAUUSD")
        self.assertTrue(r["onay"])
        dest = Path(self.tmp) / "cache" / "g.png"
        self.cl.download(r["grafik"], dest)
        self.assertEqual(dest.read_bytes()[:4], b"\x89PNG")
        a = self.cl.analyze("XAUUSD")
        gif = self.cl.download(a["animasyon"], Path(self.tmp) / "cache" / "a.gif")
        self.assertEqual(gif.read_bytes()[:4], b"GIF8")
        self.assertFalse(list((Path(self.tmp) / "cache").glob("tmp_*")))
        txt = format_status(st) + format_scan(r) + format_analysis(a)
        self.assertIn("DEMO", txt)
        self.assertIn("[TAMAM] 1. Grafik tara", txt)

    def test_wrong_token_and_unreachable_do_not_leak_token(self):
        bad = ApiClient(self.url, "z" * 24)
        with self.assertRaises(ApiError) as cx:
            bad.status()
        self.assertIn("token hatalı", str(cx.exception))
        self.assertNotIn("z" * 24, str(cx.exception))
        dead = ApiClient("http://127.0.0.1:9", TOKEN, timeout=3)
        with self.assertRaises(ApiError) as cx:
            dead.status()
        self.assertIn("ulaşılamadı", str(cx.exception))
        self.assertNotIn(TOKEN, str(cx.exception))

    def test_job_via_client_and_busy_message(self):
        go = threading.Event()
        def slow(symbols, years, progress=None, cancel=None, **k):
            progress("x", 0.5)
            while not cancel() and not go.wait(0.01):
                pass
            if cancel():
                raise TrainingCancelled()
            return TrainBatch(report_text="R")
        self.c.train = slow
        self.assertEqual(self.cl.train(["XAUUSD"], 2)["durum"], "running")
        with self.assertRaises(ApiError) as cx:
            self.cl.scan("XAUUSD")
        self.assertIn("meşgul", str(cx.exception))
        self.assertEqual(self.cl.job()["state"], "running")
        self.cl.cancel()
        t0 = time.time()
        while self.cl.job()["state"] == "running" and time.time() - t0 < 5:
            time.sleep(0.02)
        self.assertEqual(format_job(self.cl.job()), "Eğitim iptal edildi.")

    def test_download_limit_and_log_has_no_token(self):
        with mock.patch.object(apiclient, "MAX_DOWNLOAD", 3):
            (self.c.dir / "charts").mkdir(exist_ok=True)
            (self.c.dir / "charts" / "b.png").write_bytes(b"\x89PNG" * 10)
            with self.assertRaises(ApiError):
                self.cl.download("/files/charts/b.png", Path(self.tmp) / "d" / "b.png")
            self.assertEqual(list((Path(self.tmp) / "d").glob("*")), [])
        with self.assertLogs("xauai.server", level="INFO") as lg:
            urllib_url = self.cl.file_url("/files/charts/b.png")
            import urllib.request
            urllib.request.urlopen(urllib_url, timeout=10).read()
        self.assertTrue(all(TOKEN not in line for line in lg.output))
        self.assertTrue(urllib_url.endswith("?t=" + TOKEN))


class TestClientHelpers(unittest.TestCase):
    def test_url_and_token(self):
        self.assertEqual(normalize_url("100.64.0.5:8765/"), "http://100.64.0.5:8765")
        self.assertEqual(normalize_url(" https://x.ts.net "), "https://x.ts.net")
        for bad in ("", "  ", "ftp://x", "http://", "file:///etc/passwd"):
            with self.assertRaises(ApiError):
                normalize_url(bad)
        with self.assertRaises(ApiError):
            ApiClient("http://x:1", "kisa")

    def test_viewmodel(self):
        self.assertIn("MT5 bağlı değil", format_status({"hesap": None, "sampiyon": {}, "saat_farki_onayli": False, "haber_takvimi_var": False}))
        self.assertIn("haber takvimi yok", format_status({"hesap": None, "sampiyon": {}, "saat_farki_onayli": True, "haber_takvimi_var": False}))
        self.assertEqual(format_tasks([{"durum": "veto", "ad": "2. Haber oku", "ayrinti": "NFP"}]), "[DURDU] 2. Haber oku: NFP")
        self.assertTrue(format_scan({"onay": False, "neden": "sinyal yok", "gorevler": []}).startswith("ÖNERİ YOK: sinyal yok"))
        self.assertIn("%40", format_job({"state": "running", "stage": "a", "progress": 0.4}))
        self.assertIn("başarısız: x", format_job({"state": "failed", "error": "x"}))


if __name__ == "__main__":
    unittest.main()
