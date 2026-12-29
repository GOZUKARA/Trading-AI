"""KÖPRÜ SUNUCUSU: MT5'in çalıştığı makinede (Windows PC veya VPS) çalışır; telefon uygulaması buna bağlanır.
Telefon yalnızca ekran/kumandadır: veri çekme, eğitim, analiz, rapor burada yapılır. MT5 şifresi telefona/ağa HİÇ gitmez.
Güvenlik: Bearer token (sabit zamanlı karşılaştırma), IP başına başarısız deneme kilidi, istek boyutu sınırı, dosya adı beyaz listesi,
emir gönderme uç noktası YOK. Açık internete doğrudan açmayın: Tailscale/VPN kullanın.
Kullanım:  python server.py                 (açık MT5 terminaline bağlanır)
           python server.py --login 123 --mt5-server Demo-Server   (şifreyi bu pencerede sorar)"""
from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import re
import ipaddress
import secrets
import socket
import threading
import time
from dataclasses import asdict, is_dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from app.controller import AppController, ControllerError
from app.symbols import SPECS
from app.train import TrainingCancelled

log = logging.getLogger("xauai.server")
VERSION = "0.1"
MAX_BODY = 10_000
FILE_KINDS = {"charts": ("png",), "analiz": ("gif", "png"), "raporlar": ("pdf", "xlsx")}
_NAME = re.compile(r"^[A-Za-z0-9_.\-]{1,120}$")
MAX_FAILS, LOCK_SECS = 8, 60


def jsonable(o):
    """numpy/pandas/dataclass -> JSON güvenli (NaN/inf -> null)."""
    if is_dataclass(o) and not isinstance(o, type):
        return jsonable(asdict(o))
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(x) for x in o]
    if o is pd.NaT:
        return None
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return o.name
    return o


class Api:
    """HTTP'den bağımsız mantık (test edilebilir): handle(...) -> (durum, içerik tipi, bayt)."""

    def __init__(self, ctrl: AppController, token: str) -> None:
        if len(token) < 16:
            raise ValueError("token en az 16 karakter olmalı")
        self.ctrl, self.token = ctrl, token
        self.lock = ctrl.op_lock                        # ekranla ORTAK kilit: tek ağır işlem
        self.jlock = threading.Lock()
        self.job = {"id": 0, "state": "idle", "stage": "", "progress": 0.0, "report": "", "error": "", "cancel": False}
        self.fails: dict[str, list] = {}
        self.dirs = {k: ctrl.dir / k for k in FILE_KINDS}

    # ---------- yardımcılar ----------
    @staticmethod
    def _resp(status: int, obj) -> tuple:
        return status, "application/json; charset=utf-8", json.dumps(jsonable(obj), ensure_ascii=False).encode("utf-8")

    def _err(self, status: int, msg: str) -> tuple:
        return self._resp(status, {"hata": msg})

    def _authorized(self, headers: dict, query: dict, ip: str, allow_query: bool) -> tuple[bool, tuple | None]:
        now = time.time()
        cnt, until = self.fails.get(ip, [0, 0.0])
        if until > now:
            return False, self._err(429, "Çok fazla hatalı deneme; biraz bekleyin")
        h = headers.get("authorization", "")
        given = h[7:] if h.lower().startswith("bearer ") else (query.get("t", [""])[0] if allow_query else "")
        if given and hmac.compare_digest(given.encode(), self.token.encode()):
            self.fails.pop(ip, None)
            return True, None
        cnt += 1
        self.fails[ip] = [cnt, now + LOCK_SECS if cnt >= MAX_FAILS else 0.0]
        time.sleep(0.2)                                  # kaba kuvveti yavaşlat
        return False, self._err(401, "Yetkisiz: token hatalı")

    def _file_url(self, kind: str, path) -> str | None:
        return f"/files/{kind}/{Path(path).name}" if path else None

    @staticmethod
    def _body(body: bytes) -> dict | None:
        if not body:
            return {}
        try:
            d = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None
        return d if isinstance(d, dict) else None

    def _symbol(self, d: dict) -> str | None:
        s = d.get("symbol")
        return s if isinstance(s, str) and s in SPECS else None

    # ---------- ana yönlendirici ----------
    def handle(self, method: str, path: str, query: dict, body: bytes, headers: dict, ip: str = "-") -> tuple:
        headers = {k.lower(): v for k, v in headers.items()}
        if len(body) > MAX_BODY:
            return self._err(413, "İstek çok büyük")
        is_file = path.startswith("/files/")
        ok, err = self._authorized(headers, query, ip, allow_query=is_file)
        if not ok:
            return err
        routes = {("GET", "/api/status"): self.status, ("POST", "/api/scan"): self.scan, ("POST", "/api/analyze"): self.analyze,
                  ("POST", "/api/train"): self.train, ("GET", "/api/job"): self.job_status, ("POST", "/api/job/cancel"): self.cancel,
                  ("POST", "/api/report"): self.report}
        if is_file:
            return self.file(method, path)
        fn = routes.get((method, path))
        if fn is None:
            known = {p for _, p in routes}
            return self._err(405 if path in known else 404, "Yöntem desteklenmiyor" if path in known else "Böyle bir uç nokta yok")
        d = self._body(body) if method == "POST" else {}
        if d is None:
            return self._err(400, "Geçersiz JSON")
        try:
            return fn(d)
        except ControllerError as e:
            return self._err(400, str(e))
        except Exception:                                # ayrıntı sızdırma: günlüğe yaz, kullanıcıya sade mesaj
            log.exception("istek hatası %s", path)
            return self._err(500, "Sunucuda beklenmeyen hata (sunucu günlüğüne bakın)")

    # ---------- uç noktalar ----------
    def status(self, _d) -> tuple:
        c = self.ctrl
        with self.jlock:
            job = {k: self.job[k] for k in ("id", "state", "stage", "progress")}
        nf = None
        if c.provider is not None:
            try:
                nf = c.news_filter() is not None
            except Exception:
                nf = False
        return self._resp(200, {"surum": VERSION, "bagli": c.provider is not None,
                                "hesap": ({"demo": c.account.get("is_demo"), "bakiye": c.account.get("balance"), "kaldirac": c.account.get("leverage"),
                                           "no": c.account.get("login")} if c.account else None),
                                "semboller": list(c.cfg.symbols), "saat_farki_onayli": c.cfg.broker_utc_offset_hours is not None,
                                "sampiyon": {s: c.has_champion(s) for s in c.cfg.symbols}, "haber_takvimi_var": nf,
                                "haber_hatasi": c.news_error, "rehber": c.guidance(), "is": job})

    def _busy(self) -> tuple:
        return self._err(409, "Sunucu meşgul (eğitim veya başka bir işlem sürüyor)")

    def scan(self, d) -> tuple:
        sym = self._symbol(d)
        if sym is None:
            return self._err(400, "Geçersiz sembol")
        if not self.lock.acquire(blocking=False):
            return self._busy()
        try:
            r = self.ctrl.scan(sym)
        finally:
            self.lock.release()
        return self._resp(200, {"symbol": sym, "onay": r.approved, "neden": r.reason, "ozet": r.summary,
                                "gorevler": [{"ad": t.name, "durum": t.status, "ayrinti": t.detail} for t in r.tasks],
                                "oneri": r.proposal, "grafik": self._file_url("charts", r.chart), "piyasa_ozeti": r.notes, "rehber": r.guide})

    def analyze(self, d) -> tuple:
        sym = self._symbol(d)
        if sym is None:
            return self._err(400, "Geçersiz sembol")
        if not self.lock.acquire(blocking=False):
            return self._busy()
        try:
            r = self.ctrl.analyze(sym)
        finally:
            self.lock.release()
        idea = r.scene.idea
        return self._resp(200, {"symbol": sym, "ozet": r.summary, "karar": r.scene.verdict, "fikir": asdict(idea) if idea else None,
                                "animasyon": self._file_url("analiz", r.gif), "animasyonlu": r.animated, "piyasa_ozeti": r.notes})

    def train(self, d) -> tuple:
        syms = d["symbols"] if "symbols" in d else list(self.ctrl.cfg.symbols)
        years = d.get("years")
        if not (isinstance(syms, list) and syms and all(isinstance(s, str) and s in SPECS for s in syms)):
            return self._err(400, "Geçersiz sembol listesi")
        if years is not None and not (isinstance(years, int) and not isinstance(years, bool) and 1 <= years <= 10):
            return self._err(400, "years 1-10 arası tam sayı olmalı")
        if not self.lock.acquire(blocking=False):
            return self._busy()
        with self.jlock:
            self.job.update(id=self.job["id"] + 1, state="running", stage="başlıyor", progress=0.0, report="", error="", cancel=False)
            jid = self.job["id"]

        def progress(stage, frac):
            with self.jlock:
                self.job.update(stage=str(stage), progress=float(max(0.0, min(1.0, frac))))

        def work():
            try:
                batch = self.ctrl.train(syms, years, progress=progress, cancel=lambda: self.job["cancel"])
                with self.jlock:
                    self.job.update(state="done", progress=1.0, stage="bitti", report=batch.report_text)
            except TrainingCancelled:
                with self.jlock:
                    self.job.update(state="cancelled", stage="iptal edildi")
            except ControllerError as e:
                with self.jlock:
                    self.job.update(state="failed", error=str(e))
            except Exception:
                log.exception("eğitim hatası")
                with self.jlock:
                    self.job.update(state="failed", error="Eğitimde beklenmeyen hata (sunucu günlüğüne bakın)")
            finally:
                self.lock.release()

        threading.Thread(target=work, daemon=True).start()
        return self._resp(202, {"is_no": jid, "durum": "running"})

    def job_status(self, _d) -> tuple:
        with self.jlock:
            return self._resp(200, {k: v for k, v in self.job.items() if k != "cancel"})

    def cancel(self, _d) -> tuple:
        with self.jlock:
            if self.job["state"] != "running":
                return self._err(409, "Çalışan eğitim yok")
            self.job["cancel"] = True
        return self._resp(200, {"durum": "iptal isteği alındı"})

    def report(self, d) -> tuple:
        sym = self._symbol(d)
        if sym is None:
            return self._err(400, "Geçersiz sembol")
        if not self.lock.acquire(blocking=False):
            return self._busy()
        try:
            pdf, xlsx = self.ctrl.build_report(sym)
        finally:
            self.lock.release()
        return self._resp(200, {"pdf": self._file_url("raporlar", pdf), "xlsx": self._file_url("raporlar", xlsx)})

    def file(self, method: str, path: str) -> tuple:
        if method != "GET":
            return self._err(405, "Yöntem desteklenmiyor")
        parts = path.split("/")                          # ['', 'files', kind, name]
        if len(parts) != 4 or parts[2] not in FILE_KINDS or not _NAME.match(parts[3]):
            return self._err(404, "Dosya yok")
        kind, name = parts[2], parts[3]
        if name.rsplit(".", 1)[-1].lower() not in FILE_KINDS[kind]:
            return self._err(404, "Dosya yok")
        base = self.dirs[kind].resolve()
        p = (base / name).resolve()
        if p.parent != base or not p.is_file():
            return self._err(404, "Dosya yok")
        ctype = {"png": "image/png", "gif": "image/gif", "pdf": "application/pdf",
                 "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}[name.rsplit(".", 1)[-1].lower()]
        return 200, ctype, p.read_bytes()


def make_handler(api: Api):
    class Handler(BaseHTTPRequestHandler):
        server_version = "XauAI"

        def log_message(self, fmt, *args):               # token sızmasın: yol sorgusuz günlüğe
            log.info("%s %s", self.command, urlparse(self.path).path)

        def _serve(self, method: str) -> None:
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                n = 0
            body = self.rfile.read(min(n, MAX_BODY + 1)) if n > 0 else b""
            status, ctype, payload = api.handle(method, u.path, parse_qs(u.query), body, dict(self.headers.items()), self.client_address[0])
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self): self._serve("GET")
        def do_POST(self): self._serve("POST")
    return Handler


def local_addresses() -> list[str]:
    """Bu makinenin IPv4 adresleri; Tailscale (100.64.0.0/10) önce."""
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    ips = {i for i in ips if not i.startswith(("127.", "169.254.", "0."))}
    ts = ipaddress.ip_network("100.64.0.0/10")
    return sorted(ips, key=lambda i: (0 if ipaddress.ip_address(i) in ts else 1, i))


class BridgeServer:
    """Masaüstü uygulamasına gömülü sunucu: arka plan iş parçacığında çalışır."""

    def __init__(self, ctrl: AppController, port: int = 8765, host: str = "0.0.0.0") -> None:
        self.ctrl, self.host, self.port = ctrl, host, port
        self.token = load_or_create_token(ctrl.dir)
        self.api = Api(ctrl, self.token)
        self._srv = self._thread = None

    @property
    def running(self) -> bool:
        return self._srv is not None

    def start(self) -> None:
        if self.running:
            return
        srv = ThreadingHTTPServer((self.host, self.port), make_handler(self.api))      # OSError: port dolu
        self.port = srv.server_address[1]
        self._thread = threading.Thread(target=srv.serve_forever, daemon=True)
        self._srv = srv
        self._thread.start()

    def stop(self) -> None:
        if not self.running:
            return
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(5)
        self._srv = self._thread = None

    def urls(self) -> list[str]:
        return [f"http://{ip}:{self.port}" for ip in local_addresses()]

    def pairing_code(self) -> str:
        """Telefona yapıştırılacak tek satır: adres|token."""
        u = self.urls()
        return f"{u[0] if u else f'http://BILGISAYAR_IP:{self.port}'}|{self.token}"

    def regenerate_token(self) -> str:
        t = secrets.token_urlsafe(24)
        f = self.ctrl.dir / "server_token.txt"
        f.write_text(t)
        try:
            os.chmod(f, 0o600)
        except OSError:
            pass
        self.token = self.api.token = t
        self.api.fails.clear()
        return t


def load_or_create_token(data_dir: Path) -> str:
    f = data_dir / "server_token.txt"
    if f.exists() and len(f.read_text().strip()) >= 16:
        return f.read_text().strip()
    t = secrets.token_urlsafe(24)
    f.write_text(t)
    try:
        os.chmod(f, 0o600)
    except OSError:
        pass
    return t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="XAU AI köprü sunucusu (MT5 makinesinde çalıştırın)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--login", type=int, default=0, help="MT5 hesap no (verilmezse açık terminal kullanılır)")
    ap.add_argument("--mt5-server", default="")
    ap.add_argument("--mt5-path", default="")
    ap.add_argument("--broker-offset", type=float, default=None, help="broker saat farkı (kış, UTC'ye göre; örn. 2)")
    ap.add_argument("--no-dst", action="store_true", help="broker yaz saati kuralı uygulamıyor")
    a = ap.parse_args(argv)
    d = Path(a.data_dir) if a.data_dir else Path(os.environ.get("APPDATA") or Path.home()) / "XauAI"
    d.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=str(d / "xauai_server.log"), level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ctrl = AppController(d)
    try:
        if a.login:
            import getpass
            r = ctrl.connect(server=a.mt5_server, login=a.login, password=getpass.getpass("MT5 şifresi (ekranda görünmez): "),
                             path=a.mt5_path, use_active=False, remember=False)
        else:
            r = ctrl.connect(use_active=True, path=a.mt5_path)
    except ControllerError as e:
        print(f"HATA: {e}")
        return 1
    acc = r["account"]
    print(f"MT5 bağlı: hesap {acc['login']} ({'DEMO' if acc['is_demo'] else 'CANLI'}), bakiye {acc['balance']:,.2f}$")
    if a.broker_offset is not None:
        ctrl.confirm_broker_clock(a.broker_offset, not a.no_dst)
    elif ctrl.cfg.broker_utc_offset_hours is None:
        base = ctrl.suggest_base_offset(r["detected_offset"], not a.no_dst) if r["detected_offset"] is not None else None
        ans = input(f"Broker sunucu saati (kış, UTC'ye göre){f' tahmin: {base:g}' if base is not None else ''} — değeri yazın: ").strip()
        ctrl.confirm_broker_clock(float(ans or base), not a.no_dst)
    token = load_or_create_token(d)
    api = Api(ctrl, token)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(api))
    print(f"\nSunucu hazır: port {a.port}\nTELEFONA GİRİLECEK TOKEN:\n  {token}\n"
          f"Adres: http://<bu-makinenin-Tailscale-veya-yerel-IP'si>:{a.port}\nDurdurmak için Ctrl+C.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
