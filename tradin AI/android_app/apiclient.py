"""Sunucu istemcisi (yalnızca standart kütüphane: telefonda ek bağımlılık yok). Token hata mesajlarına/günlüğe ASLA yazılmaz."""
from __future__ import annotations

import json
import os
import socket
import ssl
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlparse

MAX_DOWNLOAD = 50 * 1024 * 1024


class ApiError(Exception):
    """Kullanıcıya gösterilecek Türkçe hata."""


def normalize_url(url: str) -> str:
    u = (url or "").strip()
    if not u:
        raise ApiError("Sunucu adresi boş")
    if "://" not in u:
        u = "http://" + u
    p = urlparse(u)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ApiError("Sunucu adresi geçersiz (örn. http://100.64.0.5:8765)")
    try:
        p.port                                        # geçersiz port burada ValueError verir
    except ValueError:
        raise ApiError("Sunucu adresindeki port geçersiz") from None
    return u.rstrip("/")


def parse_pairing(url_text: str, token_text: str = "") -> tuple[str, str]:
    """PC uygulamasının verdiği 'adres|token' kodunu (veya ayrı alanları) ayır."""
    u = (url_text or "").strip()
    if "|" in u:
        a, t = u.split("|", 1)
        return a.strip(), t.strip()
    return u, (token_text or "").strip()


def _ssl_ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


class ApiClient:
    def __init__(self, base_url: str, token: str, timeout: float = 180.0) -> None:
        self.base = normalize_url(base_url)
        if len((token or "").strip()) < 16:
            raise ApiError("Token en az 16 karakter olmalı")
        self.token, self.timeout = token.strip(), timeout

    # --- düşük seviye ---
    def _open(self, method: str, path: str, payload: dict | None = None, timeout: float | None = None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        ctx = _ssl_ctx() if self.base.startswith("https") else None
        try:
            return urllib.request.urlopen(req, timeout=timeout or self.timeout, context=ctx)
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read().decode("utf-8")).get("hata", "")
            except Exception:
                msg = ""
            raise ApiError(msg or f"Sunucu hata verdi (HTTP {e.code})") from None
        except (socket.timeout, TimeoutError):
            raise ApiError("Sunucu zaman aşımı: işlem uzun sürdü veya sunucu yanıt vermiyor") from None
        except urllib.error.URLError as e:
            raise ApiError(f"Sunucuya ulaşılamadı ({getattr(e, 'reason', 'bağlantı hatası')}). Adresi ve ağı (Tailscale/VPN) kontrol edin") from None
        except (ConnectionError, OSError) as e:
            raise ApiError(f"Bağlantı hatası: {e.__class__.__name__}") from None

    def _json(self, method: str, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        with self._open(method, path, payload, timeout) as r:
            raw = r.read(5_000_000)
        try:
            d = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise ApiError("Sunucudan geçersiz yanıt (adres yanlış olabilir)") from None
        if not isinstance(d, dict):
            raise ApiError("Sunucudan geçersiz yanıt")
        return d

    # --- uç noktalar ---
    def status(self) -> dict: return self._json("GET", "/api/status", timeout=15)
    def scan(self, symbol: str) -> dict: return self._json("POST", "/api/scan", {"symbol": symbol})
    def analyze(self, symbol: str) -> dict: return self._json("POST", "/api/analyze", {"symbol": symbol})
    def train(self, symbols=None, years=None) -> dict:
        p = {}
        if symbols:
            p["symbols"] = list(symbols)
        if years:
            p["years"] = int(years)
        return self._json("POST", "/api/train", p, timeout=30)
    def job(self) -> dict: return self._json("GET", "/api/job", timeout=15)
    def cancel(self) -> dict: return self._json("POST", "/api/job/cancel", {}, timeout=15)
    def report(self, symbol: str) -> dict: return self._json("POST", "/api/report", {"symbol": symbol})

    def file_url(self, url_path: str) -> str:
        """Tarayıcıda açmak için (token sorgu parametresi; yalnızca özel ağda kullanın)."""
        return f"{self.base}{url_path}?t={quote(self.token)}"

    def download(self, url_path: str, dest) -> Path:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name("tmp_" + dest.name)
        total = 0
        with self._open("GET", url_path, None, 60) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DOWNLOAD:
                    f.close()
                    os.unlink(tmp)
                    raise ApiError("Dosya çok büyük")
                f.write(chunk)
        os.replace(tmp, dest)
        return dest
