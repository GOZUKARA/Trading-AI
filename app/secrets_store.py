"""MT5 şifresini diske şifreli yazar. Windows'ta DPAPI (kullanıcıya bağlı)."""
from __future__ import annotations

import base64
import os
import sys
from pathlib import Path
from typing import Protocol


class SecretsError(RuntimeError):
    pass


class Backend(Protocol):
    def protect(self, data: bytes) -> bytes: ...
    def unprotect(self, data: bytes) -> bytes: ...


class DpapiBackend:
    """Windows DPAPI, ctypes ile (ek paket yok)."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise SecretsError("DPAPI yalnızca Windows'ta çalışır")

    @staticmethod
    def _call(data: bytes, encrypt: bool) -> bytes:
        import ctypes
        from ctypes import wintypes

        class Blob(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

        buf = ctypes.create_string_buffer(data, len(data))
        inp = Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
        out = Blob()
        fn = ctypes.windll.crypt32.CryptProtectData if encrypt else ctypes.windll.crypt32.CryptUnprotectData
        if not fn(ctypes.byref(inp), None, None, None, None, 0, ctypes.byref(out)):
            raise SecretsError("DPAPI işlemi başarısız")
        try:
            return ctypes.string_at(out.pbData, out.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(out.pbData)

    def protect(self, data: bytes) -> bytes:
        return self._call(data, True)

    def unprotect(self, data: bytes) -> bytes:
        return self._call(data, False)


class SecretsStore:
    def __init__(self, path: Path, backend: Backend | None = None) -> None:
        self.path = Path(path)
        self.backend = backend or DpapiBackend()

    def save(self, secret: str) -> None:
        if not isinstance(secret, str) or not secret:
            raise SecretsError("boş şifre")
        blob = base64.b64encode(self.backend.protect(secret.encode("utf-8")))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_bytes(blob)
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, self.path)

    def load(self) -> str | None:
        if not self.path.exists():
            return None
        try:
            raw = base64.b64decode(self.path.read_bytes(), validate=True)
            return self.backend.unprotect(raw).decode("utf-8")
        except SecretsError:
            raise
        except Exception as e:
            raise SecretsError("şifre okunamadı") from e

    def delete(self) -> None:
        if self.path.exists():
            self.path.unlink()
