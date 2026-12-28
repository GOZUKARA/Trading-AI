"""Model dosyası saklama. pickle güvensizdir: yüklemeden ÖNCE HMAC-SHA256 doğrulanır.
Anahtar rastgele üretilir, SecretsStore (Windows DPAPI) ile saklanır. Anahtarsız biri geçerli dosya üretemez."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import pickle
import re
import secrets
from pathlib import Path

from .secrets_store import SecretsStore

MAGIC = b"XAUM1\n"
_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


class ModelStoreError(RuntimeError):
    pass


class ModelStore:
    def __init__(self, root: Path, secrets_store: SecretsStore) -> None:
        self.root, self.secrets = Path(root), secrets_store

    def _key(self) -> bytes:
        k = self.secrets.load()
        if k is None:
            k = secrets.token_hex(32)
            self.secrets.save(k)
        return bytes.fromhex(k)

    def _path(self, name: str, ext: str) -> Path:
        if not _NAME.match(name):
            raise ModelStoreError(f"geçersiz model adı: {name!r}")
        return self.root / f"{name}{ext}"

    def save(self, name: str, obj, meta: dict | None = None) -> Path:
        data = pickle.dumps(obj, protocol=4)
        mac = hmac.new(self._key(), data, hashlib.sha256).hexdigest().encode()
        self.root.mkdir(parents=True, exist_ok=True)
        path, tmp = self._path(name, ".model"), self._path(name, ".model").with_suffix(".tmp")
        tmp.write_bytes(MAGIC + mac + b"\n" + data)
        os.replace(tmp, path)
        if meta is not None:
            self._path(name, ".json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
        return path

    def load(self, name: str):
        path = self._path(name, ".model")
        if not path.exists():
            raise ModelStoreError("model yok")
        raw = path.read_bytes()
        if not raw.startswith(MAGIC):
            raise ModelStoreError("model biçimi geçersiz")
        body = raw[len(MAGIC):]
        mac, sep, data = body.partition(b"\n")
        good = hmac.new(self._key(), data, hashlib.sha256).hexdigest().encode()
        if not sep or not hmac.compare_digest(mac, good):
            raise ModelStoreError("model bütünlüğü doğrulanamadı (değiştirilmiş olabilir)")
        return pickle.loads(data)          # noqa: S301  (HMAC doğrulandı)

    def meta(self, name: str) -> dict | None:
        p = self._path(name, ".json")
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def exists(self, name: str) -> bool:
        return self._path(name, ".model").exists()
