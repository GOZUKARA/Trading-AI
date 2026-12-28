import json
import tempfile
import unittest
from pathlib import Path

from app.config import Config, ConfigError, load_config, save_config
from app.secrets_store import SecretsError, SecretsStore


class FakeBackend:
    """SADECE TEST. Gerçek şifreleme değil."""
    def protect(self, d): return bytes(b ^ 0x5A for b in d)
    def unprotect(self, d): return bytes(b ^ 0x5A for b in d)


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def test_roundtrip(self):
        p = save_config(Config(mt5_server="Demo-Server", mt5_login=123, risk_pct=1.0), self.d / "c.json")
        cfg = load_config(p)
        self.assertEqual((cfg.mt5_server, cfg.mt5_login, cfg.risk_pct), ("Demo-Server", 123, 1.0))

    def test_default_when_missing(self):
        cfg = load_config(self.d / "yok.json")
        self.assertFalse(cfg.live_trading_enabled)

    def test_risk_over_cap_rejected(self):
        with self.assertRaises(ConfigError):
            save_config(Config(risk_pct=2.5), self.d / "c.json")
        with self.assertRaises(ConfigError):
            Config(risk_pct=0).validate()

    def test_bad_inputs_rejected(self):
        for bad in (Config(mt5_login=-1), Config(mt5_server="a\nb"),
                    Config(mt5_path="x.txt"), Config(symbols=("EURUSD", "EURUSD")),
                    Config(symbols=("GBPUSD",)), Config(symbols=())):
            with self.assertRaises(ConfigError):
                bad.validate()

    def test_corrupt_file(self):
        p = self.d / "c.json"
        p.write_text("{bozuk", encoding="utf-8")
        with self.assertRaises(ConfigError):
            load_config(p)
        p.write_text("[1,2]", encoding="utf-8")
        with self.assertRaises(ConfigError):
            load_config(p)

    def test_no_password_in_config(self):
        p = save_config(Config(), self.d / "c.json")
        self.assertNotIn("password", json.loads(p.read_text()))


class TestSecrets(unittest.TestCase):
    def setUp(self):
        self.p = Path(tempfile.mkdtemp()) / "s.bin"
        self.s = SecretsStore(self.p, FakeBackend())

    def test_not_plaintext_on_disk(self):
        self.s.save("SuperGizli123")
        self.assertNotIn(b"SuperGizli123", self.p.read_bytes())

    def test_roundtrip(self):
        self.s.save("pw-çğ")
        self.assertEqual(self.s.load(), "pw-çğ")

    def test_missing_and_delete(self):
        self.assertIsNone(self.s.load())
        self.s.save("x"); self.s.delete()
        self.assertIsNone(self.s.load())

    def test_empty_rejected(self):
        with self.assertRaises(SecretsError):
            self.s.save("")

    def test_corrupt_blob(self):
        self.p.write_bytes(b"!!!notbase64!!!")
        with self.assertRaises(SecretsError):
            self.s.load()

    def test_dpapi_refuses_non_windows(self):
        import sys
        if sys.platform != "win32":
            with self.assertRaises(SecretsError):
                SecretsStore(self.p)


if __name__ == "__main__":
    unittest.main()
