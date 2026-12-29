"""Ayarlar. Şifre burada TUTULMAZ (bkz. secrets_store)."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, asdict, fields
from pathlib import Path

from . import constants as c


class ConfigError(ValueError):
    pass


def app_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    p = Path(base) / "XauAI"
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class Config:
    mt5_server: str = ""
    mt5_login: int = 0
    mt5_path: str = ""            # boşsa aktif terminale bağlan
    use_active_terminal: bool = True
    risk_pct: float = 0.75
    live_trading_enabled: bool = False   # varsayılan kilitli
    symbols: tuple = c.SYMBOLS
    broker_utc_offset_hours: float | None = None   # KIŞ ofseti. None = belirlenmedi
    broker_us_dst: bool = True                     # yazın +1 saat (ABD DST)
    news_min_importance: int = 3                   # 1 düşük, 2 orta, 3 yüksek
    routine_start_et: str = "08:00"                # günlük hat başlangıcı (New York saati)
    routine_end_et: str = "17:00"                  # günlük hat bitişi (New York saati)
    news_calendar_path: str = ""                   # boş = MT5 Common\Files\xau_news.csv
    animate_analysis: bool = True                  # analiz çiziminde animasyon (kapalıysa tek resim)
    wick_adverse_max: float = 0.5                  # ters fitil oranı bu değerde 'ret mumu' sayılır (0.2-0.9)
    confluence_min_score: int = 3                  # işlem fikri için gereken konfluans skoru (2-4)
    bridge_enabled: bool = True                    # telefon bağlantısı (köprü sunucusu)
    bridge_port: int = 8765
    years_train: int = 2                           # eğitim için çekilecek geçmiş (yıl)
    auto_retrain_days: int = 0                     # 0 = kapalı
    news_currencies: tuple = ("USD", "EUR")

    def validate(self) -> "Config":
        if not (0 < self.risk_pct <= c.MAX_RISK_PCT):
            raise ConfigError(f"risk_pct 0-{c.MAX_RISK_PCT} arası olmalı")
        if not isinstance(self.mt5_login, int) or self.mt5_login < 0:
            raise ConfigError("mt5_login geçersiz")
        if len(self.mt5_server) > 100 or any(ch in self.mt5_server for ch in "\r\n\x00"):
            raise ConfigError("mt5_server geçersiz")
        if self.mt5_path and not self.mt5_path.lower().endswith(".exe"):
            raise ConfigError("mt5_path .exe olmalı")
        o = self.broker_utc_offset_hours
        if o is not None and not (isinstance(o, (int, float)) and -12 <= o <= 14):
            raise ConfigError("broker_utc_offset_hours -12..14 olmalı")
        import re
        for v in (self.routine_start_et, self.routine_end_et):
            if not (isinstance(v, str) and re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", v)):
                raise ConfigError("routine saatleri HH:MM olmalı")
        if self.routine_start_et >= self.routine_end_et:
            raise ConfigError("routine_start_et < routine_end_et olmalı")
        if not isinstance(self.animate_analysis, bool):
            raise ConfigError("animate_analysis bool olmalı")
        if not (isinstance(self.wick_adverse_max, (int, float)) and not isinstance(self.wick_adverse_max, bool) and 0.2 <= self.wick_adverse_max <= 0.9):
            raise ConfigError("wick_adverse_max 0.2-0.9 olmalı")
        if not (isinstance(self.confluence_min_score, int) and not isinstance(self.confluence_min_score, bool) and 2 <= self.confluence_min_score <= 4):
            raise ConfigError("confluence_min_score 2-4 olmalı")
        if not isinstance(self.bridge_enabled, bool):
            raise ConfigError("bridge_enabled bool olmalı")
        if not (isinstance(self.bridge_port, int) and not isinstance(self.bridge_port, bool) and 1024 <= self.bridge_port <= 65535):
            raise ConfigError("bridge_port 1024-65535 olmalı")
        if not (isinstance(self.years_train, int) and 1 <= self.years_train <= 10):
            raise ConfigError("years_train 1-10 olmalı")
        if not (isinstance(self.auto_retrain_days, int) and 0 <= self.auto_retrain_days <= 90):
            raise ConfigError("auto_retrain_days 0-90 olmalı")
        if not isinstance(self.news_calendar_path, str) or (self.news_calendar_path and not self.news_calendar_path.lower().endswith(".csv")):
            raise ConfigError("news_calendar_path .csv olmalı")
        if not isinstance(self.broker_us_dst, bool):
            raise ConfigError("broker_us_dst bool olmalı")
        if self.news_min_importance not in (1, 2, 3):
            raise ConfigError("news_min_importance 1-3 olmalı")
        if not self.news_currencies or any(not (isinstance(x, str) and len(x) == 3 and x.isupper()) for x in self.news_currencies):
            raise ConfigError("news_currencies geçersiz")
        from .symbols import SPECS
        if (not self.symbols or len(set(self.symbols)) != len(self.symbols)
                or any(x not in SPECS for x in self.symbols)):
            raise ConfigError("symbols geçersiz (desteklenen: %s)" % ", ".join(SPECS))
        return self


    def clock(self):
        from .timeutil import BrokerClock
        if self.broker_utc_offset_hours is None:
            raise ConfigError("broker saat farkı belirlenmedi")
        return BrokerClock(float(self.broker_utc_offset_hours), self.broker_us_dst)


def save_config(cfg: Config, path: Path | None = None) -> Path:
    cfg.validate()
    path = Path(path) if path else app_dir() / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, indent=2)
        os.replace(tmp, path)       # atomik yazım
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def load_config(path: Path | None = None) -> Config:
    path = Path(path) if path else app_dir() / "config.json"
    if not path.exists():
        return Config()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigError("bozuk ayar dosyası")
        known = {f.name for f in fields(Config)}
        cfg = Config(**{k: (tuple(v) if k in ("news_currencies", "symbols") and isinstance(v, list) else v)
                            for k, v in raw.items() if k in known})
        return cfg.validate()
    except (json.JSONDecodeError, TypeError) as e:
        raise ConfigError(f"ayar okunamadı: {e}") from e
