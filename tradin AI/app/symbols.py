"""Desteklenen semboller. Yeni sembol (örn. NAS100) = buraya bir kayıt.
Gerçek değerler (contract_size, point, lot adımı) çalışma anında MT5 symbol_info'dan okunmalı;
buradakiler varsayılan/sentetik test içindir."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SymbolSpec:
    name: str
    contract_size: float          # 1 lot = kaç birim
    point: float                  # MT5 point (en küçük adım)
    digits: int
    news_currencies: tuple        # varsayılan haber para birimleri
    synthetic_base: float         # sadece sentetik test
    synthetic_vol: float          # dakika başı sigma (sentetik)
    synthetic_spread: tuple       # (min, max) point (sentetik)


SPECS: dict[str, SymbolSpec] = {
    "XAUUSD": SymbolSpec("XAUUSD", 100.0, 0.01, 2, ("USD",), 1800.0, 1.2e-4, (15, 40)),
    "EURUSD": SymbolSpec("EURUSD", 100_000.0, 0.00001, 5, ("USD", "EUR"), 1.10, 4.0e-5, (5, 20)),
}


def get_spec(name: str) -> SymbolSpec:
    try:
        return SPECS[name]
    except KeyError:
        raise ValueError(f"desteklenmeyen sembol: {name!r}") from None
