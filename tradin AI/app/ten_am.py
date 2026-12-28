"""New York (ET) saat yardımcıları. Kaan Ermin 10 AM stratejisi: KURALLAR KULLANICIDAN BEKLENİYOR.
ET = UTC-5 (kış) / UTC-4 (yaz, ABD DST). Strateji uygulaması kurallar gelince yazılacak."""
from __future__ import annotations

from .timeutil import BrokerClock

NY_CLOCK = BrokerClock(base_hours=-5.0, us_dst=True)


def to_ny(x):
    """UTC -> New York duvar saati (UTC etiketli)."""
    return NY_CLOCK.from_utc(x)


def ny_to_utc(x):
    """New York duvar saati (UTC etiketli) -> gerçek UTC."""
    return NY_CLOCK.to_utc(x)


class TenAmStrategy:
    def __init__(self, *a, **k):
        raise NotImplementedError("10 AM kuralları henüz verilmedi")
