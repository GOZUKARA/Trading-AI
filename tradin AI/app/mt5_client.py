"""MetaTrader5 bağlantısı ve veri çekme. MT5 modülü enjekte edilebilir (test)."""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from .timeutil import BrokerClock
from .timeframes import OHLC_COLS, TF_MINUTES, empty_frame, validate_tf

CHUNK_BARS = 40_000
_TF_ATTR = {"1m": "TIMEFRAME_M1", "5m": "TIMEFRAME_M5", "15m": "TIMEFRAME_M15",
            "30m": "TIMEFRAME_M30", "1H": "TIMEFRAME_H1", "2H": "TIMEFRAME_H2", "4H": "TIMEFRAME_H4"}


class Mt5Error(RuntimeError):
    pass


def _utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        raise ValueError("tarih UTC tz-aware olmalı")
    return dt.astimezone(timezone.utc)


class Mt5Provider:
    def __init__(self, module=None, offset_hours: float = 0.0, clock: BrokerClock | None = None) -> None:
        if module is None:
            try:
                import MetaTrader5 as module  # type: ignore
            except ImportError as e:
                raise Mt5Error("MetaTrader5 paketi yok (yalnızca Windows)") from e
        self.mt5 = module
        self.clock = clock or BrokerClock(float(offset_hours), us_dst=False)
        self.account: dict | None = None
        self.symbols: tuple = ()

    def _err(self, what: str) -> Mt5Error:
        # Şifre/oturum bilgisi mesaja KONMAZ.
        return Mt5Error(f"{what}: {self.mt5.last_error()}")

    def connect(self, symbols="XAUUSD", server: str = "", login: int = 0,
                password: str = "", path: str = "", use_active: bool = True) -> dict:
        kw = {"path": path} if path else {}
        if use_active:
            ok = self.mt5.initialize(**kw)
        else:
            if not (server and login and password):
                raise Mt5Error("sunucu, hesap ve şifre gerekli")
            ok = self.mt5.initialize(login=int(login), password=password, server=server, **kw)
        if not ok:
            raise self._err("MT5 başlatılamadı")
        names = (symbols,) if isinstance(symbols, str) else tuple(symbols)
        for sym in names:
            if not self.mt5.symbol_select(sym, True):
                self.mt5.shutdown()
                raise self._err(f"{sym} seçilemedi")
        info = self.mt5.account_info()
        if info is None:
            self.mt5.shutdown()
            raise self._err("hesap bilgisi alınamadı")
        demo_code = getattr(self.mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
        self.symbols = names
        self.account = {"login": info.login, "server": info.server, "leverage": info.leverage,
                        "balance": info.balance, "is_demo": info.trade_mode == demo_code}
        return self.account

    def symbol_limits(self, symbol: str):
        """Gerçek lot/kontrat/point değerleri (broker'a özgü)."""
        from .risk import SymbolLimits
        info = self.mt5.symbol_info(symbol)
        if info is None:
            raise self._err(f"{symbol} bilgisi alınamadı")
        return SymbolLimits.from_mt5(info, symbol)

    def margin_per_lot(self, symbol: str, side: int, price: float) -> float | None:
        """Broker'ın hesapladığı 1 lot marjini (hesap para birimi). Alınamazsa None."""
        t = self.mt5.ORDER_TYPE_BUY if side == 1 else self.mt5.ORDER_TYPE_SELL
        m = self.mt5.order_calc_margin(t, symbol, 1.0, float(price))
        return float(m) if m else None

    def account_snapshot(self) -> dict:
        """Canlı bakiye/özkaynak/serbest marjin."""
        info = self.mt5.account_info()
        if info is None:
            raise self._err("hesap bilgisi alınamadı")
        return {"balance": float(info.balance), "equity": float(getattr(info, "equity", info.balance)),
                "margin_free": float(getattr(info, "margin_free", 0.0)), "leverage": info.leverage,
                "is_demo": info.trade_mode == getattr(self.mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)}

    def disconnect(self) -> None:
        self.mt5.shutdown()
        self.account = None

    def detect_server_offset(self, symbol: str = "XAUUSD", now: float | None = None) -> float | None:
        """Broker saat farkı tahmini. Piyasa kapalıysa None. Kullanıcıya onaylatılmalı."""
        tick = self.mt5.symbol_info_tick(symbol)
        if tick is None or not getattr(tick, "time", 0):
            return None
        diff_h = (tick.time - (now if now is not None else time.time())) / 3600
        off = round(diff_h * 2) / 2
        if abs(diff_h - off) > 0.05 or not -12 <= off <= 14:
            return None
        return off

    def fetch(self, symbol: str, tf: str, start: datetime, end: datetime,
              now: datetime | None = None) -> pd.DataFrame:
        if self.account is None:
            raise Mt5Error("bağlı değil")
        m = validate_tf(tf)
        start, end = _utc(start), _utc(end)
        if end <= start:
            return empty_frame()
        step = timedelta(minutes=m * CHUNK_BARS)
        frames, cur = [], start
        while cur < end:
            nxt = min(cur + step, end)
            arr = self.mt5.copy_rates_range(symbol, getattr(self.mt5, _TF_ATTR[tf]),
                                            self.clock.from_utc(cur).to_pydatetime(), self.clock.from_utc(nxt).to_pydatetime())
            if arr is None:
                raise self._err("veri alınamadı")
            if len(arr):
                frames.append(pd.DataFrame(arr))
            cur = nxt
        if not frames:
            return empty_frame()
        df = pd.concat(frames, ignore_index=True)
        df["time"] = self.clock.to_utc(pd.to_datetime(df["time"], unit="s", utc=True))
        df = df[OHLC_COLS].drop_duplicates("time", keep="last").sort_values("time")
        now = _utc(now) if now else datetime.now(timezone.utc)
        df = df[df["time"] + pd.Timedelta(minutes=m) <= now]   # oluşan bar atılır
        return df.reset_index(drop=True)
