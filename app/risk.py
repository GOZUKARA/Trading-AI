"""Risk motoru. Kural: SL/TP zorunlu, işlem başı risk <= %2 (hedef %0.75-1), kaldıraç/marjin, günlük limit.
Lot HER ZAMAN aşağı yuvarlanır (risk hedefi aşılmaz). Hesap para birimi USD, her iki sembol USD-kotalı.
Zarar/lot = (|giriş-SL| + kayma) * kontrat + komisyon. Marjin/lot = kontrat * fiyat / kaldıraç."""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from datetime import timedelta

import pandas as pd

from . import constants as c
from .symbols import SymbolSpec
from .ten_am import to_ny

MIN_HOLD = timedelta(seconds=c.MIN_TRADE_SECONDS)


@dataclass(frozen=True)
class SymbolLimits:
    name: str
    contract_size: float
    point: float
    volume_min: float = 0.01
    volume_step: float = 0.01
    volume_max: float = 100.0
    stops_level_points: float = 0.0

    @classmethod
    def from_spec(cls, spec: SymbolSpec, **kw) -> "SymbolLimits":
        return cls(spec.name, spec.contract_size, spec.point, **kw)

    @classmethod
    def from_mt5(cls, info, name: str) -> "SymbolLimits":
        return cls(name, float(info.trade_contract_size), float(info.point), float(info.volume_min),
                   float(info.volume_step), float(info.volume_max), float(info.trade_stops_level))


@dataclass
class RiskLimits:
    leverage: float = c.LEVERAGE
    max_risk_pct: float = c.MAX_RISK_PCT
    target_min_pct: float = c.TARGET_RISK_MIN_PCT
    target_max_pct: float = c.TARGET_RISK_MAX_PCT
    max_daily_loss_pct: float = 3.0        # VARSAYIM (kullanıcı vermedi)
    max_open_risk_pct: float = 3.0         # VARSAYIM
    max_open_positions: int = 2            # VARSAYIM
    max_margin_usage_pct: float = 50.0     # VARSAYIM
    min_rr: float = 1.0                    # VARSAYIM
    slip_points: float = 0.0
    commission_per_lot: float = 0.0        # USD, gidiş-dönüş

    def validate(self) -> "RiskLimits":
        if not (0 < self.target_min_pct <= self.target_max_pct <= self.max_risk_pct <= c.MAX_RISK_PCT):
            raise ValueError("risk yüzdeleri tutarsız (hedef <= tavan <= %2)")
        if self.leverage <= 0 or self.max_open_positions < 1 or not (0 < self.max_margin_usage_pct <= 100):
            raise ValueError("risk limitleri geçersiz")
        return self


@dataclass
class Position:
    pos_id: str
    symbol: str
    side: int
    lots: float
    risk_usd: float
    margin_usd: float
    open_time: pd.Timestamp


@dataclass
class RiskDecision:
    approved: bool
    lots: float = 0.0
    risk_usd: float = 0.0
    risk_pct: float = 0.0
    margin_usd: float = 0.0
    rr: float = 0.0
    above_target: bool = False
    reasons: list = field(default_factory=list)     # ret nedenleri
    notes: list = field(default_factory=list)       # küçültme/uyarı


def _num(x) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and math.isfinite(x)


def risk_pct_for_confidence(conf: float, lim: RiskLimits, lo_conf: float = 0.55, hi_conf: float = 0.70) -> float:
    """Model güveni -> risk % (hedef aralığı içinde, asla tavanı aşmaz)."""
    if not math.isfinite(conf) or conf <= lo_conf:
        p = lim.target_min_pct
    elif conf >= hi_conf:
        p = lim.target_max_pct
    else:
        p = lim.target_min_pct + (lim.target_max_pct - lim.target_min_pct) * (conf - lo_conf) / (hi_conf - lo_conf)
    return min(p, lim.max_risk_pct)


def trading_day(ts) -> object:
    """İşlem günü: New York 17:00 (ET) döngüsü."""
    ny = to_ny(pd.Timestamp(ts))
    return (ny - pd.Timedelta(hours=17)).date()


def earliest_manual_exit(open_time) -> pd.Timestamp:
    return pd.Timestamp(open_time) + MIN_HOLD


def can_close_manually(open_time, now) -> bool:
    """Elle/zaman/izleyen-stop kapanışı min 5 dk dolmadan YASAK. Borsa tarafı SL/TP muaftır."""
    return pd.Timestamp(now) >= earliest_manual_exit(open_time)


def _floor_step(x: float, step: float) -> float:
    return round(math.floor(x / step + 1e-9) * step, 8)


class RiskEngine:
    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.lim = (limits or RiskLimits()).validate()
        self.day_key = None
        self.day_start_equity = 0.0
        self.realized_today = 0.0
        self.positions: dict[str, Position] = {}

    # --- durum ---
    def roll_day(self, ts, equity: float) -> None:
        key = trading_day(ts)
        if key != self.day_key:
            self.day_key, self.day_start_equity, self.realized_today = key, float(equity), 0.0

    def register_open(self, pos: Position) -> None:
        self.positions[pos.pos_id] = pos

    def register_close(self, pos_id: str, pnl_usd: float, ts, equity: float) -> None:
        self.roll_day(ts, equity)
        self.positions.pop(pos_id, None)
        self.realized_today += float(pnl_usd)

    @property
    def open_risk(self) -> float:
        return sum(p.risk_usd for p in self.positions.values())

    @property
    def open_margin(self) -> float:
        return sum(p.margin_usd for p in self.positions.values())

    # --- karar ---
    def assess(self, ts, sym: SymbolLimits, side: int, entry: float, sl, tp, equity: float,
               target_risk_pct: float | None = None, margin_per_lot: float | None = None) -> RiskDecision:
        lim, d = self.lim, RiskDecision(False)
        rej = d.reasons
        if side not in (1, -1):
            rej.append("yön geçersiz")
        if not _num(sl):
            rej.append("SL zorunlu")
        if not _num(tp):
            rej.append("TP zorunlu")
        if not (_num(entry) and entry > 0):
            rej.append("giriş fiyatı geçersiz")
        if not (_num(equity) and equity > 0):
            rej.append("özkaynak geçersiz")
        if rej:
            return d
        sl_dist, tp_dist = side * (entry - sl), side * (tp - entry)
        if sl_dist <= 0:
            rej.append("SL yanlış tarafta")
        if tp_dist <= 0:
            rej.append("TP yanlış tarafta")
        if rej:
            return d
        min_dist = sym.stops_level_points * sym.point
        if sl_dist < min_dist or tp_dist < min_dist:
            rej.append("SL/TP broker min. mesafesinin altında")
        d.rr = tp_dist / sl_dist
        if d.rr < lim.min_rr:
            rej.append(f"risk/ödül {d.rr:.2f} < {lim.min_rr}")

        self.roll_day(ts, equity)
        if len(self.positions) >= lim.max_open_positions:
            rej.append("açık pozisyon limiti")
        daily_budget = lim.max_daily_loss_pct / 100 * self.day_start_equity - max(0.0, -self.realized_today) - self.open_risk
        if daily_budget <= 0:
            rej.append("günlük kayıp limiti doldu")
        open_budget = lim.max_open_risk_pct / 100 * equity - self.open_risk
        if open_budget <= 0:
            rej.append("açık risk limiti doldu")
        if rej:
            return d

        loss_per_lot = (sl_dist + lim.slip_points * sym.point) * sym.contract_size + lim.commission_per_lot
        tgt_pct = lim.target_min_pct if target_risk_pct is None else float(target_risk_pct)
        if not _num(tgt_pct) or tgt_pct <= 0:
            rej.append("hedef risk geçersiz")
            return d
        if tgt_pct > lim.max_risk_pct:
            d.notes.append(f"hedef risk %{tgt_pct:g} -> tavan %{lim.max_risk_pct:g}")
            tgt_pct = lim.max_risk_pct
        target_budget = tgt_pct / 100 * equity
        hard_budget = min(lim.max_risk_pct / 100 * equity, daily_budget, open_budget)
        step, vmin = sym.volume_step, sym.volume_min
        lots_t = _floor_step(min(target_budget, hard_budget) / loss_per_lot, step)
        lots_h = _floor_step(hard_budget / loss_per_lot, step)
        if lots_t >= vmin:
            lots = lots_t
            if target_budget > hard_budget:
                d.notes.append("risk limit bütçesine göre küçültüldü")
        elif lots_h >= vmin and vmin * loss_per_lot <= lim.max_risk_pct / 100 * equity:
            lots, d.above_target = vmin, True
            d.notes.append("min lot hedef riski aşıyor (tavan içinde)")
        else:
            rej.append("min lot riski tavanı/limitleri aşıyor")
            return d

        mpl = margin_per_lot if margin_per_lot else sym.contract_size * entry / lim.leverage
        margin_room = lim.max_margin_usage_pct / 100 * equity - self.open_margin
        lots_m = _floor_step(margin_room / mpl, step) if margin_room > 0 else 0.0
        if lots_m < vmin:
            rej.append("marjin yetersiz")
            return d
        if lots > lots_m:
            lots, d.above_target = lots_m, False
            d.notes.append("marjin için küçültüldü")
        if lots > sym.volume_max:
            lots = _floor_step(sym.volume_max, step)
            d.notes.append("max lot")
        d.lots = round(lots, 8)
        d.risk_usd = d.lots * loss_per_lot
        d.risk_pct = d.risk_usd / equity * 100
        d.margin_usd = d.lots * mpl
        d.approved = True
        if d.risk_pct > tgt_pct + 1e-9:
            d.above_target = True
        return d
