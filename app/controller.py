"""Uygulama denetleyicisi: GUI'nin tek konuştuğu yer. Qt'den bağımsız (test edilebilir).
MT5 bağlantısı, veri, eğitim ('Eğit' butonu), canlı tarama (6 görev), rapor. Hata = ControllerError (Türkçe, kullanıcıya gösterilir)."""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import BtConfig
from .charts import save_trade_report, trade_chart
from .compare import compare_strategies
from .config import Config, ConfigError, load_config, save_config
from .data_store import DataStore
from .features import build_features
from .modelstore import ModelStore, ModelStoreError
from .mt5_client import Mt5Error, Mt5Provider
from .news import NewsError, NewsFilter, default_calendar_path, load_calendar
from .animate import render_gif
from .backtest import in_window
from .guide import explain_scan, next_steps
from .overlay import Scene, build_scene, describe_scene
from .patterns import detect_patterns, detect_sd_zones
from .animate import render_png
from .report import ReportData, build_pdf, build_xlsx, default_assumptions
from .risk import RiskEngine, RiskLimits, SymbolLimits
from .routine import RoutineResult, Task, run_routine
from .secrets_store import SecretsStore
from .strategies import dcc_signals, zone_signals
from .symbols import get_spec
from .train import EMBARGO_BARS, TrainResult, TrainingCancelled, format_report, train_symbol

log = logging.getLogger("xauai")
TFS = ("5m", "15m", "1H", "2H", "4H")
SCAN_DAYS = 30
SL_ATR, RR = 1.5, 2.0                    # eğitim etiketleriyle aynı (label_features varsayılanları)
STALE_MIN = 12


class ControllerError(Exception):
    """Kullanıcıya gösterilecek hata mesajı."""


@dataclass
class AnalysisResult:
    scene: Scene
    gif: Path | None            # animasyon kapalıysa PNG yolu (adı eski kaldı)
    summary: str
    animated: bool = True
    notes: list = field(default_factory=list)


@dataclass
class TrainBatch:
    results: dict = field(default_factory=dict)
    report_text: str = ""
    promoted: dict = field(default_factory=dict)
    verdicts: dict = field(default_factory=dict)        # sembol -> düz Türkçe karar cümlesi


def _utcnow() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))


class AppController:
    def __init__(self, data_dir, provider_factory=None, secrets_backend=None) -> None:
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._factory = provider_factory or Mt5Provider
        try:
            self.cfg = load_config(self.dir / "config.json")
        except ConfigError as e:
            log.warning("ayar okunamadı, varsayılan: %s", e)
            self.cfg = Config()
        self.pw_store = SecretsStore(self.dir / "mt5.secret", secrets_backend)
        self.models = ModelStore(self.dir / "models", SecretsStore(self.dir / "model.key", secrets_backend))
        self.provider = None
        self.op_lock = threading.Lock()                  # ekran + telefon: aynı anda tek ağır işlem
        self.account: dict | None = None
        self.store: DataStore | None = None
        self.engine = RiskEngine(RiskLimits())
        self.last_results: dict[str, TrainResult] = {}
        self._news_cache: tuple | None = None
        self.news_error = ""

    # ---------- ayar / bağlantı ----------
    def update_config(self, **kw) -> Config:
        try:
            cfg = replace(self.cfg, **kw).validate()
            save_config(cfg, self.dir / "config.json")
        except (ConfigError, TypeError) as e:
            raise ControllerError(f"Ayar geçersiz: {e}") from e
        self.cfg = cfg
        if self.provider is not None and cfg.broker_utc_offset_hours is not None:
            self.provider.clock = cfg.clock()
        return cfg

    def saved_password(self) -> str | None:
        try:
            return self.pw_store.load()
        except Exception:
            return None

    def connect(self, server="", login=0, password="", path="", use_active=True, remember=False, symbols=None) -> dict:
        syms = tuple(symbols or self.cfg.symbols)
        try:
            login = int(login or 0)
        except (TypeError, ValueError) as e:
            raise ControllerError("Hesap numarası sayı olmalı") from e
        prov = self._factory()
        try:
            acct = prov.connect(symbols=syms, server=server.strip(), login=login, password=password, path=path.strip(), use_active=use_active)
        except Mt5Error as e:
            raise ControllerError(f"MT5 bağlantısı kurulamadı: {e}") from e
        self.provider, self.account = prov, acct
        self.update_config(mt5_server=server.strip(), mt5_login=login, mt5_path=path.strip(), use_active_terminal=use_active)
        try:
            if remember and password and not use_active:
                self.pw_store.save(password)
            else:
                self.pw_store.delete()
        except Exception as e:                           # şifre saklanamasa da bağlantı çalışır
            log.warning("şifre saklanamadı: %s", e)
        if self.cfg.broker_utc_offset_hours is not None:
            prov.clock = self.cfg.clock()
        self.store = DataStore(self.dir / "data", prov)
        detected = None
        try:
            detected = prov.detect_server_offset(syms[0])
        except Exception:
            pass
        return {"account": acct, "live": not acct["is_demo"], "detected_offset": detected}

    @staticmethod
    def suggest_base_offset(detected: float, us_dst: bool = True, now=None) -> float:
        """MT5'ten ölçülen GÜNCEL ofset yaz saatini içerir; kayıt için KIŞ ofsetine çevir."""
        from .timeutil import BrokerClock
        now = pd.Timestamp(now) if now is not None else _utcnow()
        return float(detected) - (1.0 if BrokerClock(0.0, us_dst).dst_active(now) else 0.0)

    def confirm_broker_clock(self, offset_hours: float, us_dst: bool = True) -> None:
        self.update_config(broker_utc_offset_hours=float(offset_hours), broker_us_dst=bool(us_dst))

    def disconnect(self) -> None:
        if self.provider is not None:
            try:
                self.provider.disconnect()
            except Exception:
                pass
        self.provider = self.store = self.account = None

    def _need(self, clock=True) -> None:
        if self.provider is None or self.store is None:
            raise ControllerError("Önce MT5'e bağlanın")
        if clock and self.cfg.broker_utc_offset_hours is None:
            raise ControllerError("Broker saat farkı belirlenmedi: Bağlantı ekranında onaylayın (haber saatleri buna bağlı)")

    # ---------- veri ----------
    def update_data(self, symbol: str, years: float | None = None, progress=None, cancel=None, now=None) -> None:
        self._need()
        now = pd.Timestamp(now) if now is not None else _utcnow()
        start = (now - timedelta(days=365 * (years or self.cfg.years_train))).to_pydatetime()
        for i, tf in enumerate(TFS):
            if cancel and cancel():
                raise TrainingCancelled()
            try:
                self.store.update(symbol, tf, start, now.to_pydatetime())
            except Mt5Error as e:
                raise ControllerError(f"{symbol} {tf} verisi alınamadı: {e}") from e
            if progress:
                progress(f"veri {symbol} {tf}", (i + 1) / len(TFS))

    def load_frames(self, symbol: str, since=None) -> dict:
        frames = {}
        for tf in TFS:
            df = self.store.load(symbol, tf)
            if df is None or df.empty:
                raise ControllerError(f"{symbol} {tf} verisi yok: önce 'Eğit' ile veri çekin")
            if since is not None:
                df = df[df["time"] >= since].reset_index(drop=True)
            frames[tf] = df
        return frames

    # ---------- haber ----------
    def news_filter(self) -> NewsFilter | None:
        path = Path(self.cfg.news_calendar_path) if self.cfg.news_calendar_path else default_calendar_path()
        self.news_error = ""
        if not path.exists():
            self.news_error = f"Haber dosyası yok: {path}"
            return None
        if self.cfg.broker_utc_offset_hours is None:
            self.news_error = "Broker saat farkı belirlenmedi"
            return None
        key = (str(path), path.stat().st_mtime, self.cfg.broker_utc_offset_hours, self.cfg.broker_us_dst,
               self.cfg.news_min_importance, self.cfg.news_currencies)
        if self._news_cache and self._news_cache[0] == key:
            return self._news_cache[1]
        try:
            nf = NewsFilter(load_calendar(path, self.cfg.clock()), min_importance=self.cfg.news_min_importance,
                            currencies=self.cfg.news_currencies)
        except NewsError as e:
            self.news_error = f"Haber dosyası okunamadı: {e}"
            return None
        self._news_cache = (key, nf)
        return nf

    # ---------- model ----------
    def champion(self, symbol: str):
        name = f"champion_{symbol}"
        if not self.models.exists(name):
            return None
        try:
            return self.models.load(name)
        except ModelStoreError as e:
            raise ControllerError(f"{symbol} model dosyası güvenilmez ({e}). Yeniden eğitin.") from e

    def has_champion(self, symbol: str) -> bool:
        return self.models.exists(f"champion_{symbol}")

    def champion_info(self, symbol: str) -> dict | None:
        return self.models.meta(f"champion_{symbol}")

    def retrain_due(self, now=None) -> bool:
        if self.cfg.auto_retrain_days <= 0:
            return False
        f = self.dir / "train_state.json"
        if not f.exists():
            return True
        try:
            last = pd.Timestamp(json.loads(f.read_text())["last_train"])
        except Exception:
            return True
        return (pd.Timestamp(now) if now is not None else _utcnow()) - last >= timedelta(days=self.cfg.auto_retrain_days)

    def train(self, symbols=None, years=None, progress=None, cancel=None, now=None, **train_kwargs) -> TrainBatch:
        """'Eğit' butonu: veriyi MT5'ten çek -> özellik/etiket -> walk-forward -> holdout -> şampiyon karşılaştırması."""
        self._need()
        symbols = list(symbols or self.cfg.symbols)
        n, batch, outcomes = len(symbols), TrainBatch(), {}
        prog = progress or (lambda s, f: None)
        parts = []
        for k, sym in enumerate(symbols):
            slot = lambda f, k=k: (k + f) / n
            self.update_data(sym, years, progress=lambda s, f, sym=sym, slot=slot: prog(f"{sym}: {s}", slot(0.2 * f)), cancel=cancel, now=now)
            frames = self.load_frames(sym)
            champ = None
            try:
                champ = self.champion(sym)
            except ControllerError as e:
                parts.append(f"UYARI: {e}")
            res = train_symbol(frames, get_spec(sym), champion=champ, cancel=cancel,
                               progress=lambda s, f, sym=sym, slot=slot: prog(f"{sym}: {s}", slot(0.2 + 0.8 * f)), **train_kwargs)
            batch.results[sym] = res
            self.last_results[sym] = res
            h = res.holdout
            auc = float(np.nanmean([h.get("auc_long", np.nan), h.get("auc_short", np.nan)])) if h else float("nan")
            stats = (f"eğitim dışı sınav: model hiç işlem seçmedi, yani hiçbir fırsatı yeterince güvenilir bulmadı; AUC {auc:.2f}"
                     if not h or h.get("n", 0) == 0 else
                     f"eğitim dışı sınav: {h.get('n', 0)} işlem, ort. R {h.get('mean_r', 0):+.2f}, AUC {auc:.2f}")
            if res.promote:
                msg = f"MODEL ŞAMPİYON OLDU ({stats}). Artık 'Tara' öneri üretebilir."
            elif champ is not None:
                msg = f"Yeni model mevcut şampiyonu geçemedi; eski model korunuyor ({stats})."
            else:
                msg = (f"KENAR BULUNAMADI ({stats}). Model, görmediği dönemde yeterince kazandırmadığı için şampiyon olmadı ve öneri verilmeyecek. "
                       "Aynı veriyle tekrar eğitmek aynı sonucu verir. Dene: yıl sayısını artır, MT5'te geçmiş veriyi tam yükle, birkaç gün sonra yeni "
                       "veriyle tekrar eğit, ya da 'Rapor oluştur' ile stratejileri karşılaştır.")
            batch.verdicts[sym] = f"{sym}: {msg}"
            outcomes[sym] = {"promoted": bool(res.promote), "edge": bool(res.edge), "n": int(h.get("n", 0)) if h else 0,
                             "mean_r": float(h.get("mean_r", 0.0)) if h else 0.0, "auc": auc, "rows": int(res.data.get("satir", 0))}
            if res.promote:
                self.models.save(f"champion_{sym}", res.model, {
                    "symbol": sym, "trained_at": str(_utcnow()), "params": res.params, "summary": res.summary,
                    "holdout": res.holdout, "backend": res.hardware.get("backend"), "rows": res.data.get("satir")})
            batch.promoted[sym] = res.promote
            parts.append(f"== {sym} ==\n>>> {batch.verdicts[sym]}\n\n{format_report(res)}")
        old = {}
        try:
            old = json.loads((self.dir / "train_state.json").read_text()).get("outcomes", {})
        except Exception:
            pass
        old.update(outcomes)                              # eğitilmeyen sembolün eski sonucu korunur
        (self.dir / "train_state.json").write_text(json.dumps({"last_train": str(pd.Timestamp(now) if now is not None else _utcnow()), "outcomes": old}))
        batch.report_text = "\n\n".join(parts)
        return batch

    # ---------- yönlendirme ----------
    def guidance(self, now=None) -> list[str]:
        """Ekranın üstündeki 'Sıradaki adım' metni (düz Türkçe)."""
        nf = None
        if self.provider is not None and self.cfg.broker_utc_offset_hours is not None:
            try:
                nf = self.news_filter() is not None
            except Exception:
                nf = False
        days = None
        f = self.dir / "train_state.json"
        if f.exists():
            try:
                days = ((pd.Timestamp(now) if now is not None else _utcnow()) - pd.Timestamp(json.loads(f.read_text())["last_train"])).total_seconds() / 86400
            except Exception:
                days = None
        outcomes = {}
        try:
            outcomes = json.loads(f.read_text()).get("outcomes", {}) if f.exists() else {}
        except Exception:
            pass
        return next_steps({"outcomes": outcomes, "connected": self.provider is not None, "clock_ok": self.cfg.broker_utc_offset_hours is not None,
                           "news_ok": nf, "news_error": self.news_error, "champions": {s: self.has_champion(s) for s in self.cfg.symbols},
                           "days_since_train": days, "retrain_days": max(self.cfg.auto_retrain_days, 7)})

    def _zones(self, frames: dict):
        """Model bölgeleri (FVG/IFVG/OB) + Supply/Demand, çizim ve açıklama için."""
        z, _ = detect_patterns(frames, ("5m", "1H"), ())
        sd = detect_sd_zones(frames, ("5m", "1H"))
        return pd.concat([z, sd], ignore_index=True) if len(sd) else z

    # ---------- canlı tarama (6 görev) ----------
    def scan(self, symbol: str, now=None, min_sim_trades: int = 30) -> RoutineResult:
        self._need()
        now = pd.Timestamp(now) if now is not None else _utcnow()
        spec = get_spec(symbol)
        model = self.champion(symbol)
        start = (now - timedelta(days=SCAN_DAYS)).to_pydatetime()
        for tf in TFS:
            try:
                self.store.update(symbol, tf, start, now.to_pydatetime())
            except Mt5Error as e:
                raise ControllerError(f"{symbol} {tf} verisi alınamadı: {e}") from e
        frames = self.load_frames(symbol, since=pd.Timestamp(start))
        feat = build_features(frames, spec) if model is not None else None
        try:
            snap = self.provider.account_snapshot()
            limits = self.provider.symbol_limits(symbol)
        except Mt5Error as e:
            raise ControllerError(f"MT5 hesap/sembol bilgisi alınamadı: {e}") from e
        mpl = None
        if model is not None and feat is not None and len(feat):
            side = int(model.predict(feat.iloc[[-1]]).iloc[0]["signal"])
            if side:
                try:
                    mpl = self.provider.margin_per_lot(symbol, side, float(feat["raw_close"].iloc[-1]))
                except Mt5Error:
                    mpl = None
        bt = BtConfig(window_et=(self.cfg.routine_start_et, self.cfg.routine_end_et), sl_atr=SL_ATR, rr=RR)
        news = self.news_filter()
        res = run_routine(symbol, spec, frames, model, news, bt, min(snap["balance"], snap["equity"]), self.engine, limits,
                          feat=feat, now=now, min_sim_trades=min_sim_trades, margin_per_lot=mpl, wick_max=self.cfg.wick_adverse_max)
        if news is None and self.news_error and res.tasks[1:2] and res.tasks[1].status == "veto":
            res.tasks[1].detail += f" [{self.news_error}]"
            res.reasons = [r + f" [{self.news_error}]" if r.startswith("Haber takvimi yok") else r for r in res.reasons]
        try:                                                # piyasa özeti: terimlerle (FVG/OB/Supply/Demand/likidite)
            sc = build_scene(frames["5m"], self._zones(frames), frames, symbol=symbol, min_score=self.cfg.confluence_min_score)
            res.notes = describe_scene(sc)
        except Exception as e:
            log.warning("piyasa özeti üretilemedi: %s", e)
        res.guide = explain_scan(res)
        if res.proposal:
            bars = frames["5m"]
            try:
                res.chart = trade_chart(bars, res.proposal, self.dir / "charts" / f"oneri_{symbol}_{res.proposal['entry_time']:%Y%m%d_%H%M}.png",
                                        notes=[res.tasks[0].detail, res.tasks[2].detail])
            except Exception as e:                           # grafik hatası öneriyi düşürmez
                log.warning("grafik çizilemedi: %s", e)
        return res

    # ---------- animasyonlu analiz (videodaki gibi) ----------
    def analyze(self, symbol: str, now=None, make_gif: bool = True, animate: bool | None = None) -> AnalysisResult:
        """Yapı + likidite + FVG/IFVG/OB çizer, yön/giriş/SL/TP söyler. Şampiyon model varsa yön ondan, yoksa konfluanstan
        (KANITLANMAMIŞ). Haber/pencere/risk kapıları uygulanır; kapı kapalıysa fikir çizilir ama 'işlem önerilmez' yazılır."""
        self._need()
        now = pd.Timestamp(now) if now is not None else _utcnow()
        spec = get_spec(symbol)
        start = (now - timedelta(days=SCAN_DAYS)).to_pydatetime()
        for tf in TFS:
            try:
                self.store.update(symbol, tf, start, now.to_pydatetime())
            except Mt5Error as e:
                raise ControllerError(f"{symbol} {tf} verisi alınamadı: {e}") from e
        frames = self.load_frames(symbol, since=pd.Timestamp(start))
        bars = frames["5m"]
        if len(bars) < 200:
            raise ControllerError("Analiz için yeterli veri yok")
        t_dec = bars["time"].iloc[-1] + pd.Timedelta(minutes=5)
        zones = self._zones(frames)
        animate = self.cfg.animate_analysis if animate is None else bool(animate)
        model_side = None
        model = self.champion(symbol)
        if model is not None:
            feat = build_features(frames, spec)
            if len(feat):
                model_side = int(model.predict(feat.iloc[[-1]]).iloc[0]["signal"]) or None
        spread = float(bars["spread"].iloc[-1]) * spec.point
        scene = build_scene(bars, zones, frames, model_side=model_side, spread_price=spread, symbol=symbol, min_score=self.cfg.confluence_min_score)
        idea = scene.idea
        if idea is not None:
            why = ""
            if (now - t_dec).total_seconds() / 60 > STALE_MIN:
                why = f"veri güncel değil (son bar {t_dec:%d.%m %H:%M} UTC)"
            elif not in_window(t_dec, (self.cfg.routine_start_et, self.cfg.routine_end_et)):
                why = f"pencere dışı ({self.cfg.routine_start_et}-{self.cfg.routine_end_et} ET)"
            else:
                nf = self.news_filter()
                if nf is None:
                    why = "haber takvimi yok (güvenli taraf)"
                else:
                    blocked, reason = nf.check(t_dec)
                    why = reason if blocked else ""
            if not why:
                try:
                    snap = self.provider.account_snapshot()
                    lim = self.provider.symbol_limits(symbol)
                    d = self.engine.assess(t_dec, lim, idea.side, idea.entry, idea.sl, idea.tp, min(snap["balance"], snap["equity"]))
                except Mt5Error as e:
                    raise ControllerError(f"MT5 hesap/sembol bilgisi alınamadı: {e}") from e
                if d.approved:
                    idea.lots, idea.risk_usd, idea.risk_pct = d.lots, d.risk_usd, d.risk_pct
                else:
                    why = "risk reddi: " + "; ".join(d.reasons)
            if why:
                idea.tradable, idea.blocked = False, why
        gif = None
        if make_gif:
            try:
                stem = self.dir / "analiz" / f"analiz_{symbol}_{t_dec:%Y%m%d_%H%M}"
                gif = render_gif(scene, stem.with_suffix(".gif")) if animate else render_png(scene, stem.with_suffix(".png"))
            except Exception as e:
                log.warning("animasyon çizilemedi: %s", e)
        return AnalysisResult(scene, gif, self._analysis_text(scene), animate, describe_scene(scene))

    @staticmethod
    def _analysis_text(scene: Scene) -> str:
        i = scene.idea
        if i is None:
            return scene.verdict
        txt = [scene.verdict, "Neden: " + "; ".join(i.reasons) + f". Hedef: {i.tp_source}."]
        if i.lots is not None:
            txt.append(f"Lot {i.lots:g}, risk {i.risk_usd:.0f}$ (%{i.risk_pct:.2f}).")
        if not i.tradable:
            txt.append(f"İŞLEM ÖNERİLMEZ: {i.blocked}.")
        if i.source == "konfluans":
            txt.append("UYARI: Yön, çizilen konfluanstan geliyor ve backtest'te DOĞRULANMADI (şampiyon model yok).")
        return "\n".join(txt)

    # ---------- rapor ----------
    def build_report(self, symbol: str, result: TrainResult | None = None, out_dir=None, max_charts: int = 10):
        """Eğitim sonrası dürüst (eğitim-dışı holdout) rapor: model + DCC + bölge stratejisi + rastgele kontrol."""
        self._need(clock=False)
        result = result or self.last_results.get(symbol)
        if result is None or result.holdout_df is None:
            raise ControllerError("Rapor için önce bu sembolü eğitin")
        spec, hold, pred = get_spec(symbol), result.holdout_df, result.holdout_pred
        frames = self.load_frames(symbol)
        news = self.news_filter()
        notes = []
        if news is not None:
            t0, t1 = hold["time"].iloc[0], hold["time"].iloc[-1]
            if not (news._cs <= pd.DatetimeIndex([t0]).as_unit("ns").asi8[0] and pd.DatetimeIndex([t1]).as_unit("ns").asi8[0] <= news._ce):
                news = None
        if news is None:
            notes.append("Haber takvimi bu dönemi kapsamıyor: backtest'te haber filtresi KAPALI.")
        cfg_bt = BtConfig(window_et=(self.cfg.routine_start_et, self.cfg.routine_end_et), news=news,
                          risk=RiskLimits(), limits={symbol: self.provider.symbol_limits(symbol)} if self.provider else None)
        conf = np.where(pred["signal"] == 1, pred["p_long"], np.where(pred["signal"] == -1, pred["p_short"], np.nan))
        sigs = {"Model (hibrit)": (pred["signal"].to_numpy(), conf),
                "DCC (2H konum / 1H yön / 5m PFG)": dcc_signals(frames, hold), "Bölge + fitil (OB/FVG/IFVG/M&W)": zone_signals(hold)}
        cr = compare_strategies(hold, frames["5m"], spec, sigs, cfg_bt)
        res = cr.results["Model (hibrit)"]
        out_dir = Path(out_dir) if out_dir else self.dir / "raporlar"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = f"{symbol}_{_utcnow():%Y%m%d_%H%M}"
        charts = save_trade_report(res.trades, frames["5m"], out_dir / f"grafikler_{stamp}", max_charts=max_charts, select="extremes")
        srv = (self.account or {}).get("server", "?")
        data = ReportData(title=f"{symbol} Yapay Zeka Raporu", data_note=f"Veri: MT5 ({srv}), eğitim dışı holdout dilimi.",
                          backtest=res, compare=cr, train_text=format_report(result), folds=result.folds,
                          assumptions=default_assumptions(cfg_bt) + notes, trade_charts=charts)
        return build_pdf(data, out_dir / f"rapor_{stamp}.pdf"), build_xlsx(data, out_dir / f"rapor_{stamp}.xlsx")
