"""Eğitim hattı: özellik -> etiket -> (ayar) -> walk-forward -> holdout -> final model -> rapor.
GUI 'Eğit' butonu bunu çağıracak (progress/cancel geri çağrıları hazır)."""
from __future__ import annotations

import importlib.util
import os
import platform
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .features import build_features
from .labels import label_features
from .models import (DEFAULT_PARAMS, PARAM_SPACE, HybridModel, backend_name, entry_targets, fit_classifier)
from .symbols import SymbolSpec

EMBARGO_BARS = 144          # >= max(etiket horizon 48, trend horizon 144): örtüşen etiket sızıntısını önler


class TrainingCancelled(RuntimeError):
    pass


def _auc(y, p) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def make_folds(n: int, n_folds: int = 4, first_train_frac: float = 0.4, embargo: int = EMBARGO_BARS):
    """Genişleyen pencere. Eğitim, test başlangıcından 'embargo' bar önce biter."""
    start = int(n * first_train_frac)
    edges = np.linspace(start, n, n_folds + 1, dtype=int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        tr_end = a - embargo
        if tr_end > 0 and b > a:
            out.append((np.arange(0, tr_end), np.arange(a, b)))
    return out


def trade_stats(df: pd.DataFrame, signal: np.ndarray) -> dict:
    """Sinyalleri işleme çevir: açık işlem bitmeden yenisi yok (tek pozisyon yaklaşımı)."""
    df = df.reset_index(drop=True)
    arr = {s: (df[f"lab_{s}_r"].to_numpy(), df[f"lab_{s}_bars"].to_numpy(), df[f"lab_{s}_valid"].to_numpy(),
               df[f"lab_{s}_out"].to_numpy(), df[f"lab_{s}_fast"].to_numpy()) for s in ("long", "short")}
    rs, wins, fasts, bars, free = [], 0, 0, [], 0
    for i in np.nonzero(np.asarray(signal) != 0)[0]:
        if i < free:
            continue
        r, b, v, o, f = arr["long" if signal[i] == 1 else "short"]
        if not v[i]:
            continue
        rs.append(r[i]); bars.append(b[i]); wins += int(o[i] == 1); fasts += int(f[i])
        free = i + max(int(b[i]), 1)
    n = len(rs)
    if n == 0:
        return {"n": 0, "win_rate": float("nan"), "mean_r": 0.0, "total_r": 0.0, "pf": float("nan"),
                "max_dd_r": 0.0, "fast_rate": 0.0, "avg_bars": 0.0}
    rs = np.array(rs)
    eq = np.cumsum(rs)
    gl = -rs[rs < 0].sum()
    return {"n": n, "win_rate": wins / n, "mean_r": float(rs.mean()), "total_r": float(rs.sum()),
            "pf": float(rs[rs > 0].sum() / gl) if gl > 0 else float("inf"),
            "max_dd_r": float((np.maximum.accumulate(np.concatenate([[0], eq])) - np.concatenate([[0], eq])).max()),
            "fast_rate": fasts / n, "avg_bars": float(np.mean(bars))}


def evaluate(model: HybridModel, df: pd.DataFrame) -> dict:
    df = df.reset_index(drop=True)
    pr = model.predict(df)
    yl, ys, ml, ms = entry_targets(df)
    m = df["lab_trend_valid"].to_numpy(bool)
    out = {"auc_long": _auc(yl[ml], pr["p_long"].to_numpy()[ml]), "auc_short": _auc(ys[ms], pr["p_short"].to_numpy()[ms]),
           "base_mean_r": float(np.nanmean(np.concatenate([df["lab_long_r"].to_numpy()[ml], df["lab_short_r"].to_numpy()[ms]]))),
           "rows": len(df)}
    out.update(trade_stats(df, pr["signal"].to_numpy()))
    return out


def walk_forward(df: pd.DataFrame, params: dict, n_folds: int = 4, embargo: int = EMBARGO_BARS,
                 progress: Callable | None = None, cancel: Callable | None = None, min_trades: int = 30, **mk) -> list[dict]:
    folds = []
    plan = make_folds(len(df), n_folds, embargo=embargo)
    for k, (tr, te) in enumerate(plan):
        if cancel and cancel():
            raise TrainingCancelled()
        t0 = time.perf_counter()
        m = HybridModel(params=params, **mk).fit(df.iloc[tr], embargo=embargo, min_trades=min_trades)
        ev = evaluate(m, df.iloc[te])
        ev.update({"fold": k, "train_rows": len(tr), "secs": time.perf_counter() - t0,
                   "thr_long": m.thr_long, "thr_short": m.thr_short})
        folds.append(ev)
        if progress:
            progress(f"walk-forward {k + 1}/{len(plan)}", (k + 1) / len(plan))
    return folds


def summarize(folds: list[dict]) -> dict:
    if not folds:
        return {}
    n = sum(f["n"] for f in folds)
    tot = sum(f["total_r"] for f in folds)
    aucs = [a for f in folds for a in (f["auc_long"], f["auc_short"]) if not np.isnan(a)]
    return {"folds": len(folds), "n": n, "mean_r": tot / n if n else 0.0, "total_r": tot,
            "auc": float(np.mean(aucs)) if aucs else float("nan"),
            "positive_folds": sum(1 for f in folds if f["total_r"] > 0),
            "base_mean_r": float(np.mean([f["base_mean_r"] for f in folds])),
            "fast_rate": (sum(f["fast_rate"] * f["n"] for f in folds) / n) if n else 0.0}


def edge_ok(s: dict, min_trades: int = 30, min_auc: float = 0.52) -> bool:
    """Gerçek kenar var mı? Yoksa model terfi ETMEZ (işlem açılmaz)."""
    return bool(s and s.get("n", 0) >= min_trades and s.get("mean_r", 0) > 0 and s.get("auc", 0) >= min_auc)


def should_promote(cand: dict, champ: dict | None, min_trades: int = 30, min_gain_r: float = 0.02, auc_tol: float = 0.005) -> bool:
    """Aynı holdout üzerinde karşılaştırılmış metriklerle (aday vs şampiyon)."""
    cand_ok = cand.get("n", 0) >= min_trades and cand.get("mean_r", 0) > 0 and \
        np.nanmean([cand.get("auc_long", np.nan), cand.get("auc_short", np.nan)]) >= 0.52
    if not cand_ok:
        return False
    if champ is None:
        return True
    c_auc = np.nanmean([cand.get("auc_long", np.nan), cand.get("auc_short", np.nan)])
    h_auc = np.nanmean([champ.get("auc_long", np.nan), champ.get("auc_short", np.nan)])
    return cand["mean_r"] >= champ.get("mean_r", 0) + min_gain_r and (np.isnan(h_auc) or c_auc >= h_auc - auc_tol)


# ---------- ayar, öğrenme eğrisi, donanım ----------
def _entry_auc(fit_df, val_df, params, seed) -> float:
    yl, ys, ml, ms = entry_targets(fit_df)
    vl, vs, vml, vms = entry_targets(val_df)
    from .features import feature_columns
    cols = feature_columns(fit_df, "entry")
    Xf, Xv = fit_df[cols].to_numpy("float32"), val_df[cols].to_numpy("float32")
    aucs = []
    for y, m, vy, vm in ((yl, ml, vl, vml), (ys, ms, vs, vms)):
        clf = fit_classifier(Xf[m], y[m], params, None, seed)
        a = _auc(vy[vm], clf.predict_proba(Xv[vm])[:, 1])
        aucs.append(0.5 if np.isnan(a) else a)
    return float(np.mean(aucs))


def tune_params(df: pd.DataFrame, trials: int = 8, seed: int = 0, embargo: int = EMBARGO_BARS,
                use_optuna: bool = True, timeout_s: float | None = None, base: dict | None = None):
    """Eğitim diliminde zaman-bölmeli doğrulama AUC'si. Varsayılanı >0.002 geçmiyorsa varsayılan kalır (gürültüye uyma)."""
    base = base or dict(DEFAULT_PARAMS)
    df = df.reset_index(drop=True)
    cut = int(len(df) * 0.7)
    fit, val = df.iloc[:cut - embargo], df.iloc[cut:]
    log = [({**base}, _entry_auc(fit, val, base, seed))]

    def sample(rng):
        p = {}
        for k, (lo, hi) in PARAM_SPACE.items():
            p[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if k == "learning_rate" else \
                (float(rng.uniform(lo, hi)) if k == "l2" else int(rng.integers(lo, hi + 1)))
        return p

    if use_optuna and importlib.util.find_spec("optuna") and trials > 0:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def obj(t):
            p = {k: (t.suggest_float(k, lo, hi, log=(k == "learning_rate")) if k in ("learning_rate", "l2")
                     else t.suggest_int(k, lo, hi)) for k, (lo, hi) in PARAM_SPACE.items()}
            a = _entry_auc(fit, val, p, seed)
            log.append((p, a))
            return a
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(obj, n_trials=trials, timeout=timeout_s)
    else:
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        for _ in range(trials):
            if timeout_s and time.perf_counter() - t0 > timeout_s:
                break
            p = sample(rng)
            log.append((p, _entry_auc(fit, val, p, seed)))
    best = max(log, key=lambda x: x[1])
    return (best[0] if best[1] > log[0][1] + 0.002 else log[0][0]), log


def learning_curve(df: pd.DataFrame, params: dict, fractions=(0.25, 0.5, 0.75, 1.0), test_frac: float = 0.2,
                   embargo: int = EMBARGO_BARS) -> list[tuple]:
    """Veri miktarı etkisi: eğitim verisini küçültüp aynı teste AUC bak."""
    df = df.reset_index(drop=True)
    cut = int(len(df) * (1 - test_frac))
    test, train = df.iloc[cut:], df.iloc[:cut - embargo]
    out = []
    for f in fractions:
        tr = train.iloc[len(train) - int(len(train) * f):]          # teste en yakın %f
        out.append((f, len(tr), _entry_auc(tr, test, params, 0)))
    return out


def benchmark_threads(df: pd.DataFrame, params: dict, rows: int = 20000) -> dict:
    """Donanım etkisi: 1 çekirdek vs tüm çekirdekler, aynı eğitim."""
    from .features import feature_columns
    d = df.iloc[:rows].reset_index(drop=True)
    cols = feature_columns(d, "entry")
    yl, _, ml, _ = entry_targets(d)
    X = d[cols].to_numpy("float32")[ml]
    y = yl[ml]
    res = {}
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        threadpool_limits = None
    for name, limit in (("1_cekirdek", 1), ("tum_cekirdek", None)):
        t0 = time.perf_counter()
        if threadpool_limits and limit:
            with threadpool_limits(limits=limit):
                fit_classifier(X, y, params)
        else:
            fit_classifier(X, y, params)
        res[name] = time.perf_counter() - t0
    res["hizlanma"] = res["1_cekirdek"] / res["tum_cekirdek"] if res["tum_cekirdek"] > 0 else float("nan")
    res["satir"] = int(len(y))
    return res


def hardware_info() -> dict:
    info = {"cpu_cekirdek": os.cpu_count(), "platform": platform.platform(), "python": platform.python_version(),
            "backend": backend_name()}
    if importlib.util.find_spec("psutil"):
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    return info


@contextmanager
def timed(store: dict, name: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        store[name] = store.get(name, 0.0) + time.perf_counter() - t0


@dataclass
class TrainResult:
    model: HybridModel
    params: dict
    folds: list
    summary: dict
    holdout: dict
    champion_holdout: dict | None
    promote: bool
    edge: bool
    timings: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)
    hardware: dict = field(default_factory=dict)
    curve: list = field(default_factory=list)
    tuning: list = field(default_factory=list)
    holdout_df: pd.DataFrame | None = None        # refit ÖNCESİ model tahminleriyle birlikte (dürüst eğitim-dışı dilim)
    holdout_pred: pd.DataFrame | None = None


def train_symbol(frames: dict, spec: SymbolSpec, params: dict | None = None, tune_trials: int = 0, n_folds: int = 3,
                 holdout_frac: float = 0.15, champion: HybridModel | None = None, with_curve: bool = False,
                 label_kwargs: dict | None = None, progress: Callable | None = None, cancel: Callable | None = None,
                 min_trades: int = 30, embargo: int = EMBARGO_BARS, seed: int = 0) -> TrainResult:
    prog = progress or (lambda s, f: None)
    chk = lambda: (_ for _ in ()).throw(TrainingCancelled()) if (cancel and cancel()) else None
    tm: dict = {}
    prog("özellikler", 0.0); chk()
    with timed(tm, "ozellik"):
        feat = build_features(frames, spec)
    prog("etiketler", 0.2); chk()
    with timed(tm, "etiket"):
        df = label_features(feat, frames["5m"], spec, **(label_kwargs or {}))
    params = dict(params or DEFAULT_PARAMS)
    tuning: list = []
    if tune_trials > 0:
        prog("ayar", 0.3); chk()
        with timed(tm, "ayar"):
            params, tuning = tune_params(df, tune_trials, seed, embargo)
    cut = int(len(df) * (1 - holdout_frac))
    dev, hold = df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)
    prog("walk-forward", 0.4); chk()
    with timed(tm, "walk_forward"):
        folds = walk_forward(dev, params, n_folds, embargo, cancel=cancel, min_trades=min_trades, seed=seed)
    summ = summarize(folds)
    prog("final model", 0.8); chk()
    with timed(tm, "final"):
        model = HybridModel(params=params, seed=seed).fit(dev, embargo=embargo, min_trades=min_trades)
        hold_eval = evaluate(model, hold.iloc[embargo:].reset_index(drop=True)) if len(hold) > embargo + 50 else evaluate(model, hold)
        champ_eval = evaluate(champion, hold.iloc[embargo:].reset_index(drop=True)) if champion is not None and len(hold) > embargo + 50 else \
            (evaluate(champion, hold) if champion is not None else None)
        promote = should_promote(hold_eval, champ_eval, min_trades=min(min_trades, 30))
        hold_ev = hold.iloc[embargo:].reset_index(drop=True) if len(hold) > embargo + 50 else hold
        hold_pred = model.predict(hold_ev)
        if promote:
            model.refit(df)
    curve = []
    if with_curve:
        with timed(tm, "ogrenme_egrisi"):
            curve = learning_curve(dev, params)
    prog("bitti", 1.0)
    tm["toplam"] = sum(v for k, v in tm.items() if k != "toplam")
    data = {"satir": len(df), "ozellik_sayisi": len(model.entry_cols), "holdout_satir": len(hold)}
    tm["satir_basi_ms"] = 1000 * tm["toplam"] / max(len(df), 1)
    return TrainResult(model, params, folds, summ, hold_eval, champ_eval, bool(promote), edge_ok(summ, min_trades),
                       tm, data, hardware_info(), curve, tuning, hold_ev, hold_pred)


def estimate_seconds(result: TrainResult, target_rows: int) -> float:
    """Doğrusal ölçekleme tahmini (satır sayısına). Gerçek süre donanıma göre değişir."""
    return result.timings["toplam"] * target_rows / max(result.data["satir"], 1)


def format_report(r: TrainResult) -> str:
    s, h = r.summary, r.holdout
    L = [f"Veri: {r.data['satir']} satır, {r.data['ozellik_sayisi']} özellik. Backend: {r.hardware['backend']}, "
         f"çekirdek: {r.hardware['cpu_cekirdek']}.",
         "Süre (sn): " + ", ".join(f"{k}={v:.1f}" for k, v in r.timings.items() if k not in ("satir_basi_ms",)),
         f"Walk-forward ({s.get('folds', 0)} dilim): {s.get('n', 0)} işlem, ort. R={s.get('mean_r', 0):+.3f}, "
         f"AUC={s.get('auc', float('nan')):.3f}, pozitif dilim {s.get('positive_folds', 0)}/{s.get('folds', 0)}.",
         f"Tüm kararlar ort. R (kenarsız taban): {s.get('base_mean_r', 0):+.3f}.",
         f"Holdout: {h['n']} işlem, ort. R={h['mean_r']:+.3f}, kazanç oranı={h['win_rate']:.2f}, "
         f"hızlı çıkış (5 dk ihlali) oranı={h['fast_rate']:.2f}.",
         f"Gerçek kenar var mı: {'EVET' if r.edge else 'HAYIR (model işlem açmamalı)'}. Terfi: {'evet' if r.promote else 'hayır'}."]
    for yrs in (1, 3):
        L.append(f"Tahmini eğitim süresi {yrs} yıllık 5m veri (~{70000 * yrs} satır): {estimate_seconds(r, 70000 * yrs) / 60:.1f} dk (bu donanımda).")
    if r.curve:
        L.append("Veri etkisi (AUC): " + ", ".join(f"%{int(f * 100)}={a:.3f}" for f, _, a in r.curve))
    return "\n".join(L)
