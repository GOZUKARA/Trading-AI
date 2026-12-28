"""Modeller: Trend modeli (4H/2H/1H özellikleri) + Giriş modeli (tüm özellikler) + eşik/kapı seçimi.
Backend: LightGBM varsa o, yoksa scikit-learn HistGradientBoosting (aynı arayüz).
Dürüstlük kuralı: eşik doğrulama diliminde bulunur, kâr (ortalama R) pozitif değilse o yön için HİÇ işlem açılmaz."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .features import feature_columns

DEFAULT_PARAMS = {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 15, "max_depth": 4,
                  "min_samples_leaf": 50, "l2": 1.0}
PARAM_SPACE = {"n_estimators": (60, 400), "learning_rate": (0.02, 0.2), "num_leaves": (7, 31),
               "max_depth": (3, 6), "min_samples_leaf": (20, 200), "l2": (0.0, 10.0)}
THR_GRID = np.round(np.arange(0.30, 0.91, 0.03), 2)
EDGE_GRID = (None, 0.0, 0.1)


def backend_name() -> str:
    return "lightgbm" if importlib.util.find_spec("lightgbm") else "sklearn"


class ConstantProb:
    """Tek sınıflı eğitim verisinde yedek (kalıcı olarak pickle'lanabilir)."""
    def __init__(self, p: float, classes=(0, 1)):
        self.p, self.classes_ = float(p), np.asarray(classes)

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1 - self.p), np.full(n, self.p)])


def make_classifier(params: dict, seed: int = 0, backend: str | None = None):
    p = {**DEFAULT_PARAMS, **params}
    if (backend or backend_name()) == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=int(p["n_estimators"]), learning_rate=p["learning_rate"],
                              num_leaves=int(p["num_leaves"]), max_depth=int(p["max_depth"]),
                              min_child_samples=int(p["min_samples_leaf"]), reg_lambda=p["l2"],
                              random_state=seed, verbose=-1)
    return HistGradientBoostingClassifier(max_iter=int(p["n_estimators"]), learning_rate=p["learning_rate"],
                                          max_leaf_nodes=int(p["num_leaves"]), max_depth=int(p["max_depth"]),
                                          min_samples_leaf=int(p["min_samples_leaf"]), l2_regularization=p["l2"],
                                          early_stopping=False, random_state=seed)


def fit_classifier(X, y, params, weights=None, seed=0, backend=None):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return ConstantProb(float(y.mean()) if len(y) else 0.0)
    clf = make_classifier(params, seed, backend)
    clf.fit(X, y, sample_weight=weights)
    return clf


def recency_weights(n: int, half_life_frac: float | None) -> np.ndarray:
    """Yeni örnekler daha ağır (pekiştirme: piyasa rejimi değişir). Ortalama = 1."""
    if not half_life_frac or n == 0:
        return np.ones(n)
    w = 0.5 ** ((n - 1 - np.arange(n)) / max(1.0, n * half_life_frac))
    return w / w.mean()


def outcome_weights(r: np.ndarray, strength: float) -> np.ndarray:
    """Net sonuçlanan (büyük |R|) örnekler daha ağır. Ortalama = 1."""
    if not strength:
        return np.ones(len(r))
    w = 1.0 + strength * np.clip(np.abs(np.nan_to_num(r)), 0, 3)
    return w / w.mean()


def entry_targets(df: pd.DataFrame):
    """Kazanç = TP'ye ilk değdi VE 5 dk kuralını ihlal etmedi (fast değil)."""
    yl = ((df["lab_long_out"].to_numpy() == 1) & ~df["lab_long_fast"].to_numpy(bool)).astype(int)
    ys = ((df["lab_short_out"].to_numpy() == 1) & ~df["lab_short_fast"].to_numpy(bool)).astype(int)
    return yl, ys, df["lab_long_valid"].to_numpy(bool), df["lab_short_valid"].to_numpy(bool)


def _tstat(r: np.ndarray) -> float:
    return r.mean() / (r.std(ddof=1) / np.sqrt(len(r)) + 1e-12) if len(r) > 1 else -np.inf


def choose_threshold(p, gate, r, valid, min_trades):
    """Doğrulama diliminde en yüksek t-istatistikli (ortalama R > 0) eşik+kapı. Yoksa (None, None)."""
    best, best_t = (None, None), -np.inf
    for edge in EDGE_GRID:
        g = np.ones(len(p), bool) if edge is None else gate >= edge
        for thr in THR_GRID:
            m = valid & g & (p >= thr)
            if m.sum() < min_trades:
                continue
            rr = r[m]
            t = _tstat(rr)
            if rr.mean() > 0 and t > best_t:
                best, best_t = (float(thr), edge), t
    return best


@dataclass
class HybridModel:
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    seed: int = 0
    recency: float | None = 0.5
    outcome_strength: float = 0.25
    backend: str | None = None
    entry_cols: list = field(default_factory=list)
    trend_cols: list = field(default_factory=list)
    clf_long: object = None
    clf_short: object = None
    clf_trend: object = None
    thr_long: float | None = None
    thr_short: float | None = None
    edge_long: float | None = None
    edge_short: float | None = None

    # --- eğitim ---
    def _fit_all(self, d: pd.DataFrame) -> None:
        yl, ys, ml, ms = entry_targets(d)
        Xe = d[self.entry_cols].to_numpy("float32")
        for name, y, m, col in (("clf_long", yl, ml, "lab_long_r"), ("clf_short", ys, ms, "lab_short_r")):
            idx = np.nonzero(m)[0]
            w = recency_weights(len(idx), self.recency) * outcome_weights(d[col].to_numpy()[idx], self.outcome_strength)
            setattr(self, name, fit_classifier(Xe[idx], y[idx], self.params, w, self.seed, self.backend))
        mt = d["lab_trend_valid"].to_numpy(bool)
        it = np.nonzero(mt)[0]
        yt = d["lab_trend"].to_numpy()[it]
        self.clf_trend = fit_classifier(d[self.trend_cols].to_numpy("float32")[it], yt, self.params,
                                        recency_weights(len(it), self.recency), self.seed, self.backend)
        if isinstance(self.clf_trend, ConstantProb):
            self.clf_trend.classes_ = np.unique(yt) if len(yt) else np.array([0])

    def fit(self, df: pd.DataFrame, embargo: int = 144, val_frac: float = 0.2, min_trades: int = 30) -> "HybridModel":
        df = df.reset_index(drop=True)
        self.entry_cols, self.trend_cols = feature_columns(df, "entry"), feature_columns(df, "trend")
        n = len(df)
        cut = int(n * (1 - val_frac))
        fit_end = cut - embargo
        if fit_end < 200 or n - cut < 50:
            raise ValueError("yetersiz veri")
        self._fit_all(df.iloc[:fit_end])
        val = df.iloc[cut:].reset_index(drop=True)
        p = self.predict_proba(val)
        _, _, ml, ms = entry_targets(val)
        self.thr_long, self.edge_long = choose_threshold(p["p_long"].to_numpy(), (p["p_up"] - p["p_down"]).to_numpy(),
                                                         val["lab_long_r"].to_numpy(), ml, min_trades)
        self.thr_short, self.edge_short = choose_threshold(p["p_short"].to_numpy(), (p["p_down"] - p["p_up"]).to_numpy(),
                                                           val["lab_short_r"].to_numpy(), ms, min_trades)
        self._fit_all(df)            # eşikler korunur, sınıflandırıcılar tüm veriyle yeniden
        return self

    def refit(self, df: pd.DataFrame) -> "HybridModel":
        """Eşikleri koru, tüm veriyle yeniden eğit (terfi sonrası)."""
        self._fit_all(df.reset_index(drop=True))
        return self

    # --- tahmin ---
    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.clf_long is None:
            raise RuntimeError("model eğitilmemiş")
        Xe = df[self.entry_cols].to_numpy("float32")
        pt = self.clf_trend.predict_proba(df[self.trend_cols].to_numpy("float32"))
        cls = list(self.clf_trend.classes_)
        col = lambda k: pt[:, cls.index(k)] if k in cls else np.zeros(len(df))
        return pd.DataFrame({"p_long": self.clf_long.predict_proba(Xe)[:, 1], "p_short": self.clf_short.predict_proba(Xe)[:, 1],
                             "p_up": col(1), "p_down": col(-1)}, index=df.index)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.predict_proba(df)
        up, dn = p["p_up"] - p["p_down"], p["p_down"] - p["p_up"]

        def ok(pr, thr, edge, gate):
            if thr is None:
                return np.zeros(len(p), bool)
            return (pr >= thr).to_numpy() & (np.ones(len(p), bool) if edge is None else (gate >= edge).to_numpy())

        lo = ok(p["p_long"], self.thr_long, self.edge_long, up)
        sh = ok(p["p_short"], self.thr_short, self.edge_short, dn)
        m_l = p["p_long"].to_numpy() - (self.thr_long if self.thr_long is not None else 0)
        m_s = p["p_short"].to_numpy() - (self.thr_short if self.thr_short is not None else 0)
        sig = np.where(lo & (~sh | (m_l >= m_s)), 1, np.where(sh, -1, 0))
        p["signal"] = sig.astype("int8")
        return p
