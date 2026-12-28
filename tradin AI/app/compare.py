"""Strateji karşılaştırması: aynı veri, aynı maliyet, aynı risk kuralları, aynı eğitim-dışı dilim.
Sıralama getiriye değil GÜVENİLİRLİĞE göre (ort. R için bootstrap %95 alt sınırı). Rastgele kontrol her zaman eklenir."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import BtConfig, BtResult, Stream, run_backtest
from .strategies import random_signals
from .symbols import SymbolSpec

INFO = {
    "Model (hibrit)": {
        "giris": "Trend modeli (4H/2H/1H) + giriş modeli (5m ve tüm özellikler); olasılık eşiği doğrulamada seçilir.",
        "artı": "Çok özelliği birlikte tartar; eşiği ve trend kapısını veriden öğrenir; kenar yoksa işlem açmaz.",
        "eksi": "Eğitim verisine bağımlı; rejim değişince bozulabilir; yeniden eğitim ve şampiyon kontrolü ister."},
    "DCC (2H konum / 1H yön / 5m PFG)": {
        "giris": "1H: EMA9>EMA20 long, altında short. 5m PFG: Pull (5m EMA9 ters tarafta), Flip (EMA9, EMA20'yi bias yönünde keser = tetik mumu), "
                 "Go (kapanış tetik mumunun ucunu kırar + 1H ADX > 20). 2H konum filtresi (major destek/direnç, açılış fiyatı) opsiyonel; ayrıntısı belirsiz.",
        "artı": "Açık ve sıralı kurallar (görsele dayalı); trend yönünde, geri çekilmeden sonra giriş; ATR ile SL.",
        "eksi": "Yatay piyasada sahte flip; gecikmeli göstergeler; pull/flip süre parametreleri VARSAYIM; konum filtresi yoruma açık."},
    "Bölge + fitil (OB/FVG/IFVG/M&W)": {
        "giris": "4H ve 1H yönü uyumlu; fiyat aktif destek/direnç bölgesinde (OB, FVG, IFVG); 5m ret fitili veya yeni W/M kırılımı.",
        "artı": "Giriş seviyesi net (bölge); dar SL ile yüksek ödül/risk potansiyeli.",
        "eksi": "Bölge tanımı yoruma açık; işlem sayısı az olabilir; bölge çok olunca sinyal gürültülü."},
    "Rastgele (kontrol)": {
        "giris": "Aynı sıklıkta rastgele yön. Maliyetin (spread/kayma) etkisini ölçer.",
        "artı": "-", "eksi": "Beklenen sonuç negatif; stratejiler bunu anlamlı geçmeli."},
}


def r_stats(r: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    r = np.asarray(r, float)
    n = len(r)
    if n < 2:
        return {"n": n, "mean_r": float(r.mean()) if n else 0.0, "t": float("nan"), "ci_lo": float("-inf"),
                "ci_hi": float("inf"), "p_pos": float("nan")}
    rng = np.random.default_rng(seed)
    means = rng.choice(r, (n_boot, n), replace=True).mean(axis=1)
    return {"n": n, "mean_r": float(r.mean()), "t": float(r.mean() / (r.std(ddof=1) / np.sqrt(n) + 1e-12)),
            "ci_lo": float(np.percentile(means, 2.5)), "ci_hi": float(np.percentile(means, 97.5)),
            "p_pos": float((means > 0).mean())}


def verdict(st: dict, ctrl_mean_r: float, min_trades: int = 30) -> str:
    """Eşik = max(0, kontrolün ort. R'si). Kontrol de kârlıysa piyasa/rejim zaten kârlıdır; strateji ondan ayrışmalı."""
    ok = st["n"] >= min_trades and st["ci_lo"] > max(0.0, ctrl_mean_r)
    return "KENAR KANITI VAR" if ok else "kanıt yok"


@dataclass
class CompareResult:
    table: pd.DataFrame
    results: dict


def compare_strategies(df: pd.DataFrame, bars: pd.DataFrame, spec: SymbolSpec, signals: dict, cfg: BtConfig | None = None,
                       start_row: int = 0, seed: int = 0, min_trades: int = 30) -> CompareResult:
    """signals: ad -> int8 dizi (df ile hizalı) veya (dizi, güven). start_row: değerlendirme başlangıcı (eğitim dışı)."""
    cfg = cfg or BtConfig()
    d = df.iloc[start_row:].reset_index(drop=True)
    entries = {}
    for name, v in signals.items():
        sig, conf = (v if isinstance(v, tuple) else (v, None))
        entries[name] = (np.asarray(sig)[start_row:], None if conf is None else np.asarray(conf)[start_row:])
    rate = float(np.median([(s != 0).mean() for s, _ in entries.values()])) if entries else 0.0
    entries["Rastgele (kontrol)"] = (random_signals(len(d), rate, seed), None)
    results, rows = {}, []
    ctrl = run_backtest([Stream(spec.name, spec, d, bars, entries["Rastgele (kontrol)"][0], None)], cfg)
    ctrl_mean = ctrl.metrics.get("avg_r", 0.0) if ctrl.metrics["n"] else 0.0
    for name, (sig, conf) in entries.items():
        res: BtResult = ctrl if name == "Rastgele (kontrol)" else run_backtest([Stream(spec.name, spec, d, bars, sig, conf)], cfg)
        results[name] = res
        m = res.metrics
        st = r_stats(res.trades["r"].to_numpy() if m["n"] else np.array([]), seed=seed)
        rows.append({"strateji": name, "sinyal": int((sig != 0).sum()), "n": m["n"], "getiri_%": m.get("return_pct", 0.0),
                     "maks_dusus_%": m.get("max_dd_pct", 0.0), "pf": m.get("pf", float("nan")), "kazanc_orani": m.get("win_rate", float("nan")),
                     "ort_R": st["mean_r"], "R_ci_alt": st["ci_lo"], "R_ci_ust": st["ci_hi"], "p_pozitif": st["p_pos"],
                     "hizli_cikis_%": 100 * m.get("fast_rate", 0.0),
                     "hukum": "kontrol (kıyas)" if name == "Rastgele (kontrol)" else verdict(st, ctrl_mean, min_trades)})
    t = pd.DataFrame(rows).sort_values(["R_ci_alt", "ort_R"], ascending=False).reset_index(drop=True)
    return CompareResult(t, results)


def format_compare(cr: CompareResult, cfg: BtConfig | None = None) -> str:
    cfg = cfg or BtConfig()
    L = [f"Ortak kurallar: SL = {cfg.sl_atr:g} x ATR(5m), TP = {cfg.rr:g} x SL, başlangıç {cfg.start_equity:,.0f}$, "
         f"spread/kayma/komisyon dahil, risk motoru ve haber/pencere kuralları aynı. Sıralama: R güven aralığı alt sınırı.", ""]
    for _, r in cr.table.iterrows():
        info = INFO.get(r["strateji"], {})
        L += [f"{r.name + 1}. {r['strateji']}: {r['hukum']}",
              f"   {int(r['n'])} işlem, getiri %{r['getiri_%']:+.1f}, maks. düşüş %{r['maks_dusus_%']:.1f}, ort. R {r['ort_R']:+.2f} "
              f"(%95 aralık {r['R_ci_alt']:+.2f} .. {r['R_ci_ust']:+.2f}), P(R>0)={r['p_pozitif']:.2f}",
              f"   Giriş: {info.get('giris', '-')}", f"   Artı: {info.get('artı', '-')}", f"   Eksi: {info.get('eksi', '-')}", ""]
    L.append("Not: 'kanıt yok' = strateji, kontrolden ve sıfırdan istatistiksel olarak ayrışmıyor. Kontrol de kârlıysa kâr "
             "stratejiden değil piyasa rejiminden gelir. Gerçek MT5 verisiyle ve eğitim dışı dilimde yeniden çalıştır.")
    return "\n".join(L)
