"""Kullanıcıyı yönlendiren düz Türkçe metinler: 'sıradaki adım' ve tarama sonucunun 'şimdi ne yapmalıyım' açıklaması. Saf fonksiyonlar."""
from __future__ import annotations


def next_steps(s: dict) -> list[str]:
    """s: connected, clock_ok, news_ok(None=bilinmiyor), news_error, champions{sym:bool}, days_since_train(None=hiç), retrain_days."""
    steps = []
    if not s.get("connected"):
        return ["MT5 bağlı değil: MetaTrader 5'i açıp giriş yapın, sonra uygulamayı yeniden başlatın."]
    if not s.get("clock_ok"):
        steps.append("Broker saat farkını Ayarlar'dan girin (haber saatleri buna bağlı).")
    if s.get("news_ok") is False:
        steps.append("Haber takvimi yok: MT5'te MetaEditor ile mql5/NewsExport.mq5 dosyasını derleyip bir grafiğe sürükleyin. "
                     "(Dosya yoksa güvenlik için hiçbir öneri üretilmez.)" + (f" [{s['news_error']}]" if s.get("news_error") else ""))
    ch = s.get("champions") or {}
    oc = s.get("outcomes") or {}
    missing = [k for k, v in ch.items() if not v]
    for k in [m for m in missing if m in oc]:
        o = oc[k]
        steps.append(f"{k}: son eğitimde kenar kanıtı bulunamadı (eğitim dışı sınav: {o.get('n', 0)} işlem, ort. R {o.get('mean_r', 0):+.2f}, "
                     f"AUC {o.get('auc', float('nan')):.2f}). Aynı veriyle yeniden eğitmek aynı sonucu verir. Dene: Eğitim'de yıl sayısını artırın (5-10) ve "
                     "MT5'te geçmiş veriyi tam yükleyin; birkaç gün sonra yeni veriyle tekrar eğitin; ya da 'Rapor oluştur' ile hangi stratejinin "
                     "rastgeleden iyi olduğuna bakın.")
    fresh = [m for m in missing if m not in oc]
    if fresh and len(fresh) == len(ch):
        steps.append("Henüz eğitilmiş model yok: Eğitim sekmesinde 'Eğit'e basın. MT5'ten veri çekilir ve model sınanır "
                     "(birkaç dakika sürebilir). Model kenar bulamazsa öneri vermez; bu normaldir.")
    elif fresh:
        steps.append(f"{', '.join(fresh)} için model yok: Eğitim sekmesinden eğitin.")
    d = s.get("days_since_train")
    if ch and any(ch.values()) and d is not None and d >= s.get("retrain_days", 7):
        steps.append(f"Model {int(d)} gündür eğitilmedi: piyasa değişir, Eğitim sekmesinden yenilemeyi düşünün.")
    if not steps:
        steps.append("Her şey hazır: 'Tara' ile 6 görevli kontrolü çalıştırın veya 'Analizi çiz' ile grafiği yorumlatın. "
                     "Öneri çıkarsa işlemi MT5'te elle açarsınız; uygulama emir göndermez.")
    return steps


def explain_scan(res) -> list[str]:
    """RoutineResult -> 'şimdi ne yapmalıyım' maddeleri."""
    if getattr(res, "approved", False) and res.proposal:
        p = res.proposal
        return [f"Öneri hazır: {'LONG (alış)' if p['side'] == 1 else 'SHORT (satış)'}. MT5'te elle açacaksanız: giriş ≈ {p['entry']:.5g}, "
                f"SL {p['sl']:.5g}, TP {p['tp']:.5g}, lot {p['lots']:g}. SL ve TP'yi mutlaka girin; uygulama emir göndermez.",
                "Piyasa hızlı hareket ediyorsa fiyat girişten uzaklaşmıştır: uzaksa işlemi atlayın."]
    out = []
    for r in getattr(res, "reasons", []) or []:
        rl = r.lower()
        if "model yok" in rl:
            out.append("Önce Eğitim sekmesinde 'Eğit'e basın; model kenar bulursa şampiyon olur.")
        elif "haber takvimi yok" in rl:
            out.append("MT5'te mql5/NewsExport.mq5 dosyasını çalıştırarak haber takvimini üretin; sonra tekrar tarayın.")
        elif "haber" in rl:
            out.append("Haber penceresi içindesiniz: pencere bitene kadar yeni işlem açılmaz. Sonraki taramayı haberden 4 saat sonrasına bırakın.")
        elif "pencere dışı" in rl:
            out.append("Yeni işlem penceresi dışındasınız (varsayılan New York 08:00-17:00). Ayarlar'dan değiştirebilir veya o saatlerde tarayabilirsiniz.")
        elif "sinyal yok" in rl:
            out.append("Model şu an işlem görmüyor. Yeni 5 dakikalık mum kapandığında tekrar tarayın (otomatik tarama kutusunu işaretleyebilirsiniz).")
        elif "ret mumu" in rl:
            out.append("Son mumda ters yönde büyük fitil var (ret). Bir sonraki mumu bekleyip tekrar tarayın.")
        elif "kârsız" in rl:
            out.append("Aynı kurallar son dönemde kâr etmemiş. Modeli yeniden eğitin veya piyasanın değişmesini bekleyin.")
        elif "günlük kayıp" in rl:
            out.append("Bugünkü kayıp limiti doldu. Yeni işlem için sonraki işlem gününü (New York 17:00) bekleyin.")
        elif "risk reddi" in rl:
            out.append("Risk kuralları işlemi reddetti (lot/marjin/açık risk). Ayrıntı görev tablosunda; ayarlardan risk yüzdesini düşürmeyi deneyin.")
        elif "veri eski" in rl:
            out.append("Veri güncel değil: piyasa kapalı olabilir veya MT5 veri akışı kesik. MT5'in bağlı olduğunu kontrol edin.")
        elif "yeterli geçmiş veri" in rl:
            out.append("Yeterli veri yok: Eğitim sekmesinden veriyi çekin.")
        else:
            out.append(r)
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq or ["Bu turda öneri yok."]
