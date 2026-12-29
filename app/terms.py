"""Trading terimleri sözlüğü: uygulama ekranlarında ve işlem açıklamalarında aynı terimler kullanılır."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Term:
    name: str
    aliases: tuple
    short: str
    detail: str


TERMS = [
    Term("FVG (Fair Value Gap, adil değer boşluğu)", ("fvg", "fair value gap", "boşluk", "imbalance"),
         "3 mumluk fiyat boşluğu.",
         "Üç ardışık mumda 1. mumun zirvesi ile 3. mumun dibi (veya tersi) arasında kalan, hiçbir mumun kapsamadığı aralık. Fiyat sık sık "
         "buraya geri dönüp tepki verir. Bullish FVG (yukarı) destek, Bearish FVG (aşağı) direnç gibi çalışır. Grafikte bölge olarak çizilir."),
    Term("IFVG (Inverse FVG, ters FVG)", ("ifvg", "inverse fvg", "ters fvg"),
         "Mum kapanışıyla delinen FVG; rol değiştirir.",
         "Bir FVG, karşı yönde bir mum KAPANIŞIYLA delinirse geçersiz olur ve aynı bölge ters role geçer: bullish FVG delinirse direnç, "
         "bearish FVG delinirse destek olur. Sadece fitille delinmesi IFVG yapmaz."),
    Term("Order Block (OB, emir bloğu)", ("order block", "ob", "emir bloğu", "orderblock"),
         "Güçlü hareketten önceki son ters renkli mum.",
         "Yapıyı kıran güçlü bir itkiden hemen önceki son ters renkli mum (yükseliş öncesi son kırmızı, düşüş öncesi son yeşil). Kurumsal "
         "emirlerin bırakıldığı varsayılır; fiyat geri dönünce tepki verebilir. Mumu kapanışla delen fiyat bölgeyi geçersiz kılar."),
    Term("Supply (arz) bölgesi", ("supply", "arz", "arz bölgesi", "satıcı bölgesi"),
         "Güçlü düşüşten önceki taban: satıcıların bastığı bölge.",
         "Sert bir aşağı hareketten hemen önce oluşan, küçük gövdeli mumlardan oluşan taban. Fiyat buraya geri döndüğünde satıcıların yeniden "
         "devreye girmesi beklenir (direnç gibi). Kapanışla yukarı delinirse geçersizdir."),
    Term("Demand (talep) bölgesi", ("demand", "talep", "talep bölgesi", "alıcı bölgesi"),
         "Güçlü yükselişten önceki taban: alıcıların girdiği bölge.",
         "Sert bir yukarı hareketten hemen önce oluşan küçük gövdeli mumlar tabanı. Fiyat buraya geri döndüğünde alıcıların yeniden devreye "
         "girmesi beklenir (destek gibi). Kapanışla aşağı delinirse geçersizdir."),
    Term("Likidite (BSL / SSL)", ("likidite", "liquidity", "bsl", "ssl", "buyside", "sellside"),
         "Stop emirlerinin biriktiği tepe/dip seviyeleri.",
         "Eski tepelerin üstünde (BSL, buyside liquidity) ve eski diplerin altında (SSL, sellside liquidity) birikmiş stop emirleri. "
         "Büyük oyuncular fiyatı bu seviyelere çekip emirleri toplayabilir. Hedef (TP) için karşı likidite sık kullanılır."),
    Term("Likidite süpürme (sweep)", ("sweep", "süpürme", "stop avı", "stop hunt"),
         "Fitille seviyeyi alıp geri dönmek.",
         "Fiyat eski bir tepenin/dibin ötesine fitil atar ama mum o seviyenin gerisinde kapanır. Stoplar toplanmış, hareket tersine dönebilir. "
         "SSL süpürmesi genelde yukarı, BSL süpürmesi aşağı yönlü fikir verir."),
    Term("BOS (Break of Structure, yapı kırılımı)", ("bos", "yapı kırılımı", "break of structure"),
         "Trend yönünde son tepe/dibin kapanışla kırılması.",
         "Yükselen trendde son tepenin, düşen trendde son dibin mum kapanışıyla kırılması. Trendin devam ettiğini gösterir."),
    Term("MSS / CHoCH (yapı değişimi)", ("mss", "choch", "market structure shift", "karakter değişimi"),
         "Trende ters yönde yapının kırılması.",
         "Yükselen trendde son dibin (veya düşende son tepenin) kapanışla kırılması. Trendin yön değiştirebileceğinin ilk işaretidir."),
    Term("Konfluans (çakışma)", ("konfluans", "confluence", "çakışma"),
         "Birden çok sinyalin aynı yönü göstermesi.",
         "Yapı, üst zaman dilimi yönü, likidite süpürmesi ve bölge gibi bağımsız işaretlerin aynı yönde birleşmesi. Bu uygulamada skor ±3 ve "
         "üstü olursa bir işlem fikri çıkar; eşik Ayarlar'dan değişir. Kanıtlanmış bir strateji DEĞİL, bir çizim/fikirdir."),
    Term("SL / TP (zarar kes / kâr al)", ("sl", "tp", "stop loss", "take profit", "stop", "hedef"),
         "Zorunlu koruma ve hedef seviyeleri.",
         "SL: fiyat ters giderse zararı sınırlayan seviye. TP: hedeflenen kâr seviyesi. Bu uygulamada her öneride ikisi de zorunludur. "
         "SL mesafesi ATR ile belirlenir."),
    Term("R:R (risk/ödül)", ("rr", "r:r", "risk ödül", "risk reward"),
         "Kazancın riske oranı.",
         "TP mesafesi / SL mesafesi. 2.0 ise 1 birim riske karşılık 2 birim kazanç hedeflenir. R, risk birimidir: +2R = riskin iki katı kazanç, -1R = tam stop."),
    Term("ATR (ortalama gerçek aralık)", ("atr", "volatilite"),
         "Fiyatın ortalama mum hareketi.",
         "Son mumların ortalama genişliği. SL mesafesi ve bölge filtreleri ATR'ye göre ölçeklenir; böylece altın ve EURUSD aynı mantıkla çalışır."),
    Term("EMA 9/20", ("ema", "ema9", "ema20", "hareketli ortalama"),
         "Üstel hareketli ortalamalar; yön göstergesi.",
         "DCC stratejisinde 1H grafikte EMA9, EMA20'nin üstündeyse yön LONG, altındaysa SHORT kabul edilir."),
    Term("VWAP", ("vwap", "hacim ağırlıklı ortalama"),
         "Hacim ağırlıklı ortalama fiyat (günlük).",
         "Gün boyunca hacimle ağırlıklandırılmış ortalama fiyat; New York 17:00'de sıfırlanır. CFD'de gerçek hacim olmadığı için tick hacmi kullanılır."),
    Term("ADX", ("adx", "trend gücü"),
         "Trendin gücünü ölçer (yön değil).",
         "20 üstü genelde trend var demektir. DCC stratejisinde 1H ADX > 20 koşulu aranır."),
    Term("DCC / PFG giriş modeli", ("dcc", "pfg", "pull flip go"),
         "2H konum, 1H yön, 5m Pull-Flip-Go.",
         "Pull: fiyat 1H yönüne ters çeker. Flip: 5m EMA9, EMA20'yi yön tarafına geri keser (tetik mumu). Go: tetik mumunun ucu kapanışla kırılır "
         "ve 1H ADX > 20 olur."),
    Term("Spread / kayma", ("spread", "kayma", "slippage"),
         "İşlem maliyetleri.",
         "Spread: alış-satış farkı. Kayma: emrin beklenen fiyattan farklı dolması. İkisi de backtest ve risk hesabına dahil edilir."),
    Term("Walk-forward / holdout", ("walk-forward", "holdout", "eğitim dışı test", "walk forward"),
         "Modeli görmediği veride sınama yöntemleri.",
         "Walk-forward: model geçmişte eğitilir, ardından gelen dönemde sınanır, pencere ileri kayar. Holdout: en sondaki bölüm hiç eğitime girmez, "
         "yalnızca son sınav olur. 'Kenar yok' sonucu, modelin bu sınavı geçemediği anlamına gelir."),
    Term("Şampiyon model", ("şampiyon", "champion", "model"),
         "Sınavı geçen, kullanılan model.",
         "Yeni eğitilen model, eğitim dışı sınavda kenar kanıtı gösterir ve eskisinden iyiyse şampiyon olur. Kenar yoksa şampiyon olmaz ve öneri üretilmez."),
    Term("Haber yasağı", ("haber", "news", "yasak"),
         "Önemli haberden 4 saat önce/sonra yeni işlem yok.",
         "Yüksek önemli (USD/EUR) ekonomik haberlerin ±4 saatinde yeni işlem önerilmez. Haber takvimi dosyası yoksa güvenlik için hiç öneri üretilmez."),
]


def _norm(t: str) -> str:
    return (t or "").replace("İ", "i").replace("I", "ı").casefold().strip()


def search(query: str) -> list[Term]:
    q = _norm(query)
    if not q:
        return list(TERMS)
    out = []
    for t in TERMS:
        hay = [_norm(t.name)] + [_norm(a) for a in t.aliases]
        if any(q == h for h in hay[1:]) or any(q in h for h in hay) or q in _norm(t.short):
            out.append(t)
    return out


def lookup(query: str) -> Term | None:
    """En iyi tek eşleşme (önce tam takma ad, sonra içerme)."""
    q = _norm(query)
    for t in TERMS:
        if q and q in [_norm(a) for a in t.aliases]:
            return t
    r = search(query)
    return r[0] if r else None


def glossary_text(query: str = "") -> str:
    items = search(query)
    if not items:
        return "Eşleşen terim yok."
    return "\n\n".join(f"{t.name}\n  {t.short}\n  {t.detail}" for t in items)
