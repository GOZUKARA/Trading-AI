# XAU AI Asistan — Kurulum Rehberi (PC + Android)

**Nasıl çalışır:** Bilgisayardaki `XauAI.exe` MT5'ten veri çeker, modeli eğitir, analizi yapar.
İçinde telefon için küçük bir sunucu vardır. Telefondaki uygulama ona **bağlantı koduyla** bağlanır.
MT5 şifren telefona gitmez. Uygulama emir **göndermez**; öneri, analiz ve risk hesabı üretir.

---
## A) Windows EXE'yi GitHub'da derleme (ilk kez yapanlar için)

1. **GitHub hesabı aç** (github.com). **New repository** → ad: `xau-ai` → **Private** → Create.
2. **Dosyaları yükle.** En kolayı **GitHub Desktop** (desktop.github.com):
   - Kur → giriş yap → *File → Add local repository* → bu proje klasörünü seç (`xauusd_ai` içeriği deponun KÖKÜNDE olmalı:
     `main.py`, `server.py`, `app/`, `gui/`, `android_app/`, `.github/` aynı seviyede).
   - Sol altta bir not yaz → **Commit to main** → **Publish repository** (Private).
   - Web'den "Upload files" ile de olur ama tek seferde en fazla 100 dosya yüklenir ve `.github` gizli klasörü kolay atlanır; GitHub Desktop önerilir.
3. Depoda **Actions** sekmesi → solda **Windows EXE** → sağda **Run workflow** → yeşil butona bas.
4. 15-25 dk bekle. Yeşil tik = bitti. (Kırmızı = hata: sayfadaki adımın içine gir, son 50 satırı kopyalayıp bana gönder.)
5. Çalıştırma sayfasının en altında **Artifacts**:
   - **XauAI-Windows-zip** → indir, ZIP'i bir klasöre çıkar, **`XauAI.exe`**'yi çift tıkla. (Python kurmana gerek yok.)
   - **XauAI-Setup** (varsa) → `XauAI-Setup.exe`: normal kurulum sihirbazı.
6. İlk açılışta Windows **"Bilgisayarınızı korudu" (SmartScreen)** diyebilir: *Daha fazla bilgi → Yine de çalıştır*.
   (Uygulama imzasız olduğu için çıkar.) Güvenlik duvarı sorarsa **Özel ağlar**'a izin ver.

## B) PC'de ilk kullanım
1. **MT5'i aç**, demo hesaba giriş yap, açık bırak.
2. `XauAI.exe` → "Açık MT5 terminalini kullan" işaretli → **Bağlan** → broker saatini doğrula → **Onayla**.
3. Haber takvimi için bir kez: MT5'te MetaEditor → `mql5/NewsExport.mq5` dosyasını aç → Derle → bir grafiğe sürükle.
   (Dosya yoksa güvenlik için hiç öneri üretilmez.)
4. **Eğitim → Eğit.** Model kenar bulamazsa "şampiyon yok" der ve öneri vermez; bu normaldir.

## C) Android APK'yı derleme (GitHub)
Aynı depoda **Actions → Android APK → Run workflow** (20-40 dk). Artifacts → `xau-ai-apk` → indir → telefona kur.

## D) Telefonu PC'ye bağlama
1. PC'de ve telefonda **Tailscale** kur (ücretsiz, aynı hesapla giriş). Böylece telefon evde değilken de güvenle bağlanır.
2. PC uygulamasında **Telefon sekmesi → "Bağlantı kodunu kopyala"**. Kodu kendine (Telegram/WhatsApp "Kayıtlı mesajlar") gönder.
3. Telefon uygulaması → kodu **yapıştır** → **Bağlan**.
4. Telefonda **Canlı** sekmesinde **Tara** / **Analizi çiz**; **Eğitim**'de **Eğit**.
- PC kapalıysa veya MT5 kapalıysa telefon çalışmaz (veri oradan gelir).
- Telefon "bağlanamadı" derse: Tailscale iki cihazda da açık mı, PC uygulaması açık mı, Windows güvenlik duvarı izni verildi mi?
- Android bazı sürümlerde şifresiz `http://` bağlantıyı engelleyebilir; olursa söyle.

## Güvenlik notları
- Sunucuyu **doğrudan internete açma** (router port yönlendirme yapma); Tailscale kullan.
- Kodu kimseyle paylaşma. Şüphelenirsen **Telefon → Token'ı yenile**.
- Yatırım tavsiyesi değildir; geçmiş/simüle sonuçlar garanti değildir.
