"""XAU AI telefon uygulaması (Kivy). Yalnızca ekran/kumanda: hesaplama MT5'in olduğu köprü sunucusunda (server.py) yapılır.
Telefonda MT5 şifresi YOK; yalnızca sunucu adresi + token saklanır."""
import json
import os
import threading

from kivy.app import App
from kivy.clock import Clock
from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.progressbar import ProgressBar
from kivy.uix.scrollview import ScrollView
from kivy.uix.spinner import Spinner
from kivy.uix.tabbedpanel import TabbedPanel, TabbedPanelItem
from kivy.uix.textinput import TextInput
from kivy.utils import platform

try:
    from apiclient import ApiClient, ApiError, parse_pairing
    from viewmodel import format_analysis, format_job, format_scan, format_status
except ImportError:                                   # masaüstünde paket olarak çalıştırma
    from android_app.apiclient import ApiClient, ApiError, parse_pairing
    from android_app.viewmodel import format_analysis, format_job, format_scan, format_status

ABOUT = ("Bu uygulama yatırım tavsiyesi vermez. Geçmiş ve simüle sonuçlar gelecekteki performansı garanti etmez.\n\n"
         "• Uygulama emir GÖNDERMEZ; yalnızca analiz, işlem ÖNERİSİ, grafik ve risk hesabı gösterir.\n"
         "• Her öneride SL ve TP zorunludur; işlem başı risk en çok %2.\n"
         "• Yüksek önemli haberden 4 saat önce/sonra yeni işlem önerilmez; haber takvimi yoksa öneri üretilmez.\n"
         "• Model kenar kanıtı bulamazsa şampiyon olmaz ve öneri verilmez; bu normaldir.\n"
         "• Veri MT5'ten sunucunuz aracılığıyla gelir; üçüncü taraf yapay zeka servisine veri gitmez.")


def open_url(url: str) -> None:
    if platform == "android":
        try:
            from jnius import autoclass
            Intent, Uri = autoclass("android.content.Intent"), autoclass("android.net.Uri")
            act = autoclass("org.kivy.android.PythonActivity").mActivity
            act.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
            return
        except Exception:
            pass
    import webbrowser
    webbrowser.open(url)


def wrapped_label(**kw) -> Label:
    lab = Label(size_hint_y=None, halign="left", valign="top", font_size=sp(14), **kw)
    lab.bind(width=lambda w, v: setattr(lab, "text_size", (v, None)))
    lab.bind(texture_size=lambda w, ts: setattr(lab, "height", ts[1] + dp(8)))
    return lab


def scrolled(widget) -> ScrollView:
    sv = ScrollView()
    sv.add_widget(widget)
    return sv


class XauApp(App):
    title = "XAU AI Asistan"

    # ---------- yardımcılar ----------
    def prefs_path(self) -> str:
        return os.path.join(self.user_data_dir, "prefs.json")

    def load_prefs(self) -> dict:
        try:
            with open(self.prefs_path(), encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def save_prefs(self, url: str, token: str) -> None:
        os.makedirs(self.user_data_dir, exist_ok=True)
        with open(self.prefs_path(), "w", encoding="utf-8") as f:
            json.dump({"url": url, "token": token}, f)

    def bg(self, fn, ok, err=None):
        """Arka planda çalıştır; sonucu ana iş parçacığında ekrana ver."""
        def run():
            try:
                res = fn()
            except ApiError as e:
                Clock.schedule_once(lambda dt, e=e: (err or self.show_error)(str(e)), 0)
            except Exception as e:                    # beklenmeyen: sade mesaj
                Clock.schedule_once(lambda dt, e=e: (err or self.show_error)(f"Beklenmeyen hata: {e}"), 0)
            else:
                Clock.schedule_once(lambda dt: ok(res), 0)
        threading.Thread(target=run, daemon=True).start()

    def show_error(self, msg: str) -> None:
        if hasattr(self, "lbl_msg"):
            self.lbl_msg.text = "HATA: " + msg
        for b in getattr(self, "buttons", []):
            b.disabled = False

    # ---------- ekran 1: bağlantı ----------
    def build(self):
        self.client, self.poll_ev, self.buttons = None, None, []
        self.cache = os.path.join(self.user_data_dir, "cache")
        os.makedirs(self.cache, exist_ok=True)
        self.root_box = BoxLayout(orientation="vertical", padding=dp(10), spacing=dp(8))
        self.show_connect()
        prefs = self.load_prefs()
        if prefs.get("url") and prefs.get("token"):
            self.ed_url.text, self.ed_token.text = prefs["url"], prefs["token"]
            Clock.schedule_once(lambda dt: self.on_connect(), 0.5)
        return self.root_box

    def show_connect(self):
        self.root_box.clear_widgets()
        self.ed_url = TextInput(hint_text="Bağlantı kodunu yapıştır (PC uygulaması > Telefon sekmesi) veya adres", multiline=False, size_hint_y=None, height=dp(48), write_tab=False)
        self.ed_token = TextInput(hint_text="Token (kod yapıştırdıysan boş bırak)", multiline=False, password=True, size_hint_y=None, height=dp(48), write_tab=False)
        btn = Button(text="Bağlan", size_hint_y=None, height=dp(52))
        btn.bind(on_release=lambda *_: self.on_connect())
        self.btn_connect = btn
        self.lbl_msg = wrapped_label(text="Bilgisayarda XauAI uygulaması açık olmalı (Telefon sekmesinde kodu görürsün).")
        for w in (Label(text="XAU AI Asistan", font_size=sp(22), size_hint_y=None, height=dp(50)), self.ed_url, self.ed_token, btn, self.lbl_msg):
            self.root_box.add_widget(w)

    def on_connect(self):
        try:
            url, token = parse_pairing(self.ed_url.text, self.ed_token.text)
            client = ApiClient(url, token)
        except ApiError as e:
            self.show_error(str(e))
            return
        self.btn_connect.disabled = True
        self.lbl_msg.text = "Bağlanıyor..."
        self.buttons = [self.btn_connect]
        self.bg(client.status, lambda st: self.connected(client, st))

    def connected(self, client, st):
        self.client = client
        self.save_prefs(client.base, client.token)
        self.show_main(st)

    # ---------- ekran 2: ana ----------
    def show_main(self, st):
        self.root_box.clear_widgets()
        tp = TabbedPanel(do_default_tab=False, tab_width=dp(110))
        tp.add_widget(self.tab_live(st))
        tp.add_widget(self.tab_train())
        tp.add_widget(self.tab_about())
        self.root_box.add_widget(tp)
        self.refresh_job()

    def tab_live(self, st):
        item = TabbedPanelItem(text="Canlı")
        box = BoxLayout(orientation="vertical", spacing=dp(6))
        self.lbl_status = wrapped_label(text=format_status(st))
        symbols = st.get("semboller") or ["XAUUSD", "EURUSD"]
        self.spn_sym = Spinner(text=symbols[0], values=symbols, size_hint_y=None, height=dp(44))
        row = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(6))
        self.btn_scan, self.btn_anim = Button(text="Tara"), Button(text="Analizi çiz")
        self.btn_scan.bind(on_release=lambda *_: self.on_scan())
        self.btn_anim.bind(on_release=lambda *_: self.on_analyze())
        for b in (self.btn_scan, self.btn_anim):
            row.add_widget(b)
        self.lbl_result = wrapped_label(text="")
        self.img = Image(size_hint_y=None, height=dp(260), allow_stretch=True, keep_ratio=True, nocache=True)
        inner = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(6))
        inner.bind(minimum_height=inner.setter("height"))
        for w in (self.lbl_status, self.spn_sym, row, self.img, self.lbl_result):
            inner.add_widget(w)
        box.add_widget(scrolled(inner))
        item.add_widget(box)
        self.buttons = [self.btn_scan, self.btn_anim]
        return item

    def _show_image(self, url_path):
        if not url_path:
            return
        dest = os.path.join(self.cache, os.path.basename(url_path))
        def get():
            self.client.download(url_path, dest)
            return dest
        def done(path):
            self.img.source = path
            if path.lower().endswith(".gif"):
                self.img.anim_delay = 1 / 8
                self.img.anim_loop = 0
            self.img.reload()
        self.bg(get, done)

    def on_scan(self):
        self.btn_scan.disabled = self.btn_anim.disabled = True
        self.lbl_result.text = "Taranıyor..."
        sym = self.spn_sym.text
        def ok(r):
            self.btn_scan.disabled = self.btn_anim.disabled = False
            self.lbl_result.text = format_scan(r)
            self._show_image(r.get("grafik"))
        self.bg(lambda: self.client.scan(sym), ok)

    def on_analyze(self):
        self.btn_scan.disabled = self.btn_anim.disabled = True
        self.lbl_result.text = "Grafik analiz ediliyor ve çiziliyor (birkaç saniye)..."
        sym = self.spn_sym.text
        def ok(r):
            self.btn_scan.disabled = self.btn_anim.disabled = False
            self.lbl_result.text = format_analysis(r)
            self._show_image(r.get("animasyon"))
        self.bg(lambda: self.client.analyze(sym), ok)

    # ---------- eğitim ----------
    def tab_train(self):
        item = TabbedPanelItem(text="Eğitim")
        box = BoxLayout(orientation="vertical", spacing=dp(6))
        row = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(6))
        self.spn_years = Spinner(text="2", values=[str(i) for i in range(1, 11)])
        self.btn_train, self.btn_cancel = Button(text="Eğit"), Button(text="İptal", disabled=True)
        self.btn_train.bind(on_release=lambda *_: self.on_train())
        self.btn_cancel.bind(on_release=lambda *_: self.bg(self.client.cancel, lambda r: None))
        for w in (Label(text="Yıl:", size_hint_x=None, width=dp(40)), self.spn_years, self.btn_train, self.btn_cancel):
            row.add_widget(w)
        self.bar = ProgressBar(max=100, size_hint_y=None, height=dp(14))
        self.lbl_job = wrapped_label(text="Hazır.")
        self.lbl_report = wrapped_label(text="")
        row2 = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(6))
        self.btn_pdf, self.btn_xlsx = Button(text="PDF raporu aç"), Button(text="Excel raporu aç")
        self.btn_pdf.bind(on_release=lambda *_: self.on_report("pdf"))
        self.btn_xlsx.bind(on_release=lambda *_: self.on_report("xlsx"))
        for b in (self.btn_pdf, self.btn_xlsx):
            row2.add_widget(b)
        for w in (row, self.bar, self.lbl_job, row2):
            box.add_widget(w)
        box.add_widget(scrolled(self.lbl_report))
        item.add_widget(box)
        return item

    def on_train(self):
        self.btn_train.disabled = True
        self.lbl_job.text = "Başlatılıyor..."
        years = int(self.spn_years.text)
        def ok(_r):
            self.btn_cancel.disabled = False
            self.start_polling()
        self.bg(lambda: self.client.train(None, years), ok, lambda m: (self.show_job_error(m)))

    def show_job_error(self, msg):
        self.btn_train.disabled = False
        self.lbl_job.text = "HATA: " + msg

    def start_polling(self):
        if self.poll_ev is None:
            self.poll_ev = Clock.schedule_interval(lambda dt: self.refresh_job(), 2.0)

    def refresh_job(self):
        if self.client is None:
            return
        def ok(j):
            self.lbl_job.text = format_job(j)
            self.bar.value = int(100 * (j.get("progress") or 0))
            running = j.get("state") == "running"
            self.btn_train.disabled, self.btn_cancel.disabled = running, not running
            if running:
                self.start_polling()
            else:
                if self.poll_ev is not None:
                    self.poll_ev.cancel()
                    self.poll_ev = None
                if j.get("report"):
                    self.lbl_report.text = j["report"]
        self.bg(self.client.job, ok, lambda m: None)

    def on_report(self, kind):
        sym = self.spn_sym.text if hasattr(self, "spn_sym") else "XAUUSD"
        self.lbl_job.text = "Rapor hazırlanıyor..."
        def ok(r):
            self.lbl_job.text = "Rapor hazır, açılıyor."
            if r.get(kind):
                open_url(self.client.file_url(r[kind]))
        self.bg(lambda: self.client.report(sym), ok)

    def tab_about(self):
        item = TabbedPanelItem(text="Hakkında")
        item.add_widget(scrolled(wrapped_label(text=ABOUT)))
        return item


if __name__ == "__main__":
    XauApp().run()
