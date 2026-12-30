import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from app.controller import AppController, ControllerError, TrainBatch
from app.mt5_client import Mt5Error
from app.risk import SymbolLimits
from app.symbols import get_spec
from app.synthetic import SyntheticProvider
from app.train import TrainingCancelled
from tests.test_models_train import FAST, FakeBackend
from tests.test_news_time import write_csv

NOW = pd.Timestamp("2022-03-15 14:05", tz="UTC")             # Salı, DST sonrası: 10:05 ET (pencere içi)


class FakeBroker:
    def __init__(self, fail=False, demo=True, balance=5000.0):
        self.syn, self.fail, self.demo, self.balance = SyntheticProvider(5), fail, demo, balance
        self.clock, self.account, self.closed, self.args = None, None, False, None

    def connect(self, symbols, server, login, password, path, use_active):
        if self.fail:
            raise Mt5Error("(-6, 'Authorization failed')")
        self.args = dict(symbols=symbols, server=server, login=login, password=password, path=path, use_active=use_active)
        self.account = {"login": login, "server": server or "Demo-Server", "leverage": 100, "balance": self.balance, "is_demo": self.demo}
        return self.account

    def fetch(self, symbol, tf, start, end):
        return self.syn.fetch(symbol, tf, start, end)

    def detect_server_offset(self, symbol): return 2.0
    def account_snapshot(self): return {"balance": self.balance, "equity": self.balance, "margin_free": self.balance, "leverage": 100, "is_demo": self.demo}
    def symbol_limits(self, symbol): return SymbolLimits.from_spec(get_spec(symbol))
    def margin_per_lot(self, symbol, side, price): return None
    def disconnect(self): self.closed = True


class DummyModel:
    thr_long, thr_short = 0.5, 0.5

    def __init__(self, signal=1):
        self.signal = signal

    def predict(self, df):
        n = len(df)
        return pd.DataFrame({"p_long": 0.7, "p_short": 0.7, "p_up": 0.6, "p_down": 0.2, "signal": np.full(n, self.signal, "int8")}, index=df.index)


def make_ctrl(tmp=None, **bk):
    d = Path(tmp or tempfile.mkdtemp())
    brokers = []

    def factory():
        b = FakeBroker(**bk)
        brokers.append(b)
        return b
    c = AppController(d, provider_factory=factory, secrets_backend=FakeBackend())
    c.brokers = brokers
    return c


def connected(tmp=None, **bk):
    c = make_ctrl(tmp, **bk)
    c.connect(server="Demo", login=123, password="pw", use_active=False)
    c.confirm_broker_clock(2.0, True)
    return c


def calendar(c, rows, tmp):
    p = write_csv(tmp, rows, rng=("2022.03.01 00:00", "2022.04.30 00:00"))
    c.update_config(news_calendar_path=str(p))
    return p


class TestConnect(unittest.TestCase):
    def test_success_and_persistence(self):
        d = tempfile.mkdtemp()
        c = make_ctrl(d)
        r = c.connect(server=" Srv ", login="123", password="GIZLI99", path="", use_active=False, remember=True)
        self.assertEqual((r["live"], r["detected_offset"], r["account"]["login"]), (False, 2.0, 123))
        self.assertEqual(c.brokers[0].args["server"], "Srv")
        cfg_txt = (Path(d) / "config.json").read_text()
        self.assertNotIn("GIZLI99", cfg_txt)
        self.assertNotIn(b"GIZLI99", (Path(d) / "mt5.secret").read_bytes())             # şifre diskte şifreli
        self.assertEqual(c.saved_password(), "GIZLI99")
        c2 = AppController(d, provider_factory=FakeBroker, secrets_backend=FakeBackend())
        self.assertEqual((c2.cfg.mt5_server, c2.cfg.mt5_login), ("Srv", 123))
        c.connect(server="Srv", login=123, password="GIZLI99", use_active=False, remember=False)
        self.assertIsNone(c.saved_password())

    def test_active_terminal_never_stores_password(self):
        c = make_ctrl()
        c.connect(use_active=True, password="x", remember=True)
        self.assertIsNone(c.saved_password())

    def test_failures_are_user_messages(self):
        c = make_ctrl(fail=True)
        with self.assertRaises(ControllerError) as cx:
            c.connect(server="S", login=1, password="p", use_active=False)
        self.assertIn("MT5 bağlantısı kurulamadı", str(cx.exception))
        with self.assertRaises(ControllerError):
            make_ctrl().connect(login="abc")
        self.assertIsNone(c.provider)

    def test_live_flag_and_disconnect(self):
        c = make_ctrl(demo=False)
        self.assertTrue(c.connect(use_active=True)["live"])
        c.disconnect()
        self.assertTrue(c.brokers[0].closed)
        self.assertIsNone(c.provider)

    def test_preconditions(self):
        c = make_ctrl()
        for fn in (lambda: c.scan("XAUUSD"), lambda: c.train(["XAUUSD"]), lambda: c.update_data("XAUUSD")):
            with self.assertRaises(ControllerError) as cx:
                fn()
            self.assertIn("bağlanın", str(cx.exception))
        c.connect(use_active=True)                                 # saat farkı onaylanmadı
        with self.assertRaises(ControllerError) as cx:
            c.update_data("XAUUSD", 0.1, now=NOW)
        self.assertIn("saat farkı", str(cx.exception))

    def test_update_config(self):
        d = tempfile.mkdtemp()
        c = make_ctrl(d)
        with self.assertRaises(ControllerError):
            c.update_config(risk_pct=5.0)
        with self.assertRaises(ControllerError):
            c.update_config(bilinmeyen=1)
        c.update_config(risk_pct=1.0, routine_start_et="09:00")
        self.assertEqual(AppController(d, secrets_backend=FakeBackend()).cfg.risk_pct, 1.0)


class TestScan(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {"APPDATA": self.tmp})
        self.env.start()
        self.addCleanup(self.env.stop)

    def ctrl(self, signal=1, news="far", **bk):
        c = connected(tempfile.mkdtemp(dir=self.tmp), **bk)
        if signal is not None:
            c.models.save("champion_XAUUSD", DummyModel(signal))
        if news == "far":
            calendar(c, ["2022.03.18 16:30,USD,3,NFP uzak"], self.tmp)
        elif news == "near":
            calendar(c, ["2022.03.15 19:00,USD,3,FOMC yakın"], self.tmp)          # 16:00 UTC (sunucu +3)
        return c

    def test_happy_path_six_tasks(self):
        r = self.ctrl().scan("XAUUSD", now=NOW, min_sim_trades=10**9)
        self.assertIsNotNone(r.proposal, r.reason)
        self.assertEqual([t.name[0] for t in r.tasks], list("123456"))
        self.assertEqual([t.status for t in r.tasks], ["ok", "ok", "ok", "ok", "bilgi", "ok"])
        p = r.proposal
        self.assertTrue(np.isfinite(p["sl"]) and np.isfinite(p["tp"]) and p["lots"] > 0)          # SL/TP zorunlu
        self.assertGreater(p["tp"], p["entry"])
        self.assertLess(p["sl"], p["entry"])
        self.assertLessEqual(p["risk_pct"], 2.0)
        self.assertEqual(p["entry_time"], NOW.floor("5min"))
        self.assertTrue(r.chart and Path(r.chart).read_bytes()[:4] == b"\x89PNG")
        self.assertIn("ÖNERİSİ", r.summary)

    def test_short_signal(self):
        """SHORT: ters (alt) fitil çok büyükse ret mumu vetosu; benign bar bulunana dek ilerle (deterministik veri)."""
        c = self.ctrl(signal=-1)
        vetoed = c.scan("XAUUSD", now=NOW, min_sim_trades=10**9)
        self.assertIn("ret mumu", vetoed.reason)                     # NOW barında alt fitil %67
        self.assertIsNone(vetoed.proposal)
        for k in range(1, 40):
            r = c.scan("XAUUSD", now=NOW + pd.Timedelta(minutes=5 * k), min_sim_trades=10**9)
            if r.proposal:
                p = r.proposal
                self.assertLess(p["tp"], p["entry"])
                self.assertGreater(p["sl"], p["entry"])
                return
        self.fail("hiçbir barda SHORT önerisi çıkmadı")

    def test_news_blocks_and_stops_pipeline(self):
        r = self.ctrl(news="near").scan("XAUUSD", now=NOW, min_sim_trades=10**9)
        self.assertIsNone(r.proposal)
        self.assertFalse(r.approved)
        self.assertEqual(r.tasks[1].status, "veto")
        self.assertIn("haber", r.reason)

    def test_no_calendar_is_fail_closed(self):
        r = self.ctrl(news=None).scan("XAUUSD", now=NOW, min_sim_trades=10**9)
        self.assertIsNone(r.proposal)
        self.assertEqual(r.tasks[1].status, "veto")
        self.assertIn("Haber takvimi yok", r.reason)
        self.assertIn("NewsExport.mq5", r.reason)

    def test_outside_window_and_stale_and_no_signal_and_no_model(self):
        c = self.ctrl()
        self.assertEqual(c.scan("XAUUSD", now=pd.Timestamp("2022-03-15 23:05", tz="UTC")).reason, "pencere dışı")
        self.assertIn("veri eski", c.scan("XAUUSD", now=pd.Timestamp("2022-03-19 12:00", tz="UTC")).reason)
        self.assertEqual(self.ctrl(signal=0).scan("XAUUSD", now=NOW).reason, "sinyal yok")
        r = self.ctrl(signal=None).scan("XAUUSD", now=NOW)
        self.assertIn("model yok", r.reason)

    def test_risk_rejection(self):
        r = self.ctrl(balance=50.0).scan("XAUUSD", now=NOW, min_sim_trades=10**9)
        self.assertIsNone(r.proposal)
        self.assertIn("Risk reddi", r.reason)
        self.assertEqual(r.tasks[-1].status, "veto")

    def test_tampered_model_rejected(self):
        c = self.ctrl()
        p = c.models.root / "champion_XAUUSD.model"
        raw = bytearray(p.read_bytes())
        raw[-2] ^= 0xFF
        p.write_bytes(bytes(raw))
        with self.assertRaises(ControllerError) as cx:
            c.scan("XAUUSD", now=NOW)
        self.assertIn("güvenilmez", str(cx.exception))

    def test_corrupt_calendar_message(self):
        c = self.ctrl(news=None)
        bad = Path(self.tmp) / "bad.csv"
        bad.write_text("saçma", encoding="utf-8")
        c.update_config(news_calendar_path=str(bad))
        self.assertIsNone(c.news_filter())
        self.assertIn("okunamadı", c.news_error)

    def test_news_cache_and_reload(self):
        c = self.ctrl()
        a = c.news_filter()
        self.assertIs(a, c.news_filter())
        calendar(c, ["2022.03.15 19:00,USD,3,FOMC"], self.tmp)
        self.assertIsNot(a, c.news_filter())


class TestTrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.c = connected(Path(cls.tmp) / "app")
        cls.prog = []
        cls.batch = cls.c.train(["EURUSD"], years=0.2, now=pd.Timestamp("2022-04-20", tz="UTC"), progress=lambda s, f: cls.prog.append((s, f)),
                                params=FAST, n_folds=2, min_trades=20)

    def test_batch_and_honest_no_edge_message(self):
        self.assertIsInstance(self.batch, TrainBatch)
        self.assertIn("== EURUSD ==", self.batch.report_text)
        self.assertFalse(self.batch.promoted["EURUSD"])                          # rastgele veride kenar yok
        self.assertIn("KENAR BULUNAMADI", self.batch.report_text)
        self.assertIsNone(self.c.champion("EURUSD"))

    def test_verdict_and_outcome_persisted_and_guidance(self):
        v = self.batch.verdicts["EURUSD"]
        self.assertTrue(v.startswith("EURUSD: KENAR BULUNAMADI (eğitim dışı sınav:"), v)
        self.assertIn("tekrar eğitmek aynı sonucu verir", v)
        self.assertIn(">>> " + v, self.batch.report_text)
        st = json.loads((self.c.dir / "train_state.json").read_text())
        o = st["outcomes"]["EURUSD"]
        self.assertEqual((o["promoted"], o["edge"]), (False, False))
        self.assertTrue({"n", "mean_r", "auc", "rows"} <= set(o))
        g = " ".join(self.c.guidance())
        self.assertIn("EURUSD: son eğitimde kenar kanıtı bulunamadı", g)
        self.assertIn("XAUUSD için model yok", g)

    def test_progress(self):
        fr = [f for _, f in self.prog]
        self.assertEqual(fr, sorted(fr))
        self.assertTrue(0 <= min(fr) and max(fr) <= 1.0 + 1e-9)
        self.assertTrue(any(s.startswith("EURUSD: veri") for s, _ in self.prog))

    def test_data_cached(self):
        self.assertTrue(any(self.c.store.root.glob("EURUSD_5m.*")))

    def test_report_files(self):
        pdf, xlsx = self.c.build_report("EURUSD", out_dir=Path(self.tmp) / "out")
        self.assertTrue(pdf.exists() and xlsx.exists())
        from openpyxl import load_workbook
        from pypdf import PdfReader
        self.assertIn("Ozet", load_workbook(xlsx).sheetnames)
        text = "\n".join(p.extract_text() for p in PdfReader(str(pdf)).pages)
        self.assertIn("Strateji karşılaştırması", text)
        self.assertIn("haber filtresi KAPALI", text)

    def test_report_requires_training(self):
        c = connected(Path(self.tmp) / "app2")
        with self.assertRaises(ControllerError):
            c.build_report("EURUSD")

    def test_cancel(self):
        c = connected(Path(self.tmp) / "app3")
        with self.assertRaises(TrainingCancelled):
            c.train(["EURUSD"], years=0.1, now=pd.Timestamp("2022-04-20", tz="UTC"), cancel=lambda: True)

    def test_promotion_saves_champion_and_enables_scan(self):
        c = connected(Path(self.tmp) / "app4")
        real = self.batch.results["EURUSD"]
        fake = mock.Mock(wraps=real)
        fake.promote, fake.model, fake.params, fake.summary, fake.holdout = True, DummyModel(1), real.params, real.summary, real.holdout
        fake.hardware, fake.data = real.hardware, real.data
        with mock.patch("app.controller.train_symbol", return_value=fake), mock.patch("app.controller.format_report", return_value="rapor"):
            b = c.train(["EURUSD"], years=0.1, now=pd.Timestamp("2022-04-20", tz="UTC"))
        self.assertTrue(b.promoted["EURUSD"])
        self.assertIn("MODEL ŞAMPİYON OLDU", b.report_text)
        self.assertIn("MODEL ŞAMPİYON OLDU", b.verdicts["EURUSD"])
        self.assertEqual(c.champion_info("EURUSD")["symbol"], "EURUSD")
        self.assertIsInstance(c.champion("EURUSD"), DummyModel)

    def test_retrain_due(self):
        c = connected(Path(self.tmp) / "app5")
        self.assertFalse(c.retrain_due())                                    # kapalı
        c.update_config(auto_retrain_days=7)
        self.assertTrue(c.retrain_due(NOW))                                  # hiç eğitilmemiş
        (c.dir / "train_state.json").write_text(json.dumps({"last_train": str(NOW)}))
        self.assertFalse(c.retrain_due(NOW + pd.Timedelta(days=6)))
        self.assertTrue(c.retrain_due(NOW + pd.Timedelta(days=7)))


if __name__ == "__main__":
    unittest.main()


class TestAnalyze(unittest.TestCase):
    """Videodaki gibi animasyonlu analiz: yön, giriş, SL, TP + haber/pencere/risk kapıları."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {"APPDATA": self.tmp})
        self.env.start()
        self.addCleanup(self.env.stop)

    def ctrl(self, signal=1, news="far", **bk):
        c = connected(tempfile.mkdtemp(dir=self.tmp), **bk)
        if signal is not None:
            c.models.save("champion_XAUUSD", DummyModel(signal))
        if news == "far":
            calendar(c, ["2022.03.18 16:30,USD,3,NFP uzak"], self.tmp)
        elif news == "near":
            calendar(c, ["2022.03.15 19:00,USD,3,FOMC yakın"], self.tmp)
        return c

    def test_model_direction_levels_gif(self):
        r = self.ctrl().analyze("XAUUSD", now=NOW)
        i = r.scene.idea
        self.assertEqual((i.side, i.source, i.tradable), (1, "model", True))
        self.assertTrue(np.isfinite([i.entry, i.sl, i.tp]).all() and i.sl < i.entry < i.tp)
        self.assertGreater(i.lots, 0)
        self.assertLessEqual(i.risk_pct, 2.0)
        self.assertEqual(r.gif.read_bytes()[:4], b"GIF8")
        for w in ("LONG", "Neden:", "Lot"):
            self.assertIn(w, r.summary)
        self.assertNotIn("DOĞRULANMADI", r.summary)                       # yön modelden: konfluans uyarısı gerekmez

    def test_short_model(self):
        i = self.ctrl(signal=-1).analyze("XAUUSD", now=NOW, make_gif=False).scene.idea
        self.assertTrue(i.tp < i.entry < i.sl)

    def test_news_blocks_but_still_draws(self):
        r = self.ctrl(news="near").analyze("XAUUSD", now=NOW)
        self.assertFalse(r.scene.idea.tradable)
        self.assertIn("haber", r.scene.idea.blocked)
        self.assertIn("İŞLEM ÖNERİLMEZ", r.summary)
        self.assertIsNone(r.scene.idea.lots)
        self.assertTrue(r.gif.exists())

    def test_no_calendar_window_stale_risk(self):
        r = self.ctrl(news=None).analyze("XAUUSD", now=NOW, make_gif=False)
        self.assertIn("haber takvimi yok", r.scene.idea.blocked)
        self.assertIn("pencere dışı", self.ctrl().analyze("XAUUSD", now=pd.Timestamp("2022-03-15 23:05", tz="UTC"), make_gif=False).scene.idea.blocked)
        self.assertIn("veri güncel değil", self.ctrl().analyze("XAUUSD", now=pd.Timestamp("2022-03-19 12:00", tz="UTC"), make_gif=False).scene.idea.blocked)
        self.assertIn("risk reddi", self.ctrl(balance=50.0).analyze("XAUUSD", now=NOW, make_gif=False).scene.idea.blocked)

    def test_without_champion_is_flagged_unproven(self):
        r = self.ctrl(signal=None).analyze("XAUUSD", now=NOW, make_gif=False)
        if r.scene.idea:
            self.assertEqual(r.scene.idea.source, "konfluans")
            self.assertIn("DOĞRULANMADI", r.summary)
        else:
            self.assertIn("Net yön yok", r.summary)

    def test_gif_optional_and_preconditions(self):
        self.assertIsNone(self.ctrl().analyze("XAUUSD", now=NOW, make_gif=False).gif)
        with self.assertRaises(ControllerError):
            make_ctrl().analyze("XAUUSD")
