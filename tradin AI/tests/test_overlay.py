import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from app.animate import render_gif, render_png
from app.overlay import Idea, Scene, active_zones, build_scene, liquidity, make_idea, structure
from app.patterns import detect_patterns
from app.synthetic import SyntheticProvider
from app.timeframes import TF_MINUTES

U = timezone.utc
T0 = "2024-01-02 14:00"


def bars_from(h, l, c):
    n = len(c)
    o = np.concatenate([[c[0]], np.asarray(c[:-1], float)])
    return pd.DataFrame({"time": pd.date_range(T0, periods=n, freq="5min", tz="UTC"), "open": o, "high": h, "low": l, "close": c,
                         "tick_volume": 1, "spread": 10})


def flat(n=40, v=100.0):
    return [v + 0.5] * n, [v - 0.5] * n, [v] * n


def closes_path(path, warm=6, base=10.0):
    c = [base] * warm + list(path)
    prev, h, l = base, [], []
    for x in c:
        h.append(max(prev, x) + 0.3)
        l.append(min(prev, x) - 0.3)
        prev = x
    return bars_from(h, l, c)


class TestStructure(unittest.TestCase):
    UP = [12, 14, 16, 14, 12, 10, 12, 14, 17, 19]

    def test_bos_up_exact_and_causal(self):
        b = closes_path(self.UP)
        ev, sw = structure(b)
        self.assertEqual([(e["kind"], e["dir"]) for e in ev], [("BOS", 1)])
        self.assertAlmostEqual(ev[0]["level"], 16.3)
        self.assertEqual((ev[0]["from"], ev[0]["at"]), (8, 14))
        ev2, _ = structure(b.iloc[:14])                       # kırılış barından önce olay YOK
        self.assertEqual(ev2, [])

    def test_mss_after_trend_break(self):
        b = closes_path(self.UP + [17, 15, 13, 11, 9, 7])
        ev, _ = structure(b)
        self.assertEqual([(e["kind"], e["dir"]) for e in ev], [("BOS", 1), ("MSS", -1)])
        self.assertAlmostEqual(ev[1]["level"], 9.7)

    def test_mirror_is_bos_down(self):
        b = closes_path([20 - x for x in self.UP], base=10.0)
        ev, _ = structure(b)
        self.assertTrue(ev and ev[0]["kind"] == "BOS" and ev[0]["dir"] == -1)

    def test_future_mutation_does_not_change_past_events(self):
        rng = np.random.default_rng(3)
        c = 100 + np.cumsum(rng.normal(0, 0.4, 400))
        b = bars_from(c + 0.2, c - 0.2, c)
        full, _ = structure(b)
        m = b.copy()
        m.loc[300:, ["open", "high", "low", "close"]] *= 1.5
        mut, _ = structure(m)
        self.assertEqual([e for e in full if e["at"] < 300], [e for e in mut if e["at"] < 300])


class TestLiquidity(unittest.TestCase):
    def base(self):
        h, l, c = flat(40)
        h[10], c[10] = 105.0, 101.0
        l[20], c[20] = 95.0, 99.0
        return h, l, c

    def test_unswept_levels(self):
        h, l, c = self.base()
        bsl, ssl, sw = liquidity(bars_from(h, l, c))
        self.assertEqual([x["price"] for x in bsl], [105.0])
        self.assertEqual([x["price"] for x in ssl], [95.0])
        self.assertEqual(sw, [])

    def test_sweep_wick_then_close_back(self):
        h, l, c = self.base()
        h[35], c[35] = 106.0, 100.2                           # fitil 105'i aştı, kapanış altında
        bsl, ssl, sw = liquidity(bars_from(h, l, c))
        self.assertNotIn(105.0, [x["price"] for x in bsl])      # eski seviye artık alınmış
        self.assertEqual([x["price"] for x in bsl], [106.0])    # süpürmenin yaptığı yeni tepe yeni BSL olur
        self.assertEqual([(s["kind"], s["price"], s["at"], s["extreme"]) for s in sw], [("BSL", 105.0, 35, 106.0)])

    def test_close_above_is_breakout_not_sweep(self):
        h, l, c = self.base()
        h[35], c[35] = 106.0, 105.5
        _, _, sw = liquidity(bars_from(h, l, c))
        self.assertEqual(sw, [])

    def test_ssl_sweep(self):
        h, l, c = self.base()
        l[36], c[36] = 94.0, 99.8
        _, ssl, sw = liquidity(bars_from(h, l, c))
        self.assertEqual([(s["kind"], s["extreme"]) for s in sw], [("SSL", 94.0)])
        self.assertNotIn(95.0, [x["price"] for x in ssl])       # eski dip alındı; yeni dip (94) yeni SSL


class TestZones(unittest.TestCase):
    def test_filtering(self):
        t = pd.Timestamp(T0, tz="UTC")
        ns = lambda m: pd.Timestamp(t + pd.Timedelta(minutes=m)).as_unit("ns").value
        z = pd.DataFrame([
            dict(tf="5m", kind="fvg", dir=1, bottom=99.0, top=100.5, avail_ns=ns(-60), end_ns=ns(60)),      # aktif, içinde
            dict(tf="5m", kind="fvg", dir=1, bottom=90.0, top=91.0, avail_ns=ns(-60), end_ns=ns(60)),       # çok uzak
            dict(tf="5m", kind="ob", dir=-1, bottom=101.0, top=102.0, avail_ns=ns(30), end_ns=ns(90)),      # henüz bilinmiyor
            dict(tf="1H", kind="ob", dir=-1, bottom=101.0, top=102.0, avail_ns=ns(-60), end_ns=ns(-1)),     # bitmiş
            dict(tf="1H", kind="ifvg", dir=-1, bottom=101.0, top=102.0, avail_ns=ns(-60), end_ns=ns(60))])
        out = active_zones(z, t, 100.0, 1.0)
        self.assertEqual([(r["kind"], r["dir"]) for r in out], [("fvg", 1), ("ifvg", -1)])
        self.assertEqual(out[0]["dist"], 0.0)
        self.assertEqual(active_zones(None, t, 100.0, 1.0), [])


def zone(kind="fvg", d=1, bottom=99.6, top=100.4, dist=0.0, tf="5m"):
    return {"tf": tf, "kind": kind, "dir": d, "bottom": bottom, "top": top, "dist": dist, "avail_ns": 0, "end_ns": 1}


class TestIdea(unittest.TestCase):
    def setUp(self):
        h, l, c = flat(60)
        self.b = bars_from(h, l, c)
        self.ev = [{"kind": "BOS", "dir": 1, "level": 99, "from": 10, "at": 55}]
        self.sweeps = [{"kind": "SSL", "price": 98.5, "at": 57, "extreme": 98.0}]
        self.ssl = [{"price": 97.0, "from": 5}]

    def idea(self, **kw):
        a = dict(events=self.ev, bsl=[{"price": 105.0, "from": 3}], ssl=self.ssl, sweeps=self.sweeps, zones=[zone()], atr_v=1.0, htf_bias=1)
        a.update(kw)
        return make_idea(self.b, a["events"], a["bsl"], a["ssl"], a["sweeps"], a["zones"], a["atr_v"], a["htf_bias"],
                         a.get("model_side"), a.get("spread", 0.0))

    def test_long_levels(self):
        i, score, reasons = self.idea()
        self.assertEqual(score, 4)
        self.assertEqual((i.side, i.source, i.entry_type), (1, "konfluans", "piyasa"))
        self.assertAlmostEqual(i.entry, 100.0)
        self.assertAlmostEqual(i.sl, 97.75)                     # süpürme ucu - 0.25 ATR (bölge kenarı çok yakın: elendi)
        self.assertAlmostEqual(i.tp, 105.0)                     # karşı likidite, R:R >= 1.5
        self.assertAlmostEqual(i.rr, 5.0 / 2.25)
        self.assertIn("karşı likidite", i.tp_source)
        self.assertTrue(any("SSL" in r for r in reasons))

    def test_tp_falls_back_to_2r_when_liquidity_too_close(self):
        i, *_ = self.idea(bsl=[{"price": 103.0, "from": 3}])    # 3 / 2.25 = 1.33 < 1.5
        self.assertAlmostEqual(i.tp, 100.0 + 2 * 2.25)
        self.assertIn("2R", i.tp_source)

    def test_short_mirror(self):
        h, l, c = flat(60)
        b = bars_from(h, l, c)
        ev = [{"kind": "BOS", "dir": -1, "level": 101, "from": 10, "at": 55}]
        sw = [{"kind": "BSL", "price": 101.5, "at": 57, "extreme": 102.0}]
        i, score, _ = make_idea(b, ev, [{"price": 103.0, "from": 1}], [{"price": 95.0, "from": 2}], sw,
                                [zone("ob", -1, 99.7, 100.4)], 1.0, -1)
        self.assertEqual((score, i.side), (-4, -1))
        self.assertAlmostEqual(i.sl, 102.25)
        self.assertAlmostEqual(i.tp, 95.0)                      # SSL, 5 / 2.25
        self.assertGreater(i.sl, i.entry)
        self.assertLess(i.tp, i.entry)

    def test_no_direction_when_score_low(self):
        i, score, _ = self.idea(htf_bias=0, sweeps=[], zones=[])
        self.assertIsNone(i)
        self.assertEqual(score, 1)

    def test_model_overrides_confluence(self):
        i, *_ = self.idea(model_side=-1)
        self.assertEqual((i.side, i.source), (-1, "model"))
        self.assertGreater(i.sl, i.entry)

    def test_limit_entry_at_zone_edge(self):
        i, *_ = self.idea(zones=[zone(bottom=98.5, top=99.0, dist=1.0)])        # yapı + HTF + süpürme = 3, fiyat bölgede değil
        self.assertIsNotNone(i)
        self.assertEqual(i.side, 1)
        self.assertTrue(i.entry_type.startswith("limit"))
        self.assertAlmostEqual(i.entry, 99.0)
        self.assertLess(i.sl, i.entry)

    def test_sl_clamped_when_no_candidate(self):
        i, *_ = self.idea(sweeps=[{"kind": "SSL", "price": 99.9, "at": 57, "extreme": 99.8}], ssl=[], zones=[zone(bottom=99.9, top=100.2)])
        self.assertAlmostEqual(abs(i.entry - i.sl), 1.5)        # varsayılan 1.5 ATR

    def test_spread_added_for_long_market_entry(self):
        i, *_ = self.idea(spread=0.2)
        self.assertAlmostEqual(i.entry, 100.2)


class TestScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = SyntheticProvider(11)
        cls.fr = {tf: p.fetch("XAUUSD", tf, datetime(2022, 2, 14, tzinfo=U), datetime(2022, 3, 16, tzinfo=U)) for tf in ("5m", "1H", "4H")}
        cls.zones, _ = detect_patterns(cls.fr, ("5m", "1H"), ())
        cls.di = 6314
        cls.scene = build_scene(cls.fr["5m"], cls.zones, cls.fr, decision_idx=cls.di, symbol="XAUUSD")

    def test_scene_content(self):
        s = self.scene
        kinds = [i.kind for i in s.items]
        self.assertIn("structure", kinds)
        self.assertIn("zone", kinds)
        self.assertEqual(kinds[-2:], ["trade", "path"])
        self.assertEqual(kinds, sorted(kinds, key=["structure", "liquidity", "sweep", "zone", "trade", "path"].index))
        self.assertEqual(len(s.bars), 120)
        self.assertLessEqual(sum(k == "zone" for k in kinds), 4)
        i = s.idea
        self.assertTrue(np.isfinite([i.entry, i.sl, i.tp]).all())
        self.assertGreater(i.rr, 0)
        self.assertEqual(s.decision_time, self.fr["5m"]["time"].iloc[self.di] + pd.Timedelta(minutes=5))
        self.assertIn("R:R", s.verdict)

    def test_no_lookahead(self):
        """Karar barından sonraki veriyi bozmak sahneyi DEĞİŞTİRMEMELİ; kesik veriyle (bölgeler dahil) aynı sonuç."""
        b = self.fr["5m"]
        mut = b.copy()
        mut.loc[self.di + 1:, ["open", "high", "low", "close"]] *= 2.0
        s2 = build_scene(mut, self.zones, self.fr, decision_idx=self.di)
        sig = lambda s: ([(i.kind, i.label, round(i.x0, 6), round(i.x1, 6), round(i.y0, 6), round(i.y1, 6)) for i in s.items],
                         s.idea and (s.idea.side, round(s.idea.entry, 6), round(s.idea.sl, 6), round(s.idea.tp, 6)))
        self.assertEqual(sig(self.scene), sig(s2))
        cut = self.scene.decision_time
        tr = {tf: df[df["time"] + pd.Timedelta(minutes=TF_MINUTES[tf]) <= cut].reset_index(drop=True) for tf, df in self.fr.items()}
        zt, _ = detect_patterns(tr, ("5m", "1H"), ())
        s3 = build_scene(tr["5m"], zt, tr, symbol="XAUUSD")
        self.assertEqual(sig(self.scene), sig(s3))

    def test_no_idea_scene(self):
        h, l, c = flat(200)
        b = bars_from(h, l, c)
        s = build_scene(b, None, None)
        self.assertIsNone(s.idea)
        self.assertIn("Net yön yok", s.verdict)
        self.assertFalse(any(i.kind in ("trade", "path") for i in s.items))


class TestAnimation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Path(tempfile.mkdtemp())

    def test_gif_is_animated_and_small(self):
        TestScene.setUpClass()
        g = render_gif(TestScene.scene, self.d / "a.gif", fps=8)
        im = Image.open(g)
        n_items = len(TestScene.scene.items)
        from app.animate import STEPS
        expected = 5 + sum(STEPS[i.kind] for i in TestScene.scene.items) + 16           # özdeş ardışık kareler GIF'te birleşir
        total = 0
        for k in range(im.n_frames):
            im.seek(k)
            total += im.info["duration"]
        self.assertLessEqual(abs(total - expected * 120), 240)          # GIF süreleri 10 ms birimli (125 ms -> 120 ms)
        self.assertGreaterEqual(im.n_frames, 2 + n_items)
        self.assertLess(g.stat().st_size, 6 * 1024 * 1024)
        self.assertEqual(im.info.get("loop"), 0)
        im.seek(0); first = np.asarray(im.convert("RGB"), int)
        im.seek(im.n_frames - 1); last = np.asarray(im.convert("RGB"), int)
        self.assertGreater(np.abs(first - last).mean(), 1.0)            # gerçekten değişiyor (çizimler ekleniyor)
        im.seek(im.n_frames // 2); mid = np.asarray(im.convert("RGB"), int)
        self.assertGreater(np.abs(first - mid).mean(), 0.2)

    def test_png_and_empty_scene_and_blocked_banner(self):
        s = TestScene.scene
        p = render_png(s, self.d / "s.png")
        self.assertEqual(p.read_bytes()[:4], b"\x89PNG")
        h, l, c = flat(200)
        e = build_scene(bars_from(h, l, c), None, None)
        g = render_gif(e, self.d / "e.gif")
        im = Image.open(g)
        total = 0
        for k in range(im.n_frames):
            im.seek(k)
            total += im.info["duration"]
        self.assertLessEqual(abs(total - 21 * 120), 240)                 # giriş 5 + son 16 kare
        i = s.idea
        old = (i.tradable, i.blocked)
        i.tradable, i.blocked = False, "haber yasağı"
        try:
            self.assertTrue(render_gif(s, self.d / "b.gif").exists())
        finally:
            i.tradable, i.blocked = old


if __name__ == "__main__":
    unittest.main()
