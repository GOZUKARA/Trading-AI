import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from app.features import feature_columns
from app.modelstore import ModelStore, ModelStoreError
from app.models import (ConstantProb, DEFAULT_PARAMS, PARAM_SPACE, HybridModel, backend_name, choose_threshold,
                        fit_classifier, outcome_weights, recency_weights)
from app.secrets_store import SecretsStore
from app.symbols import get_spec
from app.train import (TrainingCancelled, benchmark_threads, edge_ok, estimate_seconds, format_report,
                       learning_curve, make_folds, should_promote, trade_stats, train_symbol, tune_params)
from tests.helpers_data import make_frames

SPEC = get_spec("EURUSD")
FAST = {"n_estimators": 25, "num_leaves": 7, "max_depth": 3, "min_samples_leaf": 80}


class FakeBackend:
    def protect(self, d): return bytes(b ^ 0x33 for b in d)
    def unprotect(self, d): return bytes(b ^ 0x33 for b in d)


def lab_df(r_long, bars=3, fast=False, valid=True):
    n = len(r_long)
    d = pd.DataFrame(index=range(n))
    for s, sign in (("long", 1), ("short", -1)):
        d[f"lab_{s}_r"] = np.asarray(r_long, float) * sign
        d[f"lab_{s}_bars"] = bars
        d[f"lab_{s}_valid"] = valid
        d[f"lab_{s}_out"] = np.where(np.asarray(r_long) * sign > 0, 1, -1)
        d[f"lab_{s}_fast"] = fast
    return d


class TestPieces(unittest.TestCase):
    def test_backend(self):
        self.assertIn(backend_name(), ("lightgbm", "sklearn"))

    def test_weights(self):
        w = recency_weights(100, 0.5)
        self.assertAlmostEqual(w.mean(), 1.0)
        self.assertTrue(np.all(np.diff(w) > 0))
        self.assertTrue(np.allclose(recency_weights(10, None), 1))
        o = outcome_weights(np.array([0.0, 1.0, -2.0, np.nan]), 0.5)
        self.assertAlmostEqual(o.mean(), 1.0)
        self.assertGreater(o[2], o[1])
        self.assertGreater(o[1], o[0])

    def test_constant_prob(self):
        clf = fit_classifier(np.zeros((5, 2)), np.ones(5), DEFAULT_PARAMS)
        self.assertIsInstance(clf, ConstantProb)
        self.assertTrue(np.allclose(clf.predict_proba(np.zeros((3, 2)))[:, 1], 1.0))
        pickle.loads(pickle.dumps(clf))

    def test_folds(self):
        f = make_folds(10000, 4, 0.4, 144)
        self.assertEqual(len(f), 4)
        for tr, te in f:
            self.assertLess(tr.max() + 144, te.min() + 1)       # embargo
            self.assertEqual(tr.min(), 0)
        self.assertTrue(all(f[i][1].max() < f[i + 1][1].min() for i in range(3)))
        self.assertEqual(f[-1][1].max(), 9999)

    def test_trade_stats_cooldown(self):
        d = lab_df([1, 2, -1, 3, -1, 2, 1, -1], bars=3)
        sig = np.array([1, 1, 1, 1, 0, 0, 1, 1])
        s = trade_stats(d, sig)
        # idx0 al (bar 3) -> idx 1,2 atla; idx3 al; idx6 al (3+3=6) ; idx7 atla
        self.assertEqual(s["n"], 3)
        self.assertAlmostEqual(s["total_r"], 1 + 3 + 1)
        self.assertAlmostEqual(s["win_rate"], 1.0)
        none = trade_stats(d, np.zeros(8))
        self.assertEqual((none["n"], none["mean_r"]), (0, 0.0))
        dd = trade_stats(lab_df([1, -1, -1, 1, 1, -1], bars=1), np.ones(6, int))
        self.assertAlmostEqual(dd["max_dd_r"], 2.0)

    def test_choose_threshold_prefers_real_edge(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 1, 4000)
        r = np.where(rng.uniform(0, 1, 4000) < p, 2.0, -1.0)          # p gerçek olasılık
        thr, _ = choose_threshold(p, np.zeros(4000), r, np.ones(4000, bool), 30)
        self.assertIsNotNone(thr)
        self.assertGreater(thr, 0.3)
        noise = np.where(rng.uniform(0, 1, 4000) < 0.25, 2.0, -1.0)    # p bilgisiz, beklenen R<0
        self.assertEqual(choose_threshold(p, np.zeros(4000), noise, np.ones(4000, bool), 30), (None, None))

    def test_promotion_rules(self):
        good = {"n": 60, "mean_r": 0.3, "auc_long": 0.6, "auc_short": 0.6}
        self.assertTrue(should_promote(good, None))
        self.assertFalse(should_promote({**good, "mean_r": -0.1}, None))
        self.assertFalse(should_promote({**good, "n": 5}, None))
        self.assertFalse(should_promote({**good, "auc_long": 0.5, "auc_short": 0.5}, None))
        champ = {"n": 80, "mean_r": 0.3, "auc_long": 0.6, "auc_short": 0.6}
        self.assertFalse(should_promote(good, champ))                              # kazanç yok
        self.assertTrue(should_promote({**good, "mean_r": 0.4}, champ))
        self.assertFalse(should_promote({**good, "mean_r": 0.5, "auc_long": 0.55, "auc_short": 0.55}, champ))  # AUC düştü
        self.assertTrue(edge_ok({"n": 50, "mean_r": 0.1, "auc": 0.55}))
        self.assertFalse(edge_ok({"n": 50, "mean_r": -0.1, "auc": 0.55}))
        self.assertFalse(edge_ok({}))


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prog = []
        cls.edge = train_symbol(make_frames(12000, seed=3, mu=0.0006), SPEC, params=FAST, n_folds=2,
                                min_trades=20, with_curve=True, progress=lambda s, f: cls.prog.append((s, f)))
        cls.rand = train_symbol(make_frames(12000, seed=3, mu=0.0), SPEC, params=FAST, n_folds=2, min_trades=20)

    def test_finds_planted_edge(self):
        s = self.edge.summary
        self.assertGreater(s["auc"], 0.6)
        self.assertGreater(s["mean_r"], 0.2)
        self.assertGreater(s["mean_r"], s["base_mean_r"] + 0.2)
        self.assertTrue(self.edge.edge and self.edge.promote)
        self.assertGreater(self.edge.holdout["mean_r"], 0.0)

    def test_no_fake_edge_on_random_walk(self):
        """Sızıntı/aşırı öğrenme bekçisi: kenarsız veride kenar BULUNMAMALI."""
        s = self.rand.summary
        self.assertTrue(0.43 < s["auc"] < 0.57, s["auc"])
        self.assertFalse(self.rand.edge)
        self.assertFalse(self.rand.promote)

    def test_label_shuffle_kills_edge(self):
        from app.features import build_features
        from app.labels import label_features
        from app.train import _entry_auc
        fr = make_frames(12000, seed=3, mu=0.0006)
        df = label_features(build_features(fr, SPEC), fr["5m"], SPEC)
        cut = int(len(df) * 0.7)
        real = _entry_auc(df.iloc[:cut - 144], df.iloc[cut:], FAST, 0)
        sh = df.copy()
        lab = [c for c in sh.columns if c.startswith("lab_") and c != "lab_entry_time"]
        perm = np.random.default_rng(0).permutation(len(sh))
        sh[lab] = sh[lab].iloc[perm].to_numpy()
        fake = _entry_auc(sh.iloc[:cut - 144], sh.iloc[cut:], FAST, 0)
        self.assertGreater(real, 0.65)
        self.assertLess(abs(fake - 0.5), 0.06)

    def test_no_label_columns_in_model_inputs(self):
        m = self.edge.model
        for c in m.entry_cols + m.trend_cols:
            self.assertFalse(c.startswith(("lab_", "raw_", "meta_")), c)
        self.assertTrue(set(m.trend_cols) <= set(m.entry_cols))

    def test_report_and_timing(self):
        t = self.edge.timings
        for k in ("ozellik", "etiket", "walk_forward", "final", "toplam"):
            self.assertGreater(t[k], 0)
        self.assertGreater(estimate_seconds(self.edge, 210000), t["toplam"])
        rep = format_report(self.edge)
        for w in ("Veri:", "Süre", "Walk-forward", "Holdout", "Tahmini eğitim süresi", "Veri etkisi"):
            self.assertIn(w, rep)
        self.assertIn("HAYIR", format_report(self.rand))
        self.assertEqual(len(self.edge.curve), 4)

    def test_learning_curve_more_data_not_worse(self):
        c = dict((f, a) for f, _, a in self.edge.curve)
        self.assertGreater(c[1.0], c[0.25] - 0.03)

    def test_progress_monotonic(self):
        fr = [f for _, f in self.prog]
        self.assertEqual(fr, sorted(fr))
        self.assertEqual(self.prog[-1], ("bitti", 1.0))

    def test_cancel(self):
        with self.assertRaises(TrainingCancelled):
            train_symbol(make_frames(8000, seed=1), SPEC, params=FAST, n_folds=2, cancel=lambda: True)

    def test_champion_comparison_same_holdout(self):
        r2 = train_symbol(make_frames(12000, seed=3, mu=0.0006), SPEC, params=FAST, n_folds=2, min_trades=20,
                          champion=self.edge.model)
        self.assertIsNotNone(r2.champion_holdout)
        self.assertEqual(r2.champion_holdout["rows"], r2.holdout["rows"])
        self.assertFalse(r2.promote)                       # aynı veri/aynı model: kazanç yok -> terfi yok

    def test_predict_shape(self):
        fr = make_frames(8000, seed=2)
        from app.features import build_features
        from app.labels import label_features
        df = label_features(build_features(fr, SPEC), fr["5m"], SPEC)
        p = self.edge.model.predict(df.iloc[:100])
        self.assertEqual(list(p.columns), ["p_long", "p_short", "p_up", "p_down", "signal"])
        self.assertTrue(p["signal"].isin([-1, 0, 1]).all())
        self.assertTrue(((p[["p_long", "p_short", "p_up", "p_down"]] >= 0) & (p[["p_long", "p_short", "p_up", "p_down"]] <= 1)).all().all())

    def test_untrained_raises_and_small_data(self):
        with self.assertRaises(RuntimeError):
            HybridModel().predict(pd.DataFrame({"a": [1]}))
        with self.assertRaises(ValueError):
            HybridModel(params=FAST).fit(self.edge_df_small())

    def edge_df_small(self):
        fr = make_frames(8000, seed=2)
        from app.features import build_features
        from app.labels import label_features
        return label_features(build_features(fr, SPEC), fr["5m"], SPEC).iloc[:300]


class TestTuning(unittest.TestCase):
    def test_random_search_bounds_and_default_kept_on_noise(self):
        from app.features import build_features
        from app.labels import label_features
        fr = make_frames(9000, seed=4, mu=0.0)
        df = label_features(build_features(fr, SPEC), fr["5m"], SPEC)
        best, log = tune_params(df, trials=3, seed=1, use_optuna=False)
        self.assertEqual(len(log), 4)                      # varsayılan + 3
        for p, a in log[1:]:
            for k, (lo, hi) in PARAM_SPACE.items():
                self.assertTrue(lo <= p[k] <= hi, (k, p[k]))
            self.assertTrue(0 <= a <= 1)
        base_auc = log[0][1]
        if max(a for _, a in log) <= base_auc + 0.002:
            self.assertEqual(best, log[0][0])

    def test_benchmark_threads(self):
        from app.features import build_features
        from app.labels import label_features
        fr = make_frames(9000, seed=4)
        df = label_features(build_features(fr, SPEC), fr["5m"], SPEC)
        b = benchmark_threads(df, FAST, rows=3000)
        self.assertGreater(b["1_cekirdek"], 0)
        self.assertGreater(b["tum_cekirdek"], 0)
        self.assertGreater(b["hizlanma"], 0)


class TestModelStore(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.ss = SecretsStore(self.d / "key.bin", FakeBackend())
        self.ms = ModelStore(self.d / "m", self.ss)

    def test_roundtrip(self):
        obj = {"a": np.arange(5), "b": ConstantProb(0.3)}
        self.ms.save("champion_XAUUSD", obj, {"auc": 0.6})
        got = self.ms.load("champion_XAUUSD")
        np.testing.assert_array_equal(got["a"], obj["a"])
        self.assertEqual(self.ms.meta("champion_XAUUSD")["auc"], 0.6)
        self.assertTrue(self.ms.exists("champion_XAUUSD"))

    def test_tamper_detected_before_unpickle(self):
        self.ms.save("m1", {"x": 1})
        p = self.d / "m" / "m1.model"
        raw = bytearray(p.read_bytes())
        raw[-3] ^= 0xFF
        p.write_bytes(bytes(raw))
        with mock.patch("app.modelstore.pickle.loads") as pl:
            with self.assertRaises(ModelStoreError):
                self.ms.load("m1")
            pl.assert_not_called()

    def test_forged_payload_rejected(self):
        """Saldırgan kötü niyetli pickle yazarsa (anahtarı yok) reddedilmeli."""
        self.ms.save("m2", {"x": 1})
        evil = pickle.dumps({"evil": True})
        (self.d / "m" / "m2.model").write_bytes(b"XAUM1\n" + b"0" * 64 + b"\n" + evil)
        with self.assertRaises(ModelStoreError):
            self.ms.load("m2")

    def test_other_key_rejected(self):
        self.ms.save("m3", {"x": 1})
        other = ModelStore(self.d / "m", SecretsStore(self.d / "key2.bin", FakeBackend()))
        with self.assertRaises(ModelStoreError):
            other.load("m3")

    def test_bad_names_and_missing(self):
        for bad in ("../x", "a/b", "", "a b", "x" * 80):
            with self.assertRaises(ModelStoreError):
                self.ms.save(bad, {})
        with self.assertRaises(ModelStoreError):
            self.ms.load("yok")
        (self.d / "m").mkdir(exist_ok=True)
        (self.d / "m" / "junk.model").write_bytes(b"hello")
        with self.assertRaises(ModelStoreError):
            self.ms.load("junk")

    def test_trained_model_persists(self):
        r = train_symbol(make_frames(8000, seed=2), SPEC, params=FAST, n_folds=2, min_trades=20)
        self.ms.save("champion_EURUSD", r.model)
        m = self.ms.load("champion_EURUSD")
        self.assertEqual(m.entry_cols, r.model.entry_cols)
        self.assertEqual((m.thr_long, m.thr_short), (r.model.thr_long, r.model.thr_short))


if __name__ == "__main__":
    unittest.main()
