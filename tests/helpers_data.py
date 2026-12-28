"""Test verisi: gizli rejimli (kenarlı) ve saf rastgele (kenarsız) 5m seriler."""
import numpy as np
import pandas as pd

from app.timeframes import resample_ohlc


def make_frames(n=26000, seed=1, mu=0.0006, flip=1 / 36, sigma=0.001, base=1.10, spread=10):
    rng = np.random.default_rng(seed)
    state, st = np.empty(n), 1.0
    for i in range(n):
        if rng.random() < flip:
            st = rng.choice([-1.0, 1.0])
        state[i] = st
    r = rng.normal(0, sigma, n) + state * mu
    c = base * np.exp(np.cumsum(r))
    o = np.concatenate([[base], c[:-1]])
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, sigma * 0.4, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, sigma * 0.4, n)))
    t = pd.date_range("2023-01-02", periods=n, freq="5min", tz="UTC")
    f5 = pd.DataFrame({"time": t, "open": o, "high": h, "low": l, "close": c,
                       "tick_volume": rng.integers(50, 300, n), "spread": spread})
    return {"5m": f5, **{tf: resample_ohlc(f5, tf) for tf in ("1H", "2H", "4H")}}
