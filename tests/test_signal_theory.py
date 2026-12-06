"""
Unit, Mathematical Identity & Strict Causality Tests for `strategies.signal_therory`
====================================================================================
Verifies:
  1. Zero look-ahead / zero repainting (`F(y[:t+1])[-1] == F(y)[t]` to ~1e-12) across
     all 6 signal-theory estimators.
  2. Exact mathematical identities (Wavelet QMF orthogonality, Savitzky-Golay exact
     quadratic derivative, Hodrick-Prescott exact one-sided linear system parity).
  3. End-to-end trade simulation & G Terminal `strategy_engine_registry` trace parity.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from strategies.signal_therory.filters import (
    _build_orthogonal_dwt_matrix,
    causal_detrended_fft_cycle,
    causal_epfft,
    causal_kalman_innovation,
    causal_macro_xcorr,
    causal_savgol_hp,
    causal_snr_regime,
    causal_wavelet_dwt,
)
from strategies.signal_therory import (
    run_xcorr_backtest,
    simulate_detrended_fft_cycle,
    simulate_epfft_scalp,
    simulate_kalman_scalp,
    simulate_macro_xcorr,
    simulate_savgol_hp,
    simulate_snr_regime,
    simulate_wavelet_dwt,
)
from strategy_engine_registry import STRATEGY_BY_ID, enrich_all_indicators, run_generic_strategy_trace


def _make_synthetic_ohlcv(n: int = 240, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    trend = 100.0 + 0.08 * t
    cycle = 2.8 * np.sin(2.0 * np.pi * t / 24.0)
    noise = rng.normal(0.0, 0.55, n)
    # Inject a few microstructure spikes for Kalman fade testing
    if n > 95:
        noise[95] = -3.8
    if n > 145:
        noise[145] = 4.1
    close = trend + cycle + noise
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + rng.uniform(0.1, 0.5, n)
    low = np.minimum(open_p, close) - rng.uniform(0.1, 0.5, n)
    vol = rng.integers(50_000, 250_000, n).astype(float)
    idx = pd.date_range("2026-06-01 09:30", periods=n, freq="5min", tz="America/New_York")
    return pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


@pytest.mark.parametrize(
    "name,fn",
    [
        ("epfft_hamming", lambda s: causal_epfft(s, window=64, window_type="hamming")),
        ("epfft_blackman", lambda s: causal_epfft(s, window=64, window_type="blackman")),
        ("kalman", lambda s: causal_kalman_innovation(s, z_window=40)),
        ("detrended_fft", lambda s: causal_detrended_fft_cycle(s, window=64, top_k=3)),
        ("snr_regime", lambda s: causal_snr_regime(s, lookback=20, sma_period=14)),
        ("wavelet_db4", lambda s: causal_wavelet_dwt(s, window=64, wavelet="db4", levels=3)),
        ("savgol", lambda s: causal_savgol_hp(s, window=21, method="savgol")),
        ("hp", lambda s: causal_savgol_hp(s, window=21, method="hp", hp_lambda=1600.0)),
    ],
)
def test_strict_zero_lookahead_causality(name, fn):
    df = _make_synthetic_ohlcv(200)
    s = df["close"]
    full = fn(s)
    for t in [70, 115, 160, 199]:
        partial = fn(s.iloc[: t + 1])
        a = full.iloc[t].to_numpy(dtype=float)
        b = partial.iloc[-1].to_numpy(dtype=float)
        mask = ~(np.isnan(a) & np.isnan(b))
        if np.any(mask):
            assert np.allclose(a[mask], b[mask], atol=1e-10, rtol=1e-10), f"Look-ahead leak in {name} at bar {t}"


def test_wavelet_qmf_orthogonality_and_zero_threshold_reconstruction():
    for wav in ("haar", "db2", "db4", "sym4"):
        w_mat = _build_orthogonal_dwt_matrix(64, wav)
        ident = w_mat.T @ w_mat
        assert np.allclose(ident, np.eye(64), atol=1e-12), f"{wav} matrix is not orthogonal"

    df = _make_synthetic_ohlcv(120)
    rec = causal_wavelet_dwt(df["close"], window=64, wavelet="db4", levels=3, thresh_scale=0.0)
    valid = rec["dwt_denoised"].dropna()
    orig = df["close"].loc[valid.index]
    assert np.allclose(valid.to_numpy(), orig.to_numpy(), atol=1e-10)


def test_savgol_exact_quadratic_and_hp_matrix_equivalence():
    t = np.arange(80, dtype=float)
    # Exact quadratic: y(t) = 50 + 0.4*t + 0.015*t^2  => dy/dt = 0.4 + 0.03*t
    y = pd.Series(50.0 + 0.4 * t + 0.015 * (t ** 2))
    out = causal_savgol_hp(y, window=21, method="savgol", polyorder=2, hp_lambda=1600.0)

    expected_dy = 0.4 + 0.03 * t[20:]
    assert np.allclose(out["savgol_trend"].iloc[20:].to_numpy(), y.iloc[20:].to_numpy(), atol=1e-9)
    assert np.allclose(out["savgol_slope"].iloc[20:].to_numpy(), expected_dy, atol=1e-9)

    # Verify HP at t = 55 matches explicit (I + lambda D^T D)^{-1} solve on y[35:56]
    w = 21
    d2 = np.zeros((w - 2, w))
    for r in range(w - 2):
        d2[r, r : r + 3] = [1.0, -2.0, 1.0]
    tau = np.linalg.solve(np.eye(w) + 1600.0 * (d2.T @ d2), y.iloc[35:56].to_numpy())
    assert np.isclose(out["hp_trend"].iloc[55], tau[-1], atol=1e-10)
    assert np.isclose(out["hp_slope"].iloc[55], tau[-1] - tau[-2], atol=1e-10)


def test_all_six_simulators_and_g_terminal_registry():
    df = _make_synthetic_ohlcv(240)
    for sim_fn in (
        simulate_epfft_scalp,
        simulate_kalman_scalp,
        simulate_detrended_fft_cycle,
        simulate_snr_regime,
        simulate_wavelet_dwt,
        simulate_savgol_hp,
    ):
        res = sim_fn(df, ticker="SYNTH")
        assert "trades" in res and "metrics" in res
        assert res["metrics"]["total_trades"] >= 0

    df_ind = enrich_all_indicators(df.iloc[:80])
    meta = {"ticker": "SYNTH", "display_name": "SYNTH", "sentiment": "NEUTRAL", "headline": "", "session_date": "2026-06-01"}
    for sid in (
        "epfft_scalp",
        "kalman_innovation",
        "detrended_fft_cycle",
        "snr_regime",
        "wavelet_dwt",
        "savgol_hp_trend",
        "macro_xcorr",
    ):
        assert sid in STRATEGY_BY_ID
        trace = run_generic_strategy_trace(sid, df_ind, meta, tf="5m", base_risk=250.0)
        assert len(trace["bars"]) == len(df_ind)
        assert "nodes" in trace["bt_layout"]


def test_macro_xcorr_lead_lag_detection_and_zero_lookahead():
    rng = np.random.default_rng(777)
    # 4 RTH sessions (78 5m bars/day = 312 RTH bars)
    days = [
        pd.date_range(f"2026-07-0{d} 09:30", periods=78, freq="5min", tz="America/New_York")
        for d in (1, 2, 3, 6)
    ]
    idx = days[0].append(days[1:]).sort_values()
    n = len(idx)

    r_ndx = rng.normal(0.0002, 0.003, n)
    r_vxn = -0.6 * r_ndx + rng.normal(0.0, 0.004, n)
    # Construct stock log returns strictly driven by 2-bar lagged risk-on macro impulse!
    true_lag = 2
    r_stk = np.zeros(n)
    for t in range(true_lag, n):
        r_stk[t] = 0.85 * r_ndx[t - true_lag] - 0.35 * r_vxn[t - true_lag] + rng.normal(0.0, 0.0007)

    nasdaq_px = pd.Series(450.0 * np.exp(np.cumsum(r_ndx)), index=idx)
    vix_px = pd.Series(20.0 * np.exp(np.cumsum(r_vxn)), index=idx)
    stk_px = pd.Series(120.0 * np.exp(np.cumsum(r_stk)), index=idx)

    full = causal_macro_xcorr(stk_px, nasdaq_px, vix_px, window=45, max_lag=4, mask_overnight_gaps=False)
    # 1. Must detect true_lag == 2 with high coupling & >99% Fisher-Z confidence
    tail_lags = full["best_lag"].iloc[120:]
    assert (tail_lags == true_lag).mean() > 0.90
    assert full["best_corr"].iloc[120:].mean() > 0.75
    assert (full["fisher_stat"].iloc[120:] > 2.58).all()

    # 2. Strict zero-lookahead truncation parity at arbitrary bar t
    for t in [110, 175, 259]:
        trunc = causal_macro_xcorr(
            stk_px.iloc[: t + 1],
            nasdaq_px.iloc[: t + 1],
            vix_px.iloc[: t + 1],
            window=45,
            max_lag=4,
            mask_overnight_gaps=False,
        )
        assert np.isclose(full["best_corr"].iloc[t], trunc["best_corr"].iloc[-1], atol=1e-12)
        assert int(full["best_lag"].iloc[t]) == int(trunc["best_lag"].iloc[-1])

    # 3. Verify reference `run_xcorr_backtest` and OHLCV `simulate_macro_xcorr`
    ref_df = pd.DataFrame({"nasdaq": nasdaq_px, "vix": vix_px, "stock": stk_px}, index=idx)
    bt_out = run_xcorr_backtest(ref_df, window=45, max_lag=4, corr_entry=0.60, impulse_thresh=0.8)
    assert "cum_ret" in bt_out.columns and bt_out["position"].abs().sum() > 0

    ohlcv = pd.DataFrame(
        {
            "open": stk_px.shift(1).bfill(),
            "high": stk_px * 1.002,
            "low": stk_px * 0.998,
            "close": stk_px,
            "volume": np.full(n, 100_000.0),
        },
        index=idx,
    )
    sim_res = simulate_macro_xcorr(ohlcv, ticker="LEADLAG", timeframe="5m", nasdaq_s=nasdaq_px, vix_s=vix_px)
    assert sim_res["metrics"]["total_trades"] > 0
