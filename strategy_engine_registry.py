"""
Unified Multi-Strategy Behavior Tree & Signal Registry (strategy_engine_registry.py)
====================================================================================
Adapts the 16 strategies in STRATEGY_CATALOG (8 classic intraday strategies from
`gotti-visualize/strategies/` + 7 signal-theory DSP strategies + Kurisko Quad) into a
single causal, bar-by-bar execution engine that emits:
  - Strategy-specific Unreal-style Behavior Tree topology (`bt_nodes`, `bt_edges`)
  - Per-bar node states, active animated edges, live metrics, and click-to-inspect explanations
  - Strategy-specific price overlays (channels, ORB, Fib Golden Pocket, VWAP/EMAs, whole numbers)
  - Strategy-specific lower oscillator pane (Quad Stochastics, RVOL, RSI, MACD)
  - Real-time simulated or live-signal Entry / Partial TP / Stop / Exit actions & P&L

Strategies included:
  1. kurisko_quad       — Kurisko Quad Rotation (Holy Grail + 20/20 Flags)
  2. market_reactor     — Market Reactor (15m ORB Squeeze + Fundamental Fade + Gap Guard)
  3. institutional_v    — Institutional V-Recovery (Zed V2: VWAP Reclaim + RVOL + 2-Tier Exit)
  4. high_beta_catalyst — High-Beta Catalyst Open (Zed V1: V-Shape / Rally / 60-40 Scale)
  5. liquidity_sweep    — News + Liquidity Sweep & Reclaim (PDH/PDL/Swing Pools)
  6. mtf_key_levels     — News + MTF Key Levels & Fibonacci Golden Pocket (0.618–0.786)
  7. pb_vwap_ema        — PB Investing VWAP Retest & 8 EMA Momentum Scalp
  8. lance_scalps       — Lance Breitstein In-Play (3x RVOL Breakout & Exhaustion)
  9. macd_momentum      — MACD Crossover & Zero-Line Momentum (EMA 200 Trend Filter)
 10. epfft_scalp        — Causal End-Point FFT Trough Reversal
 11. kalman_innovation  — Kalman Filter Innovation ±2σ Fade
 12. detrended_fft_cycle— Detrended FFT Dominant Cycle
 13. snr_regime         — Signal-to-Noise Ratio Regime
 14. wavelet_dwt        — Wavelet (db4) Multi-Resolution Trend
 15. savgol_hp_trend    — Savitzky-Golay / Hodrick-Prescott Secular Trend
 16. macro_xcorr        — Macro Lead-Lag Cross-Correlation (needs a real NASDAQ/QQQ
                          column; disabled otherwise)

Every bar in a trace carries `action` (label), `action_kind` (ENTRY / EXIT / PARTIAL)
and `action_dir` (+1 long / -1 short) so executors never parse label text.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd

from strategies.kurisko_quad_rotation import (
    compute_kurisko_indicators,
    add_organized_channel_features,
)
from strategies.signal_therory.filters import (
    causal_epfft,
    causal_kalman_innovation,
    causal_detrended_fft_cycle,
    causal_snr_regime,
    causal_wavelet_dwt,
    causal_savgol_hp,
    causal_macro_xcorr,
)


def classify_action(action: Optional[str], dir_before: int, dir_after: int) -> Tuple[Optional[str], int]:
    """
    Explicit execution semantics for a bar's `action`, derived from the position
    direction before/after the bar instead of parsing the label text:
      ("ENTRY", +1/-1)   flat -> position (direction of the NEW position)
      ("EXIT", +1/-1)    position -> flat (direction of the CLOSED position)
      ("PARTIAL", +1/-1) position kept, reduced / stop moved (e.g. TP1 scale-out)
      (None, 0)          no action
    """
    if not action:
        return None, 0
    if dir_before == 0 and dir_after != 0:
        return "ENTRY", int(dir_after)
    if dir_before != 0 and dir_after == 0:
        return "EXIT", int(dir_before)
    if dir_before != 0 and dir_after != 0:
        return "PARTIAL", int(dir_before)
    return None, 0


def _cf(val, default=None):
    if val is None:
        return default
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 4)
    except Exception:
        return default


# ==============================================================================
# STRATEGY CATALOG METADATA
# ==============================================================================

STRATEGY_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "kurisko_quad",
        "name": "Kurisko Quad Rotation",
        "short": "KURISKO QUAD",
        "category": "Scalping / Channel",
        "description": "Holy Grail Quad Divergence (Long & Short Mirror) + V2 20/20 Bull/Bear Flags",
        "osc_title": "QUAD ROTATION STOCHASTICS (%D: 9,3 | 14,3 | 40,4 | 60,10)",
        "osc_range": [0, 100],
        "osc_zones": [[0, 20, "rgba(0,230,118,0.08)"], [80, 100, "rgba(255,59,92,0.08)"]],
        "osc_lines": [
            {"key": "d_9_3", "label": "9,3", "color": "#22d3ee", "width": 2.0},
            {"key": "d_14_3", "label": "14,3", "color": "#60a5fa", "width": 1.3},
            {"key": "d_40_4", "label": "40,4", "color": "#f59e0b", "width": 1.3},
            {"key": "d_60_10", "label": "60,10", "color": "#e879f9", "width": 2.0},
        ],
    },
    {
        "id": "market_reactor",
        "name": "Market Reactor (ORB + Fade)",
        "short": "MARKET REACTOR",
        "category": "News / ORB",
        "description": "15m Opening Range Breakout Squeeze, Gap-to-ATR Guard (>1.5x), & Fundamental Fade",
        "osc_title": "RELATIVE VOLUME (RVOL) & RSI(14)",
        "osc_range": [0, 100],
        "osc_zones": [[0, 30, "rgba(0,230,118,0.08)"], [70, 100, "rgba(255,59,92,0.08)"]],
        "osc_lines": [
            {"key": "rsi_14", "label": "RSI(14)", "color": "#22d3ee", "width": 1.8},
            {"key": "rvol_scaled", "label": "RVOL×25", "color": "#f59e0b", "width": 1.6},
        ],
    },
    {
        "id": "institutional_v",
        "name": "Institutional V-Recovery (Zed V2)",
        "short": "INST. V-RECOVERY",
        "category": "Opening / VWAP",
        "description": "VWAP Reclaim + RVOL ≥ 1.5 + Dynamic ATR Stop + 2-Tier Scaled Exit (+2% / +3.5%)",
        "osc_title": "RVOL (×25) & RSI(14) MOMENTUM",
        "osc_range": [0, 100],
        "osc_zones": [[0, 30, "rgba(0,230,118,0.08)"], [70, 100, "rgba(255,59,92,0.08)"]],
        "osc_lines": [
            {"key": "rsi_14", "label": "RSI(14)", "color": "#22d3ee", "width": 1.8},
            {"key": "rvol_scaled", "label": "RVOL×25", "color": "#e879f9", "width": 1.6},
        ],
    },
    {
        "id": "high_beta_catalyst",
        "name": "High-Beta Catalyst Open (Zed V1)",
        "short": "HIGH-BETA OPEN",
        "category": "Momentum / Open",
        "description": "Golden V-Shape, Straight Rally & Bull Flag (+1% BE Ratchet, +2% TP, -3.5% SL)",
        "osc_title": "RSI(14) & RVOL (×25)",
        "osc_range": [0, 100],
        "osc_zones": [[0, 30, "rgba(0,230,118,0.08)"], [70, 100, "rgba(255,59,92,0.08)"]],
        "osc_lines": [
            {"key": "rsi_14", "label": "RSI(14)", "color": "#00e676", "width": 1.8},
            {"key": "rvol_scaled", "label": "RVOL×25", "color": "#f59e0b", "width": 1.5},
        ],
    },
    {
        "id": "liquidity_sweep",
        "name": "News + Liquidity Sweep",
        "short": "LIQUIDITY SWEEP",
        "category": "SMC / Reversal",
        "description": "Detects stop-hunts below PDL/Swing Low or above PDH/Swing High followed by reclaim close",
        "osc_title": "RSI(14) & SWEEP EXHAUSTION",
        "osc_range": [0, 100],
        "osc_zones": [[0, 30, "rgba(0,230,118,0.08)"], [70, 100, "rgba(255,59,92,0.08)"]],
        "osc_lines": [
            {"key": "rsi_14", "label": "RSI(14)", "color": "#22d3ee", "width": 1.8},
            {"key": "d_9_3", "label": "Stoch 9,3", "color": "#e879f9", "width": 1.4},
        ],
    },
    {
        "id": "mtf_key_levels",
        "name": "MTF Key Levels & Fibonacci",
        "short": "MTF FIB LEVELS",
        "category": "Structure / Fib",
        "description": "Rolling Swing Anchors + 0.618–0.786 Golden Pocket Retracement & Reversal Bounce",
        "osc_title": "RSI(14) CONFLUENCE",
        "osc_range": [0, 100],
        "osc_zones": [[0, 30, "rgba(0,230,118,0.08)"], [70, 100, "rgba(255,59,92,0.08)"]],
        "osc_lines": [
            {"key": "rsi_14", "label": "RSI(14)", "color": "#f5c518", "width": 1.8},
            {"key": "d_9_3", "label": "Stoch 9,3", "color": "#22d3ee", "width": 1.4},
        ],
    },
    {
        "id": "pb_vwap_ema",
        "name": "PB Investing VWAP & 8 EMA",
        "short": "PB VWAP / 8EMA",
        "category": "Scalping / Trend",
        "description": "VWAP Retest Support Hold & 8 EMA Trend Continuation Scalp",
        "osc_title": "RSI(14) & RVOL (×25)",
        "osc_range": [0, 100],
        "osc_zones": [[0, 30, "rgba(0,230,118,0.08)"], [70, 100, "rgba(255,59,92,0.08)"]],
        "osc_lines": [
            {"key": "rsi_14", "label": "RSI(14)", "color": "#22d3ee", "width": 1.8},
            {"key": "rvol_scaled", "label": "RVOL×25", "color": "#60a5fa", "width": 1.5},
        ],
    },
    {
        "id": "lance_scalps",
        "name": "Lance Breitstein Scalps",
        "short": "LANCE SCALPS",
        "category": "In-Play / Tape",
        "description": "In-Play 3x RVOL Filter + Whole-Dollar Breakout & 3-Bar Parabolic Exhaustion Snapback",
        "osc_title": "RELATIVE VOLUME (RVOL×25, 75 = 3.0× IN-PLAY)",
        "osc_range": [0, 120],
        "osc_zones": [[75, 120, "rgba(245,197,24,0.12)"]],
        "osc_lines": [
            {"key": "rvol_scaled", "label": "RVOL×25", "color": "#f5c518", "width": 2.0},
            {"key": "rsi_14", "label": "RSI(14)", "color": "#22d3ee", "width": 1.3},
        ],
    },
    {
        "id": "macd_momentum",
        "name": "MACD Trend Momentum",
        "short": "MACD MOMENTUM",
        "category": "Momentum",
        "description": "MACD (12, 26, 9) Signal Crossover gated by 200 EMA Macro Trend + ATR Trailing Stop",
        "osc_title": "MACD (12, 26, 9) — LINE, SIGNAL & HISTOGRAM",
        "osc_range": None,  # Auto-scale around 0
        "osc_zones": [],
        "osc_lines": [
            {"key": "macd", "label": "MACD", "color": "#22d3ee", "width": 1.8},
            {"key": "macd_signal", "label": "Signal", "color": "#f59e0b", "width": 1.5},
            {"key": "macd_hist", "label": "Hist", "color": "#e879f9", "width": 1.3},
        ],
    },
    {
        "id": "epfft_scalp",
        "name": "EPFFT Sliding Window Scalper",
        "short": "EPFFT SCALP",
        "category": "Signal Theory / 1-5m",
        "description": "Causal End-Point FFT (Hamming Window + Spectral Denoising) Trough Reversal",
        "osc_title": "EPFFT REVERSAL FROM TROUGH & RETAINED HARMONICS",
        "osc_range": None,
        "osc_zones": [],
        "osc_lines": [
            {"key": "epfft_step", "label": "EPFFT ΔProj", "color": "#22d3ee", "width": 1.8},
            {"key": "epfft_reversal", "label": "Bounce vs Trough", "color": "#00e676", "width": 1.5},
        ],
    },
    {
        "id": "kalman_innovation",
        "name": "Kalman Filter Innovation Scalper",
        "short": "KALMAN ±2σ",
        "category": "Signal Theory / 1-5m",
        "description": "State-Space Kalman Hidden Price + ±2.0 SD Microstructure Innovation Fade",
        "osc_title": "KALMAN INNOVATION Z-SCORE (±2.0σ MEAN-REVERSION BANDS)",
        "osc_range": [-4, 4],
        "osc_zones": [[-4, -2, "rgba(0,230,118,0.10)"], [2, 4, "rgba(255,59,92,0.10)"]],
        "osc_lines": [
            {"key": "kalman_innov_z", "label": "Innov Z", "color": "#e879f9", "width": 2.0},
        ],
    },
    {
        "id": "detrended_fft_cycle",
        "name": "Detrended FFT Dominant Cycle",
        "short": "FFT CYCLE",
        "category": "Signal Theory / 1h-4h",
        "description": "Linear Detrend + Top-3 Dominant Harmonics IFFT Cycle Wave + SMA Baseline",
        "osc_title": "DETRENDED IFFT DOMINANT CYCLICAL WAVE",
        "osc_range": None,
        "osc_zones": [],
        "osc_lines": [
            {"key": "fft_cycle_wave", "label": "IFFT Cycle", "color": "#22d3ee", "width": 2.0},
            {"key": "fft_cycle_slope", "label": "Cycle Δ", "color": "#f59e0b", "width": 1.3},
        ],
    },
    {
        "id": "snr_regime",
        "name": "Signal-to-Noise Ratio (SNR) Regime",
        "short": "SNR REGIME",
        "category": "Signal Theory / 1h-4h",
        "description": "Rolling Signal-to-Noise Ratio vs Smoothed SMA Trend-Clarity Crossover",
        "osc_title": "SIGNAL-TO-NOISE RATIO (SNR vs SMA REGIME FILTER)",
        "osc_range": [0, 100],
        "osc_zones": [[0, 16, "rgba(148,163,184,0.10)"]],
        "osc_lines": [
            {"key": "snr", "label": "SNR", "color": "#00e676", "width": 2.0},
            {"key": "snr_sma", "label": "SNR SMA", "color": "#f59e0b", "width": 1.6},
        ],
    },
    {
        "id": "wavelet_dwt",
        "name": "Wavelet Multi-Resolution DWT",
        "short": "WAVELET DWT",
        "category": "Signal Theory / 1D-1W",
        "description": "Causal Daubechies-4 DWT Soft-Threshold Denoising & Approximation Slope",
        "osc_title": "WAVELET DWT DENOISED & APPROXIMATION SLOPE",
        "osc_range": None,
        "osc_zones": [],
        "osc_lines": [
            {"key": "dwt_slope", "label": "DWT Slope", "color": "#22d3ee", "width": 1.8},
            {"key": "dwt_approx_slope", "label": "Approx Slope", "color": "#e879f9", "width": 1.5},
        ],
    },
    {
        "id": "savgol_hp_trend",
        "name": "Savitzky-Golay / HP Secular Trend",
        "short": "SAVGOL / HP",
        "category": "Signal Theory / 1D-1W",
        "description": "Causal Right-Edge Savitzky-Golay Polynomial & One-Sided Hodrick-Prescott Slope",
        "osc_title": "SAVITZKY-GOLAY & HODRICK-PRESCOTT 1ST DERIVATIVE",
        "osc_range": None,
        "osc_zones": [],
        "osc_lines": [
            {"key": "savgol_slope", "label": "SavGol dP/dt", "color": "#00e676", "width": 1.8},
            {"key": "hp_slope", "label": "HP dτ/dt", "color": "#60a5fa", "width": 1.5},
        ],
    },
    {
        "id": "macro_xcorr",
        "name": "Macro Lead-Lag Cross-Correlation",
        "short": "MACRO XCORR",
        "category": "Signal Theory / Lead-Lag",
        "description": "NASDAQ + Inverted VXN/VIX Composite Impulse & Rolling Lead-Lag Coupling (ρ*, τ*, Fisher-Z). Disabled (never fires) unless the bars carry a real NASDAQ/QQQ column.",
        "osc_title": "MACRO COUPLING ρ* & SMOOTHED RISK-ON IMPULSE M̃",
        "osc_range": [-3, 3],
        "osc_zones": [[0.55, 3.0, "rgba(0,230,118,0.08)"], [-3.0, -1.0, "rgba(255,59,92,0.08)"]],
        "osc_lines": [
            {"key": "best_corr", "label": "Coupling ρ*", "color": "#22d3ee", "width": 2.0},
            {"key": "macro_impulse", "label": "Macro M̃", "color": "#f59e0b", "width": 1.6},
        ],
    },
]

STRATEGY_BY_ID = {s["id"]: s for s in STRATEGY_CATALOG}


# ==============================================================================
# SHARED EXTRA INDICATORS (RSI, MACD, RVOL, EMA8/9, SWING POOLS, FIB)
# ==============================================================================

def enrich_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the universal indicators every strategy in STRATEGY_CATALOG needs (strictly causal)."""
    out = compute_kurisko_indicators(df, macro_k_smooth=1)
    out = add_organized_channel_features(out, window=25, band_std=1.75, r2_min=0.35)

    c = out["close"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    v = out["volume"].astype(float).fillna(0.0)

    out["ema_8"] = c.ewm(span=8, adjust=False).mean()
    out["ema_9"] = c.ewm(span=9, adjust=False).mean()

    # RSI(14)
    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean().replace(0.0, np.nan)
    rs = gain / loss
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # RVOL (volume / 20-bar rolling average)
    vol_ma = v.rolling(20, min_periods=1).mean().replace(0.0, np.nan)
    out["rvol"] = (v / vol_ma).fillna(1.0).clip(0.0, 10.0)
    out["rvol_scaled"] = (out["rvol"] * 25.0).clip(0.0, 115.0)

    # Rolling 20-bar Swing High / Low Pools (lagged by 1 bar for sweep detection)
    out["swing_high"] = h.shift(1).rolling(20, min_periods=5).max()
    out["swing_low"] = l.shift(1).rolling(20, min_periods=5).min()

    # Rolling 30-bar Fib Golden Pocket (0.618 - 0.786 retracement)
    sh30 = h.rolling(30, min_periods=5).max()
    sl30 = l.rolling(30, min_periods=5).min()
    rng30 = (sh30 - sl30).clip(lower=1e-6)
    out["fib_618"] = sh30 - 0.618 * rng30
    out["fib_786"] = sh30 - 0.786 * rng30

    # Signal Theory DSP causal indicators (adaptive window when called on single session)
    ep_win = 64 if len(out) >= 70 else max(16, len(out) // 2)
    for k, v_s in causal_epfft(c, window=ep_win).items():
        out[k] = v_s
    for k, v_s in causal_kalman_innovation(c, z_window=min(50, max(12, len(out) // 2))).items():
        out[k] = v_s
    fft_win = 64 if len(out) >= 70 else max(32, len(out) // 2)
    for k, v_s in causal_detrended_fft_cycle(c, window=fft_win, baseline_sma=min(50, max(10, len(out) // 3))).items():
        out[k] = v_s
    for k, v_s in causal_snr_regime(c, lookback=20, sma_period=14).items():
        out[k] = v_s
    dwt_win = 64 if len(out) >= 70 else (32 if len(out) >= 36 else 16)
    for k, v_s in causal_wavelet_dwt(c, window=dwt_win).items():
        out[k] = v_s
    sg_win = min(21, max(7, len(out) // 3))
    for k, v_s in causal_savgol_hp(c, window=sg_win).items():
        out[k] = v_s

    # Macro lead-lag needs a REAL NASDAQ/QQQ series aligned to these bars. Without one the
    # strategy is disabled (neutral columns, never fires) instead of correlating the stock
    # with its own lag. No bfill anywhere: back-filling leaks future bars into the past.
    xc_win = min(40, max(12, len(out) // 3))
    n_name = next((col for col in ("nasdaq", "qqq", "QQQ") if col in out.columns), None)
    if n_name is not None and out[n_name].notna().any():
        n_col = out[n_name].astype(float)
        v_col = (
            out["vix"].astype(float)
            if "vix" in out.columns
            else (c.pct_change().rolling(10, min_periods=2).std().fillna(0.01) * 1000.0 + 15.0)
        )
        for k, v_s in causal_macro_xcorr(c, n_col, v_col, window=xc_win, max_lag=4).items():
            out[k] = v_s
        out["macro_xcorr_enabled"] = True
    else:
        for k in ("r_stock", "z_nasdaq", "z_vix", "z_stock", "macro_signal", "macro_impulse_raw",
                  "best_corr", "fisher_z", "fisher_stat"):
            out[k] = np.nan
        out["macro_impulse"] = 0.0
        out["best_lag"] = 0
        out["lag_stable"] = False
        out["macro_xcorr_enabled"] = False

    return out


# ==============================================================================
# GENERIC STRATEGY POSITION MANAGER + TREE TRACE BUILDER
# ==============================================================================

def _generic_bt_layout(
    strat_id: str,
    b2_title: str,
    b2_dec: str,
    b2_tasks: List[Tuple[str, str]],
    b3_title: str,
    b3_dec: str,
    b3_tasks: List[Tuple[str, str]],
) -> Tuple[List[Dict[str, Any]], List[List[str]]]:
    """Produces a clean, non-overlapping 4-column Unreal Behavior Tree layout."""
    nodes = [
        {"id": "root", "num": 0, "title": "ROOT: BAR TICK", "role": "root", "x": 50, "y": 8, "decorator": None},
        {"id": "selector", "num": 1, "title": f"{STRATEGY_BY_ID[strat_id]['short']} ROUTER", "role": "selector", "x": 50, "y": 22, "decorator": "Priority Selector"},

        # Col 1: Manage Open Position
        {"id": "manage", "num": 2, "title": "Manage Position", "role": "sequence", "x": 14, "y": 42, "decorator": "Open Position?"},
        {"id": "stop_check", "num": 3, "title": "Stop / Trail Check", "role": "task", "x": 14, "y": 60, "decorator": None},
        {"id": "tp_check", "num": 4, "title": "TP / Scale-Out", "role": "task", "x": 14, "y": 76, "decorator": None},
        {"id": "eod_check", "num": 5, "title": "BE Ratchet / EOD", "role": "task", "x": 14, "y": 91, "decorator": None},

        # Col 2: Primary Setup Branch
        {"id": "branch_a", "num": 6, "title": b2_title, "role": "sequence", "x": 39, "y": 42, "decorator": b2_dec},
        {"id": "a_step1", "num": 7, "title": b2_tasks[0][1], "role": "task", "x": 39, "y": 60, "decorator": None},
        {"id": "a_step2", "num": 8, "title": b2_tasks[1][1], "role": "task", "x": 39, "y": 76, "decorator": None},
        {"id": "a_step3", "num": 9, "title": b2_tasks[2][1], "role": "task", "x": 39, "y": 91, "decorator": None},

        # Col 3: Secondary / Mirror Setup Branch
        {"id": "branch_b", "num": 10, "title": b3_title, "role": "sequence", "x": 64, "y": 42, "decorator": b3_dec},
        {"id": "b_step1", "num": 11, "title": b3_tasks[0][1], "role": "task", "x": 64, "y": 62, "decorator": None},
        {"id": "b_step2", "num": 12, "title": b3_tasks[1][1], "role": "task", "x": 64, "y": 80, "decorator": None},

        # Col 4: Wait
        {"id": "wait", "num": 13, "title": "Wait Next Bar", "role": "task", "x": 87, "y": 42, "decorator": None},
    ]
    edges = [
        ["root", "selector"],
        ["selector", "manage"],
        ["selector", "branch_a"],
        ["selector", "branch_b"],
        ["selector", "wait"],
        ["manage", "stop_check"],
        ["stop_check", "tp_check"],
        ["tp_check", "eod_check"],
        ["branch_a", "a_step1"],
        ["a_step1", "a_step2"],
        ["a_step2", "a_step3"],
        ["branch_b", "b_step1"],
        ["b_step1", "b_step2"],
    ]
    return nodes, edges


def run_generic_strategy_trace(
    strat_id: str,
    df: pd.DataFrame,
    meta: Dict[str, Any],
    tf: str,
    base_risk: float = 250.0,
    eod_on_last_bar: bool = True,
) -> Dict[str, Any]:
    """
    Causal bar-by-bar simulation and Behavior Tree trace generator for every
    non-Kurisko strategy in STRATEGY_CATALOG (classic intraday + signal-theory).

    `eod_on_last_bar` force-closes any open position on the final bar (backtest /
    replay semantics). The live engine passes False: there the final bar is just the
    latest bar, and closing on it would flatten every live entry one bar later.
    """
    spec_map = {
        "market_reactor": (
            "ORB Squeeze", "Gap < 1.5x ATR?",
            [("a1", "15m ORH/ORL Set"), ("a2", "RVOL ≥ 1.2x"), ("a3", "ORB Breakout Entry")],
            "News Fade", "Exhausted / Counter?",
            [("b1", "RSI Extreme"), ("b2", "Fade Reversal Entry")],
        ),
        "institutional_v": (
            "VWAP V-Recovery", "09:35–11:30 & RVOL?",
            [("a1", "V-Bottom Sweep"), ("a2", "VWAP Reclaim"), ("a3", "Enter Long (2-Tier)")],
            "Time & Trail Guard", "Position Filter",
            [("b1", "RVOL ≥ 1.5x Check"), ("b2", "EMA9 Runner Trail")],
        ),
        "high_beta_catalyst": (
            "Golden V / Rally", "Open Catalyst?",
            [("a1", "Dip Below Open"), ("a2", "Reclaim Above Open"), ("a3", "60/40 Entry (+2% TP)")],
            "Bull Flag Scale", "VWAP Support?",
            [("b1", "Pullback to 20 EMA"), ("b2", "Continuation Entry")],
        ),
        "liquidity_sweep": (
            "Bull Sweep Reclaim", "Below Pool Low?",
            [("a1", "Sweep Swing/PDL"), ("a2", "Long Lower Wick"), ("a3", "Reclaim Long Entry")],
            "Bear Sweep Reclaim", "Above Pool High?",
            [("b1", "Sweep Swing/PDH"), ("b2", "Reject Short Entry")],
        ),
        "mtf_key_levels": (
            "Fib Golden Pocket", "0.618–0.786 Zone?",
            [("a1", "In Golden Pocket"), ("a2", "RSI < 45 Support"), ("a3", "Fib Bounce Long")],
            "Key Resistance", "Swing High Test?",
            [("b1", "RSI > 65 Extended"), ("b2", "Rejection Short")],
        ),
        "pb_vwap_ema": (
            "VWAP Retest Long", "Close ≥ VWAP?",
            [("a1", "Touch VWAP Support"), ("a2", "Bull Candle Hold"), ("a3", "VWAP Scalp Entry")],
            "8 EMA Pullback", "8 EMA > 20 EMA?",
            [("b1", "Dip to 8 EMA"), ("b2", "8 EMA Scalp Entry")],
        ),
        "lance_scalps": (
            "Whole-$ Breakout", "In-Play Vol ≥ 2.5x?",
            [("a1", "Near Whole Dollar"), ("a2", "Vol Surge Break"), ("a3", "Breakout Scalp")],
            "Exhaustion Snap", "3 Red Bars + Vol?",
            [("b1", "Parabolic Flush"), ("b2", "Snapback Long")],
        ),
        "macd_momentum": (
            "MACD Bull Cross", "Close > 200 EMA?",
            [("a1", "MACD > Signal"), ("a2", "Hist Expanding"), ("a3", "Momentum Long")],
            "MACD Bear Cross", "Close < 200 EMA?",
            [("b1", "MACD < Signal"), ("b2", "Momentum Short")],
        ),
        "epfft_scalp": (
            "EPFFT Trough Turn", "Hamming Denoised?",
            [("a1", "Proj > Curr"), ("a2", "Bounce ≥ Thresh"), ("a3", "EPFFT Long Entry")],
            "Spectral Monitor", "Curve Rollover?",
            [("b1", "Harmonics Active"), ("b2", "Hold / Turn Guard")],
        ),
        "kalman_innovation": (
            "Kalman -2σ Fade", "Innov Z ≤ -2.0?",
            [("a1", "Below Kalman Est"), ("a2", "Z ≤ -2.0 Spike"), ("a3", "Fade Long Entry")],
            "Kalman +2σ Fade", "Innov Z ≥ +2.0?",
            [("b1", "Z ≥ +2.0 Spike"), ("b2", "Fade Short Entry")],
        ),
        "detrended_fft_cycle": (
            "IFFT Cycle Trough", "Close > Trend SMA?",
            [("a1", "Wave < 0 Trough"), ("a2", "IFFT Turns Up"), ("a3", "Cycle Swing Long")],
            "Cycle Peak Watch", "Wave > 0?",
            [("b1", "Positive Phase"), ("b2", "Await Half-Cycle")],
        ),
        "snr_regime": (
            "SNR Trend Break", "SNR ≥ Noise Floor?",
            [("a1", "SNR > SNR SMA"), ("a2", "Momentum > 0"), ("a3", "Regime Long Entry")],
            "Regime Chop Filter", "SNR < SMA?",
            [("b1", "Low-SNR Chop"), ("b2", "Stand Aside")],
        ),
        "wavelet_dwt": (
            "DWT Approx Trend", "db4 Soft-Thresh?",
            [("a1", "DWT > Baseline"), ("a2", "Approx Slope > 0"), ("a3", "Wavelet Long")],
            "Detail Noise Gate", "Pullback Ignored?",
            [("b1", "Detail Shrunk"), ("b2", "Hold Secular")],
        ),
        "savgol_hp_trend": (
            "SavGol / HP Trend", "Causal Window?",
            [("a1", "SavGol dP/dt > 0"), ("a2", "HP dτ/dt > 0"), ("a3", "Secular Long")],
            "Slope Rollover", "Derivative ≤ 0?",
            [("b1", "Slope Negative"), ("b2", "Rotate to Cash")],
        ),
        "macro_xcorr": (
            "Macro Lead Long", "ρ* ≥ 0.55 & Fisher?",
            [("a1", "Coupling ρ* ≥ 0.55"), ("a2", "3-Bar Lag τ* ≥ 1"), ("a3", "M̃ > +1σ Long")],
            "Macro Lead Short", "M̃ < -1σ Risk-Off?",
            [("b1", "Coupled + τ* ≥ 1"), ("b2", "M̃ < -1σ Short")],
        ),
    }

    b2_t, b2_d, b2_tasks, b3_t, b3_d, b3_tasks = spec_map[strat_id]
    bt_nodes, bt_edges = _generic_bt_layout(strat_id, b2_t, b2_d, b2_tasks, b3_t, b3_d, b3_tasks)

    # Opening range (first 15m or first 3 bars)
    open_bars = df.iloc[: min(len(df), 15 if tf == "1m" else 3)]
    or_high = float(open_bars["high"].max()) if not open_bars.empty else float(df.iloc[0]["high"])
    or_low = float(open_bars["low"].min()) if not open_bars.empty else float(df.iloc[0]["low"])
    day_open = float(df.iloc[0]["open"])

    pos: Optional[Dict[str, Any]] = None
    closed: List[Dict[str, Any]] = []
    cum_realized = 0.0
    bars_out: List[Dict[str, Any]] = []
    events_out: List[Dict[str, Any]] = []
    trades_today = 0

    for i in range(len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1] if i > 0 else row
        prev2 = df.iloc[i - 2] if i > 1 else prev
        ts = df.index[i]
        t_str = ts.strftime("%H:%M")

        o_p, h_p, l_p, c_p = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        atr = max(float(row["atr_14"]) if not np.isnan(row["atr_14"]) else c_p * 0.004, 0.02)
        vwap = float(row["vwap"])
        ema8, ema9, ema20, ema50, ema200 = float(row["ema_8"]), float(row["ema_9"]), float(row["ema_20"]), float(row["ema_50"]), float(row["ema_200"])
        rsi = float(row["rsi_14"])
        rvol = float(row["rvol"])
        sw_h = float(row["swing_high"]) if not np.isnan(row["swing_high"]) else h_p
        sw_l = float(row["swing_low"]) if not np.isnan(row["swing_low"]) else l_p
        fib618 = float(row["fib_618"])
        fib786 = float(row["fib_786"])
        macd, macd_sig, macd_h = float(row["macd"]), float(row["macd_signal"]), float(row["macd_hist"])
        prev_macd, prev_sig = float(prev["macd"]), float(prev["macd_signal"])

        pos_before = pos is not None
        dir_before = int(pos["direction"]) if pos is not None else 0
        action: Optional[str] = None
        active_edges: List[str] = ["root->selector"]

        # ── 1. MANAGE OPEN POSITION ──────────────────────────────────────────
        stop_hit = tp_hit = be_hit = eod_hit = False
        if pos is not None:
            active_edges.append("selector->manage")
            is_eod = (ts.hour == 15 and ts.minute >= 55) or (eod_on_last_bar and i == len(df) - 1)
            if is_eod:
                eod_hit = True
                px = c_p
                pnl = ((px - pos["entry_price"]) if pos["direction"] == 1 else (pos["entry_price"] - px)) * pos["shares"]
                pos["realized_pnl"] += pnl
                cum_realized += pnl
                closed.append({
                    "dir": pos["side"], "setup": pos["setup"],
                    "entry_bar": pos["entry_bar"], "entry_time": pos["entry_time"],
                    "exit_bar": i, "exit_time": t_str,
                    "entry": round(pos["entry_price"], 2), "exit": round(px, 2),
                    "initial_stop": round(pos["initial_stop"], 2), "qty": int(pos["initial_shares"]),
                    "tp1": pos["tp1_taken"], "reason": "EOD_FLATTEN",
                    "pnl": round(pos["realized_pnl"], 2),
                    "r_multiple": round(pos["realized_pnl"] / max(base_risk, 1.0), 3),
                })
                action = "EOD_FLATTEN"
                pos = None
            elif pos["direction"] == 1:
                if l_p <= pos["stop_price"]:
                    stop_hit = True
                    px = min(o_p, pos["stop_price"])
                    pnl = (px - pos["entry_price"]) * pos["shares"]
                    pos["realized_pnl"] += pnl
                    cum_realized += pnl
                    reason = "TRAILING_STOP" if pos["tp1_taken"] else "STOP_LOSS"
                    closed.append({
                        "dir": "LONG", "setup": pos["setup"],
                        "entry_bar": pos["entry_bar"], "entry_time": pos["entry_time"],
                        "exit_bar": i, "exit_time": t_str,
                        "entry": round(pos["entry_price"], 2), "exit": round(px, 2),
                        "initial_stop": round(pos["initial_stop"], 2), "qty": int(pos["initial_shares"]),
                        "tp1": pos["tp1_taken"], "reason": reason,
                        "pnl": round(pos["realized_pnl"], 2),
                        "r_multiple": round(pos["realized_pnl"] / max(base_risk, 1.0), 3),
                    })
                    action = reason
                    pos = None
                elif not pos["tp1_taken"] and h_p >= pos["tp_price"]:
                    tp_hit = True
                    sell_sh = max(1, pos["shares"] // 2)
                    pnl = (pos["tp_price"] - pos["entry_price"]) * sell_sh
                    pos["realized_pnl"] += pnl
                    cum_realized += pnl
                    pos["shares"] -= sell_sh
                    pos["tp1_taken"] = True
                    pos["stop_price"] = max(pos["stop_price"], pos["entry_price"])
                    action = "TP1_PARTIAL_50"
                    if pos["shares"] == 0:
                        closed.append({
                            "dir": "LONG", "setup": pos["setup"],
                            "entry_bar": pos["entry_bar"], "entry_time": pos["entry_time"],
                            "exit_bar": i, "exit_time": t_str,
                            "entry": round(pos["entry_price"], 2), "exit": round(pos["tp_price"], 2),
                            "initial_stop": round(pos["initial_stop"], 2), "qty": int(pos["initial_shares"]),
                            "tp1": True, "reason": "TAKE_PROFIT",
                            "pnl": round(pos["realized_pnl"], 2),
                            "r_multiple": round(pos["realized_pnl"] / max(base_risk, 1.0), 3),
                        })
                        pos = None
                elif pos["tp1_taken"]:
                    be_hit = True
                    pos["stop_price"] = max(pos["stop_price"], pos["entry_price"], l_p - 0.75 * atr)
            else:  # SHORT
                if h_p >= pos["stop_price"]:
                    stop_hit = True
                    px = max(o_p, pos["stop_price"])
                    pnl = (pos["entry_price"] - px) * pos["shares"]
                    pos["realized_pnl"] += pnl
                    cum_realized += pnl
                    reason = "TRAILING_STOP" if pos["tp1_taken"] else "STOP_LOSS"
                    closed.append({
                        "dir": "SHORT", "setup": pos["setup"],
                        "entry_bar": pos["entry_bar"], "entry_time": pos["entry_time"],
                        "exit_bar": i, "exit_time": t_str,
                        "entry": round(pos["entry_price"], 2), "exit": round(px, 2),
                        "initial_stop": round(pos["initial_stop"], 2), "qty": int(pos["initial_shares"]),
                        "tp1": pos["tp1_taken"], "reason": reason,
                        "pnl": round(pos["realized_pnl"], 2),
                        "r_multiple": round(pos["realized_pnl"] / max(base_risk, 1.0), 3),
                    })
                    action = reason
                    pos = None
                elif not pos["tp1_taken"] and l_p <= pos["tp_price"]:
                    tp_hit = True
                    cov_sh = max(1, pos["shares"] // 2)
                    pnl = (pos["entry_price"] - pos["tp_price"]) * cov_sh
                    pos["realized_pnl"] += pnl
                    cum_realized += pnl
                    pos["shares"] -= cov_sh
                    pos["tp1_taken"] = True
                    pos["stop_price"] = min(pos["stop_price"], pos["entry_price"])
                    action = "TP1_PARTIAL_50"
                    if pos["shares"] == 0:
                        closed.append({
                            "dir": "SHORT", "setup": pos["setup"],
                            "entry_bar": pos["entry_bar"], "entry_time": pos["entry_time"],
                            "exit_bar": i, "exit_time": t_str,
                            "entry": round(pos["entry_price"], 2), "exit": round(pos["tp_price"], 2),
                            "initial_stop": round(pos["initial_stop"], 2), "qty": int(pos["initial_shares"]),
                            "tp1": True, "reason": "TAKE_PROFIT",
                            "pnl": round(pos["realized_pnl"], 2),
                            "r_multiple": round(pos["realized_pnl"] / max(base_risk, 1.0), 3),
                        })
                        pos = None
                elif pos["tp1_taken"]:
                    be_hit = True
                    pos["stop_price"] = min(pos["stop_price"], pos["entry_price"], h_p + 0.75 * atr)

        # ── 2. EVALUATE STRATEGY-SPECIFIC ENTRY SIGNALS (WHEN FLAT) ──────────
        a1_ok = a2_ok = a3_ok = b1_ok = b2_ok = False
        new_sig: Optional[Tuple[int, float, float, str]] = None  # (dir, sl, tp, label)

        if not pos_before and i >= 5 and trades_today < 4 and ts.hour < 15:
            if strat_id == "market_reactor":
                a1_ok = i >= (15 if tf == "1m" else 3)
                a2_ok = rvol >= 1.2
                a3_ok = a1_ok and a2_ok and c_p > or_high and float(prev["close"]) <= or_high
                b1_ok = rsi >= 72.0 or rsi <= 28.0
                b2_ok = b1_ok and ((rsi >= 72.0 and c_p < o_p) or (rsi <= 28.0 and c_p > o_p))
                if a3_ok:
                    new_sig = (1, min(or_low, c_p - 1.5 * atr), c_p + 2.2 * atr, "ORB_SQUEEZE_LONG")
                elif b2_ok:
                    d_dir = -1 if rsi >= 72.0 else 1
                    new_sig = (d_dir, c_p - d_dir * 1.4 * atr, c_p + d_dir * 2.0 * atr, "FUNDAMENTAL_FADE")

            elif strat_id == "institutional_v":
                a1_ok = l_p < vwap or float(prev["low"]) < vwap
                a2_ok = c_p > vwap and float(prev["close"]) <= vwap
                b1_ok = rvol >= 1.4
                a3_ok = a1_ok and a2_ok and b1_ok
                if a3_ok:
                    new_sig = (1, min(l_p, vwap) - 1.0 * atr, c_p * 1.015, "VWAP_V_RECOVERY_LONG")

            elif strat_id == "high_beta_catalyst":
                a1_ok = float(prev["low"]) < day_open
                a2_ok = c_p > day_open and c_p > o_p
                a3_ok = a1_ok and a2_ok and rvol >= 1.2
                b1_ok = l_p <= ema20 + 0.3 * atr and c_p >= ema20 and c_p > vwap
                b2_ok = b1_ok and c_p > o_p and float(prev["close"]) < float(prev["open"])
                if a3_ok:
                    new_sig = (1, min(l_p, float(prev["low"])) - 0.8 * atr, c_p * 1.018, "GOLDEN_V_LONG")
                elif b2_ok:
                    new_sig = (1, ema20 - 1.0 * atr, c_p + 2.0 * atr, "CATALYST_BULL_FLAG")

            elif strat_id == "liquidity_sweep":
                a1_ok = l_p < sw_l
                a2_ok = (min(o_p, c_p) - l_p) >= 0.35 * max(h_p - l_p, 1e-6)
                a3_ok = a1_ok and c_p > sw_l and a2_ok
                b1_ok = h_p > sw_h
                b2_ok = b1_ok and c_p < sw_h and (h_p - max(o_p, c_p)) >= 0.35 * max(h_p - l_p, 1e-6)
                if a3_ok:
                    new_sig = (1, l_p - 0.35 * atr, c_p + 2.0 * atr, "LIQ_SWEEP_LONG")
                elif b2_ok:
                    new_sig = (-1, h_p + 0.35 * atr, c_p - 2.0 * atr, "LIQ_SWEEP_SHORT")

            elif strat_id == "mtf_key_levels":
                a1_ok = fib786 <= l_p <= fib618
                a2_ok = rsi <= 46.0
                a3_ok = a1_ok and a2_ok and c_p > o_p
                b1_ok = rsi >= 68.0 and h_p >= sw_h - 0.3 * atr
                b2_ok = b1_ok and c_p < o_p
                if a3_ok:
                    new_sig = (1, fib786 - 0.5 * atr, c_p + 2.2 * atr, "FIB_GOLDEN_POCKET_LONG")
                elif b2_ok:
                    new_sig = (-1, sw_h + 0.5 * atr, c_p - 2.0 * atr, "KEY_LEVEL_REJECT_SHORT")

            elif strat_id == "pb_vwap_ema":
                a1_ok = l_p <= vwap + 0.25 * atr and c_p >= vwap
                a2_ok = c_p > o_p and c_p > ema20
                a3_ok = a1_ok and a2_ok
                b1_ok = ema8 > ema20 and l_p <= ema8 + 0.2 * atr and c_p >= ema8
                b2_ok = b1_ok and c_p > o_p and float(prev["close"]) < float(prev["open"])
                if a3_ok:
                    new_sig = (1, vwap - 0.8 * atr, c_p + 1.8 * atr, "VWAP_RETEST_LONG")
                elif b2_ok:
                    new_sig = (1, ema20 - 0.6 * atr, c_p + 1.6 * atr, "EMA8_SCALP_LONG")

            elif strat_id == "lance_scalps":
                nearest_hi = math.ceil(c_p)
                a1_ok = (nearest_hi - float(prev["high"])) <= 0.20 and float(prev["high"]) < nearest_hi
                a2_ok = rvol >= 2.2
                a3_ok = a1_ok and a2_ok and c_p >= nearest_hi
                b1_ok = float(prev["close"]) < float(prev2["close"]) and c_p < float(prev["close"]) and rvol >= 2.0
                b2_ok = b1_ok and rsi <= 30.0
                if a3_ok:
                    new_sig = (1, nearest_hi - 0.6 * atr, c_p + 1.8 * atr, "WHOLE_NUM_BREAKOUT")
                elif b2_ok:
                    new_sig = (1, l_p - 0.7 * atr, c_p + 1.8 * atr, "EXHAUSTION_SNAPBACK")

            elif strat_id == "macd_momentum":
                a1_ok = macd > macd_sig and prev_macd <= prev_sig
                a2_ok = macd_h > float(prev["macd_hist"])
                a3_ok = c_p > ema200 and a1_ok and a2_ok
                b1_ok = macd < macd_sig and prev_macd >= prev_sig
                b2_ok = c_p < ema200 and b1_ok
                if a3_ok:
                    new_sig = (1, c_p - 1.4 * atr, c_p + 2.4 * atr, "MACD_BULL_CROSS")
                elif b2_ok:
                    new_sig = (-1, c_p + 1.4 * atr, c_p - 2.4 * atr, "MACD_BEAR_CROSS")

            elif strat_id == "epfft_scalp":
                ep_p = float(row.get("epfft_proj", np.nan))
                ep_prev = float(prev.get("epfft_proj", np.nan))
                ep_rev = float(row.get("epfft_reversal", np.nan))
                ep_cur = float(row.get("epfft_curr", np.nan))
                if not any(np.isnan(v) for v in (ep_p, ep_prev, ep_rev, ep_cur)):
                    a1_ok = ep_p > ep_prev and ep_p > ep_cur
                    a2_ok = ep_rev >= max(0.04, 0.20 * atr)
                    a3_ok = a1_ok and a2_ok and c_p >= ema50 - 0.5 * atr
                    if a3_ok:
                        new_sig = (1, c_p - 1.2 * atr, c_p + max(0.25, 1.6 * atr), "EPFFT_TROUGH_LONG")

            elif strat_id == "kalman_innovation":
                kz = float(row.get("kalman_innov_z", 0.0))
                k_est = float(row.get("kalman_est", c_p))
                a1_ok = c_p < k_est
                a2_ok = kz <= -2.0
                a3_ok = a1_ok and a2_ok
                b1_ok = kz >= 2.0 and c_p > k_est
                b2_ok = b1_ok
                if a3_ok:
                    new_sig = (1, c_p - 1.5 * atr, max(k_est, c_p + 0.6 * atr), "KALMAN_FADE_LONG")
                elif b2_ok:
                    new_sig = (-1, c_p + 1.5 * atr, min(k_est, c_p - 0.6 * atr), "KALMAN_FADE_SHORT")

            elif strat_id == "detrended_fft_cycle":
                fw0 = float(row.get("fft_cycle_wave", np.nan))
                fw1 = float(prev.get("fft_cycle_wave", np.nan))
                fw2 = float(prev2.get("fft_cycle_wave", np.nan))
                fsma = float(row.get("fft_trend_sma", ema50))
                if not any(np.isnan(v) for v in (fw0, fw1, fw2, fsma)):
                    a1_ok = fw1 < 0.0 and fw1 <= fw2
                    a2_ok = fw0 > fw1
                    a3_ok = a1_ok and a2_ok and c_p > fsma
                    if a3_ok:
                        new_sig = (1, c_p - 1.8 * atr, c_p + 2.4 * atr, "FFT_CYCLE_TROUGH_LONG")

            elif strat_id == "snr_regime":
                s0, sm0 = float(row.get("snr", np.nan)), float(row.get("snr_sma", np.nan))
                s1, sm1 = float(prev.get("snr", np.nan)), float(prev.get("snr_sma", np.nan))
                smom = float(row.get("snr_momentum", 0.0))
                if not any(np.isnan(v) for v in (s0, sm0, s1, sm1)):
                    a1_ok = s1 <= sm1 and s0 > sm0 and s0 >= 16.0
                    a2_ok = smom > 0.0 and c_p >= ema50
                    a3_ok = a1_ok and a2_ok
                    if a3_ok:
                        new_sig = (1, c_p - 1.8 * atr, c_p + 2.6 * atr, "SNR_REGIME_LONG")

            elif strat_id == "wavelet_dwt":
                dwt_d = float(row.get("dwt_denoised", np.nan))
                dwt_b = float(row.get("dwt_slow_base", np.nan))
                dwt_s = float(row.get("dwt_slope", np.nan))
                dwt_ps = float(prev.get("dwt_slope", np.nan))
                if not any(np.isnan(v) for v in (dwt_d, dwt_b, dwt_s, dwt_ps)):
                    a1_ok = dwt_d >= dwt_b
                    a2_ok = dwt_s > 0.0 and dwt_ps <= 0.0
                    a3_ok = a1_ok and a2_ok
                    if a3_ok:
                        new_sig = (1, c_p - 2.0 * atr, c_p + 3.0 * atr, "WAVELET_DWT_LONG")

            elif strat_id == "savgol_hp_trend":
                sgs = float(row.get("savgol_slope", np.nan))
                psgs = float(prev.get("savgol_slope", np.nan))
                hps = float(row.get("hp_slope", np.nan))
                if not any(np.isnan(v) for v in (sgs, psgs, hps)):
                    a1_ok = sgs > 0.0 and psgs <= 0.0
                    a2_ok = hps > 0.0
                    a3_ok = a1_ok and a2_ok
                    if a3_ok:
                        new_sig = (1, c_p - 2.0 * atr, c_p + 3.0 * atr, "SAVGOL_HP_LONG")

            elif strat_id == "macro_xcorr":
                xc_c = float(row.get("best_corr", np.nan))
                xc_l = int(row.get("best_lag", 0))
                xc_imp = float(row.get("macro_impulse", 0.0))
                xc_stab = bool(row.get("lag_stable", False))
                if not np.isnan(xc_c):
                    a1_ok = xc_c >= 0.55
                    a2_ok = xc_l >= 1 and xc_stab
                    a3_ok = a1_ok and a2_ok and xc_imp > 1.0
                    b1_ok = a1_ok and a2_ok
                    b2_ok = b1_ok and xc_imp < -1.0
                    if a3_ok:
                        new_sig = (1, c_p - 1.5 * atr, c_p + 2.0 * atr, f"XCORR_LAG{xc_l}_LONG")
                    elif b2_ok:
                        new_sig = (-1, c_p + 1.5 * atr, c_p - 2.0 * atr, f"XCORR_LAG{xc_l}_SHORT")

            if new_sig is not None:
                d_dir, sl_px, tp_px, act_lbl = new_sig
                rps = max(abs(c_p - sl_px), 0.02)
                qty = max(1, int(base_risk // rps))
                pos = {
                    "direction": d_dir,
                    "side": "LONG" if d_dir == 1 else "SHORT",
                    "setup": act_lbl,
                    "entry_bar": i,
                    "entry_time": t_str,
                    "entry_price": c_p,
                    "stop_price": sl_px,
                    "initial_stop": sl_px,
                    "tp_price": tp_px,
                    "shares": qty,
                    "initial_shares": qty,
                    "tp1_taken": False,
                    "realized_pnl": 0.0,
                }
                action = act_lbl
                trades_today += 1

        if action:
            events_out.append({"bar": i, "time": t_str, "type": action, "price": _cf(c_p), "side": "ACTION"})
        action_kind, action_dir = classify_action(
            action, dir_before, int(pos["direction"]) if pos is not None else 0
        )

        unrealized = 0.0
        pos_dict = None
        if pos is not None:
            unrealized = ((c_p - pos["entry_price"]) if pos["direction"] == 1 else (pos["entry_price"] - c_p)) * pos["shares"]
            pos_dict = {
                "direction": pos["direction"],
                "side": pos["side"],
                "entry_price": round(pos["entry_price"], 4),
                "stop_price": round(pos["stop_price"], 4),
                "tp_price": round(pos["tp_price"], 4),
                "shares": int(pos["shares"]),
                "tp1_taken": bool(pos["tp1_taken"]),
                "unrealized_pnl": round(unrealized, 2),
                "realized_pnl": round(pos["realized_pnl"], 2),
            }

        # Build live Behavior Tree node states
        entered_a = action is not None and a3_ok
        entered_b = action is not None and b2_ok and not entered_a
        if not pos_before:
            active_edges.append("selector->branch_a")
            if not entered_a:
                active_edges.append("selector->branch_b")
            if not entered_a and not entered_b:
                active_edges.append("selector->wait")

        node_states = {
            "root": {
                "status": "ACTIVE",
                "subtitle": f"{meta['ticker']} • {t_str} ({tf.upper()})",
                "metrics": {"Close": f"${c_p:.2f}", "VWAP": f"${vwap:.2f}", "RVOL": f"{rvol:.2f}x", "RSI(14)": f"{rsi:.1f}"},
                "why": f"New {tf.upper()} candle closed at {t_str}. {STRATEGY_BY_ID[strat_id]['name']} evaluates causal indicators.",
            },
            "selector": {
                "status": "ACTIVE",
                "subtitle": f"{'OPEN' if (pos_before or pos) else 'FLAT'} • {STRATEGY_BY_ID[strat_id]['short']}",
                "metrics": {"Strategy": STRATEGY_BY_ID[strat_id]["name"], "Position": pos["side"] if pos else "FLAT", "ATR(14)": f"${atr:.3f}", "Trades Today": f"{trades_today}/4"},
                "why": STRATEGY_BY_ID[strat_id]["description"],
            },
            "manage": {
                "status": "ACTIVE" if (pos_before or pos) else "SKIPPED",
                "subtitle": action or ("RUNNER" if (pos and pos["tp1_taken"]) else "HOLDING") if (pos_before or pos) else "Flat",
                "metrics": {"Action": action or ("HOLD" if pos else "FLAT"), "Stop": f"${pos['stop_price']:.2f}" if pos else "—", "Unrealized": f"${unrealized:+,.2f}"},
                "why": "Manages open risk first every bar: checks hard/trailing stop, 50% scale-out target, breakeven ratchet, and 15:55 EOD flatten.",
            },
            "stop_check": {
                "status": "TRIGGERED" if stop_hit else ("PASS" if pos else "IDLE"),
                "subtitle": "STOP HIT" if stop_hit else (f"Safe (${pos['stop_price']:.2f})" if pos else "—"),
                "metrics": {"Low/High": f"${l_p:.2f} / ${h_p:.2f}", "Stop": f"${pos['stop_price']:.2f}" if pos else "—"},
                "why": "Hard stop protects 1R constant-dollar risk ($250); automatically trails after TP1 scale-out.",
            },
            "tp_check": {
                "status": "TRIGGERED" if tp_hit else ("DONE" if (pos and pos["tp1_taken"]) else ("WAITING" if pos else "IDLE")),
                "subtitle": "TP1 50%!" if tp_hit else (f"TP ${pos['tp_price']:.2f}" if pos else "—"),
                "metrics": {"Target": f"${pos['tp_price']:.2f}" if pos else "—", "TP1 Taken": str(bool(pos and pos["tp1_taken"]))},
                "why": "Scales out 50% at primary reward target and locks stop to breakeven.",
            },
            "eod_check": {
                "status": "TRIGGERED" if eod_hit else ("ACTIVE" if be_hit else "IDLE"),
                "subtitle": "EOD FLATTEN" if eod_hit else ("BE + TRAIL" if be_hit else "15:55 ET Cap"),
                "metrics": {"Time": t_str, "Trailing": "Active" if be_hit else "Standby"},
                "why": "Trails remaining 50% runner with 0.75x ATR stop and enforces strict intraday EOD flatten.",
            },
            "branch_a": {
                "status": "TRIGGERED" if entered_a else ("ACTIVE" if (a1_ok and not pos_before) else "BLOCKED"),
                "subtitle": f"{b2_t}: {'FIRE' if entered_a else ('ARMED' if a1_ok else 'SCAN')}",
                "metrics": {"Step 1": str(a1_ok), "Step 2": str(a2_ok), "Trigger": str(a3_ok), "ORH / ORL": f"${or_high:.2f} / ${or_low:.2f}"},
                "why": f"Primary setup branch for {STRATEGY_BY_ID[strat_id]['name']}. Requires sequential confirmation of all 3 child steps.",
            },
            "a_step1": {
                "status": "PASS" if a1_ok else "IDLE",
                "subtitle": "PASS" if a1_ok else "Waiting",
                "metrics": {"VWAP": f"${vwap:.2f}", "EMA20": f"${ema20:.2f}", "Fib 0.618": f"${fib618:.2f}"},
                "why": f"Condition 1 ({b2_tasks[0][1]}) evaluated on current bar.",
            },
            "a_step2": {
                "status": "PASS" if a2_ok else "IDLE",
                "subtitle": "PASS" if a2_ok else "Waiting",
                "metrics": {"RVOL": f"{rvol:.2f}x", "RSI(14)": f"{rsi:.1f}", "MACD": f"{macd:.3f}"},
                "why": f"Condition 2 ({b2_tasks[1][1]}) confirms momentum / volume alignment.",
            },
            "a_step3": {
                "status": "TRIGGERED" if entered_a else "IDLE",
                "subtitle": action if entered_a else "Await Trigger",
                "metrics": {"Action": action if entered_a else "None", "1R Risk": f"${base_risk:.0f}"},
                "why": f"Execution trigger ({b2_tasks[2][1]}) sized to exact constant-dollar 1R risk.",
            },
            "branch_b": {
                "status": "TRIGGERED" if entered_b else ("ACTIVE" if (b1_ok and not pos_before) else "BLOCKED"),
                "subtitle": f"{b3_t}: {'FIRE' if entered_b else ('ARMED' if b1_ok else 'SCAN')}",
                "metrics": {"Condition 1": str(b1_ok), "Trigger": str(b2_ok)},
                "why": f"Secondary / mirror branch ({b3_t}) for {STRATEGY_BY_ID[strat_id]['name']}.",
            },
            "b_step1": {
                "status": "PASS" if b1_ok else "IDLE",
                "subtitle": "PASS" if b1_ok else "Waiting",
                "metrics": {"Swing High": f"${sw_h:.2f}", "EMA8": f"${ema8:.2f}"},
                "why": f"Secondary filter ({b3_tasks[0][1]}) checked against current bar.",
            },
            "b_step2": {
                "status": "TRIGGERED" if entered_b else "IDLE",
                "subtitle": action if entered_b else "Await Trigger",
                "metrics": {"Action": action if entered_b else "None"},
                "why": f"Secondary execution trigger ({b3_tasks[1][1]}).",
            },
            "wait": {
                "status": "ACTIVE" if (not pos_before and not entered_a and not entered_b) else "IDLE",
                "subtitle": f"Next {tf.upper()} Bar",
                "metrics": {"Discipline": "Wait for high-probability alignment"},
                "why": "No qualified setup on this bar; engine preserves capital until next bar close.",
            },
        }

        bars_out.append({
            "bar": i,
            "time": t_str,
            "open": _cf(o_p),
            "high": _cf(h_p),
            "low": _cf(l_p),
            "close": _cf(c_p),
            "volume": _cf(row["volume"], 0.0),
            "ema_8": _cf(ema8),
            "ema_20": _cf(ema20),
            "ema_50": _cf(ema50),
            "ema_200": _cf(ema200),
            "vwap": _cf(vwap),
            "ch_upper": _cf(or_high if strat_id == "market_reactor" else (fib618 if strat_id == "mtf_key_levels" else (sw_h if strat_id == "liquidity_sweep" else row["ch_upper"]))),
            "ch_lower": _cf(or_low if strat_id == "market_reactor" else (fib786 if strat_id == "mtf_key_levels" else (sw_l if strat_id == "liquidity_sweep" else row["ch_lower"]))),
            "ch_r2": _cf(row["ch_r2"], 0.0) or 0.0,
            "ch_slope": _cf(row["ch_slope"], 0.0) or 0.0,
            "adx_14": _cf(row["adx_14"], 0.0) or 0.0,
            "atr_14": _cf(atr, 0.0) or 0.0,
            "d_9_3": _cf(row["d_9_3"], 50.0) or 50.0,
            "d_14_3": _cf(row["d_14_3"], 50.0) or 50.0,
            "d_40_4": _cf(row["d_40_4"], 50.0) or 50.0,
            "d_60_10": _cf(row["d_60_10"], 50.0) or 50.0,
            "rsi_14": _cf(rsi, 50.0) or 50.0,
            "rvol": _cf(rvol, 1.0) or 1.0,
            "rvol_scaled": _cf(row["rvol_scaled"], 25.0) or 25.0,
            "macd": _cf(macd, 0.0) or 0.0,
            "macd_signal": _cf(macd_sig, 0.0) or 0.0,
            "macd_hist": _cf(macd_h, 0.0) or 0.0,
            "epfft_step": _cf(row.get("epfft_step"), 0.0) or 0.0,
            "epfft_reversal": _cf(row.get("epfft_reversal"), 0.0) or 0.0,
            "kalman_innov_z": _cf(row.get("kalman_innov_z"), 0.0) or 0.0,
            "fft_cycle_wave": _cf(row.get("fft_cycle_wave"), 0.0) or 0.0,
            "fft_cycle_slope": _cf(row.get("fft_cycle_slope"), 0.0) or 0.0,
            "snr": _cf(row.get("snr"), 0.0) or 0.0,
            "snr_sma": _cf(row.get("snr_sma"), 0.0) or 0.0,
            "dwt_slope": _cf(row.get("dwt_slope"), 0.0) or 0.0,
            "dwt_approx_slope": _cf(row.get("dwt_approx_slope"), 0.0) or 0.0,
            "savgol_slope": _cf(row.get("savgol_slope"), 0.0) or 0.0,
            "hp_slope": _cf(row.get("hp_slope"), 0.0) or 0.0,
            "best_corr": _cf(row.get("best_corr"), 0.0) or 0.0,
            "macro_impulse": _cf(row.get("macro_impulse"), 0.0) or 0.0,
            "action": action,
            "action_kind": action_kind,
            "action_dir": action_dir,
            "pos": pos_dict,
            "realized_pnl": round(cum_realized, 2),
            "unrealized_pnl": round(unrealized, 2),
            "total_pnl": round(cum_realized + unrealized, 2),
            "closed_trades": list(closed),
            "tree": {"active_edges": active_edges, "nodes": node_states},
        })

    return {
        "meta": {
            **meta,
            "strategy_id": strat_id,
            "strategy_spec": STRATEGY_BY_ID[strat_id],
            "timeframe": tf,
            "base_risk": base_risk,
            "total_bars": len(bars_out),
        },
        "bt_layout": {"nodes": bt_nodes, "edges": bt_edges},
        "bars": bars_out,
        "events": events_out,
    }
