"""
John Kurisko's Quad Rotation Scalping Framework (kurisko_quad_rotation.py)
==========================================================================
Implements the full algorithmic specification of John Kurisko's 3 Scalping Setups:

Core Indicator Stack (four Fast Stochastics, %D signal line only):
  - D_fast  : Fast Stochastic (9, 3)   — Primary execution trigger & divergence oscillator
  - D_med1  : Fast Stochastic (14, 3)  — Secondary divergence confirmation
  - D_med2  : Fast Stochastic (40, 4)  — Intermediate momentum & flag strength grader
  - D_macro : Fast Stochastic (60, 10) — "The key": ~5m trend on the 1m chart (lines at 20/80/85/90)
  - EMAs    : 20 EMA (entries), 50 EMA, 200 EMA (trend filter)
  - Levels  : Intraday VWAP, Current Day High/Low, Previous Day High/Low/Close (PDH/PDL/PDC)
  - Channel : Rolling linear regression pullback channel (1-2-3 proxy)

Implemented Strategies:
  1. Quad Divergence / Super Signal ("Holy Grail") — all 4 bands < 20, then price makes an
     equal/lower low while 9-3 makes a higher low and turns up above 20. Stop 1-2 ticks under
     the pattern low; first profits when 9-3 rotates back above 80; trail the rest.
  2. 20/20 Bull Flag — price above the 50 EMA, 60-10 embedded >= 85 (ideally 90+), buy when
     price touches the 20 EMA OR 9-3 touches 20, whichever comes first. First profits on the
     first candle out of the flag. Bear Flag mirror: below the 200 EMA, 60-10 stuck under
     20-30, sell each 9-3 rotation up to 80.
  3. Exit management ("when to get out") — on the first 9-3 rotation to 80 check the bigger
     trend. Downtrend bounce (below 200 EMA, 60-10 falling / under 30, price under the
     20/50 EMA): take profits and move the stop to breakeven. Not a downtrend (above the
     200 EMA and VWAP): wider trailing stop, time the exit by the 60-10 rotation instead.

Includes both:
  - Pure bar-by-bar simulation engine & signal evaluators (zero-lookahead)
  - Lumibot StrategyBaseplate wrapper (`KuriskoQuadRotationStrategy`) for live/paper execution
"""

from __future__ import annotations

import os
import sys
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ==============================================================================
# 1. FEATURE ENGINEERING & INDICATOR MATH
# ==============================================================================

def fast_stochastic_d(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int,
    d_period: int,
) -> pd.Series:
    """
    Fast Stochastic %D signal line:
      %K(N) = 100 * (C - min(L_N)) / (max(H_N) - min(L_N))
      %D(N, M) = SMA_M(%K(N))
    """
    lowest_low = low.rolling(window=k_period, min_periods=k_period).min()
    highest_high = high.rolling(window=k_period, min_periods=k_period).max()
    denom = (highest_high - lowest_low).replace(0.0, np.nan)
    pct_k = 100.0 * (close - lowest_low) / denom
    pct_k = pct_k.ffill().fillna(50.0).clip(0.0, 100.0)
    pct_d = pct_k.rolling(window=d_period, min_periods=d_period).mean()
    return pct_d


def full_stochastic_d(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 60,
    k_smooth: int = 1,
    d_period: int = 10,
) -> pd.Series:
    """
    60-period stochastic %D line. Kurisko's Quad Rotation uses the FAST stochastic (60, 10),
    which is k_smooth == 1 (the default). k_smooth > 1 gives the slower Full Stochastic
    variant: raw %K(60) -> smooth %K = SMA_k(raw %K) -> %D = SMA_10(smooth %K).
    """
    lowest_low = low.rolling(window=k_period, min_periods=k_period).min()
    highest_high = high.rolling(window=k_period, min_periods=k_period).max()
    denom = (highest_high - lowest_low).replace(0.0, np.nan)
    raw_k = 100.0 * (close - lowest_low) / denom
    raw_k = raw_k.ffill().fillna(50.0).clip(0.0, 100.0)
    if k_smooth > 1:
        smooth_k = raw_k.rolling(window=k_smooth, min_periods=k_smooth).mean()
    else:
        smooth_k = raw_k
    pct_d = smooth_k.rolling(window=d_period, min_periods=d_period).mean()
    return pct_d


def compute_intraday_vwap(df: pd.DataFrame) -> pd.Series:
    """Computes session-reset intraday VWAP using typical price (H+L+C)/3."""
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].fillna(0.0)
    tp_vol = tp * vol
    dates = pd.Series(df.index.date, index=df.index)
    cum_tp_vol = tp_vol.groupby(dates).cumsum()
    cum_vol = vol.groupby(dates).cumsum().replace(0.0, np.nan)
    return (cum_tp_vol / cum_vol).ffill().fillna(df["close"])


def compute_rolling_channel(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    window: int = 25,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Algorithmic proxy for Kurisko's 1-2-3 pullback channel:
    Fits a rolling linear regression over `window` bars and projects parallel
    upper/lower boundaries at +/- 1.75 residual stds (or max/min residual).
    Returns: (slope_per_bar, upper_band, lower_band, channel_pos in [0, 1])
    """
    vals = close.to_numpy(dtype=float)
    n = len(vals)
    slopes = np.full(n, np.nan)
    uppers = np.full(n, np.nan)
    lowers = np.full(n, np.nan)
    pos = np.full(n, np.nan)

    if n < window:
        return (
            pd.Series(slopes, index=close.index),
            pd.Series(uppers, index=close.index),
            pd.Series(lowers, index=close.index),
            pd.Series(pos, index=close.index),
        )

    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    x_centered = x - x_mean
    denom = float(np.dot(x_centered, x_centered))

    # Vectorized sliding windows
    shape = (n - window + 1, window)
    strides = (vals.strides[0], vals.strides[0])
    win_y = np.lib.stride_tricks.as_strided(vals, shape=shape, strides=strides)

    y_mean = win_y.mean(axis=1)
    y_centered = win_y - y_mean[:, None]
    s = (y_centered @ x_centered) / denom
    intercept = y_mean - s * x_mean
    fitted = intercept[:, None] + s[:, None] * x[None, :]
    resid = win_y - fitted
    std_r = resid.std(axis=1)
    last_fit = fitted[:, -1]

    half_width = np.maximum(1.75 * std_r, 1e-6)
    u = last_fit + half_width
    l = last_fit - half_width
    p = (vals[window - 1 :] - l) / np.maximum(u - l, 1e-9)

    slopes[window - 1 :] = s
    uppers[window - 1 :] = u
    lowers[window - 1 :] = l
    pos[window - 1 :] = p

    return (
        pd.Series(slopes, index=close.index),
        pd.Series(uppers, index=close.index),
        pd.Series(lowers, index=close.index),
        pd.Series(pos, index=close.index),
    )


def compute_kurisko_indicators(
    df: pd.DataFrame,
    macro_k_smooth: int = 1,
    channel_window: int = 25,
) -> pd.DataFrame:
    """
    Computes all required features for John Kurisko's Quad Rotation system.
    Expects lowercase columns: open, high, low, close, volume with DatetimeIndex.
    Strictly causal (zero lookahead).
    """
    out = df.copy()
    out.columns = [c.lower() for c in out.columns]

    h = out["high"].astype(float)
    l = out["low"].astype(float)
    c = out["close"].astype(float)
    o = out["open"].astype(float)

    # Quad Rotation Stochastic %D bands (with explicit period aliases for HolyGrail engine)
    out["d_fast"] = fast_stochastic_d(h, l, c, k_period=9, d_period=3)
    out["d_med1"] = fast_stochastic_d(h, l, c, k_period=14, d_period=3)
    out["d_med2"] = fast_stochastic_d(h, l, c, k_period=40, d_period=4)
    out["d_macro"] = full_stochastic_d(h, l, c, k_period=60, k_smooth=macro_k_smooth, d_period=10)
    out["d_9_3"] = out["d_fast"]
    out["d_14_3"] = out["d_med1"]
    out["d_40_4"] = out["d_med2"]
    out["d_60_10"] = out["d_macro"]

    # Trend EMAs
    out["ema_20"] = c.ewm(span=20, adjust=False).mean()
    out["ema_50"] = c.ewm(span=50, adjust=False).mean()
    out["ema_200"] = c.ewm(span=200, adjust=False).mean()

    # ATR(14)
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr_14"] = tr.rolling(window=14, min_periods=1).mean()

    # ADX(14) — Wilder's directional movement index for trend vs range regime routing
    up_move = h.diff()
    down_move = -l.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    alpha = 1.0 / 14.0
    atr_wilder = tr.ewm(alpha=alpha, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=out.index).ewm(alpha=alpha, adjust=False).mean() / atr_wilder
    minus_di = 100.0 * pd.Series(minus_dm, index=out.index).ewm(alpha=alpha, adjust=False).mean() / atr_wilder
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    out["plus_di_14"] = plus_di.fillna(0.0)
    out["minus_di_14"] = minus_di.fillna(0.0)
    out["adx_14"] = dx.ewm(alpha=alpha, adjust=False).mean().fillna(0.0)

    # Intraday VWAP
    out["vwap"] = compute_intraday_vwap(out)

    # Session HPS levels: running Day High/Low and Previous Day High/Low/Close (PDH/PDL/PDC)
    dates = pd.Series(out.index.date, index=out.index)
    out["day_high"] = h.groupby(dates).cummax()
    out["day_low"] = l.groupby(dates).cummin()

    daily_agg = pd.DataFrame({"high": h, "low": l, "close": c, "date": dates}).groupby("date").agg(
        pdh=("high", "max"),
        pdl=("low", "min"),
        pdc=("close", "last"),
    )
    daily_prev = daily_agg.shift(1)
    out["pdh"] = dates.map(daily_prev["pdh"])
    out["pdl"] = dates.map(daily_prev["pdl"])
    out["pdc"] = dates.map(daily_prev["pdc"])

    # Rolling 1-2-3 pullback channel proxy
    slope, upper, lower, ch_pos = compute_rolling_channel(c, h, l, window=channel_window)
    out["channel_slope"] = slope
    out["channel_upper"] = upper
    out["channel_lower"] = lower
    out["channel_pos"] = ch_pos

    # Reversal candle detection (hammer / shooting star / engulfing / strong wick rejection)
    body = (c - o).abs()
    rng = (h - l).replace(0.0, np.nan)
    lower_wick = np.minimum(o, c) - l
    upper_wick = h - np.maximum(o, c)

    bull_hammer = (lower_wick >= 1.5 * body) & (lower_wick >= 0.40 * rng)
    bull_engulf = (c > o) & (c.shift(1) < o.shift(1)) & (c >= o.shift(1)) & (o <= c.shift(1))
    bull_close_strong = (c > o) & ((c - l) / rng >= 0.65)
    out["bull_reversal"] = (bull_hammer | bull_engulf | bull_close_strong).fillna(False)

    bear_star = (upper_wick >= 1.5 * body) & (upper_wick >= 0.40 * rng)
    bear_engulf = (c < o) & (c.shift(1) > o.shift(1)) & (c <= o.shift(1)) & (o >= c.shift(1))
    bear_close_strong = (c < o) & ((h - c) / rng >= 0.65)
    out["bear_reversal"] = (bear_star | bear_engulf | bear_close_strong).fillna(False)

    return out


# ==============================================================================
# 2. SIGNAL & TRADE STRUCTURES
# ==============================================================================

@dataclass
class KuriskoConfig:
    """Hyperparameters matching Kurisko's video + DayTradingRadio blueprint."""
    # Indicator config
    macro_k_smooth: int = 1             # 1 = Fast Stoch (60,10) per Kurisko; >1 = Full Stoch variant
    channel_window: int = 25

    # Strategy 1: Super Signal (Quad Rotation + Divergence)
    quad_oversold: float = 20.0
    quad_overbought: float = 80.0
    bounce_invalidation_long: float = 55.0
    bounce_invalidation_short: float = 45.0
    min_retest_bars: int = 2
    max_retest_bars: int = 12           # Quick retest time-decay constraint
    double_bottom_atr_tol: float = 0.25 # Tolerance epsilon for equal low/high
    min_hook_delta: float = 1.0         # Anti-repainting minimum hook delta
    require_hps_or_channel: bool = True # Require lower/upper channel or HPS level confluence
    require_reversal_candle: bool = False  # Optional strict reversal candle cap
    super_stop_atr_buffer: float = 0.15 # Equity proxy for 1-2 ticks under pattern low
    super_tp1_fraction: float = 0.50    # First profits when 9,3 rotates back above 80 (below 20 for shorts)
    runner_trail_atr_mult: float = 1.0  # Trailing stop on the rest of the position
    wide_trail_atr_mult: float = 2.0    # Wider trail when the trade is with the bigger trend
    macro_rotation_level: float = 80.0  # With-trend exits are timed by the 60,10 rotation, not the 9,3

    # Strategy 2: 20/20 Bull Flag (Embedded Continuation)
    flag_macro_min: float = 85.0        # 60,10 embedded: stays above 85
    flag_macro_high_conv: float = 90.0  # Ideally above 90 (the higher, the stronger the trend)
    flag_med2_strong: float = 80.0      # 40,4 strength grader
    flag_fast_touch: float = 20.0       # 9,3 touches the 20 line
    flag_fast_pullback_max: float = 50.0  # On an EMA-touch entry the 9,3 must already have dropped back this far
    flag_impulse_bars: int = 10
    flag_impulse_atr_mult: float = 1.5  # Flagpole >= 1.5 * ATR(14) expansion from EMA20
    flag_ema_tol_atr: float = 0.35      # Pullback proximity to 20 EMA
    allow_weak_flag: bool = True        # If True, trade weak 40,4 flags at 0.5x size
    flag_scalp_atr_target: float = 1.5  # Equity proxy for 3-5 pt ES scalp
    flag_stop_atr_mult: float = 0.25    # V1: 0.25x ATR; V2: 1.0x ATR barrier
    # "First candle out of the flag" (first profits): "prev_bar" = close beyond the previous bar,
    # "flag_high" = close beyond the last `flag_pullback_bars` bars at entry, "pole_high" = close beyond the pole extreme
    flag_profit_trigger: str = "prev_bar"
    flag_pullback_bars: int = 3

    # Strategy 3: Bear Flag & Embedded Exit Rule
    bear_macro_max: float = 30.0        # Downtrend warning: 60,10 holding under 30 (or falling)
    bear_macro_entry_max: float = 30.0  # Bear flag entries: 60,10 stuck under 20-30
    bear_med2_strong: float = 20.0      # 40,4 strength grader <= 20
    bear_fast_touch: float = 80.0       # 9,3 counter-rotates >= 80
    enable_mandatory_exit: bool = True  # Strategy 3 "must take it off" rule on counter-trend bounces
    downtrend_exit_fraction: float = 0.50  # Share taken off at 9,3 = 80 in a downtrend; rest goes to breakeven (1.0 = flatten)

    # V2 Production Bot & Quantitative Research Upgrades (RockBot V3.0 + JFE/arXiv)
    entry_start_hhmm: Tuple[int, int] = (9, 35)   # V1: 09:35 ET; V2: 10:00 ET
    entry_end_hhmm: Tuple[int, int] = (15, 40)    # V1: 15:40 ET; V2: 15:00 ET
    use_adx_regime_router: bool = False           # V2: ADX>=20 -> Flags, ADX<20 -> Super Signal
    adx_trend_threshold: float = 20.0
    use_index_regime_gate: bool = False           # V2: SPY > VWAP & EMA20>EMA50 for Bull; SPY < VWAP for Bear
    use_sentiment_filter: bool = False            # V2: gotti.signals polarity filter
    max_consecutive_stops_per_ticker_day: int = 99  # V2: 2 consecutive stop-outs circuit breaker

    # Risk & Business Plan Rules
    base_risk_pct: float = 0.005        # Tier 1 (MES equivalent): 0.5% equity risk per trade
    fixed_risk_dollars: Optional[float] = None  # If set, enforces exact constant-dollar 1R (e.g. $250)
    super_risk_mult: float = 2.0        # Tier 2 (ES equivalent): 2x base risk on Super Signals
    max_position_notional_pct: float = 0.25  # Max 25% of portfolio in any single scalp (50% in V2)
    max_trades_per_ticker_day: int = 3  # Low-frequency discipline (~3 A+ setups/day)
    slippage_bps: float = 2.0           # 2 bps per side slippage/spread modeling

    @classmethod
    def v2(cls, **overrides) -> "KuriskoConfig":
        """Returns the V2 upgraded configuration (RockBot V3.0 + Quant Literature patches)."""
        params = dict(
            entry_start_hhmm=(10, 0),
            entry_end_hhmm=(15, 0),
            use_adx_regime_router=True,
            adx_trend_threshold=20.0,
            use_index_regime_gate=True,
            use_sentiment_filter=True,
            allow_weak_flag=False,
            super_stop_atr_buffer=0.75,
            flag_stop_atr_mult=1.0,
            flag_scalp_atr_target=2.0,
            max_consecutive_stops_per_ticker_day=2,
            enable_mandatory_exit=True,
            fixed_risk_dollars=250.0,
            super_risk_mult=1.0,
            max_position_notional_pct=0.50,
            slippage_bps=2.0,
        )
        params.update(overrides)
        return cls(**params)


@dataclass
class TradeSignal:
    strategy: str            # "SUPER_LONG", "SUPER_SHORT", "BULL_FLAG_2020", "BEAR_FLAG"
    side: str                # "LONG" or "SHORT"
    entry_price: float
    stop_loss: float
    take_profit: Optional[float]
    size_tier: float         # 1.0 = Tier 1, 2.0 = Tier 2 (Super), 0.5 = Weak Flag
    strength: str            # "A+", "STRONG", "WEAK"
    reason: str
    pattern_extreme: float


# ==============================================================================
# 3. STRATEGY 1: SUPER SIGNAL 4-STAGE STATE MACHINE (LONG & SHORT MIRROR)
# ==============================================================================

class SuperSignalStateMachine:
    """
    Stateful 4-stage state machine for Kurisko's Super Signal:
      IDLE -> ARMED (Quad Rotation) -> BOUNCED (Relief Bounce) -> ENTRY (Divergence + Hook)
    Maintains independent Long and Short machines.
    """

    def __init__(self, cfg: KuriskoConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        # Long state
        self.l_state = "IDLE"
        self.l_p1 = np.inf
        self.l_s1 = np.inf
        self.l_p1_idx = -1
        self.l_retest_p2 = np.inf
        self.l_retest_s2 = np.inf
        self.l_has_retest = False

        # Short state
        self.s_state = "IDLE"
        self.s_p1 = -np.inf
        self.s_s1 = -np.inf
        self.s_p1_idx = -1
        self.s_retest_p2 = -np.inf
        self.s_retest_s2 = -np.inf
        self.s_has_retest = False

    def _has_hps_or_channel_confluence(self, row: pd.Series, side: str) -> bool:
        if not self.cfg.require_hps_or_channel:
            return True
        atr = float(row["atr_14"]) if not np.isnan(row["atr_14"]) else float(row["close"]) * 0.005
        tol = max(0.5 * atr, float(row["close"]) * 0.002)

        ch_pos = row["channel_pos"]
        ch_slope = row["channel_slope"]
        if side == "LONG":
            in_pullback_channel = (
                not np.isnan(ch_pos)
                and not np.isnan(ch_slope)
                and ch_slope <= 0.0
                and ch_pos <= 0.35
            )
            price = float(row["low"])
        else:
            in_pullback_channel = (
                not np.isnan(ch_pos)
                and not np.isnan(ch_slope)
                and ch_slope >= 0.0
                and ch_pos >= 0.65
            )
            price = float(row["high"])

        if in_pullback_channel:
            return True

        # Check HPS structural zones: VWAP, PDH, PDL, PDC, EMA_200, EMA_50
        for col in ("vwap", "pdh", "pdl", "pdc", "ema_200", "ema_50"):
            lvl = row.get(col, np.nan)
            if lvl is not None and not np.isnan(lvl) and abs(price - float(lvl)) <= tol:
                return True
        return False

    def step(
        self,
        bar_idx: int,
        row: pd.Series,
        prev_row: pd.Series,
        prev2_row: pd.Series,
    ) -> Optional[TradeSignal]:
        """Advances both Long and Short state machines by one bar."""
        dfast = row["d_fast"]
        dmed1 = row["d_med1"]
        dmed2 = row["d_med2"]
        dmacro = row["d_macro"]
        if any(np.isnan(x) for x in (dfast, dmed1, dmed2, dmacro, prev_row["d_fast"], prev2_row["d_fast"])):
            return None

        atr = float(row["atr_14"]) if not np.isnan(row["atr_14"]) and row["atr_14"] > 0 else float(row["close"]) * 0.005
        tol = self.cfg.double_bottom_atr_tol * atr
        stop_buf = max(0.02, self.cfg.super_stop_atr_buffer * atr)

        # ── LONG SUPER SIGNAL MACHINE ─────────────────────────────────────────
        quad_oversold = (
            dfast < self.cfg.quad_oversold
            and dmed1 < self.cfg.quad_oversold
            and dmed2 < self.cfg.quad_oversold
            and dmacro < self.cfg.quad_oversold
        )

        long_sig: Optional[TradeSignal] = None
        if self.l_state == "IDLE":
            if quad_oversold:
                self.l_state = "ARMED"
                self.l_p1 = float(row["low"])
                self.l_s1 = float(dfast)
                self.l_p1_idx = bar_idx
                self.l_retest_p2 = np.inf
                self.l_retest_s2 = np.inf
                self.l_has_retest = False

        elif self.l_state == "ARMED":
            if float(row["low"]) <= self.l_p1:
                self.l_p1 = float(row["low"])
                self.l_p1_idx = bar_idx
            if float(dfast) < self.l_s1:
                self.l_s1 = float(dfast)
            # Transition to BOUNCED once d_fast rotates upward off trough
            if float(dfast) > float(prev_row["d_fast"]) and float(dfast) > self.l_s1 + 1.0:
                self.l_state = "BOUNCED"
                self.l_retest_p2 = np.inf
                self.l_retest_s2 = np.inf
                self.l_has_retest = False

        elif self.l_state == "BOUNCED":
            bars_since_p1 = bar_idx - self.l_p1_idx
            # Invalidation: rallied too high or drifted sideways too long
            if float(dfast) > self.cfg.bounce_invalidation_long or bars_since_p1 > self.cfg.max_retest_bars:
                self.l_state = "IDLE"
            else:
                # Track retest low P2 and corresponding stochastic trough S2
                if float(row["low"]) <= self.l_p1 + tol:
                    self.l_has_retest = True
                    if float(row["low"]) < self.l_retest_p2:
                        self.l_retest_p2 = float(row["low"])
                    if float(dfast) < self.l_retest_s2:
                        self.l_retest_s2 = float(dfast)

                # Check hook trigger: d_fast turns back up after trough
                hook_up = (
                    (float(dfast) - float(prev_row["d_fast"])) >= self.cfg.min_hook_delta
                    and float(prev_row["d_fast"]) <= float(prev2_row["d_fast"])
                )
                s2_val = min(self.l_retest_s2, float(prev_row["d_fast"]))
                div_valid = (
                    self.l_has_retest
                    and bars_since_p1 >= self.cfg.min_retest_bars
                    and s2_val > self.l_s1
                    and float(dfast) > self.cfg.quad_oversold
                )
                rev_ok = (not self.cfg.require_reversal_candle) or bool(row["bull_reversal"])
                hps_ok = self._has_hps_or_channel_confluence(row, "LONG")

                if hook_up and div_valid and rev_ok and hps_ok:
                    pattern_low = min(self.l_p1, self.l_retest_p2, float(row["low"]))
                    entry = float(row["close"])
                    sl = pattern_low - stop_buf
                    if sl < entry:
                        tp_ch = float(row["channel_upper"]) if not np.isnan(row["channel_upper"]) and row["channel_upper"] > entry else None
                        long_sig = TradeSignal(
                            strategy="SUPER_LONG",
                            side="LONG",
                            entry_price=entry,
                            stop_loss=sl,
                            take_profit=tp_ch,
                            size_tier=self.cfg.super_risk_mult,
                            strength="A+",
                            reason=f"QuadRot+BullDiv(P1={self.l_p1:.2f},P2={self.l_retest_p2:.2f},S1={self.l_s1:.1f},S2={s2_val:.1f})",
                            pattern_extreme=pattern_low,
                        )
                    self.l_state = "IDLE"

        # ── SHORT SUPER SIGNAL MACHINE (EXACT MIRROR) ─────────────────────────
        quad_overbought = (
            dfast > self.cfg.quad_overbought
            and dmed1 > self.cfg.quad_overbought
            and dmed2 > self.cfg.quad_overbought
            and dmacro > self.cfg.quad_overbought
        )

        short_sig: Optional[TradeSignal] = None
        if self.s_state == "IDLE":
            if quad_overbought:
                self.s_state = "ARMED"
                self.s_p1 = float(row["high"])
                self.s_s1 = float(dfast)
                self.s_p1_idx = bar_idx
                self.s_retest_p2 = -np.inf
                self.s_retest_s2 = -np.inf
                self.s_has_retest = False

        elif self.s_state == "ARMED":
            if float(row["high"]) >= self.s_p1:
                self.s_p1 = float(row["high"])
                self.s_p1_idx = bar_idx
            if float(dfast) > self.s_s1:
                self.s_s1 = float(dfast)
            if float(dfast) < float(prev_row["d_fast"]) and float(dfast) < self.s_s1 - 1.0:
                self.s_state = "BOUNCED"
                self.s_retest_p2 = -np.inf
                self.s_retest_s2 = -np.inf
                self.s_has_retest = False

        elif self.s_state == "BOUNCED":
            bars_since_p1 = bar_idx - self.s_p1_idx
            if float(dfast) < self.cfg.bounce_invalidation_short or bars_since_p1 > self.cfg.max_retest_bars:
                self.s_state = "IDLE"
            else:
                if float(row["high"]) >= self.s_p1 - tol:
                    self.s_has_retest = True
                    if float(row["high"]) > self.s_retest_p2:
                        self.s_retest_p2 = float(row["high"])
                    if float(dfast) > self.s_retest_s2:
                        self.s_retest_s2 = float(dfast)

                hook_down = (
                    (float(prev_row["d_fast"]) - float(dfast)) >= self.cfg.min_hook_delta
                    and float(prev_row["d_fast"]) >= float(prev2_row["d_fast"])
                )
                s2_val = max(self.s_retest_s2, float(prev_row["d_fast"]))
                div_valid = (
                    self.s_has_retest
                    and bars_since_p1 >= self.cfg.min_retest_bars
                    and s2_val < self.s_s1
                    and float(dfast) < self.cfg.quad_overbought
                )
                rev_ok = (not self.cfg.require_reversal_candle) or bool(row["bear_reversal"])
                hps_ok = self._has_hps_or_channel_confluence(row, "SHORT")

                if hook_down and div_valid and rev_ok and hps_ok:
                    pattern_high = max(self.s_p1, self.s_retest_p2, float(row["high"]))
                    entry = float(row["close"])
                    sl = pattern_high + stop_buf
                    if sl > entry:
                        tp_ch = float(row["channel_lower"]) if not np.isnan(row["channel_lower"]) and row["channel_lower"] < entry else None
                        short_sig = TradeSignal(
                            strategy="SUPER_SHORT",
                            side="SHORT",
                            entry_price=entry,
                            stop_loss=sl,
                            take_profit=tp_ch,
                            size_tier=self.cfg.super_risk_mult,
                            strength="A+",
                            reason=f"QuadRot+BearDiv(P1={self.s_p1:.2f},P2={self.s_retest_p2:.2f},S1={self.s_s1:.1f},S2={s2_val:.1f})",
                            pattern_extreme=pattern_high,
                        )
                    self.s_state = "IDLE"

        return long_sig or short_sig


# ==============================================================================
# 4. STRATEGY 2: THE 20/20 BULL FLAG (EMBEDDED CONTINUATION)
# ==============================================================================

def evaluate_bull_flag_2020(
    df_window: pd.DataFrame,
    cfg: KuriskoConfig,
) -> Optional[TradeSignal]:
    """
    Evaluates Strategy 2 (20/20 Bull Flag) on the latest bar of `df_window`:
      1. Flagpole impulse: prior k bars expanded >= 1.5*ATR off EMA_20 (steeper than average)
      2. Uptrend: price trading above the 50 EMA
      3. Embedded: D_macro (60,10) stays >= 85 (90+ = high conviction)
      4. 20/20 trigger: price touches the 20 EMA OR D_fast (9,3) touches 20 — whichever
         comes first (fires only on the first bar of the pullback that satisfies either)
      5. Strength Grader: D_med2 (40,4) >= 80 -> STRONG (1.0x), else WEAK (0.5x)
    Stop goes under the flag low (the slide gives none; this follows his general rule).
    """
    if len(df_window) < cfg.flag_impulse_bars + 2:
        return None

    row = df_window.iloc[-1]
    prev = df_window.iloc[-2]
    dfast = row["d_fast"]
    dmed2 = row["d_med2"]
    dmacro = row["d_macro"]
    ema20 = row["ema_20"]
    ema50 = row["ema_50"]
    atr = row["atr_14"]
    if any(np.isnan(x) for x in (dfast, dmed2, dmacro, ema20, ema50, atr)) or atr <= 0:
        return None

    # Embedded 60,10: stays above 85
    if float(dmacro) < cfg.flag_macro_min:
        return None

    # Uptrend: trading above the 50 EMA
    close = float(row["close"])
    if close <= float(ema50):
        return None

    # 20/20 trigger: price touches the 20 EMA OR the 9,3 touches 20, whichever comes first
    tol = cfg.flag_ema_tol_atr * float(atr)

    def _triggered(r: pd.Series) -> bool:
        d9 = r["d_fast"]
        e20 = r["ema_20"]
        if np.isnan(d9) or np.isnan(e20):
            return False
        stoch_touch = float(d9) <= cfg.flag_fast_touch
        ema_touch = float(r["low"]) <= float(e20) + tol and float(d9) <= cfg.flag_fast_pullback_max
        return stoch_touch or ema_touch

    if not _triggered(row):
        return None
    if _triggered(prev):
        # Not the first touch of this pullback — the entry was the earlier bar
        return None

    # Flagpole Impulse Check over prior k bars
    lookback = df_window.iloc[-(cfg.flag_impulse_bars + 1) : -1]
    max_expansion = float((lookback["high"] - lookback["ema_20"]).max())
    if max_expansion < cfg.flag_impulse_atr_mult * float(atr):
        return None

    # 4. 40,4 Strength Grader
    is_strong = float(dmed2) >= cfg.flag_med2_strong
    if not is_strong and not cfg.allow_weak_flag:
        return None

    size_tier = 1.0 if is_strong else 0.5
    strength = "A+" if (is_strong and float(dmacro) >= cfg.flag_macro_high_conv) else ("STRONG" if is_strong else "WEAK")

    swing_low = float(df_window["low"].tail(5).min())
    sl = min(swing_low, float(ema20)) - max(0.02, cfg.flag_stop_atr_mult * float(atr))
    if sl >= close:
        return None

    tp = close + cfg.flag_scalp_atr_target * float(atr)
    return TradeSignal(
        strategy="BULL_FLAG_2020",
        side="LONG",
        entry_price=close,
        stop_loss=sl,
        take_profit=tp,
        size_tier=size_tier,
        strength=strength,
        reason=f"20/20BullFlag(D60={dmacro:.1f},D40={dmed2:.1f},D9={dfast:.1f},{strength})",
        pattern_extreme=swing_low,
    )


# ==============================================================================
# 5. STRATEGY 3: THE BEAR FLAG & MANDATORY EMBEDDED EXIT RULE
# ==============================================================================

def _row_float(row: Optional[pd.Series], *keys: str) -> float:
    """First non-NaN float among `keys` in `row`, else NaN."""
    if row is None:
        return np.nan
    for k in keys:
        v = row.get(k, np.nan)
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if not np.isnan(v):
            return v
    return np.nan


def classify_exit_regime(
    row: pd.Series,
    prev_row: Optional[pd.Series],
    side: str,
    macro_max: float = 30.0,
) -> str:
    """
    Setup 3 ("when to get out") — check the bigger trend on the first move after entry.

    For a LONG:
      - "COUNTER_TREND": downtrend bounce. Price below the 200 EMA, 60,10 falling or holding
        under `macro_max` (30), and price still below the 20/50 EMA. Take profits as the
        9,3 reaches 80 and move the stop to breakeven.
      - "WITH_TREND": price above the 200 EMA and VWAP. Give it room: wider trailing stop,
        time the exit by the 60,10 rotation rather than the 9,3.
      - "NEUTRAL": neither (or the trend columns are missing) — standard 9,3 profit-taking.
    SHORT is the exact mirror (above the 200 EMA, 60,10 rising or above 100 - macro_max).
    """
    close = _row_float(row, "close")
    ema200 = _row_float(row, "ema_200")
    macro = _row_float(row, "d_macro", "d_60_10")
    if np.isnan(close) or np.isnan(ema200) or np.isnan(macro):
        return "NEUTRAL"
    prev_macro = _row_float(prev_row, "d_macro", "d_60_10")
    emas = [e for e in (_row_float(row, "ema_20"), _row_float(row, "ema_50")) if not np.isnan(e)]
    vwap = _row_float(row, "vwap")

    if side == "LONG":
        if close < ema200:
            macro_weak = macro <= macro_max or (not np.isnan(prev_macro) and macro < prev_macro)
            under_emas = any(close < e for e in emas)
            return "COUNTER_TREND" if (macro_weak and under_emas) else "NEUTRAL"
        if not np.isnan(vwap) and close > vwap:
            return "WITH_TREND"
        return "NEUTRAL"

    if close > ema200:
        macro_strong = macro >= 100.0 - macro_max or (not np.isnan(prev_macro) and macro > prev_macro)
        over_emas = any(close > e for e in emas)
        return "COUNTER_TREND" if (macro_strong and over_emas) else "NEUTRAL"
    if not np.isnan(vwap) and close < vwap:
        return "WITH_TREND"
    return "NEUTRAL"


def check_mandatory_long_exit(
    row: pd.Series,
    cfg: KuriskoConfig,
    prev_row: Optional[pd.Series] = None,
) -> bool:
    """
    Strategy 3 "must take it off" rule for any open long: the 9,3 shoots back up to 80
    while the market is in a downtrend (price below the 200 EMA), the 60,10 is falling or
    holding under 30, and price is still below the 20/50 EMA. It is only a bounce inside a
    downtrend: take profits as the 9,3 reaches 80 and move the stop to breakeven on the rest.
    """
    if not cfg.enable_mandatory_exit:
        return False
    dfast = _row_float(row, "d_fast", "d_9_3")
    if np.isnan(dfast) or dfast < cfg.bear_fast_touch:
        return False
    return classify_exit_regime(row, prev_row, "LONG", cfg.bear_macro_max) == "COUNTER_TREND"


def evaluate_bear_flag_short(
    df_window: pd.DataFrame,
    cfg: KuriskoConfig,
) -> Optional[TradeSignal]:
    """
    Bear Flag (mirror of the 20/20 Bull Flag) — short continuation:
      1. Bearish Regime: Close < EMA_200 and D_macro (60,10) stuck under 20-30
      2. Strength Grader: D_med2 (40,4) <= 20 -> STRONG (1.0x), else WEAK (0.5x)
      3. Price holds at/below 20 EMA
      4. Counter-Rotation: sell each time D_fast (9,3) rotates up to 80 while D_macro stays stuck
    """
    if len(df_window) < 6:
        return None

    row = df_window.iloc[-1]
    prev = df_window.iloc[-2]
    dfast = row["d_fast"]
    dmed2 = row["d_med2"]
    dmacro = row["d_macro"]
    ema20 = row["ema_20"]
    ema200 = row["ema_200"]
    atr = row["atr_14"]
    if any(np.isnan(x) for x in (dfast, dmed2, dmacro, ema20, ema200, atr)) or atr <= 0:
        return None

    close = float(row["close"])
    high = float(row["high"])

    # 1. Bearish Regime Filter
    if close >= float(ema200):
        return None
    if float(dmacro) > cfg.bear_macro_entry_max:
        return None

    # 2. Counter-Rotation Trigger (fresh rotation >= 80)
    if float(dfast) < cfg.bear_fast_touch:
        return None
    if float(prev["d_fast"]) >= cfg.bear_fast_touch and float(dfast) <= float(prev["d_fast"]):
        return None

    # 3. Price Structure: holding at or below 20 EMA (within tolerance)
    tol = cfg.flag_ema_tol_atr * float(atr)
    if close > float(ema20) + tol:
        return None

    # 4. 40,4 Strength Grader
    is_strong = float(dmed2) <= cfg.bear_med2_strong
    if not is_strong and not cfg.allow_weak_flag:
        return None

    size_tier = 1.0 if is_strong else 0.5
    strength = "STRONG" if is_strong else "WEAK"

    bounce_high = float(df_window["high"].tail(5).max())
    sl = max(bounce_high, high, float(ema20)) + max(0.02, cfg.flag_stop_atr_mult * float(atr))
    if sl <= close:
        return None

    tp = close - cfg.flag_scalp_atr_target * float(atr)
    return TradeSignal(
        strategy="BEAR_FLAG",
        side="SHORT",
        entry_price=close,
        stop_loss=sl,
        take_profit=tp,
        size_tier=size_tier,
        strength=strength,
        reason=f"BearFlag(D60={dmacro:.1f},D40={dmed2:.1f},D9={dfast:.1f},{strength})",
        pattern_extreme=bounce_high,
    )


# ==============================================================================
# 6. INTRADAY BAR-BY-BAR SIMULATION ENGINE (PER TICKER / SESSION)
# ==============================================================================

def _spy_regime_at(spy_ind: Optional[pd.DataFrame], ts) -> Tuple[bool, bool]:
    """
    Returns (bull_ok, bear_ok) from SPY intraday momentum (zero lookahead):
      - bull_ok: SPY Close > SPY intraday VWAP AND SPY EMA_20 > SPY EMA_50
      - bear_ok: SPY Close < SPY intraday VWAP
    If spy_ind is missing or no bar <= ts exists, returns (True, True).
    """
    if spy_ind is None or spy_ind.empty:
        return True, True
    pos = spy_ind.index.searchsorted(ts, side="right") - 1
    if pos < 0:
        return True, True
    srow = spy_ind.iloc[pos]
    c = float(srow["close"])
    v = float(srow["vwap"])
    e20 = float(srow["ema_20"])
    e50 = float(srow["ema_50"])
    if any(np.isnan(x) for x in (c, v, e20, e50)):
        return True, True
    return (c > v and e20 > e50), (c < v)


def _sentiment_allows(strategy: str, polarity: str) -> bool:
    """
    Hybrid Technical + Sentiment Control (arXiv:2601.19504):
      - SUPER_LONG / BULL_FLAG_2020: allowed on POSITIVE or NEUTRAL catalysts (blocks NEGATIVE)
      - BEAR_FLAG: restricted strictly to NEGATIVE catalysts
      - SUPER_SHORT: allowed on NEGATIVE or NEUTRAL catalysts (blocks POSITIVE)
    """
    pol = (polarity or "NEUTRAL").upper()
    if strategy in ("SUPER_LONG", "BULL_FLAG_2020"):
        return pol in ("POSITIVE", "NEUTRAL")
    if strategy == "BEAR_FLAG":
        return pol == "NEGATIVE"
    if strategy == "SUPER_SHORT":
        return pol in ("NEGATIVE", "NEUTRAL")
    return True


def simulate_ticker_session(
    ticker: str,
    df_ind: pd.DataFrame,
    session_date,
    mode: str,
    cfg: KuriskoConfig,
    account_equity: float = 100_000.0,
    spy_ind: Optional[pd.DataFrame] = None,
    sentiment_polarity: str = "NEUTRAL",
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Simulates a single trading session for one ticker on precomputed indicator DataFrame `df_ind`.
    Modes:
      - "SUPER_SIGNAL" : Strategy 1 only (Long + Short Mirror)
      - "BULL_FLAG"    : Strategy 2 only (20/20 Bull Flag)
      - "BEAR_FLAG"    : Strategy 3 only (Bear Flag Shorts)
      - "COMBINED"     : All 3 strategies + Strategy 3 Mandatory Long Exit Override

    Returns: (list_of_trade_dicts, mandatory_exit_count)
    """
    day_mask = df_ind.index.date == session_date
    day_indices = np.where(day_mask)[0]
    if len(day_indices) < 20:
        return [], 0

    sm = SuperSignalStateMachine(cfg)
    trades: List[Dict[str, Any]] = []
    mandatory_exits = 0
    trades_today = 0
    consecutive_stops = 0

    pos: Optional[Dict[str, Any]] = None
    slip = cfg.slippage_bps / 10_000.0
    start_mins = cfg.entry_start_hhmm[0] * 60 + cfg.entry_start_hhmm[1]
    end_mins = cfg.entry_end_hhmm[0] * 60 + cfg.entry_end_hhmm[1]

    def _scale_out(p: Dict[str, Any], price: float, fraction: float) -> None:
        """Take first profits on `fraction` of the open size and move the stop to breakeven."""
        qty = p["qty"] * fraction
        if p["side"] == "LONG":
            p["realized_pnl"] += (price * (1.0 - slip) - p["entry_price"]) * qty
            p["stop_loss"] = max(p["stop_loss"], p["entry_price"])
        else:
            p["realized_pnl"] += (p["entry_price"] - price * (1.0 + slip)) * qty
            p["stop_loss"] = min(p["stop_loss"], p["entry_price"])
        p["qty"] -= qty
        p["partial_taken"] = True

    for pos_in_day, idx in enumerate(day_indices):
        if idx < 2:
            continue
        row = df_ind.iloc[idx]
        prev_row = df_ind.iloc[idx - 1]
        prev2_row = df_ind.iloc[idx - 2]
        ts = row.name
        bar_time = ts.time()

        # Always advance Super Signal state machine so state stays current
        super_sig = sm.step(idx, row, prev_row, prev2_row) if mode in ("SUPER_SIGNAL", "COMBINED") else None

        # ── 1. MANAGE OPEN POSITION ───────────────────────────────────────────
        if pos is not None:
            o_p = float(row["open"])
            h_p = float(row["high"])
            l_p = float(row["low"])
            c_p = float(row["close"])
            dfast = float(row["d_fast"]) if not np.isnan(row["d_fast"]) else 50.0
            dmacro = float(row["d_macro"]) if not np.isnan(row["d_macro"]) else 50.0
            atr_p = float(row["atr_14"]) if not np.isnan(row["atr_14"]) and row["atr_14"] > 0 else c_p * 0.005

            exit_price: Optional[float] = None
            exit_reason: Optional[str] = None

            # End-of-day flatten (15:55 ET or last bar of session)
            is_last_bar = pos_in_day == len(day_indices) - 1
            if (bar_time.hour == 15 and bar_time.minute >= 55) or bar_time.hour >= 16 or is_last_bar:
                exit_price = c_p
                exit_reason = "EOD_FLATTEN"

            elif pos["side"] == "LONG":
                pos["peak"] = max(pos["peak"], h_p)
                # Hard Stop-Loss hit
                if l_p <= pos["stop_loss"]:
                    exit_price = min(o_p, pos["stop_loss"])
                    exit_reason = "STOP_LOSS"
                else:
                    # Setup 3: on the first 9,3 rotation to 80, check the bigger trend
                    if not pos["partial_taken"] and not pos["let_run"] and dfast >= cfg.bear_fast_touch:
                        regime = classify_exit_regime(row, prev_row, "LONG", cfg.bear_macro_max)
                        if regime == "COUNTER_TREND" and not cfg.enable_mandatory_exit:
                            regime = "NEUTRAL"
                        if regime == "COUNTER_TREND":
                            # Only a bounce inside a downtrend: must take it off
                            mandatory_exits += 1
                            if cfg.downtrend_exit_fraction >= 1.0:
                                exit_price = c_p
                                exit_reason = "MANDATORY_BEAR_EXIT"
                            else:
                                _scale_out(pos, c_p, cfg.downtrend_exit_fraction)
                        elif pos["strategy"] == "SUPER_LONG":
                            if regime == "WITH_TREND":
                                # Very bullish: let it play out on a wider trail, exit by the 60,10
                                pos["let_run"] = True
                            else:
                                _scale_out(pos, c_p, cfg.super_tp1_fraction)

                    if exit_price is None and pos["strategy"] == "BULL_FLAG_2020":
                        # First profits on the first candle out of the flag (or the scalp target)
                        if not pos["partial_taken"]:
                            hit_tp = pos["take_profit"] is not None and h_p >= pos["take_profit"]
                            out_of_flag = idx > pos["entry_idx"] and c_p > (
                                float(prev_row["high"]) if pos["flag_out_level"] is None else pos["flag_out_level"]
                            )
                            if hit_tp or out_of_flag:
                                _scale_out(pos, pos["take_profit"] if hit_tp else c_p, 0.5)
                        # Runner: trail while the 60,10 stays embedded, exit once it drops < 70
                        if pos["partial_taken"]:
                            if dmacro < 70.0:
                                exit_price = c_p
                                exit_reason = "MACRO_UNEMBEDDED"
                            else:
                                trail_sl = float(df_ind.iloc[max(0, idx - 3) : idx + 1]["low"].min())
                                pos["stop_loss"] = max(pos["stop_loss"], trail_sl)

                    elif exit_price is None and pos["strategy"] == "SUPER_LONG":
                        if pos["let_run"]:
                            prev_macro = float(prev_row["d_macro"]) if not np.isnan(prev_row["d_macro"]) else dmacro
                            if not pos["partial_taken"]:
                                if dmacro >= cfg.macro_rotation_level:
                                    _scale_out(pos, c_p, cfg.super_tp1_fraction)
                            elif dmacro < cfg.macro_rotation_level <= prev_macro:
                                exit_price = c_p
                                exit_reason = "MACRO_ROTATION_EXIT"
                            if exit_price is None:
                                pos["stop_loss"] = max(pos["stop_loss"], pos["peak"] - cfg.wide_trail_atr_mult * atr_p)
                        elif pos["partial_taken"]:
                            pos["stop_loss"] = max(pos["stop_loss"], pos["peak"] - cfg.runner_trail_atr_mult * atr_p)

            else:  # SHORT
                pos["trough"] = min(pos["trough"], l_p)
                if h_p >= pos["stop_loss"]:
                    exit_price = max(o_p, pos["stop_loss"])
                    exit_reason = "STOP_LOSS"
                else:
                    # Setup 3 mirror: on the first 9,3 rotation to 20, check the bigger trend
                    if not pos["partial_taken"] and not pos["let_run"] and dfast <= cfg.flag_fast_touch:
                        regime = classify_exit_regime(row, prev_row, "SHORT", cfg.bear_macro_max)
                        if regime == "COUNTER_TREND" and not cfg.enable_mandatory_exit:
                            regime = "NEUTRAL"
                        if regime == "COUNTER_TREND":
                            mandatory_exits += 1
                            if cfg.downtrend_exit_fraction >= 1.0:
                                exit_price = c_p
                                exit_reason = "MANDATORY_BULL_EXIT"
                            else:
                                _scale_out(pos, c_p, cfg.downtrend_exit_fraction)
                        elif pos["strategy"] == "SUPER_SHORT":
                            if regime == "WITH_TREND":
                                pos["let_run"] = True
                            else:
                                _scale_out(pos, c_p, cfg.super_tp1_fraction)

                    if exit_price is None and pos["strategy"] == "BEAR_FLAG":
                        # First profits on the first candle out of the flag (or the scalp target)
                        if not pos["partial_taken"]:
                            hit_tp = pos["take_profit"] is not None and l_p <= pos["take_profit"]
                            out_of_flag = idx > pos["entry_idx"] and c_p < (
                                float(prev_row["low"]) if pos["flag_out_level"] is None else pos["flag_out_level"]
                            )
                            if hit_tp or out_of_flag:
                                _scale_out(pos, pos["take_profit"] if hit_tp else c_p, 0.5)
                        if pos["partial_taken"]:
                            if dmacro > cfg.bear_macro_max + 10.0:
                                exit_price = c_p
                                exit_reason = "MACRO_UNEMBEDDED"
                            else:
                                trail_sl = float(df_ind.iloc[max(0, idx - 3) : idx + 1]["high"].max())
                                pos["stop_loss"] = min(pos["stop_loss"], trail_sl)

                    elif exit_price is None and pos["strategy"] == "SUPER_SHORT":
                        low_level = 100.0 - cfg.macro_rotation_level
                        if pos["let_run"]:
                            prev_macro = float(prev_row["d_macro"]) if not np.isnan(prev_row["d_macro"]) else dmacro
                            if not pos["partial_taken"]:
                                if dmacro <= low_level:
                                    _scale_out(pos, c_p, cfg.super_tp1_fraction)
                            elif dmacro > low_level >= prev_macro:
                                exit_price = c_p
                                exit_reason = "MACRO_ROTATION_EXIT"
                            if exit_price is None:
                                pos["stop_loss"] = min(pos["stop_loss"], pos["trough"] + cfg.wide_trail_atr_mult * atr_p)
                        elif pos["partial_taken"]:
                            pos["stop_loss"] = min(pos["stop_loss"], pos["trough"] + cfg.runner_trail_atr_mult * atr_p)

            if exit_price is not None:
                if pos["side"] == "LONG":
                    fill_exit = exit_price * (1.0 - slip)
                    rem_pnl = (fill_exit - pos["entry_price"]) * pos["qty"]
                else:
                    fill_exit = exit_price * (1.0 + slip)
                    rem_pnl = (pos["entry_price"] - fill_exit) * pos["qty"]

                total_pnl = pos["realized_pnl"] + rem_pnl
                r_mult = total_pnl / pos["risk_dollars"] if pos["risk_dollars"] > 0 else 0.0
                if exit_reason == "STOP_LOSS" and total_pnl < 0:
                    consecutive_stops += 1
                else:
                    consecutive_stops = 0
                trades.append({
                    "ticker": ticker,
                    "date": str(session_date),
                    "strategy": pos["strategy"],
                    "side": pos["side"],
                    "strength": pos["strength"],
                    "entry_time": pos["entry_time"],
                    "exit_time": ts,
                    "entry_price": round(pos["entry_price"], 4),
                    "exit_price": round(fill_exit, 4),
                    "initial_stop": round(pos["initial_stop"], 4),
                    "qty": round(pos["initial_qty"], 2),
                    "partial_taken": pos["partial_taken"],
                    "pnl": round(total_pnl, 2),
                    "r_multiple": round(r_mult, 3),
                    "exit_reason": exit_reason,
                    "entry_reason": pos["entry_reason"],
                })
                pos = None
            continue

        # ── 2. EVALUATE NEW ENTRIES (WHEN FLAT) ───────────────────────────────
        cur_mins = bar_time.hour * 60 + bar_time.minute
        if cur_mins < start_mins or cur_mins >= end_mins:
            continue
        if trades_today >= cfg.max_trades_per_ticker_day:
            continue
        if consecutive_stops >= cfg.max_consecutive_stops_per_ticker_day:
            continue

        # ADX(14) Trend-Regime Router (RockBot V3.0 partitioning)
        adx_val = float(row["adx_14"]) if "adx_14" in row and not np.isnan(row["adx_14"]) else 20.0
        allow_flags = (not cfg.use_adx_regime_router) or (adx_val >= cfg.adx_trend_threshold)
        allow_super = (not cfg.use_adx_regime_router) or (adx_val < cfg.adx_trend_threshold)

        # SPY Intraday Index Regime Gate (JFE Intraday Momentum)
        spy_bull_ok, spy_bear_ok = _spy_regime_at(spy_ind, ts) if cfg.use_index_regime_gate else (True, True)

        signal: Optional[TradeSignal] = None
        if mode in ("SUPER_SIGNAL", "COMBINED") and allow_super and super_sig is not None:
            if (not cfg.use_sentiment_filter) or _sentiment_allows(super_sig.strategy, sentiment_polarity):
                signal = super_sig

        if signal is None and mode in ("BULL_FLAG", "COMBINED") and allow_flags and spy_bull_ok:
            if (not cfg.use_sentiment_filter) or _sentiment_allows("BULL_FLAG_2020", sentiment_polarity):
                win = df_ind.iloc[max(0, idx - cfg.flag_impulse_bars - 2) : idx + 1]
                signal = evaluate_bull_flag_2020(win, cfg)

        if signal is None and mode in ("BEAR_FLAG", "COMBINED") and allow_flags and spy_bear_ok:
            if (not cfg.use_sentiment_filter) or _sentiment_allows("BEAR_FLAG", sentiment_polarity):
                win = df_ind.iloc[max(0, idx - 8) : idx + 1]
                signal = evaluate_bear_flag_short(win, cfg)

        if signal is not None:
            fill_entry = signal.entry_price * (1.0 + slip if signal.side == "LONG" else 1.0 - slip)
            risk_per_share = abs(fill_entry - signal.stop_loss)
            if risk_per_share <= 0:
                continue

            base_risk = cfg.fixed_risk_dollars if cfg.fixed_risk_dollars is not None else (account_equity * cfg.base_risk_pct)
            target_risk_dollars = base_risk * signal.size_tier
            raw_qty = math.floor(target_risk_dollars / risk_per_share)
            max_qty = math.floor((account_equity * cfg.max_position_notional_pct) / fill_entry)
            qty = min(raw_qty, max_qty)
            if qty < 1:
                continue

            # Level a candle must close beyond to count as "out of the flag"
            flag_out_level: Optional[float] = None
            if cfg.flag_profit_trigger in ("flag_high", "pole_high"):
                n_back = cfg.flag_pullback_bars if cfg.flag_profit_trigger == "flag_high" else cfg.flag_impulse_bars + 1
                span = df_ind.iloc[max(0, idx - n_back + 1) : idx + 1]
                flag_out_level = float(span["high"].max()) if signal.side == "LONG" else float(span["low"].min())

            pos = {
                "strategy": signal.strategy,
                "side": signal.side,
                "strength": signal.strength,
                "entry_time": ts,
                "entry_price": fill_entry,
                "stop_loss": signal.stop_loss,
                "initial_stop": signal.stop_loss,
                "take_profit": signal.take_profit,
                "qty": float(qty),
                "initial_qty": float(qty),
                "risk_dollars": target_risk_dollars,
                "realized_pnl": 0.0,
                "partial_taken": False,
                "let_run": False,
                "flag_out_level": flag_out_level,
                "entry_idx": idx,
                "peak": fill_entry,
                "trough": fill_entry,
                "entry_reason": signal.reason,
            }
            trades_today += 1

    return trades, mandatory_exits


# ==============================================================================
# 7. LUMIBOT STRATEGY WRAPPER (LAZY FACTORY — AVOIDS BOOTING LUMIBOT WS AT IMPORT)
# ==============================================================================

def get_lumibot_strategy_class():
    """
    Lazily imports StrategyBaseplate and returns the Lumibot-compatible
    KuriskoQuadRotationStrategy class without triggering Lumibot's telemetry/WS
    initialization during pure-pandas backtests.
    """
    from strat_baseplate import StrategyBaseplate

    class KuriskoQuadRotationStrategy(StrategyBaseplate):
        """
        Lumibot-compatible Strategy wrapper for John Kurisko's Quad Rotation
        3-setup framework (Super Signal, 20/20 Bull Flag, Bear Flag + Exit Rule).
        """

        parameters = {
            "Ticker": "SPY",
            "Plot": False,
            "TradingStyle": "scalping",
            "RiskPct": 0.005,
            "Mode": "COMBINED",       # "SUPER_SIGNAL", "BULL_FLAG", "BEAR_FLAG", "COMBINED"
            "Timeframe": "minute",    # "minute" (1m) or "5 minutes"
            "MacroKSmooth": 1,        # 1 = Fast Stochastic (60,10)
        }

        def initialize(self):
            super().initialize()
            self.sleeptime = "1M"
            self.cfg = KuriskoConfig(
                base_risk_pct=float(self.parameters.get("RiskPct", 0.005)),
                macro_k_smooth=int(self.parameters.get("MacroKSmooth", 1)),
            )
            self.sm = SuperSignalStateMachine(self.cfg)
            self._last_signal: Optional[TradeSignal] = None

        def setup(self):
            ticker = self.parameters.get("Ticker")
            bars = self.get_historical_prices(ticker, 260, self.parameters.get("Timeframe", "minute"))
            if bars is None or len(bars.df) < 210:
                return False
            self.df = compute_kurisko_indicators(bars.df, macro_k_smooth=self.cfg.macro_k_smooth)
            return True

        def get_entry_signal(self):
            if not hasattr(self, "df") or len(self.df) < 3:
                return 0
            mode = self.parameters.get("Mode", "COMBINED")
            idx = len(self.df) - 1
            row = self.df.iloc[idx]
            prev = self.df.iloc[idx - 1]
            prev2 = self.df.iloc[idx - 2]

            sig = None
            if mode in ("SUPER_SIGNAL", "COMBINED"):
                sig = self.sm.step(idx, row, prev, prev2)
            if sig is None and mode in ("BULL_FLAG", "COMBINED"):
                sig = evaluate_bull_flag_2020(self.df.tail(self.cfg.flag_impulse_bars + 3), self.cfg)
            if sig is None and mode in ("BEAR_FLAG", "COMBINED"):
                sig = evaluate_bear_flag_short(self.df.tail(10), self.cfg)

            self._last_signal = sig
            if sig is None:
                return 0
            return 1 if sig.side == "LONG" else -1

        def get_stop_loss(self, entry: float):
            return self._last_signal.stop_loss if self._last_signal else None

        def get_take_profit(self, entry: float):
            return self._last_signal.take_profit if self._last_signal else None

    return KuriskoQuadRotationStrategy


# ==============================================================================
# 8. HOLY GRAIL QUAD DIVERGENCE (ANATOMY OF AN HPS TRADE — LONG & SHORT MIRROR)
# ==============================================================================

@dataclass
class HolyGrailConfig:
    tick_size: float = 0.01              # 0.01 for US equities, 0.25 for ES/MES
    channel_window: int = 25             # Rolling bars to fit organized pullback channel
    channel_r2_min: float = 0.35         # Minimum R^2 to qualify as an "organized" channel
    max_retest_bars: int = 10            # "Quickly trades lower/higher" time-decay cap
    min_retest_bars: int = 2
    stop_ticks: int = 2                  # Slide rule: 1-2 ticks beyond pattern extreme
    equity_atr_stop_mult: float = 0.35   # Set 0.0 for strict futures ticks; >0 for news equities
    base_dollar_risk: float = 250.0      # Constant 1R dollar risk
    holy_grail_size_mult: float = 2.0    # Tier-2 sizing ("bigger amount of shares" / MES -> ES)
    tp1_fraction: float = 0.50           # First profits when 9-3 rotates back above 80 (below 20 for shorts)
    runner_trail_atr_mult: float = 1.0   # Trailing stop distance for remaining 50%
    # Setup 3 exit management ("when to get out")
    counter_trend_macro_max: float = 30.0    # Downtrend bounce: 60-10 falling or holding under 30
    counter_trend_tp_fraction: float = 0.50  # Taken off at 9-3 = 80 in a downtrend; rest to breakeven
    with_trend_trail_atr_mult: float = 2.0   # Wider trailing stop when above the 200 EMA and VWAP
    macro_rotation_level: float = 80.0       # With-trend exits are timed by the 60-10 rotation


@dataclass
class HolyGrailPosition:
    direction: int                       # +1 Long, -1 Short
    entry_idx: int
    entry_price: float
    stop_price: float
    initial_risk_per_share: float
    shares: int
    channel_upper_at_entry: float
    channel_lower_at_entry: float
    tp1_taken: bool = False
    let_run: bool = False                # With-trend: wider trail, exit timed by the 60-10
    peak_price: float = 0.0
    trough_price: float = np.inf
    realized_pnl: float = 0.0
    exit_idx: Optional[int] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""


def add_organized_channel_features(
    df: pd.DataFrame,
    window: int = 25,
    band_std: float = 1.75,
    r2_min: float = 0.35,
) -> pd.DataFrame:
    """
    Computes a rolling linear-regression parallel channel to enforce:
      - 'organized pullback inside a channel' (slope < 0 for Long / > 0 for Short, R^2 >= r2_min)
      - 'entry strictly inside the channel'
      - 'take profits strictly outside the channel'
    Emits both Long (`in_down_channel`, `outside_up_channel`) and
    Short (`in_up_channel`, `outside_down_channel`) structural flags.
    """
    df = df.copy()
    closes = df["close"].to_numpy(dtype=float)
    n = len(df)
    slopes = np.full(n, np.nan)
    r2s = np.full(n, np.nan)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)

    if n >= window:
        x = np.arange(window, dtype=float)
        x_mean = x.mean()
        x_var = float(((x - x_mean) ** 2).sum())

        for i in range(window - 1, n):
            y = closes[i - window + 1 : i + 1]
            y_mean = y.mean()
            cov = float(((x - x_mean) * (y - y_mean)).sum())
            slope = cov / x_var
            intercept = y_mean - slope * x_mean
            y_hat = intercept + slope * x
            resid = y - y_hat
            ss_res = float((resid ** 2).sum())
            ss_tot = float(((y - y_mean) ** 2).sum())
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
            std = math.sqrt(ss_res / window)

            slopes[i] = slope
            r2s[i] = r2
            upper[i] = y_hat[-1] + band_std * std
            lower[i] = y_hat[-1] - band_std * std

    df["ch_slope"] = slopes
    df["ch_r2"] = r2s
    df["ch_upper"] = upper
    df["ch_lower"] = lower

    atr = df["atr_14"] if "atr_14" in df.columns else (df["high"] - df["low"]).rolling(14, min_periods=1).mean()

    # Organized downward channel (for Long Holy Grail)
    df["in_down_channel"] = (
        (df["ch_slope"] < 0)
        & (df["ch_r2"] >= r2_min)
        & (df["close"] <= df["ch_upper"])
        & (df["low"] >= df["ch_lower"] - 0.5 * atr)
    )
    df["outside_up_channel"] = df["close"] > df["ch_upper"]

    # Organized upward channel (for Short Holy Grail mirror)
    df["in_up_channel"] = (
        (df["ch_slope"] > 0)
        & (df["ch_r2"] >= r2_min)
        & (df["close"] >= df["ch_lower"])
        & (df["high"] <= df["ch_upper"] + 0.5 * atr)
    )
    df["outside_down_channel"] = df["close"] < df["ch_lower"]

    return df


class HolyGrailQuadDivergence:
    """
    Exact flowchart implementation of 'ANATOMY OF A HPS TRADE - QUAD DIVERGENCE'
    for both Long (downward channel) and symmetric Short Mirror (upward channel).
    """

    def __init__(self, cfg: Optional[HolyGrailConfig] = None):
        self.cfg = cfg or HolyGrailConfig()
        # Independent Long state machine
        self.state = "IDLE"               # IDLE -> STAGE1_QUAD_UNDER_20 -> STAGE2_BOUNCE
        self.s1_bar = -1
        self.s1_price_low = np.inf
        self.s1_stoch_low = np.inf
        # Independent Short state machine
        self.short_state = "IDLE"         # IDLE -> STAGE1_QUAD_OVER_80 -> STAGE2_DROP
        self.short_s1_bar = -1
        self.short_s1_price_high = -np.inf
        self.short_s1_stoch_high = -np.inf

        self.pos: Optional[HolyGrailPosition] = None
        self.closed: List[HolyGrailPosition] = []

    def _reset_long(self):
        self.state = "IDLE"
        self.s1_bar = -1
        self.s1_price_low = np.inf
        self.s1_stoch_low = np.inf

    def _reset_short(self):
        self.short_state = "IDLE"
        self.short_s1_bar = -1
        self.short_s1_price_high = -np.inf
        self.short_s1_stoch_high = -np.inf

    def _reset(self):
        self._reset_long()
        self._reset_short()

    def _calc_shares(self, entry: float, stop: float) -> int:
        risk_per_share = max(abs(entry - stop), self.cfg.tick_size)
        dollar_risk = self.cfg.base_dollar_risk * self.cfg.holy_grail_size_mult
        return max(1, int(dollar_risk // risk_per_share))

    def _close_all(self, p: HolyGrailPosition, i: int, price: float, reason: str) -> str:
        p.realized_pnl += p.direction * (price - p.entry_price) * p.shares
        p.shares = 0
        p.exit_idx = i
        p.exit_price = price
        p.exit_reason = reason
        self.closed.append(p)
        self.pos = None
        return reason

    def _take_tp1(self, p: HolyGrailPosition, i: int, row: pd.Series, fraction: float, action: str) -> str:
        """Take first profits on `fraction` of the position and move the stop to breakeven."""
        price = float(row["close"])
        qty = min(p.shares, max(1, int(p.shares * fraction)))
        if qty >= p.shares:
            return self._close_all(p, i, price, action)
        p.realized_pnl += p.direction * (price - p.entry_price) * qty
        p.shares -= qty
        p.tp1_taken = True
        if p.direction == 1:
            p.stop_price = max(p.stop_price, p.entry_price)
        else:
            p.stop_price = min(p.stop_price, p.entry_price)
        return action

    def on_bar(self, i: int, row: pd.Series, prev: pd.Series, prev2: pd.Series) -> Optional[str]:
        """Process one bar; returns action string if an execution occurs."""
        # ------------------------------------------------------------------
        # 1. MANAGE OPEN HOLY GRAIL POSITION (TP1 OUTSIDE CHANNEL + TRAILER)
        # ------------------------------------------------------------------
        if self.pos is not None:
            p = self.pos

            if p.direction == 1:  # LONG POSITION
                p.peak_price = max(p.peak_price, float(row["high"]))

                # A. Hard Stop / Trailing Stop Check
                if float(row["low"]) <= p.stop_price:
                    p.realized_pnl += (p.stop_price - p.entry_price) * p.shares
                    p.exit_idx = i
                    p.exit_price = p.stop_price
                    p.exit_reason = "TRAILING_STOP" if p.tp1_taken else "PATTERN_LOW_STOP"
                    self.closed.append(p)
                    self.pos = None
                    return p.exit_reason

                # B. First profits / exit management (Setup 3: check the bigger trend)
                d9 = float(row["d_9_3"])
                d60 = float(row["d_60_10"])
                level = self.cfg.macro_rotation_level
                action: Optional[str] = None
                if not p.tp1_taken:
                    if p.let_run:
                        # With-trend: first profits timed by the 60-10 rotation, not the 9-3
                        if d60 >= level:
                            action = self._take_tp1(p, i, row, self.cfg.tp1_fraction, "TP1_MACRO_ROTATION")
                    elif d9 >= 80.0:
                        regime = classify_exit_regime(row, prev, "LONG", self.cfg.counter_trend_macro_max)
                        if regime == "COUNTER_TREND":
                            # Only a bounce inside a downtrend: take it off, stop to breakeven
                            action = self._take_tp1(
                                p, i, row, self.cfg.counter_trend_tp_fraction, "TP1_COUNTER_TREND_BOUNCE"
                            )
                        elif regime == "WITH_TREND":
                            p.let_run = True
                        else:
                            broke_outside = (
                                float(row["close"]) > p.channel_upper_at_entry
                                or bool(row.get("outside_up_channel", False))
                            )
                            action = self._take_tp1(
                                p, i, row, self.cfg.tp1_fraction,
                                "TP1_PARTIAL_OUTSIDE_CHANNEL" if broke_outside else "TP1_PARTIAL_INSIDE_CHANNEL",
                            )
                elif p.let_run and d60 < level <= float(prev["d_60_10"]):
                    action = self._close_all(p, i, float(row["close"]), "MACRO_ROTATION_EXIT")
                if action is not None:
                    return action

                # C. Trail the rest: wide ATR trail when with-trend, else tighter of ATR / 2-bar swing low
                if p.let_run:
                    new_stop = p.peak_price - self.cfg.with_trend_trail_atr_mult * float(row["atr_14"])
                    p.stop_price = max(p.stop_price, new_stop)
                elif p.tp1_taken:
                    atr_trail = p.peak_price - self.cfg.runner_trail_atr_mult * float(row["atr_14"])
                    swing_trail = min(float(row["low"]), float(prev["low"])) - self.cfg.tick_size
                    new_stop = max(p.entry_price, max(atr_trail, swing_trail))
                    p.stop_price = max(p.stop_price, new_stop)
                return None

            else:  # SHORT POSITION (EXACT SYMMETRIC MIRROR)
                p.trough_price = min(p.trough_price, float(row["low"]))

                # A. Hard Stop / Trailing Stop Check
                if float(row["high"]) >= p.stop_price:
                    p.realized_pnl += (p.entry_price - p.stop_price) * p.shares
                    p.exit_idx = i
                    p.exit_price = p.stop_price
                    p.exit_reason = "TRAILING_STOP" if p.tp1_taken else "PATTERN_HIGH_STOP"
                    self.closed.append(p)
                    self.pos = None
                    return p.exit_reason

                # B. First profits / exit management (mirror of the long rules)
                d9 = float(row["d_9_3"])
                d60 = float(row["d_60_10"])
                level = 100.0 - self.cfg.macro_rotation_level
                action = None
                if not p.tp1_taken:
                    if p.let_run:
                        if d60 <= level:
                            action = self._take_tp1(p, i, row, self.cfg.tp1_fraction, "TP1_MACRO_ROTATION")
                    elif d9 <= 20.0:
                        regime = classify_exit_regime(row, prev, "SHORT", self.cfg.counter_trend_macro_max)
                        if regime == "COUNTER_TREND":
                            action = self._take_tp1(
                                p, i, row, self.cfg.counter_trend_tp_fraction, "TP1_COUNTER_TREND_BOUNCE"
                            )
                        elif regime == "WITH_TREND":
                            p.let_run = True
                        else:
                            broke_outside = (
                                float(row["close"]) < p.channel_lower_at_entry
                                or bool(row.get("outside_down_channel", False))
                            )
                            action = self._take_tp1(
                                p, i, row, self.cfg.tp1_fraction,
                                "TP1_PARTIAL_OUTSIDE_CHANNEL" if broke_outside else "TP1_PARTIAL_INSIDE_CHANNEL",
                            )
                elif p.let_run and d60 > level >= float(prev["d_60_10"]):
                    action = self._close_all(p, i, float(row["close"]), "MACRO_ROTATION_EXIT")
                if action is not None:
                    return action

                # C. Trail the rest: wide ATR trail when with-trend, else tighter of ATR / 2-bar swing high
                if p.let_run:
                    new_stop = p.trough_price + self.cfg.with_trend_trail_atr_mult * float(row["atr_14"])
                    p.stop_price = min(p.stop_price, new_stop)
                elif p.tp1_taken:
                    atr_trail = p.trough_price + self.cfg.runner_trail_atr_mult * float(row["atr_14"])
                    swing_trail = max(float(row["high"]), float(prev["high"])) + self.cfg.tick_size
                    new_stop = min(p.entry_price, min(atr_trail, swing_trail))
                    p.stop_price = min(p.stop_price, new_stop)
                return None

        # Guard NaN oscillator values
        if any(
            np.isnan(float(row[k]))
            for k in ("d_9_3", "d_14_3", "d_40_4", "d_60_10", "atr_14")
        ) or np.isnan(float(prev["d_9_3"])) or np.isnan(float(prev2["d_9_3"])):
            return None

        # ------------------------------------------------------------------
        # 2A. LONG FLOWCHART STATE MACHINE (ENTRY STRICTLY INSIDE DOWN CHANNEL)
        # ------------------------------------------------------------------
        quad_under_20 = (
            float(row["d_9_3"]) < 20.0
            and float(row["d_14_3"]) < 20.0
            and float(row["d_40_4"]) < 20.0
            and float(row["d_60_10"]) < 20.0
        )

        if self.state == "IDLE":
            if bool(row.get("in_down_channel", False)) and quad_under_20:
                self.state = "STAGE1_QUAD_UNDER_20"
                self.s1_bar = i
                self.s1_price_low = float(row["low"])
                self.s1_stoch_low = float(row["d_9_3"])

        elif self.state == "STAGE1_QUAD_UNDER_20":
            if float(row["low"]) < self.s1_price_low:
                self.s1_price_low = float(row["low"])
                self.s1_bar = i
            if float(row["d_9_3"]) < self.s1_stoch_low:
                self.s1_stoch_low = float(row["d_9_3"])
            if (
                float(row["d_9_3"]) > 20.0
                and float(row["d_9_3"]) > float(prev["d_9_3"])
                and float(row["close"]) > float(prev["close"])
            ):
                self.state = "STAGE2_BOUNCE"

        elif self.state == "STAGE2_BOUNCE":
            elapsed = i - self.s1_bar
            if elapsed > self.cfg.max_retest_bars or float(row["d_9_3"]) > 55.0:
                self._reset_long()
            elif bool(row.get("in_down_channel", False)):
                price_equal_or_lower = min(float(row["low"]), float(prev["low"])) <= (
                    self.s1_price_low + self.cfg.tick_size
                )
                stoch_above_20_higher_low = (
                    float(prev["d_9_3"]) > 20.0 and float(prev["d_9_3"]) > self.s1_stoch_low
                )
                visual_hook_up = (
                    float(row["d_9_3"]) > float(prev["d_9_3"])
                    and float(prev["d_9_3"]) <= float(prev2["d_9_3"])
                )
                if (
                    elapsed >= self.cfg.min_retest_bars
                    and price_equal_or_lower
                    and stoch_above_20_higher_low
                    and visual_hook_up
                ):
                    pattern_low = min(float(row["low"]), float(prev["low"]), self.s1_price_low)
                    buffer = max(
                        self.cfg.stop_ticks * self.cfg.tick_size,
                        self.cfg.equity_atr_stop_mult * float(row["atr_14"]),
                    )
                    stop_px = pattern_low - buffer
                    entry_px = float(row["close"])
                    qty = self._calc_shares(entry_px, stop_px)
                    self.pos = HolyGrailPosition(
                        direction=1,
                        entry_idx=i,
                        entry_price=entry_px,
                        stop_price=stop_px,
                        initial_risk_per_share=max(entry_px - stop_px, self.cfg.tick_size),
                        shares=qty,
                        channel_upper_at_entry=float(row["ch_upper"]),
                        channel_lower_at_entry=float(row["ch_lower"]),
                        peak_price=float(row["high"]),
                    )
                    self._reset_long()
                    return "HOLY_GRAIL_LONG_ENTRY"

        # ------------------------------------------------------------------
        # 2B. SHORT FLOWCHART STATE MACHINE (SYMMETRIC MIRROR INSIDE UP CHANNEL)
        # ------------------------------------------------------------------
        quad_over_80 = (
            float(row["d_9_3"]) > 80.0
            and float(row["d_14_3"]) > 80.0
            and float(row["d_40_4"]) > 80.0
            and float(row["d_60_10"]) > 80.0
        )

        if self.short_state == "IDLE":
            if bool(row.get("in_up_channel", False)) and quad_over_80:
                self.short_state = "STAGE1_QUAD_OVER_80"
                self.short_s1_bar = i
                self.short_s1_price_high = float(row["high"])
                self.short_s1_stoch_high = float(row["d_9_3"])

        elif self.short_state == "STAGE1_QUAD_OVER_80":
            if float(row["high"]) > self.short_s1_price_high:
                self.short_s1_price_high = float(row["high"])
                self.short_s1_bar = i
            if float(row["d_9_3"]) > self.short_s1_stoch_high:
                self.short_s1_stoch_high = float(row["d_9_3"])
            if (
                float(row["d_9_3"]) < 80.0
                and float(row["d_9_3"]) < float(prev["d_9_3"])
                and float(row["close"]) < float(prev["close"])
            ):
                self.short_state = "STAGE2_DROP"

        elif self.short_state == "STAGE2_DROP":
            elapsed = i - self.short_s1_bar
            if elapsed > self.cfg.max_retest_bars or float(row["d_9_3"]) < 45.0:
                self._reset_short()
            elif bool(row.get("in_up_channel", False)):
                price_equal_or_higher = max(float(row["high"]), float(prev["high"])) >= (
                    self.short_s1_price_high - self.cfg.tick_size
                )
                stoch_below_80_lower_high = (
                    float(prev["d_9_3"]) < 80.0 and float(prev["d_9_3"]) < self.short_s1_stoch_high
                )
                visual_hook_down = (
                    float(row["d_9_3"]) < float(prev["d_9_3"])
                    and float(prev["d_9_3"]) >= float(prev2["d_9_3"])
                )
                if (
                    elapsed >= self.cfg.min_retest_bars
                    and price_equal_or_higher
                    and stoch_below_80_lower_high
                    and visual_hook_down
                ):
                    pattern_high = max(float(row["high"]), float(prev["high"]), self.short_s1_price_high)
                    buffer = max(
                        self.cfg.stop_ticks * self.cfg.tick_size,
                        self.cfg.equity_atr_stop_mult * float(row["atr_14"]),
                    )
                    stop_px = pattern_high + buffer
                    entry_px = float(row["close"])
                    qty = self._calc_shares(entry_px, stop_px)
                    self.pos = HolyGrailPosition(
                        direction=-1,
                        entry_idx=i,
                        entry_price=entry_px,
                        stop_price=stop_px,
                        initial_risk_per_share=max(stop_px - entry_px, self.cfg.tick_size),
                        shares=qty,
                        channel_upper_at_entry=float(row["ch_upper"]),
                        channel_lower_at_entry=float(row["ch_lower"]),
                        trough_price=float(row["low"]),
                    )
                    self._reset_short()
                    return "HOLY_GRAIL_SHORT_ENTRY"

        return None
