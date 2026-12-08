"""
Unit tests for John Kurisko's Quad Rotation Scalping Framework.
Verifies stochastic math, Super Signal 4-stage state machine (Long & Short),
20/20 Bull Flag + 40,4 strength grading, Bear Flag Short, and the Setup 3 exit rules.
"""

import os
import sys
import numpy as np
import pandas as pd
import pytest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from strategies.kurisko_quad_rotation import (
    KuriskoConfig,
    SuperSignalStateMachine,
    fast_stochastic_d,
    full_stochastic_d,
    compute_kurisko_indicators,
    evaluate_bull_flag_2020,
    evaluate_bear_flag_short,
    check_mandatory_long_exit,
    classify_exit_regime,
    _spy_regime_at,
    _sentiment_allows,
    HolyGrailConfig,
    HolyGrailQuadDivergence,
    add_organized_channel_features,
)


def _make_row(
    open_=100.0,
    high=100.5,
    low=99.5,
    close=100.0,
    d_fast=50.0,
    d_med1=50.0,
    d_med2=50.0,
    d_macro=50.0,
    ema_20=100.0,
    ema_50=99.0,
    ema_200=95.0,
    atr_14=0.5,
    vwap=100.0,
    channel_slope=-0.05,
    channel_pos=0.2,
    channel_upper=102.0,
    channel_lower=98.0,
    bull_reversal=True,
    bear_reversal=True,
):
    return pd.Series({
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "d_fast": d_fast,
        "d_med1": d_med1,
        "d_med2": d_med2,
        "d_macro": d_macro,
        "ema_20": ema_20,
        "ema_50": ema_50,
        "ema_200": ema_200,
        "atr_14": atr_14,
        "vwap": vwap,
        "pdh": np.nan,
        "pdl": np.nan,
        "pdc": np.nan,
        "channel_slope": channel_slope,
        "channel_pos": channel_pos,
        "channel_upper": channel_upper,
        "channel_lower": channel_lower,
        "bull_reversal": bull_reversal,
        "bear_reversal": bear_reversal,
    })


def test_stochastic_math_bounds_and_monotonicity():
    idx = pd.date_range("2026-11-23 09:30", periods=100, freq="1min", tz="America/New_York")
    # Strictly rising series -> %K = 100 -> %D = 100
    close = pd.Series(np.linspace(100.0, 120.0, 100), index=idx)
    high = close + 0.1
    low = close - 0.1
    d9 = fast_stochastic_d(high, low, close, 9, 3)
    d60 = full_stochastic_d(high, low, close, 60, 10, 10)
    assert d9.iloc[-1] > 94.0
    assert d60.iloc[-1] > 98.0
    assert d9.dropna().between(0.0, 100.0).all()
    assert d60.dropna().between(0.0, 100.0).all()


def test_compute_kurisko_indicators_columns():
    idx = pd.date_range("2026-11-23 09:30", periods=250, freq="1min", tz="America/New_York")
    rng = np.random.default_rng(42)
    close = 100.0 + np.cumsum(rng.normal(0, 0.2, 250))
    df = pd.DataFrame({
        "open": close - 0.05,
        "high": close + 0.25,
        "low": close - 0.25,
        "close": close,
        "volume": rng.integers(1000, 10000, 250),
    }, index=idx)
    ind = compute_kurisko_indicators(df)
    for col in ["d_fast", "d_med1", "d_med2", "d_macro", "ema_20", "ema_50", "ema_200", "vwap", "atr_14", "channel_slope"]:
        assert col in ind.columns
    assert not np.isnan(ind["d_macro"].iloc[-1])


def test_super_signal_long_4stage_state_machine():
    cfg = KuriskoConfig(require_hps_or_channel=True, min_retest_bars=2, max_retest_bars=12)
    sm = SuperSignalStateMachine(cfg)

    # Bar 10: Quad Rotation -> ARMED (all 4 bands < 20), P1=99.0, S1=10.0
    r0 = _make_row(low=99.5, d_fast=15.0, d_med1=15.0, d_med2=15.0, d_macro=15.0)
    r1 = _make_row(low=99.0, d_fast=10.0, d_med1=12.0, d_med2=14.0, d_macro=16.0)
    assert sm.step(10, r1, r0, r0) is None
    assert sm.l_state == "ARMED"

    # Bar 11: Relief bounce -> BOUNCED (d_fast turns up from 10 to 26)
    r2 = _make_row(low=99.6, close=99.9, d_fast=26.0, d_med1=18.0, d_med2=15.0, d_macro=16.0)
    assert sm.step(11, r2, r1, r0) is None
    assert sm.l_state == "BOUNCED"

    # Bar 12: Quick retest makes lower low P2=98.95, while d_fast makes higher low S2=21.0
    r3 = _make_row(low=98.95, close=99.2, d_fast=21.0, d_med1=20.0, d_med2=16.0, d_macro=16.0)
    assert sm.step(12, r3, r2, r1) is None

    # Bar 13: d_fast hooks upward (21.0 -> 25.0) above 20 -> ENTRY!
    r4 = _make_row(low=99.1, close=99.5, d_fast=25.0, d_med1=22.0, d_med2=17.0, d_macro=17.0)
    sig = sm.step(13, r4, r3, r2)
    assert sig is not None
    assert sig.strategy == "SUPER_LONG"
    assert sig.side == "LONG"
    assert sig.stop_loss < 98.95
    assert sig.size_tier == cfg.super_risk_mult
    assert sm.l_state == "IDLE"


def test_super_signal_bounce_invalidation():
    cfg = KuriskoConfig()
    sm = SuperSignalStateMachine(cfg)
    r0 = _make_row(low=99.0, d_fast=10.0, d_med1=10.0, d_med2=10.0, d_macro=10.0)
    sm.step(10, r0, r0, r0)
    assert sm.l_state == "ARMED"
    r1 = _make_row(low=99.5, d_fast=25.0, d_med1=15.0, d_med2=12.0, d_macro=12.0)
    sm.step(11, r1, r0, r0)
    assert sm.l_state == "BOUNCED"
    # Rally > 55 invalidates bounce
    r2 = _make_row(low=100.5, d_fast=60.0, d_med1=40.0, d_med2=20.0, d_macro=15.0)
    sm.step(12, r2, r1, r0)
    assert sm.l_state == "IDLE"


def test_bull_flag_2020_strong_and_weak_grading():
    cfg = KuriskoConfig(flag_impulse_bars=5, flag_impulse_atr_mult=1.5)
    rows = []
    # 6 impulse bars expanding +1.2 (> 1.5 * 0.5 ATR) above ema_20
    for i in range(6):
        rows.append(_make_row(high=101.2, low=100.2, close=101.0, d_fast=80.0 - i * 10, d_med2=85.0, d_macro=88.0, ema_20=100.0, ema_50=98.5, atr_14=0.5))
    # Trigger bar: low touches 20 EMA, close above 50 EMA, d_fast <= 20, d_macro >= 90, d_med2 >= 80
    rows.append(_make_row(high=100.4, low=100.05, close=100.15, d_fast=18.0, d_med2=84.0, d_macro=92.0, ema_20=100.0, ema_50=98.5, atr_14=0.5))
    df_win = pd.DataFrame(rows)

    sig_strong = evaluate_bull_flag_2020(df_win, cfg)
    assert sig_strong is not None
    assert sig_strong.strategy == "BULL_FLAG_2020"
    assert sig_strong.size_tier == 1.0
    assert sig_strong.strength == "A+"

    # Drop d_med2 below 80 -> WEAK setup (0.5x size)
    df_win.iloc[-1, df_win.columns.get_loc("d_med2")] = 70.0
    sig_weak = evaluate_bull_flag_2020(df_win, cfg)
    assert sig_weak is not None
    assert sig_weak.size_tier == 0.5
    assert sig_weak.strength == "WEAK"


def test_bear_flag_and_mandatory_exit_rule():
    cfg = KuriskoConfig()
    # Downtrend bounce: below 200 EMA, 9,3 >= 80, 60,10 under 30, price under the 20/50 EMA
    row_exit = _make_row(close=100.0, d_fast=82.0, d_macro=28.0, ema_20=99.8, ema_50=100.6, ema_200=103.0)
    assert check_mandatory_long_exit(row_exit, cfg) is True
    assert classify_exit_regime(row_exit, None, "LONG") == "COUNTER_TREND"
    # 60,10 above 30 but still falling also counts
    row_fall = _make_row(close=100.0, d_fast=82.0, d_macro=45.0, ema_20=99.8, ema_50=100.6, ema_200=103.0)
    row_prev = _make_row(close=100.0, d_fast=70.0, d_macro=50.0, ema_20=99.8, ema_50=100.6, ema_200=103.0)
    assert check_mandatory_long_exit(row_fall, cfg) is False
    assert check_mandatory_long_exit(row_fall, cfg, row_prev) is True
    # Not a downtrend: above the 200 EMA and VWAP -> let it play out
    row_safe = _make_row(close=100.0, d_fast=82.0, d_macro=18.0, ema_200=95.0, vwap=99.0)
    assert check_mandatory_long_exit(row_safe, cfg) is False
    assert classify_exit_regime(row_safe, None, "LONG") == "WITH_TREND"

    # Bear Flag Short: Close < EMA_200, D_macro <= 20, D_fast rotates >= 80, price <= EMA_20
    rows = [_make_row(high=94.2, low=93.5, close=93.8, d_fast=65.0, d_med2=15.0, d_macro=14.0, ema_20=94.0, ema_200=98.0, atr_14=0.5) for _ in range(5)]
    rows.append(_make_row(high=94.1, low=93.7, close=93.95, d_fast=83.0, d_med2=16.0, d_macro=14.0, ema_20=94.0, ema_200=98.0, atr_14=0.5))
    sig = evaluate_bear_flag_short(pd.DataFrame(rows), cfg)
    assert sig is not None
    assert sig.strategy == "BEAR_FLAG"
    assert sig.side == "SHORT"
    assert sig.strength == "STRONG"
    assert sig.stop_loss > sig.entry_price


def test_v2_adx_and_strict_40_4_and_atr_stops():
    idx = pd.date_range("2026-11-23 09:30", periods=100, freq="1min", tz="America/New_York")
    close = pd.Series(np.linspace(100.0, 125.0, 100), index=idx)
    df = pd.DataFrame({
        "open": close - 0.1,
        "high": close + 0.2,
        "low": close - 0.2,
        "close": close,
        "volume": 5000,
    }, index=idx)
    ind = compute_kurisko_indicators(df)
    assert "adx_14" in ind.columns
    assert ind["adx_14"].iloc[-1] > 40.0  # Strong trend has high ADX

    # V2 strict 40,4 grading rejects weak flags (d_med2 < 80) and uses 1.0x ATR stop
    cfg_v2 = KuriskoConfig.v2(flag_impulse_bars=5, flag_impulse_atr_mult=1.5)
    assert cfg_v2.allow_weak_flag is False
    assert cfg_v2.entry_start_hhmm == (10, 0)
    assert cfg_v2.entry_end_hhmm == (15, 0)
    assert cfg_v2.super_stop_atr_buffer == 0.75
    assert cfg_v2.flag_stop_atr_mult == 1.0

    rows = [
        _make_row(high=101.2, low=100.2, close=101.0, d_fast=80.0 - i * 10, d_med2=85.0, d_macro=88.0, ema_20=100.0, ema_50=98.5, atr_14=0.5)
        for i in range(6)
    ]
    rows.append(_make_row(high=100.4, low=100.05, close=100.15, d_fast=18.0, d_med2=75.0, d_macro=88.0, ema_20=100.0, ema_50=98.5, atr_14=0.5))
    df_win = pd.DataFrame(rows)
    assert evaluate_bull_flag_2020(df_win, cfg_v2) is None  # Weak 40,4 rejected in V2

    df_win.iloc[-1, df_win.columns.get_loc("d_med2")] = 84.0
    sig = evaluate_bull_flag_2020(df_win, cfg_v2)
    assert sig is not None
    # Stop should be ~1.0 * ATR (0.5) below ema_20 (100.0) -> <= 99.55
    assert sig.stop_loss <= 99.55


def test_v2_index_regime_and_sentiment_gates():
    idx = pd.date_range("2026-11-23 10:00", periods=3, freq="1min", tz="America/New_York")
    spy_bull = pd.DataFrame({
        "close": [500.0, 501.0, 502.0],
        "vwap": [499.0, 499.5, 500.0],
        "ema_20": [499.5, 500.0, 500.5],
        "ema_50": [498.0, 498.5, 499.0],
    }, index=idx)
    bull_ok, bear_ok = _spy_regime_at(spy_bull, idx[-1])
    assert bull_ok is True
    assert bear_ok is False

    assert _sentiment_allows("BULL_FLAG_2020", "POSITIVE") is True
    assert _sentiment_allows("BULL_FLAG_2020", "NEUTRAL") is True
    assert _sentiment_allows("BULL_FLAG_2020", "NEGATIVE") is False
    assert _sentiment_allows("BEAR_FLAG", "NEGATIVE") is True
    assert _sentiment_allows("BEAR_FLAG", "NEUTRAL") is False
    assert _sentiment_allows("BEAR_FLAG", "POSITIVE") is False


def _make_bar(
    open_: float,
    high: float,
    low: float,
    close: float,
    d_9_3: float,
    d_14_3: float,
    d_40_4: float,
    d_60_10: float,
    ch_upper: float,
    ch_lower: float,
    in_down_channel: bool = False,
    outside_up_channel: bool = False,
    in_up_channel: bool = False,
    outside_down_channel: bool = False,
    atr_14: float = 0.50,
) -> pd.Series:
    return pd.Series(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "d_9_3": d_9_3,
            "d_14_3": d_14_3,
            "d_40_4": d_40_4,
            "d_60_10": d_60_10,
            "ch_upper": ch_upper,
            "ch_lower": ch_lower,
            "in_down_channel": in_down_channel,
            "outside_up_channel": outside_up_channel,
            "in_up_channel": in_up_channel,
            "outside_down_channel": outside_down_channel,
            "atr_14": atr_14,
        }
    )


def _run_sequence(engine: HolyGrailQuadDivergence, bars: list[pd.Series]) -> list[tuple[int, str]]:
    events = []
    for i in range(2, len(bars)):
        action = engine.on_bar(i, bars[i], bars[i - 1], bars[i - 2])
        if action is not None:
            events.append((i, action))
    return events


def test_holy_grail_long_08_08_sequence():
    """
    Mirrors the 08/08 HPS Quad Divergence chart:
      - Organized downward channel
      - Stage 1: All 4 bands < 20
      - Stage 2: Bounce with 9,3 > 20
      - Stage 3: Quick retest <= Stage 1 low inside channel, 9,3 higher low > 20 hooks up
      - Exit: TP1 at 9,3 >= 80 outside upper channel, then runner exits via trailing stop
    """
    cfg = HolyGrailConfig(
        tick_size=0.25,
        stop_ticks=2,
        equity_atr_stop_mult=0.0,
        base_dollar_risk=250.0,
        holy_grail_size_mult=2.0,
        tp1_fraction=0.50,
        runner_trail_atr_mult=1.0,
    )
    engine = HolyGrailQuadDivergence(cfg)

    bars = [
        _make_bar(102.0, 102.5, 101.5, 101.8, 35, 38, 40, 42, 103.5, 100.5, in_down_channel=True),
        _make_bar(101.8, 102.0, 101.0, 101.2, 25, 28, 30, 32, 103.2, 100.2, in_down_channel=True),
        _make_bar(101.2, 101.3, 100.0, 100.2, 12, 15, 18, 19, 102.8, 99.8, in_down_channel=True),
        _make_bar(100.2, 101.0, 100.2, 100.9, 28, 22, 20, 21, 102.5, 99.6, in_down_channel=True),
        _make_bar(100.9, 100.9, 99.75, 100.0, 22, 24, 22, 23, 102.2, 99.4, in_down_channel=True),
        _make_bar(100.0, 100.8, 99.9, 100.75, 26, 27, 25, 26, 102.0, 99.2, in_down_channel=True),
        _make_bar(100.8, 103.0, 100.8, 102.8, 84, 72, 55, 45, 101.8, 99.0, outside_up_channel=True),
        _make_bar(102.8, 104.0, 102.6, 103.8, 88, 80, 65, 55, 102.0, 99.2, outside_up_channel=True),
        _make_bar(103.8, 103.8, 102.0, 102.2, 60, 65, 60, 52, 102.2, 99.4, outside_up_channel=True),
    ]

    events = _run_sequence(engine, bars)
    assert events == [
        (5, "HOLY_GRAIL_LONG_ENTRY"),
        (6, "TP1_PARTIAL_OUTSIDE_CHANNEL"),
        (8, "TRAILING_STOP"),
    ]
    assert len(engine.closed) == 1
    pos = engine.closed[0]
    assert pos.direction == 1
    assert pos.tp1_taken is True
    assert pos.realized_pnl > 0


def test_holy_grail_short_mirror_sequence():
    """
    Symmetric Short Holy Grail mirror:
      - Organized upward channel
      - Stage 1: All 4 bands > 80
      - Stage 2: Relief drop with 9,3 < 80
      - Stage 3: Quick retest >= Stage 1 high inside channel, 9,3 lower high < 80 hooks down
      - Exit: TP1 at 9,3 <= 20 outside lower channel, then runner exits via trailing stop
    """
    cfg = HolyGrailConfig(
        tick_size=0.25,
        stop_ticks=2,
        equity_atr_stop_mult=0.0,
        base_dollar_risk=250.0,
        holy_grail_size_mult=2.0,
        tp1_fraction=0.50,
        runner_trail_atr_mult=1.0,
    )
    engine = HolyGrailQuadDivergence(cfg)

    bars = [
        _make_bar(98.0, 98.5, 97.5, 98.2, 65, 62, 60, 58, 99.5, 96.5, in_up_channel=True),
        _make_bar(98.2, 99.0, 98.0, 98.8, 75, 72, 70, 68, 99.8, 96.8, in_up_channel=True),
        _make_bar(98.8, 100.0, 98.7, 99.8, 88, 85, 82, 81, 100.2, 97.2, in_up_channel=True),
        _make_bar(99.8, 99.8, 99.0, 99.1, 72, 78, 80, 79, 100.4, 97.5, in_up_channel=True),
        _make_bar(99.1, 100.25, 99.1, 100.0, 78, 76, 78, 77, 100.6, 97.8, in_up_channel=True),
        _make_bar(100.0, 100.1, 99.2, 99.25, 74, 73, 75, 74, 100.8, 98.0, in_up_channel=True),
        _make_bar(99.2, 99.2, 97.0, 97.2, 16, 28, 45, 55, 101.0, 98.2, outside_down_channel=True),
        _make_bar(97.2, 97.4, 96.0, 96.2, 12, 20, 35, 45, 100.8, 98.0, outside_down_channel=True),
        _make_bar(96.2, 98.0, 96.2, 97.8, 40, 35, 40, 48, 100.6, 97.8, outside_down_channel=True),
    ]

    events = _run_sequence(engine, bars)
    assert events == [
        (5, "HOLY_GRAIL_SHORT_ENTRY"),
        (6, "TP1_PARTIAL_OUTSIDE_CHANNEL"),
        (8, "TRAILING_STOP"),
    ]
    assert len(engine.closed) == 1
    pos = engine.closed[0]
    assert pos.direction == -1
    assert pos.tp1_taken is True
    assert pos.realized_pnl > 0


def test_holy_grail_short_counter_trend_takes_profit_and_breakeven():
    """
    Setup 3 mirror: short inside an uptrend (above 200 EMA, 60,10 >= 70, price above the 20/50 EMA).
    When the 9,3 reaches 20 it is only a dip: take profits and move the stop to breakeven on the rest.
    """
    engine = HolyGrailQuadDivergence(HolyGrailConfig(tick_size=0.25, equity_atr_stop_mult=0.0))

    bars = [
        _make_bar(98.0, 98.5, 97.5, 98.2, 65, 62, 60, 58, 99.5, 96.5, in_up_channel=True),
        _make_bar(98.2, 99.0, 98.0, 98.8, 75, 72, 70, 68, 99.8, 96.8, in_up_channel=True),
        _make_bar(98.8, 100.0, 98.7, 99.8, 88, 85, 82, 81, 100.2, 97.2, in_up_channel=True),
        _make_bar(99.8, 99.8, 99.0, 99.1, 72, 78, 80, 79, 100.4, 97.5, in_up_channel=True),
        _make_bar(99.1, 100.25, 99.1, 100.0, 78, 76, 78, 77, 100.6, 97.8, in_up_channel=True),
        _make_bar(100.0, 100.1, 99.2, 99.25, 74, 73, 75, 76, 100.8, 98.0, in_up_channel=True),
        _make_bar(99.25, 99.3, 98.4, 98.5, 18, 40, 65, 78, 101.0, 98.0, in_up_channel=True),
    ]
    bars[6]["ema_200"] = 95.0
    bars[6]["ema_50"] = 97.0
    bars[6]["ema_20"] = 98.8

    events = _run_sequence(engine, bars)
    assert events == [
        (5, "HOLY_GRAIL_SHORT_ENTRY"),
        (6, "TP1_COUNTER_TREND_BOUNCE"),
    ]
    assert engine.pos is not None
    assert engine.pos.tp1_taken is True
    assert engine.pos.stop_price <= engine.pos.entry_price  # stop moved to breakeven
    assert engine.pos.realized_pnl > 0


def test_holy_grail_long_with_trend_exits_on_60_10_rotation():
    """
    Setup 3: not a downtrend (price above the 200 EMA and VWAP) -> no 9,3 profit-taking;
    wider trail, first profits when the 60,10 rotates to 80, out when it rolls back under.
    """
    cfg = HolyGrailConfig(tick_size=0.25, stop_ticks=2, equity_atr_stop_mult=0.0)
    engine = HolyGrailQuadDivergence(cfg)

    bars = [
        _make_bar(102.0, 102.5, 101.5, 101.8, 35, 38, 40, 42, 103.5, 100.5, in_down_channel=True),
        _make_bar(101.8, 102.0, 101.0, 101.2, 25, 28, 30, 32, 103.2, 100.2, in_down_channel=True),
        _make_bar(101.2, 101.3, 100.0, 100.2, 12, 15, 18, 19, 102.8, 99.8, in_down_channel=True),
        _make_bar(100.2, 101.0, 100.2, 100.9, 28, 22, 20, 21, 102.5, 99.6, in_down_channel=True),
        _make_bar(100.9, 100.9, 99.75, 100.0, 22, 24, 22, 23, 102.2, 99.4, in_down_channel=True),
        _make_bar(100.0, 100.8, 99.9, 100.75, 26, 27, 25, 26, 102.0, 99.2, in_down_channel=True),
        _make_bar(100.8, 103.0, 100.8, 102.8, 84, 72, 55, 45, 101.8, 99.0, outside_up_channel=True),
        _make_bar(102.8, 104.0, 102.6, 103.8, 88, 80, 65, 55, 102.0, 99.2, outside_up_channel=True),
        _make_bar(103.8, 104.5, 103.6, 104.3, 90, 85, 75, 82, 102.2, 99.4, outside_up_channel=True),
        _make_bar(104.3, 104.6, 103.9, 104.0, 70, 75, 72, 76, 102.4, 99.6, outside_up_channel=True),
    ]
    bars[6]["ema_200"] = 99.0
    bars[6]["vwap"] = 100.5

    events = _run_sequence(engine, bars)
    assert events == [
        (5, "HOLY_GRAIL_LONG_ENTRY"),
        (8, "TP1_MACRO_ROTATION"),
        (9, "MACRO_ROTATION_EXIT"),
    ]
    pos = engine.closed[0]
    assert pos.let_run is True
    assert pos.realized_pnl > 0


def test_bull_flag_2020_either_trigger_first_touch_only():
    cfg = KuriskoConfig(flag_impulse_bars=5, flag_impulse_atr_mult=1.5)
    pole = [
        _make_row(high=101.2, low=100.6, close=101.0, d_fast=80.0 - i * 8, d_med2=85.0, d_macro=91.0, ema_20=100.0, ema_50=98.5, atr_14=0.5)
        for i in range(6)
    ]
    # 9,3 touches 20 while price is still above the 20 EMA -> entry (whichever comes first)
    stoch_first = _make_row(high=100.9, low=100.5, close=100.6, d_fast=19.0, d_med2=84.0, d_macro=91.0, ema_20=100.0, ema_50=98.5, atr_14=0.5)
    sig = evaluate_bull_flag_2020(pd.DataFrame(pole + [stoch_first]), cfg)
    assert sig is not None and sig.strength == "A+"

    # Price touches the 20 EMA before the 9,3 reaches 20 -> entry
    ema_first = _make_row(high=100.6, low=100.05, close=100.2, d_fast=35.0, d_med2=84.0, d_macro=91.0, ema_20=100.0, ema_50=98.5, atr_14=0.5)
    assert evaluate_bull_flag_2020(pd.DataFrame(pole + [ema_first]), cfg) is not None

    # Second bar of the same pullback does not re-trigger
    again = _make_row(high=100.4, low=100.0, close=100.1, d_fast=15.0, d_med2=84.0, d_macro=91.0, ema_20=100.0, ema_50=98.5, atr_14=0.5)
    assert evaluate_bull_flag_2020(pd.DataFrame(pole[1:] + [ema_first, again]), cfg) is None

    # 60,10 not embedded (< 85) -> no trade
    weak = stoch_first.copy()
    weak["d_macro"] = 82.0
    assert evaluate_bull_flag_2020(pd.DataFrame(pole + [weak]), cfg) is None


def test_add_organized_channel_features_both_directions():
    idx = pd.date_range("2026-11-23 09:30", periods=40, freq="1min", tz="America/New_York")
    # Clean downward channel
    c_down = pd.Series(np.linspace(110.0, 100.0, 40), index=idx)
    df_down = pd.DataFrame({
        "open": c_down + 0.05,
        "high": c_down + 0.2,
        "low": c_down - 0.2,
        "close": c_down,
        "volume": 5000,
    }, index=idx)
    out_down = add_organized_channel_features(compute_kurisko_indicators(df_down), window=25)
    assert bool(out_down["in_down_channel"].iloc[-1]) is True
    assert bool(out_down["in_up_channel"].iloc[-1]) is False

    # Clean upward channel
    c_up = pd.Series(np.linspace(100.0, 110.0, 40), index=idx)
    df_up = pd.DataFrame({
        "open": c_up - 0.05,
        "high": c_up + 0.2,
        "low": c_up - 0.2,
        "close": c_up,
        "volume": 5000,
    }, index=idx)
    out_up = add_organized_channel_features(compute_kurisko_indicators(df_up), window=25)
    assert bool(out_up["in_up_channel"].iloc[-1]) is True
    assert bool(out_up["in_down_channel"].iloc[-1]) is False
