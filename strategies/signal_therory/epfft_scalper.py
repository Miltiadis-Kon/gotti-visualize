"""
Strategy 1: End-Point Fast Fourier Transform (EPFFT) Sliding Window Scalper
===========================================================================
Timeframe : 1m – 5m Candles (Quick Profit / Scalping)
Core Theory:
  - Runs a causal sliding window (64–256 bars) with Hamming or Blackman tapering
    to suppress spectral leakage without endpoint repainting.
  - Zeros out frequency bins below `noise_threshold_pct` of peak spectral magnitude,
    reconstructing the filtered endpoint and projecting 1 bar ahead (`epfft_proj`).
Execution:
  - Enter LONG when the projected EPFFT curve turns upward from a local trough by
    at least `max(min_reversal_pts, min_reversal_atr * ATR)`.
  - Exit on a fixed tick/ATR profit target OR as soon as the projected EPFFT curve
    turns downward (plus protective ATR stop loss and 15:55 ET session flatten).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from strategies.signal_therory.base import SignalTheoryLumibotBase, compute_backtest_metrics
from strategies.signal_therory.filters import causal_epfft, compute_causal_atr


@dataclass
class EPFFTConfig:
    window: int = 64
    window_type: str = "hamming"          # "hamming" or "blackman"
    noise_threshold_pct: float = 0.20     # Zero spectral bins < 20% of dominant bin
    min_reversal_pts: float = 0.04        # Minimum point bounce off EPFFT trough
    min_reversal_atr: float = 0.20        # Volatility-normalized minimum bounce (in ATRs)
    tick_size: float = 0.01
    fixed_tick_target: int = 25           # Minimum fixed ticks target (25 ticks = $0.25)
    target_atr_mult: float = 1.6          # Scaled target for higher-priced equities
    stop_atr_mult: float = 1.2            # Protective stop distance in ATRs
    max_trades_per_day: int = 4
    base_risk: float = 250.0
    initial_capital: float = 100_000.0


def compute_epfft_signals(df: pd.DataFrame, cfg: Optional[EPFFTConfig] = None) -> pd.DataFrame:
    """Computes strictly causal EPFFT sliding-window features on `df`."""
    c = cfg or EPFFTConfig()
    out = df.copy()
    out.columns = [str(col).lower() for col in out.columns]
    out["atr"] = compute_causal_atr(out, 14)

    ep = causal_epfft(
        out["close"].astype(float),
        window=c.window,
        window_type=c.window_type,
        noise_threshold_pct=c.noise_threshold_pct,
    )
    for col in ep.columns:
        out[col] = ep[col]

    out["ema_trend"] = out["close"].astype(float).ewm(span=50, adjust=False).mean()
    return out


def simulate_epfft_scalp(
    df: pd.DataFrame,
    ticker: str = "TICKER",
    timeframe: str = "5m",
    cfg: Optional[EPFFTConfig] = None,
) -> Dict[str, Any]:
    """Causal bar-by-bar simulation of Strategy 1 (EPFFT Sliding Window Scalper)."""
    c = cfg or EPFFTConfig()
    if df is None or len(df) < c.window + 5:
        return {"trades": [], "metrics": compute_backtest_metrics([], df, c.initial_capital), "df": df}

    data = compute_epfft_signals(df, c)
    closes = data["close"].to_numpy(dtype=float)
    opens = data["open"].to_numpy(dtype=float)
    highs = data["high"].to_numpy(dtype=float)
    lows = data["low"].to_numpy(dtype=float)
    atrs = data["atr"].to_numpy(dtype=float)
    proj = data["epfft_proj"].to_numpy(dtype=float)
    rev = data["epfft_reversal"].to_numpy(dtype=float)
    ema_tr = data["ema_trend"].to_numpy(dtype=float)
    idx_ts = data.index

    pos: Optional[Dict[str, Any]] = None
    trades: List[Dict[str, Any]] = []
    cur_day = None
    trades_today = 0
    consumed_trough = np.nan
    trough_vals = data["epfft_trough"].to_numpy(dtype=float)

    for i in range(c.window + 2, len(data)):
        ts = idx_ts[i]
        bar_date = ts.date()
        if bar_date != cur_day:
            cur_day = bar_date
            trades_today = 0

        t_str = ts.strftime("%H:%M") if hasattr(ts, "strftime") else str(ts)
        is_intraday = timeframe.lower() in ("1m", "2m", "3m", "5m", "15m")
        is_eod = is_intraday and ((ts.hour == 15 and ts.minute >= 55) or ts.hour >= 16)

        # 1. Manage open LONG position
        if pos is not None:
            exit_px: Optional[float] = None
            reason = ""

            if l_hit := (lows[i] <= pos["stop"]):
                exit_px = min(opens[i], pos["stop"])
                reason = "STOP_LOSS"
            elif highs[i] >= pos["tp"]:
                exit_px = max(opens[i], pos["tp"])
                reason = "TICK_TARGET"
            elif not np.isnan(proj[i]) and not np.isnan(proj[i - 1]) and proj[i] < proj[i - 1]:
                # Projected EPFFT curve turned downward
                exit_px = closes[i]
                reason = "EPFFT_TURN_DOWN"
            elif is_eod or i == len(data) - 1:
                exit_px = closes[i]
                reason = "EOD_FLATTEN"

            if exit_px is not None:
                pnl = (exit_px - pos["entry"]) * pos["qty"]
                trades.append(
                    {
                        "date": str(bar_date),
                        "ticker": ticker,
                        "strategy": "epfft_scalp",
                        "setup": "EPFFT_TROUGH_REVERSAL_LONG",
                        "timeframe": timeframe,
                        "side": "LONG",
                        "entry_bar": pos["entry_bar"],
                        "exit_bar": i,
                        "bars_held": i - pos["entry_bar"],
                        "entry_time": pos["entry_time"],
                        "exit_time": t_str,
                        "entry_price": round(pos["entry"], 4),
                        "exit_price": round(exit_px, 4),
                        "initial_stop": round(pos["stop"], 4),
                        "qty": pos["qty"],
                        "pnl": round(pnl, 2),
                        "r_multiple": round(pnl / max(c.base_risk, 1.0), 3),
                        "exit_reason": reason,
                    }
                )
                pos = None
            continue

        # 2. Check causal LONG entry when flat
        if is_eod or trades_today >= c.max_trades_per_day:
            continue
        if is_intraday and (ts.hour < 9 or (ts.hour == 9 and ts.minute < 45) or (ts.hour == 15 and ts.minute > 35)):
            continue
        if np.isnan(proj[i]) or np.isnan(proj[i - 1]) or np.isnan(rev[i]):
            continue

        atr_val = max(atrs[i], closes[i] * 0.002, c.tick_size)
        min_thresh = max(c.min_reversal_pts, c.min_reversal_atr * atr_val)

        # Curve is rising AND has reversed upward >= threshold from a fresh local trough
        fresh_trough = np.isnan(consumed_trough) or abs(trough_vals[i] - consumed_trough) > 1e-6
        rising_now = proj[i] > proj[i - 1] and proj[i] > data["epfft_curr"].iloc[i]
        trend_ok = closes[i] >= ema_tr[i] - 0.5 * atr_val

        if fresh_trough and rising_now and rev[i] >= min_thresh and trend_ok:
            entry_px = closes[i]
            stop_px = entry_px - c.stop_atr_mult * atr_val
            target_dist = max(c.fixed_tick_target * c.tick_size, c.target_atr_mult * atr_val)
            tp_px = entry_px + target_dist
            rps = max(entry_px - stop_px, c.tick_size)
            qty = max(1, int(c.base_risk // rps))

            pos = {
                "entry": entry_px,
                "stop": stop_px,
                "tp": tp_px,
                "qty": qty,
                "entry_bar": i,
                "entry_time": t_str,
            }
            consumed_trough = trough_vals[i]
            trades_today += 1

    metrics = compute_backtest_metrics(trades, data, c.initial_capital)
    return {"trades": trades, "metrics": metrics, "df": data}


class EPFFTScalpStrategy(SignalTheoryLumibotBase):
    """Lumibot Strategy wrapper for End-Point Fast Fourier Transform (EPFFT) Scalping."""

    parameters = {
        **SignalTheoryLumibotBase.parameters,
        "TradingStyle": "scalping",
        "Timeframe": "5M",
        "LookbackBars": 180,
        "Window": 64,
        "WindowType": "hamming",
        "NoiseThresholdPct": 0.20,
        "MinReversalPts": 0.04,
        "MinReversalATR": 0.20,
        "FixedTickTarget": 25,
        "TargetATRMult": 1.6,
        "StopATRMult": 1.2,
    }

    def _cfg(self) -> EPFFTConfig:
        return EPFFTConfig(
            window=int(self.parameters.get("Window", 64)),
            window_type=str(self.parameters.get("WindowType", "hamming")),
            noise_threshold_pct=float(self.parameters.get("NoiseThresholdPct", 0.20)),
            min_reversal_pts=float(self.parameters.get("MinReversalPts", 0.04)),
            min_reversal_atr=float(self.parameters.get("MinReversalATR", 0.20)),
            fixed_tick_target=int(self.parameters.get("FixedTickTarget", 25)),
            target_atr_mult=float(self.parameters.get("TargetATRMult", 1.6)),
            stop_atr_mult=float(self.parameters.get("StopATRMult", 1.2)),
        )

    def enrich_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return compute_epfft_signals(df, self._cfg())

    def check_entry(self, df: pd.DataFrame, i: int) -> Optional[Dict[str, Any]]:
        c = self._cfg()
        if i < c.window + 2:
            return None
        p_now = float(df["epfft_proj"].iloc[i])
        p_prev = float(df["epfft_proj"].iloc[i - 1])
        rev = float(df["epfft_reversal"].iloc[i])
        if np.isnan(p_now) or np.isnan(p_prev) or np.isnan(rev):
            return None
        close_px = float(df["close"].iloc[i])
        atr_val = max(float(df["atr"].iloc[i]), close_px * 0.002, c.tick_size)
        min_thresh = max(c.min_reversal_pts, c.min_reversal_atr * atr_val)

        if p_now > p_prev and p_now > float(df["epfft_curr"].iloc[i]) and rev >= min_thresh:
            stop_px = close_px - c.stop_atr_mult * atr_val
            tp_px = close_px + max(c.fixed_tick_target * c.tick_size, c.target_atr_mult * atr_val)
            return {"side": "buy", "stop_loss": stop_px, "take_profit": tp_px, "tag": "EPFFT_LONG"}
        return None

    def check_signal_exit(self, df: pd.DataFrame, i: int, pos_side: str, bars_held: int) -> Optional[str]:
        p_now = float(df["epfft_proj"].iloc[i])
        p_prev = float(df["epfft_proj"].iloc[i - 1])
        if not np.isnan(p_now) and not np.isnan(p_prev) and p_now < p_prev:
            return "EPFFT_TURN_DOWN"
        return None
