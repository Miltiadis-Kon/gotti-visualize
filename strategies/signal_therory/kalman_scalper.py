"""
Strategy 2: Kalman Filter Innovation (Residual) Scalping
========================================================
Timeframe : 1m – 5m Candles (Quick Profit / Microstructure Mean Reversion)
Core Theory:
  - Recursive state-space estimator continuously updates a stock's hidden "true"
    price (`kalman_est`) from noisy 1m/5m bars, dynamically adjusting Kalman gain
    between process noise and measurement noise.
  - Emits the real-time **innovation** (`close - kalman_est`) and its causal rolling
    standard-deviation z-score (`kalman_innov_z`).
Execution:
  - Treat spikes exceeding +-2.0 standard deviations in the innovation as temporary
    liquidity/microstructure dislocations.
  - Fade the move (LONG when innovation < -2 SD; SHORT when innovation > +2 SD)
    and take quick profit as price snaps back to `kalman_est`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from strategies.signal_therory.base import SignalTheoryLumibotBase, compute_backtest_metrics
from strategies.signal_therory.filters import causal_kalman_innovation, compute_causal_atr


@dataclass
class KalmanScalpConfig:
    process_noise_q: float = 0.012
    meas_noise_r: float = 1.0
    velocity_damping: float = 0.78
    z_window: int = 50
    entry_z_threshold: float = 2.0        # +-2.0 SD innovation trigger
    stop_atr_mult: float = 1.5            # Protective catastrophe stop
    max_hold_bars: int = 18               # Microstructure fade time-stop
    max_trades_per_day: int = 5
    base_risk: float = 250.0
    initial_capital: float = 100_000.0


def compute_kalman_signals(df: pd.DataFrame, cfg: Optional[KalmanScalpConfig] = None) -> pd.DataFrame:
    """Computes strictly causal state-space Kalman estimate & innovation z-scores."""
    c = cfg or KalmanScalpConfig()
    out = df.copy()
    out.columns = [str(col).lower() for col in out.columns]
    out["atr"] = compute_causal_atr(out, 14)

    kf = causal_kalman_innovation(
        out["close"].astype(float),
        process_noise_q=c.process_noise_q,
        meas_noise_r=c.meas_noise_r,
        velocity_damping=c.velocity_damping,
        z_window=c.z_window,
    )
    for col in kf.columns:
        out[col] = kf[col]
    return out


def simulate_kalman_scalp(
    df: pd.DataFrame,
    ticker: str = "TICKER",
    timeframe: str = "5m",
    cfg: Optional[KalmanScalpConfig] = None,
) -> Dict[str, Any]:
    """Causal bar-by-bar simulation of Strategy 2 (Kalman Filter Innovation Scalping)."""
    c = cfg or KalmanScalpConfig()
    warmup = max(c.z_window, 25)
    if df is None or len(df) < warmup + 5:
        return {"trades": [], "metrics": compute_backtest_metrics([], df, c.initial_capital), "df": df}

    data = compute_kalman_signals(df, c)
    closes = data["close"].to_numpy(dtype=float)
    opens = data["open"].to_numpy(dtype=float)
    highs = data["high"].to_numpy(dtype=float)
    lows = data["low"].to_numpy(dtype=float)
    atrs = data["atr"].to_numpy(dtype=float)
    k_est = data["kalman_est"].to_numpy(dtype=float)
    z_arr = data["kalman_innov_z"].to_numpy(dtype=float)
    idx_ts = data.index

    pos: Optional[Dict[str, Any]] = None
    trades: List[Dict[str, Any]] = []
    cur_day = None
    trades_today = 0

    for i in range(warmup, len(data)):
        ts = idx_ts[i]
        bar_date = ts.date()
        if bar_date != cur_day:
            cur_day = bar_date
            trades_today = 0

        t_str = ts.strftime("%H:%M") if hasattr(ts, "strftime") else str(ts)
        is_intraday = timeframe.lower() in ("1m", "2m", "3m", "5m", "15m")
        is_eod = is_intraday and ((ts.hour == 15 and ts.minute >= 55) or ts.hour >= 16)

        # 1. Manage open position (target dynamically tracks real-time Kalman state estimate)
        if pos is not None:
            bars_held = i - pos["entry_bar"]
            exit_px: Optional[float] = None
            reason = ""
            live_target = k_est[i]

            if pos["dir"] == 1:
                if lows[i] <= pos["stop"]:
                    exit_px = min(opens[i], pos["stop"])
                    reason = "STOP_LOSS"
                elif highs[i] >= live_target or z_arr[i] >= 0.0:
                    exit_px = live_target if highs[i] >= live_target >= lows[i] else closes[i]
                    reason = "KALMAN_MEAN_REVERT"
                elif bars_held >= c.max_hold_bars:
                    exit_px = closes[i]
                    reason = "TIME_STOP"
                elif is_eod or i == len(data) - 1:
                    exit_px = closes[i]
                    reason = "EOD_FLATTEN"
            else:
                if highs[i] >= pos["stop"]:
                    exit_px = max(opens[i], pos["stop"])
                    reason = "STOP_LOSS"
                elif lows[i] <= live_target or z_arr[i] <= 0.0:
                    exit_px = live_target if lows[i] <= live_target <= highs[i] else closes[i]
                    reason = "KALMAN_MEAN_REVERT"
                elif bars_held >= c.max_hold_bars:
                    exit_px = closes[i]
                    reason = "TIME_STOP"
                elif is_eod or i == len(data) - 1:
                    exit_px = closes[i]
                    reason = "EOD_FLATTEN"

            if exit_px is not None:
                pnl = ((exit_px - pos["entry"]) if pos["dir"] == 1 else (pos["entry"] - exit_px)) * pos["qty"]
                trades.append(
                    {
                        "date": str(bar_date),
                        "ticker": ticker,
                        "strategy": "kalman_innovation",
                        "setup": pos["setup"],
                        "timeframe": timeframe,
                        "side": "LONG" if pos["dir"] == 1 else "SHORT",
                        "entry_bar": pos["entry_bar"],
                        "exit_bar": i,
                        "bars_held": bars_held,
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

        # 2. Check +-2 SD innovation fade entries when flat
        if is_eod or trades_today >= c.max_trades_per_day:
            continue
        if is_intraday and (ts.hour < 9 or (ts.hour == 9 and ts.minute < 40) or (ts.hour == 15 and ts.minute > 40)):
            continue

        z_val = z_arr[i]
        if np.isnan(z_val) or abs(z_val) < c.entry_z_threshold:
            continue

        atr_val = max(atrs[i], closes[i] * 0.002, 0.02)
        entry_px = closes[i]

        if z_val <= -c.entry_z_threshold and entry_px < k_est[i]:
            stop_px = entry_px - c.stop_atr_mult * atr_val
            rps = max(entry_px - stop_px, 0.02)
            qty = max(1, int(c.base_risk // rps))
            pos = {
                "dir": 1,
                "setup": "KALMAN_INNOV_FADE_LONG",
                "entry": entry_px,
                "stop": stop_px,
                "qty": qty,
                "entry_bar": i,
                "entry_time": t_str,
            }
            trades_today += 1
        elif z_val >= c.entry_z_threshold and entry_px > k_est[i]:
            stop_px = entry_px + c.stop_atr_mult * atr_val
            rps = max(stop_px - entry_px, 0.02)
            qty = max(1, int(c.base_risk // rps))
            pos = {
                "dir": -1,
                "setup": "KALMAN_INNOV_FADE_SHORT",
                "entry": entry_px,
                "stop": stop_px,
                "qty": qty,
                "entry_bar": i,
                "entry_time": t_str,
            }
            trades_today += 1

    metrics = compute_backtest_metrics(trades, data, c.initial_capital)
    return {"trades": trades, "metrics": metrics, "df": data}


class KalmanInnovationScalpStrategy(SignalTheoryLumibotBase):
    """Lumibot Strategy wrapper for Kalman Filter Innovation (Residual) Scalping."""

    parameters = {
        **SignalTheoryLumibotBase.parameters,
        "TradingStyle": "scalping",
        "Timeframe": "5M",
        "LookbackBars": 150,
        "ProcessNoiseQ": 0.012,
        "MeasNoiseR": 1.0,
        "ZWindow": 50,
        "EntryZThreshold": 2.0,
        "StopATRMult": 1.5,
        "MaxHoldBars": 18,
    }

    def _cfg(self) -> KalmanScalpConfig:
        return KalmanScalpConfig(
            process_noise_q=float(self.parameters.get("ProcessNoiseQ", 0.012)),
            meas_noise_r=float(self.parameters.get("MeasNoiseR", 1.0)),
            z_window=int(self.parameters.get("ZWindow", 50)),
            entry_z_threshold=float(self.parameters.get("EntryZThreshold", 2.0)),
            stop_atr_mult=float(self.parameters.get("StopATRMult", 1.5)),
            max_hold_bars=int(self.parameters.get("MaxHoldBars", 18)),
        )

    def enrich_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return compute_kalman_signals(df, self._cfg())

    def check_entry(self, df: pd.DataFrame, i: int) -> Optional[Dict[str, Any]]:
        c = self._cfg()
        if i < c.z_window:
            return None
        z_val = float(df["kalman_innov_z"].iloc[i])
        close_px = float(df["close"].iloc[i])
        k_est = float(df["kalman_est"].iloc[i])
        atr_val = max(float(df["atr"].iloc[i]), close_px * 0.002, 0.02)

        if z_val <= -c.entry_z_threshold and close_px < k_est:
            return {
                "side": "buy",
                "stop_loss": close_px - c.stop_atr_mult * atr_val,
                "take_profit": k_est,
                "tag": "KALMAN_FADE_LONG",
            }
        if z_val >= c.entry_z_threshold and close_px > k_est:
            return {
                "side": "sell",
                "stop_loss": close_px + c.stop_atr_mult * atr_val,
                "take_profit": k_est,
                "tag": "KALMAN_FADE_SHORT",
            }
        return None

    def check_signal_exit(self, df: pd.DataFrame, i: int, pos_side: str, bars_held: int) -> Optional[str]:
        c = self._cfg()
        z_val = float(df["kalman_innov_z"].iloc[i])
        close_px = float(df["close"].iloc[i])
        k_est = float(df["kalman_est"].iloc[i])
        if pos_side == "buy" and (close_px >= k_est or z_val >= 0.0):
            return "KALMAN_SNAPBACK"
        if pos_side == "sell" and (close_px <= k_est or z_val <= 0.0):
            return "KALMAN_SNAPBACK"
        if bars_held >= c.max_hold_bars:
            return "TIME_STOP"
        return None
