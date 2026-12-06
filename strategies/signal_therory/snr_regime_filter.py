"""
Strategy 4: Signal-to-Noise Ratio (SNR) Regime Filter
=====================================================
Timeframe : 1h – 4h Candles (Swing Trading, 1–2 Week Hold)
Core Theory:
  - Quantifies whether price movement is driven by directional signal amplitude
    or random volatility path noise over lookback `L`:
        SNR_t = 100 * |Close_t - Close_{t-L}| / sqrt(L * sum((dClose)^2))
  - Smoothing SNR with `SMA(sma_period)` detects transitions out of low-SNR
    choppy ranges into clean directional trends.
Execution:
  - Enter LONG when SNR crosses above `SNR_SMA` in the direction of positive
    price momentum (and optionally SHORT when crossing above `SNR_SMA` on
    negative momentum when `allow_short=True`).
  - Exit (or reverse) when SNR drops back below `SNR_SMA`, or if protective
    ATR stop triggers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from strategies.signal_therory.base import SignalTheoryLumibotBase, compute_backtest_metrics
from strategies.signal_therory.filters import causal_snr_regime, compute_causal_atr


@dataclass
class SNRRegimeConfig:
    lookback: int = 20
    sma_period: int = 14
    min_snr: float = 16.0                 # Noise-floor gate to reject dead-flat chop
    allow_short: bool = False             # Long-biased for equities; set True for long/short reversal
    stop_atr_mult: float = 2.4
    trail_atr_mult: float = 2.8
    base_risk: float = 1_000.0
    initial_capital: float = 100_000.0


def compute_snr_regime_signals(
    df: pd.DataFrame, cfg: Optional[SNRRegimeConfig] = None
) -> pd.DataFrame:
    """Computes strictly causal rolling SNR, SNR SMA, and directional momentum."""
    c = cfg or SNRRegimeConfig()
    out = df.copy()
    out.columns = [str(col).lower() for col in out.columns]
    out["atr"] = compute_causal_atr(out, 14)

    snr_df = causal_snr_regime(
        out["close"].astype(float),
        lookback=c.lookback,
        sma_period=c.sma_period,
    )
    for col in snr_df.columns:
        out[col] = snr_df[col]
    return out


def simulate_snr_regime(
    df: pd.DataFrame,
    ticker: str = "TICKER",
    timeframe: str = "1h",
    cfg: Optional[SNRRegimeConfig] = None,
) -> Dict[str, Any]:
    """Causal bar-by-bar simulation of Strategy 4 (SNR Regime Filter)."""
    c = cfg or SNRRegimeConfig()
    warmup = c.lookback + c.sma_period + 2
    if df is None or len(df) < warmup + 5:
        return {"trades": [], "metrics": compute_backtest_metrics([], df, c.initial_capital), "df": df}

    data = compute_snr_regime_signals(df, c)
    closes = data["close"].to_numpy(dtype=float)
    opens = data["open"].to_numpy(dtype=float)
    highs = data["high"].to_numpy(dtype=float)
    lows = data["low"].to_numpy(dtype=float)
    atrs = data["atr"].to_numpy(dtype=float)
    snr = data["snr"].to_numpy(dtype=float)
    snr_sma = data["snr_sma"].to_numpy(dtype=float)
    mom = data["snr_momentum"].to_numpy(dtype=float)
    trend_ema = data["snr_trend_ema"].to_numpy(dtype=float)
    idx_ts = data.index

    pos: Optional[Dict[str, Any]] = None
    trades: List[Dict[str, Any]] = []

    for i in range(warmup, len(data)):
        ts = idx_ts[i]
        d_str = str(ts.date()) if hasattr(ts, "date") else str(ts)[:10]
        t_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)

        atr_val = max(atrs[i], closes[i] * 0.004, 0.05)

        # 1. Manage open position
        if pos is not None:
            bars_held = i - pos["entry_bar"]
            exit_px: Optional[float] = None
            reason = ""

            if pos["dir"] == 1:
                if lows[i] <= pos["stop"]:
                    exit_px = min(opens[i], pos["stop"])
                    reason = "ATR_STOP"
                elif not np.isnan(snr[i]) and not np.isnan(snr_sma[i]) and snr[i] < snr_sma[i] and bars_held >= 2:
                    exit_px = closes[i]
                    reason = "SNR_BELOW_SMA"
                elif i == len(data) - 1:
                    exit_px = closes[i]
                    reason = "END_OF_SERIES"
                else:
                    pos["stop"] = max(pos["stop"], closes[i] - c.trail_atr_mult * atr_val)
            else:
                if highs[i] >= pos["stop"]:
                    exit_px = max(opens[i], pos["stop"])
                    reason = "ATR_STOP"
                elif not np.isnan(snr[i]) and not np.isnan(snr_sma[i]) and snr[i] < snr_sma[i] and bars_held >= 2:
                    exit_px = closes[i]
                    reason = "SNR_BELOW_SMA"
                elif i == len(data) - 1:
                    exit_px = closes[i]
                    reason = "END_OF_SERIES"
                else:
                    pos["stop"] = min(pos["stop"], closes[i] + c.trail_atr_mult * atr_val)

            if exit_px is not None:
                pnl = ((exit_px - pos["entry"]) if pos["dir"] == 1 else (pos["entry"] - exit_px)) * pos["qty"]
                trades.append(
                    {
                        "date": d_str,
                        "ticker": ticker,
                        "strategy": "snr_regime",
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
                        "initial_stop": round(pos["initial_stop"], 4),
                        "qty": pos["qty"],
                        "pnl": round(pnl, 2),
                        "r_multiple": round(pnl / max(c.base_risk, 1.0), 3),
                        "exit_reason": reason,
                    }
                )
                pos = None
            else:
                continue

        # 2. Check SNR cross above SNR_SMA when flat
        if any(np.isnan(v) for v in (snr[i], snr_sma[i], snr[i - 1], snr_sma[i - 1], mom[i])):
            continue

        crossed_up = (snr[i - 1] <= snr_sma[i - 1]) and (snr[i] > snr_sma[i]) and (snr[i] >= c.min_snr)
        if not crossed_up or i == len(data) - 1:
            continue

        entry_px = closes[i]
        max_qty = int((c.initial_capital * 0.95) // max(entry_px, 0.01))

        if mom[i] > 0.0 and entry_px >= trend_ema[i]:
            stop_px = entry_px - c.stop_atr_mult * atr_val
            rps = max(entry_px - stop_px, 0.05)
            qty = min(max_qty, max(1, int(c.base_risk // rps)))
            pos = {
                "dir": 1,
                "setup": "SNR_REGIME_BREAKOUT_LONG",
                "entry": entry_px,
                "stop": stop_px,
                "initial_stop": stop_px,
                "qty": qty,
                "entry_bar": i,
                "entry_time": t_str,
            }
        elif c.allow_short and mom[i] < 0.0 and entry_px <= trend_ema[i]:
            stop_px = entry_px + c.stop_atr_mult * atr_val
            rps = max(stop_px - entry_px, 0.05)
            qty = min(max_qty, max(1, int(c.base_risk // rps)))
            pos = {
                "dir": -1,
                "setup": "SNR_REGIME_BREAKDOWN_SHORT",
                "entry": entry_px,
                "stop": stop_px,
                "initial_stop": stop_px,
                "qty": qty,
                "entry_bar": i,
                "entry_time": t_str,
            }

    metrics = compute_backtest_metrics(trades, data, c.initial_capital)
    return {"trades": trades, "metrics": metrics, "df": data}


class SNRRegimeFilterStrategy(SignalTheoryLumibotBase):
    """Lumibot Strategy wrapper for Signal-to-Noise Ratio (SNR) Regime Filter."""

    parameters = {
        **SignalTheoryLumibotBase.parameters,
        "TradingStyle": "swing_trading",
        "Timeframe": "4H",
        "LookbackBars": 160,
        "Lookback": 20,
        "SMAPeriod": 14,
        "MinSNR": 16.0,
        "AllowShort": False,
        "StopATRMult": 2.4,
    }

    def _cfg(self) -> SNRRegimeConfig:
        return SNRRegimeConfig(
            lookback=int(self.parameters.get("Lookback", 20)),
            sma_period=int(self.parameters.get("SMAPeriod", 14)),
            min_snr=float(self.parameters.get("MinSNR", 16.0)),
            allow_short=bool(self.parameters.get("AllowShort", False)),
            stop_atr_mult=float(self.parameters.get("StopATRMult", 2.4)),
        )

    def enrich_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return compute_snr_regime_signals(df, self._cfg())

    def check_entry(self, df: pd.DataFrame, i: int) -> Optional[Dict[str, Any]]:
        c = self._cfg()
        if i < c.lookback + c.sma_period + 1:
            return None
        s0, sm0 = float(df["snr"].iloc[i]), float(df["snr_sma"].iloc[i])
        s1, sm1 = float(df["snr"].iloc[i - 1]), float(df["snr_sma"].iloc[i - 1])
        mom = float(df["snr_momentum"].iloc[i])
        if any(np.isnan(v) for v in (s0, sm0, s1, sm1, mom)):
            return None

        if s1 <= sm1 and s0 > sm0 and s0 >= c.min_snr:
            close_px = float(df["close"].iloc[i])
            atr_val = max(float(df["atr"].iloc[i]), close_px * 0.004, 0.05)
            ema_px = float(df["snr_trend_ema"].iloc[i])
            if mom > 0.0 and close_px >= ema_px:
                return {
                    "side": "buy",
                    "stop_loss": close_px - c.stop_atr_mult * atr_val,
                    "take_profit": None,
                    "tag": "SNR_REGIME_LONG",
                }
            if c.allow_short and mom < 0.0 and close_px <= ema_px:
                return {
                    "side": "sell",
                    "stop_loss": close_px + c.stop_atr_mult * atr_val,
                    "take_profit": None,
                    "tag": "SNR_REGIME_SHORT",
                }
        return None

    def check_signal_exit(self, df: pd.DataFrame, i: int, pos_side: str, bars_held: int) -> Optional[str]:
        s0 = float(df["snr"].iloc[i])
        sm0 = float(df["snr_sma"].iloc[i])
        if not np.isnan(s0) and not np.isnan(sm0) and s0 < sm0:
            return "SNR_BELOW_SMA"
        return None
