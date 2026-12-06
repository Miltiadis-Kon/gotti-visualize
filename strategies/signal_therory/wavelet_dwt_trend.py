"""
Strategy 5: Wavelet Multi-Resolution Denoising (DWT)
====================================================
Timeframe : Daily / Weekly Candles (Long-Term Position Holding)
Core Theory:
  - Decomposes non-stationary equity price action inside a strictly causal rolling
    window using orthogonal Daubechies/Symlet wavelets (`db4`, `sym4`, `haar`).
  - Soft-thresholds high-frequency detail bands (`d_1 ... d_J`) via Donoho-Johnstone
    universal MAD shrinkage to strip out short-term earnings reactions and macro chop,
    while preserving the low-frequency approximation (`a_J`) intact.
Execution:
  - Reconstructs the denoised curve causally at the right edge (`dwt_denoised`).
  - Enters LONG when the denoised curve establishes a positive slope above its slow
    baseline, and holds through raw price pullbacks as long as the low-frequency
    approximation/denoised trend does not roll over.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from strategies.signal_therory.base import SignalTheoryLumibotBase, compute_backtest_metrics
from strategies.signal_therory.filters import causal_wavelet_dwt, compute_causal_atr


@dataclass
class WaveletDWTConfig:
    window: int = 64                      # Power-of-2 causal DWT window (64 days or 32/64 weeks)
    wavelet: str = "db4"                  # Orthogonal Daubechies-4 filter bank
    levels: int = 3                       # 3-level dyadic decomposition
    thresh_scale: float = 1.0             # Universal VisuShrink multiplier
    slow_baseline: int = 15               # Slow baseline on denoised signal
    catastrophic_atr_mult: float = 4.5    # Wide catastrophe stop (ignores normal pullbacks)
    allocation_pct: float = 0.25          # Long-term position allocation (25% of capital)
    initial_capital: float = 100_000.0


def compute_wavelet_dwt_signals(
    df: pd.DataFrame, cfg: Optional[WaveletDWTConfig] = None
) -> pd.DataFrame:
    """Computes strictly causal multi-resolution DWT denoised & approximation curves."""
    c = cfg or WaveletDWTConfig()
    out = df.copy()
    out.columns = [str(col).lower() for col in out.columns]
    out["atr"] = compute_causal_atr(out, 14)

    eff_win = c.window
    if len(out) < eff_win + 10 and len(out) >= 36:
        eff_win = 32
    elif len(out) < 36:
        eff_win = 16

    w_df = causal_wavelet_dwt(
        out["close"].astype(float),
        window=eff_win,
        wavelet=c.wavelet,
        levels=c.levels,
        thresh_scale=c.thresh_scale,
        slow_baseline=min(c.slow_baseline, max(4, len(out) // 6)),
    )
    for col in w_df.columns:
        out[col] = w_df[col]
    return out


def simulate_wavelet_dwt(
    df: pd.DataFrame,
    ticker: str = "TICKER",
    timeframe: str = "1d",
    cfg: Optional[WaveletDWTConfig] = None,
) -> Dict[str, Any]:
    """Causal bar-by-bar simulation of Strategy 5 (Wavelet Multi-Resolution Denoising)."""
    c = cfg or WaveletDWTConfig()
    if df is None or len(df) < 25:
        return {"trades": [], "metrics": compute_backtest_metrics([], df, c.initial_capital), "df": df}

    data = compute_wavelet_dwt_signals(df, c)
    closes = data["close"].to_numpy(dtype=float)
    opens = data["open"].to_numpy(dtype=float)
    lows = data["low"].to_numpy(dtype=float)
    atrs = data["atr"].to_numpy(dtype=float)
    den = data["dwt_denoised"].to_numpy(dtype=float)
    app = data["dwt_approx"].to_numpy(dtype=float)
    slow = data["dwt_slow_base"].to_numpy(dtype=float)
    d_slope = data["dwt_slope"].to_numpy(dtype=float)
    a_slope = data["dwt_approx_slope"].to_numpy(dtype=float)
    idx_ts = data.index

    pos: Optional[Dict[str, Any]] = None
    trades: List[Dict[str, Any]] = []

    for i in range(2, len(data)):
        ts = idx_ts[i]
        d_str = str(ts.date()) if hasattr(ts, "date") else str(ts)[:10]

        if pos is not None:
            bars_held = i - pos["entry_bar"]
            exit_px: Optional[float] = None
            reason = ""

            # Exit ONLY when low-frequency approximation AND denoised curve roll over below slow baseline
            approx_rolled_over = (
                not np.isnan(den[i])
                and not np.isnan(slow[i])
                and den[i] < slow[i]
                and d_slope[i] < 0.0
                and a_slope[i] < 0.0
            )

            if lows[i] <= pos["stop"]:
                exit_px = min(opens[i], pos["stop"])
                reason = "CATASTROPHIC_STOP"
            elif approx_rolled_over:
                exit_px = closes[i]
                reason = "DWT_APPROX_ROLLOVER"
            elif i == len(data) - 1:
                exit_px = closes[i]
                reason = "END_OF_SERIES"

            if exit_px is not None:
                pnl = (exit_px - pos["entry"]) * pos["qty"]
                risk_amt = max((pos["entry"] - pos["stop"]) * pos["qty"], 1.0)
                trades.append(
                    {
                        "date": d_str,
                        "ticker": ticker,
                        "strategy": "wavelet_dwt",
                        "setup": "DWT_MULTIRES_TREND_LONG",
                        "timeframe": timeframe,
                        "side": "LONG",
                        "entry_bar": pos["entry_bar"],
                        "exit_bar": i,
                        "bars_held": bars_held,
                        "entry_time": pos["entry_time"],
                        "exit_time": d_str,
                        "entry_price": round(pos["entry"], 4),
                        "exit_price": round(exit_px, 4),
                        "initial_stop": round(pos["stop"], 4),
                        "qty": pos["qty"],
                        "pnl": round(pnl, 2),
                        "r_multiple": round(pnl / risk_amt, 3),
                        "exit_reason": reason,
                    }
                )
                pos = None
            continue

        # Flat -> Check causal Wavelet trend establishment
        if any(np.isnan(v) for v in (den[i], slow[i], d_slope[i], a_slope[i])) or i == len(data) - 1:
            continue

        slope_positive = (d_slope[i] > 0.0) and (a_slope[i] >= 0.0) and (den[i] >= slow[i])
        if slope_positive:
            entry_px = closes[i]
            atr_val = max(atrs[i], entry_px * 0.015, 0.10)
            stop_px = max(0.01, entry_px - c.catastrophic_atr_mult * atr_val)
            alloc_dollars = c.initial_capital * c.allocation_pct
            qty = max(1, int(alloc_dollars // max(entry_px, 0.01)))

            pos = {
                "entry": entry_px,
                "stop": stop_px,
                "qty": qty,
                "entry_bar": i,
                "entry_time": d_str,
            }

    metrics = compute_backtest_metrics(trades, data, c.initial_capital)
    return {"trades": trades, "metrics": metrics, "df": data}


class WaveletDWTTrendStrategy(SignalTheoryLumibotBase):
    """Lumibot Strategy wrapper for Wavelet Multi-Resolution Denoising (DWT)."""

    parameters = {
        **SignalTheoryLumibotBase.parameters,
        "TradingStyle": "trend_following",
        "Timeframe": "1D",
        "LookbackBars": 180,
        "RiskPct": 0.03,
        "Window": 64,
        "Wavelet": "db4",
        "Levels": 3,
        "ThreshScale": 1.0,
        "SlowBaseline": 15,
        "CatastrophicATRMult": 4.5,
    }

    def _cfg(self) -> WaveletDWTConfig:
        return WaveletDWTConfig(
            window=int(self.parameters.get("Window", 64)),
            wavelet=str(self.parameters.get("Wavelet", "db4")),
            levels=int(self.parameters.get("Levels", 3)),
            thresh_scale=float(self.parameters.get("ThreshScale", 1.0)),
            slow_baseline=int(self.parameters.get("SlowBaseline", 15)),
            catastrophic_atr_mult=float(self.parameters.get("CatastrophicATRMult", 4.5)),
        )

    def enrich_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return compute_wavelet_dwt_signals(df, self._cfg())

    def check_entry(self, df: pd.DataFrame, i: int) -> Optional[Dict[str, Any]]:
        if i < 5:
            return None
        den = float(df["dwt_denoised"].iloc[i])
        slow = float(df["dwt_slow_base"].iloc[i])
        ds = float(df["dwt_slope"].iloc[i])
        aps = float(df["dwt_approx_slope"].iloc[i])
        if any(np.isnan(v) for v in (den, slow, ds, aps)):
            return None

        if ds > 0.0 and aps >= 0.0 and den >= slow:
            c = self._cfg()
            close_px = float(df["close"].iloc[i])
            atr_val = max(float(df["atr"].iloc[i]), close_px * 0.015, 0.10)
            return {
                "side": "buy",
                "stop_loss": max(0.01, close_px - c.catastrophic_atr_mult * atr_val),
                "take_profit": None,
                "tag": "WAVELET_DWT_LONG",
            }
        return None

    def check_signal_exit(self, df: pd.DataFrame, i: int, pos_side: str, bars_held: int) -> Optional[str]:
        den = float(df["dwt_denoised"].iloc[i])
        slow = float(df["dwt_slow_base"].iloc[i])
        ds = float(df["dwt_slope"].iloc[i])
        aps = float(df["dwt_approx_slope"].iloc[i])
        if not any(np.isnan(v) for v in (den, slow, ds, aps)):
            if den < slow and ds < 0.0 and aps < 0.0:
                return "DWT_APPROX_ROLLOVER"
        return None
