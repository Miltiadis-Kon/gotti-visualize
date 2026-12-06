"""
Strategy 6: Savitzky-Golay / Hodrick-Prescott Causal Trend Extraction
=====================================================================
Timeframe : Weekly / Daily Candles (Long-Term Secular Trend Following)
Core Theory:
  - Standard 200-day SMAs introduce severe phase lag.
  - **Savitzky-Golay Filter**: Fits a low-degree polynomial over causal rolling
    windows via least squares (`pos = window - 1`) to smooth noise while preserving
    peak geometry and yielding an exact analytical 1st derivative (`savgol_slope`).
  - **Hodrick-Prescott (HP) Filter**: Separates a causal rolling window into a smooth
    secular trend (`hp_trend`) and cyclical component (`hp_cycle`) via penalty `lambda`.
Execution:
  - Computed strictly causally (one-sided rolling window up to the current bar) on
    weekly (or daily) closes.
  - Stay invested LONG while the first derivative (`trend_slope`) of the extracted
    secular trend remains positive; rotate to cash immediately when `trend_slope <= 0`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from strategies.signal_therory.base import SignalTheoryLumibotBase, compute_backtest_metrics
from strategies.signal_therory.filters import causal_savgol_hp, compute_causal_atr


@dataclass
class SavGolHPConfig:
    window: int = 21                      # 21 weekly bars (~5 months) or ~63 daily bars
    method: str = "savgol"                # "savgol", "hp", or "consensus"
    polyorder: int = 2                    # Quadratic least-squares polynomial
    hp_lambda: float = 1600.0             # Secular smoothing penalty lambda
    catastrophic_atr_mult: float = 5.0    # Emergency tail-risk stop
    allocation_pct: float = 0.25          # 25% portfolio allocation per equity
    initial_capital: float = 100_000.0


def compute_savgol_hp_signals(
    df: pd.DataFrame, cfg: Optional[SavGolHPConfig] = None
) -> pd.DataFrame:
    """Computes strictly causal Savitzky-Golay & Hodrick-Prescott trend + 1st derivative."""
    c = cfg or SavGolHPConfig()
    out = df.copy()
    out.columns = [str(col).lower() for col in out.columns]
    out["atr"] = compute_causal_atr(out, 14)

    eff_win = min(c.window, max(9, len(out) // 3)) if len(out) >= 27 else max(7, min(c.window, len(out) - 1))
    sh_df = causal_savgol_hp(
        out["close"].astype(float),
        window=eff_win,
        method=c.method,
        polyorder=c.polyorder,
        hp_lambda=c.hp_lambda,
    )
    for col in sh_df.columns:
        out[col] = sh_df[col]
    return out


def simulate_savgol_hp(
    df: pd.DataFrame,
    ticker: str = "TICKER",
    timeframe: str = "1w",
    cfg: Optional[SavGolHPConfig] = None,
) -> Dict[str, Any]:
    """Causal bar-by-bar simulation of Strategy 6 (Savitzky-Golay / HP Secular Trend)."""
    c = cfg or SavGolHPConfig()
    if df is None or len(df) < 15:
        return {"trades": [], "metrics": compute_backtest_metrics([], df, c.initial_capital), "df": df}

    data = compute_savgol_hp_signals(df, c)
    closes = data["close"].to_numpy(dtype=float)
    opens = data["open"].to_numpy(dtype=float)
    lows = data["low"].to_numpy(dtype=float)
    atrs = data["atr"].to_numpy(dtype=float)
    t_slope = data["trend_slope"].to_numpy(dtype=float)
    idx_ts = data.index

    pos: Optional[Dict[str, Any]] = None
    trades: List[Dict[str, Any]] = []
    setup_lbl = f"{c.method.upper()}_SECULAR_TREND_LONG"

    for i in range(1, len(data)):
        ts = idx_ts[i]
        d_str = str(ts.date()) if hasattr(ts, "date") else str(ts)[:10]

        if pos is not None:
            bars_held = i - pos["entry_bar"]
            exit_px: Optional[float] = None
            reason = ""

            if lows[i] <= pos["stop"]:
                exit_px = min(opens[i], pos["stop"])
                reason = "TAIL_RISK_STOP"
            elif not np.isnan(t_slope[i]) and t_slope[i] <= 0.0:
                exit_px = closes[i]
                reason = "TREND_SLOPE_NEGATIVE"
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
                        "strategy": "savgol_hp_trend",
                        "setup": setup_lbl,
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

        # Flat -> Enter LONG while causal extracted trend derivative > 0
        if np.isnan(t_slope[i]) or i == len(data) - 1:
            continue

        if t_slope[i] > 0.0:
            entry_px = closes[i]
            atr_val = max(atrs[i], entry_px * 0.02, 0.10)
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


class SavGolHPTrendStrategy(SignalTheoryLumibotBase):
    """Lumibot Strategy wrapper for Causal Savitzky-Golay / Hodrick-Prescott Trend Extraction."""

    parameters = {
        **SignalTheoryLumibotBase.parameters,
        "TradingStyle": "trend_following",
        "Timeframe": "1W",
        "LookbackBars": 120,
        "RiskPct": 0.03,
        "Window": 21,
        "Method": "savgol",          # "savgol", "hp", or "consensus"
        "PolyOrder": 2,
        "HPLambda": 1600.0,
        "CatastrophicATRMult": 5.0,
    }

    def _cfg(self) -> SavGolHPConfig:
        return SavGolHPConfig(
            window=int(self.parameters.get("Window", 21)),
            method=str(self.parameters.get("Method", "savgol")),
            polyorder=int(self.parameters.get("PolyOrder", 2)),
            hp_lambda=float(self.parameters.get("HPLambda", 1600.0)),
            catastrophic_atr_mult=float(self.parameters.get("CatastrophicATRMult", 5.0)),
        )

    def enrich_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return compute_savgol_hp_signals(df, self._cfg())

    def check_entry(self, df: pd.DataFrame, i: int) -> Optional[Dict[str, Any]]:
        if i < 5:
            return None
        slp = float(df["trend_slope"].iloc[i])
        if np.isnan(slp):
            return None
        if slp > 0.0:
            c = self._cfg()
            close_px = float(df["close"].iloc[i])
            atr_val = max(float(df["atr"].iloc[i]), close_px * 0.02, 0.10)
            return {
                "side": "buy",
                "stop_loss": max(0.01, close_px - c.catastrophic_atr_mult * atr_val),
                "take_profit": None,
                "tag": f"{c.method.upper()}_TREND_LONG",
            }
        return None

    def check_signal_exit(self, df: pd.DataFrame, i: int, pos_side: str, bars_held: int) -> Optional[str]:
        slp = float(df["trend_slope"].iloc[i])
        if not np.isnan(slp) and slp <= 0.0:
            return "TREND_SLOPE_NEGATIVE"
        return None


class SavGolTrendStrategy(SavGolHPTrendStrategy):
    """Dedicated Savitzky-Golay preset for Gotti Backtest Runner UI."""

    parameters = {
        **SavGolHPTrendStrategy.parameters,
        "Method": "savgol",
    }


class HPTrendStrategy(SavGolHPTrendStrategy):
    """Dedicated Hodrick-Prescott preset for Gotti Backtest Runner UI."""

    parameters = {
        **SavGolHPTrendStrategy.parameters,
        "Method": "hp",
    }
