"""
Strategy 3: Detrended FFT Dominant Cycle Reconstruction
=======================================================
Timeframe : 1h – 4h Candles (Swing Trading, 1–2 Week Hold)
Core Theory:
  - Linearly detrends each causal rolling window to remove non-stationary drift.
  - Computes FFT, retains ONLY the `top_k` dominant cyclical frequencies, and
    reconstructs a clean synthetic cyclical wave via Inverse FFT (acting strictly
    on the rightmost causal endpoint).
Execution:
  - Enter LONG when the reconstructed IFFT wave turns upward from negative territory
    AND price sits above a baseline trend moving average (`SMA(baseline_sma)`).
  - Hold for half of the detected dominant cycle (clamped to ~3–10 trading days) OR
    exit early when the reconstructed cyclical wave peaks in positive territory
    (with protective ATR stop loss).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from strategies.signal_therory.base import SignalTheoryLumibotBase, compute_backtest_metrics
from strategies.signal_therory.filters import causal_detrended_fft_cycle, compute_causal_atr


@dataclass
class DetrendedFFTConfig:
    window: int = 112                     # ~16 trading days of 1h bars or ~56 days of 4h bars
    top_k: int = 3                        # Top 3 dominant harmonics
    min_period: int = 10                  # Strip intraday <10-bar whipsaws
    max_period: int = 84                  # Max cycle period inside window
    baseline_sma: int = 50                # Macro trend filter SMA
    stop_atr_mult: float = 2.2            # Swing ATR protective stop
    min_hold_bars: int = 6                # Min half-cycle hold bars
    max_hold_bars: int = 65               # ~10 trading days on 1h (~2 weeks)
    base_risk: float = 1_000.0            # 1% swing risk on $100k account
    initial_capital: float = 100_000.0


def compute_detrended_fft_signals(
    df: pd.DataFrame, cfg: Optional[DetrendedFFTConfig] = None
) -> pd.DataFrame:
    """Computes strictly causal detrended FFT dominant-cycle wave & baseline SMA."""
    c = cfg or DetrendedFFTConfig()
    out = df.copy()
    out.columns = [str(col).lower() for col in out.columns]
    out["atr"] = compute_causal_atr(out, 14)

    eff_win = min(c.window, max(32, len(out) // 2)) if len(out) >= 64 else c.window
    fft_df = causal_detrended_fft_cycle(
        out["close"].astype(float),
        window=eff_win,
        top_k=c.top_k,
        min_period=c.min_period,
        max_period=min(c.max_period, eff_win - 2),
        baseline_sma=c.baseline_sma,
    )
    for col in fft_df.columns:
        out[col] = fft_df[col]
    return out


def simulate_detrended_fft_cycle(
    df: pd.DataFrame,
    ticker: str = "TICKER",
    timeframe: str = "1h",
    cfg: Optional[DetrendedFFTConfig] = None,
) -> Dict[str, Any]:
    """Causal bar-by-bar simulation of Strategy 3 (Detrended FFT Dominant Cycle)."""
    c = cfg or DetrendedFFTConfig()
    if df is None or len(df) < 45:
        return {"trades": [], "metrics": compute_backtest_metrics([], df, c.initial_capital), "df": df}

    data = compute_detrended_fft_signals(df, c)
    closes = data["close"].to_numpy(dtype=float)
    opens = data["open"].to_numpy(dtype=float)
    lows = data["low"].to_numpy(dtype=float)
    atrs = data["atr"].to_numpy(dtype=float)
    wave = data["fft_cycle_wave"].to_numpy(dtype=float)
    half_cyc = data["fft_half_cycle"].to_numpy(dtype=float)
    sma = data["fft_trend_sma"].to_numpy(dtype=float)
    idx_ts = data.index

    # Adjust 3–10 trading day hold bounds to bar resolution
    bars_per_day = 2 if "4" in timeframe.lower() else 7
    min_hold = max(3, 3 * bars_per_day // 2)
    max_hold = max(min_hold + 4, 10 * bars_per_day)

    pos: Optional[Dict[str, Any]] = None
    trades: List[Dict[str, Any]] = []

    for i in range(2, len(data)):
        ts = idx_ts[i]
        d_str = str(ts.date()) if hasattr(ts, "date") else str(ts)[:10]
        t_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)

        if pos is not None:
            bars_held = i - pos["entry_bar"]
            exit_px: Optional[float] = None
            reason = ""

            wave_peaked = (
                not np.isnan(wave[i])
                and not np.isnan(wave[i - 1])
                and wave[i - 1] > 0.0
                and wave[i] < wave[i - 1]
                and bars_held >= 2
            )

            if lows[i] <= pos["stop"]:
                exit_px = min(opens[i], pos["stop"])
                reason = "STOP_LOSS"
            elif wave_peaked:
                exit_px = closes[i]
                reason = "IFFT_WAVE_PEAK"
            elif bars_held >= pos["target_hold"]:
                exit_px = closes[i]
                reason = "HALF_CYCLE_TARGET"
            elif i == len(data) - 1:
                exit_px = closes[i]
                reason = "END_OF_SERIES"

            if exit_px is not None:
                pnl = (exit_px - pos["entry"]) * pos["qty"]
                trades.append(
                    {
                        "date": d_str,
                        "ticker": ticker,
                        "strategy": "detrended_fft_cycle",
                        "setup": "FFT_CYCLE_TROUGH_LONG",
                        "timeframe": timeframe,
                        "side": "LONG",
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

        # Flat -> Evaluate causal entry
        if np.isnan(wave[i]) or np.isnan(wave[i - 1]) or np.isnan(wave[i - 2]) or np.isnan(sma[i]):
            continue

        # Reconstructed IFFT wave turns upward from negative territory + price > baseline SMA
        turned_up_from_neg = (wave[i - 1] < 0.0) and (wave[i - 1] <= wave[i - 2]) and (wave[i] > wave[i - 1])
        above_trend = closes[i] > sma[i]

        if turned_up_from_neg and above_trend:
            atr_val = max(atrs[i], closes[i] * 0.004, 0.05)
            entry_px = closes[i]
            stop_px = entry_px - c.stop_atr_mult * atr_val
            rps = max(entry_px - stop_px, 0.05)
            max_qty = int((c.initial_capital * 0.95) // max(entry_px, 0.01))
            qty = min(max_qty, max(1, int(c.base_risk // rps)))

            hc = int(half_cyc[i]) if not np.isnan(half_cyc[i]) else (min_hold + max_hold) // 2
            target_hold = int(np.clip(hc, min_hold, max_hold))

            pos = {
                "entry": entry_px,
                "stop": stop_px,
                "qty": qty,
                "target_hold": target_hold,
                "entry_bar": i,
                "entry_time": t_str,
            }

    metrics = compute_backtest_metrics(trades, data, c.initial_capital)
    return {"trades": trades, "metrics": metrics, "df": data}


class DetrendedFFTCycleStrategy(SignalTheoryLumibotBase):
    """Lumibot Strategy wrapper for Detrended FFT Dominant Cycle Reconstruction."""

    parameters = {
        **SignalTheoryLumibotBase.parameters,
        "TradingStyle": "swing_trading",
        "Timeframe": "1H",
        "LookbackBars": 220,
        "Window": 112,
        "TopK": 3,
        "BaselineSMA": 50,
        "StopATRMult": 2.2,
    }

    def _cfg(self) -> DetrendedFFTConfig:
        return DetrendedFFTConfig(
            window=int(self.parameters.get("Window", 112)),
            top_k=int(self.parameters.get("TopK", 3)),
            baseline_sma=int(self.parameters.get("BaselineSMA", 50)),
            stop_atr_mult=float(self.parameters.get("StopATRMult", 2.2)),
        )

    def enrich_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return compute_detrended_fft_signals(df, self._cfg())

    def check_entry(self, df: pd.DataFrame, i: int) -> Optional[Dict[str, Any]]:
        if i < 3:
            return None
        w0 = float(df["fft_cycle_wave"].iloc[i])
        w1 = float(df["fft_cycle_wave"].iloc[i - 1])
        w2 = float(df["fft_cycle_wave"].iloc[i - 2])
        sma = float(df["fft_trend_sma"].iloc[i])
        if any(np.isnan(v) for v in (w0, w1, w2, sma)):
            return None

        close_px = float(df["close"].iloc[i])
        if w1 < 0.0 and w1 <= w2 and w0 > w1 and close_px > sma:
            c = self._cfg()
            atr_val = max(float(df["atr"].iloc[i]), close_px * 0.004, 0.05)
            hc = df["fft_half_cycle"].iloc[i]
            self._target_hold = int(np.clip(hc if not np.isnan(hc) else 20, 6, 65))
            return {
                "side": "buy",
                "stop_loss": close_px - c.stop_atr_mult * atr_val,
                "take_profit": None,
                "tag": "FFT_DOM_CYCLE_LONG",
            }
        return None

    def check_signal_exit(self, df: pd.DataFrame, i: int, pos_side: str, bars_held: int) -> Optional[str]:
        w0 = float(df["fft_cycle_wave"].iloc[i])
        w1 = float(df["fft_cycle_wave"].iloc[i - 1])
        if not np.isnan(w0) and not np.isnan(w1) and w1 > 0.0 and w0 < w1 and bars_held >= 2:
            return "IFFT_WAVE_PEAK"
        if bars_held >= getattr(self, "_target_hold", 35):
            return "HALF_CYCLE_TARGET"
        return None
