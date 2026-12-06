"""
Strategy 7: Causal Rolling Macro Lead-Lag Cross-Correlation (NASDAQ + VXN/VIX)
==============================================================================
Timeframes : 1m–5m Scalping & 1h–4h Swing Trading
Core Mathematical Formulation:
  - Step A (Stationary Preprocessing):
      Log returns r_t = ln(P_t / P_{t-1}) with intraday overnight-gap masking,
      standardized via causal rolling Z-score over window W:
          z_t = (r_t - mu_{t,W}) / sigma_{t,W}
  - Step B (Composite Risk-On Macro Signal):
      M_t = w_1 * z_{N,t} - w_2 * z_{V,t}   (w_1 + w_2 = 1, e.g. 0.7 / 0.3)
      Smoothed impulse: M_tilde_t = EMA_3(M_t)
  - Step C (Causal Rolling Cross-Correlation & Fisher Z):
      Pearson correlation rho_t(tau) between lagged macro M_{t-W+1-tau : t-tau}
      and stock z_{S, t-W+1 : t} over tau in {0, 1, ..., max_lag}:
        * Optimal Lag      : tau_t^* = argmax_{tau >= 0} rho_t(tau)
        * Coupling Strength: rho_t^* = rho_t(tau_t^*)
        * Fisher Z Stat    : z_r * sqrt(W - 3), where z_r = 0.5 * ln((1+rho)/(1-rho))

Algorithmic Decision Logic (Strictly Causal — Signal at t, Execution at t+1):
  1. Coupling Gate       : rho_t^* >= corr_entry (plus optional Fisher-Z > 2.58).
  2. Lag Stability Filter: tau_t^* >= 1 and consistent across last `lag_stability_bars` (3 bars).
  3. Signal Trigger      : Long if M_tilde_t > +delta; Short if M_tilde_t < -delta.
  4. Exit Conditions     :
       - Time-Decay Exit : Hold for `tau_entry^*` bars (predicted propagation window).
       - Decoupling Exit : rho_t^* < corr_exit (0.30).
       - Volatility Stop : Hard stop-loss at 1.5 * ATR_14.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from strategies.signal_therory.base import SignalTheoryLumibotBase, compute_backtest_metrics
from strategies.signal_therory.filters import causal_macro_xcorr, compute_causal_atr


# ==============================================================================
# 1. EXACT REFERENCE VECTOR/STATE-MACHINE BACKTEST (`run_xcorr_backtest`)
# ==============================================================================

def run_xcorr_backtest(
    df: pd.DataFrame,
    window: int = 50,
    max_lag: int = 4,
    w_nasdaq: float = 0.7,
    w_vix: float = 0.3,
    corr_entry: float = 0.60,
    corr_exit: float = 0.30,
    impulse_thresh: float = 1.0,
    fee_bps: float = 2.0,
    lag_stability_bars: int = 1,
    use_fisher_z: bool = False,
    fisher_z_thresh: float = 2.58,
    mask_overnight_gaps: bool = False,
) -> pd.DataFrame:
    """
    Causal Python implementation of the Cross-Correlation Lead-Lag strategy.
    `df` must contain columns: ['nasdaq', 'vix', 'stock'] indexed by timestamp.
    Evaluates strictly past data at index `t` and shifts execution to `t + 1`.
    """
    data = df.copy()
    xc = causal_macro_xcorr(
        stock_close=data["stock"].astype(float),
        nasdaq_close=data["nasdaq"].astype(float),
        vix_close=data["vix"].astype(float),
        window=window,
        max_lag=max_lag,
        w_nasdaq=w_nasdaq,
        w_vix=w_vix,
        ema_span=3,
        lag_stability_bars=lag_stability_bars,
        lag_stability_tol=1,
        mask_overnight_gaps=mask_overnight_gaps,
    )

    n = len(data)
    best_corr = xc["best_corr"].to_numpy(dtype=float)
    best_lag = xc["best_lag"].to_numpy(dtype=int)
    ema_vals = xc["macro_impulse_raw"].to_numpy(dtype=float)
    f_stat = xc["fisher_stat"].to_numpy(dtype=float)
    lag_ok = xc["lag_stable"].to_numpy(dtype=bool)
    r_s = np.log(data["stock"].astype(float) / data["stock"].astype(float).shift(1))

    position = np.zeros(n, dtype=float)
    start_idx = window + max_lag
    bars_held = 0
    target_hold = 0
    curr_pos = 0

    for t in range(start_idx, n):
        max_c = best_corr[t]
        opt_tau = int(best_lag[t])
        if np.isnan(max_c):
            position[t] = curr_pos
            continue

        if curr_pos != 0:
            bars_held += 1
            if bars_held >= target_hold or max_c < corr_exit:
                curr_pos = 0
                bars_held = 0
                target_hold = 0

        if curr_pos == 0:
            fisher_pass = (not use_fisher_z) or (not np.isnan(f_stat[t]) and f_stat[t] > fisher_z_thresh)
            stab_pass = lag_ok[t] if lag_stability_bars > 1 else (opt_tau >= 1)
            if max_c >= corr_entry and opt_tau >= 1 and stab_pass and fisher_pass:
                if ema_vals[t] > impulse_thresh:
                    curr_pos = 1
                    target_hold = opt_tau
                    bars_held = 0
                elif ema_vals[t] < -impulse_thresh:
                    curr_pos = -1
                    target_hold = opt_tau
                    bars_held = 0

        position[t] = curr_pos

    data["best_corr"] = best_corr
    data["best_lag"] = best_lag
    data["macro_signal"] = xc["macro_signal"]
    data["macro_impulse"] = xc["macro_impulse"]
    data["fisher_stat"] = xc["fisher_stat"]
    data["position"] = pd.Series(position, index=data.index).shift(1).fillna(0.0)

    trades_turn = data["position"].diff().abs().fillna(0.0)
    data["strat_ret"] = data["position"] * r_s.fillna(0.0) - trades_turn * (fee_bps / 10000.0)
    data["cum_ret"] = np.exp(data["strat_ret"].cumsum()) - 1.0
    return data


# ==============================================================================
# 2. FULL INSTITUTIONAL SIMULATOR & LUMIBOT STRATEGY ADAPTER
# ==============================================================================

@dataclass
class MacroXCorrConfig:
    window: int = 50                      # 40-60 for 1-5m scalping; 30-50 for 1h-4h swing
    max_lag: int = 4                      # 3-5 for 1-5m scalping; 2-3 for 1h-4h swing
    w_nasdaq: float = 0.70
    w_vix: float = 0.30
    ema_span: int = 3
    corr_entry: float = 0.55              # 0.55-0.65 scalping; 0.60-0.70 swing
    corr_exit: float = 0.30
    impulse_thresh: float = 1.0           # +-1.0 sigma macro impulse trigger
    lag_stability_bars: int = 3           # Require tau^* >= 1 stable over 3 bars
    lag_stability_tol: int = 1            # Adjacent-bar lag consistency tolerance
    use_fisher_z: bool = True             # Require z_r * sqrt(W - 3) > 2.58 (99% conf)
    fisher_z_thresh: float = 2.58
    stop_atr_mult: float = 1.5            # Hard volatility stop at 1.5 * ATR_14
    fee_bps: float = 2.0                  # One-way fee/slippage in bps
    mask_overnight_gaps: bool = True
    base_risk: float = 500.0
    initial_capital: float = 100_000.0

    @classmethod
    def for_timeframe(cls, timeframe: str) -> "MacroXCorrConfig":
        tf = timeframe.lower().strip()
        if tf in ("1h", "4h", "60m", "240m"):
            return cls(
                window=40,
                max_lag=3,
                corr_entry=0.60,
                corr_exit=0.30,
                impulse_thresh=1.0,
                lag_stability_bars=3,
                lag_stability_tol=1,
                use_fisher_z=True,
                stop_atr_mult=1.5,
                base_risk=1_000.0,
            )
        return cls(
            window=50,
            max_lag=4,
            corr_entry=0.55,
            corr_exit=0.30,
            impulse_thresh=1.0,
            lag_stability_bars=3,
            lag_stability_tol=1,
            use_fisher_z=True,
            stop_atr_mult=1.5,
            base_risk=250.0,
        )


def _resolve_macro_inputs(
    df: pd.DataFrame,
    timeframe: str,
    nasdaq_s: Optional[pd.Series] = None,
    vix_s: Optional[pd.Series] = None,
) -> tuple[pd.Series, pd.Series]:
    """Resolves NASDAQ and VXN/VIX series from columns, explicit args, or cached loader."""
    if nasdaq_s is not None and vix_s is not None and not nasdaq_s.empty and not vix_s.empty:
        return nasdaq_s, vix_s

    cols = {str(c).lower(): c for c in df.columns}
    if "nasdaq" in cols and "vix" in cols:
        return df[cols["nasdaq"]].astype(float), df[cols["vix"]].astype(float)

    try:
        from strategies.signal_therory.data_loader import load_macro_reference_series

        n_ref, v_ref = load_macro_reference_series(timeframe)
        if not n_ref.empty and not v_ref.empty:
            # Verify timestamp overlap with df
            n_al = n_ref.reindex(df.index, method="ffill")
            v_al = v_ref.reindex(df.index, method="ffill")
            if n_al.notna().sum() >= max(20, len(df) // 4) and v_al.notna().sum() >= max(20, len(df) // 4):
                return n_ref, v_ref
    except Exception:
        pass

    # Offline / synthetic fallback (e.g., unit tests or isolated demo frame):
    # construct causal market-proxy factor from rolling smoothed index & realized volatility
    c = df["close"].astype(float)
    synth_nasdaq = c.shift(1).bfill()
    realized_vol = c.pct_change().rolling(10, min_periods=2).std().bfill().fillna(0.01) * 1000.0 + 15.0
    return synth_nasdaq, realized_vol


def compute_macro_xcorr_signals(
    df: pd.DataFrame,
    cfg: Optional[MacroXCorrConfig] = None,
    timeframe: str = "5m",
    nasdaq_s: Optional[pd.Series] = None,
    vix_s: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Enriches OHLCV `df` with strictly causal Macro Cross-Correlation features."""
    c = cfg or MacroXCorrConfig.for_timeframe(timeframe)
    out = df.copy()
    out.columns = [str(col).lower() for col in out.columns]
    out["atr"] = compute_causal_atr(out, 14)

    eff_win = min(c.window, max(12, len(out) // 3))
    n_ser, v_ser = _resolve_macro_inputs(out, timeframe, nasdaq_s, vix_s)

    xc = causal_macro_xcorr(
        stock_close=out["close"].astype(float),
        nasdaq_close=n_ser,
        vix_close=v_ser,
        window=eff_win,
        max_lag=c.max_lag,
        w_nasdaq=c.w_nasdaq,
        w_vix=c.w_vix,
        ema_span=c.ema_span,
        lag_stability_bars=c.lag_stability_bars,
        lag_stability_tol=c.lag_stability_tol,
        mask_overnight_gaps=c.mask_overnight_gaps,
    )
    for col in xc.columns:
        out[col] = xc[col]
    return out


def simulate_macro_xcorr(
    df: pd.DataFrame,
    ticker: str = "TICKER",
    timeframe: str = "5m",
    cfg: Optional[MacroXCorrConfig] = None,
    nasdaq_s: Optional[pd.Series] = None,
    vix_s: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """
    Causal bar-by-bar simulation of Strategy 7 (Macro Lead-Lag Cross-Correlation).
    Evaluates signal at bar `t` close and executes entry at bar `t + 1` open
    (strictly eliminating look-ahead bias), enforcing:
      - Coupling Gate + Fisher-Z 99% confidence
      - 3-Bar Lag Stability Filter (tau_t^* >= 1)
      - Time-Decay Exit (tau_t^* bars), Decoupling Exit (< 0.30), and 1.5x ATR Stop
    """
    c = cfg or MacroXCorrConfig.for_timeframe(timeframe)
    if df is None or len(df) < c.window + c.max_lag + 6:
        return {"trades": [], "metrics": compute_backtest_metrics([], df, c.initial_capital), "df": df}

    data = compute_macro_xcorr_signals(df, c, timeframe=timeframe, nasdaq_s=nasdaq_s, vix_s=vix_s)
    opens = data["open"].to_numpy(dtype=float)
    highs = data["high"].to_numpy(dtype=float)
    lows = data["low"].to_numpy(dtype=float)
    closes = data["close"].to_numpy(dtype=float)
    atrs = data["atr"].to_numpy(dtype=float)

    best_corr = data["best_corr"].to_numpy(dtype=float)
    best_lag = data["best_lag"].to_numpy(dtype=int)
    impulse = data["macro_impulse"].to_numpy(dtype=float)
    f_stat = data["fisher_stat"].to_numpy(dtype=float)
    lag_stable = data["lag_stable"].to_numpy(dtype=bool)
    idx_ts = data.index

    is_intraday = timeframe.lower() in ("1m", "2m", "3m", "5m", "15m")
    fee_rate = float(c.fee_bps) / 10000.0

    pos: Optional[Dict[str, Any]] = None
    pending_entry: Optional[Dict[str, Any]] = None
    trades: List[Dict[str, Any]] = []

    start_i = c.window + c.max_lag
    for i in range(start_i, len(data)):
        ts = idx_ts[i]
        d_str = str(ts.date()) if hasattr(ts, "date") else str(ts)[:10]
        t_str = ts.strftime("%H:%M") if (is_intraday and hasattr(ts, "strftime")) else str(ts)[:16]
        is_eod = is_intraday and ((ts.hour == 15 and ts.minute >= 55) or ts.hour >= 16)

        # 0. Fill pending signal from bar `i - 1` at bar `i` OPEN (zero look-ahead!)
        if pending_entry is not None and pos is None and not is_eod:
            fill_px = opens[i]
            atr_prev = pending_entry["atr"]
            d_dir = pending_entry["dir"]
            stop_px = (fill_px - c.stop_atr_mult * atr_prev) if d_dir == 1 else (fill_px + c.stop_atr_mult * atr_prev)
            rps = max(abs(fill_px - stop_px), fill_px * 0.002, 0.02)
            max_qty = int((c.initial_capital * 0.95) // max(fill_px, 0.01))
            qty = min(max_qty, max(1, int(c.base_risk // rps)))

            pos = {
                "dir": d_dir,
                "setup": pending_entry["setup"],
                "entry": fill_px,
                "stop": stop_px,
                "qty": qty,
                "target_hold": pending_entry["target_hold"],
                "entry_bar": i,
                "entry_time": t_str,
            }
        pending_entry = None

        # 1. Manage active position on bar `i`
        if pos is not None:
            bars_held = i - pos["entry_bar"] + 1
            exit_px: Optional[float] = None
            reason = ""
            corr_now = best_corr[i]

            if pos["dir"] == 1 and lows[i] <= pos["stop"]:
                exit_px = min(opens[i], pos["stop"])
                reason = "ATR_VOL_STOP"
            elif pos["dir"] == -1 and highs[i] >= pos["stop"]:
                exit_px = max(opens[i], pos["stop"])
                reason = "ATR_VOL_STOP"
            elif not np.isnan(corr_now) and corr_now < c.corr_exit:
                exit_px = closes[i]
                reason = "DECOUPLING_EXIT"
            elif bars_held >= pos["target_hold"]:
                exit_px = closes[i]
                reason = f"TIME_DECAY_TAU_{pos['target_hold']}"
            elif is_eod or i == len(data) - 1:
                exit_px = closes[i]
                reason = "EOD_FLATTEN" if is_eod else "END_OF_SERIES"

            if exit_px is not None:
                gross_pnl = ((exit_px - pos["entry"]) if pos["dir"] == 1 else (pos["entry"] - exit_px)) * pos["qty"]
                fees = (pos["entry"] + exit_px) * pos["qty"] * fee_rate
                net_pnl = gross_pnl - fees
                trades.append(
                    {
                        "date": d_str,
                        "ticker": ticker,
                        "strategy": "macro_xcorr",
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
                        "pnl": round(net_pnl, 2),
                        "r_multiple": round(net_pnl / max(c.base_risk, 1.0), 3),
                        "exit_reason": reason,
                    }
                )
                pos = None
            continue

        # 2. Evaluate causal Lead-Lag Entry at bar `i` close -> queue for `i + 1` open
        if is_eod or i >= len(data) - 1:
            continue
        if is_intraday and (ts.hour < 10 or (ts.hour == 15 and ts.minute > 35)):
            # Session-boundary guard: skip early opening gap warmup & late close
            continue

        rho_star = best_corr[i]
        tau_star = int(best_lag[i])
        imp_val = impulse[i]
        if np.isnan(rho_star) or np.isnan(imp_val):
            continue

        # Gate 1: Coupling Gate — Fisher-Z 99% confidence (`z_r * sqrt(W-3) > 2.58` rather than fixed 0.60)
        # when `use_fisher_z=True`, or fixed `rho_star >= corr_entry` when `use_fisher_z=False`.
        if c.use_fisher_z:
            coupled_ok = (not np.isnan(f_stat[i])) and (f_stat[i] > c.fisher_z_thresh) and (rho_star > c.corr_exit)
        else:
            coupled_ok = rho_star >= c.corr_entry
        if not coupled_ok:
            continue

        # Gate 2: Lag Stability Filter (tau_t^* >= 1 and consistent over last 3 bars)
        if tau_star < 1 or not lag_stable[i]:
            continue

        # Gate 3: Smoothed Macro Impulse Trigger
        atr_now = max(atrs[i], closes[i] * 0.003, 0.02)
        if imp_val > c.impulse_thresh:
            pending_entry = {
                "dir": 1,
                "setup": f"XCORR_LAG{tau_star}_LONG",
                "target_hold": tau_star,
                "atr": atr_now,
            }
        elif imp_val < -c.impulse_thresh:
            pending_entry = {
                "dir": -1,
                "setup": f"XCORR_LAG{tau_star}_SHORT",
                "target_hold": tau_star,
                "atr": atr_now,
            }

    metrics = compute_backtest_metrics(trades, data, c.initial_capital)
    return {"trades": trades, "metrics": metrics, "df": data}


class MacroXCorrLeadLagStrategy(SignalTheoryLumibotBase):
    """Lumibot Strategy wrapper for Causal Macro Lead-Lag Cross-Correlation."""

    parameters = {
        **SignalTheoryLumibotBase.parameters,
        "TradingStyle": "day_trading",
        "Timeframe": "5M",
        "LookbackBars": 180,
        "Window": 50,
        "MaxLag": 4,
        "WNasdaq": 0.70,
        "WVix": 0.30,
        "CorrEntry": 0.55,
        "CorrExit": 0.30,
        "ImpulseThresh": 1.0,
        "LagStabilityBars": 3,
        "UseFisherZ": True,
        "StopATRMult": 1.5,
    }

    def _cfg(self) -> MacroXCorrConfig:
        tf = str(self.parameters.get("Timeframe", "5M"))
        base = MacroXCorrConfig.for_timeframe(tf)
        return MacroXCorrConfig(
            window=int(self.parameters.get("Window", base.window)),
            max_lag=int(self.parameters.get("MaxLag", base.max_lag)),
            w_nasdaq=float(self.parameters.get("WNasdaq", 0.70)),
            w_vix=float(self.parameters.get("WVix", 0.30)),
            corr_entry=float(self.parameters.get("CorrEntry", base.corr_entry)),
            corr_exit=float(self.parameters.get("CorrExit", 0.30)),
            impulse_thresh=float(self.parameters.get("ImpulseThresh", 1.0)),
            lag_stability_bars=int(self.parameters.get("LagStabilityBars", 3)),
            use_fisher_z=bool(self.parameters.get("UseFisherZ", True)),
            stop_atr_mult=float(self.parameters.get("StopATRMult", 1.5)),
        )

    def enrich_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        tf = str(self.parameters.get("Timeframe", "5M")).lower()
        return compute_macro_xcorr_signals(df, self._cfg(), timeframe=tf)

    def check_entry(self, df: pd.DataFrame, i: int) -> Optional[Dict[str, Any]]:
        c = self._cfg()
        if i < c.window + c.max_lag:
            return None
        rho_star = float(df["best_corr"].iloc[i])
        tau_star = int(df["best_lag"].iloc[i])
        imp_val = float(df["macro_impulse"].iloc[i])
        f_stat = float(df["fisher_stat"].iloc[i])
        stable = bool(df["lag_stable"].iloc[i])
        if np.isnan(rho_star) or np.isnan(imp_val):
            return None

        if c.use_fisher_z:
            coupled_ok = (not np.isnan(f_stat)) and (f_stat > c.fisher_z_thresh) and (rho_star > c.corr_exit)
        else:
            coupled_ok = rho_star >= c.corr_entry
        if not coupled_ok or tau_star < 1 or not stable:
            return None

        close_px = float(df["close"].iloc[i])
        atr_val = max(float(df["atr"].iloc[i]), close_px * 0.003, 0.02)
        self._xcorr_target_hold = tau_star

        if imp_val > c.impulse_thresh:
            return {
                "side": "buy",
                "stop_loss": close_px - c.stop_atr_mult * atr_val,
                "take_profit": None,
                "tag": f"XCORR_LAG{tau_star}_LONG",
            }
        if imp_val < -c.impulse_thresh:
            return {
                "side": "sell",
                "stop_loss": close_px + c.stop_atr_mult * atr_val,
                "take_profit": None,
                "tag": f"XCORR_LAG{tau_star}_SHORT",
            }
        return None

    def check_signal_exit(self, df: pd.DataFrame, i: int, pos_side: str, bars_held: int) -> Optional[str]:
        c = self._cfg()
        rho_star = float(df["best_corr"].iloc[i])
        if not np.isnan(rho_star) and rho_star < c.corr_exit:
            return "DECOUPLING_EXIT"
        if bars_held >= getattr(self, "_xcorr_target_hold", 2):
            return "TIME_DECAY_EXIT"
        return None


class MacroXCorrSwingStrategy(MacroXCorrLeadLagStrategy):
    """1H Swing preset for Gotti Backtest Runner UI."""

    parameters = {
        **MacroXCorrLeadLagStrategy.parameters,
        "TradingStyle": "swing_trading",
        "Timeframe": "1H",
        "Window": 40,
        "MaxLag": 3,
        "CorrEntry": 0.60,
    }
