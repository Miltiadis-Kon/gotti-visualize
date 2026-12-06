"""
Shared Base Engine, Metrics & Lumibot Adapter for Signal Theory Strategies
==========================================================================
Provides:
  1. `compute_backtest_metrics`: Standardized trade & equity analytics compatible with
     both `kurisko_terminal_server.py` and `app_backtest.py`.
  2. `SignalTheoryLumibotBase`: Plug-and-play `StrategyBaseplate` subclass so every
     Signal Theory strategy runs natively in Lumibot (`PandasDataBacktesting`,
     `YahooDataBacktesting`, `AlpacaDataBacktesting`, and `app_backtest.py`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from lumibot.entities import Asset

from strategies.strat_baseplate import StrategyBaseplate
from strategies.signal_therory.filters import compute_causal_atr


def compute_backtest_metrics(
    trades: List[Dict[str, Any]],
    df: Optional[pd.DataFrame] = None,
    initial_capital: float = 100_000.0,
) -> Dict[str, Any]:
    """Computes comprehensive strategy performance metrics from executed trade dicts."""
    n = len(trades)
    bh_ret = 0.0
    if df is not None and len(df) >= 2:
        p0 = float(df["close"].iloc[0])
        p1 = float(df["close"].iloc[-1])
        if p0 > 0:
            bh_ret = (p1 - p0) / p0

    if n == 0:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "net_pnl": 0.0,
            "return_pct": 0.0,
            "bh_return_pct": round(bh_ret, 4),
            "avg_r": 0.0,
            "sharpe": 0.0,
            "max_dd_pct": 0.0,
            "avg_bars_held": 0.0,
            "equity_curve": [],
        }

    pnls = [float(t.get("pnl", 0.0)) for t in trades]
    wins = [p for p in pnls if p > 0.0]
    losses = [p for p in pnls if p <= 0.0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    pf = (gross_profit / gross_loss) if gross_loss > 1e-9 else (99.99 if gross_profit > 0 else 0.0)
    net_pnl = sum(pnls)

    r_vals = [float(t.get("r_multiple", 0.0)) for t in trades if t.get("r_multiple") is not None]
    avg_r = float(np.mean(r_vals)) if r_vals else 0.0

    bars_held = [
        int(t.get("bars_held", max(1, int(t.get("exit_bar", 0)) - int(t.get("entry_bar", 0)))))
        for t in trades
    ]
    avg_bars = float(np.mean(bars_held)) if bars_held else 0.0

    # Trade-level Sharpe approximation (annualized conservatively by trade frequency)
    ret_per_trade = np.array(pnls, dtype=float) / max(initial_capital, 1.0)
    if len(ret_per_trade) >= 2 and np.std(ret_per_trade, ddof=1) > 1e-12:
        sharpe = float(np.mean(ret_per_trade) / np.std(ret_per_trade, ddof=1) * math.sqrt(min(252, max(12, n))))
    else:
        sharpe = 0.0

    eq = initial_capital
    peak = initial_capital
    max_dd = 0.0
    curve: List[Dict[str, Any]] = []
    for idx, (t, p) in enumerate(zip(trades, pnls)):
        eq += p
        if eq > peak:
            peak = eq
        dd = (peak - eq) / max(peak, 1e-9)
        if dd > max_dd:
            max_dd = dd
        curve.append(
            {
                "idx": idx + 1,
                "date": str(t.get("date", "")),
                "ticker": str(t.get("ticker", "")),
                "cum_pnl": round(eq - initial_capital, 2),
                "equity": round(eq, 2),
            }
        )

    return {
        "total_trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / n, 4),
        "profit_factor": round(pf, 2),
        "net_pnl": round(net_pnl, 2),
        "return_pct": round(net_pnl / max(initial_capital, 1.0), 4),
        "bh_return_pct": round(bh_ret, 4),
        "avg_r": round(avg_r, 3),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(max_dd, 4),
        "avg_bars_held": round(avg_bars, 1),
        "equity_curve": curve,
    }


def resample_ohlcv(df: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    """
    Causally resamples an OHLCV DataFrame to target timeframe ('5m', '1h', '4h', '1d', '1w')
    preserving Regular Trading Hours alignment where applicable.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    tf = target_tf.lower().strip()
    work = df.copy()
    work.columns = [str(c).lower() for c in work.columns]
    work = work.sort_index()

    if tf in ("1m", "1min", "5m", "5min", "5 min"):
        return work

    agg_spec = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    if "vwap" in work.columns:
        agg_spec["vwap"] = "last"

    if tf in ("1h", "1hour", "1 hour", "60m"):
        pieces = []
        idx_ny = work.index.tz_convert("America/New_York") if work.index.tz is not None else work.index
        tmp = work.copy()
        tmp.index = idx_ny
        for _, grp in tmp.groupby(tmp.index.date):
            r = grp.resample("60min", origin="start_day", offset="30min").agg(agg_spec).dropna(subset=["open", "close"])
            if not r.empty:
                pieces.append(r)
        return pd.concat(pieces).sort_index() if pieces else pd.DataFrame(columns=list(agg_spec.keys()))

    if tf in ("4h", "4hour", "4 hours", "240m"):
        pieces = []
        idx_ny = work.index.tz_convert("America/New_York") if work.index.tz is not None else work.index
        tmp = work.copy()
        tmp.index = idx_ny
        for _, grp in tmp.groupby(tmp.index.date):
            r = grp.resample("240min", origin="start_day", offset="30min").agg(agg_spec).dropna(subset=["open", "close"])
            if not r.empty:
                pieces.append(r)
        return pd.concat(pieces).sort_index() if pieces else pd.DataFrame(columns=list(agg_spec.keys()))

    if tf in ("1d", "1day", "1 day", "d"):
        idx_ny = work.index.tz_convert("America/New_York") if work.index.tz is not None else work.index
        tmp = work.copy()
        tmp.index = idx_ny
        return tmp.resample("1D").agg(agg_spec).dropna(subset=["open", "close"])

    if tf in ("1w", "1wk", "1week", "1 week", "w"):
        return work.resample("W-FRI").agg(agg_spec).dropna(subset=["open", "close"])

    return work


class SignalTheoryLumibotBase(StrategyBaseplate):
    """
    Base Lumibot Strategy adapter for all 6 Signal Theory strategies.

    Subclasses implement:
      - `enrich_signals(df) -> pd.DataFrame`
      - `check_entry(df, i) -> Optional[Dict[str, Any]]`
        returning {"side": "buy"|"sell", "stop_loss": float, "take_profit": Optional[float], "tag": str}
      - `check_signal_exit(df, i, pos_side, bars_held) -> Optional[str]`
    """

    parameters = {
        **StrategyBaseplate.parameters,
        "Ticker": Asset(symbol="NVDA", asset_type=Asset.AssetType.STOCK),
        "Plot": False,
        "RiskPct": 0.02,
        "Timeframe": "5M",
        "LookbackBars": 300,
    }

    def initialize(self):
        super().initialize()
        tf = str(self.parameters.get("Timeframe", "5M")).upper()
        if tf in ("1W", "1WK"):
            self.sleeptime = "1D"
        elif tf in ("1H", "4H"):
            self.sleeptime = "60M" if tf == "1H" else "240M"
        else:
            self.sleeptime = tf
        self._entry_dt = None
        self._entry_price_est = None
        self._entry_qty = 0
        self._entry_side = "buy"
        self._bars_in_pos = 0
        self._active_stop = None
        self._active_tp = None
        self._last_processed_bar_ts = None
        self.trade_records: List[Dict[str, Any]] = []

    def on_filled_order(self, position, order, price, quantity, multiplier):
        """Signal Theory strategies manage exits causally bar-by-bar to support dynamic curve exits."""
        return

    def _fetch_strategy_frame(self) -> Optional[pd.DataFrame]:
        ticker = self.parameters.get("Ticker")
        tf = str(self.parameters.get("Timeframe", "5M")).upper()
        lookback = int(self.parameters.get("LookbackBars", 300))

        if tf in ("1D", "1DAY"):
            bars = self.get_historical_prices(ticker, lookback, "day")
            if bars is None or bars.df.empty:
                return None
            df = bars.df.copy()
        elif tf in ("1W", "1WK"):
            bars = self.get_historical_prices(ticker, lookback * 5, "day")
            if bars is None or bars.df.empty:
                return None
            df = resample_ohlcv(bars.df, "1w")
        elif tf in ("1H", "4H"):
            mult = 12 if tf == "1H" else 48
            bars = self.get_historical_prices(ticker, min(4000, lookback * mult), "minute")
            if bars is None or bars.df.empty:
                bars = self.get_historical_prices(ticker, lookback, "day")
                if bars is None or bars.df.empty:
                    return None
                df = bars.df.copy()
            else:
                df = resample_ohlcv(bars.df, tf.lower())
        else:
            mins = 1 if "1" in tf else 5
            bars = self.get_historical_prices(ticker, lookback * mins, "minute")
            if bars is None or bars.df.empty:
                return None
            raw = bars.df.copy()
            raw.columns = [str(c).lower() for c in raw.columns]
            if mins == 5 and len(raw) > 2:
                deltas = raw.index.to_series().diff().dt.total_seconds().dropna()
                if not deltas.empty and deltas.median() < 240:
                    df = raw.resample("5min").agg(
                        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
                    ).dropna(subset=["open", "close"])
                else:
                    df = raw
            else:
                df = raw

        df.columns = [str(c).lower() for c in df.columns]
        if "atr" not in df.columns:
            df["atr"] = compute_causal_atr(df, 14)
        return df

    def on_trading_iteration(self):
        ticker = self.parameters.get("Ticker")
        symbol = ticker.symbol if hasattr(ticker, "symbol") else str(ticker)

        df = self._fetch_strategy_frame()
        if df is None or len(df) < 30:
            return

        bar_ts = df.index[-1]
        if self._last_processed_bar_ts is not None and bar_ts == self._last_processed_bar_ts:
            return
        self._last_processed_bar_ts = bar_ts

        df_sig = self.enrich_signals(df)
        idx = len(df_sig) - 1
        c_px = float(df_sig["close"].iloc[idx])
        h_px = float(df_sig["high"].iloc[idx])
        l_px = float(df_sig["low"].iloc[idx])

        pos = self.get_position(ticker)
        has_pos = pos is not None and abs(float(pos.quantity)) > 0

        if has_pos:
            self._bars_in_pos += 1
            qty = abs(int(pos.quantity))
            pos_side = "buy" if float(pos.quantity) > 0 else "sell"

            stop_hit = (
                self._active_stop is not None
                and ((pos_side == "buy" and l_px <= self._active_stop) or (pos_side == "sell" and h_px >= self._active_stop))
            )
            tp_hit = (
                self._active_tp is not None
                and ((pos_side == "buy" and h_px >= self._active_tp) or (pos_side == "sell" and l_px <= self._active_tp))
            )
            sig_exit = self.check_signal_exit(df_sig, idx, pos_side, self._bars_in_pos)

            if stop_hit or tp_hit or sig_exit is not None:
                exit_side = "sell" if pos_side == "buy" else "buy"
                order = self.create_order(asset=ticker, quantity=qty, side=exit_side)
                self.submit_order(order)
                ep = float(self._entry_price_est or c_px)
                pnl_val = ((c_px - ep) if pos_side == "buy" else (ep - c_px)) * qty
                self.trade_records.append(
                    {
                        "entry_time": str(self._entry_dt or bar_ts),
                        "exit_time": str(bar_ts),
                        "side": pos_side,
                        "entry_price": round(ep, 4),
                        "exit_price": round(c_px, 4),
                        "quantity": qty,
                        "stop_loss": self._active_stop,
                        "take_profit": self._active_tp,
                        "pnl": round(pnl_val, 2),
                        "pnl_pct": round((pnl_val / max(ep * qty, 1e-6)) * 100.0, 2),
                    }
                )
                self._bars_in_pos = 0
                self._active_stop = None
                self._active_tp = None
            return

        # Flat -> check causal entry on current bar close
        sig = self.check_entry(df_sig, idx)
        if sig is None:
            return

        side = sig["side"]
        sl = float(sig["stop_loss"])
        tp = sig.get("take_profit")
        rps = max(abs(c_px - sl), c_px * 0.002, 0.02)

        pv = float(self.get_portfolio_value() or 10_000.0)
        risk_pct = float(self.parameters.get("RiskPct", 0.02))
        max_shares_by_cash = int((pv * 0.95) // max(c_px, 0.01))
        qty = min(max_shares_by_cash, max(1, int((pv * risk_pct) // rps)))
        if qty < 1:
            return

        order = self.create_order(asset=ticker, quantity=qty, side=side)
        self.submit_order(order)
        self._entry_dt = bar_ts
        self._entry_price_est = c_px
        self._entry_qty = qty
        self._entry_side = side
        self._bars_in_pos = 0
        self._active_stop = sl
        self._active_tp = float(tp) if tp is not None else None

    # Hooks overridden by subclasses
    def enrich_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def check_entry(self, df: pd.DataFrame, i: int) -> Optional[Dict[str, Any]]:
        return None

    def check_signal_exit(self, df: pd.DataFrame, i: int, pos_side: str, bars_held: int) -> Optional[str]:
        return None
