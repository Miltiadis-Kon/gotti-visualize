"""
G TERMINAL — 1-Month Unified Multi-Strategy Backtest Runner
===========================================================
Backtests ALL 9 registered strategies in `strategy_engine_registry.py` over the
last month (~21 trading days) across:
    NVDA, AMD, MARA, PLTR, INTC (Intel), UBER

Uses the EXACT SAME `_dispatch_strategy()` + `enrich_all_indicators()` pipeline
that G TERMINAL's `/api/session` Replay endpoint uses — guaranteeing 100%
bar-for-bar, penny-for-penny parity when clicking `▶ REPLAY` on any executed trade!
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

load_dotenv(os.path.join(BASE_DIR, ".env"))

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from strategy_engine_registry import STRATEGY_CATALOG, enrich_all_indicators
from kurisko_terminal_server import _dispatch_strategy, _compute_trade_metrics

TICKERS = ["NVDA", "AMD", "MARA", "PLTR", "INTC", "UBER"]  # INTEL -> INTC
LOGS_DIR = os.path.join(BASE_DIR, "logs")


def main(days: int = 21, tf: str = "1m", base_risk: float = 250.0, initial_capital: float = 100_000.0):
    print("=" * 112)
    print(f" G TERMINAL — 1-MONTH ALL-STRATEGIES BACKTEST ({', '.join(TICKERS)} | {tf.upper()} | 1R=${base_risk:.0f})")
    print("=" * 112)

    api_key = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_PAPER")
    api_secret = os.getenv("ALPACA_API_SECRET") or os.getenv("APCA_API_SECRET_KEY_PAPER")
    client = StockHistoricalDataClient(api_key, api_secret)

    end_dt = datetime.now() - timedelta(minutes=16)
    start_dt = end_dt - timedelta(days=42)  # ~21 trading days + 6-day warmup

    print(f"\n[1/3] Fetching 1-minute RTH bars from Alpaca IEX ({len(TICKERS)} tickers + SPY, from {start_dt.date()})...")
    req = StockBarsRequest(
        symbol_or_symbols=["SPY"] + TICKERS,
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=start_dt,
        end=end_dt,
        feed="iex",
    )
    raw = client.get_stock_bars(req).df
    if raw is None or raw.empty:
        raise RuntimeError("No bars returned from Alpaca.")

    syms_present = set(raw.index.get_level_values("symbol"))
    spy_sub = raw.xs("SPY", level="symbol")
    spy_idx = spy_sub.index.tz_convert("America/New_York") if spy_sub.index.tz else spy_sub.index.tz_localize("UTC").tz_convert("America/New_York")
    trading_dates = sorted(set(spy_idx.date))[-days:]
    d_start, d_end = trading_dates[0], trading_dates[-1]
    print(f"      Window ({len(trading_dates)} trading days): {d_start} -> {d_end}")

    # Pre-compute enriched indicators once per ticker (identical to /api/session!)
    print(f"\n[2/3] Computing unified indicators for {len(TICKERS)} tickers...")
    ind_by_ticker: Dict[str, pd.DataFrame] = {}
    for tkr in TICKERS:
        if tkr not in syms_present:
            print(f"      [WARN] Missing bars for {tkr}")
            continue
        sub = raw.xs(tkr, level="symbol").copy()
        sub.columns = [c.lower() for c in sub.columns]
        sub.index = sub.index.tz_convert("America/New_York") if sub.index.tz else sub.index.tz_localize("UTC").tz_convert("America/New_York")
        sub = sub.sort_index().between_time("09:30", "16:00")
        ind_by_ticker[tkr] = enrich_all_indicators(sub)
        print(f"      {tkr:5s}: {len(sub):6d} 1m bars ready")

    # Run all 9 strategies using the exact G TERMINAL `_dispatch_strategy` engine
    print(f"\n[3/3] Backtesting all {len(STRATEGY_CATALOG)} strategies with exact Replay-parity engine...")
    os.makedirs(LOGS_DIR, exist_ok=True)
    summary_rows: List[Dict[str, Any]] = []
    master_trades: List[Dict[str, Any]] = []

    for strat in STRATEGY_CATALOG:
        sid = strat["id"]
        strat_trades: List[Dict[str, Any]] = []

        for tkr, df_ind in ind_by_ticker.items():
            for d in trading_dates:
                day_df = df_ind[df_ind.index.date == d]
                if len(day_df) < 30:
                    continue
                meta = {
                    "ticker": tkr,
                    "display_name": tkr,
                    "sentiment": "NEUTRAL",
                    "headline": "",
                    "session_date": str(d),
                    "tick_size": 0.01,
                    "atr_stop_mult": 0.35,
                }
                trace = _dispatch_strategy(sid, day_df, meta, tf=tf, base_risk=base_risk)
                final_bar = trace["bars"][-1] if trace["bars"] else None
                if not final_bar or not final_bar["closed_trades"]:
                    continue
                for ct in final_bar["closed_trades"]:
                    strat_trades.append({
                        "date": str(d),
                        "ticker": tkr,
                        "strategy": sid,
                        "setup": ct.get("setup", sid),
                        "timeframe": tf,
                        "side": ct.get("dir", "LONG"),
                        "entry_bar": ct.get("entry_bar"),
                        "entry_time": ct.get("entry_time", "10:00"),
                        "exit_time": ct.get("exit_time", "15:55"),
                        "entry_price": ct.get("entry", 0.0),
                        "exit_price": ct.get("exit", 0.0),
                        "initial_stop": ct.get("initial_stop", 0.0),
                        "qty": ct.get("qty", 0),
                        "r_multiple": ct.get("r_multiple", 0.0),
                        "pnl": ct.get("pnl", 0.0),
                        "exit_reason": ct.get("reason", ""),
                        "sentiment": "NEUTRAL",
                    })

        strat_trades.sort(key=lambda x: (x["date"], x["entry_time"], x["ticker"]))
        m = _compute_trade_metrics(strat_trades, initial_capital=initial_capital)
        summary_rows.append({
            "Strategy": strat["name"],
            "ID": sid,
            "Trades": m["total_trades"],
            "Win Rate": f"{m['win_rate']:.1%}",
            "Profit Factor": f"{m['profit_factor']:.2f}",
            "Avg R": f"{m['avg_r']:+.3f}R",
            "Net P&L": f"${m['net_pnl']:+,.2f}",
            "Return %": f"{m['return_pct']:+.2%}",
            "Max DD %": f"{m['max_dd_pct']:.2%}",
        })
        master_trades.extend(strat_trades)

        if strat_trades:
            out_path = os.path.join(LOGS_DIR, f"{sid}_1m_trades_{d_start}_to_{d_end}.csv")
            pd.DataFrame(strat_trades).to_csv(out_path, index=False)

    # Save master combined trade log + summary
    master_trades.sort(key=lambda x: (x["date"], x["entry_time"], x["ticker"], x["strategy"]))
    master_csv = os.path.join(LOGS_DIR, f"ALL_9_STRATEGIES_1m_trades_{d_start}_to_{d_end}.csv")
    pd.DataFrame(master_trades).to_csv(master_csv, index=False)

    sum_df = pd.DataFrame(summary_rows)
    sum_csv = os.path.join(LOGS_DIR, f"ALL_9_STRATEGIES_1m_summary_{d_start}_to_{d_end}.csv")
    sum_df.to_csv(sum_csv, index=False)

    print("\n" + "=" * 112)
    print(f" 1-MONTH PERFORMANCE MATRIX — ALL 9 STRATEGIES ({d_start} to {d_end} | {', '.join(TICKERS)})")
    print("=" * 112)
    print(sum_df.to_string(index=False))

    # Per-ticker summary across all strategies
    if master_trades:
        df_m = pd.DataFrame(master_trades)
        by_tkr = df_m.groupby("ticker").agg(
            trades=("pnl", "count"),
            win_rate=("pnl", lambda s: f"{(s > 0).mean():.1%}"),
            net_pnl=("pnl", lambda s: f"${s.sum():+,.2f}"),
        )
        print("\nPer-Ticker Breakdown (All 9 Strategies Combined):")
        print(by_tkr.to_string())

    print(f"\n[OK] Master Trade Log ({len(master_trades)} trades): {master_csv}")
    print(f"[OK] Summary Matrix: {sum_csv}")


if __name__ == "__main__":
    main()
