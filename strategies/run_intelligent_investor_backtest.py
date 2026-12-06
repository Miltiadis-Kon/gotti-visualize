"""
Intelligent Investor L1 ETF Backtest Runner
===========================================
Executes a systematic backtest of the IntelligentInvestorStrategy for Level 1 (Boomer Haven ETF)
using PandasDataBacktesting with daily candles downloaded via yfinance.
Generates comprehensive performance metrics and comparison vs SPY benchmark.
"""

import os
import sys
import math
import logging
from datetime import datetime, date
from pathlib import Path

# Fix stdout encoding for Windows
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Add paths
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Silence lumibot progress bars
import lumibot.tools.helpers
lumibot.tools.helpers.print_progress_bar = lambda *a, **k: None
import lumibot.data_sources.data_source_backtesting
lumibot.data_sources.data_source_backtesting.print_progress_bar = lambda *a, **k: None

import pandas as pd
import numpy as np
import yfinance as yf
from lumibot.entities import Asset, Data
from lumibot.backtesting import PandasDataBacktesting

from strategies.intelligent_investor import IntelligentInvestorStrategy

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("IntelligentInvestorBacktest")


def main():
    logger.info("=" * 80)
    logger.info(" LEVEL 1 BOOMER HAVEN ETF - INTELLIGENT INVESTOR STRATEGY BACKTEST")
    logger.info("=" * 80)

    # 1. Backtest Parameters
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2025, 11, 1)
    initial_budget = 100_000.0

    # L1 Universe: 12 Active slots + 6 Standbys + SHY (Bond hedge) + SPY (Benchmark)
    tickers = [
        "SPY", "SHY",
        # Sector 1: Classic Industrial
        "LEN", "MDLZ", "BTI",
        # Sector 2: Tech / Healthcare
        "MU", "REGN", "CTSH",
        # Sector 3: Utilities / Telecom
        "CMCSA", "ES", "VZ",
        # Sector 4: Financials
        "CI", "BRK-B", "PYPL",
        # Sector 5: REITs
        "DOC", "O", "VICI",
        # Sector 6: Energy / Materials
        "CVX", "LYB", "ET",
    ]

    logger.info(f"Downloading historical daily data for {len(tickers)} symbols from {start_date.date()} to {end_date.date()}...")
    raw_df = yf.download(tickers, start=start_date.strftime("%Y-%m-%d"), end=end_date.strftime("%Y-%m-%d"), progress=False)

    if raw_df.empty:
        logger.error("Failed to download price data from Yahoo Finance.")
        return

    logger.info(f"Downloaded {len(raw_df)} bars. Building Lumibot Data mapping...")

    pandas_data = {}
    for ticker in tickers:
        try:
            # Extract single ticker data
            if isinstance(raw_df.columns, pd.MultiIndex):
                df_t = pd.DataFrame({
                    "open": raw_df["Open"][ticker],
                    "high": raw_df["High"][ticker],
                    "low": raw_df["Low"][ticker],
                    "close": raw_df["Close"][ticker],
                    "volume": raw_df["Volume"][ticker],
                })
            else:
                df_t = raw_df.copy()
                df_t.columns = [c.lower() for c in df_t.columns]

            df_t = df_t.dropna(subset=["close"])
            if df_t.empty:
                logger.warning(f"No price data available for {ticker}, skipping.")
                continue

            asset = Asset(symbol=ticker, asset_type=Asset.AssetType.STOCK)
            data_obj = Data(asset, df_t, timestep="day")
            pandas_data[asset] = data_obj

            # If symbol has a dash (e.g. BRK-B), also map it to dotted symbol BRK.B
            if "-" in ticker:
                alt_asset = Asset(symbol=ticker.replace("-", "."), asset_type=Asset.AssetType.STOCK)
                pandas_data[alt_asset] = Data(alt_asset, df_t.copy(), timestep="day")

        except Exception as e:
            logger.error(f"Error preparing data for {ticker}: {e}")

    logger.info(f"Successfully prepared Data feeds for {len(pandas_data)} assets.")

    # Strategy Parameters
    parameters = {
        "ETF_LEVEL": 1,
        "ETF_NAME": "Boomer Haven ETF",
        "BOND_ASSET": Asset(symbol="SHY", asset_type=Asset.AssetType.STOCK),
        "BENCHMARK_ASSET": Asset(symbol="SPY", asset_type=Asset.AssetType.STOCK),
        "YIELD_AAA": 0.045,
        "MACRO_DRIFT_TOLERANCE": 0.05,
        "KOTH_ENABLED": True,
        "KOTH_SLOT_TARGET_WEIGHT": 1.0 / 12.0,
        "KOTH_HYSTERESIS_HURDLE": 5.0,
        "KOTH_DRIFT_LOWER": 0.0667,
        "KOTH_DRIFT_UPPER": 0.1000,
        "UNIVERSE": tickers,
        "Plot": False,
        "SLEEPTIME": "1D",
    }

    logger.info("Executing Lumibot Backtest...")
    results, strategy_obj = IntelligentInvestorStrategy.run_backtest(
        datasource_class=PandasDataBacktesting,
        backtesting_start=start_date,
        backtesting_end=end_date,
        pandas_data=pandas_data,
        budget=initial_budget,
        parameters=parameters,
        show_plot=False,
        stats_file=None,
    )

    logger.info("=" * 80)
    logger.info(" BACKTEST EXECUTION FINISHED")
    logger.info("=" * 80)

    # Extract Performance Metrics
    tot_return = results.get("total_return", 0.0) * 100.0
    cagr = results.get("cagr", 0.0) * 100.0
    sharpe = results.get("sharpe", 0.0)
    volatility = results.get("volatility", 0.0) * 100.0
    
    mdd_raw = results.get("max_drawdown", 0.0)
    max_dd = (mdd_raw.get("drawdown", 0.0) if isinstance(mdd_raw, dict) else mdd_raw) * 100.0

    # SPY Benchmark Return
    spy_df = raw_df["Close"]["SPY"].dropna()
    spy_return = ((spy_df.iloc[-1] - spy_df.iloc[0]) / spy_df.iloc[0]) * 100.0 if len(spy_df) >= 2 else 0.0

    # Trade & Order Metrics
    orders = []
    try:
        if hasattr(strategy_obj, "broker") and hasattr(strategy_obj.broker, "get_historical_orders"):
            orders = strategy_obj.broker.get_historical_orders()
    except Exception:
        orders = []

    filled_orders = [o for o in orders if getattr(o, "status", "").lower() == "filled"]
    buy_orders = [o for o in filled_orders if getattr(o, "side", "").lower() == "buy"]
    sell_orders = [o for o in filled_orders if getattr(o, "side", "").lower() == "sell"]

    # Final Positions Held
    positions = {}
    try:
        if hasattr(strategy_obj, "get_positions"):
            pos_list = strategy_obj.get_positions()
            for p in pos_list:
                positions[p.asset.symbol] = {
                    "shares": p.quantity,
                    "avg_price": getattr(p, "avg_price", 0.0)
                }
    except Exception:
        pass

    final_equity = initial_budget * (1.0 + tot_return / 100.0)

    print("\n" + "=" * 65)
    print("  INTELLIGENT INVESTOR (LEVEL 1 ETF) PERFORMANCE REPORT")
    print("=" * 65)
    print(f"  Backtest Period:      {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
    print(f"  Initial Capital:      ${initial_budget:,.2f}")
    print(f"  Final Portfolio:      ${final_equity:,.2f}")
    print(f"  Total Return:         {tot_return:+.2f}%")
    print(f"  CAGR:                 {cagr:+.2f}%")
    print(f"  SPY Benchmark Return: {spy_return:+.2f}%")
    print(f"  Alpha vs SPY:         {tot_return - spy_return:+.2f}%")
    print(f"  Sharpe Ratio:         {sharpe:.2f}")
    print(f"  Max Drawdown:         {max_dd:.2f}%")
    print(f"  Annual Volatility:    {volatility:.2f}%")
    print(f"  Total Orders Placed:  {len(orders)}")
    print(f"  Filled Executions:    {len(filled_orders)} ({len(buy_orders)} Buys, {len(sell_orders)} Sells)")
    print("-" * 65)
    print("  FINAL PORTFOLIO POSITIONS:")
    for sym, details in sorted(positions.items()):
        print(f"    - {sym:<8}: {details['shares']:>6.0f} shares")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
