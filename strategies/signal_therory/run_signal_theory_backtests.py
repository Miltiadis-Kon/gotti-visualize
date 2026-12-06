"""
Signal Theory Multi-Timeframe Backtest Pipeline Runner
======================================================
Runs all 6 strictly causal Signal Theory strategies (plus dedicated Savitzky-Golay
vs. Hodrick-Prescott comparison) across 5 random tickers drawn directly from the
local MySQL `gotti` institutional database (`gotti.candles` + `gotti.available_tickers`):

  Timeframe Group 1 — 1m–5m Scalping (90-day RTH 5-min window):
    [1] End-Point Fast Fourier Transform (EPFFT) Sliding Window (`epfft_scalp`)
    [2] Kalman Filter Innovation (±2 SD Residual) Scalping      (`kalman_innovation`)

  Timeframe Group 2 — 1h–4h Swing Trading (260-day RTH 1h & 4h windows):
    [3] Detrended FFT Dominant Cycle Reconstruction             (`detrended_fft_cycle`, 1h)
    [4] Signal-to-Noise Ratio (SNR) Regime Filter               (`snr_regime`, 4h)

  Timeframe Group 3 — Daily / Weekly Long-Term (3.2-year 1D & 1W windows):
    [5] Wavelet Multi-Resolution Denoising (DWT, db4)           (`wavelet_dwt`, 1d)
    [6a] Savitzky-Golay Causal Polynomial Trend                 (`savgol_trend`, 1w)
    [6b] Hodrick-Prescott One-Sided Secular Trend               (`hp_trend`, 1w)

Also supports `--verify-lumibot` to validate Lumibot `PandasDataBacktesting` broker
execution parity, and writes full trade CSVs + summary matrices to `logs/`.

Usage:
    e:\\repos\\gotti-visualize\\venv\\Scripts\\python.exe strategies/signal_therory/run_signal_theory_backtests.py
    e:\\repos\\gotti-visualize\\venv\\Scripts\\python.exe strategies/signal_therory/run_signal_theory_backtests.py --tickers NVDA,AAPL,AMD,MU,PANW
    e:\\repos\\gotti-visualize\\venv\\Scripts\\python.exe strategies/signal_therory/run_signal_theory_backtests.py --random 5 --seed 2026 --verify-lumibot
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from strategies.signal_therory.base import compute_backtest_metrics
from strategies.signal_therory.data_loader import (
    load_ticker_timeframes_from_db,
    sample_random_db_tickers,
)
from strategies.signal_therory.detrended_fft_cycle import simulate_detrended_fft_cycle
from strategies.signal_therory.epfft_scalper import simulate_epfft_scalp
from strategies.signal_therory.kalman_scalper import simulate_kalman_scalp
from strategies.signal_therory.savgol_hp_trend import SavGolHPConfig, simulate_savgol_hp
from strategies.signal_therory.snr_regime_filter import simulate_snr_regime
from strategies.signal_therory.wavelet_dwt_trend import simulate_wavelet_dwt
from strategies.signal_therory.macro_xcorr_leadlag import MacroXCorrConfig, simulate_macro_xcorr

LOGS_DIR = os.path.join(BASE_DIR, "logs")


PIPELINE_SPECS: List[Dict[str, Any]] = [
    {
        "id": "epfft_scalp",
        "label": "1. EPFFT Sliding Window",
        "group": "Scalping (5m)",
        "tf": "5m",
        "runner": lambda df, tkr: simulate_epfft_scalp(df, ticker=tkr, timeframe="5m"),
    },
    {
        "id": "kalman_innovation",
        "label": "2. Kalman Innovation (±2σ)",
        "group": "Scalping (5m)",
        "tf": "5m",
        "runner": lambda df, tkr: simulate_kalman_scalp(df, ticker=tkr, timeframe="5m"),
    },
    {
        "id": "detrended_fft_cycle",
        "label": "3. Detrended FFT Cycle",
        "group": "Swing (1h)",
        "tf": "1h",
        "runner": lambda df, tkr: simulate_detrended_fft_cycle(df, ticker=tkr, timeframe="1h"),
    },
    {
        "id": "snr_regime",
        "label": "4. SNR Regime Filter",
        "group": "Swing (4h)",
        "tf": "4h",
        "runner": lambda df, tkr: simulate_snr_regime(df, ticker=tkr, timeframe="4h"),
    },
    {
        "id": "wavelet_dwt",
        "label": "5. Wavelet Multi-Res DWT",
        "group": "Long-Term (1D)",
        "tf": "1d",
        "runner": lambda df, tkr: simulate_wavelet_dwt(df, ticker=tkr, timeframe="1d"),
    },
    {
        "id": "savgol_trend",
        "label": "6a. Savitzky-Golay Trend",
        "group": "Long-Term (1W)",
        "tf": "1w",
        "runner": lambda df, tkr: simulate_savgol_hp(
            df, ticker=tkr, timeframe="1w", cfg=SavGolHPConfig(method="savgol", window=21)
        ),
    },
    {
        "id": "hp_trend",
        "label": "6b. Hodrick-Prescott Trend",
        "group": "Long-Term (1W)",
        "tf": "1w",
        "runner": lambda df, tkr: simulate_savgol_hp(
            df, ticker=tkr, timeframe="1w", cfg=SavGolHPConfig(method="hp", window=21, hp_lambda=1600.0)
        ),
    },
    {
        "id": "macro_xcorr_5m",
        "label": "7a. Macro XCorr Lead-Lag",
        "group": "Scalping (5m)",
        "tf": "5m",
        "runner": lambda df, tkr: simulate_macro_xcorr(
            df, ticker=tkr, timeframe="5m", cfg=MacroXCorrConfig.for_timeframe("5m")
        ),
    },
    {
        "id": "macro_xcorr_1h",
        "label": "7b. Macro XCorr Lead-Lag",
        "group": "Swing (1h)",
        "tf": "1h",
        "runner": lambda df, tkr: simulate_macro_xcorr(
            df, ticker=tkr, timeframe="1h", cfg=MacroXCorrConfig.for_timeframe("1h")
        ),
    },
]


def verify_lumibot_pipeline(ticker: str, df_1d: pd.DataFrame) -> Dict[str, Any]:
    """
    Runs a live smoke verification through Lumibot's `PandasDataBacktesting` broker
    to confirm seamless `StrategyBaseplate` / `app_backtest.py` pipeline compatibility.
    """
    import lumibot.tools.helpers
    import lumibot.data_sources.data_source_backtesting

    lumibot.tools.helpers.print_progress_bar = lambda *a, **k: None
    lumibot.data_sources.data_source_backtesting.print_progress_bar = lambda *a, **k: None

    from lumibot.backtesting import PandasDataBacktesting
    from lumibot.entities import Asset, Data
    from strategies.signal_therory.wavelet_dwt_trend import WaveletDWTTrendStrategy

    asset = Asset(symbol=ticker, asset_type=Asset.AssetType.STOCK)
    quote = Asset(symbol="USD", asset_type="forex")
    work = df_1d.copy()
    bt_start = work.index[min(80, len(work) // 3)].to_pydatetime()
    bt_end = work.index[-1].to_pydatetime()

    pdata = {asset: Data(asset, work, timestep="day", quote=quote)}
    results, strat_obj = WaveletDWTTrendStrategy.run_backtest(
        datasource_class=PandasDataBacktesting,
        backtesting_start=bt_start,
        backtesting_end=bt_end,
        pandas_data=pdata,
        budget=100_000,
        parameters={"Ticker": asset, "Plot": False},
        show_plot=False,
    )
    ret_pct = float(results.get("total_return", 0.0)) * 100.0
    trades_rec = getattr(strat_obj, "trade_records", [])
    return {"ticker": ticker, "return_pct": round(ret_pct, 2), "closed_trades": len(trades_rec)}


def run_pipeline(
    tickers: Optional[List[str]] = None,
    n_random: int = 5,
    seed: Optional[int] = None,
    intraday_days: int = 90,
    swing_days: int = 260,
    verify_lumibot: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    os.makedirs(LOGS_DIR, exist_ok=True)

    if tickers:
        selected_meta = [{"ticker": t.strip().upper(), "name": t.strip().upper(), "exchange": "US"} for t in tickers]
    else:
        selected_meta = sample_random_db_tickers(n=n_random, seed=seed)

    sym_list = [m["ticker"] for m in selected_meta]
    print("=" * 118)
    print(f" SIGNAL THEORY MULTI-TIMEFRAME BACKTEST PIPELINE — {len(sym_list)} DATABASE TICKERS: {', '.join(sym_list)}")
    print("=" * 118)
    print("\n[1/3] Selected Database Tickers & Local MySQL Institutional Candle Coverage:")
    for m in selected_meta:
        c5 = m.get("candles_5m", "—")
        c1d = m.get("candles_1d", "—")
        print(f"      • {m['ticker']:6s} ({m.get('exchange', 'US'):6s}) — {str(m.get('name', ''))[:46]:46s} | 5m={c5} | 1d={c1d}")

    print("\n[2/3] Loading & Resampling Multi-Timeframe OHLCV Series (5m, 1h, 4h, 1d, 1w)...")
    data_by_ticker: Dict[str, Dict[str, pd.DataFrame]] = {}
    for sym in sym_list:
        tfs = load_ticker_timeframes_from_db(sym, intraday_5m_days=intraday_days, swing_days=swing_days)
        data_by_ticker[sym] = tfs
        print(
            f"      • {sym:6s}: "
            f"5m={len(tfs['5m']):5d} bars | "
            f"1h={len(tfs['1h']):4d} bars | "
            f"4h={len(tfs['4h']):4d} bars | "
            f"1d={len(tfs['1d']):4d} bars | "
            f"1w={len(tfs['1w']):3d} bars"
        )

    print("\n[3/3] Executing Strictly Causal Rolling-Window Signal Theory Backtests...")
    per_ticker_rows: List[Dict[str, Any]] = []
    agg_rows: List[Dict[str, Any]] = []
    all_trades: List[Dict[str, Any]] = []

    for spec in PIPELINE_SPECS:
        sid = spec["id"]
        tf = spec["tf"]
        strat_trades: List[Dict[str, Any]] = []

        for sym in sym_list:
            df_tf = data_by_ticker[sym][tf]
            res = spec["runner"](df_tf, sym)
            t_list = res["trades"]
            m = res["metrics"]
            strat_trades.extend(t_list)
            all_trades.extend(t_list)

            per_ticker_rows.append(
                {
                    "Strategy": spec["label"],
                    "Timeframe": spec["group"],
                    "Ticker": sym,
                    "Bars": len(df_tf),
                    "Trades": m["total_trades"],
                    "Win Rate": f"{m['win_rate']:.1%}",
                    "PF": f"{m['profit_factor']:.2f}",
                    "Net P&L": f"${m['net_pnl']:+,.2f}",
                    "Return %": f"{m['return_pct']:+.2%}",
                    "Max DD %": f"{m['max_dd_pct']:.2%}",
                    "Avg Hold": f"{m['avg_bars_held']:.1f}b",
                }
            )

        agg_m = compute_backtest_metrics(strat_trades, initial_capital=100_000.0)
        agg_rows.append(
            {
                "Strategy": spec["label"],
                "Segment": spec["group"],
                "Tickers": len(sym_list),
                "Total Trades": agg_m["total_trades"],
                "Win Rate": f"{agg_m['win_rate']:.1%}",
                "Profit Factor": f"{agg_m['profit_factor']:.2f}",
                "Avg R": f"{agg_m['avg_r']:+.2f}R",
                "Sharpe": f"{agg_m['sharpe']:+.2f}",
                "Net P&L": f"${agg_m['net_pnl']:+,.2f}",
                "Portfolio Ret": f"{agg_m['return_pct']:+.2%}",
                "Max DD %": f"{agg_m['max_dd_pct']:.2%}",
                "Avg Hold": f"{agg_m['avg_bars_held']:.1f} bars",
            }
        )

    agg_df = pd.DataFrame(agg_rows)
    detail_df = pd.DataFrame(per_ticker_rows)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trades_csv = os.path.join(LOGS_DIR, f"signal_theory_trades_{stamp}.csv")
    summary_csv = os.path.join(LOGS_DIR, f"signal_theory_summary_{stamp}.csv")
    detail_csv = os.path.join(LOGS_DIR, f"signal_theory_per_ticker_{stamp}.csv")

    if all_trades:
        pd.DataFrame(all_trades).to_csv(trades_csv, index=False)
    agg_df.to_csv(summary_csv, index=False)
    detail_df.to_csv(detail_csv, index=False)

    print("\n" + "=" * 118)
    print(f" AGGREGATE STRATEGY MATRIX ACROSS {len(sym_list)} RANDOM DATABASE TICKERS ({', '.join(sym_list)})")
    print("=" * 118)
    print(agg_df.to_string(index=False))

    print("\n" + "=" * 118)
    print(" PER-TICKER BREAKDOWN BY STRATEGY & TIMEFRAME")
    print("=" * 118)
    print(detail_df.to_string(index=False))

    if verify_lumibot and sym_list:
        first_sym = sym_list[0]
        print(f"\n[Lumibot Broker Verification] Running WaveletDWTTrendStrategy via PandasDataBacktesting on {first_sym}...")
        lb_res = verify_lumibot_pipeline(first_sym, data_by_ticker[first_sym]["1d"])
        print(
            f"      [OK] Lumibot PandasDataBacktesting {lb_res['ticker']}: "
            f"Return={lb_res['return_pct']:+.2f}% | Closed Trades={lb_res['closed_trades']}"
        )

    print(f"\n[OK] Saved Trade Log ({len(all_trades)} trades) : {trades_csv}")
    print(f"[OK] Saved Aggregate Summary Matrix         : {summary_csv}")
    print(f"[OK] Saved Per-Ticker Breakdown             : {detail_csv}")

    return agg_df, detail_df, all_trades


def main():
    parser = argparse.ArgumentParser(description="Backtest all 6 Signal Theory strategies on MySQL database tickers.")
    parser.add_argument("--tickers", type=str, default="", help="Comma-separated tickers (if omitted, picks N random from DB)")
    parser.add_argument("--random", type=int, default=5, help="Number of random tickers to sample from MySQL DB")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible random ticker selection")
    parser.add_argument("--intraday-days", type=int, default=90, help="Calendar days of 5m RTH candles for scalping strategies")
    parser.add_argument("--swing-days", type=int, default=260, help="Calendar days of 1h/4h candles for swing strategies")
    parser.add_argument("--verify-lumibot", action="store_true", help="Also run Lumibot PandasDataBacktesting broker verification")
    args = parser.parse_args()

    t_list = [t.strip().upper() for t in args.tickers.split(",") if t.strip()] if args.tickers else None
    run_pipeline(
        tickers=t_list,
        n_random=args.random,
        seed=args.seed,
        intraday_days=args.intraday_days,
        swing_days=args.swing_days,
        verify_lumibot=args.verify_lumibot,
    )


if __name__ == "__main__":
    main()
