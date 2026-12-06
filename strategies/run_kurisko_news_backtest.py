"""
John Kurisko Quad Rotation — Multi-Regime OOS Validation & Slippage Stress Test
===============================================================================
Validates John Kurisko's V2 Quad Rotation Suite (with constant-dollar 1R = $250
volatility-normalized position sizing) across 30–60 trading days of mixed SPY
regimes (red/selloff weeks + bull weeks) using MySQL `gotti.news` + `gotti.signals`:

  1. Constant-Dollar 1R = $250 Sizing across 1m, 2m, and 3m timeframes
  2. Out-of-Sample (OOS) vs In-Sample (IS) Walk-Forward Efficiency (WFE)
  3. Bull-Day vs Bear-Day SPY Regime Attribution (validating both Bull Flag & Bear Flag)
  4. Round-Trip Slippage Stress Test (0, 3, 5, 10 bps round-trip) to find break-even friction
"""

from __future__ import annotations

import os
import sys
import json
import argparse
from datetime import datetime, date, timedelta
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
import pymysql
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

load_dotenv(os.path.join(BASE_DIR, ".env"))

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from strategies.kurisko_quad_rotation import (
    KuriskoConfig,
    compute_kurisko_indicators,
    simulate_ticker_session,
)


def get_mysql_conn():
    return pymysql.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "gotti"),
        connect_timeout=10,
    )


def get_alpaca_client() -> StockHistoricalDataClient:
    api_key = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_PAPER")
    api_secret = os.getenv("ALPACA_API_SECRET") or os.getenv("APCA_API_SECRET_KEY_PAPER")
    if not api_key or not api_secret:
        raise RuntimeError("Missing Alpaca API credentials in .env")
    return StockHistoricalDataClient(api_key, api_secret)


def fetch_alpaca_1m_bars(
    client: StockHistoricalDataClient,
    symbols: List[str],
    start_dt: datetime,
    end_dt: datetime,
    batch_size: int = 20,
) -> Dict[str, pd.DataFrame]:
    """Fetches 1-minute RTH bars (09:30-16:00 America/New_York) in batches from Alpaca IEX."""
    result: Dict[str, pd.DataFrame] = {}
    unique_syms = list(dict.fromkeys(symbols))

    for i in range(0, len(unique_syms), batch_size):
        batch = unique_syms[i : i + batch_size]
        try:
            req = StockBarsRequest(
                symbol_or_symbols=batch,
                timeframe=TimeFrame(1, TimeFrameUnit.Minute),
                start=start_dt,
                end=end_dt,
                feed="iex",
            )
            bars = client.get_stock_bars(req).df
            if bars is None or bars.empty:
                continue
            syms_in_df = set(bars.index.get_level_values("symbol"))
            for sym in batch:
                if sym not in syms_in_df:
                    continue
                sub = bars.xs(sym, level="symbol").copy()
                sub.columns = [c.lower() for c in sub.columns]
                if sub.index.tz is None:
                    sub.index = sub.index.tz_localize("UTC").tz_convert("America/New_York")
                else:
                    sub.index = sub.index.tz_convert("America/New_York")
                sub = sub.sort_index().between_time("09:30", "16:00")
                if not sub.empty:
                    result[sym] = sub
        except Exception as e:
            print(f"  [WARN] Alpaca batch {i // batch_size + 1} error: {e}")
    return result


def resample_bars(df_1m: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule == "1min":
        return df_1m
    pieces = []
    for _, grp in df_1m.groupby(df_1m.index.date):
        r = grp.resample(rule, origin="start_day", offset="30min").agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        ).dropna(subset=["open", "close"])
        if not r.empty:
            pieces.append(r)
    return pd.concat(pieces).sort_index() if pieces else pd.DataFrame()


def fetch_daily_news_watchlists_and_sentiment(
    trading_dates: List[date],
    top_n_per_day: int = 12,
) -> Tuple[Dict[date, List[str]], Dict[Tuple[date, str], str]]:
    """
    For each trading date D, fetches top-N news-active US tickers plus `gotti.signals`
    tickers and returns both daily watchlists and `(date, ticker) -> polarity`.
    """
    conn = get_mysql_conn()
    watchlists: Dict[date, List[str]] = {}
    sentiment_map: Dict[Tuple[date, str], str] = {}
    try:
        cur = conn.cursor()
        for idx, d in enumerate(trading_dates):
            prev_trading = trading_dates[idx - 1] if idx > 0 else (d - timedelta(days=1))
            window_start = prev_trading + timedelta(days=1) if idx > 0 else d
            if window_start > d:
                window_start = d

            cur.execute(
                """
                SELECT n.ticker, COUNT(*) AS cnt
                FROM news n
                INNER JOIN available_tickers a ON n.ticker = a.ticker
                WHERE n.date BETWEEN %s AND %s
                  AND a.exchange IN ('NASDAQ', 'NYSE', 'AMEX', 'ARCA', 'BATS')
                  AND n.ticker REGEXP '^[A-Z]{1,5}$'
                GROUP BY n.ticker
                ORDER BY cnt DESC, n.ticker ASC
                LIMIT %s
                """,
                (window_start, d, top_n_per_day),
            )
            news_tickers = [r[0] for r in cur.fetchall()]

            cur.execute(
                """
                SELECT s.ticker, s.signal_position, s.sentiment
                FROM signals s
                INNER JOIN available_tickers a ON s.ticker = a.ticker
                WHERE s.signal_date BETWEEN %s AND %s
                  AND a.exchange IN ('NASDAQ', 'NYSE', 'AMEX', 'ARCA', 'BATS')
                  AND s.ticker REGEXP '^[A-Z]{1,5}$'
                ORDER BY s.created_at ASC
                """,
                (window_start, d),
            )
            sig_tickers = []
            for tkr, sig_pos, sent_raw in cur.fetchall():
                sig_tickers.append(tkr)
                polarity = "NEUTRAL"
                if sent_raw:
                    try:
                        sent_obj = json.loads(sent_raw) if isinstance(sent_raw, str) else sent_raw
                        ns = str(sent_obj.get("news_sentiment", "")).upper()
                        if "POS" in ns:
                            polarity = "POSITIVE"
                        elif "NEG" in ns:
                            polarity = "NEGATIVE"
                    except Exception:
                        pass
                if polarity == "NEUTRAL" and sig_pos:
                    sp = str(sig_pos).upper()
                    if sp == "BUY":
                        polarity = "POSITIVE"
                    elif sp == "SELL":
                        polarity = "NEGATIVE"
                sentiment_map[(d, tkr)] = polarity

            watchlists[d] = list(dict.fromkeys(news_tickers + sig_tickers))
    finally:
        conn.close()
    return watchlists, sentiment_map


def summarize_trades(
    label: str,
    trades: List[Dict[str, Any]],
    initial_capital: float,
) -> Dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "Strategy": label,
            "Trades": 0,
            "Win Rate": 0.0,
            "Profit Factor": 0.0,
            "Avg R": 0.0,
            "Avg $/Trade": 0.0,
            "Net P&L": 0.0,
            "Return %": 0.0,
            "Max DD %": 0.0,
        }

    df_t = pd.DataFrame(trades).sort_values("exit_time")
    pnls = df_t["pnl"].to_numpy(dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]

    gross_profit = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
    pf = (gross_profit / gross_loss) if gross_loss > 0 else (99.99 if gross_profit > 0 else 0.0)
    win_rate = len(wins) / n
    net_pnl = float(pnls.sum())
    ret_pct = net_pnl / initial_capital
    avg_r = float(df_t["r_multiple"].mean())

    equity = initial_capital + np.cumsum(pnls)
    peak = np.maximum.accumulate(np.insert(equity, 0, initial_capital))[1:]
    dd = (peak - equity) / np.maximum(peak, 1e-9)
    max_dd = float(dd.max()) if len(dd) else 0.0

    return {
        "Strategy": label,
        "Trades": n,
        "Win Rate": win_rate,
        "Profit Factor": pf,
        "Avg R": avg_r,
        "Avg $/Trade": net_pnl / n,
        "Net P&L": net_pnl,
        "Return %": ret_pct,
        "Max DD %": max_dd,
    }


def run_single_config(
    label: str,
    mode: str,
    cfg: KuriskoConfig,
    tf_label: str,
    trading_dates: List[date],
    watchlists: Dict[date, List[str]],
    sentiment_map: Dict[Tuple[date, str], str],
    ind_map: Dict[str, pd.DataFrame],
    spy_ind: Optional[pd.DataFrame],
    initial_capital: float,
    min_bars_per_day: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    all_trades: List[Dict[str, Any]] = []
    equity = initial_capital

    for d in trading_dates:
        day_pnl = 0.0
        for sym in watchlists.get(d, []):
            df_ind = ind_map.get(sym)
            if df_ind is None or df_ind.empty:
                continue
            if int((df_ind.index.date == d).sum()) < min_bars_per_day:
                continue
            pol = sentiment_map.get((d, sym), "NEUTRAL")
            t_list, _ = simulate_ticker_session(
                ticker=sym,
                df_ind=df_ind,
                session_date=d,
                mode=mode,
                cfg=cfg,
                account_equity=equity,
                spy_ind=spy_ind,
                sentiment_polarity=pol,
            )
            for t in t_list:
                t["timeframe"] = tf_label
                t["suite"] = label
                t["sentiment"] = pol
            all_trades.extend(t_list)
            day_pnl += sum(t["pnl"] for t in t_list)
        equity += day_pnl

    return summarize_trades(label, all_trades, initial_capital), all_trades


def compute_spy_day_returns(spy_1m: pd.DataFrame, trading_dates: List[date]) -> Dict[str, float]:
    out = {}
    for d in trading_dates:
        sub = spy_1m[spy_1m.index.date == d]
        if not sub.empty:
            o = float(sub.iloc[0]["open"])
            c = float(sub.iloc[-1]["close"])
            out[str(d)] = (c - o) / o
    return out


def format_summary_table(df: pd.DataFrame) -> str:
    disp = df.copy()
    disp["Win Rate"] = disp["Win Rate"].map(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A")
    disp["Profit Factor"] = disp["Profit Factor"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "N/A")
    disp["Avg R"] = disp["Avg R"].map(lambda x: f"{x:+.3f}R" if pd.notna(x) else "N/A")
    disp["Avg $/Trade"] = disp["Avg $/Trade"].map(lambda x: f"${x:+,.2f}" if pd.notna(x) else "N/A")
    disp["Net P&L"] = disp["Net P&L"].map(lambda x: f"${x:+,.2f}")
    disp["Return %"] = disp["Return %"].map(lambda x: f"{x:+.2%}")
    disp["Max DD %"] = disp["Max DD %"].map(lambda x: f"{x:.2%}")
    return disp.to_string(index=False)


def main():
    parser = argparse.ArgumentParser(description="Kurisko V2 Multi-Regime OOS & Slippage Validation")
    parser.add_argument("--days", type=int, default=35, help="Total trading days (default: 35 = 30d OOS + 5d IS)")
    parser.add_argument("--is-days", type=int, default=5, help="Most recent N days treated as In-Sample (default: 5)")
    parser.add_argument("--top-n", type=int, default=12, help="Top news tickers per day (default: 12)")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Initial capital")
    parser.add_argument("--risk-dollars", type=float, default=250.0, help="Constant-dollar 1R risk per trade")
    args = parser.parse_args()

    print("=" * 114)
    print(f" JOHN KURISKO V2 — {args.days}-DAY MULTI-REGIME OOS VALIDATION & SLIPPAGE SWEEP (1R = ${args.risk_dollars:.0f} CONSTANT)")
    print("=" * 114)

    client = get_alpaca_client()
    now_dt = datetime.now() - timedelta(minutes=16)
    probe_start = now_dt - timedelta(days=int(args.days * 1.65) + 12)

    print("\n[1/5] Discovering trading sessions & SPY regime via Alpaca IEX...")
    ref_bars = fetch_alpaca_1m_bars(client, ["SPY", "QQQ"], probe_start, now_dt)
    all_dates = sorted(set(ref_bars["SPY"].index.date))
    trading_dates = all_dates[-args.days :]
    oos_dates = trading_dates[: -args.is_days] if args.days > args.is_days else trading_dates
    is_dates = trading_dates[-args.is_days :]

    spy_day_rets = compute_spy_day_returns(ref_bars["SPY"], trading_dates)
    green_days = sum(1 for r in spy_day_rets.values() if r >= 0)
    red_days = sum(1 for r in spy_day_rets.values() if r < 0)

    def _bm_ret(sym: str, d_list: List[date]) -> float:
        sub = ref_bars[sym][(ref_bars[sym].index.date >= d_list[0]) & (ref_bars[sym].index.date <= d_list[-1])]
        return (float(sub.iloc[-1]["close"]) - float(sub.iloc[0]["open"])) / float(sub.iloc[0]["open"]) if not sub.empty else 0.0

    print(f"      Full Window ({len(trading_dates)}d): {trading_dates[0]} -> {trading_dates[-1]} | Green SPY days: {green_days}, Red SPY days: {red_days}")
    print(f"      OOS Window  ({len(oos_dates)}d): {oos_dates[0]} -> {oos_dates[-1]} | SPY: {_bm_ret('SPY', oos_dates):+.2%}, QQQ: {_bm_ret('QQQ', oos_dates):+.2%}")
    print(f"      IS Window   ({len(is_dates)}d): {is_dates[0]} -> {is_dates[-1]} | SPY: {_bm_ret('SPY', is_dates):+.2%}, QQQ: {_bm_ret('QQQ', is_dates):+.2%}")

    print(f"\n[2/5] Querying MySQL `gotti.news` + `gotti.signals` (top-{args.top_n}/day + signals)...")
    watchlists, sentiment_map = fetch_daily_news_watchlists_and_sentiment(trading_dates, top_n_per_day=args.top_n)

    # Cap total unique symbols to most frequently appearing news/signal tickers if huge, to keep IEX fetch snappy
    from collections import Counter
    freq = Counter(t for tl in watchlists.values() for t in tl)
    # Keep all tickers that appear across the window (or top 260 most active if > 260)
    if len(freq) > 260:
        keep_set = {t for t, _ in freq.most_common(260)}
        watchlists = {d: [t for t in tl if t in keep_set] for d, tl in watchlists.items()}
    all_tickers = sorted({t for tl in watchlists.values() for t in tl})
    pos_cnt = sum(1 for v in sentiment_map.values() if v == "POSITIVE")
    neg_cnt = sum(1 for v in sentiment_map.values() if v == "NEGATIVE")
    print(f"      Unique news/signal tickers: {len(all_tickers)} | Signals polarity: {pos_cnt} POSITIVE, {neg_cnt} NEGATIVE")

    warmup_start = datetime.combine(trading_dates[0] - timedelta(days=5), datetime.min.time())
    print(f"\n[3/5] Fetching 1-minute bars from Alpaca IEX ({len(all_tickers)} tickers, warmup from {warmup_start.date()})...")
    bars_1m = fetch_alpaca_1m_bars(client, all_tickers, warmup_start, now_dt, batch_size=20)
    bars_1m.update(ref_bars)
    print(f"      Loaded 1m bars for {len(bars_1m)} tickers.")

    # ── PASS 1: CONSTANT-DOLLAR 1R SIZING ACROSS 1m / 2m / 3m (FULL + OOS/IS) ─
    print("\n[4/5] Running Constant-Dollar 1R=$250 V2 Suite across 1m, 2m, and 3m (Full + OOS vs IS)...")
    timeframes = [
        ("1m", "1min", 120, 80),
        ("2m", "2min", 90, 45),
        ("3m", "3min", 80, 30),
    ]

    ind_cache: Dict[str, Tuple[Dict[str, pd.DataFrame], pd.DataFrame]] = {}
    all_summary_rows = []
    all_trades_export: List[Dict[str, Any]] = []

    for tf_label, rule, min_total_bars, min_day_bars in timeframes:
        ind_map: Dict[str, pd.DataFrame] = {}
        for sym in all_tickers:
            df1 = bars_1m.get(sym)
            if df1 is None or len(df1) < 120:
                continue
            df_tf = resample_bars(df1, rule)
            if len(df_tf) >= min_total_bars:
                ind_map[sym] = compute_kurisko_indicators(df_tf, macro_k_smooth=10)
        spy_ind = compute_kurisko_indicators(resample_bars(bars_1m["SPY"], rule), macro_k_smooth=10)
        ind_cache[tf_label] = (ind_map, spy_ind)

        cfg_v2 = KuriskoConfig.v2(fixed_risk_dollars=args.risk_dollars, slippage_bps=2.0)

        tf_rows = []
        for label, mode in [
            (f"V2 {tf_label}: Super Signal (ADX<20)", "SUPER_SIGNAL"),
            (f"V2 {tf_label}: 20/20 Bull Flag (Strict+SPY)", "BULL_FLAG"),
            (f"V2 {tf_label}: Bear Flag (Strict+SPY+Neg)", "BEAR_FLAG"),
            (f"V2 {tf_label}: Combined Suite (Full {len(trading_dates)}d)", "COMBINED"),
        ]:
            row_sum, t_list = run_single_config(
                label, mode, cfg_v2, tf_label, trading_dates, watchlists,
                sentiment_map, ind_map, spy_ind, args.capital, min_day_bars
            )
            tf_rows.append(row_sum)
            if mode == "COMBINED":
                all_trades_export.extend(t_list)
                # OOS vs IS split from exact combined trade list
                oos_set = {str(d) for d in oos_dates}
                is_set = {str(d) for d in is_dates}
                oos_trades = [t for t in t_list if t["date"] in oos_set]
                is_trades = [t for t in t_list if t["date"] in is_set]
                oos_sum = summarize_trades(f"  -> OOS ({len(oos_dates)}d: {oos_dates[0]}..{oos_dates[-1]})", oos_trades, args.capital)
                is_sum = summarize_trades(f"  -> IS  ({len(is_dates)}d: {is_dates[0]}..{is_dates[-1]})", is_trades, args.capital)
                tf_rows.append(oos_sum)
                tf_rows.append(is_sum)

                oos_daily = oos_sum["Return %"] / max(len(oos_dates), 1)
                is_daily = is_sum["Return %"] / max(len(is_dates), 1)
                wfe = (oos_daily / is_daily) if abs(is_daily) > 1e-9 else np.nan

                # Bull-day vs Red-day regime attribution
                green_tr = [t for t in t_list if spy_day_rets.get(t["date"], 0.0) >= 0]
                red_tr = [t for t in t_list if spy_day_rets.get(t["date"], 0.0) < 0]

        tf_df = pd.DataFrame(tf_rows)
        all_summary_rows.append(tf_df.assign(Timeframe=tf_label))

        print("\n" + "=" * 114)
        print(f" TIMEFRAME: {tf_label.upper()} | CONSTANT 1R = ${args.risk_dollars:.0f} | 4 bps Round-Trip Slippage | WFE = {wfe:.2f}" if not np.isnan(wfe) else f" TIMEFRAME: {tf_label.upper()}")
        print("=" * 114)
        print(format_summary_table(tf_df))

        # Print Bull-Day vs Red-Day breakdown for Combined
        g_sum = summarize_trades("SPY Green Days", green_tr, args.capital)
        r_sum = summarize_trades("SPY Red Days", red_tr, args.capital)
        print(
            f"\n  Regime Split ({tf_label} Combined): "
            f"Green SPY Days ({green_days}d): {g_sum['Trades']} trades, WR {g_sum['Win Rate']:.1%}, PF {g_sum['Profit Factor']:.2f}, P&L ${g_sum['Net P&L']:+,.2f} | "
            f"Red SPY Days ({red_days}d): {r_sum['Trades']} trades, WR {r_sum['Win Rate']:.1%}, PF {r_sum['Profit Factor']:.2f}, P&L ${r_sum['Net P&L']:+,.2f}"
        )

    # ── PASS 2: ROUND-TRIP SLIPPAGE SENSITIVITY SWEEP (0, 3, 5, 10 bps RT) ───
    print("\n[5/5] Running Round-Trip Slippage Stress Test (0, 3, 5, 10 bps RT) on 1m V2...")
    ind_1m, spy_1m = ind_cache["1m"]
    slip_rows = []
    for rt_bps in [0.0, 3.0, 5.0, 10.0]:
        per_side_bps = rt_bps / 2.0
        cfg_s = KuriskoConfig.v2(fixed_risk_dollars=args.risk_dollars, slippage_bps=per_side_bps)
        for label, mode in [
            (f"1m V2 Combined ({rt_bps:.0f} bps RT)", "COMBINED"),
            (f"1m V2 Bull Flag ({rt_bps:.0f} bps RT)", "BULL_FLAG"),
        ]:
            s_row, _ = run_single_config(
                label, mode, cfg_s, "1m", trading_dates, watchlists,
                sentiment_map, ind_1m, spy_1m, args.capital, 80
            )
            slip_rows.append(s_row)

    slip_df = pd.DataFrame(slip_rows)
    print("\n" + "=" * 114)
    print(f" EXECUTION FRICTION STRESS TEST — 1M V2 ({len(trading_dates)} TRADING DAYS, 1R = ${args.risk_dollars:.0f})")
    print("=" * 114)
    print(format_summary_table(slip_df))

    # Save CSVs
    logs_dir = os.path.join(BASE_DIR, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    sum_csv = os.path.join(logs_dir, f"kurisko_v2_oos_{len(trading_dates)}d_summary_{trading_dates[0]}_to_{trading_dates[-1]}.csv")
    pd.concat(all_summary_rows, ignore_index=True).to_csv(sum_csv, index=False)

    slip_csv = os.path.join(logs_dir, f"kurisko_v2_slippage_sweep_{trading_dates[0]}_to_{trading_dates[-1]}.csv")
    slip_df.to_csv(slip_csv, index=False)

    trades_csv = os.path.join(logs_dir, f"kurisko_v2_oos_{len(trading_dates)}d_trades_{trading_dates[0]}_to_{trading_dates[-1]}.csv")
    if all_trades_export:
        pd.DataFrame(all_trades_export).to_csv(trades_csv, index=False)

    print(f"\n[OK] OOS summary saved to: {sum_csv}")
    print(f"[OK] Slippage sweep saved to: {slip_csv}")
    if all_trades_export:
        print(f"[OK] Trade log saved to: {trades_csv}")


if __name__ == "__main__":
    main()
