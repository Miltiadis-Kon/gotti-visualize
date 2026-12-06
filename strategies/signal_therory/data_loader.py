"""
Database & Multi-Timeframe Candle Loader for Signal Theory Backtesting
======================================================================
Queries the local MySQL `gotti` institutional LSEG warehouse (`candles`,
`candle_coverage`, `available_tickers`) to:
  1. Randomly sample N liquid US equities directly from the database.
  2. Build synchronized, split-verified multi-timeframe OHLCV DataFrames:
       - '5m' : Regular Trading Hours 5-minute candles
       - '1h' : Regular Trading Hours 1-hour candles
       - '4h' : Regular Trading Hours 4-hour candles
       - '1d' : 3+ Year Continuous Daily OHLCV (stitching 1-day + RTH 5-min daily aggregates)
       - '1w' : 3+ Year Weekly (W-FRI) OHLCV
       - '1m' : Optional Alpaca IEX 1-minute RTH candles
"""

from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pymysql
from dotenv import load_dotenv

from plots.mysql_candle_feed import candle_feed
from strategies.signal_therory.base import resample_ohlcv

load_dotenv()
for _env_p in ["E:/repos/gotti-visualize/.env", "E:/repos/gotti-backend/.env", ".env"]:
    if os.path.exists(_env_p):
        load_dotenv(_env_p)


def get_gotti_db_connection():
    return pymysql.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", os.getenv("DB_USERNAME", "root")),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", os.getenv("DB_DATABASE", "gotti")),
        connect_timeout=8,
    )


def sample_random_db_tickers(
    n: int = 5,
    seed: Optional[int] = None,
    min_5m_candles: int = 15_000,
    require_daily_history: bool = True,
) -> List[Dict[str, Any]]:
    """
    Selects `n` random US equity tickers from MySQL `gotti.candle_coverage` +
    `gotti.available_tickers` that possess deep institutional candle coverage.
    """
    conn = get_gotti_db_connection()
    try:
        cur = conn.cursor(pymysql.cursors.DictCursor)
        if require_daily_history:
            cur.execute(
                """
                SELECT
                    cc5.ticker,
                    a.name,
                    a.exchange,
                    a.sector,
                    cc5.candle_count AS candles_5m,
                    cc1d.candle_count AS candles_1d,
                    cc5.first_date AS start_5m,
                    cc5.last_date AS end_5m,
                    cc1d.first_date AS start_1d
                FROM candle_coverage cc5
                INNER JOIN available_tickers a ON cc5.ticker = a.ticker
                INNER JOIN candle_coverage cc1d
                    ON cc5.ticker = cc1d.ticker AND cc1d.timeframe = '1 day'
                WHERE cc5.timeframe = '5 min'
                  AND a.exchange IN ('NASDAQ', 'NYSE')
                  AND cc5.ticker REGEXP '^[A-Z]{1,5}$'
                  AND cc5.candle_count >= %s
                  AND cc1d.candle_count >= 200
                ORDER BY cc5.ticker ASC
                """,
                (int(min_5m_candles),),
            )
            pool = list(cur.fetchall())
        else:
            pool = []

        if len(pool) < n:
            cur.execute(
                """
                SELECT
                    cc5.ticker,
                    a.name,
                    a.exchange,
                    a.sector,
                    cc5.candle_count AS candles_5m,
                    0 AS candles_1d,
                    cc5.first_date AS start_5m,
                    cc5.last_date AS end_5m,
                    NULL AS start_1d
                FROM candle_coverage cc5
                INNER JOIN available_tickers a ON cc5.ticker = a.ticker
                WHERE cc5.timeframe = '5 min'
                  AND a.exchange IN ('NASDAQ', 'NYSE')
                  AND cc5.ticker REGEXP '^[A-Z]{1,5}$'
                  AND cc5.candle_count >= %s
                ORDER BY cc5.ticker ASC
                """,
                (int(min_5m_candles),),
            )
            pool = list(cur.fetchall())
    finally:
        conn.close()

    if not pool:
        raise RuntimeError("No qualifying tickers found in MySQL gotti.candle_coverage.")

    rng = random.Random(seed)
    k = min(int(n), len(pool))
    return rng.sample(pool, k)


def load_ticker_timeframes_from_db(
    ticker: str,
    intraday_5m_days: int = 90,
    swing_days: int = 260,
) -> Dict[str, pd.DataFrame]:
    """
    Loads all timeframe series ('5m', '1h', '4h', '1d', '1w') for `ticker`
    from MySQL `gotti.candles`:
      - '5m' : Recent `intraday_5m_days` of RTH 5-minute bars (scalping)
      - '1h' : Recent `swing_days` of RTH 1-hour bars (swing)
      - '4h' : Recent `swing_days` of RTH 4-hour bars (swing)
      - '1d' : Full 3+ year continuous daily bars (2023 -> 2026)
      - '1w' : Full 3+ year continuous weekly bars (W-FRI, 2023 -> 2026)
    """
    df_5m_all = candle_feed.get_candles_df(ticker, timeframe="5 min", rth_only=True)
    df_1d_hist = candle_feed.get_candles_df(ticker, timeframe="1 day", rth_only=False)

    if df_5m_all.empty and df_1d_hist.empty:
        raise ValueError(f"No candles found in MySQL gotti.candles for {ticker}")

    # Convert 5m index to America/New_York for clean RTH session alignment
    if not df_5m_all.empty:
        df_5m_ny = df_5m_all.copy()
        df_5m_ny.index = df_5m_ny.index.tz_convert("America/New_York")
        df_5m_ny = df_5m_ny.sort_index()
    else:
        df_5m_ny = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    # 1. Scalping 5m window (last `intraday_5m_days` calendar days for fast, realistic scalping eval)
    if not df_5m_ny.empty:
        cutoff_5m = df_5m_ny.index[-1] - pd.Timedelta(days=intraday_5m_days)
        df_5m = df_5m_ny[df_5m_ny.index >= cutoff_5m].copy()

        cutoff_swing = df_5m_ny.index[-1] - pd.Timedelta(days=swing_days)
        df_5m_swing = df_5m_ny[df_5m_ny.index >= cutoff_swing]
        df_1h = resample_ohlcv(df_5m_swing, "1h")
        df_4h = resample_ohlcv(df_5m_swing, "4h")
    else:
        df_5m = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df_1h = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df_4h = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    # 2. Stitch 1-day historical (2023-2025) + daily RTH aggregated 5-min (2025-2026)
    daily_parts: List[pd.DataFrame] = []
    if not df_1d_hist.empty:
        d1 = df_1d_hist[["open", "high", "low", "close", "volume"]].copy()
        d1.index = pd.to_datetime(d1.index.tz_convert("UTC").date)
        daily_parts.append(d1)

    if not df_5m_ny.empty:
        d2 = (
            df_5m_ny.resample("1D")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna(subset=["open", "close"])
        )
        d2.index = pd.to_datetime(d2.index.date)
        # Seam split-check if historical daily exists
        if daily_parts:
            prev_last = float(daily_parts[0]["close"].iloc[-1])
            next_first = float(d2["open"].iloc[0])
            if prev_last > 0 and next_first > 0:
                ratio = prev_last / next_first
                # If unadjusted split jump (>1.8x or <0.55x), rescale older history cleanly
                if ratio > 1.8 or ratio < 0.55:
                    for col in ["open", "high", "low", "close"]:
                        daily_parts[0][col] = daily_parts[0][col] / ratio
        daily_parts.append(d2)

    if daily_parts:
        df_1d = pd.concat(daily_parts).sort_index()
        df_1d = df_1d[~df_1d.index.duplicated(keep="last")]
        df_1d.index = pd.to_datetime(df_1d.index).tz_localize("America/New_York")
    else:
        df_1d = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df_1w = resample_ohlcv(df_1d, "1w") if not df_1d.empty else pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    return {
        "5m": df_5m,
        "1h": df_1h,
        "4h": df_4h,
        "1d": df_1d,
        "1w": df_1w,
    }


# ==============================================================================
# CACHED MACRO REFERENCE SERIES LOADER (NASDAQ + VXN/VIX)
# ==============================================================================

_MACRO_CACHE: Dict[str, Tuple[pd.Series, pd.Series]] = {}


def _normalize_yf_close(df_yf: pd.DataFrame) -> pd.Series:
    if df_yf is None or df_yf.empty:
        return pd.Series(dtype=float)
    work = df_yf.copy()
    if isinstance(work.columns, pd.MultiIndex):
        work.columns = work.columns.droplevel(1)
    cols = {str(c).lower(): c for c in work.columns}
    c_col = cols.get("close")
    if c_col is None:
        return pd.Series(dtype=float)
    s = work[c_col].astype(float).dropna()
    if s.index.tz is None:
        s.index = pd.to_datetime(s.index).tz_localize("America/New_York")
    else:
        s.index = s.index.tz_convert("America/New_York")
    return s[~s.index.duplicated(keep="last")].sort_index()


def load_macro_reference_series(timeframe: str = "5m") -> Tuple[pd.Series, pd.Series]:
    """
    Loads and caches synchronized (NASDAQ_close, VXN_or_VIX_close) reference series
    in America/New_York timezone for causal lead-lag cross-correlation:
      - NASDAQ ($N$): Local MySQL `gotti.candles` `QQQ` 5m + Yahoo `QQQ` / `^NDX` supplement
      - Volatility ($V$): CBOE Nasdaq-100 Volatility `^VXN` (preferred) + `^VIX` / Alpaca `VXX`
    """
    tf = timeframe.lower().strip()
    cache_key = "5m" if tf in ("1m", "5m", "5min", "5 min") else ("1h" if tf in ("1h", "4h") else "1d")
    if cache_key in _MACRO_CACHE:
        n_base, v_base = _MACRO_CACHE[cache_key]
        if tf == "4h":
            n_4h = n_base.resample("240min", origin="start_day", offset="30min").last().dropna()
            v_4h = v_base.resample("240min", origin="start_day", offset="30min").last().dropna()
            return n_4h, v_4h
        return n_base, v_base

    import yfinance as yf

    if cache_key == "5m":
        # 1. NASDAQ 5m: MySQL QQQ + recent 59d Yahoo QQQ
        qqq_db = candle_feed.get_candles_df("QQQ", timeframe="5 min", rth_only=True)
        n_parts: List[pd.Series] = []
        if not qqq_db.empty:
            s_db = qqq_db["close"].astype(float)
            s_db.index = s_db.index.tz_convert("America/New_York")
            n_parts.append(s_db)
        try:
            s_yf_q = _normalize_yf_close(yf.download("QQQ", period="59d", interval="5m", progress=False))
            if not s_yf_q.empty:
                n_parts.append(s_yf_q)
        except Exception:
            pass
        nasdaq_s = pd.concat(n_parts).sort_index() if n_parts else pd.Series(dtype=float)
        nasdaq_s = nasdaq_s[~nasdaq_s.index.duplicated(keep="last")]

        # 2. VXN / VIX 5m: Yahoo ^VXN (preferred) + ^VIX + Alpaca VXX 5m pre-60d history
        v_parts: List[pd.Series] = []
        s_vxn = pd.Series(dtype=float)
        try:
            s_vxn = _normalize_yf_close(yf.download("^VXN", period="59d", interval="5m", progress=False))
            if s_vxn.empty:
                s_vxn = _normalize_yf_close(yf.download("^VIX", period="59d", interval="5m", progress=False))
        except Exception:
            pass

        # Backfill earlier 5m dates via Alpaca VXX 5m if needed
        if not nasdaq_s.empty and (s_vxn.empty or s_vxn.index[0] > nasdaq_s.index[0] + pd.Timedelta(days=5)):
            try:
                from alpaca.data.historical import StockHistoricalDataClient
                from alpaca.data.requests import StockBarsRequest
                from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

                ak = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_PAPER")
                asec = os.getenv("ALPACA_API_SECRET") or os.getenv("APCA_API_SECRET_KEY_PAPER")
                if ak and asec:
                    client = StockHistoricalDataClient(ak, asec)
                    end_vxx = s_vxn.index[0].to_pydatetime() if not s_vxn.empty else nasdaq_s.index[-1].to_pydatetime()
                    start_vxx = max(nasdaq_s.index[0] - pd.Timedelta(days=5), end_vxx - pd.Timedelta(days=130)).to_pydatetime()
                    req = StockBarsRequest(
                        symbol_or_symbols=["VXX"],
                        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                        start=start_vxx,
                        end=end_vxx,
                        feed="iex",
                    )
                    vxx_df = client.get_stock_bars(req).df
                    if vxx_df is not None and not vxx_df.empty:
                        sub_v = vxx_df.xs("VXX", level="symbol")["close"].astype(float)
                        sub_v.index = sub_v.index.tz_convert("America/New_York") if sub_v.index.tz else sub_v.index.tz_localize("UTC").tz_convert("America/New_York")
                        if not s_vxn.empty and len(sub_v) > 0:
                            scale = float(s_vxn.iloc[0]) / max(float(sub_v.iloc[-1]), 1e-6)
                            sub_v = sub_v * scale
                        v_parts.append(sub_v)
            except Exception:
                pass

        if not s_vxn.empty:
            v_parts.append(s_vxn)
        vix_s = pd.concat(v_parts).sort_index() if v_parts else pd.Series(dtype=float)
        vix_s = vix_s[~vix_s.index.duplicated(keep="last")]

    elif cache_key == "1h":
        # 2 years of hourly ^NDX/QQQ and ^VXN/^VIX from Yahoo Finance + MySQL QQQ 1h
        qqq_db = candle_feed.get_candles_df("QQQ", timeframe="5 min", rth_only=True)
        n_parts = []
        if not qqq_db.empty:
            qqq_db.index = qqq_db.index.tz_convert("America/New_York")
            n_parts.append(resample_ohlcv(qqq_db, "1h")["close"])
        try:
            s_q1h = _normalize_yf_close(yf.download("QQQ", period="720d", interval="1h", progress=False))
            if not s_q1h.empty:
                n_parts.append(s_q1h)
        except Exception:
            pass
        nasdaq_s = pd.concat(n_parts).sort_index() if n_parts else pd.Series(dtype=float)
        nasdaq_s = nasdaq_s[~nasdaq_s.index.duplicated(keep="last")]

        vix_s = pd.Series(dtype=float)
        try:
            vix_s = _normalize_yf_close(yf.download("^VXN", period="720d", interval="1h", progress=False))
            if vix_s.empty:
                vix_s = _normalize_yf_close(yf.download("^VIX", period="720d", interval="1h", progress=False))
        except Exception:
            pass

    else:
        nasdaq_s = _normalize_yf_close(yf.download("QQQ", period="5y", interval="1d", progress=False))
        vix_s = _normalize_yf_close(yf.download("^VXN", period="5y", interval="1d", progress=False))
        if vix_s.empty:
            vix_s = _normalize_yf_close(yf.download("^VIX", period="5y", interval="1d", progress=False))

    _MACRO_CACHE[cache_key] = (nasdaq_s, vix_s)
    if tf == "4h":
        n_4h = nasdaq_s.resample("240min", origin="start_day", offset="30min").last().dropna()
        v_4h = vix_s.resample("240min", origin="start_day", offset="30min").last().dropna()
        return n_4h, v_4h
    return nasdaq_s, vix_s
