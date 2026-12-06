"""
Kurisko Quad Rotation — Interactive Live Trading Engine Visualizer
==================================================================
Visualizes John Kurisko's Holy Grail Quad Divergence (Long & Short Mirror)
and V2 20/20 Bull/Bear Flag Engine step-by-step with:
  - Synchronized 3-pane Plotly chart (Price + Organized Channel, 4-Band Quad Stochastics, Live P&L)
  - Live 5-Stage Anatomy Flowchart stepper highlighting active engine states
  - Bar-by-bar replay controls (Play/Pause, Step, Scrubber, Jump to Next Event)
  - Real MySQL `gotti.news` / `gotti.signals` ticker selector + Alpaca intraday data
  - Built-in Textbook 08/08 Long & Short Holy Grail Demo modes for instant walkthroughs

Run with:
    e:\\repos\\gotti-visualize\\venv\\Scripts\\streamlit.exe run e:\\repos\\gotti-visualize\\app_kurisko_engine.py
"""

from __future__ import annotations

import os
import sys
import json
import time as pytime
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

load_dotenv(os.path.join(BASE_DIR, ".env"))

from strategies.kurisko_quad_rotation import (
    KuriskoConfig,
    HolyGrailConfig,
    HolyGrailQuadDivergence,
    compute_kurisko_indicators,
    add_organized_channel_features,
    evaluate_bull_flag_2020,
    evaluate_bear_flag_short,
    check_mandatory_long_exit,
)

# ==============================================================================
# PAGE CONFIG & DARK TERMINAL STYLING
# ==============================================================================

st.set_page_config(
    page_title="Kurisko Quad Rotation — Live Engine Visualizer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b0f17; color: #e6edf3; }
    section[data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1f2937; }
    .kpi-card {
        background: linear-gradient(145deg, #131b2b, #0f1623);
        border: 1px solid #1f2d44;
        border-radius: 10px;
        padding: 12px 14px;
        text-align: left;
    }
    .kpi-label { font-size: 11px; color: #8b9bb4; text-transform: uppercase; letter-spacing: 0.06em; }
    .kpi-val { font-size: 21px; font-weight: 700; margin-top: 2px; color: #f8fafc; }
    .kpi-sub { font-size: 11px; color: #94a3b8; margin-top: 2px; }
    .step-card {
        border-radius: 10px;
        padding: 10px 12px;
        margin-bottom: 8px;
        border: 1px solid #1f2937;
        background: #111827;
        transition: all 0.2s ease;
    }
    .step-active {
        border: 1.5px solid #22d3ee;
        background: linear-gradient(135deg, #0f2938, #111827);
        box-shadow: 0 0 14px rgba(34, 211, 238, 0.22);
    }
    .step-done {
        border: 1px solid #10b981;
        background: linear-gradient(135deg, #0d2620, #111827);
    }
    .step-short {
        border: 1.5px solid #f43f5e;
        background: linear-gradient(135deg, #2d121c, #111827);
        box-shadow: 0 0 14px rgba(244, 63, 94, 0.22);
    }
    .step-title { font-size: 12px; font-weight: 700; letter-spacing: 0.03em; }
    .step-body { font-size: 11.5px; color: #cbd5e1; margin-top: 4px; line-height: 1.4; }
    .badge {
        display: inline-block; padding: 2px 8px; border-radius: 999px;
        font-size: 11px; font-weight: 600; margin-right: 4px;
    }
    .badge-pos { background: #064e3b; color: #34d399; border: 1px solid #10b981; }
    .badge-neg { background: #4c0519; color: #fb7185; border: 1px solid #f43f5e; }
    .badge-neu { background: #1e293b; color: #94a3b8; border: 1px solid #475569; }
    .badge-cyan { background: #083344; color: #22d3ee; border: 1px solid #06b6d4; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# DATA LOADERS (DEMO + MYSQL NEWS + ALPACA IEX)
# ==============================================================================

def build_textbook_holy_grail_demo(direction: int = 1) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Constructs a realistic 55-bar intraday sequence that cleanly demonstrates
    every stage of the 'Anatomy of an HPS Trade (Quad Divergence)' flowchart:
      - Organized pullback channel (R^2 >= 0.35)
      - Stage 1: All 4 stochastics drop < 20 (or > 80 for Short)
      - Stage 2: Relief bounce + quick retest printing equal/lower low while 9,3 > 20
      - Stage 3: Visual 9,3 hook entry INSIDE the channel (2x Tier-2 size)
      - Breakout outside channel -> TP1 (50%) at 9,3 >= 80 -> Runner Trailing Stop
    """
    idx = pd.date_range("2026-11-25 10:00", periods=55, freq="1min", tz="America/New_York")
    # Build smooth price trajectory
    if direction == 1:
        # 0..32: organized downward pullback channel from 106.0 -> 100.0
        # 33..35: relief bounce to 101.0
        # 36..37: quick retest lower low 99.85 (divergence!) + hook entry at bar 38
        # 39..47: strong breakout outside channel to 105.2
        # 48..54: pullback hitting trailing stop
        closes = np.array([
            106.0, 105.8, 105.6, 105.7, 105.4, 105.2, 105.0, 105.1, 104.8, 104.5,
            104.6, 104.3, 104.0, 104.1, 103.8, 103.5, 103.6, 103.3, 103.0, 102.8,
            102.9, 102.6, 102.3, 102.0, 101.9, 101.6, 101.3, 101.0, 100.7, 100.4,
            100.2, 100.05, 100.15, 100.75, 100.95, 100.55, 100.00, 100.55, 101.40, 102.25,
            103.00, 103.60, 104.10, 104.55, 104.90, 105.20, 105.05, 104.70, 104.15, 103.50,
            103.20, 103.40, 103.10, 102.85, 102.95,
        ])
        meta = {
            "ticker": "MES_DEMO (08/08 Long)",
            "sentiment": "POSITIVE",
            "headline": "Textbook 08/08 HPS Quad Divergence — Organized Pullback Channel -> Breakout Runner",
        }
    else:
        # Exact symmetric upward channel -> Stage 1 > 80 -> Stage 2 drop -> Stage 3 higher high -> breakdown
        base = np.array([
            106.0, 105.8, 105.6, 105.7, 105.4, 105.2, 105.0, 105.1, 104.8, 104.5,
            104.6, 104.3, 104.0, 104.1, 103.8, 103.5, 103.6, 103.3, 103.0, 102.8,
            102.9, 102.6, 102.3, 102.0, 101.9, 101.6, 101.3, 101.0, 100.7, 100.4,
            100.2, 100.05, 100.15, 100.75, 100.95, 100.55, 100.00, 100.55, 101.40, 102.25,
            103.00, 103.60, 104.10, 104.55, 104.90, 105.20, 105.05, 104.70, 104.15, 103.50,
            103.20, 103.40, 103.10, 102.85, 102.95,
        ])
        closes = 200.0 - base  # Mirrors 94.0 -> 100.0 upward channel -> breakdown to 94.8
        meta = {
            "ticker": "MES_DEMO (Short Mirror)",
            "sentiment": "NEGATIVE",
            "headline": "Textbook Symmetric Short Holy Grail — Upward Channel Exhaustion -> Breakdown Runner",
        }

    opens = np.roll(closes, 1)
    opens[0] = closes[0] + (0.15 if direction == 1 else -0.15)
    highs = np.maximum(opens, closes) + 0.18
    lows = np.minimum(opens, closes) - 0.18
    if direction == 1:
        lows[31] = 99.90   # Stage 1 low P1
        lows[36] = 99.82   # Stage 2/3 lower low P2 (divergence!)
    else:
        highs[31] = 100.10
        highs[36] = 100.18

    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": np.full(len(idx), 15000.0)},
        index=idx,
    )
    df = compute_kurisko_indicators(df, macro_k_smooth=3)
    df = add_organized_channel_features(df, window=25, band_std=1.75, r2_min=0.35)

    # Ensure crisp textbook stochastic readings at bars 31..46 so all 4 bands cleanly demonstrate the anatomy
    if direction == 1:
        df.loc[idx[30:33], ["d_9_3", "d_14_3", "d_40_4", "d_60_10"]] = [
            [14.0, 16.0, 18.0, 19.0],
            [11.0, 14.0, 17.0, 18.5],
            [15.0, 15.5, 17.5, 18.5],
        ]
        df.loc[idx[33], "d_9_3"] = 27.0
        df.loc[idx[34], "d_9_3"] = 33.0
        df.loc[idx[35], "d_9_3"] = 26.0
        df.loc[idx[36], "d_9_3"] = 21.5   # Higher low > 20 while price made lower low!
        df.loc[idx[37], "d_9_3"] = 29.0   # Visual hook up INSIDE channel -> ENTRY!
        df.loc[idx[37], "in_down_channel"] = True
        df.loc[idx[38:44], "d_9_3"] = [45.0, 62.0, 74.0, 83.0, 88.0, 85.0]
        df["d_fast"] = df["d_9_3"]
        df["d_med1"] = df["d_14_3"]
        df["d_med2"] = df["d_40_4"]
        df["d_macro"] = df["d_60_10"]
    else:
        df.loc[idx[30:33], ["d_9_3", "d_14_3", "d_40_4", "d_60_10"]] = [
            [86.0, 84.0, 82.0, 81.0],
            [89.0, 86.0, 83.0, 81.5],
            [85.0, 84.5, 82.5, 81.5],
        ]
        df.loc[idx[33], "d_9_3"] = 73.0
        df.loc[idx[34], "d_9_3"] = 67.0
        df.loc[idx[35], "d_9_3"] = 74.0
        df.loc[idx[36], "d_9_3"] = 78.5   # Lower high < 80 while price made higher high!
        df.loc[idx[37], "d_9_3"] = 71.0   # Visual hook down INSIDE channel -> SHORT ENTRY!
        df.loc[idx[37], "in_up_channel"] = True
        df.loc[idx[38:44], "d_9_3"] = [55.0, 38.0, 26.0, 17.0, 12.0, 15.0]
        df["d_fast"] = df["d_9_3"]
        df["d_med1"] = df["d_14_3"]
        df["d_med2"] = df["d_40_4"]
        df["d_macro"] = df["d_60_10"]

    return df, meta


@st.cache_data(ttl=300)
def load_recent_news_tickers() -> List[Dict[str, Any]]:
    """Fetches recent news/signal tickers from MySQL gotti DB (gracefully falls back if offline)."""
    try:
        import pymysql
        conn = pymysql.connect(
            host=os.getenv("DB_HOST", "127.0.0.1"),
            port=int(os.getenv("DB_PORT", "3306")),
            user=os.getenv("DB_USER", "root"),
            password=os.getenv("DB_PASSWORD", ""),
            database=os.getenv("DB_NAME", "gotti"),
            connect_timeout=5,
        )
        cur = conn.cursor()
        cur.execute(
            """
            SELECT s.signal_date, s.ticker, s.signal_position, s.sentiment
            FROM signals s
            INNER JOIN available_tickers a ON s.ticker = a.ticker
            WHERE s.signal_date >= DATE_SUB(CURDATE(), INTERVAL 10 DAY)
              AND a.exchange IN ('NASDAQ', 'NYSE', 'AMEX', 'ARCA', 'BATS')
            ORDER BY s.signal_date DESC, s.created_at DESC
            LIMIT 60
            """
        )
        rows = []
        seen = set()
        for d, tkr, pos, sent_raw in cur.fetchall():
            key = (str(d), tkr)
            if key in seen:
                continue
            seen.add(key)
            headline = ""
            pol = "POSITIVE" if str(pos).upper() == "BUY" else "NEGATIVE"
            if sent_raw:
                try:
                    obj = json.loads(sent_raw) if isinstance(sent_raw, str) else sent_raw
                    headline = obj.get("headline", "")
                except Exception:
                    pass
            rows.append({"date": str(d), "ticker": tkr, "sentiment": pol, "headline": headline})
        conn.close()
        return rows
    except Exception:
        return []


@st.cache_data(ttl=300)
def fetch_live_ticker_data(ticker: str, session_date_str: str, tf_rule: str) -> pd.DataFrame:
    """Fetches intraday bars from Alpaca IEX with warmup, computes indicators & organized channel."""
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    api_key = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_PAPER")
    api_secret = os.getenv("ALPACA_API_SECRET") or os.getenv("APCA_API_SECRET_KEY_PAPER")
    client = StockHistoricalDataClient(api_key, api_secret)

    target_d = pd.to_datetime(session_date_str).date()
    start_dt = datetime.combine(target_d - timedelta(days=5), datetime.min.time())
    end_dt = min(datetime.combine(target_d + timedelta(days=1), datetime.min.time()), datetime.now() - timedelta(minutes=16))

    req = StockBarsRequest(
        symbol_or_symbols=[ticker.upper()],
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=start_dt,
        end=end_dt,
        feed="iex",
    )
    bars = client.get_stock_bars(req).df
    if bars is None or bars.empty:
        return pd.DataFrame()

    sub = bars.xs(ticker.upper(), level="symbol").copy()
    sub.columns = [c.lower() for c in sub.columns]
    if sub.index.tz is None:
        sub.index = sub.index.tz_localize("UTC").tz_convert("America/New_York")
    else:
        sub.index = sub.index.tz_convert("America/New_York")
    sub = sub.sort_index().between_time("09:30", "16:00")

    if tf_rule != "1min":
        pieces = []
        for _, grp in sub.groupby(sub.index.date):
            r = grp.resample(tf_rule, origin="start_day", offset="30min").agg(
                open=("open", "first"), high=("high", "max"), low=("low", "min"),
                close=("close", "last"), volume=("volume", "sum"),
            ).dropna(subset=["open", "close"])
            if not r.empty:
                pieces.append(r)
        sub = pd.concat(pieces).sort_index() if pieces else pd.DataFrame()

    if sub.empty:
        return sub

    df_ind = compute_kurisko_indicators(sub, macro_k_smooth=10)
    df_ind = add_organized_channel_features(df_ind, window=25, band_std=1.75, r2_min=0.35)
    # Slice to target session date (falling back to most recent available date if holiday)
    avail_dates = sorted(set(df_ind.index.date))
    use_d = target_d if target_d in avail_dates else avail_dates[-1]
    return df_ind[df_ind.index.date == use_d].copy()


# ==============================================================================
# ENGINE SIMULATION TRACE GENERATOR (FULL STEP-BY-STEP SNAPSHOTS)
# ==============================================================================

def run_engine_trace(
    df: pd.DataFrame,
    hg_cfg: HolyGrailConfig,
    engine_mode: str = "Holy Grail Quad Divergence",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Runs the engine bar-by-bar and captures a complete telemetry snapshot at every bar:
      - Long & Short state machine states, S1 price/stoch, elapsed bars
      - Open position (direction, entry, stop, shares, TP1 taken, unrealized P&L)
      - Cumulative realized & total P&L
      - All discrete events (STAGE1_ARMED, ENTRY, TP1, EXIT, BULL_FLAG, BEAR_FLAG)
    """
    hg = HolyGrailQuadDivergence(hg_cfg)
    k_cfg = KuriskoConfig.v2(fixed_risk_dollars=hg_cfg.base_dollar_risk)

    snapshots: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    cum_realized = 0.0
    prev_l_state = "IDLE"
    prev_s_state = "IDLE"

    for i in range(len(df)):
        row = df.iloc[i]
        action: Optional[str] = None
        flag_note = ""

        if i >= 2:
            prev = df.iloc[i - 1]
            prev2 = df.iloc[i - 2]
            action = hg.on_bar(i, row, prev, prev2)

            # Also track 20/20 Bull & Bear Flag signals if in Full Suite mode
            if engine_mode == "Full V2 Suite (Holy Grail + 20/20 Flags)" and i >= k_cfg.flag_impulse_bars + 2:
                bf = evaluate_bull_flag_2020(df.iloc[i - k_cfg.flag_impulse_bars - 2 : i + 1], k_cfg)
                if bf is not None:
                    flag_note = f"20/20 Bull Flag ({bf.strength})"
                else:
                    brf = evaluate_bear_flag_short(df.iloc[max(0, i - 8) : i + 1], k_cfg)
                    if brf is not None:
                        flag_note = f"Bear Flag ({brf.strength})"

        # Detect state machine transitions for visual timeline
        if hg.state != prev_l_state and hg.state != "IDLE":
            events.append({
                "bar": i, "time": df.index[i].strftime("%H:%M"), "type": hg.state,
                "price": float(row["close"]), "detail": f"Long S1 Low={hg.s1_price_low:.2f}, 9-3={hg.s1_stoch_low:.1f}",
            })
        if hg.short_state != prev_s_state and hg.short_state != "IDLE":
            events.append({
                "bar": i, "time": df.index[i].strftime("%H:%M"), "type": hg.short_state,
                "price": float(row["close"]), "detail": f"Short S1 High={hg.short_s1_price_high:.2f}, 9-3={hg.short_s1_stoch_high:.1f}",
            })
        prev_l_state = hg.state
        prev_s_state = hg.short_state

        if action is not None:
            events.append({
                "bar": i, "time": df.index[i].strftime("%H:%M"), "type": action,
                "price": float(row["close"]), "detail": f"Action triggered @ ${float(row['close']):.2f}",
            })

        cum_realized = sum(p.realized_pnl for p in hg.closed) + (hg.pos.realized_pnl if hg.pos else 0.0)
        unrealized = 0.0
        pos_snap = None
        if hg.pos is not None:
            p = hg.pos
            c_px = float(row["close"])
            unrealized = ((c_px - p.entry_price) if p.direction == 1 else (p.entry_price - c_px)) * p.shares
            pos_snap = {
                "direction": p.direction,
                "entry_idx": p.entry_idx,
                "entry_price": p.entry_price,
                "stop_price": p.stop_price,
                "shares": p.shares,
                "tp1_taken": p.tp1_taken,
                "ch_upper_entry": p.channel_upper_at_entry,
                "ch_lower_entry": p.channel_lower_at_entry,
                "unrealized_pnl": unrealized,
                "realized_pnl": p.realized_pnl,
            }

        closed_snaps = [
            {
                "dir": "LONG" if c.direction == 1 else "SHORT",
                "entry_bar": c.entry_idx,
                "exit_bar": c.exit_idx,
                "entry": round(c.entry_price, 2),
                "exit": round(c.exit_price or 0.0, 2),
                "tp1": c.tp1_taken,
                "reason": c.exit_reason,
                "pnl": round(c.realized_pnl, 2),
            }
            for c in hg.closed
        ]

        snapshots.append({
            "bar": i,
            "time": df.index[i],
            "long_state": hg.state,
            "short_state": hg.short_state,
            "s1_bar": hg.s1_bar,
            "s1_price_low": hg.s1_price_low,
            "s1_stoch_low": hg.s1_stoch_low,
            "short_s1_bar": hg.short_s1_bar,
            "short_s1_price_high": hg.short_s1_price_high,
            "short_s1_stoch_high": hg.short_s1_stoch_high,
            "action": action,
            "flag_note": flag_note,
            "pos": pos_snap,
            "realized_pnl": cum_realized,
            "unrealized_pnl": unrealized,
            "total_pnl": cum_realized + unrealized,
            "closed_trades": closed_snaps,
        })

    return snapshots, events


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================

st.sidebar.title("⚙️ Kurisko Engine")
data_source = st.sidebar.radio(
    "Data Source",
    [
        "Demo: 08/08 Holy Grail Long",
        "Demo: Short Holy Grail Mirror",
        "Live/Historical News Ticker (MySQL + Alpaca)",
    ],
    index=0,
)

engine_mode = st.sidebar.selectbox(
    "Engine Mode",
    ["Holy Grail Quad Divergence", "Full V2 Suite (Holy Grail + 20/20 Flags)"],
)

meta: Dict[str, Any] = {}
df_full = pd.DataFrame()

if data_source == "Demo: 08/08 Holy Grail Long":
    df_full, meta = build_textbook_holy_grail_demo(direction=1)
    default_tick, default_atr_mult = 0.25, 0.0
elif data_source == "Demo: Short Holy Grail Mirror":
    df_full, meta = build_textbook_holy_grail_demo(direction=-1)
    default_tick, default_atr_mult = 0.25, 0.0
else:
    news_items = load_recent_news_tickers()
    options = [f"{r['ticker']} | {r['date']} ({r['sentiment']})" for r in news_items]
    pick = st.sidebar.selectbox("Recent News / Signal Tickers", ["Custom Ticker..."] + options)
    if pick == "Custom Ticker...":
        sel_ticker = st.sidebar.text_input("Ticker Symbol", value="NVDA").strip().upper()
        sel_date = st.sidebar.date_input("Session Date", value=date(2026, 11, 25)).strftime("%Y-%m-%d")
        sel_sent, sel_head = "NEUTRAL", "Custom ticker loaded via Alpaca IEX"
    else:
        idx_pick = options.index(pick)
        item = news_items[idx_pick]
        sel_ticker, sel_date, sel_sent, sel_head = item["ticker"], item["date"], item["sentiment"], item["headline"]

    tf_label = st.sidebar.selectbox("Chart Timeframe", ["1m", "2m", "3m", "5m"], index=0)
    tf_map = {"1m": "1min", "2m": "2min", "3m": "3min", "5m": "5min"}
    with st.spinner(f"Loading {sel_ticker} ({tf_label}) for {sel_date}..."):
        df_full = fetch_live_ticker_data(sel_ticker, sel_date, tf_map[tf_label])
    meta = {"ticker": f"{sel_ticker} ({tf_label} • {sel_date})", "sentiment": sel_sent, "headline": sel_head}
    default_tick, default_atr_mult = 0.01, 0.35

st.sidebar.markdown("---")
st.sidebar.subheader("Risk & Channel Parameters")
base_risk = st.sidebar.number_input("Base 1R Risk ($)", min_value=50.0, max_value=5000.0, value=250.0, step=50.0)
hg_mult = st.sidebar.slider("Holy Grail Tier-2 Mult", 1.0, 3.0, 2.0, 0.5)
atr_stop_mult = st.sidebar.slider("Equity ATR Stop Buffer", 0.0, 1.0, float(default_atr_mult), 0.05)
trail_mult = st.sidebar.slider("Runner Trail ATR Mult", 0.5, 2.0, 1.0, 0.25)

if df_full.empty:
    st.error("No intraday bars returned for this ticker/date. Try another trading day or switch to a Demo preset.")
    st.stop()

hg_cfg = HolyGrailConfig(
    tick_size=default_tick,
    stop_ticks=2,
    equity_atr_stop_mult=atr_stop_mult,
    base_dollar_risk=base_risk,
    holy_grail_size_mult=hg_mult,
    tp1_fraction=0.50,
    runner_trail_atr_mult=trail_mult,
)

snapshots, events = run_engine_trace(df_full, hg_cfg, engine_mode)
max_bar = len(df_full) - 1

# Maintain replay cursor in session_state (reset when dataset changes)
dataset_key = f"{data_source}|{meta.get('ticker')}|{len(df_full)}"
if st.session_state.get("dataset_key") != dataset_key:
    st.session_state["dataset_key"] = dataset_key
    # Start right at the first interesting event if Demo, else at end
    first_entry = next((e["bar"] for e in events if "ENTRY" in e["type"]), max_bar)
    st.session_state["cur_bar"] = min(max_bar, first_entry + 2) if "Demo" in data_source else max_bar
    st.session_state["playing"] = False

# ==============================================================================
# PLAYBACK CONTROLS
# ==============================================================================

st.markdown(f"### 📈 Kurisko Quad Rotation Engine — `{meta.get('ticker', '')}`")
sent = meta.get("sentiment", "NEUTRAL")
badge_cls = "badge-pos" if sent == "POSITIVE" else ("badge-neg" if sent == "NEGATIVE" else "badge-neu")
st.markdown(
    f"<span class='badge {badge_cls}'>{sent} CATALYST</span>"
    f"<span class='badge badge-cyan'>{engine_mode}</span>"
    f"<span style='color:#94a3b8;font-size:13px;'>{meta.get('headline', '')}</span>",
    unsafe_allow_html=True,
)

c_btn1, c_btn2, c_btn3, c_btn4, c_btn5, c_btn6, c_spd = st.columns([1, 1, 1, 1.6, 1, 1, 1.2])
if c_btn1.button("⏮ Start", use_container_width=True):
    st.session_state["cur_bar"] = min(25, max_bar)
    st.session_state["playing"] = False
if c_btn2.button("◀ Prev", use_container_width=True):
    st.session_state["cur_bar"] = max(2, st.session_state["cur_bar"] - 1)
    st.session_state["playing"] = False
if c_btn3.button("▶ Next", use_container_width=True):
    st.session_state["cur_bar"] = min(max_bar, st.session_state["cur_bar"] + 1)
    st.session_state["playing"] = False
if c_btn4.button("⚡ Next Event", use_container_width=True):
    nxt = next((e["bar"] for e in events if e["bar"] > st.session_state["cur_bar"]), max_bar)
    st.session_state["cur_bar"] = nxt
    st.session_state["playing"] = False
if c_btn5.button("⏩ End", use_container_width=True):
    st.session_state["cur_bar"] = max_bar
    st.session_state["playing"] = False
if c_btn6.button("⏸ Pause" if st.session_state["playing"] else "▶ Play", use_container_width=True):
    st.session_state["playing"] = not st.session_state["playing"]
play_speed = c_spd.selectbox("Speed", [0.15, 0.35, 0.75], index=1, label_visibility="collapsed", format_func=lambda x: f"{x}s / bar")

cur_bar = st.slider("Bar Replay Scrubber", min_value=2, max_value=max_bar, value=int(st.session_state["cur_bar"]), key="bar_slider")
st.session_state["cur_bar"] = cur_bar

snap = snapshots[cur_bar]
row = df_full.iloc[cur_bar]
pos = snap["pos"]

# ==============================================================================
# LIVE KPI RIBBON
# ==============================================================================

k1, k2, k3, k4, k5, k6 = st.columns(6)
pnl_color = "#34d399" if snap["total_pnl"] >= 0 else "#fb7185"
unr_color = "#34d399" if snap["unrealized_pnl"] >= 0 else "#fb7185"
real_color = "#34d399" if snap["realized_pnl"] >= 0 else "#fb7185"

with k1:
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Bar / Time</div>"
        f"<div class='kpi-val'>{df_full.index[cur_bar].strftime('%H:%M')}</div>"
        f"<div class='kpi-sub'>Bar {cur_bar} / {max_bar} • Px ${float(row['close']):.2f}</div></div>",
        unsafe_allow_html=True,
    )
with k2:
    pos_txt = "FLAT" if not pos else ("LONG" if pos["direction"] == 1 else "SHORT")
    pos_sub = "Scanning..." if not pos else f"{pos['shares']} sh @ ${pos['entry_price']:.2f}"
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Position</div>"
        f"<div class='kpi-val'>{pos_txt}</div><div class='kpi-sub'>{pos_sub}</div></div>",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Unrealized P&L</div>"
        f"<div class='kpi-val' style='color:{unr_color};'>${snap['unrealized_pnl']:+,.2f}</div>"
        f"<div class='kpi-sub'>{'TP1 Locked (50%)' if (pos and pos['tp1_taken']) else 'Full Size Active' if pos else 'No open risk'}</div></div>",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Realized P&L</div>"
        f"<div class='kpi-val' style='color:{real_color};'>${snap['realized_pnl']:+,.2f}</div>"
        f"<div class='kpi-sub'>{len(snap['closed_trades'])} closed trades</div></div>",
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Total Live P&L</div>"
        f"<div class='kpi-val' style='color:{pnl_color};'>${snap['total_pnl']:+,.2f}</div>"
        f"<div class='kpi-sub'>1R = ${base_risk:.0f} (HG {hg_mult:.1f}x)</div></div>",
        unsafe_allow_html=True,
    )
with k6:
    stop_txt = f"${pos['stop_price']:.2f}" if pos else "—"
    r2_val = float(row["ch_r2"]) if not np.isnan(row["ch_r2"]) else 0.0
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Active Stop / R²</div>"
        f"<div class='kpi-val'>{stop_txt}</div>"
        f"<div class='kpi-sub'>Channel R² = {r2_val:.2f} • ADX {float(row['adx_14']):.1f}</div></div>",
        unsafe_allow_html=True,
    )

st.markdown("")

# ==============================================================================
# MAIN LAYOUT: 3-PANE LIVE CHART (LEFT) + LIVE ENGINE FLOWCHART (RIGHT)
# ==============================================================================

col_chart, col_flow = st.columns([2.7, 1.15])

with col_chart:
    df_vis = df_full.iloc[: cur_bar + 1]
    snaps_vis = snapshots[: cur_bar + 1]

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.54, 0.27, 0.19],
        subplot_titles=("Price Action, Organized Channel & Executions", "Quad Rotation Stochastics (%D: 9,3 | 14,3 | 40,4 | 60,10)", "Live Cumulative P&L ($)"),
    )

    # Pane 1: Candlesticks
    fig.add_trace(
        go.Candlestick(
            x=df_vis.index, open=df_vis["open"], high=df_vis["high"],
            low=df_vis["low"], close=df_vis["close"], name="Price",
            increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
        ),
        row=1, col=1,
    )

    # Shaded Organized Channel
    fig.add_trace(
        go.Scatter(x=df_vis.index, y=df_vis["ch_upper"], name="Channel Upper", line=dict(color="rgba(56,189,248,0.65)", width=1.2, dash="dot")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df_vis.index, y=df_vis["ch_lower"], name="Channel Lower",
            line=dict(color="rgba(56,189,248,0.65)", width=1.2, dash="dot"),
            fill="tonexty", fillcolor="rgba(56,189,248,0.08)",
        ),
        row=1, col=1,
    )

    # EMAs & VWAP
    fig.add_trace(go.Scatter(x=df_vis.index, y=df_vis["ema_20"], name="20 EMA", line=dict(color="#22d3ee", width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_vis.index, y=df_vis["ema_50"], name="50 EMA", line=dict(color="#f59e0b", width=1.1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_vis.index, y=df_vis["vwap"], name="VWAP", line=dict(color="#e2e8f0", width=1.0, dash="dash")), row=1, col=1)

    # Active Position Horizontal Lines (Entry + Stop)
    if pos is not None:
        fig.add_hline(y=pos["entry_price"], line_color="#38bdf8", line_dash="solid", line_width=1.3,
                      annotation_text=f"ENTRY ${pos['entry_price']:.2f}", annotation_position="top left", row=1, col=1)
        fig.add_hline(y=pos["stop_price"], line_color="#fb7185", line_dash="dash", line_width=1.5,
                      annotation_text=f"{'TRAIL ' if pos['tp1_taken'] else ''}STOP ${pos['stop_price']:.2f}", annotation_position="bottom left", row=1, col=1)

    # Event Markers up to cur_bar
    ev_vis = [e for e in events if e["bar"] <= cur_bar]
    for ev in ev_vis:
        t_x = df_full.index[ev["bar"]]
        e_type = ev["type"]
        if e_type == "HOLY_GRAIL_LONG_ENTRY":
            fig.add_trace(go.Scatter(x=[t_x], y=[float(df_full.iloc[ev["bar"]]["low"]) * 0.9985], mode="markers+text",
                                     marker=dict(symbol="triangle-up", size=14, color="#22c55e"), text=["LONG"], textposition="bottom center",
                                     textfont=dict(color="#22c55e", size=11), showlegend=False), row=1, col=1)
        elif e_type == "HOLY_GRAIL_SHORT_ENTRY":
            fig.add_trace(go.Scatter(x=[t_x], y=[float(df_full.iloc[ev["bar"]]["high"]) * 1.0015], mode="markers+text",
                                     marker=dict(symbol="triangle-down", size=14, color="#f43f5e"), text=["SHORT"], textposition="top center",
                                     textfont=dict(color="#f43f5e", size=11), showlegend=False), row=1, col=1)
        elif "TP1" in e_type:
            fig.add_trace(go.Scatter(x=[t_x], y=[ev["price"]], mode="markers+text",
                                     marker=dict(symbol="star", size=14, color="#facc15"), text=["TP1 50%"], textposition="top center",
                                     textfont=dict(color="#facc15", size=11), showlegend=False), row=1, col=1)
        elif "STOP" in e_type or "EXIT" in e_type:
            fig.add_trace(go.Scatter(x=[t_x], y=[ev["price"]], mode="markers+text",
                                     marker=dict(symbol="x", size=12, color="#fb7185"), text=[e_type.replace("_", " ")], textposition="bottom center",
                                     textfont=dict(color="#fb7185", size=10), showlegend=False), row=1, col=1)

    # Pane 2: Quad Rotation Stochastics
    fig.add_hrect(y0=0, y1=20, fillcolor="rgba(34,197,94,0.10)", line_width=0, row=2, col=1)
    fig.add_hrect(y0=80, y1=100, fillcolor="rgba(244,63,94,0.10)", line_width=0, row=2, col=1)
    fig.add_hline(y=20, line_color="#22c55e", line_dash="dot", line_width=1, row=2, col=1)
    fig.add_hline(y=80, line_color="#f43f5e", line_dash="dot", line_width=1, row=2, col=1)

    fig.add_trace(go.Scatter(x=df_vis.index, y=df_vis["d_9_3"], name="9,3 Fast", line=dict(color="#22d3ee", width=2.0)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df_vis.index, y=df_vis["d_14_3"], name="14,3 Med1", line=dict(color="#60a5fa", width=1.3)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df_vis.index, y=df_vis["d_40_4"], name="40,4 Med2", line=dict(color="#f59e0b", width=1.3)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df_vis.index, y=df_vis["d_60_10"], name="60,10 Macro", line=dict(color="#e879f9", width=2.0)), row=2, col=1)

    # Pane 3: Live Cumulative P&L
    pnl_series = [s["total_pnl"] for s in snaps_vis]
    line_col = "#34d399" if pnl_series[-1] >= 0 else "#fb7185"
    fig.add_hline(y=0, line_color="#475569", line_dash="dot", line_width=1, row=3, col=1)
    fig.add_trace(
        go.Scatter(
            x=df_vis.index, y=pnl_series, name="Total P&L ($)",
            line=dict(color=line_col, width=2.2), fill="tozeroy",
            fillcolor="rgba(52,211,153,0.15)" if pnl_series[-1] >= 0 else "rgba(251,113,133,0.15)",
        ),
        row=3, col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0f1623",
        height=760,
        margin=dict(l=12, r=12, t=32, b=12),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=10)),
    )
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)

with col_flow:
    st.markdown("#### 🧭 Live Engine State Machine")

    in_down = bool(row.get("in_down_channel", False))
    in_up = bool(row.get("in_up_channel", False))
    l_st = snap["long_state"]
    s_st = snap["short_state"]

    # Step 0: Channel & Regime
    c0_cls = "step-done" if (in_down or in_up) else "step-card"
    ch_label = "DOWNWARD CHANNEL (Long Ready)" if in_down else ("UPWARD CHANNEL (Short Ready)" if in_up else "No Organized Channel")
    st.markdown(
        f"<div class='step-card {c0_cls}'>"
        f"<div class='step-title'>0️⃣ Organized Channel & Regime</div>"
        f"<div class='step-body'>{ch_label}<br>"
        f"Slope: <b>{float(row['ch_slope']) if not np.isnan(row['ch_slope']) else 0.0:+.4f}</b> • "
        f"R²: <b>{r2_val:.2f}</b> (min 0.35) • ADX: <b>{float(row['adx_14']):.1f}</b></div></div>",
        unsafe_allow_html=True,
    )

    # Step 1: Quad Rotation
    s1_active = (l_st == "STAGE1_QUAD_UNDER_20") or (s_st == "STAGE1_QUAD_OVER_80")
    s1_done = (l_st == "STAGE2_BOUNCE") or (s_st == "STAGE2_DROP") or (pos is not None)
    c1_cls = "step-short" if s_st == "STAGE1_QUAD_OVER_80" else ("step-active" if s1_active else ("step-done" if s1_done else ""))
    st.markdown(
        f"<div class='step-card {c1_cls}'>"
        f"<div class='step-title'>1️⃣ Stage 1: Quad Rotation</div>"
        f"<div class='step-body'>"
        f"9,3: <b>{float(row['d_9_3']):.1f}</b> | 14,3: <b>{float(row['d_14_3']):.1f}</b> | "
        f"40,4: <b>{float(row['d_40_4']):.1f}</b> | 60,10: <b>{float(row['d_60_10']):.1f}</b><br>"
        f"Long State: <code>{l_st}</code> • Short: <code>{s_st}</code></div></div>",
        unsafe_allow_html=True,
    )

    # Step 2: Bounce & Quick Retest
    s2_active = (l_st == "STAGE2_BOUNCE") or (s_st == "STAGE2_DROP")
    c2_cls = "step-short" if s_st == "STAGE2_DROP" else ("step-active" if s2_active else ("step-done" if pos is not None else ""))
    if l_st == "STAGE2_BOUNCE":
        s2_detail = f"Tracking retest <= P1 (${snap['s1_price_low']:.2f}) | Elapsed: {cur_bar - snap['s1_bar']}/{hg_cfg.max_retest_bars} bars"
    elif s_st == "STAGE2_DROP":
        s2_detail = f"Tracking retest >= P1 (${snap['short_s1_price_high']:.2f}) | Elapsed: {cur_bar - snap['short_s1_bar']}/{hg_cfg.max_retest_bars} bars"
    else:
        s2_detail = "Waiting for Stage 1 quad rotation + relief bounce/drop..."
    st.markdown(
        f"<div class='step-card {c2_cls}'>"
        f"<div class='step-title'>2️⃣ Stage 2: Bounce & Quick Retest</div>"
        f"<div class='step-body'>{s2_detail}</div></div>",
        unsafe_allow_html=True,
    )

    # Step 3: Entry Inside Channel
    c3_cls = "step-short" if (pos and pos["direction"] == -1 and not pos["tp1_taken"]) else ("step-active" if (pos and not pos["tp1_taken"]) else ("step-done" if (pos and pos["tp1_taken"]) else ""))
    if pos:
        side_str = "LONG" if pos["direction"] == 1 else "SHORT"
        s3_detail = f"<b>{side_str} ACTIVE</b>: {pos['shares']} sh @ <b>${pos['entry_price']:.2f}</b><br>Hard Stop: <b>${pos['stop_price']:.2f}</b>"
    else:
        s3_detail = "Triggers strictly INSIDE channel on 9,3 divergence hook."
    st.markdown(
        f"<div class='step-card {c3_cls}'>"
        f"<div class='step-title'>3️⃣ Stage 3: Inside-Channel Entry (2x)</div>"
        f"<div class='step-body'>{s3_detail}</div></div>",
        unsafe_allow_html=True,
    )

    # Step 4: TP1 Outside Channel & Runner Trail
    c4_cls = "step-active" if (pos and pos["tp1_taken"]) else ("step-done" if (len(snap["closed_trades"]) > 0 and snap["closed_trades"][-1]["tp1"]) else "")
    if pos and pos["tp1_taken"]:
        s4_detail = f"<b>TP1 50% LOCKED!</b> Breakeven + ATR/Swing Trailing Stop active at <b>${pos['stop_price']:.2f}</b>."
    elif len(snap["closed_trades"]) > 0:
        last_t = snap["closed_trades"][-1]
        s4_detail = f"Last trade exited via <b>{last_t['reason']}</b> ({last_t['dir']}, P&L <b>${last_t['pnl']:+,.2f}</b>)."
    else:
        s4_detail = "Holds through channel breakout → scales 50% at 9,3 ≥ 80 (or ≤ 20) outside channel → trails runner."
    st.markdown(
        f"<div class='step-card {c4_cls}'>"
        f"<div class='step-title'>4️⃣ Outside-Channel TP1 & Runner</div>"
        f"<div class='step-body'>{s4_detail}</div></div>",
        unsafe_allow_html=True,
    )

    if snap["flag_note"]:
        st.info(f"🚩 Parallel V2 Signal: **{snap['flag_note']}**")

    st.markdown("#### 📜 Live Event & Trade Log")
    if ev_vis:
        ev_df = pd.DataFrame(ev_vis)[["bar", "time", "type", "price"]].iloc[::-1]
        st.dataframe(ev_df, use_container_width=True, height=180, hide_index=True)
    else:
        st.caption("No engine events triggered yet up to this bar.")

    if snap["closed_trades"]:
        st.markdown("#### 💰 Closed Trades")
        st.dataframe(pd.DataFrame(snap["closed_trades"]), use_container_width=True, height=130, hide_index=True)

# Auto-play loop
if st.session_state["playing"]:
    if st.session_state["cur_bar"] < max_bar:
        pytime.sleep(play_speed)
        st.session_state["cur_bar"] += 1
        st.rerun()
    else:
        st.session_state["playing"] = False
