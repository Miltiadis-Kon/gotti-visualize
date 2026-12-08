"""
Kurisko Quad Rotation — Gexwire-Style JS Terminal & Behavior Tree Backend
=========================================================================
Lightweight FastAPI server that runs the real Python `kurisko_quad_rotation.py`
engine on Demo presets OR live/historical MySQL `gotti.news` / `gotti.signals`
tickers via Alpaca IEX, returning full bar-by-bar OHLCV, indicators, organized
channel geometry, live P&L, and Unreal-style Behavior Tree node states!

Run (from the repo folder; config comes from the root .env via gotti_env.py):
    .\\venv\\Scripts\\python.exe -m uvicorn kurisko_terminal_server:app --host 127.0.0.1 --port 8506

Auth: /api/live/* needs header X-API-Key == TERMINAL_API_KEY; /ws/live?auto_trade=true needs
the same key as the first WS message {"type": "auth", "api_key": ...} or as the
Sec-WebSocket-Protocol value. Both refuse everything when TERMINAL_API_KEY is unset.
"""

from __future__ import annotations

import os
import re
import sys
import hmac
import json
import time
import asyncio
import threading
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect, Body, Depends, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from gotti_env import load_gotti_env, alpaca_keys, db_params

load_gotti_env()

from strategies.kurisko_quad_rotation import (
    KuriskoConfig,
    HolyGrailConfig,
    HolyGrailQuadDivergence,
    compute_kurisko_indicators,
    add_organized_channel_features,
    evaluate_bull_flag_2020,
    evaluate_bear_flag_short,
)
from strategy_engine_registry import (
    STRATEGY_CATALOG,
    STRATEGY_BY_ID,
    enrich_all_indicators,
    run_generic_strategy_trace,
    classify_action,
)

app = FastAPI(title="G Terminal — Multi-Strategy & Live Engine API")

# The UI is served by this app (same-origin), so CORS is only opened to local dev origins.
LOCAL_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=LOCAL_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


# ==============================================================================
# AUTH: every /api/live/* route and the /ws/live auto_trade path need X-API-Key
# == TERMINAL_API_KEY. Fails closed when the key is not configured.
# ==============================================================================

def _terminal_key_valid(candidate: Optional[str]) -> bool:
    expected = os.getenv("TERMINAL_API_KEY", "")
    if not expected or not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def require_terminal_key(x_api_key: Optional[str] = Header(None, alias="X-API-Key")) -> None:
    if not os.getenv("TERMINAL_API_KEY"):
        raise HTTPException(status_code=503, detail="TERMINAL_API_KEY is not configured on the server")
    if not _terminal_key_valid(x_api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def _ws_origin_allowed(ws: WebSocket) -> bool:
    """Blocks cross-site WebSocket hijacking: Origin must be this host or a localhost origin."""
    origin = ws.headers.get("origin")
    if not origin:
        return True  # non-browser client
    host = ws.headers.get("host", "")
    if origin.split("://", 1)[-1] == host:
        return True
    return re.match(LOCAL_ORIGIN_REGEX, origin) is not None


STATIC_DIR = os.path.join(BASE_DIR, "static", "kurisko_terminal")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _clean_float(val, default=None):
    if val is None:
        return default
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 4)
    except Exception:
        return default


def build_textbook_demo(direction: int = 1) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Textbook 55-bar 08/08 Holy Grail Long or Short Mirror sequence."""
    idx = pd.date_range("2026-11-25 10:00", periods=55, freq="1min", tz="America/New_York")
    base = np.array([
        106.0, 105.8, 105.6, 105.7, 105.4, 105.2, 105.0, 105.1, 104.8, 104.5,
        104.6, 104.3, 104.0, 104.1, 103.8, 103.5, 103.6, 103.3, 103.0, 102.8,
        102.9, 102.6, 102.3, 102.0, 101.9, 101.6, 101.3, 101.0, 100.7, 100.4,
        100.2, 100.05, 100.15, 100.75, 100.95, 100.55, 100.00, 100.55, 101.40, 102.25,
        103.00, 103.60, 104.10, 104.55, 104.90, 105.20, 105.05, 104.70, 104.15, 103.50,
        103.20, 103.40, 103.10, 102.85, 102.95,
    ])
    closes = base if direction == 1 else (200.0 - base)
    opens = np.roll(closes, 1)
    opens[0] = closes[0] + (0.15 if direction == 1 else -0.15)
    highs = np.maximum(opens, closes) + 0.18
    lows = np.minimum(opens, closes) - 0.18
    if direction == 1:
        lows[31] = 99.90
        lows[36] = 99.82
        meta = {
            "ticker": "DEMO_LONG",
            "display_name": "MES 08/08 HOLY GRAIL LONG",
            "sentiment": "POSITIVE",
            "headline": "Textbook 08/08 HPS Quad Divergence — Organized Pullback Channel -> Breakout Runner",
            "session_date": "2026-11-25",
            "tick_size": 0.25,
            "atr_stop_mult": 0.0,
        }
    else:
        highs[31] = 100.10
        highs[36] = 100.18
        meta = {
            "ticker": "DEMO_SHORT",
            "display_name": "MES SYMMETRIC SHORT MIRROR",
            "sentiment": "NEGATIVE",
            "headline": "Textbook Symmetric Short Holy Grail — Upward Channel Exhaustion -> Breakdown Runner",
            "session_date": "2026-11-25",
            "tick_size": 0.25,
            "atr_stop_mult": 0.0,
        }

    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": np.full(len(idx), 18500.0)},
        index=idx,
    )
    df = compute_kurisko_indicators(df, macro_k_smooth=1)
    df = add_organized_channel_features(df, window=25, band_std=1.75, r2_min=0.35)

    if direction == 1:
        df.loc[idx[30:33], ["d_9_3", "d_14_3", "d_40_4", "d_60_10"]] = [
            [14.0, 16.0, 18.0, 19.0],
            [11.0, 14.0, 17.0, 18.5],
            [15.0, 15.5, 17.5, 18.5],
        ]
        df.loc[idx[33], "d_9_3"] = 27.0
        df.loc[idx[34], "d_9_3"] = 33.0
        df.loc[idx[35], "d_9_3"] = 26.0
        df.loc[idx[36], "d_9_3"] = 21.5
        df.loc[idx[37], "d_9_3"] = 29.0
        df.loc[idx[37], "in_down_channel"] = True
        df.loc[idx[38:44], "d_9_3"] = [45.0, 62.0, 74.0, 83.0, 88.0, 85.0]
    else:
        df.loc[idx[30:33], ["d_9_3", "d_14_3", "d_40_4", "d_60_10"]] = [
            [86.0, 84.0, 82.0, 81.0],
            [89.0, 86.0, 83.0, 81.5],
            [85.0, 84.5, 82.5, 81.5],
        ]
        df.loc[idx[33], "d_9_3"] = 73.0
        df.loc[idx[34], "d_9_3"] = 67.0
        df.loc[idx[35], "d_9_3"] = 74.0
        df.loc[idx[36], "d_9_3"] = 78.5
        df.loc[idx[37], "d_9_3"] = 71.0
        df.loc[idx[37], "in_up_channel"] = True
        df.loc[idx[38:44], "d_9_3"] = [55.0, 38.0, 26.0, 17.0, 12.0, 15.0]

    df["d_fast"] = df["d_9_3"]
    df["d_med1"] = df["d_14_3"]
    df["d_med2"] = df["d_40_4"]
    df["d_macro"] = df["d_60_10"]
    return df, meta


def fetch_mysql_news_tickers() -> List[Dict[str, Any]]:
    try:
        import pymysql
        conn = pymysql.connect(**db_params(), connect_timeout=4)
    except Exception:
        return []
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT s.signal_date, s.ticker, s.signal_position, s.sentiment
            FROM signals s
            INNER JOIN available_tickers a ON s.ticker = a.ticker
            WHERE s.signal_date >= DATE_SUB(CURDATE(), INTERVAL 10 DAY)
              AND a.exchange IN ('NASDAQ', 'NYSE', 'AMEX', 'ARCA', 'BATS')
            ORDER BY s.signal_date DESC, s.created_at DESC
            LIMIT 40
            """
        )
        rows = []
        seen = set()
        for d, tkr, pos, sent_raw in cur.fetchall():
            if tkr in seen:
                continue
            seen.add(tkr)
            headline = ""
            pol = "POSITIVE" if str(pos).upper() == "BUY" else "NEGATIVE"
            if sent_raw:
                try:
                    obj = json.loads(sent_raw) if isinstance(sent_raw, str) else sent_raw
                    headline = obj.get("headline", "")
                except Exception:
                    pass
            rows.append({"ticker": tkr, "date": str(d), "sentiment": pol, "headline": headline})
        return rows
    except Exception:
        return []
    finally:
        conn.close()


def fetch_alpaca_session(ticker: str, session_date: str, tf: str) -> pd.DataFrame:
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    api_key, api_secret = alpaca_keys()
    client = StockHistoricalDataClient(api_key, api_secret)

    target_d = pd.to_datetime(session_date).date()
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

    rule_map = {"1m": "1min", "2m": "2min", "3m": "3min", "5m": "5min"}
    rule = rule_map.get(tf, "1min")
    if rule != "1min":
        pieces = []
        for _, grp in sub.groupby(sub.index.date):
            r = grp.resample(rule, origin="start_day", offset="30min").agg(
                open=("open", "first"), high=("high", "max"), low=("low", "min"),
                close=("close", "last"), volume=("volume", "sum"),
            ).dropna(subset=["open", "close"])
            if not r.empty:
                pieces.append(r)
        sub = pd.concat(pieces).sort_index() if pieces else pd.DataFrame()

    if sub.empty:
        return sub

    df_ind = enrich_all_indicators(sub)
    avail_dates = sorted(set(df_ind.index.date))
    use_d = target_d if target_d in avail_dates else avail_dates[-1]
    return df_ind[df_ind.index.date == use_d].copy()


def build_trace_payload(
    df: pd.DataFrame,
    meta: Dict[str, Any],
    tf: str,
    base_risk: float = 250.0,
) -> Dict[str, Any]:
    """
    Runs the HolyGrailQuadDivergence + 20/20 Flag evaluators bar-by-bar and emits
    both chart series AND a rich Behavior Tree node-status snapshot at every bar!
    """
    hg_cfg = HolyGrailConfig(
        tick_size=float(meta.get("tick_size", 0.01)),
        stop_ticks=2,
        equity_atr_stop_mult=float(meta.get("atr_stop_mult", 0.35)),
        base_dollar_risk=base_risk,
        holy_grail_size_mult=2.0,
        tp1_fraction=0.50,
        runner_trail_atr_mult=1.0,
    )
    k_cfg = KuriskoConfig.v2(fixed_risk_dollars=base_risk)
    hg = HolyGrailQuadDivergence(hg_cfg)

    bars_out: List[Dict[str, Any]] = []
    events_out: List[Dict[str, Any]] = []
    prev_l, prev_s = "IDLE", "IDLE"

    for i in range(len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        bar_time_str = ts.strftime("%H:%M")
        hm = ts.hour * 60 + ts.minute
        in_session_window = (10 * 60 <= hm < 15 * 60)

        pos_before = hg.pos is not None
        dir_before = int(hg.pos.direction) if hg.pos is not None else 0
        action = None
        bull_flag_sig = None
        bear_flag_sig = None

        if i >= 2:
            prev = df.iloc[i - 1]
            prev2 = df.iloc[i - 2]
            action = hg.on_bar(i, row, prev, prev2)
            if i >= k_cfg.flag_impulse_bars + 2:
                bull_flag_sig = evaluate_bull_flag_2020(df.iloc[i - k_cfg.flag_impulse_bars - 2 : i + 1], k_cfg)
            if i >= 8:
                bear_flag_sig = evaluate_bear_flag_short(df.iloc[i - 8 : i + 1], k_cfg)

        if hg.state != prev_l and hg.state != "IDLE":
            events_out.append({"bar": i, "time": bar_time_str, "type": hg.state, "price": _clean_float(row["close"]), "side": "LONG"})
        if hg.short_state != prev_s and hg.short_state != "IDLE":
            events_out.append({"bar": i, "time": bar_time_str, "type": hg.short_state, "price": _clean_float(row["close"]), "side": "SHORT"})
        if action:
            events_out.append({"bar": i, "time": bar_time_str, "type": action, "price": _clean_float(row["close"]), "side": "ACTION"})
        prev_l, prev_s = hg.state, hg.short_state
        action_kind, action_dir = classify_action(
            action, dir_before, int(hg.pos.direction) if hg.pos is not None else 0
        )

        cum_realized = sum(c.realized_pnl for c in hg.closed) + (hg.pos.realized_pnl if hg.pos else 0.0)
        unrealized = 0.0
        pos_dict = None
        if hg.pos is not None:
            p = hg.pos
            c_px = float(row["close"])
            unrealized = ((c_px - p.entry_price) if p.direction == 1 else (p.entry_price - c_px)) * p.shares
            pos_dict = {
                "direction": p.direction,
                "side": "LONG" if p.direction == 1 else "SHORT",
                "entry_price": round(p.entry_price, 4),
                "stop_price": round(p.stop_price, 4),
                "shares": int(p.shares),
                "tp1_taken": bool(p.tp1_taken),
                "ch_upper_entry": _clean_float(p.channel_upper_at_entry),
                "ch_lower_entry": _clean_float(p.channel_lower_at_entry),
                "unrealized_pnl": round(unrealized, 2),
                "realized_pnl": round(p.realized_pnl, 2),
            }

        # Build Unreal-style Behavior Tree node states & rich click-inspection payloads
        adx = _clean_float(row.get("adx_14"), 0.0) or 0.0
        r2 = _clean_float(row.get("ch_r2"), 0.0) or 0.0
        slope = _clean_float(row.get("ch_slope"), 0.0) or 0.0
        in_down = bool(row.get("in_down_channel", False))
        in_up = bool(row.get("in_up_channel", False))
        d9 = _clean_float(row.get("d_9_3"), 50.0) or 50.0
        d14 = _clean_float(row.get("d_14_3"), 50.0) or 50.0
        d40 = _clean_float(row.get("d_40_4"), 50.0) or 50.0
        d60 = _clean_float(row.get("d_60_10"), 50.0) or 50.0

        # Active path determination for animated edge flow
        active_edges: List[str] = ["root->selector"]
        node_states: Dict[str, Dict[str, Any]] = {
            "root": {
                "status": "ACTIVE",
                "subtitle": f"{meta['ticker']} • {bar_time_str} ({tf.upper()})",
                "metrics": {
                    "Close": f"${float(row['close']):.2f}",
                    "High / Low": f"${float(row['high']):.2f} / ${float(row['low']):.2f}",
                    "ATR(14)": f"${_clean_float(row['atr_14'], 0.0):.3f}",
                    "VWAP": f"${_clean_float(row['vwap'], 0.0):.2f}",
                },
                "why": f"New {tf.upper()} bar closed at {bar_time_str}. Engine evaluates indicators causally with zero lookahead.",
            },
            "selector": {
                "status": "ACTIVE",
                "subtitle": f"Pos={'OPEN' if (pos_before or hg.pos) else 'FLAT'} | ADX={adx:.1f}",
                "metrics": {
                    "Session Window": "10:00–15:00 ET" + (" (PASS)" if in_session_window else " (OUTSIDE)"),
                    "Catalyst": meta.get("sentiment", "NEUTRAL"),
                    "ADX(14)": f"{adx:.1f} ({'TREND' if adx >= 20 else 'RANGE'})",
                    "Position": "OPEN" if (pos_before or hg.pos) else "FLAT",
                },
                "why": "Priority Selector: (1) Manage Open Position first, else (2) Evaluate Holy Grail Channel Divergence, else (3) Evaluate 20/20 Trend Flags, else (4) Wait.",
            },
        }

        # Branch 1: Manage Open Position
        if pos_before or hg.pos is not None:
            active_edges.append("selector->manage")
            stop_hit = action in ("PATTERN_LOW_STOP", "PATTERN_HIGH_STOP", "TRAILING_STOP")
            tp1_hit = bool(action) and action.startswith("TP1_")
            trap_hit = action == "MACRO_ROTATION_EXIT"
            node_states["manage"] = {
                "status": "ACTIVE",
                "subtitle": f"{action or ('RUNNER TRAIL' if (pos_dict and pos_dict['tp1_taken']) else 'HOLDING')}",
                "metrics": {
                    "Action": action or "HOLD",
                    "Stop Level": f"${pos_dict['stop_price']:.2f}" if pos_dict else "EXITED",
                    "TP1 Taken": "YES (50%)" if (pos_dict and pos_dict["tp1_taken"]) else ("YES" if tp1_hit else "NO"),
                    "Unrealized": f"${unrealized:+,.2f}",
                },
                "why": "Position manager runs every bar before any new entry scan: checks Hard/Trail Stop -> first 9,3 rotation to 80/20 (bigger-trend check) -> TP1 -> Ratchets Runner Trail.",
            }
            if stop_hit:
                active_edges.append("manage->stop_check")
            elif tp1_hit or trap_hit:
                active_edges.append("manage->tp1_outside")
            elif pos_dict and pos_dict["tp1_taken"]:
                active_edges.append("manage->runner_trail")
            else:
                active_edges.extend(["manage->stop_check", "manage->tp1_outside"])

            node_states["stop_check"] = {
                "status": "TRIGGERED" if stop_hit else "PASS",
                "subtitle": action if stop_hit else f"Safe > ${pos_dict['stop_price']:.2f}" if pos_dict else "Done",
                "metrics": {"Low/High": f"${float(row['low']):.2f} / ${float(row['high']):.2f}", "Stop": f"${pos_dict['stop_price']:.2f}" if pos_dict else "Hit"},
                "why": "Hard stop sits 1–2 ticks (or 0.35x ATR) beyond pattern extreme; converts to breakeven + ATR/swing trailing stop after TP1.",
            }
            node_states["tp1_outside"] = {
                "status": "TRIGGERED" if (tp1_hit or trap_hit) else ("DONE" if (pos_dict and pos_dict["tp1_taken"]) else "WAITING"),
                "subtitle": action if (tp1_hit or trap_hit) else f"9,3={d9:.1f} (Need 80/20)",
                "metrics": {"D(9,3)": f"{d9:.1f}", "D(60,10)": f"{d60:.1f}", "Outside Ch": str(bool(row.get("outside_up_channel") or row.get("outside_down_channel")))},
                "why": "On the first 9,3 rotation to 80 (Long) / 20 (Short) the bigger trend is checked. Counter-trend bounce (wrong side of the 200 EMA, 60,10 falling or under 30, price under the 20/50 EMA): take profits and move the stop to breakeven. With the trend (beyond the 200 EMA and VWAP): wider trail, exit timed by the 60,10 rotation. Otherwise: scale out 50% and trail the rest.",
            }
            node_states["runner_trail"] = {
                "status": "ACTIVE" if (pos_dict and pos_dict["tp1_taken"]) else "IDLE",
                "subtitle": f"Trail @ ${pos_dict['stop_price']:.2f}" if (pos_dict and pos_dict["tp1_taken"]) else "Locked until TP1",
                "metrics": {"Trail Rule": "max(BE, ATR trail, 2-bar swing)", "Shares Left": str(pos_dict["shares"]) if pos_dict else "0"},
                "why": "After TP1 locks 50% profit, ratchets runner stop upward (Long) or downward (Short) using tighter of 1.0x ATR trail or 2-bar swing.",
            }
        else:
            node_states["manage"] = {"status": "SKIPPED", "subtitle": "Flat (No Position)", "metrics": {"Position": "FLAT"}, "why": "Skipped when flat; selector falls through to entry branches."}
            node_states["stop_check"] = {"status": "IDLE", "subtitle": "—", "metrics": {}, "why": "Inactive while flat."}
            node_states["tp1_outside"] = {"status": "IDLE", "subtitle": "—", "metrics": {}, "why": "Inactive while flat."}
            node_states["runner_trail"] = {"status": "IDLE", "subtitle": "—", "metrics": {}, "why": "Inactive while flat."}

        # Branch 2: Holy Grail Quad Divergence (Inside Organized Channel)
        hg_entered = action in ("HOLY_GRAIL_LONG_ENTRY", "HOLY_GRAIL_SHORT_ENTRY")
        hg_armed = hg.state != "IDLE" or hg.short_state != "IDLE"
        ch_ok = in_down or in_up
        if not pos_before:
            active_edges.append("selector->holy_grail")
        node_states["holy_grail"] = {
            "status": "TRIGGERED" if hg_entered else ("ACTIVE" if (hg_armed or ch_ok) else "BLOCKED"),
            "subtitle": f"R²={r2:.2f} | {'DOWN CH' if in_down else ('UP CH' if in_up else 'NO CH')}",
            "metrics": {
                "Channel R²": f"{r2:.2f} (min 0.35)",
                "Channel Slope": f"{slope:+.4f}",
                "In Down / Up Ch": f"{in_down} / {in_up}",
                "Long / Short State": f"{hg.state} / {hg.short_state}",
            },
            "why": "Decorator Gate: Price MUST be inside an organized linear-regression parallel channel (R² >= 0.35). Never chases breakouts outside the channel.",
        }
        if not pos_before and (ch_ok or hg_armed or hg_entered):
            active_edges.append("holy_grail->hg_stage1")
        if hg.state == "STAGE2_BOUNCE" or hg.short_state == "STAGE2_DROP" or hg_entered:
            active_edges.append("holy_grail->hg_stage2")
        if hg_entered:
            active_edges.append("holy_grail->hg_stage3")

        node_states["hg_stage1"] = {
            "status": "ACTIVE" if (hg.state == "STAGE1_QUAD_UNDER_20" or hg.short_state == "STAGE1_QUAD_OVER_80") else ("PASS" if (hg.state == "STAGE2_BOUNCE" or hg.short_state == "STAGE2_DROP" or hg_entered) else "IDLE"),
            "subtitle": f"9:{d9:.0f} 14:{d14:.0f} 40:{d40:.0f} 60:{d60:.0f}",
            "metrics": {"D(9,3)": f"{d9:.1f}", "D(14,3)": f"{d14:.1f}", "D(40,4)": f"{d40:.1f}", "D(60,10)": f"{d60:.1f}"},
            "why": "Stage 1 Arms when ALL 4 stochastic %D bands simultaneously drop < 20 (Long) or rise > 80 (Short) inside the organized channel.",
        }
        elapsed_l = (i - hg.s1_bar) if hg.s1_bar >= 0 else 0
        elapsed_s = (i - hg.short_s1_bar) if hg.short_s1_bar >= 0 else 0
        node_states["hg_stage2"] = {
            "status": "ACTIVE" if (hg.state == "STAGE2_BOUNCE" or hg.short_state == "STAGE2_DROP") else ("PASS" if hg_entered else "IDLE"),
            "subtitle": f"Retest {max(elapsed_l, elapsed_s)}/{hg_cfg.max_retest_bars} bars" if (hg.state == "STAGE2_BOUNCE" or hg.short_state == "STAGE2_DROP") else "Waiting Bounce",
            "metrics": {
                "Long S1 Low / Stoch": f"${hg.s1_price_low:.2f} / {hg.s1_stoch_low:.1f}" if hg.s1_price_low < 1e9 else "—",
                "Short S1 High / Stoch": f"${hg.short_s1_price_high:.2f} / {hg.short_s1_stoch_high:.1f}" if hg.short_s1_price_high > -1e9 else "—",
                "Max Retest Window": f"{hg_cfg.max_retest_bars} bars",
            },
            "why": "Stage 2 requires a relief bounce/drop lifting 9,3 out of extreme (<20 / >80), followed by a quick retest (2–10 bars) to equal/new price extreme.",
        }
        node_states["hg_stage3"] = {
            "status": "TRIGGERED" if hg_entered else "IDLE",
            "subtitle": action if hg_entered else "Await 9,3 Hook",
            "metrics": {
                "Trigger": action or "Waiting visual hook",
                "Tier-2 Sizing": f"2.0x (${base_risk * 2:.0f} risk)",
                "Entry / Stop": f"${pos_dict['entry_price']:.2f} / ${pos_dict['stop_price']:.2f}" if (hg_entered and pos_dict) else "—",
            },
            "why": "Stage 3 activates strictly INSIDE the channel when 9,3 prints a higher low (>20) and hooks up (Long) or lower high (<80) and hooks down (Short).",
        }

        # Branch 3: 20/20 Trend Flags (ADX >= 20)
        flag_hit = (bull_flag_sig is not None) or (bear_flag_sig is not None)
        if not pos_before and not hg_entered and adx >= 20:
            active_edges.append("selector->trend_flags")
            if bull_flag_sig:
                active_edges.append("trend_flags->bull_flag")
            if bear_flag_sig:
                active_edges.append("trend_flags->bear_flag")

        node_states["trend_flags"] = {
            "status": "TRIGGERED" if flag_hit else ("ACTIVE" if (adx >= 20 and not pos_before) else "BLOCKED"),
            "subtitle": f"ADX={adx:.1f} ({'OPEN' if adx >= 20 else '< 20'})",
            "metrics": {"ADX(14)": f"{adx:.1f}", "Threshold": ">= 20.0", "40,4 Strict": "Enabled"},
            "why": "RockBot V3.0 Trend Router: Enables 20/20 Bull & Bear Flags only when ADX(14) >= 20 (trending regime) with strict 40,4 strength grading.",
        }
        node_states["bull_flag"] = {
            "status": "TRIGGERED" if bull_flag_sig else ("PASS" if d60 >= k_cfg.flag_macro_min else "IDLE"),
            "subtitle": f"60,10={d60:.0f} | 40,4={d40:.0f}",
            "metrics": {"D(60,10)": f"{d60:.1f} (>=85, ideal 90+)", "D(40,4)": f"{d40:.1f} (>=80)", "D(9,3)": f"{d9:.1f} (touch 20)", "Signal": bull_flag_sig.reason if bull_flag_sig else "None"},
            "why": "20/20 Bull Flag: price above the 50 EMA, 60,10 embedded >= 85 (ideal 90+), buy when price touches the 20 EMA OR 9,3 touches 20 (whichever comes first), first profits on the first candle out of the flag, gated by SPY > VWAP & Positive/Neutral sentiment.",
        }
        node_states["bear_flag"] = {
            "status": "TRIGGERED" if bear_flag_sig else ("PASS" if d60 <= k_cfg.bear_macro_entry_max else "IDLE"),
            "subtitle": f"60,10={d60:.0f} | 40,4={d40:.0f}",
            "metrics": {"D(60,10)": f"{d60:.1f} (<=30)", "D(40,4)": f"{d40:.1f} (<=20)", "D(9,3)": f"{d9:.1f} (>=80)", "Signal": bear_flag_sig.reason if bear_flag_sig else "None"},
            "why": "Bear Flag Short: Close < 200 EMA, 60,10 stuck under 20-30, sell each 9,3 rotation up to 80, gated by SPY < VWAP & Negative sentiment.",
        }

        # Branch 4: Wait
        is_waiting = (not pos_before) and (not hg_entered) and (not flag_hit)
        if is_waiting:
            active_edges.append("selector->wait")
        node_states["wait"] = {
            "status": "ACTIVE" if is_waiting else "IDLE",
            "subtitle": f"Next {tf.upper()} Bar",
            "metrics": {"Discipline": "Low-frequency (~3 A+ setups/day)", "State": "Patience / Zero Overtrading"},
            "why": "Default fallback node: if no A+ setup qualifies on this bar, preserve capital and wait for the next bar close.",
        }

        # EOD Flatten for any open Holy Grail / Flag position on last bar of session
        if hg.pos is not None and i == len(df) - 1:
            p_eod = hg.pos
            c_px = float(row["close"])
            p_eod.realized_pnl += ((c_px - p_eod.entry_price) if p_eod.direction == 1 else (p_eod.entry_price - c_px)) * p_eod.shares
            p_eod.exit_idx = i
            p_eod.exit_price = c_px
            p_eod.exit_reason = "EOD_FLATTEN"
            hg.closed.append(p_eod)
            hg.pos = None
            action = "EOD_FLATTEN"
            events_out.append({"bar": i, "time": bar_time_str, "type": action, "price": _clean_float(c_px), "side": "ACTION"})

        closed_list = [
            {
                "dir": "LONG" if c.direction == 1 else "SHORT",
                "setup": "HOLY_GRAIL_LONG" if c.direction == 1 else "HOLY_GRAIL_SHORT",
                "entry_bar": int(c.entry_idx),
                "entry_time": df.index[c.entry_idx].strftime("%H:%M") if 0 <= c.entry_idx < len(df) else "10:00",
                "exit_bar": int(c.exit_idx) if c.exit_idx is not None else i,
                "exit_time": df.index[c.exit_idx].strftime("%H:%M") if (c.exit_idx is not None and 0 <= c.exit_idx < len(df)) else bar_time_str,
                "entry": round(c.entry_price, 2),
                "exit": round(c.exit_price or 0.0, 2),
                "initial_stop": round(c.entry_price - c.direction * c.initial_risk_per_share, 2),
                "qty": int(max(1, round((base_risk * hg_cfg.holy_grail_size_mult) / max(c.initial_risk_per_share, 0.01)))),
                "tp1": bool(c.tp1_taken),
                "reason": c.exit_reason,
                "pnl": round(c.realized_pnl, 2),
                "r_multiple": round(c.realized_pnl / max(base_risk, 1.0), 3),
            }
            for c in hg.closed
        ]

        bars_out.append({
            "bar": i,
            "time": bar_time_str,
            "open": _clean_float(row["open"]),
            "high": _clean_float(row["high"]),
            "low": _clean_float(row["low"]),
            "close": _clean_float(row["close"]),
            "volume": _clean_float(row["volume"], 0.0),
            "ema_20": _clean_float(row["ema_20"]),
            "ema_50": _clean_float(row["ema_50"]),
            "ema_200": _clean_float(row["ema_200"]),
            "vwap": _clean_float(row["vwap"]),
            "ch_upper": _clean_float(row["ch_upper"]),
            "ch_lower": _clean_float(row["ch_lower"]),
            "ch_r2": r2,
            "ch_slope": slope,
            "adx_14": adx,
            "atr_14": _clean_float(row["atr_14"], 0.0),
            "d_9_3": d9,
            "d_14_3": d14,
            "d_40_4": d40,
            "d_60_10": d60,
            "action": action,
            "action_kind": action_kind,
            "action_dir": action_dir,
            "pos": pos_dict,
            "realized_pnl": round(cum_realized, 2),
            "unrealized_pnl": round(unrealized, 2),
            "total_pnl": round(cum_realized + unrealized, 2),
            "closed_trades": closed_list,
            "tree": {"active_edges": active_edges, "nodes": node_states},
        })

    kurisko_bt_layout = {
        "nodes": [
            {"id": "root", "num": 0, "title": "ROOT: BAR TICK", "role": "root", "x": 50, "y": 8, "decorator": None},
            {"id": "selector", "num": 1, "title": "ENGINE SELECTOR", "role": "selector", "x": 50, "y": 22, "decorator": "Priority Router"},
            {"id": "manage", "num": 2, "title": "Manage Position", "role": "sequence", "x": 14, "y": 42, "decorator": "Open Position?"},
            {"id": "stop_check", "num": 3, "title": "Hard/Trail Stop", "role": "task", "x": 14, "y": 60, "decorator": None},
            {"id": "tp1_outside", "num": 4, "title": "TP1 Outside Ch", "role": "task", "x": 14, "y": 76, "decorator": None},
            {"id": "runner_trail", "num": 5, "title": "Runner Trail", "role": "task", "x": 14, "y": 91, "decorator": None},
            {"id": "holy_grail", "num": 6, "title": "Holy Grail Div", "role": "sequence", "x": 39, "y": 42, "decorator": "Channel R²≥0.35"},
            {"id": "hg_stage1", "num": 7, "title": "S1: Quad <20/>80", "role": "task", "x": 39, "y": 60, "decorator": None},
            {"id": "hg_stage2", "num": 8, "title": "S2: Bounce/Retest", "role": "task", "x": 39, "y": 76, "decorator": None},
            {"id": "hg_stage3", "num": 9, "title": "S3: 9,3 Hook (2x)", "role": "task", "x": 39, "y": 91, "decorator": None},
            {"id": "trend_flags", "num": 10, "title": "20/20 Flags", "role": "sequence", "x": 64, "y": 42, "decorator": "ADX(14) ≥ 20"},
            {"id": "bull_flag", "num": 11, "title": "Bull Flag (SPY↑)", "role": "task", "x": 64, "y": 62, "decorator": None},
            {"id": "bear_flag", "num": 12, "title": "Bear Flag (SPY↓)", "role": "task", "x": 64, "y": 80, "decorator": None},
            {"id": "wait", "num": 13, "title": "Wait Next Bar", "role": "task", "x": 87, "y": 42, "decorator": None},
        ],
        "edges": [
            ["root", "selector"], ["selector", "manage"], ["selector", "holy_grail"],
            ["selector", "trend_flags"], ["selector", "wait"], ["manage", "stop_check"],
            ["stop_check", "tp1_outside"], ["tp1_outside", "runner_trail"],
            ["holy_grail", "hg_stage1"], ["hg_stage1", "hg_stage2"], ["hg_stage2", "hg_stage3"],
            ["trend_flags", "bull_flag"], ["bull_flag", "bear_flag"],
        ],
    }

    return {
        "meta": {
            **meta,
            "strategy_id": "kurisko_quad",
            "strategy_spec": STRATEGY_BY_ID["kurisko_quad"],
            "timeframe": tf,
            "base_risk": base_risk,
            "total_bars": len(bars_out),
        },
        "bt_layout": kurisko_bt_layout,
        "bars": bars_out,
        "events": events_out,
    }


def _dispatch_strategy(
    strategy: str, df: pd.DataFrame, meta: Dict[str, Any], tf: str, base_risk: float, live: bool = False
) -> Dict[str, Any]:
    """`live=True` keeps positions open on the latest bar (no end-of-data force close)."""
    strat_id = strategy if strategy in STRATEGY_BY_ID else "kurisko_quad"
    if strat_id == "kurisko_quad":
        return build_trace_payload(df, meta, tf=tf, base_risk=base_risk)
    df_rich = enrich_all_indicators(df)
    return run_generic_strategy_trace(strat_id, df_rich, meta, tf=tf, base_risk=base_risk, eod_on_last_bar=not live)


# ==============================================================================
# ALPACA PAPER BROKER HELPERS (LIVE MONITORING & EXECUTION)
# ==============================================================================

def _get_trading_client():
    from alpaca.trading.client import TradingClient
    api_key, api_secret = alpaca_keys()
    if not api_key or not api_secret:
        raise RuntimeError("Missing Alpaca keys: set VISUALIZE_ALPACA_API_KEY/SECRET in the root .env (E:/repos/.env)")
    return TradingClient(api_key, api_secret, paper=True)


def _fetch_live_account_snapshot() -> Dict[str, Any]:
    try:
        tc = _get_trading_client()
        acct = tc.get_account()
        clock = tc.get_clock()
        positions = tc.get_all_positions()
        return {
            "connected": True,
            "paper": True,
            "equity": round(float(acct.equity), 2),
            "cash": round(float(acct.cash), 2),
            "buying_power": round(float(acct.buying_power), 2),
            "day_pnl": round(float(acct.equity) - float(acct.last_equity), 2),
            "market_open": bool(clock.is_open),
            "next_open": str(clock.next_open),
            "next_close": str(clock.next_close),
            "positions": [
                {
                    "symbol": p.symbol,
                    "qty": float(p.qty),
                    "side": str(p.side.value if hasattr(p.side, "value") else p.side),
                    "avg_entry": round(float(p.avg_entry_price), 2),
                    "current_price": round(float(p.current_price), 2),
                    "unrealized_pl": round(float(p.unrealized_pl), 2),
                }
                for p in positions
            ],
        }
    except Exception as e:
        return {"connected": False, "paper": True, "error": str(e), "positions": []}


def _submit_paper_order(ticker: str, side: str, qty: int, stop_loss: Optional[float] = None, take_profit: Optional[float] = None) -> Dict[str, Any]:
    from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest
    from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass

    if side.lower() not in ("buy", "sell", "flatten"):
        raise ValueError(f"Unsupported side '{side}' (expected buy, sell or flatten)")
    tc = _get_trading_client()
    tkr = ticker.upper().strip()
    if side.lower() == "flatten":
        res = tc.close_position(tkr)
        return {"status": "FLATTENED", "symbol": tkr, "order_id": str(getattr(res, "id", "closed"))}

    order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
    if stop_loss and take_profit and qty >= 1:
        req = MarketOrderRequest(
            symbol=tkr,
            qty=int(qty),
            side=order_side,
            time_in_force=TimeInForce.DAY,
            order_class=OrderClass.BRACKET,
            stop_loss=StopLossRequest(stop_price=round(float(stop_loss), 2)),
            take_profit=TakeProfitRequest(limit_price=round(float(take_profit), 2)),
        )
    else:
        req = MarketOrderRequest(
            symbol=tkr,
            qty=max(1, int(qty)),
            side=order_side,
            time_in_force=TimeInForce.DAY,
        )
    order = tc.submit_order(req)
    return {
        "status": str(getattr(order.status, "value", order.status)),
        "order_id": str(order.id),
        "symbol": tkr,
        "side": side.upper(),
        "qty": int(qty),
    }


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/strategies")
def api_strategies():
    return JSONResponse({"strategies": STRATEGY_CATALOG})


@app.get("/api/tickers")
def api_tickers():
    news = fetch_mysql_news_tickers()
    return JSONResponse({
        "demos": [
            {"ticker": "DEMO_LONG", "label": "DEMO LONG (08/08)", "sentiment": "POSITIVE", "date": "2026-11-25"},
            {"ticker": "DEMO_SHORT", "label": "DEMO SHORT (MIRROR)", "sentiment": "NEGATIVE", "date": "2026-11-25"},
        ],
        "news": news,
    })


@app.get("/api/session")
def api_session(
    ticker: str = Query("DEMO_LONG"),
    strategy: str = Query("kurisko_quad"),
    tf: str = Query("1m"),
    session_date: str = Query("auto"),
    base_risk: float = Query(250.0),
):
    tkr = ticker.upper().strip()
    if tkr == "DEMO_LONG":
        df, meta = build_textbook_demo(direction=1)
        return JSONResponse(_dispatch_strategy(strategy, df, meta, tf="1m", base_risk=base_risk))
    if tkr == "DEMO_SHORT":
        df, meta = build_textbook_demo(direction=-1)
        return JSONResponse(_dispatch_strategy(strategy, df, meta, tf="1m", base_risk=base_risk))

    news_list = fetch_mysql_news_tickers()
    match = next((n for n in news_list if n["ticker"] == tkr), None)
    use_date = match["date"] if (match and session_date == "auto") else (session_date if session_date != "auto" else date.today().strftime("%Y-%m-%d"))

    df = fetch_alpaca_session(tkr, use_date, tf)
    if df.empty:
        return JSONResponse({"error": f"No intraday bars found for {tkr} on {use_date}."}, status_code=404)

    meta = {
        "ticker": tkr,
        "display_name": f"{tkr} — {STRATEGY_BY_ID.get(strategy, STRATEGY_BY_ID['kurisko_quad'])['short']}",
        "sentiment": match["sentiment"] if match else "NEUTRAL",
        "headline": match["headline"] if match else f"Alpaca IEX {tf.upper()} session",
        "session_date": str(df.index[0].date()),
        "tick_size": 0.01,
        "atr_stop_mult": 0.35,
    }
    return JSONResponse(_dispatch_strategy(strategy, df, meta, tf=tf, base_risk=base_risk))


@app.get("/api/live/account", dependencies=[Depends(require_terminal_key)])
def api_live_account():
    return JSONResponse(_fetch_live_account_snapshot())


@app.post("/api/live/order", dependencies=[Depends(require_terminal_key)])
def api_live_order(payload: Dict[str, Any] = Body(...)):
    try:
        res = _submit_paper_order(
            ticker=str(payload["ticker"]),
            side=str(payload["side"]),
            qty=int(payload.get("qty", 1)),
            stop_loss=payload.get("stop_loss"),
            take_profit=payload.get("take_profit"),
        )
        return JSONResponse({"ok": True, "order": res})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)


# ==============================================================================
# HISTORIC BACKTEST RUNNER & SAVED TRADE LOG REVIEW APIs
# ==============================================================================

LOGS_DIR = os.path.join(BASE_DIR, "logs")
EXTRA_LOGS_DIR = os.path.join(BASE_DIR, "db_logs")


@app.get("/health")
def api_health():
    return {"status": "healthy", "service": "g-terminal", "port": 8506}


def _compute_trade_metrics(trades: List[Dict[str, Any]], initial_capital: float = 100_000.0) -> Dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "total_trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
            "profit_factor": 0.0, "net_pnl": 0.0, "return_pct": 0.0,
            "avg_r": 0.0, "max_dd_pct": 0.0, "equity_curve": [],
        }
    pnls = [float(t.get("pnl", 0.0)) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = (gp / gl) if gl > 0 else (99.99 if gp > 0 else 0.0)
    net = sum(pnls)
    r_vals = [float(t.get("r_multiple", 0.0)) for t in trades if t.get("r_multiple") is not None]
    avg_r = (sum(r_vals) / len(r_vals)) if r_vals else 0.0

    eq = initial_capital
    peak = initial_capital
    max_dd = 0.0
    curve = []
    for idx, (t, p) in enumerate(zip(trades, pnls)):
        eq += p
        if eq > peak:
            peak = eq
        dd = (peak - eq) / max(peak, 1e-9)
        if dd > max_dd:
            max_dd = dd
        curve.append({
            "idx": idx + 1,
            "date": str(t.get("date", "")),
            "ticker": str(t.get("ticker", "")),
            "cum_pnl": round(eq - initial_capital, 2),
        })

    return {
        "total_trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / n, 4),
        "profit_factor": round(pf, 2),
        "net_pnl": round(net, 2),
        "return_pct": round(net / initial_capital, 4),
        "avg_r": round(avg_r, 3),
        "max_dd_pct": round(max_dd, 4),
        "equity_curve": curve,
    }


@app.get("/api/history/files")
def api_history_files():
    """Lists all saved historical trade log CSVs in `logs/` and `db_logs/` (newest first)."""
    files = []
    seen = set()
    for ldir in (LOGS_DIR, EXTRA_LOGS_DIR):
        if os.path.isdir(ldir):
            for fname in sorted(os.listdir(ldir), reverse=True):
                if fname in seen:
                    continue
                if fname.endswith(".csv") and "trades" in fname.lower():
                    fpath = os.path.join(ldir, fname)
                    try:
                        df = pd.read_csv(fpath)
                        seen.add(fname)
                        files.append({
                            "file": fname,
                            "trades": int(len(df)),
                            "modified": datetime.fromtimestamp(os.path.getmtime(fpath)).strftime("%Y-%m-%d %H:%M"),
                        })
                    except Exception:
                        continue
    return JSONResponse({"files": files})


@app.get("/api/history/trades")
def api_history_trades(file: str = Query(...)):
    """Loads a saved historical trade CSV and returns summary metrics + normalized trade rows."""
    safe_name = os.path.basename(file)
    fpath = os.path.join(LOGS_DIR, safe_name)
    if not os.path.isfile(fpath):
        alt_path = os.path.join(EXTRA_LOGS_DIR, safe_name)
        if os.path.isfile(alt_path):
            fpath = alt_path
        else:
            return JSONResponse({"error": f"File not found: {safe_name}"}, status_code=404)

    df = pd.read_csv(fpath)
    trades = []
    for _, r in df.iterrows():
        entry_t = str(r.get("entry_time", ""))
        exit_t = str(r.get("exit_time", ""))
        hhmm_in = entry_t[11:16] if len(entry_t) >= 16 else entry_t
        hhmm_out = exit_t[11:16] if len(exit_t) >= 16 else exit_t
        trades.append({
            "date": str(r.get("date", entry_t[:10] if len(entry_t) >= 10 else "")),
            "ticker": str(r.get("ticker", "")),
            "strategy": str(r.get("strategy", "kurisko_quad")),
            "setup": str(r.get("setup", r.get("strategy", ""))),
            "timeframe": str(r.get("timeframe", "1m")),
            "side": str(r.get("side", "LONG")),
            "entry_bar": int(r["entry_bar"]) if pd.notna(r.get("entry_bar")) else None,
            "entry_time": hhmm_in,
            "exit_time": hhmm_out,
            "entry_price": _clean_float(r.get("entry_price"), 0.0),
            "exit_price": _clean_float(r.get("exit_price"), 0.0),
            "stop_price": _clean_float(r.get("initial_stop", r.get("stop_price")), 0.0),
            "qty": _clean_float(r.get("qty"), 0.0),
            "r_multiple": _clean_float(r.get("r_multiple"), 0.0),
            "pnl": _clean_float(r.get("pnl"), 0.0),
            "exit_reason": str(r.get("exit_reason", "")),
            "sentiment": str(r.get("sentiment", "NEUTRAL")),
        })

    metrics = _compute_trade_metrics(trades)
    return JSONResponse({"file": safe_name, "metrics": metrics, "trades": trades})


@app.post("/api/backtest/run")
def api_backtest_run(payload: Dict[str, Any] = Body(...)):
    """
    Runs a fast on-demand historical backtest for any strategy in STRATEGY_CATALOG across
    the selected lookback days and tickers (either custom symbols or MySQL news tickers),
    saves the trade log CSV to `logs/`, and returns full metrics + all executed trades.
    """
    strategy = str(payload.get("strategy", "kurisko_quad"))
    tf = str(payload.get("tf", "1m"))
    days = max(1, min(20, int(payload.get("days", 5))))
    base_risk = float(payload.get("base_risk", 250.0))
    raw_tickers = str(payload.get("tickers", "")).strip()

    if raw_tickers:
        tickers = [t.strip().upper() for t in raw_tickers.split(",") if t.strip()][:15]
    else:
        news_items = fetch_mysql_news_tickers()
        tickers = list(dict.fromkeys([n["ticker"] for n in news_items[:10]])) or ["NVDA", "SPY", "AAPL", "TSLA", "MSFT"]

    # Discover recent trading dates via SPY
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    api_key, api_secret = alpaca_keys()
    client = StockHistoricalDataClient(api_key, api_secret)

    end_dt = datetime.now() - timedelta(minutes=16)
    start_dt = end_dt - timedelta(days=int(days * 1.8) + 7)
    req = StockBarsRequest(
        symbol_or_symbols=list(dict.fromkeys(["SPY"] + tickers)),
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=start_dt,
        end=end_dt,
        feed="iex",
    )
    raw_df = client.get_stock_bars(req).df
    if raw_df is None or raw_df.empty:
        return JSONResponse({"error": "No historical bars returned from Alpaca."}, status_code=404)

    syms_present = set(raw_df.index.get_level_values("symbol"))
    if "SPY" not in syms_present:
        return JSONResponse({"error": "SPY reference bars unavailable."}, status_code=404)

    spy_sub = raw_df.xs("SPY", level="symbol")
    spy_idx = spy_sub.index.tz_convert("America/New_York") if spy_sub.index.tz else spy_sub.index.tz_localize("UTC").tz_convert("America/New_York")
    trading_dates = sorted(set(spy_idx.date))[-days:]

    rule_map = {"1m": "1min", "2m": "2min", "3m": "3min", "5m": "5min"}
    rule = rule_map.get(tf, "1min")

    all_trades: List[Dict[str, Any]] = []
    for tkr in tickers:
        if tkr not in syms_present:
            continue
        sub = raw_df.xs(tkr, level="symbol").copy()
        sub.columns = [c.lower() for c in sub.columns]
        sub.index = sub.index.tz_convert("America/New_York") if sub.index.tz else sub.index.tz_localize("UTC").tz_convert("America/New_York")
        sub = sub.sort_index().between_time("09:30", "16:00")
        if rule != "1min":
            pieces = []
            for _, grp in sub.groupby(sub.index.date):
                r = grp.resample(rule, origin="start_day", offset="30min").agg(
                    open=("open", "first"), high=("high", "max"), low=("low", "min"),
                    close=("close", "last"), volume=("volume", "sum"),
                ).dropna(subset=["open", "close"])
                if not r.empty:
                    pieces.append(r)
            sub = pd.concat(pieces).sort_index() if pieces else pd.DataFrame()
        if len(sub) < 60:
            continue

        df_ind = enrich_all_indicators(sub)
        for d in trading_dates:
            day_df = df_ind[df_ind.index.date == d]
            if len(day_df) < 20:
                continue
            meta = {
                "ticker": tkr, "display_name": tkr, "sentiment": "NEUTRAL",
                "headline": "", "session_date": str(d), "tick_size": 0.01, "atr_stop_mult": 0.35,
            }
            trace = _dispatch_strategy(strategy, day_df, meta, tf=tf, base_risk=base_risk)
            # Extract closed trades with exact entry/exit times from events & final bar
            final_bar = trace["bars"][-1] if trace["bars"] else None
            if not final_bar or not final_bar["closed_trades"]:
                continue
            for ct in final_bar["closed_trades"]:
                pnl_val = float(ct.get("pnl", 0.0))
                all_trades.append({
                    "date": str(d),
                    "ticker": tkr,
                    "strategy": strategy,
                    "setup": ct.get("setup", strategy),
                    "timeframe": tf,
                    "side": ct.get("dir", "LONG"),
                    "entry_bar": ct.get("entry_bar"),
                    "entry_time": ct.get("entry_time", "10:00"),
                    "exit_time": ct.get("exit_time", "15:55"),
                    "entry_price": ct.get("entry", 0.0),
                    "exit_price": ct.get("exit", 0.0),
                    "initial_stop": ct.get("initial_stop", 0.0),
                    "qty": ct.get("qty", 0),
                    "r_multiple": ct.get("r_multiple", round(pnl_val / max(base_risk, 1.0), 3)),
                    "pnl": round(pnl_val, 2),
                    "exit_reason": ct.get("reason", ""),
                    "sentiment": "NEUTRAL",
                })

    all_trades.sort(key=lambda x: (x["date"], x["entry_time"]))
    metrics = _compute_trade_metrics(all_trades)

    # Persist CSV so it shows up in Saved Historic Logs too
    os.makedirs(LOGS_DIR, exist_ok=True)
    saved_name = f"backtest_{strategy}_{tf}_{days}d_trades_{datetime.now().strftime('%H%M%S')}.csv"
    if all_trades:
        pd.DataFrame(all_trades).to_csv(os.path.join(LOGS_DIR, saved_name), index=False)

    return JSONResponse({
        "file": saved_name if all_trades else None,
        "strategy": strategy,
        "timeframe": tf,
        "window": f"{trading_dates[0]} -> {trading_dates[-1]}",
        "tickers_tested": len(tickers),
        "metrics": metrics,
        "trades": all_trades,
    })


# ==============================================================================
# TICKER INTEL: NEWS & FUNDAMENTALS (MYSQL GOTTI + YFINANCE AUTOMATIC FALLBACK)
# ==============================================================================

_INTEL_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def _fmt_large_num(val) -> str:
    if val is None:
        return "—"
    try:
        v = float(val)
        if np.isnan(v):
            return "—"
        if abs(v) >= 1e12:
            return f"${v / 1e12:.2f}T"
        if abs(v) >= 1e9:
            return f"${v / 1e9:.2f}B"
        if abs(v) >= 1e6:
            return f"${v / 1e6:.2f}M"
        return f"${v:,.0f}"
    except Exception:
        return "—"


def _fmt_pct(val) -> str:
    if val is None:
        return "—"
    try:
        v = float(val)
        return "—" if np.isnan(v) else f"{v * 100:+.1f}%"
    except Exception:
        return "—"


def _fetch_ticker_intel(ticker: str) -> Dict[str, Any]:
    tkr = ticker.upper().strip()
    if tkr in ("DEMO_LONG", "DEMO_SHORT"):
        return {
            "ticker": tkr,
            "source": "DEMO",
            "profile": {
                "name": "Micro E-mini S&P 500 Futures (Textbook Demo)",
                "sector": "Index Futures",
                "industry": "Equity Index Derivatives",
                "exchange": "CME",
                "summary": "Synthetic 55-bar textbook session modeling John Kurisko's 08/08 HPS Quad Divergence inside an organized parallel channel. Switch to any US equity (e.g. NVDA, AAPL, TSLA, COF, GS) to load live fundamentals & news.",
            },
            "fundamentals": {
                "Market Cap": "Index",
                "P/E (TTM)": "—",
                "Forward P/E": "—",
                "Rev Growth": "—",
                "Profit Margin": "—",
                "Beta": "1.00",
                "52W Range": "—",
                "Analyst Rating": "DEMO",
                "Target Price": "—",
                "DB Thesis": "Demo Mode — Select any real ticker for live MySQL + YFinance fundamentals.",
            },
            "news": [
                {
                    "date": "2026-11-25",
                    "source": "Kurisko Blueprint",
                    "sentiment": "POSITIVE" if tkr == "DEMO_LONG" else "NEGATIVE",
                    "title": "Textbook 08/08 Quad Divergence — Organized Channel Pullback & Breakout Runner",
                    "summary": "All 4 stochastic bands drop below 20 inside a downward channel, stage a relief bounce, print a divergence hook inside the channel, take first profits when the 9,3 rotates back above 80, and trail the rest (exit timing depends on the bigger trend).",
                    "url": "",
                }
            ],
            "signals": [],
        }

    import time as _t
    now_ts = _t.time()
    if tkr in _INTEL_CACHE and (now_ts - _INTEL_CACHE[tkr][0]) < 300:
        return _INTEL_CACHE[tkr][1]

    profile = {"name": tkr, "sector": "—", "industry": "—", "exchange": "US", "summary": ""}
    fundamentals: Dict[str, Any] = {}
    news_items: List[Dict[str, Any]] = []
    signals_items: List[Dict[str, Any]] = []
    sources_used: List[str] = []

    # 1. Try MySQL `gotti` DB first (news, fundamental_analysis, signals, available_tickers)
    conn = None
    try:
        import pymysql
        conn = pymysql.connect(**db_params(), connect_timeout=2)
        cur = conn.cursor()
        cur.execute("SELECT name, exchange, sector FROM available_tickers WHERE ticker = %s LIMIT 1", (tkr,))
        row_at = cur.fetchone()
        if row_at:
            profile["name"] = row_at[0] or tkr
            profile["exchange"] = row_at[1] or "US"
            profile["sector"] = row_at[2] or "—"

        cur.execute("SELECT date, data FROM fundamental_analysis WHERE ticker = %s ORDER BY date DESC LIMIT 1", (tkr,))
        row_fa = cur.fetchone()
        if row_fa and row_fa[1]:
            fa_obj = json.loads(row_fa[1]) if isinstance(row_fa[1], str) else row_fa[1]
            fundamentals["DB Rating"] = str(fa_obj.get("rating") or fa_obj.get("recommendation") or fa_obj.get("signal") or "—")
            fundamentals["DB Score"] = str(fa_obj.get("score") or fa_obj.get("confidence") or "—")
            thesis = fa_obj.get("summary") or fa_obj.get("thesis") or fa_obj.get("analysis") or ""
            if thesis:
                fundamentals["DB Thesis"] = str(thesis)[:420]

        cur.execute("SELECT date, data FROM news WHERE ticker = %s ORDER BY date DESC LIMIT 12", (tkr,))
        for d, raw_n in cur.fetchall():
            n_obj = json.loads(raw_n) if isinstance(raw_n, str) else (raw_n or {})
            news_items.append({
                "date": str(d),
                "source": str(n_obj.get("source") or n_obj.get("publisher") or "Gotti News"),
                "sentiment": str(n_obj.get("sentiment") or "NEUTRAL").upper(),
                "title": str(n_obj.get("headline") or n_obj.get("title") or ""),
                "summary": str(n_obj.get("summary") or n_obj.get("content") or "")[:240],
                "url": str(n_obj.get("url") or n_obj.get("link") or ""),
            })

        cur.execute("SELECT signal_date, signal_position, sentiment FROM signals WHERE ticker = %s ORDER BY signal_date DESC LIMIT 5", (tkr,))
        for d, sp, raw_s in cur.fetchall():
            s_obj = json.loads(raw_s) if isinstance(raw_s, str) else (raw_s or {})
            signals_items.append({
                "date": str(d),
                "position": str(sp),
                "headline": str(s_obj.get("headline", "")),
                "sentiment": str(s_obj.get("news_sentiment", sp)).upper(),
            })
        sources_used.append("MySQL")
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()

    # 2. Enrich / fallback via yfinance (always gives rich live fundamentals + latest headlines)
    try:
        import yfinance as yf
        yt = yf.Ticker(tkr)
        info = yt.info or {}
        if info:
            profile["name"] = info.get("longName") or info.get("shortName") or profile["name"]
            profile["sector"] = info.get("sector") or profile["sector"]
            profile["industry"] = info.get("industry") or profile["industry"]
            profile["exchange"] = info.get("exchange") or profile["exchange"]
            if info.get("longBusinessSummary"):
                raw_sum = str(info["longBusinessSummary"])
                profile["summary"] = (raw_sum[:520].rsplit(".", 1)[0] + ".") if len(raw_sum) > 520 and "." in raw_sum[:520] else raw_sum[:520]

            fundamentals.update({
                "Market Cap": _fmt_large_num(info.get("marketCap")),
                "P/E (TTM)": f"{info['trailingPE']:.2f}" if info.get("trailingPE") else "—",
                "Forward P/E": f"{info['forwardPE']:.2f}" if info.get("forwardPE") else "—",
                "EPS (TTM)": f"${info['trailingEps']:.2f}" if info.get("trailingEps") is not None else "—",
                "Rev Growth": _fmt_pct(info.get("revenueGrowth")),
                "Profit Margin": _fmt_pct(info.get("profitMargins")),
                "Beta": f"{info['beta']:.2f}" if info.get("beta") is not None else "—",
                "52W Range": (
                    f"${info['fiftyTwoWeekLow']:.2f} – ${info['fiftyTwoWeekHigh']:.2f}"
                    if info.get("fiftyTwoWeekLow") and info.get("fiftyTwoWeekHigh") else "—"
                ),
                "Analyst Rating": str(info.get("recommendationKey", "—")).upper().replace("_", " "),
                "Target Price": f"${info['targetMeanPrice']:.2f}" if info.get("targetMeanPrice") else "—",
            })
            sources_used.append("YFinance")

        if len(news_items) < 6:
            yf_news = yt.news or []
            for item in yf_news[:10]:
                content = item.get("content", item)
                title = content.get("title") or item.get("title") or ""
                if not title:
                    continue
                pub = content.get("provider", {}).get("displayName") if isinstance(content.get("provider"), dict) else (item.get("publisher") or "Yahoo Finance")
                pub_date = content.get("pubDate") or ""
                if not pub_date and item.get("providerPublishTime"):
                    pub_date = datetime.fromtimestamp(item["providerPublishTime"]).strftime("%Y-%m-%d %H:%M")
                else:
                    pub_date = str(pub_date)[:16].replace("T", " ")
                url = ""
                if isinstance(content.get("canonicalUrl"), dict):
                    url = content["canonicalUrl"].get("url", "")
                elif item.get("link"):
                    url = item["link"]
                news_items.append({
                    "date": pub_date or "Recent",
                    "source": str(pub),
                    "sentiment": "NEWS",
                    "title": str(title),
                    "summary": str(content.get("summary") or "")[:220],
                    "url": str(url),
                })
    except Exception:
        pass

    # 3. Enrich news via Alpaca News API (Benzinga real-time headlines) when MySQL/YFinance has < 5 articles
    if len(news_items) < 5:
        try:
            from alpaca.data.historical import NewsClient
            from alpaca.data.requests import NewsRequest
            api_key, api_secret = alpaca_keys()
            if api_key and api_secret:
                nc = NewsClient(api_key, api_secret)
                n_res = nc.get_news(NewsRequest(symbols=tkr, limit=10))
                n_list = getattr(n_res, "news", None) or (n_res.data.get("news", []) if hasattr(n_res, "data") else [])
                for item in n_list:
                    headline = getattr(item, "headline", "") or (item.get("headline", "") if isinstance(item, dict) else "")
                    if not headline:
                        continue
                    created = getattr(item, "created_at", "") or (item.get("created_at", "") if isinstance(item, dict) else "")
                    src = getattr(item, "source", "Benzinga") or "Benzinga"
                    summ = getattr(item, "summary", "") or ""
                    url = getattr(item, "url", "") or ""
                    news_items.append({
                        "date": str(created)[:16].replace("T", " "),
                        "source": str(src),
                        "sentiment": "NEWS",
                        "title": str(headline),
                        "summary": str(summ)[:220],
                        "url": str(url),
                    })
                if n_list and "Alpaca News" not in sources_used:
                    sources_used.append("Alpaca News")
        except Exception:
            pass

    result = {
        "ticker": tkr,
        "source": " + ".join(sources_used) if sources_used else "UNAVAILABLE",
        "profile": profile,
        "fundamentals": fundamentals,
        "news": news_items[:12],
        "signals": signals_items,
    }
    _INTEL_CACHE[tkr] = (now_ts, result)
    return result


@app.get("/api/ticker/intel")
async def api_ticker_intel(ticker: str = Query("NVDA")):
    data = await asyncio.to_thread(_fetch_ticker_intel, ticker)
    return JSONResponse(data)


# Duplicate-order guard shared by ALL /ws/live connections, so a browser reconnect
# (or a second tab) never re-submits the order for a bar that already traded.
_EXECUTED_BARS: Dict[str, float] = {}
_EXECUTED_BARS_LOCK = threading.Lock()
_EXECUTED_BARS_TTL_S = 2 * 24 * 3600


def _claim_bar_for_order(ticker: str, session_date: str, bar_time: str) -> bool:
    """Atomically claims (ticker, bar). Returns False if any connection already traded it."""
    key = f"{ticker}|{session_date}|{bar_time}"
    now = time.time()
    with _EXECUTED_BARS_LOCK:
        for k in [k for k, t in _EXECUTED_BARS.items() if now - t > _EXECUTED_BARS_TTL_S]:
            del _EXECUTED_BARS[k]
        if key in _EXECUTED_BARS:
            return False
        _EXECUTED_BARS[key] = now
        return True


def _auto_trade_order(tkr: str, latest_bar: Dict[str, Any]) -> Optional[Tuple[str, int, Optional[float], Optional[float]]]:
    """
    Maps the bar's explicit (action_kind, action_dir) to an order:
      ENTRY +1 -> buy, ENTRY -1 -> sell (short), EXIT -> flatten.
    PARTIAL (TP1 scale-out / stop ratchet) sends nothing: the broker bracket legs manage it.
    """
    kind = latest_bar.get("action_kind")
    direction = int(latest_bar.get("action_dir") or 0)
    if kind == "ENTRY" and direction in (1, -1):
        pos_info = latest_bar.get("pos") or {}
        qty = int(pos_info.get("shares") or 1)
        return ("buy" if direction == 1 else "sell", qty, pos_info.get("stop_price"), pos_info.get("tp_price"))
    if kind == "EXIT":
        return ("flatten", 1, None, None)
    return None


@app.websocket("/ws/live")
async def ws_live_engine(
    ws: WebSocket,
    ticker: str = Query("NVDA"),
    strategy: str = Query("kurisko_quad"),
    tf: str = Query("1m"),
    auto_trade: bool = Query(False),
    base_risk: float = Query(250.0),
):
    """
    Real-time live engine loop over WebSocket:
      - Streams latest Alpaca bars and live Behavior Tree state every 5s
      - Paper-account telemetry is only included once the client is authenticated
      - `auto_trade=true` REQUIRES the TERMINAL_API_KEY, sent either as the
        Sec-WebSocket-Protocol value or as the first message
        `{"type": "auth", "api_key": "..."}` (never in the query string).
        Orders are deduped per (ticker, bar) across all connections.
    """
    if not _ws_origin_allowed(ws):
        await ws.close(code=1008)
        return

    offered = ws.scope.get("subprotocols") or []
    proto_key = next((p for p in offered if _terminal_key_valid(p)), None)
    await ws.accept(subprotocol=proto_key)
    authed = proto_key is not None
    tkr = ticker.upper().strip()

    if auto_trade and not authed:
        try:
            first = await asyncio.wait_for(ws.receive_json(), timeout=10)
            authed = isinstance(first, dict) and _terminal_key_valid(str(first.get("api_key") or ""))
        except Exception:
            authed = False
        if not authed:
            reason = (
                "TERMINAL_API_KEY is not configured on the server"
                if not os.getenv("TERMINAL_API_KEY")
                else "Invalid or missing API key for auto-trade"
            )
            try:
                await ws.send_json({"type": "error", "auth": "required", "error": reason})
                await ws.close(code=4401)
            except Exception:
                pass
            return

    client_gone = False

    async def _client_listener():
        """Accepts a late auth message (monitor mode) and notices client disconnects."""
        nonlocal authed, client_gone
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                try:
                    obj = json.loads(msg.get("text") or "")
                except ValueError:
                    continue
                if isinstance(obj, dict) and obj.get("type") == "auth" and _terminal_key_valid(str(obj.get("api_key") or "")):
                    authed = True
        except Exception:
            pass
        finally:
            client_gone = True

    listener = asyncio.create_task(_client_listener())
    locked_acct = {"connected": False, "paper": True, "locked": True, "error": "API key required", "positions": []}

    try:
        while not client_gone:
            acct = await asyncio.to_thread(_fetch_live_account_snapshot) if authed else locked_acct
            today_str = date.today().strftime("%Y-%m-%d")

            if tkr in ("DEMO_LONG", "DEMO_SHORT"):
                df, meta = build_textbook_demo(direction=1 if tkr == "DEMO_LONG" else -1)
                payload = _dispatch_strategy(strategy, df, meta, tf="1m", base_risk=base_risk)
            else:
                df = await asyncio.to_thread(fetch_alpaca_session, tkr, today_str, tf)
                if df.empty:
                    await ws.send_json({"type": "status", "error": f"Waiting for live bars on {tkr}...", "account": acct, "ts": datetime.now().strftime("%H:%M:%S")})
                    await asyncio.sleep(5)
                    continue
                meta = {
                    "ticker": tkr,
                    "display_name": f"{tkr} • LIVE {STRATEGY_BY_ID.get(strategy, STRATEGY_BY_ID['kurisko_quad'])['short']}",
                    "sentiment": "LIVE",
                    "headline": f"LIVE STREAM ({'PAPER AUTO' if auto_trade else 'MONITOR ONLY'}) • {tf.upper()}",
                    "session_date": str(df.index[-1].date()),
                    "tick_size": 0.01,
                    "atr_stop_mult": 0.35,
                }
                payload = await asyncio.to_thread(_dispatch_strategy, strategy, df, meta, tf, base_risk, True)

            order_event = None
            latest_bar = payload["bars"][-1] if payload["bars"] else None
            if auto_trade and authed and latest_bar and tkr not in ("DEMO_LONG", "DEMO_SHORT"):
                order = _auto_trade_order(tkr, latest_bar)
                if order is not None and _claim_bar_for_order(tkr, payload["meta"]["session_date"], latest_bar["time"]):
                    side, qty, stop_px, tp_px = order
                    try:
                        order_event = await asyncio.to_thread(_submit_paper_order, tkr, side, qty, stop_px, tp_px)
                    except Exception as oe:
                        # The bar stays claimed: a rejected order is reported once, not retried every tick.
                        order_event = {"status": "ORDER_ERROR", "symbol": tkr, "error": str(oe)}

            await ws.send_json({
                "type": "tick",
                "ts": datetime.now().strftime("%H:%M:%S"),
                "auto_trade": auto_trade,
                "account": acct,
                "order_event": order_event,
                "payload": payload,
            })
            await asyncio.sleep(5)
    except WebSocketDisconnect:
        return
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "error": str(e)})
        except Exception:
            pass
    finally:
        listener.cancel()
