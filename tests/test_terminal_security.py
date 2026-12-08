"""
G Terminal / API security + auto-trade execution semantics.

No network, no broker: Alpaca account / order / bar helpers are monkeypatched.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import kurisko_terminal_server as kts  # noqa: E402
from strategy_engine_registry import classify_action, enrich_all_indicators, run_generic_strategy_trace  # noqa: E402

KEY = "unit-test-terminal-key"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("TERMINAL_API_KEY", KEY)
    monkeypatch.setattr(kts, "_fetch_live_account_snapshot", lambda: {"connected": True, "paper": True, "positions": []})
    kts._EXECUTED_BARS.clear()
    return TestClient(kts.app)


# ---------------------------------------------------------------- REST auth

def test_live_routes_require_key(client):
    assert client.get("/api/live/account").status_code == 401
    assert client.get("/api/live/account", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/api/live/order", json={"ticker": "NVDA", "side": "buy"}).status_code == 401
    ok = client.get("/api/live/account", headers={"X-API-Key": KEY})
    assert ok.status_code == 200 and ok.json()["connected"] is True


def test_live_routes_fail_closed_without_configured_key(client, monkeypatch):
    monkeypatch.delenv("TERMINAL_API_KEY", raising=False)
    assert client.get("/api/live/account", headers={"X-API-Key": ""}).status_code == 503
    assert client.get("/api/live/account", headers={"X-API-Key": KEY}).status_code == 503


def test_health_and_public_routes_open(client):
    assert client.get("/health").status_code == 200
    assert client.get("/api/strategies").status_code == 200


def test_cors_only_localhost(client):
    pre = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-api-key"}
    evil = client.options("/api/live/order", headers={"Origin": "http://evil.example", **pre})
    assert "access-control-allow-origin" not in evil.headers
    local = client.options("/api/live/order", headers={"Origin": "http://localhost:3000", **pre})
    assert local.headers.get("access-control-allow-origin") == "http://localhost:3000"


# ---------------------------------------------------------------- WS auth

def test_ws_auto_trade_rejects_missing_key(client):
    with client.websocket_connect("/ws/live?ticker=DEMO_LONG&auto_trade=true") as ws:
        ws.send_json({"type": "auth", "api_key": "nope"})
        msg = ws.receive_json()
        assert msg["auth"] == "required"
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 4401


def test_ws_auto_trade_accepts_first_message_key(client):
    with client.websocket_connect("/ws/live?ticker=DEMO_LONG&auto_trade=true") as ws:
        ws.send_json({"type": "auth", "api_key": KEY})
        msg = ws.receive_json()
        assert msg["type"] == "tick" and msg["account"]["connected"] is True


def test_ws_auto_trade_accepts_subprotocol_key(client):
    with client.websocket_connect("/ws/live?ticker=DEMO_LONG&auto_trade=true", subprotocols=[KEY]) as ws:
        msg = ws.receive_json()
        assert msg["type"] == "tick"


def test_ws_monitor_without_key_hides_account(client):
    with client.websocket_connect("/ws/live?ticker=DEMO_LONG") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "tick" and msg["account"].get("locked") is True


def test_ws_rejects_foreign_origin(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/live?ticker=DEMO_LONG", headers={"Origin": "http://evil.example"}) as ws:
            ws.receive_json()


# ---------------------------------------------------------------- execution semantics

def test_classify_action_uses_position_direction():
    assert classify_action(None, 0, 0) == (None, 0)
    assert classify_action("FUNDAMENTAL_FADE", 0, -1) == ("ENTRY", -1)
    assert classify_action("FUNDAMENTAL_FADE", 0, 1) == ("ENTRY", 1)
    assert classify_action("MACD_BEAR_CROSS", 0, -1) == ("ENTRY", -1)
    assert classify_action("STOP_LOSS", -1, 0) == ("EXIT", -1)
    assert classify_action("TP1_PARTIAL_50", 1, 1) == ("PARTIAL", 1)


def test_auto_trade_order_mapping():
    short_entry = {"action": "KEY_LEVEL_REJECT_SHORT", "action_kind": "ENTRY", "action_dir": -1,
                   "pos": {"shares": 40, "stop_price": 101.0, "tp_price": 95.0}}
    assert kts._auto_trade_order("NVDA", short_entry) == ("sell", 40, 101.0, 95.0)
    fade_long = {"action": "FUNDAMENTAL_FADE", "action_kind": "ENTRY", "action_dir": 1, "pos": {"shares": 7}}
    assert kts._auto_trade_order("NVDA", fade_long)[0] == "buy"
    assert kts._auto_trade_order("NVDA", {"action": "STOP_LOSS", "action_kind": "EXIT", "action_dir": 1}) == ("flatten", 1, None, None)
    assert kts._auto_trade_order("NVDA", {"action": "TP1_PARTIAL_50", "action_kind": "PARTIAL", "action_dir": 1}) is None


def test_duplicate_guard_is_shared_across_connections():
    kts._EXECUTED_BARS.clear()
    assert kts._claim_bar_for_order("NVDA", "2026-12-08", "10:31") is True
    assert kts._claim_bar_for_order("NVDA", "2026-12-08", "10:31") is False  # reconnect / second tab
    assert kts._claim_bar_for_order("NVDA", "2026-12-08", "10:32") is True
    assert kts._claim_bar_for_order("AMD", "2026-12-08", "10:31") is True


def _session(n=120, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-12-07 09:30", periods=n, freq="1min", tz="America/New_York")
    close = 100 + np.cumsum(rng.normal(0, 0.25, n))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame({
        "open": open_, "high": np.maximum(open_, close) + 0.1, "low": np.minimum(open_, close) - 0.1,
        "close": close, "volume": rng.integers(1_000, 50_000, n).astype(float),
    }, index=idx)


def test_trace_bars_carry_explicit_direction_for_every_action():
    df = enrich_all_indicators(_session())
    meta = {"ticker": "TEST"}
    for sid in ("macd_momentum", "market_reactor", "liquidity_sweep", "kalman_innovation"):
        trace = run_generic_strategy_trace(sid, df, meta, tf="1m")
        for b in trace["bars"]:
            if b["action"]:
                assert b["action_kind"] in ("ENTRY", "EXIT", "PARTIAL")
                assert b["action_dir"] in (1, -1)
                if b["action_kind"] == "ENTRY":
                    assert b["pos"]["direction"] == b["action_dir"]


def test_live_trace_does_not_force_close_on_latest_bar():
    df = enrich_all_indicators(_session(seed=11))
    meta = {"ticker": "TEST"}
    for sid in ("macd_momentum", "kalman_innovation", "liquidity_sweep", "pb_vwap_ema"):
        for cut in range(40, len(df)):
            live = run_generic_strategy_trace(sid, df.iloc[:cut], meta, tf="1m", eod_on_last_bar=False)
            assert live["bars"][-1]["action"] != "EOD_FLATTEN"


def test_macro_xcorr_disabled_without_real_nasdaq_column():
    df = enrich_all_indicators(_session())
    assert not df["macro_xcorr_enabled"].any()
    assert df["best_corr"].isna().all()
    trace = run_generic_strategy_trace("macro_xcorr", df, {"ticker": "TEST"}, tf="1m")
    assert all(b["action"] is None for b in trace["bars"])


def test_macro_xcorr_enabled_with_qqq_column():
    raw = _session(n=200)
    raw["qqq"] = 400 + np.cumsum(np.random.default_rng(5).normal(0, 0.3, len(raw)))
    df = enrich_all_indicators(raw)
    assert df["macro_xcorr_enabled"].all()
    assert df["best_corr"].notna().any()


# ---------------------------------------------------------------- chart API

def test_api_db_data_requires_internal_token(monkeypatch):
    import api

    monkeypatch.setattr(api, "get_db_connection", lambda: None)  # never touch MySQL
    c = TestClient(api.app)
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "unit-test-internal")
    assert c.get("/db-data").status_code == 401
    assert c.get("/db-data", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/db-data", headers={"X-API-Key": "unit-test-internal"}).status_code == 500  # auth ok, DB stubbed off
    monkeypatch.delenv("INTERNAL_SERVICE_TOKEN")
    assert c.get("/db-data", headers={"X-API-Key": "unit-test-internal"}).status_code == 503
    assert c.get("/health").status_code == 200
