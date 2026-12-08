"""
Safety tests for services/live_news_trader_service.py (mocked Alpaca TradingClient, no network/DB):
market calendar (holiday / early close), verified broker closes, reject blacklist, L1 opt-in,
pre-market queue expiry, atomic state writes and the singleton lock.
"""

import json
import os
import sys
import tempfile
import unittest
from datetime import date, datetime, time as dtime
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import services.live_news_trader_service as svc  # noqa: E402
from strategies.market_reactor import ReactorSignal  # noqa: E402


class FakeAPIError(Exception):
    """Mimics alpaca.common.exceptions.APIError (status_code property)."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def cal_day(d: date, close: dtime = dtime(16, 0)):
    return SimpleNamespace(date=d, open=datetime.combine(d, dtime(9, 30)), close=datetime.combine(d, close))


# Thanksgiving week 2026: 11-26 closed, 11-27 early close at 13:00.
THANKSGIVING_CALENDAR = [
    cal_day(date(2026, 11, 24)),
    cal_day(date(2026, 11, 25)),
    cal_day(date(2026, 11, 27), close=dtime(13, 0)),
    cal_day(date(2026, 11, 30)),
    cal_day(date(2026, 12, 1)),
]

DECEMBER_CALENDAR = [
    cal_day(date(2026, 12, 3)),
    cal_day(date(2026, 12, 4)),
    cal_day(date(2026, 12, 7)),
    cal_day(date(2026, 12, 8)),
    cal_day(date(2026, 12, 9)),
]


def make_signal(ticker: str, side: str = "BUY", signal_date=None) -> ReactorSignal:
    return ReactorSignal(
        ticker=ticker, signal_position=side, fundamental_sentiment="BUY", news_sentiment="POSITIVE",
        headline="test", fundamental_confidence=0.8, news_conviction=0.8, composite_conviction=0.8,
        is_eligible=True, selector_id=1, selector_name="Macro Alignment", sr_timeframe="1H",
        resolution_code="1H", trading_style="day_trading", gemini_rating=4, gemini_impact="High",
        raw_signal_id=f"sig-{ticker}", signal_date=signal_date,
    )


class LiveTraderTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = self._tmp.name
        self.state_file = os.path.join(self.tmp, "live_trader_state.json")
        patches = [
            mock.patch.object(svc, "STATE_FILE", self.state_file),
            mock.patch.object(svc, "HEARTBEAT_FILE", os.path.join(self.tmp, "hb.json")),
            mock.patch.object(svc, "HEARTBEAT_TOUCH_FILE", os.path.join(self.tmp, "hb")),
            mock.patch.object(svc, "get_mysql_connection", side_effect=RuntimeError("no DB in tests")),
            mock.patch.object(svc, "fetch_reactor_signals", return_value=[]),
            mock.patch.object(svc, "RealTimeSignalObserver"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.svc = self.make_service()

    def make_service(self, **kwargs) -> svc.LiveNewsTraderService:
        s = svc.LiveNewsTraderService(dry_run=True, **kwargs)
        s._notify_telegram = mock.Mock()
        s._sleep = lambda *_a, **_k: None
        return s

    def add_account(self, lvl: int, client) -> svc.EtfAccountContext:
        ctx = svc.EtfAccountContext(level=lvl, name=f"Level {lvl}", sub_account_id=f"sub-{lvl}", api_key="", api_secret="")
        ctx.trading_client = client
        self.svc.etf_accounts[lvl] = ctx
        return ctx

    def et(self, *args) -> datetime:
        return self.svc.tz_est.localize(datetime(*args))


class TestMarketCalendar(LiveTraderTestBase):
    def setUp(self):
        super().setUp()
        self.client = mock.Mock()
        self.client.get_calendar.return_value = THANKSGIVING_CALENDAR
        self.add_account(3, self.client)

    def test_holiday_is_closed(self):
        phase, _ = self.svc.get_market_session_state(self.et(2026, 11, 26, 11, 0))
        self.assertEqual(phase, "HOLIDAY")
        self.assertIsNone(self.svc.get_session_bounds(self.et(2026, 11, 26, 11, 0)))

    def test_early_close(self):
        self.assertEqual(self.svc.get_market_session_state(self.et(2026, 11, 27, 12, 0))[0], "REGULAR_TRADING")
        self.assertEqual(self.svc.get_market_session_state(self.et(2026, 11, 27, 13, 30))[0], "AFTER_HOURS")
        self.assertEqual(self.svc.get_market_session_state(self.et(2026, 11, 27, 9, 0))[0], "PRE_MARKET")
        self.assertEqual(self.svc.get_market_session_state(self.et(2026, 11, 28, 12, 0))[0], "WEEKEND")

    def test_calendar_cached_per_day(self):
        for minute in range(5):
            self.svc.get_market_session_state(self.et(2026, 11, 27, 10, minute))
        self.assertEqual(self.client.get_calendar.call_count, 1)

    def test_eod_flatten_relative_to_actual_close(self):
        pos = {"eod_flatten_time": dtime(15, 55)}
        bounds = self.svc.get_session_bounds(self.et(2026, 11, 27, 10, 0))
        self.assertEqual(self.svc._eod_flatten_dt(pos, self.et(2026, 11, 27, 10, 0), bounds[1]), self.et(2026, 11, 27, 12, 55))
        normal = self.svc.get_session_bounds(self.et(2026, 11, 25, 10, 0))
        self.assertEqual(self.svc._eod_flatten_dt(pos, self.et(2026, 11, 25, 10, 0), normal[1]), self.et(2026, 11, 25, 15, 55))

    def test_early_close_day_flattens_before_close(self):
        # dry-run: the position is booked locally; it must flatten at 12:55 on the 13:00 close day.
        self.svc.active_positions["p1"] = {
            "pos_id": "p1", "ticker": "AAPL", "side": "BUY", "entry_price": 100.0, "quantity": 5,
            "stop_loss": 95.0, "take_profit": 110.0, "initial_risk": 5.0, "eod_flatten_time": dtime(15, 55),
            "entry_time": self.et(2026, 11, 27, 9, 40), "etf_level": 3, "strategy": "ZedStrategy",
            "alpaca_order_id": None,
        }
        self.svc.manage_active_positions(self.et(2026, 11, 27, 12, 50))
        self.assertIn("p1", self.svc.active_positions)
        self.svc.manage_active_positions(self.et(2026, 11, 27, 12, 56))
        self.assertNotIn("p1", self.svc.active_positions)
        self.assertEqual(self.svc.daily_completed_trades[-1]["status"], "EOD_FLATTEN")

    def test_static_fallback_without_client(self):
        self.svc.etf_accounts.clear()
        self.assertEqual(self.svc.get_market_session_state(self.et(2026, 12, 8, 10, 0))[0], "REGULAR_TRADING")
        self.assertEqual(self.svc.get_market_session_state(self.et(2026, 12, 12, 10, 0))[0], "WEEKEND")


class TestBrokerClose(LiveTraderTestBase):
    def setUp(self):
        super().setUp()
        self.svc.dry_run = False
        self.client = mock.Mock()
        self.client.get_calendar.return_value = DECEMBER_CALENDAR
        self.client.get_orders.return_value = [SimpleNamespace(id="tp-leg"), SimpleNamespace(id="sl-leg")]
        self.add_account(3, self.client)
        self.svc._update_order_in_database = mock.Mock()
        self.pos = {
            "pos_id": "L3_ZedStrategy_TSLA_100000", "ticker": "TSLA", "side": "BUY", "entry_price": 100.0,
            "quantity": 10, "stop_loss": 97.0, "take_profit": 103.5, "initial_risk": 3.0,
            "eod_flatten_time": dtime(15, 55), "entry_time": self.et(2026, 12, 8, 10, 0), "etf_level": 3,
            "strategy": "ZedStrategy", "alpaca_order_id": "entry-1", "db_order_id": 42,
        }
        self.svc.active_positions[self.pos["pos_id"]] = self.pos

    def test_close_failure_keeps_position(self):
        self.client.get_open_position.return_value = SimpleNamespace(qty="10")
        self.client.close_position.side_effect = FakeAPIError("insufficient qty available", 403)

        self.svc.manage_active_positions(self.et(2026, 12, 8, 15, 56))

        self.assertIn(self.pos["pos_id"], self.svc.active_positions)
        self.assertEqual(self.pos["close_failures"], 1)
        self.assertEqual(self.client.close_position.call_count, svc.CLOSE_MAX_ATTEMPTS)
        self.svc._update_order_in_database.assert_not_called()
        self.assertEqual(self.svc.daily_completed_trades, [])
        self.svc._notify_telegram.assert_called()  # alert raised
        self.assertIn("CLOSE FAILED", self.svc._notify_telegram.call_args[0][0])
        # Still tracked in the persisted state as well
        with open(self.state_file, encoding="utf-8") as f:
            self.assertIn(self.pos["pos_id"], json.load(f)["active_positions"])
        # Retries are throttled (no cancel/resubmit churn every tick) ...
        self.svc.manage_active_positions(self.et(2026, 12, 8, 15, 57))
        self.assertEqual(self.client.close_position.call_count, svc.CLOSE_MAX_ATTEMPTS)
        # ... and resume after the retry interval.
        self.pos["last_close_attempt_ts"] -= svc.CLOSE_RETRY_INTERVAL_SEC + 1
        self.svc.manage_active_positions(self.et(2026, 12, 8, 15, 58))
        self.assertEqual(self.client.close_position.call_count, 2 * svc.CLOSE_MAX_ATTEMPTS)
        self.assertEqual(self.pos["close_failures"], 2)

    def test_confirmed_close_books_actual_fill(self):
        self.client.get_open_position.side_effect = [
            SimpleNamespace(qty="10"),
            FakeAPIError('{"code":40410000,"message":"position does not exist"}', 404),
        ]
        self.client.close_position.return_value = SimpleNamespace(id="close-1")
        self.client.get_order_by_id.return_value = SimpleNamespace(status="filled", filled_qty="10", filled_avg_price="101.37")

        self.svc.manage_active_positions(self.et(2026, 12, 8, 15, 56))

        self.assertNotIn(self.pos["pos_id"], self.svc.active_positions)
        self.assertEqual(self.client.cancel_order_by_id.call_count, 2)  # bracket legs cancelled first
        closed = self.svc.daily_completed_trades[-1]
        self.assertAlmostEqual(closed["exit_price"], 101.37)
        self.assertEqual(closed["exit_price_source"], "broker_fill")
        self.assertAlmostEqual(closed["profit"], 13.7)
        self.svc._update_order_in_database.assert_called_once()
        self.assertAlmostEqual(self.svc._update_order_in_database.call_args[0][1], 101.37)

    def test_bracket_position_not_closed_locally_on_tp_touch(self):
        # Broker bracket legs own TP/SL; the service must not race them with a local close.
        self.svc.get_realtime_price = mock.Mock(return_value=104.0)
        self.svc._move_broker_stop = mock.Mock(return_value=True)
        self.svc.manage_active_positions(self.et(2026, 12, 8, 11, 0))
        self.client.close_position.assert_not_called()
        self.assertIn(self.pos["pos_id"], self.svc.active_positions)

    def test_breakeven_moves_broker_stop_leg(self):
        self.svc.get_realtime_price = mock.Mock(return_value=103.2)  # +1.07R >= be_trigger 1.0
        self.pos["be_trigger_r"] = 1.0
        stop_leg = SimpleNamespace(id="sl-leg", order_type="stop", status="held")
        tp_leg = SimpleNamespace(id="tp-leg", order_type="limit", status="new")
        self.client.get_order_by_id.return_value = SimpleNamespace(legs=[tp_leg, stop_leg])

        self.svc.manage_active_positions(self.et(2026, 12, 8, 11, 0))

        self.client.replace_order_by_id.assert_called_once()
        args = self.client.replace_order_by_id.call_args[0]
        self.assertEqual(args[0], "sl-leg")
        self.assertEqual(args[1].stop_price, 100.0)
        self.assertTrue(self.pos["breakeven_ratchet"])
        self.assertEqual(self.pos["stop_loss"], 100.0)

    def test_reconcile_detects_broker_side_close(self):
        self.pos["entry_time"] = self.et(2026, 12, 8, 10, 0)
        self.client.get_all_positions.return_value = []
        self.client.get_order_by_id.return_value = SimpleNamespace(status="filled", filled_qty="10", filled_avg_price="100.0")
        tp_fill = SimpleNamespace(side="sell", filled_avg_price="103.5", filled_qty="10",
                                  filled_at=self.et(2026, 12, 8, 11, 0), legs=None)
        self.client.get_orders.return_value = [
            SimpleNamespace(side="buy", filled_avg_price="100.0", filled_qty="10",
                            filled_at=self.et(2026, 12, 8, 10, 0), legs=[tp_fill]),
        ]
        self.svc._reconcile_positions_with_broker()
        self.assertNotIn(self.pos["pos_id"], self.svc.active_positions)
        closed = self.svc.daily_completed_trades[-1]
        self.assertEqual(closed["status"], "BROKER_CLOSED")
        self.assertAlmostEqual(closed["exit_price"], 103.5)


class TestRejectBlacklist(LiveTraderTestBase):
    def setUp(self):
        super().setUp()
        self.svc.dry_run = False
        self.client = mock.Mock()
        self.add_account(3, self.client)
        self.add_account(2, self.client)
        self.svc._record_order_to_database = mock.Mock(return_value=None)
        self.sig = make_signal("WEN", "SELL")

    def trade(self, ticker="WEN", side="BUY", price=10.0, strategy="ZedStrategy"):
        sl, tp = (price * 0.97, price * 1.03) if side == "BUY" else (price * 1.03, price * 0.97)
        self.svc._execute_live_trade(
            strategy_name=strategy, ticker=ticker, side=side, entry_price=price, stop_loss=sl,
            take_profit=tp, reason="test", sig=self.sig, ctx={"trades_taken": 0},
        )

    def test_4xx_reject_blacklists_for_the_day(self):
        self.client.submit_order.side_effect = FakeAPIError('{"code":42210000,"message":"rejected"}', 422)
        self.trade()
        self.assertTrue(self.svc._is_blacklisted("WEN"))
        self.trade()
        self.trade()
        self.assertEqual(self.client.submit_order.call_count, 1)
        self.assertEqual(self.svc.active_positions, {})

    def test_5xx_is_not_blacklisted(self):
        self.client.submit_order.side_effect = FakeAPIError("server error", 503)
        self.trade()
        self.assertFalse(self.svc._is_blacklisted("WEN"))

    def test_unshortable_asset_never_submitted(self):
        self.client.get_asset.return_value = SimpleNamespace(tradable=True, shortable=False, easy_to_borrow=False)
        self.trade(side="SELL", strategy="MarketReactor_Fade")
        self.client.submit_order.assert_not_called()
        self.assertTrue(self.svc._is_blacklisted("WEN"))

    def test_hard_to_borrow_never_submitted(self):
        self.client.get_asset.return_value = SimpleNamespace(tradable=True, shortable=True, easy_to_borrow=False)
        self.trade(ticker="ALVO", side="SELL", strategy="MarketReactor_Fade")
        self.client.submit_order.assert_not_called()

    def test_sub_minimum_price_short_skipped(self):
        self.trade(ticker="CELU", side="SELL", price=0.62, strategy="MarketReactor_Fade")
        self.client.get_asset.assert_not_called()
        self.client.submit_order.assert_not_called()
        self.assertTrue(self.svc._is_blacklisted("CELU"))

    def test_shortable_asset_is_submitted(self):
        self.client.get_asset.return_value = SimpleNamespace(tradable=True, shortable=True, easy_to_borrow=True)
        self.client.submit_order.return_value = SimpleNamespace(id="o-1", status="accepted")
        self.client.get_order_by_id.return_value = SimpleNamespace(status="filled", filled_qty="1", filled_avg_price="10.0")
        self.trade(ticker="SNDX", side="SELL", strategy="MarketReactor_Fade")
        self.client.submit_order.assert_called_once()
        self.assertEqual(len(self.svc.active_positions), 1)

    def test_blacklist_survives_restart_same_day(self):
        self.svc._blacklist_ticker("LAB", "test")
        again = self.make_service()
        self.assertTrue(again._is_blacklisted("LAB"))


class TestL1OptIn(LiveTraderTestBase):
    def test_l1_not_in_defaults(self):
        self.assertNotIn(svc.L1_STRATEGY_NAME, svc.DEFAULT_STRATEGIES)
        self.assertFalse(self.svc.l1_enabled)

    def test_l1_engine_inert_when_disabled(self):
        client = mock.Mock()
        self.add_account(1, client)
        self.svc._evaluate_l1_intelligent_investor(self.et(2026, 12, 8, 11, 0), self.et(2026, 12, 8, 16, 0))
        client.assert_not_called()
        self.assertEqual(client.method_calls, [])

    def test_l1_engine_runs_when_enabled(self):
        s = self.make_service(strategies=["News_LiquiditySweep", svc.L1_STRATEGY_NAME])
        self.svc = s
        client = mock.Mock()
        client.get_all_positions.return_value = []
        self.add_account(1, client)
        s.get_realtime_price = mock.Mock(return_value=None)  # no prices -> every step skips, no orders
        s._evaluate_l1_intelligent_investor(self.et(2026, 12, 8, 11, 0), self.et(2026, 12, 8, 16, 0))
        client.get_all_positions.assert_called()
        client.submit_order.assert_not_called()

    def test_cli_default_strategies_exclude_l1(self):
        lock = mock.Mock()
        lock.acquire.return_value = True
        with mock.patch.object(sys, "argv", ["live_news_trader_service.py"]), \
                mock.patch.object(svc, "_SingletonLock", return_value=lock), \
                mock.patch.object(svc, "LiveNewsTraderService") as service_cls:
            svc.main()
        self.assertNotIn(svc.L1_STRATEGY_NAME, service_cls.call_args.kwargs["strategies"])
        lock.release.assert_called_once()

    def test_live_mode_requires_allow_flag(self):
        env = {k: v for k, v in os.environ.items() if k != "ALLOW_LIVE_TRADING"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(sys, "argv", ["x", "--mode", "live"]), \
                mock.patch.object(svc, "_SingletonLock") as lock_cls:
            with self.assertRaises(SystemExit) as cm:
                svc.main()
        self.assertEqual(cm.exception.code, 2)
        lock_cls.assert_not_called()

    def test_l1_state_round_trip(self):
        self.svc.l1_last_koth_mark_date = date(2026, 12, 8)
        self.svc.l1_last_rebalance_month = "2026-12"
        self.svc.l1_koth_machine.locked_v_sector["MU"] = 777.0
        self.svc._persist_state()
        again = self.make_service()
        self.assertEqual(again.l1_last_koth_mark_date, date(2026, 12, 8))
        self.assertEqual(again.l1_last_rebalance_month, "2026-12")
        self.assertEqual(again.l1_koth_machine.locked_v_sector["MU"], 777.0)
        self.assertEqual(
            sorted(again.l1_koth_machine.get_all_active_tickers()),
            sorted(self.svc.l1_koth_machine.get_all_active_tickers()),
        )

    def test_bond_month_marked_only_after_fill(self):
        s = self.make_service(strategies=[svc.L1_STRATEGY_NAME])
        s.dry_run = False
        client = mock.Mock()
        client.submit_order.return_value = SimpleNamespace(id="bond-1")
        client.get_order_by_id.return_value = SimpleNamespace(status="accepted", filled_qty="0", filled_avg_price=None)
        l1 = svc.EtfAccountContext(level=1, name="L1", sub_account_id="s", api_key="", api_secret="")
        l1.trading_client = client
        s.get_realtime_price = mock.Mock(side_effect=lambda tk: {"SPY": 600.0, "SHY": 82.0}.get(tk))
        today = date(2026, 12, 8)

        s._l1_macro_allocation(l1, today, 1_000_000.0, {})
        self.assertIsNone(s.l1_last_rebalance_month)
        self.assertEqual(s.l1_pending_bond_order["order_id"], "bond-1")
        s._l1_macro_allocation(l1, today, 1_000_000.0, {})  # still working -> no second order
        self.assertEqual(client.submit_order.call_count, 1)
        self.assertIsNone(s.l1_last_rebalance_month)

        client.get_order_by_id.return_value = SimpleNamespace(status="filled", filled_qty="3000", filled_avg_price="82.01")
        s._l1_macro_allocation(l1, today, 1_000_000.0, {})
        self.assertEqual(s.l1_last_rebalance_month, "2026-12")
        self.assertIsNone(s.l1_pending_bond_order)

    def test_l1_skips_when_price_missing(self):
        s = self.make_service(strategies=[svc.L1_STRATEGY_NAME])
        s.dry_run = False
        client = mock.Mock()
        l1 = svc.EtfAccountContext(level=1, name="L1", sub_account_id="s", api_key="", api_secret="")
        l1.trading_client = client
        s.get_realtime_price = mock.Mock(side_effect=lambda tk: 600.0 if tk == "SPY" else None)
        s._l1_macro_allocation(l1, date(2026, 12, 8), 1_000_000.0, {})
        s._l1_koth_rotation(l1, date(2026, 12, 8), 1_000_000.0, {})
        client.submit_order.assert_not_called()
        self.assertIsNone(s.l1_last_koth_mark_date)


class TestPremarketQueue(LiveTraderTestBase):
    def setUp(self):
        super().setUp()
        client = mock.Mock()
        client.get_calendar.return_value = DECEMBER_CALENDAR
        self.add_account(3, client)

    def test_expires_entries_older_than_previous_session(self):
        q = self.svc.premarket_catalyst_queue
        q["OLD"] = make_signal("OLD", signal_date="2026-11-27")
        q["THU"] = make_signal("THU", signal_date="2026-12-03")
        q["FRI"] = make_signal("FRI", signal_date="2026-12-04")
        q["SAT"] = make_signal("SAT", signal_date=None)
        self.svc.premarket_queued_on["SAT"] = "2026-12-05"
        q["NODATE"] = make_signal("NODATE", signal_date=None)

        self.svc._expire_premarket_queue(date(2026, 12, 7))  # Monday; previous session = Fri 12-04

        self.assertEqual(sorted(q), ["FRI", "SAT"])

    def test_terminal_paths_pop_queue(self):
        q = self.svc.premarket_catalyst_queue
        q["BLK"] = make_signal("BLK", signal_date="2026-12-08")
        q["DONE"] = make_signal("DONE", signal_date="2026-12-08")
        q["NOPX"] = make_signal("NOPX", signal_date="2026-12-08")
        self.svc._blacklist_ticker("BLK", "test")
        for tk in ("DONE", "NOPX"):
            self.svc.active_watchlist[tk] = {"trades_taken": 1 if tk == "DONE" else 0, "daily_atr": 1.0}
        self.svc.get_realtime_price = mock.Mock(return_value=None)
        self.svc._fetch_recent_intraday_candles = mock.Mock(return_value=(None, None))
        with mock.patch.dict(sys.modules, {"yfinance": None}):
            self.svc._evaluate_market_open_catalysts(self.et(2026, 12, 8, 9, 31))
        self.assertEqual(sorted(q), ["NOPX"])  # only the "no price yet" entry stays queued

    def test_new_day_reset_expires_stale_queue(self):
        self.svc.premarket_catalyst_queue["STALE"] = make_signal("STALE", signal_date="2026-11-27")
        self.svc._check_and_reset_daily_session(self.et(2026, 12, 8, 4, 0))
        self.assertNotIn("STALE", self.svc.premarket_catalyst_queue)


class TestAtomicState(LiveTraderTestBase):
    def test_persist_round_trip(self):
        self.svc.processed_signal_ids = {"a", "b"}
        self.svc._persist_state()
        with open(self.state_file, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(sorted(data["processed_signal_ids"]), ["a", "b"])
        self.assertEqual([n for n in os.listdir(self.tmp) if n.endswith(".tmp")], [])

    def test_failed_write_keeps_previous_file(self):
        self.svc.processed_signal_ids = {"good"}
        self.svc._persist_state()
        with open(self.state_file, "rb") as f:
            before = f.read()

        self.svc.processed_signal_ids = {"good", "new"}
        with mock.patch.object(svc.json, "dump", side_effect=RuntimeError("disk full mid-write")):
            self.svc._persist_state()  # logged, not raised

        with open(self.state_file, "rb") as f:
            self.assertEqual(f.read(), before)
        self.assertEqual([n for n in os.listdir(self.tmp) if n.endswith(".tmp")], [])

    def test_atomic_write_uses_replace(self):
        target = os.path.join(self.tmp, "x.json")
        with open(target, "w", encoding="utf-8") as f:
            f.write('{"old": true}')
        with mock.patch.object(svc.os, "replace", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                svc._atomic_write_json(target, {"new": True})
        with open(target, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"old": True})
        svc._atomic_write_json(target, {"new": True})
        with open(target, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"new": True})


class TestSingletonLock(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.lock_file = os.path.join(self._tmp.name, ".live_trader.lock")

    def conn_returning(self, value):
        cur = mock.Mock()
        cur.fetchone.return_value = (value,)
        conn = mock.Mock()
        conn.cursor.return_value = cur
        return conn, cur

    def test_mysql_lock_held_elsewhere_refuses(self):
        conn, _ = self.conn_returning(0)
        lock = svc._SingletonLock(lock_file=self.lock_file, connect=lambda: conn)
        self.assertFalse(lock.acquire())

    def test_mysql_lock_acquired_and_released(self):
        conn, cur = self.conn_returning(1)
        lock = svc._SingletonLock(lock_file=self.lock_file, connect=lambda: conn)
        self.assertTrue(lock.acquire())
        self.assertEqual(lock.mode, "mysql")
        self.assertIn("GET_LOCK", cur.execute.call_args_list[0][0][0])
        self.assertTrue(os.path.exists(self.lock_file))
        lock.release()
        self.assertFalse(os.path.exists(self.lock_file))
        self.assertIn("RELEASE_LOCK", cur.execute.call_args_list[-1][0][0])

    def test_file_fallback_blocks_second_instance(self):
        def no_db():
            raise RuntimeError("MySQL down")

        first = svc._SingletonLock(lock_file=self.lock_file, connect=no_db)
        self.assertTrue(first.acquire())
        second = svc._SingletonLock(lock_file=self.lock_file, connect=no_db)
        second.owner = {"host": "other-host", "pid": 1, "token": "other"}
        self.assertFalse(second.acquire())
        # A stale lock file (owner stopped refreshing) no longer blocks.
        old = os.path.getmtime(self.lock_file) - svc.LOCK_STALE_SEC - 5
        os.utime(self.lock_file, (old, old))
        self.assertTrue(second.acquire())


if __name__ == "__main__":
    unittest.main()
