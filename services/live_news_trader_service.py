"""
Live News Trading Service (services/live_news_trader_service.py)
================================================================
Continuous 24/7 service orchestrating paper (or explicitly allowed live) trading for three
segregated Alpaca ETF-tier accounts.

Key Capabilities:
- Live feedback: real-time signal observer (WebSocket + MySQL watcher) for news catalysts.
- Dual Hard Floor confidence filtering (Fundamental Confidence >= 70%, News Conviction >= 70%).
- Native Alpaca bracket orders (Entry + Take Profit + Stop Loss); breakeven ratchets move the
  broker stop leg (replace_order), not just a local number.
- Exchange calendar from Alpaca (get_calendar / get_clock, cached per day): holidays and early
  closes are respected and the EOD flatten is relative to the actual close.
- Broker closes are verified (retry + get_open_position) before P&L / DB / local state are
  finalized; failures keep the position tracked and raise a Telegram/log alert. Actual fill
  prices are recorded where the broker reports them.
- Local positions are reconciled with get_all_positions() at startup and every minute
  (broker-side bracket exits are detected and booked at their real fill price).
- Orders the broker rejects with a 4xx, and unshortable / sub-minimum-price shorts, blacklist the
  ticker for the trading day instead of being retried every tick.
- Level 1 Graham / King-of-the-Hill engine runs ONLY when "L1_IntelligentInvestor" is passed in
  --strategies (off by default); its state machines are persisted in the state file.
- Singleton: MySQL GET_LOCK('gotti_live_trader') on a dedicated connection + lock file fallback,
  so the host .bat and the container can never both trade.
- Atomic state writes; heartbeat file `logs/live_trader_heartbeat` touched every loop iteration
  (the compose healthcheck checks its mtime) plus `logs/live_trader_heartbeat.json` telemetry.
"""

import copy
import dataclasses
import os
import sys
import time
import json
import socket
import logging
import signal
import argparse
import uuid
from enum import Enum
from math import floor
from datetime import datetime, date, time as dtime, timedelta, timezone
from typing import Dict, List, Optional, Any, Set, Tuple

import pandas as pd
import pytz
from dotenv import load_dotenv

# Ensure root directory is on sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def _load_root_env() -> None:
    """Load the single Gotti env file: $GOTTI_ENV_FILE, else the first .env found walking UP from
    the repo's parent directory (E:\\repos\\.env on the host). Never overrides real env vars; in
    Docker nothing is found and the compose-injected environment is used. The per-repo .env is
    deliberately NOT read."""
    explicit = os.getenv("GOTTI_ENV_FILE")
    if explicit:
        load_dotenv(explicit, override=False)
        return
    parent = os.path.dirname(BASE_DIR)
    while True:
        candidate = os.path.join(parent, ".env")
        if os.path.isfile(candidate):
            load_dotenv(candidate, override=False)
            return
        up = os.path.dirname(parent)
        if up == parent:
            return
        parent = up


_load_root_env()

import html
import requests
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest, StockLatestBarRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest,
    TakeProfitRequest,
    StopLossRequest,
    GetOrdersRequest,
    GetCalendarRequest,
    ClosePositionRequest,
    ReplaceOrderRequest,
    GetOrderByIdRequest,
)
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, QueryOrderStatus

from lumibot.brokers import Alpaca
from lumibot.entities import Asset

from strategies.market_reactor import (
    get_mysql_connection,
    MarketReactorClassifier,
    ReactorSignal,
    fetch_reactor_signals,
)
from strategies.risk_management import calculate_atr
from services.signal_observer import RealTimeSignalObserver
from strategies.high_beta_catalyst_open import (
    CatalystConfluenceEngine,
    check_7day_consecutive_volatility,
)
from strategies.institutional_v_recovery import compute_vwap
import strategies.intelligent_investor_engine as _iie
from strategies.intelligent_investor_engine import (
    MacroState,
    SectorRouter,
    MacroRegimeFilter,
    IntelligentInvestorStateMachine,
    SecEdgarPointInTimeAdapter,
    KingOfTheHillSlotStateMachine,
)

# Configure logging
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "live_news_trader_service.log")
HEARTBEAT_FILE = os.path.join(LOG_DIR, "live_trader_heartbeat.json")
# Plain file whose mtime the root compose healthcheck checks (< 300 s old).
HEARTBEAT_TOUCH_FILE = os.path.join(LOG_DIR, "live_trader_heartbeat")
STATE_FILE = os.path.join(LOG_DIR, "live_trader_state.json")

# Singleton lock. The lock-file fallback lives in the repo root (NOT logs/): the repo is
# bind-mounted into the container at /app, so the host .bat and the container see the same file,
# whereas /app/logs is a different mount than the host's repo/logs.
LOCK_NAME = "gotti_live_trader"
LOCK_FILE = os.getenv("LIVE_TRADER_LOCK_FILE") or os.path.join(BASE_DIR, ".live_trader.lock")
LOCK_STALE_SEC = 300

# Strategy names. L1 (Graham / King-of-the-Hill) is opt-in and deliberately NOT a default.
L1_STRATEGY_NAME = "L1_IntelligentInvestor"
DEFAULT_STRATEGIES = [
    "News_LiquiditySweep",
    "MarketReactor_Fade",
    "ZedStrategy_Institutional",
    "MarketOpen_Catalyst",
]

# Shorts below this price are never attempted (sub-$1 shorts were rejected thousands of times).
MIN_SHORT_PRICE = float(os.getenv("LIVE_TRADER_MIN_SHORT_PRICE", "5.0"))
CLOSE_MAX_ATTEMPTS = 3
CLOSE_RETRY_INTERVAL_SEC = 60  # after a failed close, retry at most once a minute
RECONCILE_INTERVAL_SEC = 60
QQQ_REGIME_TTL_SEC = 300

# Alpaca order states that are still working (not terminal).
OPEN_ORDER_STATES = {
    "new", "accepted", "pending_new", "accepted_for_bidding", "partially_filled",
    "pending_replace", "pending_cancel", "held", "calculated", "suspended",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)
logger = logging.getLogger("LiveNewsTrader")


# ─────────────────────────────────────────────────────────────────────────────
# Small module-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def _enum_val(v: Any) -> str:
    """Lower-case string value of an Alpaca enum / str (e.g. OrderStatus.FILLED -> 'filled')."""
    if v is None:
        return ""
    return str(getattr(v, "value", v)).lower()


def _api_status(exc: BaseException) -> Optional[int]:
    """HTTP status of an Alpaca APIError (falls back to the 8-digit body code, 42210000 -> 422)."""
    try:
        sc = getattr(exc, "status_code", None)
    except Exception:
        sc = None
    if isinstance(sc, int):
        return sc
    try:
        code = int(getattr(exc, "code", None))
        if code >= 10_000_000:
            return code // 100_000
    except Exception:
        pass
    return None


def _is_client_error(exc: BaseException) -> bool:
    status = _api_status(exc)
    return status is not None and 400 <= status < 500


def _is_not_found(exc: BaseException) -> bool:
    if _api_status(exc) == 404:
        return True
    msg = str(exc).lower()
    return "position does not exist" in msg or "position not found" in msg


def _parse_date(v: Any) -> Optional[date]:
    if v is None or v == "":
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v)[:10])
    except Exception:
        return None


def _atomic_write_json(path: str, data: Any) -> None:
    """Write JSON to a temp file in the same directory, fsync, then os.replace() over `path`,
    so a crash mid-write can never leave a truncated/corrupt file behind."""
    directory = os.path.dirname(path) or "."
    tmp = os.path.join(directory, f".{os.path.basename(path)}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                # Windows: the target can be briefly open by a reader; retry.
                if attempt == 4:
                    raise
                time.sleep(0.05)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


# L1 state-machine (de)serialization. Only dataclasses / enums defined in
# strategies.intelligent_investor_engine are ever reconstructed (no pickle, no arbitrary classes).
_L1_SM_KEYS = ("cached_screen_results", "active_positions", "shock_freeze_until", "filing_settlement_until")
_L1_KOTH_KEYS = ("slots", "locked_v_sector", "cost_basis", "pending_filings", "last_drift_rebalance_month")


def _l1_encode(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return {"__enum__": type(obj).__name__, "v": obj.value}
    if isinstance(obj, datetime):
        return {"__dt__": obj.isoformat()}
    if isinstance(obj, date):
        return {"__date__": obj.isoformat()}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {"__dc__": type(obj).__name__, "f": {k: _l1_encode(v) for k, v in obj.__dict__.items()}}
    if isinstance(obj, dict):
        if all(isinstance(k, str) for k in obj):
            return {k: _l1_encode(v) for k, v in obj.items()}
        return {"__map__": [[_l1_encode(k), _l1_encode(v)] for k, v in obj.items()]}
    if isinstance(obj, (list, tuple, set)):
        return [_l1_encode(v) for v in obj]
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if hasattr(obj, "item"):  # numpy scalars
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _l1_class(name: str, want_enum: bool):
    cls = getattr(_iie, str(name), None)
    if not isinstance(cls, type):
        raise ValueError(f"unknown L1 state class {name!r}")
    if want_enum and not issubclass(cls, Enum):
        raise ValueError(f"{name!r} is not an Enum")
    if not want_enum and not dataclasses.is_dataclass(cls):
        raise ValueError(f"{name!r} is not a dataclass")
    return cls


def _l1_decode(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_l1_decode(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    if "__enum__" in obj:
        return _l1_class(obj["__enum__"], want_enum=True)(obj["v"])
    if "__dt__" in obj:
        return datetime.fromisoformat(obj["__dt__"])
    if "__date__" in obj:
        return date.fromisoformat(obj["__date__"])
    if "__map__" in obj:
        out = {}
        for k, v in obj["__map__"]:
            key = _l1_decode(k)
            out[tuple(key) if isinstance(key, list) else key] = _l1_decode(v)
        return out
    if "__dc__" in obj:
        cls = _l1_class(obj["__dc__"], want_enum=False)
        inst = cls.__new__(cls)
        inst.__dict__.update({k: _l1_decode(v) for k, v in obj.get("f", {}).items()})
        return inst
    return {k: _l1_decode(v) for k, v in obj.items()}


class _SingletonLock:
    """
    Guarantees a single live trader across the host (.bat/.ps1) and the container:
    - Primary: MySQL GET_LOCK('gotti_live_trader', 0) held on a dedicated connection for the life
      of the process (MySQL releases it automatically if the process dies).
    - Fallback (MySQL unreachable): a lock file whose mtime the owner refreshes every loop; a file
      fresher than LOCK_STALE_SEC owned by someone else blocks startup.
    """

    def __init__(self, name: str = LOCK_NAME, lock_file: Optional[str] = None,
                 stale_sec: int = LOCK_STALE_SEC, connect=None):
        self.name = name
        self.lock_file = lock_file or LOCK_FILE
        self.stale_sec = stale_sec
        self._connect = connect or get_mysql_connection
        self.conn = None
        self.mode: Optional[str] = None
        self.owner = {"host": socket.gethostname(), "pid": os.getpid(), "token": uuid.uuid4().hex}
        self._last_db_check = 0.0

    def _try_mysql(self) -> Optional[bool]:
        """True = acquired, False = held by another session, None = MySQL unavailable."""
        conn = None
        try:
            conn = self._connect()
            cur = conn.cursor()
            cur.execute("SELECT GET_LOCK(%s, 0)", (self.name,))
            row = cur.fetchone()
            cur.close()
        except Exception as e:
            logger.warning(f"[Singleton Lock] MySQL lock unavailable: {e}")
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            return None
        if row and row[0] == 1:
            self.conn = conn
            return True
        try:
            conn.close()
        except Exception:
            pass
        return False

    def _file_held_by_other(self) -> bool:
        try:
            age = time.time() - os.path.getmtime(self.lock_file)
        except OSError:
            return False
        if age >= self.stale_sec:
            return False
        try:
            with open(self.lock_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {}
        if data.get("token") == self.owner["token"]:
            return False
        if data.get("host") == self.owner["host"] and data.get("pid") == self.owner["pid"]:
            return False  # our own previous life (same container hostname + pid)
        return True

    def _write_file(self) -> None:
        try:
            _atomic_write_json(self.lock_file, {
                **self.owner, "mode": self.mode, "since": datetime.now(timezone.utc).isoformat(),
            })
        except Exception as e:
            logger.warning(f"[Singleton Lock] Could not write lock file {self.lock_file}: {e}")

    def acquire(self) -> bool:
        got = self._try_mysql()
        if got is False:
            logger.critical(f"[Singleton Lock] MySQL lock '{self.name}' is held by another live trader instance.")
            return False
        if got is None:
            if self._file_held_by_other():
                logger.critical(
                    f"[Singleton Lock] MySQL unreachable and lock file {self.lock_file} was refreshed "
                    f"< {self.stale_sec}s ago by another instance."
                )
                return False
            self.mode = "file"
        else:
            self.mode = "mysql"
        self._last_db_check = time.time()
        self._write_file()
        logger.info(f"[Singleton Lock] Acquired ({self.mode}).")
        return True

    def refresh(self) -> bool:
        """Called every loop iteration. Returns False if another instance now owns the lock."""
        try:
            os.utime(self.lock_file, None)
        except OSError:
            self._write_file()
        if time.time() - self._last_db_check < 60:
            return True
        self._last_db_check = time.time()
        if self.mode == "mysql":
            try:
                cur = self.conn.cursor()
                cur.execute("SELECT IS_USED_LOCK(%s) = CONNECTION_ID()", (self.name,))
                row = cur.fetchone()
                cur.close()
                if row and row[0] == 1:
                    return True
            except Exception as e:
                logger.warning(f"[Singleton Lock] Lock connection check failed: {e}")
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None
            got = self._try_mysql()
            if got is False:
                return False
            if got is None:
                self.mode = "file"
                logger.warning("[Singleton Lock] MySQL lost; continuing on the lock file only.")
            return True
        # File mode: upgrade to the MySQL lock as soon as MySQL is reachable again.
        got = self._try_mysql()
        if got is False:
            return False
        if got:
            self.mode = "mysql"
            self._write_file()
        return True

    def release(self) -> None:
        if self.conn is not None:
            try:
                cur = self.conn.cursor()
                cur.execute("SELECT RELEASE_LOCK(%s)", (self.name,))
                cur.fetchone()
                cur.close()
            except Exception:
                pass
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None
        try:
            with open(self.lock_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("token") == self.owner["token"]:
                os.remove(self.lock_file)
        except Exception:
            pass

class EtfAccountContext:
    """
    Represents an isolated Alpaca Paper/Live Account tied strictly to a specific ETF tier.
    Enforces strict risk sizing, portfolio isolation, and trade routing:
    - Level 3 (Diamond Hands ETF): ZedStrategy (V2) & News_LiquiditySweep ONLY (max 5% cap)
    - Level 2 (Steady Grind ETF): MarketOpen_Catalyst & MarketReactor_Fade ONLY (max 5% cap)
    - Level 1 (Boomer Haven ETF): Automated Daily 1% Index DCA (QQQ + SPY)
    """
    def __init__(
        self,
        level: int,
        name: str,
        sub_account_id: str,
        api_key: str,
        api_secret: str,
        paper: bool = True,
        initial_portfolio: float = 1000000.0,
        max_trade_pct: float = 0.05,
    ):
        self.level = level
        self.name = name
        self.sub_account_id = sub_account_id
        self.api_key = api_key
        self.api_secret = api_secret
        self.paper = paper
        self.max_trade_pct = max_trade_pct
        self.account_id: Optional[str] = None
        self.portfolio_value: float = initial_portfolio
        self.buying_power: float = initial_portfolio
        self.cash: float = initial_portfolio
        self.trading_client: Optional[TradingClient] = None
        self.broker: Optional[Alpaca] = None
        self.active_positions: Dict[str, Dict[str, Any]] = {}

        if api_key and api_secret:
            try:
                self.trading_client = TradingClient(api_key, api_secret, paper=paper)
                acct = self.trading_client.get_account()
                self.account_id = str(acct.id)
                self.portfolio_value = float(acct.portfolio_value or initial_portfolio)
                self.buying_power = float(acct.buying_power or initial_portfolio)
                self.cash = float(acct.cash or initial_portfolio)
                config = {"API_KEY": api_key, "API_SECRET": api_secret, "PAPER": paper}
                self.broker = Alpaca(config)
                logger.info(
                    f"[Alpaca ETF Connected] Level {self.level}: {self.name} | "
                    f"Account: {self.account_id} | Portfolio: ${self.portfolio_value:,.2f} | "
                    f"Cash: ${self.cash:,.2f} | BP: ${self.buying_power:,.2f}"
                )
            except Exception as e:
                logger.error(f"Failed to connect Alpaca for Level {self.level} ({self.name}): {e}")

class LiveNewsTraderService:
    """
    Continuous live trading service managing segregated multi-tier ETF accounts:
    1. Level 3 (Diamond Hands ETF): ZedStrategy (V2) & News_LiquiditySweep ONLY (5% cap).
    2. Level 2 (Steady Grind ETF): MarketOpen_Catalyst & MarketReactor_Fade ONLY (5% cap).
    3. Level 1 (Boomer Haven ETF): Graham Intelligent Investor + King-of-the-Hill rotation,
       only when "L1_IntelligentInvestor" is in the enabled strategies (off by default).
    """

    def __init__(
        self,
        paper: bool = True,
        dry_run: bool = False,
        strategies: Optional[List[str]] = None,
        initial_portfolio: float = 1000000.0,
    ):
        self.paper = paper
        self.dry_run = dry_run
        self.enabled_strategies = list(strategies) if strategies else list(DEFAULT_STRATEGIES)
        self.initial_portfolio = initial_portfolio

        self.tz_est = pytz.timezone("America/New_York")
        self.running = True
        self._sleep = time.sleep  # injectable (tests)
        self._lock: Optional[_SingletonLock] = None

        # Multi-Tier ETF Account contexts
        self.etf_accounts: Dict[int, EtfAccountContext] = {}
        self.last_subaccount_sync_time: float = 0.0
        self.last_reconcile_time: float = 0.0

        # Market calendar (Alpaca get_calendar, cached per day) + clock fallback
        self._calendar_cache: Optional[Dict[date, Tuple[datetime, datetime]]] = None
        self._calendar_cache_day: Optional[date] = None
        self._calendar_retry_at: float = 0.0
        self._clock_cache: Optional[Tuple[float, Optional[bool]]] = None

        # Tickers whose orders the broker rejected (4xx) / that cannot be shorted: ticker -> ISO day
        self.ticker_blacklist: Dict[str, str] = {}
        self._asset_cache: Dict[str, Tuple[date, Any]] = {}
        self._qqq_regime_cache: Optional[Dict[str, Any]] = None
        self._warned_at: Dict[str, float] = {}

        # Level 1 Intelligent Investor (Benjamin Graham Engine for Boomer Haven ETF)
        self.l1_state_machine = IntelligentInvestorStateMachine(
            target_holding_count=20,
            max_sector_weight=0.20,
        )
        self.l1_macro_filter = MacroRegimeFilter(default_yield_aaa=0.045)
        self.l1_koth_machine = KingOfTheHillSlotStateMachine(
            target_slot_weight=1.0 / 12.0,
            hysteresis_hurdle=5.0,
            drift_lower_bound=0.0667,
            drift_upper_bound=0.1000,
        )
        self.l1_koth_machine.initialize_day_0()  # overwritten by persisted state when available
        self.l1_universe = list(dict.fromkeys([
            # Day-0 Sector 1-6 Holdings & Standbys
            "LEN", "MDLZ", "BTI", "MU", "REGN", "CTSH",
            "CMCSA", "ES", "VZ", "CI", "BRK.B", "PYPL",
            "DOC", "O", "VICI", "CVX", "LYB", "ET",
            # Additional Conservative Blue Chips
            "KO", "PG", "PEP", "JNJ", "PFE", "MRK", "MSFT", "AAPL",
            "CAT", "DE", "HON", "MMM", "UNP", "WMT", "COST", "HD",
            "MCD", "JPM", "BAC", "NEE", "DUK", "SO", "XOM", "CVX",
            "PLD", "O", "SPG",
        ]))
        self.l1_bond_symbol = "SHY"
        self.l1_last_rebalance_month: Optional[str] = None   # "YYYY-MM", set only after the SHY fill
        self.l1_last_macro_state: Optional[MacroState] = None
        self.l1_last_evaluation_date: Optional[date] = None
        self.l1_last_koth_mark_date: Optional[date] = None
        self.l1_pending_bond_order: Optional[Dict[str, Any]] = None
        self.l1_bond_attempts: Dict[str, int] = {}

        # Legacy pointers mapped to L3 for backward compatibility
        self.broker: Optional[Alpaca] = None
        self.trading_client: Optional[TradingClient] = None
        self.data_client: Optional[StockHistoricalDataClient] = None
        self.account_id: Optional[str] = None
        self.portfolio_value: float = initial_portfolio
        self.buying_power: float = initial_portfolio

        # Telegram reporting (@gotti_trades_bot) — strictly from environment variables
        self.telegram_token = os.getenv("TELEGRAM_TRADES_BOT_TOKEN", "").strip()
        self.telegram_chat_id = (
            os.getenv("TELEGRAM_TRADES_CHAT_ID") or os.getenv("TELEGRAM_SIGNALS_CHAT_ID") or ""
        ).strip()

        # State tracking & Premarket Queue
        self.processed_signal_ids: Set[str] = set()
        self.premarket_catalyst_queue: Dict[str, ReactorSignal] = {}  # ticker -> premarket signal for open execution
        self.premarket_queued_on: Dict[str, str] = {}  # ticker -> ISO date it was queued
        self.session_signals: Dict[str, ReactorSignal] = {}  # ticker -> latest signal
        self.active_watchlist: Dict[str, Dict[str, Any]] = {}  # ticker -> technical levels & context
        self.active_positions: Dict[str, Dict[str, Any]] = {}  # pos_id -> position details
        self.daily_completed_trades: List[Dict[str, Any]] = []
        self.qualified_7day_volatility_tickers: Set[str] = set()

        self.current_session_date: Optional[date] = None

        self._setup_signal_handlers()
        self._load_persisted_state()
        self._init_broker()

        # Real-time event-driven signal observer (<5ms WebSocket + sub-second DB change detection)
        self.observer = RealTimeSignalObserver(
            on_signal_callback=None,
            db_poll_interval_sec=1.0,
        )

    @property
    def l1_enabled(self) -> bool:
        return L1_STRATEGY_NAME in self.enabled_strategies

    def _on_instant_signal_observed(self, sig: ReactorSignal):
        """Processes instant live signal (< 5ms via WS or < 1s via DB) sequentially."""
        logger.info(f"[OBSERVER EVENT] Processing instant live signal: {sig.ticker} {sig.signal_position}")
        self._process_single_signal(sig, is_historical=False)

    def _setup_signal_handlers(self):
        def handle_shutdown(signum, frame):
            logger.info(f"Received termination signal ({signum}). Initiating graceful shutdown...")
            self.running = False

        try:
            signal.signal(signal.SIGINT, handle_shutdown)
            signal.signal(signal.SIGTERM, handle_shutdown)
        except Exception:
            pass

    def _run_step(self, label: str, fn, *args, **kwargs):
        """Runs one engine step; an exception is logged and never aborts the rest of the tick
        (in particular position management / EOD flatten)."""
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            logger.error(f"[{label}] step failed: {e}", exc_info=True)
            return None

    def _warn_throttled(self, key: str, msg: str, every_sec: float = 600.0):
        now = time.time()
        if now - self._warned_at.get(key, 0.0) >= every_sec:
            self._warned_at[key] = now
            logger.warning(msg)

    def _alert(self, text: str):
        """Error log + Telegram alert for conditions that need a human (e.g. a failed close)."""
        logger.error(text)
        self._notify_telegram(f"⚠️ <b>LIVE TRADER ALERT</b>\n\n<code>{html.escape(text)}</code>")

    def _init_broker(self):
        """Initializes isolated Alpaca connections for all three ETF account tiers."""
        if self.dry_run:
            logger.info("Service started in DRY-RUN mode. Orders will be simulated and logged.")
            return

        # Each tier trades ONLY with its own ALPACA_KEY_LVLn / ALPACA_SECRET_LVLn pair.
        tiers = [
            (1, "Level 1: Boomer Haven ETF", "sub-defensive-01", 1000000.0, 0.01),
            (2, "Level 2: Steady Grind ETF", "sub-main-02", 101251.95, 0.05),
            (3, "Level 3: Diamond Hands ETF", "sub-alpha-03", 1000000.0, 0.05),
        ]
        for lvl, name, sub_id, init_pf, max_pct in tiers:
            key = os.getenv(f"ALPACA_KEY_LVL{lvl}") or ""
            secret = os.getenv(f"ALPACA_SECRET_LVL{lvl}") or ""
            if not (key and secret):
                logger.warning(f"ALPACA_KEY_LVL{lvl}/ALPACA_SECRET_LVL{lvl} not set; Level {lvl} account disabled.")
            self.etf_accounts[lvl] = EtfAccountContext(
                level=lvl,
                name=name,
                sub_account_id=sub_id,
                api_key=key,
                api_secret=secret,
                paper=self.paper,
                initial_portfolio=init_pf,
                max_trade_pct=max_pct,
            )

        # Default legacy pointers mapped to Level 3 for compatibility
        ctx_l3 = self.etf_accounts[3]
        self.trading_client = ctx_l3.trading_client
        self.broker = ctx_l3.broker
        self.account_id = ctx_l3.account_id
        self.portfolio_value = ctx_l3.portfolio_value
        self.buying_power = ctx_l3.buying_power

        # Shared market data client (SIP quotes/bars). Prefer this repo's own data key
        # (VISUALIZE_ALPACA_API_KEY on the host; compose maps it to ALPACA_API_KEY), then tier keys.
        candidates = [
            (os.getenv("VISUALIZE_ALPACA_API_KEY"), os.getenv("VISUALIZE_ALPACA_API_SECRET")),
            (os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_API_SECRET")),
        ] + [
            (os.getenv(f"ALPACA_KEY_LVL{lvl}"), os.getenv(f"ALPACA_SECRET_LVL{lvl}")) for lvl in (3, 1, 2)
        ]
        for data_key, data_secret in candidates:
            if data_key and data_secret:
                try:
                    self.data_client = StockHistoricalDataClient(data_key, data_secret)
                    logger.info("[Alpaca Market Data] StockHistoricalDataClient initialized successfully.")
                except Exception as e:
                    logger.error(f"Failed to initialize Alpaca Market Data client: {e}")
                break

        self._reconcile_positions_with_broker(startup=True)
        self.last_reconcile_time = time.time()
        self._sync_sub_accounts_database()

    def _notify_telegram(self, text: str):
        """Sends rich formatted alert to the dedicated Telegram Trades Bot (@gotti_trades_bot)."""
        if not self.telegram_token or not self.telegram_chat_id:
            return
        try:
            url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
            payload = {
                "chat_id": self.telegram_chat_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }
            requests.post(url, json=payload, timeout=5)
        except Exception as e:
            logger.debug(f"Telegram notification error: {e}")

    def _load_persisted_state(self):
        """Loads processed signal IDs, premarket queue, active positions, the daily blacklist and
        the L1 state machines from disk if available."""
        if not os.path.exists(STATE_FILE):
            return
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"Could not load state file: {e}")
            return

        try:
            self.processed_signal_ids = set(data.get("processed_signal_ids", []))

            raw_positions = data.get("active_positions", {}) or {}
            for pid, pos in raw_positions.items():
                if "entry_time" in pos and isinstance(pos["entry_time"], str):
                    pos["entry_time"] = datetime.fromisoformat(pos["entry_time"])
                if "eod_flatten_time" in pos and isinstance(pos["eod_flatten_time"], str):
                    parts = [int(x) for x in pos["eod_flatten_time"].split(":")]
                    pos["eod_flatten_time"] = dtime(*parts)
                self.active_positions[pid] = pos

            raw_premarket = data.get("premarket_catalyst_queue", {}) or {}
            for tk, sig_dict in raw_premarket.items():
                try:
                    self.premarket_catalyst_queue[tk] = ReactorSignal(**sig_dict)
                except Exception:
                    pass
            self.premarket_queued_on = {
                tk: d for tk, d in (data.get("premarket_queued_on") or {}).items()
                if tk in self.premarket_catalyst_queue
            }

            today_iso = datetime.now(self.tz_est).date().isoformat()
            self.ticker_blacklist = {
                tk: d for tk, d in (data.get("ticker_blacklist") or {}).items() if d == today_iso
            }
        except Exception as e:
            logger.warning(f"Could not fully restore state file: {e}")

        self._load_l1_state(data.get("l1"))

        logger.info(
            f"Loaded state: {len(self.processed_signal_ids)} signals, "
            f"{len(self.active_positions)} active positions, "
            f"{len(self.premarket_catalyst_queue)} queued premarket catalysts, "
            f"{len(self.ticker_blacklist)} blacklisted tickers."
        )

    def _load_l1_state(self, raw: Any):
        if not isinstance(raw, dict):
            return
        try:
            sm = _l1_decode(raw.get("state_machine") or {})
            for key in _L1_SM_KEYS:
                if key in sm:
                    setattr(self.l1_state_machine, key, sm[key])
            koth = _l1_decode(raw.get("koth") or {})
            for key in _L1_KOTH_KEYS:
                if key in koth:
                    setattr(self.l1_koth_machine, key, koth[key])
            ms = raw.get("macro_state")
            self.l1_last_macro_state = _l1_decode(ms) if ms else None
        except Exception as e:
            logger.error(
                f"[L1 State] Could not restore Graham/KOTH state machines ({e}); starting fresh. "
                f"Graham entries will skip tickers already held at the broker."
            )
        self.l1_last_rebalance_month = raw.get("last_rebalance_month")
        self.l1_last_evaluation_date = _parse_date(raw.get("last_evaluation_date"))
        self.l1_last_koth_mark_date = _parse_date(raw.get("last_koth_mark_date"))
        self.l1_pending_bond_order = raw.get("pending_bond_order")
        self.l1_bond_attempts = dict(raw.get("bond_attempts") or {})

    def _serialize_l1_state(self) -> Dict[str, Any]:
        return {
            "state_machine": _l1_encode({k: getattr(self.l1_state_machine, k, None) for k in _L1_SM_KEYS}),
            "koth": _l1_encode({k: getattr(self.l1_koth_machine, k, None) for k in _L1_KOTH_KEYS}),
            "macro_state": _l1_encode(self.l1_last_macro_state) if self.l1_last_macro_state else None,
            "last_rebalance_month": self.l1_last_rebalance_month,
            "last_evaluation_date": self.l1_last_evaluation_date.isoformat() if self.l1_last_evaluation_date else None,
            "last_koth_mark_date": self.l1_last_koth_mark_date.isoformat() if self.l1_last_koth_mark_date else None,
            "pending_bond_order": self.l1_pending_bond_order,
            "bond_attempts": self.l1_bond_attempts,
        }

    def _persist_state(self):
        """Atomically saves signal IDs, premarket queue, active positions, blacklist and L1 state."""
        try:
            serializable_positions = {}
            for pid, p in self.active_positions.items():
                cp = p.copy()
                for key in ("entry_time", "exit_time"):
                    if isinstance(cp.get(key), (datetime, date)):
                        cp[key] = cp[key].isoformat()
                if isinstance(cp.get("eod_flatten_time"), dtime):
                    cp["eod_flatten_time"] = cp["eod_flatten_time"].strftime("%H:%M:%S")
                serializable_positions[pid] = cp

            serializable_premarket = {}
            for tk, sig in self.premarket_catalyst_queue.items():
                if hasattr(sig, "__dict__"):
                    serializable_premarket[tk] = {
                        k: v for k, v in sig.__dict__.items()
                        if isinstance(v, (str, int, float, bool, list, dict, type(None)))
                    }

            data = {
                "last_saved": datetime.now(self.tz_est).isoformat(),
                "processed_signal_ids": list(self.processed_signal_ids),
                "active_positions": serializable_positions,
                "premarket_catalyst_queue": serializable_premarket,
                "premarket_queued_on": self.premarket_queued_on,
                "ticker_blacklist": self.ticker_blacklist,
                "active_positions_count": len(self.active_positions),
                "daily_trades_count": len(self.daily_completed_trades),
                "l1": self._serialize_l1_state(),
            }
            _atomic_write_json(STATE_FILE, data)
        except Exception as e:
            logger.warning(f"Could not save state file: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # BROKER RECONCILIATION
    # ─────────────────────────────────────────────────────────────────────────

    def _reconcile_positions_with_broker(self, startup: bool = False):
        """
        Reconciles local positions with get_all_positions() on every ETF account (startup + every
        RECONCILE_INTERVAL_SEC):
        - a local position the broker no longer holds was closed broker-side (bracket TP/SL fill,
          manual close) -> booked at the real exit fill price; an entry that never filled is dropped.
        - a broker position unknown locally is imported so EOD flatten / stops keep managing it.
        """
        if self.dry_run:
            return
        changed = False
        for lvl, etf_ctx in self.etf_accounts.items():
            client = etf_ctx.trading_client
            if not client:
                continue
            try:
                alpaca_positions = client.get_all_positions() or []
            except Exception as e:
                logger.warning(f"[Broker Sync L{lvl}] Could not list broker positions: {e}")
                continue
            broker_map = {str(p.symbol).upper(): p for p in alpaca_positions}

            # A) Local positions that are gone at the broker
            for pid, pos in list(self.active_positions.items()):
                if pos.get("etf_level") != lvl or str(pos.get("ticker", "")).upper() in broker_map:
                    continue
                try:
                    if self._handle_missing_broker_position(client, pos):
                        changed = True
                except Exception as e:
                    logger.error(f"[Broker Sync L{lvl}] Error reconciling {pos.get('ticker')}: {e}", exc_info=True)

            # B) Broker positions unknown locally
            if not alpaca_positions:
                if startup:
                    logger.info(f"[Broker Sync L{lvl}] No active open positions on Alpaca {etf_ctx.name}.")
                continue
            untracked = [
                p for p in alpaca_positions
                if not any(
                    str(pos.get("ticker", "")).upper() == str(p.symbol).upper() and pos.get("etf_level") == lvl
                    for pos in self.active_positions.values()
                )
            ]
            if not untracked:
                continue
            logger.info(f"[Broker Sync L{lvl}] Importing {len(untracked)} untracked broker positions from {etf_ctx.name}...")
            open_orders_map = self._open_db_orders_by_symbol(lvl)
            for p in untracked:
                self._import_broker_position(lvl, etf_ctx, p, open_orders_map)
                changed = True
        if changed:
            self._persist_state()

    def _open_db_orders_by_symbol(self, lvl: int) -> Dict[str, Dict[str, Any]]:
        open_orders_map: Dict[str, Dict[str, Any]] = {}
        conn = None
        cur = None
        try:
            conn = get_mysql_connection()
            cur = conn.cursor(dictionary=True)
            cur.execute("SELECT * FROM orders WHERE status = 'Open' AND etf_level = %s ORDER BY id DESC", (lvl,))
            for r in cur.fetchall():
                sym = str(r["symbol"]).upper()
                if sym not in open_orders_map:
                    open_orders_map[sym] = r
        except Exception as e:
            logger.warning(f"[Broker Sync L{lvl}] Could not query MySQL open orders: {e}")
        finally:
            if cur:
                cur.close()
            if conn:
                conn.close()
        return open_orders_map

    def _import_broker_position(self, lvl: int, etf_ctx: "EtfAccountContext", p: Any,
                                open_orders_map: Dict[str, Dict[str, Any]]):
        ticker = str(p.symbol).upper()
        qty = abs(int(float(p.qty)))
        side = "BUY" if float(p.qty) > 0 else "SELL"
        entry_p = float(p.avg_entry_price)

        db_record = open_orders_map.get(ticker)
        db_id = db_record["id"] if db_record else None
        strat_name = (
            db_record["name"].replace(f"[L{lvl}] ", "").replace(" Live", "")
            if db_record and db_record.get("name")
            else ("MarketOpen_Catalyst" if lvl == 2 else (L1_STRATEGY_NAME if lvl == 1 else "ZedStrategy"))
        )

        if side == "BUY":
            sl = round(entry_p * 0.970, 2)
            tp = round(entry_p * 1.035, 2)
        else:
            sl = round(entry_p * 1.030, 2)
            tp = round(entry_p * 0.965, 2)

        pos_id = f"L{lvl}_{strat_name}_{ticker}_SYNC"
        record = {
            "pos_id": pos_id,
            "alpaca_order_id": None,
            "strategy": strat_name,
            "ticker": ticker,
            "side": side,
            "entry_price": entry_p,
            "quantity": qty,
            "stop_loss": sl,
            "take_profit": tp,
            "initial_risk": abs(entry_p - sl),
            "be_trigger_r": 1.2,
            "breakeven_ratchet": False,
            "eod_flatten_time": dtime(15, 55),
            "entry_time": datetime.now(self.tz_est),
            "status": "OPEN",
            "etf_level": lvl,
            "db_order_id": db_id,
        }
        self.active_positions[pos_id] = record
        etf_ctx.active_positions[pos_id] = record
        logger.info(f"[Broker Sync L{lvl}] Reconciled active position: {ticker} ({side} {qty} @ ${entry_p:.2f})")

    def _handle_missing_broker_position(self, client: TradingClient, pos: Dict[str, Any]) -> bool:
        """A locally tracked position is not held at the broker. Returns True if local state changed."""
        entry_time = pos.get("entry_time")
        if isinstance(entry_time, datetime):
            et = entry_time if entry_time.tzinfo else self.tz_est.localize(entry_time)
            if (datetime.now(self.tz_est) - et).total_seconds() < 30:
                return False  # just submitted; give the entry time to fill

        order_id = pos.get("alpaca_order_id")
        if order_id:
            status, filled_qty, _ = self._order_fill_info(client, order_id)
            if status is None or status in OPEN_ORDER_STATES:
                return False  # unknown or still working -> check again next round
            if status != "filled" and filled_qty <= 0:
                logger.warning(
                    f"[Broker Sync L{pos.get('etf_level')}] Entry order {order_id} for {pos['ticker']} "
                    f"ended '{status}' without a fill; dropping local position."
                )
                self._finalize_close(pos, pos["entry_price"], f"ENTRY_{status.upper()}", price_source="no_fill", profit_override=0.0)
                return True

        exit_px = self._lookup_exit_fill(client, pos)
        source = "broker_fill"
        if exit_px is None:
            exit_px = self.get_realtime_price(pos["ticker"]) or pos["entry_price"]
            source = "estimate"
        logger.info(
            f"[Broker Sync L{pos.get('etf_level')}] {pos['ticker']} was closed broker-side "
            f"(exit ${exit_px:.2f}, {source})."
        )
        self._finalize_close(pos, exit_px, "BROKER_CLOSED", price_source=source)
        return True

    def _order_fill_info(self, client: TradingClient, order_id: Any) -> Tuple[Optional[str], float, Optional[float]]:
        """(status, filled_qty, filled_avg_price) of an order; status None if it cannot be read."""
        try:
            o = client.get_order_by_id(order_id)
        except Exception as e:
            logger.debug(f"Could not read order {order_id}: {e}")
            return None, 0.0, None
        status = _enum_val(getattr(o, "status", None)) or None
        try:
            filled_qty = float(getattr(o, "filled_qty", 0) or 0)
        except Exception:
            filled_qty = 0.0
        px = getattr(o, "filled_avg_price", None)
        try:
            px = float(px) if px not in (None, "") else None
        except Exception:
            px = None
        return status, filled_qty, px

    def _wait_for_fill(self, client: TradingClient, order_id: Any, polls: int = 5,
                       delay: float = 1.0) -> Tuple[Optional[str], float, Optional[float]]:
        """Polls an order until it is filled or terminal (or polls run out)."""
        status, filled_qty, px = None, 0.0, None
        for i in range(polls):
            status, filled_qty, px = self._order_fill_info(client, order_id)
            if status == "filled" or (status is not None and status not in OPEN_ORDER_STATES):
                break
            if i < polls - 1:
                self._sleep(delay)
        return status, filled_qty, px

    def _broker_position_qty(self, client: TradingClient, ticker: str) -> Optional[float]:
        """Signed broker qty for `ticker` (0.0 when flat), None when it cannot be determined."""
        try:
            p = client.get_open_position(ticker)
            return float(getattr(p, "qty", 0) or 0)
        except Exception as e:
            if _is_not_found(e):
                return 0.0
            logger.warning(f"[{ticker}] Could not read broker position: {e}")
            return None

    def _lookup_exit_fill(self, client: TradingClient, pos: Dict[str, Any]) -> Optional[float]:
        """Most recent filled exit-side order price for this position (bracket legs included)."""
        ticker = pos["ticker"]
        exit_side = "sell" if pos.get("side") == "BUY" else "buy"
        after = pos.get("entry_time") if isinstance(pos.get("entry_time"), datetime) else None
        try:
            req = GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[ticker], after=after, nested=True, limit=50)
            orders = client.get_orders(req) or []
        except Exception as e:
            logger.debug(f"[{ticker}] Could not list closed orders for exit fill: {e}")
            return None

        def walk(o):
            yield o
            for leg in (getattr(o, "legs", None) or []):
                yield from walk(leg)

        best: Optional[Tuple[Any, float]] = None
        for parent in orders:
            for o in walk(parent):
                if _enum_val(getattr(o, "side", None)) != exit_side:
                    continue
                try:
                    px = float(o.filled_avg_price) if o.filled_avg_price else None
                    fq = float(o.filled_qty or 0)
                except Exception:
                    continue
                if not px or fq <= 0:
                    continue
                ts = getattr(o, "filled_at", None) or getattr(o, "updated_at", None)
                if best is None or (ts is not None and (best[0] is None or ts > best[0])):
                    best = (ts, px)
        return best[1] if best else None

    def _sync_sub_accounts_database(self):
        """Syncs Alpaca broker balances, cash, and PnL to MySQL `sub_accounts` table."""
        conn = None
        cursor = None
        try:
            conn = get_mysql_connection()
            cursor = conn.cursor()
            for lvl, acct_ctx in self.etf_accounts.items():
                if not acct_ctx.trading_client:
                    continue
                try:
                    acct = acct_ctx.trading_client.get_account()
                    pv = float(acct.portfolio_value or acct_ctx.portfolio_value)
                    cash = float(acct.cash or acct_ctx.cash)
                    acct_ctx.portfolio_value = pv
                    acct_ctx.cash = cash
                    acct_ctx.buying_power = float(acct.buying_power or acct_ctx.buying_power)

                    cursor.execute(
                        "SELECT allocated_capital FROM sub_accounts WHERE id = %s",
                        (acct_ctx.sub_account_id,)
                    )
                    row = cursor.fetchone()
                    alloc_cap = float(row[0]) if (row and row[0]) else pv
                    if alloc_cap <= 0:
                        alloc_cap = pv

                    invested = max(0.0, round(pv - cash, 2))
                    pnl = round(pv - alloc_cap, 2)
                    pnl_pct = round((pnl / alloc_cap) * 100, 4) if alloc_cap > 0 else 0.0

                    cursor.execute("""
                        UPDATE sub_accounts
                        SET current_value = %s,
                            cash_balance = %s,
                            invested_amount = %s,
                            pnl = %s,
                            pnl_percentage = %s,
                            updated_at = NOW()
                        WHERE id = %s;
                    """, (pv, cash, invested, pnl, pnl_pct, acct_ctx.sub_account_id))
                except Exception as ex:
                    logger.debug(f"Subaccount sync error for L{lvl}: {ex}")
            conn.commit()
        except Exception as e:
            logger.warning(f"Notice updating sub_accounts table: {e}")
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def _touch_heartbeat(self):
        """Touches logs/live_trader_heartbeat; the compose healthcheck requires mtime < 300 s."""
        try:
            with open(HEARTBEAT_TOUCH_FILE, "a", encoding="utf-8"):
                pass
            os.utime(HEARTBEAT_TOUCH_FILE, None)
        except Exception as e:
            logger.debug(f"Could not touch heartbeat file: {e}")

    def _emit_heartbeat(self, status: str = "RUNNING"):
        """Touches the healthcheck file and writes structured telemetry to HEARTBEAT_FILE."""
        self._touch_heartbeat()
        now_est = datetime.now(self.tz_est)
        hb = {
            "status": status,
            "timestamp": now_est.isoformat(),
            "date": now_est.strftime("%Y-%m-%d"),
            "time": now_est.strftime("%H:%M:%S EST"),
            "paper_mode": self.paper,
            "dry_run": self.dry_run,
            "portfolio_value": self.portfolio_value,
            "buying_power": self.buying_power,
            "etf_tiers": {
                lvl: {
                    "name": ctx.name,
                    "account_id": ctx.account_id,
                    "portfolio_value": ctx.portfolio_value,
                    "cash": ctx.cash,
                    "buying_power": ctx.buying_power,
                    "positions_count": sum(
                        1 for p in self.active_positions.values()
                        if p.get("etf_level") == lvl
                    ),
                }
                for lvl, ctx in self.etf_accounts.items()
            },
            "active_positions_count": len(self.active_positions),
            "close_pending_count": sum(1 for p in self.active_positions.values() if p.get("close_failures")),
            "watchlist_count": len(self.active_watchlist),
            "processed_signals_count": len(self.processed_signal_ids),
            "premarket_catalysts_count": len(self.premarket_catalyst_queue),
            "blacklisted_tickers": sorted(self.ticker_blacklist),
            "closed_trades_today": len(self.daily_completed_trades),
            "enabled_strategies": self.enabled_strategies,
        }
        try:
            _atomic_write_json(HEARTBEAT_FILE, hb)
        except Exception:
            pass

    # ─────────────────────────────────────────────────────────────────────────
    # MARKET CALENDAR (Alpaca get_calendar / get_clock)
    # ─────────────────────────────────────────────────────────────────────────

    def _calendar_client(self) -> Optional[TradingClient]:
        for lvl in (3, 2, 1):
            ctx = self.etf_accounts.get(lvl)
            if ctx is not None and ctx.trading_client is not None:
                return ctx.trading_client
        return None

    def _to_est(self, value: datetime) -> datetime:
        if value.tzinfo is None:
            return self.tz_est.localize(value)  # Alpaca calendar times are exchange-local (ET)
        return value.astimezone(self.tz_est)

    def _static_sessions(self, today: date) -> Dict[date, Tuple[datetime, datetime]]:
        """Fallback weekday 09:30-16:00 schedule (no holiday knowledge)."""
        out = {}
        for off in range(-10, 11):
            d = today + timedelta(days=off)
            if d.weekday() < 5:
                out[d] = (
                    self.tz_est.localize(datetime.combine(d, dtime(9, 30))),
                    self.tz_est.localize(datetime.combine(d, dtime(16, 0))),
                )
        return out

    def _get_sessions(self, today: date) -> Tuple[Dict[date, Tuple[datetime, datetime]], bool]:
        """Trading sessions (open, close in ET) around `today` from Alpaca get_calendar(), which
        knows holidays and early closes. Cached per day; returns (sessions, authoritative)."""
        if self._calendar_cache is not None and self._calendar_cache_day == today:
            return self._calendar_cache, True
        client = self._calendar_client()
        if client is not None and time.time() >= self._calendar_retry_at:
            try:
                days = client.get_calendar(GetCalendarRequest(
                    start=today - timedelta(days=10), end=today + timedelta(days=10)
                ))
                sessions: Dict[date, Tuple[datetime, datetime]] = {}
                for d in days or []:
                    sessions[_parse_date(d.date)] = (self._to_est(d.open), self._to_est(d.close))
                if not sessions:
                    raise ValueError("empty calendar response")
                self._calendar_cache = sessions
                self._calendar_cache_day = today
                return sessions, True
            except Exception as e:
                self._calendar_retry_at = time.time() + 60
                logger.warning(f"[Market Calendar] get_calendar() failed: {e}")
        if (
            self._calendar_cache is not None and self._calendar_cache_day is not None
            and abs((today - self._calendar_cache_day).days) <= 5
        ):
            return self._calendar_cache, True  # a recent fetch still covers today
        if client is not None:
            self._warn_throttled("calendar_fallback", "[Market Calendar] Using static weekday schedule (+ get_clock cross-check).")
        return self._static_sessions(today), False

    def _clock_is_open(self) -> Optional[bool]:
        """Alpaca get_clock().is_open, cached for 60 s; None if unavailable."""
        client = self._calendar_client()
        if client is None:
            return None
        now = time.time()
        if self._clock_cache is not None and now - self._clock_cache[0] < 60:
            return self._clock_cache[1]
        try:
            is_open: Optional[bool] = bool(client.get_clock().is_open)
        except Exception as e:
            logger.debug(f"[Market Calendar] get_clock() failed: {e}")
            is_open = None
        self._clock_cache = (now, is_open)
        return is_open

    def get_session_bounds(self, now_est: Optional[datetime] = None) -> Optional[Tuple[datetime, datetime]]:
        """(open, close) of today's trading session in ET, or None if the market is closed all day."""
        now_est = now_est or datetime.now(self.tz_est)
        sessions, _ = self._get_sessions(now_est.date())
        return sessions.get(now_est.date())

    def _previous_session_date(self, today: date) -> date:
        sessions, _ = self._get_sessions(today)
        prior = [d for d in sessions if d < today]
        if prior:
            return max(prior)
        d = today - timedelta(days=1)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
        return d

    def get_market_session_state(self, now_est: Optional[datetime] = None) -> Tuple[str, timedelta]:
        """
        Determines market phase from the exchange calendar:
        - WEEKEND / HOLIDAY: no session today
        - OVERNIGHT: before 04:00, or after 20:00
        - PRE_MARKET: 04:00 -> session open
        - REGULAR_TRADING: session open -> session close (13:00 on early-close days)
        - AFTER_HOURS: session close -> 20:00
        """
        now_est = now_est or datetime.now(self.tz_est)
        if now_est.tzinfo is None:
            now_est = self.tz_est.localize(now_est)
        today = now_est.date()
        sessions, authoritative = self._get_sessions(today)
        future_opens = sorted(o for o, _ in sessions.values() if o > now_est)
        next_open = future_opens[0] if future_opens else None

        sess = sessions.get(today)
        if sess is None:
            phase = "WEEKEND" if today.weekday() >= 5 else "HOLIDAY"
            return phase, (next_open - now_est) if next_open else timedelta(hours=1)

        open_dt, close_dt = sess
        pre_start = open_dt.replace(hour=4, minute=0, second=0, microsecond=0)
        ah_end = open_dt.replace(hour=20, minute=0, second=0, microsecond=0)
        if now_est < pre_start:
            return "OVERNIGHT", pre_start - now_est
        if now_est < open_dt:
            return "PRE_MARKET", open_dt - now_est
        if now_est < close_dt:
            if not authoritative and self._clock_is_open() is False:
                # Static schedule says open but the broker clock says closed (holiday / early close).
                return "AFTER_HOURS", ah_end - now_est
            return "REGULAR_TRADING", close_dt - now_est
        if now_est < ah_end:
            return "AFTER_HOURS", ah_end - now_est
        if next_open:
            return "OVERNIGHT", next_open.replace(hour=4, minute=0, second=0, microsecond=0) - now_est
        return "OVERNIGHT", timedelta(hours=1)

    def _check_and_reset_daily_session(self, now_est: datetime):
        """Resets intraday counters, expires stale pre-market entries and loads today's catalysts
        at the start of a new day."""
        today = now_est.date()
        if self.current_session_date != today:
            logger.info(f"=== New Trading Session Initialized: {today} ===")
            self.current_session_date = today
            self.active_watchlist.clear()
            self.daily_completed_trades.clear()
            self.qualified_7day_volatility_tickers.clear()
            self._qqq_regime_cache = None
            today_iso = today.isoformat()
            self.ticker_blacklist = {tk: d for tk, d in self.ticker_blacklist.items() if d == today_iso}
            self._expire_premarket_queue(today)
            self._persist_state()
            self._load_premarket_signals_for_today(today)

    def _pop_premarket(self, ticker: str, reason: str):
        if self.premarket_catalyst_queue.pop(ticker, None) is not None:
            logger.info(f"[PRE-MARKET QUEUE] Removed {ticker}: {reason}")
        self.premarket_queued_on.pop(ticker, None)

    def _expire_premarket_queue(self, today: date):
        """Drops queued catalysts older than the previous trading session (e.g. a Wednesday signal
        still queued on the following Monday)."""
        if not self.premarket_catalyst_queue:
            return
        prev_session = self._previous_session_date(today)
        for tk, sig in list(self.premarket_catalyst_queue.items()):
            sig_day = _parse_date(getattr(sig, "signal_date", None)) or _parse_date(self.premarket_queued_on.get(tk))
            if sig_day is None or sig_day < prev_session:
                self._pop_premarket(tk, f"expired (signal date {sig_day}, previous session {prev_session})")

    def _load_premarket_signals_for_today(self, target_date: date):
        """Loads signals for target_date including prior-day after-hours signals."""
        target_str = target_date.strftime("%Y-%m-%d")
        try:
            signals = fetch_reactor_signals(target_str, include_prev_afterhours=True)
            for sig in signals:
                if sig.raw_signal_id and sig.raw_signal_id not in self.processed_signal_ids:
                    self._process_single_signal(sig, is_historical=True)
        except Exception as e:
            logger.error(f"Error fetching pre-market signals for {target_str}: {e}")

    def poll_new_live_signals(self):
        """
        Polls MySQL `signals` table for any new signals inserted into the database.
        Runs live feedback classification and updates the active watchlist.
        """
        conn = None
        cursor = None
        try:
            conn = get_mysql_connection()
            cursor = conn.cursor(dictionary=True)

            # Query all signals from the past 24 hours
            query = """
            SELECT 
                s.signal_id,
                s.ticker,
                s.signal_date,
                s.signal_position,
                s.fundamental_analysis_key,
                s.sentiment,
                s.created_at,
                fa.data AS fa_data
            FROM signals s
            LEFT JOIN fundamental_analysis fa 
                ON s.fundamental_analysis_key = fa.entry_key
            WHERE s.created_at >= NOW() - INTERVAL 24 HOUR
              AND COALESCE(JSON_EXTRACT(s.sentiment, '$.is_historical'), false) != true
            ORDER BY s.created_at ASC;
            """
            cursor.execute(query)
            rows = cursor.fetchall()

            for row in rows:
                sig_id = str(row.get("signal_id", ""))
                if not sig_id or sig_id in self.processed_signal_ids:
                    continue

                raw_sent = row.get("sentiment")
                if isinstance(raw_sent, str):
                    try:
                        raw_sent = json.loads(raw_sent)
                    except Exception:
                        raw_sent = {}
                if isinstance(raw_sent, dict) and raw_sent.get("is_historical"):
                    self.processed_signal_ids.add(sig_id)
                    logger.info(f"[Live Poller] Skipping historical signal {sig_id} ({row.get('ticker')}) — DB-only.")
                    continue

                fa_data = None
                if row.get("fa_data"):
                    raw_fa = row["fa_data"]
                    if isinstance(raw_fa, str):
                        try:
                            fa_data = json.loads(raw_fa)
                        except Exception:
                            fa_data = None
                    elif isinstance(raw_fa, dict):
                        fa_data = raw_fa

                sig = MarketReactorClassifier.classify_signal(row, fa_data)
                self._process_single_signal(sig, is_historical=False)

        except Exception as e:
            logger.error(f"Database error during live signal polling: {e}")
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def _process_single_signal(self, sig: ReactorSignal, is_historical: bool = False):
        """
        Evaluates a single signal, checks the Dual Hard Floor (>=70% on both),
        and adds qualifying tickers to the active live trading watchlist.
        """
        self.processed_signal_ids.add(sig.raw_signal_id)
        self._persist_state()

        prefix = "[Historical]" if is_historical else "[LIVE INGESTION]"
        ticker = sig.ticker.upper().strip()

        if not sig.is_eligible:
            logger.debug(
                f"{prefix} Rejected {ticker} {sig.signal_position} - Dual Hard Floor (<70%): "
                f"Fund={sig.fundamental_confidence:.1%}, News={sig.news_conviction:.1%}"
            )
            return

        logger.info(
            f"{prefix} HIGH-CONVICTION SIGNAL: {ticker} {sig.signal_position} | "
            f"Fund: {sig.fundamental_sentiment} ({sig.fundamental_confidence:.1%}) | "
            f"News: {sig.news_sentiment} ({sig.news_conviction:.1%}) | "
            f"Composite: {sig.composite_conviction:.1%} | "
            f"Selector {sig.selector_id} ({sig.selector_name})"
        )

        self.session_signals[ticker] = sig

        # Outside regular hours (incl. holidays) queue the signal for the next session's open.
        now_est = datetime.now(self.tz_est)
        phase, _ = self.get_market_session_state(now_est)
        if phase != "REGULAR_TRADING":
            self.premarket_catalyst_queue[ticker] = sig
            self.premarket_queued_on[ticker] = now_est.date().isoformat()
            self._persist_state()
            logger.info(
                f"📋 [PRE-MARKET QUEUE] Queued {ticker} ({sig.signal_position}) for the next market open."
            )

        # Add to active watchlist if not already initialized
        if ticker not in self.active_watchlist:
            self._initialize_ticker_watchlist(ticker, sig)

    def _bars_before(self, df: Optional[pd.DataFrame], today: date) -> Optional[pd.DataFrame]:
        """Daily bars strictly before `today` (ET), so previous-day levels never come from today's
        partial bar or from two days ago. None if the bar dates cannot be determined."""
        if df is None or df.empty:
            return None
        idx = df.index
        if isinstance(idx, pd.MultiIndex):
            idx = idx.get_level_values(-1)
        try:
            idx = pd.DatetimeIndex(idx)
        except Exception:
            return None
        if idx.tz is not None:
            bar_dates = idx.tz_convert(self.tz_est).date
        else:
            bar_dates = idx.date
        return df[bar_dates < today]

    def _initialize_ticker_watchlist(self, ticker: str, sig: ReactorSignal):
        """Fetches daily bars and initializes technical levels (PDH, PDL, PDC, Daily ATR)."""
        logger.info(f"Initializing technical levels and liquidity pools for watchlist asset: {ticker}")
        daily_atr = 2.0
        pdh = None
        pdl = None
        pdc = None
        is_qualified_zed = False
        df = None
        today = datetime.now(self.tz_est).date()

        try:
            # Query bars directly via Alpaca Market Data
            if self.data_client:
                try:
                    start_utc = datetime.now(timezone.utc) - timedelta(days=45)
                    req = StockBarsRequest(
                        symbol_or_symbols=ticker,
                        timeframe=TimeFrame.Day,
                        start=start_utc,
                    )
                    bars = self.data_client.get_stock_bars(req)
                    if bars and hasattr(bars, "df") and not bars.df.empty:
                        df = bars.df
                        if isinstance(df.index, pd.MultiIndex):
                            if ticker in df.index.levels[0]:
                                df = df.xs(ticker)
                            else:
                                df = df.droplevel(0)
                        df.columns = [str(c).lower() for c in df.columns]
                except Exception as e:
                    logger.debug(f"Alpaca daily bars error for {ticker}: {e}")
                    df = None

            prior = self._bars_before(df, today)
            if (prior is None or prior.empty) and self.broker and not self.dry_run:
                try:
                    asset = Asset(symbol=ticker, asset_type=Asset.AssetType.STOCK)
                    bars = self.broker.get_historical_prices(asset, 20, "day")
                    if bars is not None:
                        df = bars.df if hasattr(bars, "df") else bars
                        if df is not None and not df.empty:
                            df.columns = [str(c).lower() for c in df.columns]
                            prior = self._bars_before(df, today)
                except Exception:
                    pass

            if prior is not None and not prior.empty:
                pdc = float(prior["close"].iloc[-1])
                pdh = float(prior["high"].iloc[-1])
                pdl = float(prior["low"].iloc[-1])
                atr_v = None
                if len(prior) >= 2:
                    try:
                        atr_v = float(calculate_atr(prior, length=min(14, len(prior) - 1)))
                    except Exception:
                        atr_v = None
                daily_atr = atr_v if (atr_v and atr_v == atr_v and atr_v > 0) else pdc * 0.02

            # Dynamic 7-day consecutive volatility pre-qualification across broad universe
            if df is not None and not df.empty and len(df) >= 7:
                ok_zed, avg_r, _ = check_7day_consecutive_volatility(
                    ticker, today, df, min_daily_range_pct=0.020, lookback_days=7
                )
                if ok_zed:
                    self.qualified_7day_volatility_tickers.add(ticker)
                    is_qualified_zed = True
                    logger.info(f"[{ticker}] PASSED 7-Day Volatility Screen ({avg_r:.2%}) -> Dynamically qualified for ZedStrategy!")
        except Exception as e:
            logger.warning(f"Notice calculating daily levels for {ticker}: {e}")

        self.active_watchlist[ticker] = {
            "ticker": ticker,
            "signal": sig,
            "pdh": pdh,
            "pdl": pdl,
            "pdc": pdc,
            "daily_atr": daily_atr,
            "df_1d": df,
            "is_qualified_zed": is_qualified_zed,
            "or_high": None,
            "or_low": None,
            "swept_levels": set(),
            "trades_taken": 0,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # 3. LIVE MARKET EVALUATION & STRATEGY EXECUTION ENGINES
    # ─────────────────────────────────────────────────────────────────────────

    def evaluate_live_market(self):
        """
        Iterates over the active watchlist during the exchange's regular session and evaluates
        entry triggers for all enabled strategy engines. Every engine / ticker is isolated so a
        failure can never skip position management and the EOD flatten.
        """
        now_est = datetime.now(self.tz_est)
        bounds = self.get_session_bounds(now_est)
        if bounds is None:
            logger.info("[Market Calendar] No trading session today; skipping evaluation.")
            return
        open_dt, close_dt = bounds
        if not (open_dt <= now_est < close_dt):
            # Outside the regular session: only manage / flatten what is open.
            self._run_step("manage_active_positions", self.manage_active_positions, now_est)
            return

        # Update portfolio value & buying power across all ETF tiers
        self._run_step("account balances", self._update_account_balances)

        # Strategy Engine -1: Level 1 Graham / KOTH (opt-in via --strategies L1_IntelligentInvestor)
        if self.l1_enabled:
            self._run_step("L1 Intelligent Investor", self._evaluate_l1_intelligent_investor, now_est, close_dt)

        # Periodic subaccounts sync every 60 seconds
        if time.time() - self.last_subaccount_sync_time > 60:
            self._run_step("sub_accounts sync", self._sync_sub_accounts_database)
            self.last_subaccount_sync_time = time.time()

        # Strategy Engine 0: Market Open Catalysts (first 20 minutes of the session)
        if now_est < open_dt + timedelta(minutes=20):
            self._run_step("market-open catalysts", self._evaluate_market_open_catalysts, now_est)
        elif self.premarket_catalyst_queue:
            for tk in list(self.premarket_catalyst_queue):
                self._pop_premarket(tk, "market-open execution window closed")
            self._persist_state()

        # Iterate through watchlist tickers (one ticker can never break the loop)
        for ticker, ctx in list(self.active_watchlist.items()):
            try:
                self._evaluate_watchlist_ticker(ticker, ctx, now_est, close_dt)
            except Exception as e:
                logger.error(f"[{ticker}] Evaluation error (ticker skipped this tick): {e}", exc_info=True)

        # Active position management & ratchets
        self._run_step("manage_active_positions", self.manage_active_positions, now_est)

    def _evaluate_watchlist_ticker(self, ticker: str, ctx: Dict[str, Any], now_est: datetime, close_dt: datetime):
        if self._is_blacklisted(ticker):
            return
        sig: ReactorSignal = ctx["signal"]
        cur_time = now_est.time()

        def before_close(minutes: int) -> bool:
            return now_est < close_dt - timedelta(minutes=minutes)

        # Max 1 trade per ticker per day
        if ctx["trades_taken"] >= 1:
            return

        # Fetch recent intraday 5m and 15m candles directly from Alpaca
        candles_5m, candles_15m = self._fetch_recent_intraday_candles(ticker)
        if candles_5m is None or candles_5m.empty:
            return

        # Real-time execution price directly from Alpaca
        current_price = self.get_realtime_price(ticker)
        if not current_price or current_price <= 0:
            current_price = float(candles_5m.iloc[-1]["close"])

        # Compute or update 15m Opening Range (9:30 - 9:45 AM EST)
        if cur_time >= dtime(9, 45) and ctx["or_high"] is None:
            self._compute_opening_range(ticker, ctx, candles_5m)

        # Strategy Engine 0B: Intraday Aligned Catalyst Entry for High-Conviction News (Selectors 1 & 3)
        if any(s in self.enabled_strategies for s in ("MarketOpen_Catalyst", "HighBeta_CatalystOpen")) and sig.selector_id in (1, 3):
            if cur_time >= dtime(9, 30) and before_close(15):
                self._evaluate_aligned_catalyst_entry(ticker, ctx, sig, current_price, now_est)

        # Strategy Engine 1: News_LiquiditySweep
        if "News_LiquiditySweep" in self.enabled_strategies and cur_time >= dtime(9, 45) and before_close(10):
            self._evaluate_liquidity_sweep_entry(ticker, ctx, sig, candles_5m, candles_15m, current_price)

        # Strategy Engine 2: MarketReactor (Fade Mode)
        if "MarketReactor_Fade" in self.enabled_strategies and sig.selector_id == 2 and cur_time >= dtime(9, 45) and before_close(5):
            self._evaluate_market_reactor_fade_entry(ticker, ctx, sig, candles_5m, current_price)

        # Strategy Engine 3: ZedStrategy / HighBeta_CatalystOpen (09:30 - 10:15 AM EST)
        if any(s in self.enabled_strategies for s in ("ZedStrategy", "HighBeta_CatalystOpen")) and cur_time >= dtime(9, 30) and cur_time <= dtime(10, 15) and before_close(5):
            self._evaluate_zed_strategy_entry(ticker, ctx, sig, candles_5m, current_price, now_est)

        # Strategy Engine 4: ZedStrategy_Institutional (V2: WITH VWAP & RVOL) (09:35 - 10:15 AM EST)
        if any(s in self.enabled_strategies for s in ("ZedStrategy_Institutional", "ZedInstitutionalStrategy", "Institutional_VRecovery")) and cur_time >= dtime(9, 35) and cur_time <= dtime(10, 15) and before_close(5):
            self._evaluate_zed_institutional_entry(ticker, ctx, sig, candles_5m, current_price, now_est)

    def _fetch_recent_intraday_candles(self, ticker: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        Fetches 5m and 15m intraday candles directly from Alpaca Market Data API.
        Never relies on rate-limited or stale third-party providers.
        """
        try:
            if not self.data_client:
                return None, None

            now_utc = datetime.now(timezone.utc)
            start_utc = now_utc - timedelta(days=5)

            req = StockBarsRequest(
                symbol_or_symbols=ticker,
                timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                start=start_utc,
            )
            bars = self.data_client.get_stock_bars(req)
            if not bars or not hasattr(bars, "df") or bars.df.empty:
                return None, None

            df = bars.df
            if isinstance(df.index, pd.MultiIndex):
                if ticker in df.index.levels[0]:
                    df = df.xs(ticker)
                else:
                    df = df.droplevel(0)

            df.columns = [str(c).lower() for c in df.columns]

            if df.index.tz is not None:
                df.index = df.index.tz_convert(self.tz_est)
            else:
                df.index = df.index.tz_localize("UTC").tz_convert(self.tz_est)

            # Explicit column resampling
            o = df["open"].resample("15min").first()
            h = df["high"].resample("15min").max()
            l = df["low"].resample("15min").min()
            c = df["close"].resample("15min").last()
            v = df["volume"].resample("15min").sum()
            df_15m = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}).dropna()
            return df, df_15m
        except Exception as e:
            logger.warning(f"Error fetching Alpaca candles for {ticker}: {e}")
            return None, None

    def get_realtime_price(self, ticker: str) -> Optional[float]:
        """Fetches accurate real-time market price directly from Alpaca latest quote or bar."""
        if not self.data_client:
            return None
        try:
            q_req = StockLatestQuoteRequest(symbol_or_symbols=ticker)
            quotes = self.data_client.get_stock_latest_quote(q_req)
            if quotes and ticker in quotes:
                q = quotes[ticker]
                bid = float(q.bid_price or 0.0)
                ask = float(q.ask_price or 0.0)
                if bid > 0 and ask > 0:
                    return round((bid + ask) / 2.0, 2)
                elif ask > 0:
                    return round(ask, 2)
                elif bid > 0:
                    return round(bid, 2)
        except Exception as e:
            logger.debug(f"Could not fetch Alpaca quote for {ticker}: {e}")

        try:
            b_req = StockLatestBarRequest(symbol_or_symbols=ticker)
            bars = self.data_client.get_stock_latest_bar(b_req)
            if bars and ticker in bars and bars[ticker]:
                return round(float(bars[ticker].close), 2)
        except Exception:
            pass
        return None

    def _evaluate_market_open_catalysts(self, now_est: datetime):
        """
        Executes Market Open catalyst trades for premarket news signals queued before the open.
        Routes strictly to Level 2. Every terminal outcome pops the ticker from the queue; only a
        missing price keeps it queued (until the open window closes).
        """
        if not self.premarket_catalyst_queue:
            return

        changed = False
        for ticker, sig in list(self.premarket_catalyst_queue.items()):
            try:
                if self._is_blacklisted(ticker):
                    self._pop_premarket(ticker, "ticker blacklisted for today")
                    changed = True
                    continue

                ctx = self.active_watchlist.get(ticker)
                if not ctx:
                    self._initialize_ticker_watchlist(ticker, sig)
                    ctx = self.active_watchlist.get(ticker)
                if not ctx:
                    self._pop_premarket(ticker, "could not initialize watchlist context")
                    changed = True
                    continue
                if ctx.get("trades_taken", 0) >= 1:
                    self._pop_premarket(ticker, "already traded today")
                    changed = True
                    continue

                pos_side = sig.signal_position  # "BUY" or "SELL"
                if pos_side not in ("BUY", "SELL"):
                    self._pop_premarket(ticker, f"unsupported signal position {pos_side!r}")
                    changed = True
                    continue

                current_price = self.get_realtime_price(ticker)
                if not current_price or current_price <= 0:
                    candles_5m, _ = self._fetch_recent_intraday_candles(ticker)
                    if candles_5m is not None and not candles_5m.empty:
                        current_price = float(candles_5m.iloc[-1]["close"])

                if not current_price or current_price <= 0:
                    try:
                        import yfinance as yf
                        tk_info = yf.Ticker(ticker).fast_info
                        current_price = getattr(tk_info, "last_price", None)
                    except Exception:
                        pass

                if not current_price or current_price <= 0:
                    logger.warning(f"[{ticker}] No real-time price available for Market Open execution; will retry.")
                    continue

                daily_atr = ctx.get("daily_atr") or current_price * 0.025

                if pos_side == "BUY":
                    atr_stop = max(current_price - (1.2 * daily_atr), current_price * 0.965)
                    sl = round(max(atr_stop, current_price * 0.970), 2)  # Max -3.0% Stop Loss
                    tp = round(current_price * 1.035, 2)  # +3.5% Take Profit
                    reason = f"Pre-Market Aligned Catalyst Open | {sig.news_sentiment} News ({sig.news_conviction:.0%}) | Fund: {sig.fundamental_sentiment} ({sig.fundamental_confidence:.0%})"
                else:
                    atr_stop = min(current_price + (1.2 * daily_atr), current_price * 1.035)
                    sl = round(min(atr_stop, current_price * 1.030), 2)  # Max +3.0% Stop Loss
                    tp = round(current_price * 0.965, 2)  # -3.5% Take Profit
                    reason = f"Pre-Market Bearish Catalyst Open | {sig.news_sentiment} News ({sig.news_conviction:.0%}) | Fund: {sig.fundamental_sentiment}"

                self._execute_live_trade(
                    strategy_name="MarketOpen_Catalyst",
                    ticker=ticker,
                    side=pos_side,
                    entry_price=current_price,
                    stop_loss=sl,
                    take_profit=tp,
                    reason=reason,
                    sig=sig,
                    ctx=ctx,
                    be_trigger_r=1.0,
                    eod_flatten_time=dtime(15, 55),
                )
                self._pop_premarket(ticker, "market-open execution attempted")
                changed = True
            except Exception as e:
                logger.error(f"[{ticker}] Market-open catalyst error: {e}", exc_info=True)

        if changed:
            self._persist_state()

    # ─────────────────────────────────────────────────────────────────────────
    # LEVEL 1: GRAHAM INTELLIGENT INVESTOR + KING-OF-THE-HILL (opt-in)
    # ─────────────────────────────────────────────────────────────────────────

    def _l1_broker_positions(self, l1: "EtfAccountContext") -> Optional[Dict[str, Dict[str, float]]]:
        """{SYMBOL: {"qty", "market_value"}} from the L1 broker account (the source of truth for
        weights and sell quantities). None if the broker cannot be read."""
        try:
            out: Dict[str, Dict[str, float]] = {}
            for p in l1.trading_client.get_all_positions() or []:
                qty = float(getattr(p, "qty", 0) or 0)
                mv = getattr(p, "market_value", None)
                out[str(p.symbol).upper()] = {"qty": qty, "market_value": float(mv) if mv not in (None, "") else 0.0}
            return out
        except Exception as e:
            logger.warning(f"[L1] Could not read broker positions ({e}); skipping this L1 tick.")
            return None

    def _l1_prices(self, tickers: List[str]) -> Optional[Dict[str, float]]:
        """Live prices for every ticker, or None (skip the step) if any is missing.
        Never substitutes placeholder prices."""
        prices: Dict[str, float] = {}
        missing = []
        for tk in dict.fromkeys(tickers):
            px = self.get_realtime_price(tk)
            if px and px > 0:
                prices[tk] = px
            else:
                missing.append(tk)
        if missing:
            self._warn_throttled(
                "l1_missing_prices",
                f"[L1] No live price for {missing}; skipping this L1 step (no substitute prices).",
            )
            return None
        return prices

    def _evaluate_l1_intelligent_investor(self, now_est: datetime, close_dt: datetime):
        """
        Level 1 Boomer Haven ETF Systematic Graham Intelligent Investor Strategy (opt-in):
        1. Monthly macro regime & SHY bond allocation (25/50/75 target weights); the month is only
           marked done once the SHY order has actually filled.
        2. King-of-the-Hill daily mark / filings / quarterly drift (once per day, real prices only).
        3. Systematic Graham exits for state-machine positions.
        4. Daily candidate screening & 3-tranche scale-in entries (rolled back if the order fails).
        Weights are computed from broker positions, never from local bookkeeping.
        """
        if not self.l1_enabled:
            return
        if now_est.time() < dtime(9, 35) or now_est > close_dt - timedelta(minutes=10):
            return

        l1 = self.etf_accounts.get(1)
        if not l1 or not l1.trading_client:
            return

        today = now_est.date()
        pv = l1.portfolio_value
        if pv <= 0:
            return

        broker = self._l1_broker_positions(l1)
        if broker is None:
            return

        self._run_step("L1 macro allocation", self._l1_macro_allocation, l1, today, pv, broker)
        self._run_step("L1 KOTH rotation", self._l1_koth_rotation, l1, today, pv, broker)
        self._run_step("L1 Graham exits", self._l1_graham_exits, l1, today, broker)
        if self.l1_last_evaluation_date != today:
            self._run_step("L1 Graham entries", self._l1_graham_entries, l1, now_est, pv, broker)

    def _l1_macro_allocation(self, l1: "EtfAccountContext", today: date, pv: float, broker: Dict[str, Dict[str, float]]):
        month_key = today.strftime("%Y-%m")
        client = l1.trading_client
        bond = self.l1_bond_symbol

        # A previously submitted SHY order decides whether this month is done.
        pending = self.l1_pending_bond_order
        if pending:
            status, filled_qty, fill_px = self._order_fill_info(client, pending.get("order_id"))
            if status == "filled" or (status is not None and status not in OPEN_ORDER_STATES and filled_qty > 0):
                self.l1_last_rebalance_month = pending.get("month") or month_key
                self.l1_pending_bond_order = None
                px = fill_px or pending.get("est_price") or 0.0
                logger.info(f"[L1 MACRO ALLOCATION] {bond} order {pending.get('order_id')} filled: {filled_qty:g} @ ${px:.2f}")
                self._notify_l1_graham_executed(
                    ticker=bond, side="BUY", qty=int(filled_qty), price=px,
                    notional=round(filled_qty * px, 2), reason=pending.get("reason", "Monthly Macro Allocation"),
                    order_id=pending.get("order_id"),
                )
                self._persist_state()
            elif status is None or status in OPEN_ORDER_STATES:
                return  # still working / unknown -> never submit a second order
            else:
                logger.error(
                    f"[L1 MACRO ALLOCATION] {bond} order {pending.get('order_id')} ended '{status}' without a fill; "
                    f"month {month_key} not marked done."
                )
                self.l1_pending_bond_order = None
                self._persist_state()
            return

        if self.l1_last_rebalance_month == month_key:
            return
        if self.l1_bond_attempts.get(month_key, 0) >= 3:
            self._warn_throttled("l1_bond_attempts", f"[L1 MACRO ALLOCATION] 3 failed {bond} attempts in {month_key}; giving up until next month.", 3600)
            return

        prices = self._l1_prices(["SPY", bond])
        if prices is None:
            return
        spy_px, shy_px = prices["SPY"], prices[bond]

        # NOTE: the S&P valuation / credit inputs below are static engine assumptions (no live feed).
        sp500_pe = 24.5
        self.l1_last_macro_state = self.l1_macro_filter.evaluate_macro_regime(
            sp500_price=spy_px,
            sp500_eps_3yr_avg=spy_px / sp500_pe,
            sp500_5yr_high=spy_px * 1.02,
            sp500_pe=sp500_pe,
            sp500_dividend_yield=0.014,
            margin_debt_yoy_growth=0.12,
            trailing_6m_ipo_count=45,
            ipo_5yr_75th_pct=60,
            pct_ipos_negative_ttm_eps=0.52,
            yield_aaa=0.045,
            as_of_date=today.isoformat(),
        )
        target_bond_weight = self.l1_last_macro_state.target_bond_weight

        held = broker.get(bond.upper())
        current_bond_val = 0.0
        if held:
            current_bond_val = held["market_value"] or held["qty"] * shy_px
        drift = abs(current_bond_val / pv - target_bond_weight)

        shares_diff = int((pv * target_bond_weight - current_bond_val) / shy_px)
        if drift <= 0.05 or shares_diff <= 0:
            # Within tolerance (or over-allocated: this engine only buys bonds) -> nothing to trade.
            self.l1_last_rebalance_month = month_key
            self._persist_state()
            return

        reason = (
            f"Monthly Macro Allocation to {target_bond_weight:.0%} Bonds "
            f"(S_macro: {self.l1_last_macro_state.spread_macro:.2%})"
        )
        logger.info(f"[L1 MACRO ALLOCATION] Buying {shares_diff} {bond} to reach target bond weight {target_bond_weight:.0%}")
        if self.dry_run:
            self.l1_last_rebalance_month = month_key
            self._persist_state()
            return
        self.l1_bond_attempts[month_key] = self.l1_bond_attempts.get(month_key, 0) + 1
        try:
            submitted = client.submit_order(MarketOrderRequest(
                symbol=bond, qty=shares_diff, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
            ))
            self.l1_pending_bond_order = {
                "order_id": str(submitted.id), "qty": shares_diff, "month": month_key,
                "est_price": shy_px, "reason": reason,
                "submitted_at": datetime.now(self.tz_est).isoformat(),
            }
        except Exception as e:
            logger.error(f"[L1 Bond Order Error] {bond}: {e}")
        self._persist_state()

    def _l1_liquidate(self, l1: "EtfAccountContext", ticker: str, est_px: Optional[float], reason: str,
                      broker: Dict[str, Dict[str, float]]) -> bool:
        """Sells the whole broker position in `ticker` (verified) and finalizes local L1 records."""
        held = broker.get(ticker.upper())
        if not held or not held["qty"]:
            return True
        local = [p for p in list(self.active_positions.values())
                 if p.get("etf_level") == 1 and str(p.get("ticker", "")).upper() == ticker.upper()]
        if local:
            ok = True
            for pos in local:
                ok = self._close_position(pos, exit_price=est_px or pos["entry_price"], exit_reason=reason) and ok
            return ok
        if self.dry_run:
            return True
        ok, fill_px, detail = self._broker_flatten(l1, ticker)
        if ok:
            logger.info(f"[L1] Liquidated {ticker} @ ${(fill_px or est_px or 0.0):.2f} | {reason}")
        else:
            self._alert(f"[L1] Could not liquidate {ticker}: {detail}. Position still open at the broker.")
        return ok

    def _l1_koth_rotation(self, l1: "EtfAccountContext", today: date, pv: float, broker: Dict[str, Dict[str, float]]):
        """King-of-the-Hill daily mark, filing branches and quarterly drift: once per day, with real
        prices for every incumbent and standby (skips the day's step until all prices are live)."""
        if self.l1_last_koth_mark_date == today:
            return
        koth = self.l1_koth_machine
        active = koth.get_all_active_tickers()
        standby = [tk for st in koth.slots.values() for tk in st.standby_queue]
        prices = self._l1_prices(active + standby)
        if prices is None:
            return

        # 1. Daily market mark (Full Valuation Exit: Price >= 1.05 * V_locked)
        for sig in koth.re_mark_all(prices):
            ticker = sig["ticker"]
            logger.info(f"[L1 KOTH DAILY MARK] Full Valuation Exit on {ticker} @ ${sig['price']:.2f} | Reason: {sig['reason']}")
            self._l1_liquidate(l1, ticker, sig["price"], sig["reason"], broker)

        # 2. Event-driven post T+3 filings (Branch A & Branch B)
        for sig in koth.evaluate_pending_filings(today, prices):
            if sig.get("action") != "SWAP_SLOT_2":
                continue
            evicted = sig.get("evicted_ticker")
            replacing = sig.get("replacing_ticker")
            logger.info(f"[L1 KOTH BRANCH A] {sig.get('reason')}")
            if evicted and not self._l1_liquidate(l1, evicted, prices.get(evicted), sig.get("reason", ""), broker):
                continue
            rep_px = prices.get(replacing) or self.get_realtime_price(replacing)
            if not rep_px or rep_px <= 0:
                logger.warning(f"[L1 KOTH] No live price for {replacing}; buy skipped.")
                continue
            buy_qty = int(pv * (1.0 / 12.0) / rep_px)
            if buy_qty > 0 and not self.dry_run:
                try:
                    l1.trading_client.submit_order(MarketOrderRequest(
                        symbol=replacing, qty=buy_qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
                    ))
                except Exception as e:
                    logger.error(f"[L1 KOTH Buy Order Error] {replacing}: {e}")

        # 3. Quarterly drift rebalance ([6.67%, 10.00%]) from broker market values
        slot_values = {
            tk: (broker.get(tk.upper()) or {}).get("market_value", 0.0) for tk in koth.get_all_active_tickers()
        }
        for dsig in koth.evaluate_quarterly_drift(today, slot_values, pv):
            logger.info(f"[L1 KOTH DRIFT REBALANCE] {dsig['action']} on {dsig['ticker']} | {dsig['reason']}")

        self.l1_last_koth_mark_date = today
        self._persist_state()

    def _l1_graham_exits(self, l1: "EtfAccountContext", today: date, broker: Dict[str, Dict[str, float]]):
        machine = self.l1_state_machine
        for ticker in list(machine.active_positions.keys()):
            px = self.get_realtime_price(ticker)
            if not px or px <= 0:
                continue
            snapshot = copy.deepcopy(machine.active_positions.get(ticker))
            exit_sig = machine.evaluate_exit_signal(ticker=ticker, current_price=px, current_date=today)
            if not exit_sig:
                continue
            sell_shares = int(exit_sig["shares"])
            full_exit = ticker not in machine.active_positions
            logger.info(f"[L1 GRAHAM EXIT] {ticker} | {sell_shares} shares @ ${px:.2f} | Reason: {exit_sig['reason']}")

            ok, fill_px = True, None
            held = broker.get(ticker.upper())
            if not self.dry_run and held and held["qty"]:
                ok, fill_px, detail = self._broker_flatten(l1, ticker, qty=None if full_exit else sell_shares)
                if not ok:
                    machine.active_positions[ticker] = snapshot  # roll back the state machine
                    self._alert(f"[L1 GRAHAM EXIT] Sell of {sell_shares} {ticker} not confirmed: {detail}. State rolled back.")
                    continue
            exit_px = fill_px or px
            for pos in [p for p in list(self.active_positions.values())
                        if p.get("etf_level") == 1 and str(p.get("ticker", "")).upper() == ticker.upper()]:
                if full_exit:
                    self._finalize_close(pos, exit_px, exit_sig["reason"],
                                         price_source="broker_fill" if fill_px else "estimate")
                else:
                    pos["quantity"] = max(0, int(pos.get("quantity", 0)) - sell_shares)
                    break
            self._notify_l1_graham_executed(
                ticker=ticker, side="SELL", qty=sell_shares, price=exit_px,
                notional=round(sell_shares * exit_px, 2), reason=exit_sig["reason"],
            )
            self._persist_state()

    def _l1_graham_entries(self, l1: "EtfAccountContext", now_est: datetime, pv: float, broker: Dict[str, Dict[str, float]]):
        today = now_est.date()
        machine = self.l1_state_machine

        # Sector weights from broker positions (bond excluded)
        sector_weights: Dict[str, float] = {}
        for sym, h in broker.items():
            if sym == self.l1_bond_symbol.upper() or h["market_value"] <= 0:
                continue
            sec = SectorRouter.resolve_archetype(sym).value
            sector_weights[sec] = sector_weights.get(sec, 0.0) + h["market_value"] / pv

        for ticker in self.l1_universe:
            try:
                if self._is_blacklisted(ticker):
                    continue
                if ticker.upper() in broker and ticker not in machine.active_positions:
                    continue  # held (e.g. KOTH slot) but unknown to the Graham state: never stack a tranche 1
                px = self.get_realtime_price(ticker)
                if not px or px <= 0:
                    continue

                arch = SectorRouter.resolve_archetype(ticker)
                sec_name = arch.value

                if ticker not in machine.cached_screen_results:
                    pit = SecEdgarPointInTimeAdapter.extract_point_in_time_metrics(ticker, as_of_datetime=now_est)
                    if pit:
                        machine.register_filing_update(pit, px, arch, yield_aaa=0.045)

                snapshot = copy.deepcopy(machine.active_positions.get(ticker))
                entry_sig = machine.evaluate_entry_tranche(
                    ticker=ticker,
                    current_price=px,
                    current_date=today,
                    portfolio_equity=pv,
                    existing_sector_weights=sector_weights,
                    sector_name=sec_name,
                )
                if not entry_sig:
                    continue

                shares = int(entry_sig["shares"])
                logger.info(
                    f"[L1 GRAHAM ENTRY] {ticker} | Tranche {entry_sig['tranche']} | "
                    f"{shares} shares @ ${px:.2f} (${shares * px:,.2f}) | {entry_sig['reason']}"
                )

                alpaca_order_id = None
                fill_px = px
                if not self.dry_run:
                    ok = True
                    try:
                        submitted = l1.trading_client.submit_order(MarketOrderRequest(
                            symbol=ticker, qty=shares, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
                        ))
                        alpaca_order_id = str(submitted.id)
                        status, filled_qty, avg_px = self._wait_for_fill(l1.trading_client, alpaca_order_id)
                        if status is not None and status not in OPEN_ORDER_STATES and status != "filled" and filled_qty <= 0:
                            ok = False
                            logger.error(f"[L1 Graham Order] {ticker} order {alpaca_order_id} ended '{status}' without a fill.")
                        elif avg_px:
                            fill_px = avg_px
                    except Exception as e:
                        ok = False
                        logger.error(f"[L1 Graham Order Error] {ticker}: {e}")
                        if _is_client_error(e):
                            self._blacklist_ticker(ticker, f"L1 order rejected: {e}")
                    if not ok:
                        # Roll the tranche state machine back: nothing was bought.
                        if snapshot is None:
                            machine.active_positions.pop(ticker, None)
                        else:
                            machine.active_positions[ticker] = snapshot
                        continue

                dollar_val = round(shares * fill_px, 2)
                pos_rec = {
                    "pos_id": f"L1_Graham_{ticker}_{datetime.now().strftime('%H%M%S')}",
                    "alpaca_order_id": alpaca_order_id,
                    "strategy": L1_STRATEGY_NAME,
                    "ticker": ticker,
                    "side": "BUY",
                    "entry_price": fill_px,
                    "quantity": shares,
                    "stop_loss": round(fill_px * 0.70, 2),  # structural only (never a trailing stop)
                    "take_profit": round(fill_px * 1.50, 2),
                    "initial_risk": round(fill_px * 0.30, 2),
                    "entry_time": datetime.now(self.tz_est),
                    "status": "OPEN",
                    "etf_level": 1,
                    "sector": sec_name,
                }
                pos_rec["db_order_id"] = self._record_order_to_database(pos_rec, dollar_val, etf_level=1)
                self.active_positions[pos_rec["pos_id"]] = pos_rec

                self._notify_l1_graham_executed(
                    ticker=ticker, side="BUY", qty=shares, price=fill_px, notional=dollar_val,
                    reason=entry_sig["reason"], order_id=alpaca_order_id,
                )
                sector_weights[sec_name] = sector_weights.get(sec_name, 0.0) + (dollar_val / pv)
                self._persist_state()
            except Exception as e:
                logger.error(f"[L1 Graham] {ticker} evaluation error: {e}", exc_info=True)

        self.l1_last_evaluation_date = today
        self._sync_sub_accounts_database()
        self._persist_state()

    def _notify_l1_graham_executed(
        self,
        ticker: str,
        side: str,
        qty: int,
        price: float,
        notional: float,
        reason: str,
        order_id: Optional[str] = None
    ):
        """Dispatches notification for Level 1 Intelligent Investor execution."""
        msg = (
            "🏛️ <b>INTELLIGENT INVESTOR EXECUTED</b>\n\n"
            "<b>Portfolio Tier:</b> <code>Level 1: Boomer Haven ETF</code>\n"
            "<b>Strategy:</b> <code>InteligentInvestor (Benjamin Graham Framework)</code>\n"
            f"<b>Asset:</b> <b>{ticker}</b> | {side}\n"
            f"<b>Quantity:</b> <code>{qty:,}</code> shares\n"
            f"<b>Executed Price:</b> <code>${price:.2f}</code>\n"
            f"<b>Total Allocation:</b> <code>${notional:,.2f}</code>\n"
            f"<b>Thesis / Reason:</b> <code>{reason}</code>\n"
            f"<b>Broker Order ID:</b> <code>{order_id or 'N/A'}</code>\n\n"
            "<i>🛡️ Strictly Managed for Level 1 Boomer Haven Conservative ETF</i>"
        )
        self._notify_telegram(msg)

    def _evaluate_aligned_catalyst_entry(
        self,
        ticker: str,
        ctx: Dict[str, Any],
        sig: ReactorSignal,
        current_price: float,
        now_est: datetime
    ):
        """Evaluates entry for high-conviction aligned catalyst signals during market hours."""
        if ctx.get("trades_taken", 0) >= 1:
            return

        daily_atr = ctx.get("daily_atr", current_price * 0.025)
        pos_side = sig.signal_position

        if pos_side == "BUY":
            sl = round(max(current_price - (1.2 * daily_atr), current_price * 0.970), 2)
            tp = round(current_price * 1.035, 2)
            reason = f"High-Conviction Aligned Catalyst Entry | {sig.news_sentiment} News ({sig.news_conviction:.0%}) | Fund: {sig.fundamental_sentiment}"
            self._execute_live_trade(
                strategy_name="MarketOpen_Catalyst",
                ticker=ticker,
                side="BUY",
                entry_price=current_price,
                stop_loss=sl,
                take_profit=tp,
                reason=reason,
                sig=sig,
                ctx=ctx,
                be_trigger_r=1.0,
                eod_flatten_time=dtime(15, 55),
            )
        elif pos_side == "SELL":
            sl = round(min(current_price + (1.2 * daily_atr), current_price * 1.030), 2)
            tp = round(current_price * 0.965, 2)
            reason = f"High-Conviction Bearish Catalyst Entry | {sig.news_sentiment} News ({sig.news_conviction:.0%}) | Fund: {sig.fundamental_sentiment}"
            self._execute_live_trade(
                strategy_name="MarketOpen_Catalyst",
                ticker=ticker,
                side="SELL",
                entry_price=current_price,
                stop_loss=sl,
                take_profit=tp,
                reason=reason,
                sig=sig,
                ctx=ctx,
                be_trigger_r=1.0,
                eod_flatten_time=dtime(15, 55),
            )

    def _compute_opening_range(self, ticker: str, ctx: Dict[str, Any], df_5m: pd.DataFrame):
        """Extracts 9:30 - 9:45 AM EST high and low."""
        today = datetime.now(self.tz_est).date()
        today_bars = df_5m[df_5m.index.date == today]
        or_bars = today_bars[(today_bars.index.time >= dtime(9, 30)) & (today_bars.index.time <= dtime(9, 45))]

        if not or_bars.empty:
            ctx["or_high"] = float(or_bars["high"].max())
            ctx["or_low"] = float(or_bars["low"].min())
            logger.info(f"[{ticker}] 15m Opening Range Established: High=${ctx['or_high']:.2f} | Low=${ctx['or_low']:.2f}")

    # ─────────────────────────────────────────────────────────────────────────
    # STRATEGY 1: NEWS + LIQUIDITY SWEEP ENGINE
    # ─────────────────────────────────────────────────────────────────────────

    def _evaluate_liquidity_sweep_entry(
        self,
        ticker: str,
        ctx: Dict[str, Any],
        sig: ReactorSignal,
        df_5m: pd.DataFrame,
        df_15m: pd.DataFrame,
        current_price: float
    ):
        """
        Detects liquidity sweeps of PDL, OR_LOW, PDC (for BUY) or PDH, OR_HIGH, PDC (for SELL)
        with volume confirmation and subsequent reclaim.
        """
        allowed_side = sig.signal_position  # "BUY" or "SELL"
        target_pools: List[Tuple[str, Optional[float]]] = []

        if allowed_side == "BUY":
            target_pools = [
                ("OR_LOW", ctx.get("or_low")),
                ("PDL", ctx.get("pdl")),
                ("PDC_GAP", ctx.get("pdc")),
            ]
        else:
            target_pools = [
                ("OR_HIGH", ctx.get("or_high")),
                ("PDH", ctx.get("pdh")),
                ("PDC_GAP", ctx.get("pdc")),
            ]

        # Valid pools only
        valid_pools = [(name, lvl) for name, lvl in target_pools if lvl is not None]
        if not valid_pools:
            return

        atr_val = calculate_atr(df_15m, length=14) or (current_price * 0.015)
        atr_buf = atr_val * 0.8

        last_bar = df_5m.iloc[-1]
        h = float(last_bar["high"])
        l = float(last_bar["low"])
        c = float(last_bar["close"])
        v = float(last_bar["volume"])

        vol_ma = float(df_5m["volume"].rolling(20).mean().iloc[-1]) if len(df_5m) >= 20 else v
        v_spike = v >= (vol_ma * 1.15)

        trigger_setup = None

        if allowed_side == "BUY" and v_spike:
            for pool_name, pool_lvl in valid_pools:
                if pool_name in ctx["swept_levels"]:
                    continue
                # Sweep wick below level and close back above
                if l < pool_lvl and c > pool_lvl:
                    valid_depth = (pool_lvl - l) <= (1.5 * atr_val)
                    if valid_depth:
                        sl = l - atr_buf
                        pdh = ctx.get("pdh")  # may be None when daily bars were unavailable
                        tp = max(pdh, c + 2.0 * atr_val) if pdh is not None else c + 2.0 * atr_val
                        if (tp - c) / max(0.01, c - sl) >= 1.6:
                            trigger_setup = ("BUY", c, sl, tp, f"SWEEP_{pool_name}_RECLAIM")
                            ctx["swept_levels"].add(pool_name)
                            break

        elif allowed_side == "SELL" and v_spike:
            for pool_name, pool_lvl in valid_pools:
                if pool_name in ctx["swept_levels"]:
                    continue
                # Sweep wick above level and close back below
                if h > pool_lvl and c < pool_lvl:
                    valid_depth = (h - pool_lvl) <= (1.5 * atr_val)
                    if valid_depth:
                        sl = h + atr_buf
                        pdl = ctx.get("pdl")  # may be None when daily bars were unavailable
                        tp = min(pdl, c - 2.0 * atr_val) if pdl is not None else c - 2.0 * atr_val
                        if (c - tp) / max(0.01, sl - c) >= 1.6:
                            trigger_setup = ("SELL", c, sl, tp, f"SWEEP_{pool_name}_RECLAIM")
                            ctx["swept_levels"].add(pool_name)
                            break

        if trigger_setup:
            side, entry_p, sl, tp, reason = trigger_setup
            self._execute_live_trade(
                strategy_name="News_LiquiditySweep",
                ticker=ticker,
                side=side,
                entry_price=entry_p,
                stop_loss=sl,
                take_profit=tp,
                reason=reason,
                sig=sig,
                ctx=ctx,
                be_trigger_r=1.2,
                eod_flatten_time=dtime(15, 50),
            )

    # ─────────────────────────────────────────────────────────────────────────
    # STRATEGY 2: MARKET REACTOR (FADE MODE)
    # ─────────────────────────────────────────────────────────────────────────

    def _evaluate_market_reactor_fade_entry(
        self,
        ticker: str,
        ctx: Dict[str, Any],
        sig: ReactorSignal,
        df_5m: pd.DataFrame,
        current_price: float
    ):
        """
        Selector 2 Fundamental Fade: Fades morning hype on fundamentally flawed
        stocks (e.g. positive PR on Value Trap) or buys panic on strong fundamentals.
        """
        news_side = sig.signal_position  # News direction
        fund_side = "SELL" if news_side == "BUY" else "BUY"  # Target fade direction

        or_high = ctx.get("or_high")
        or_low = ctx.get("or_low")
        if or_high is None or or_low is None:
            return

        atr_val = ctx.get("daily_atr", current_price * 0.02) * 0.15  # ~15m ATR approximation

        last_bar = df_5m.iloc[-1]
        h = float(last_bar["high"])
        l = float(last_bar["low"])
        c = float(last_bar["close"])

        trigger_setup = None

        if fund_side == "SELL":
            # Bullish news on a fundamentally bearish company:
            # Morning spikes into or above OR_HIGH, then fails and closes back below OR_HIGH
            if h >= or_high and c < or_high:
                sl = h + (0.5 * atr_val)
                tp = max(0.01, c - (2.0 * atr_val))
                if (c - tp) / max(0.01, sl - c) >= 1.5:
                    trigger_setup = ("SELL", c, sl, tp, "MR_FADE_ORB_HIGH_REJECTION")

        elif fund_side == "BUY":
            # Bearish news on a fundamentally bullish company:
            # Morning dumps into or below OR_LOW, then bounces and closes back above OR_LOW
            if l <= or_low and c > or_low:
                sl = l - (0.5 * atr_val)
                tp = c + (2.0 * atr_val)
                if (tp - c) / max(0.01, c - sl) >= 1.5:
                    trigger_setup = ("BUY", c, sl, tp, "MR_FADE_ORB_LOW_BOUNCE")

        if trigger_setup:
            side, entry_p, sl, tp, reason = trigger_setup
            self._execute_live_trade(
                strategy_name="MarketReactor_Fade",
                ticker=ticker,
                side=side,
                entry_price=entry_p,
                stop_loss=sl,
                take_profit=tp,
                reason=reason,
                sig=sig,
                ctx=ctx,
                be_trigger_r=1.2,
                eod_flatten_time=dtime(15, 55),
            )

    # ─────────────────────────────────────────────────────────────────────────
    # STRATEGY 3: ZED STRATEGY (HIGH-BETA CATALYST OPENING)
    # ─────────────────────────────────────────────────────────────────────────

    def _evaluate_zed_strategy_entry(
        self,
        ticker: str,
        ctx: Dict[str, Any],
        sig: ReactorSignal,
        df_5m: pd.DataFrame,
        current_price: float,
        now_est: datetime,
    ):
        """
        Executes ZedStrategy 5-step rulebook across high-beta equities:
        1. 7-Day Consecutive Volatility Screen (moves >= 2.0% daily 7 days in a row)
        2. Higher-timeframe Nasdaq Composite (QQQ) regime
        3. 30-minute market open patterns (Golden V-Shape, Straight Rally, Bear False Recovery, Bull Flag)
        4. Catalyst Confluence (> 4 or < 2 on stock/peers)
        5. Mechanical +2.0% Take Profit, -3.5% Stop Loss, +1.0% Breakeven Ratchet
        """
        # Step 1: Verify 7-Day Consecutive Volatility Screen across dynamic universe
        if ticker not in self.qualified_7day_volatility_tickers:
            df_1d = ctx.get("df_1d")
            if df_1d is not None and not df_1d.empty and len(df_1d) >= 7:
                is_ok, avg_r, _ = check_7day_consecutive_volatility(
                    ticker, now_est.date(), df_1d, min_daily_range_pct=0.020, lookback_days=7
                )
                if is_ok:
                    self.qualified_7day_volatility_tickers.add(ticker)
                    logger.info(f"[{ticker}] PASSED 7-Day Volatility Screen ({avg_r:.2%}) -> Active in ZedStrategy universe.")
                else:
                    return
            else:
                return

        pdc = ctx.get("pdc")
        daily_atr = ctx.get("daily_atr", current_price * 0.025)

        today_bars = df_5m[df_5m.index.date == now_est.date()]
        if len(today_bars) < 2:
            return

        open_price = float(today_bars.iloc[0]["open"])
        session_low = float(today_bars["low"].min())
        session_high = float(today_bars["high"].max())

        last_bar = today_bars.iloc[-1]
        prev_bar = today_bars.iloc[-2]
        is_green_reversal = (last_bar["close"] > last_bar["open"]) and (last_bar["close"] > prev_bar["high"])
        is_red_breakdown = (last_bar["close"] < last_bar["open"]) and (last_bar["close"] < prev_bar["low"])

        # Catalyst Confluence
        today_str = now_est.strftime("%Y-%m-%d")
        cat_analysis = CatalystConfluenceEngine.analyze_catalysts(
            target_ticker=ticker,
            target_date_str=today_str,
            signals_cache=list(self.session_signals.values())
        )
        cat_bias = cat_analysis["catalyst_bias"]
        cat_type = cat_analysis["catalyst_type"]

        # Nasdaq QQQ Regime
        qqq_regime = "BULL_MARKET"
        if "QQQ" in self.active_watchlist:
            qqq_pdc = self.active_watchlist["QQQ"].get("pdc")
            qqq_px = self.get_realtime_price("QQQ")
            if qqq_pdc and qqq_px and qqq_px < qqq_pdc:
                qqq_regime = "BEAR_MARKET"

        tp_pct = 0.020  # +2.0% Take Profit
        sl_pct = 0.035  # -3.5% Stop Loss
        trigger_setup = None

        # Pattern 2: Straight Rally Breakout (Bull Market + Bullish Catalyst > 4)
        if qqq_regime == "BULL_MARKET" and cat_bias == "BULLISH" and now_est.time() <= dtime(9, 45):
            gain_from_open = (current_price - open_price) / open_price
            if gain_from_open >= 0.008 and is_green_reversal:
                sl = min(current_price * (1.0 - sl_pct), session_low)
                tp = current_price * (1.0 + tp_pct)
                trigger_setup = ("BUY", current_price, sl, tp, f"PATTERN_2_STRAIGHT_RALLY | {cat_type}")

        # Pattern 1: Golden V-Shape (Bull Market + Neutral Catalyst -> PDC Rebound)
        elif qqq_regime == "BULL_MARKET" and cat_bias == "NEUTRAL" and pdc:
            drop_from_open = (open_price - current_price) / open_price
            tested_pdc = (drop_from_open >= 0.008 and abs(current_price - pdc) / pdc <= 0.008) or (current_price <= pdc and drop_from_open >= 0.010)
            if tested_pdc and is_green_reversal:
                sl = min(current_price * (1.0 - sl_pct), session_low - (0.002 * current_price))
                tp = current_price * (1.0 + tp_pct)
                trigger_setup = ("BUY", current_price, sl, tp, "PATTERN_1_GOLDEN_V_SHAPE_PDC_REBOUND")

        # Pattern 4: Forensic COIN V-Recovery + Higher-Low Bull Flag
        elif qqq_regime == "BULL_MARKET" and cat_bias == "BULLISH":
            dip_depth = (open_price - session_low) / open_price
            bounce_height = (session_high - session_low) / session_low
            if dip_depth >= 0.008 and bounce_height >= 0.008:
                is_higher_low = (last_bar["low"] >= session_low * 1.006) and (current_price < session_high)
                if is_higher_low and is_green_reversal:
                    sl = session_low - (0.003 * current_price)
                    tp = current_price * (1.0 + tp_pct)
                    trigger_setup = ("BUY", current_price, sl, tp, f"PATTERN_4_FORENSIC_COIN_BULL_FLAG | {cat_type}")

        # Pattern 3: Bear Market False Recovery Breakdown
        elif (qqq_regime == "BEAR_MARKET" or cat_bias == "BEARISH") and (current_price < open_price):
            attempted_recovery = (session_high < open_price * 1.003) and (session_high > session_low * 1.004)
            breaks_morning_low = (current_price < session_low) and is_red_breakdown
            if attempted_recovery and breaks_morning_low:
                sl = min(current_price * (1.0 + sl_pct), session_high + (0.003 * current_price))
                tp = current_price * (1.0 - tp_pct)
                trigger_setup = ("SELL", current_price, sl, tp, f"PATTERN_3_BEAR_FALSE_RECOVERY | {cat_type}")

        if trigger_setup:
            side, entry_p, sl, tp, reason = trigger_setup
            self._execute_live_trade(
                strategy_name="ZedStrategy",
                ticker=ticker,
                side=side,
                entry_price=entry_p,
                stop_loss=sl,
                take_profit=tp,
                reason=reason,
                sig=sig,
                ctx=ctx,
                be_trigger_r=1.0,
                eod_flatten_time=dtime(15, 55),
            )

    # Backward compatibility alias
    _evaluate_high_beta_catalyst_open_entry = _evaluate_zed_strategy_entry

    # ─────────────────────────────────────────────────────────────────────────
    # STRATEGY 4: ZED INSTITUTIONAL V-RECOVERY (5 QUANTITATIVE ENHANCEMENTS)
    # ─────────────────────────────────────────────────────────────────────────

    def _evaluate_zed_institutional_entry(
        self,
        ticker: str,
        ctx: Dict[str, Any],
        sig: ReactorSignal,
        candles_5m: Optional[pd.DataFrame],
        current_price: float,
        now_est: datetime,
    ):
        """
        Executes ZedInstitutionalStrategy with all 5 upgrades:
        1. 7-Day Consecutive Volatility Screen (>= 2.0% daily)
        2. Volume Profile & Intraday VWAP Confluence
        3. Higher-Timeframe Nasdaq (QQQ) Bull Market Filter + Relative Strength Divergence
        4. Structural Volatility Stop (1.2x of 15m ATR below session low, max 3.0%)
        5. Scaled Profit Targets (+2.0% TP1, +3.5% TP2 Runner, +1.0% Breakeven Ratchet)
        """
        # Step 1: 7-Day Volatility Qualification across dynamic universe
        if ticker not in self.qualified_7day_volatility_tickers:
            df_1d = ctx.get("df_1d")
            if df_1d is not None and not df_1d.empty and len(df_1d) >= 7:
                is_ok, avg_r, _ = check_7day_consecutive_volatility(
                    ticker, now_est.date(), df_1d, min_daily_range_pct=0.020, lookback_days=7
                )
                if is_ok:
                    self.qualified_7day_volatility_tickers.add(ticker)
                else:
                    return
            else:
                return

        today = now_est.date()
        date_str = today.strftime("%Y-%m-%d")

        if candles_5m is None or candles_5m.empty:
            return

        today_bars = candles_5m[candles_5m.index.date == today]
        if len(today_bars) < 3:
            return

        # Fetch daily levels & 20D ATR via Alpaca (previous day = last bar strictly before today)
        pdc = ctx.get("pdc")
        daily_atr = ctx.get("daily_atr")
        if not pdc or not daily_atr:
            try:
                if self.data_client:
                    start_utc = datetime.now(timezone.utc) - timedelta(days=40)
                    req_d = StockBarsRequest(symbol_or_symbols=ticker, timeframe=TimeFrame.Day, start=start_utc)
                    b_d = self.data_client.get_stock_bars(req_d)
                    if b_d and hasattr(b_d, "df") and not b_d.df.empty:
                        df_d = b_d.df
                        if isinstance(df_d.index, pd.MultiIndex):
                            df_d = df_d.xs(ticker) if ticker in df_d.index.levels[0] else df_d.droplevel(0)
                        df_d.columns = [str(c).lower() for c in df_d.columns]
                        prior = self._bars_before(df_d, today)
                        if prior is not None and len(prior) >= 2:
                            pdc = float(prior["close"].iloc[-1])
                            daily_atr = float(calculate_atr(prior, length=min(14, len(prior) - 1))) or (pdc * 0.025)
                            ctx["pdc"] = pdc
                            ctx["daily_atr"] = daily_atr
            except Exception:
                pass

        if not pdc or not daily_atr or (daily_atr / pdc) < 0.020:
            return

        # Nasdaq (QQQ) intraday regime vs TODAY's 09:30 open, refreshed every 5 minutes.
        qqq_regime, qqq_5m = self._get_qqq_intraday_regime(now_est)
        if qqq_regime != "BULL_MARKET":
            return

        # Compute intraday VWAP
        today_bars = today_bars.copy()
        today_bars["vwap"] = compute_vwap(today_bars)
        cur_vwap = float(today_bars["vwap"].iloc[-1])

        # RVOL filter
        vol_ma20 = float(today_bars["volume"].rolling(min(20, len(today_bars))).mean().iloc[-1])
        cur_vol = float(today_bars["volume"].iloc[-1])
        rvol = (cur_vol / vol_ma20) if vol_ma20 > 0 else 1.0

        last_bar = today_bars.iloc[-1]
        prev_bar = today_bars.iloc[-2]
        is_green_reversal = (last_bar["close"] > last_bar["open"]) and (last_bar["close"] > prev_bar["high"])

        open_price = float(today_bars.iloc[0]["open"])
        session_low = float(today_bars["low"].min())

        vwap_reclaimed = (current_price >= cur_vwap) or (last_bar["low"] <= cur_vwap and current_price > cur_vwap)
        rvol_confirmed = (rvol >= 1.5) or (cur_vol >= vol_ma20 * 1.3)

        # Bullish divergence vs QQQ
        has_bullish_div = True
        if qqq_5m is not None and len(qqq_5m) >= 2:
            q_last = qqq_5m.iloc[-1]
            q_prev = qqq_5m.iloc[-2]
            q_dropping = float(q_last["low"]) <= float(q_prev["low"])
            stock_holding = float(last_bar["low"]) >= float(prev_bar["low"])
            has_bullish_div = (not q_dropping) or stock_holding

        # Catalyst analysis
        cat_analysis = CatalystConfluenceEngine.analyze_catalysts(
            ticker, date_str, signals_cache=list(self.session_signals.values())
        )
        cat_bias = cat_analysis.get("catalyst_bias", "NEUTRAL")

        drop_from_open = (open_price - session_low) / open_price
        bounce_height = (current_price - session_low) / max(0.01, session_low)

        if (
            is_green_reversal
            and vwap_reclaimed
            and rvol_confirmed
            and has_bullish_div
            and (cat_bias == "BULLISH" or drop_from_open >= 0.010)
            and bounce_height >= 0.006
        ):
            atr_buffer = 1.2 * (daily_atr * 0.20)
            hard_sl = max(session_low - atr_buffer, current_price * 0.970)
            tp1 = current_price * 1.020
            reason = f"VWAP Reclaimed (${cur_vwap:.2f}) | RVOL={rvol:.1f}x | Bullish Div Confirmed | {cat_analysis.get('catalyst_type', 'V_RECOVERY')}"

            self._execute_live_trade(
                strategy_name="ZedInstitutionalStrategy",
                ticker=ticker,
                side="BUY",
                entry_price=current_price,
                stop_loss=hard_sl,
                take_profit=tp1,
                reason=reason,
                sig=sig,
                ctx=ctx,
                be_trigger_r=1.0,
                eod_flatten_time=dtime(15, 55),
            )

    def _get_qqq_intraday_regime(self, now_est: datetime) -> Tuple[Optional[str], Optional[pd.DataFrame]]:
        """BULL_MARKET / BEAR_MARKET from QQQ's live price vs today's 09:30 open, cached for
        QQQ_REGIME_TTL_SEC. (None, None) when today's QQQ bars are unavailable (no assumed regime)."""
        today = now_est.date()
        cache = self._qqq_regime_cache
        if cache and cache.get("date") == today and time.time() - cache.get("ts", 0) < QQQ_REGIME_TTL_SEC:
            return cache["regime"], cache["df"]
        regime, rth = None, None
        try:
            df_q, _ = self._fetch_recent_intraday_candles("QQQ")
            if df_q is not None and not df_q.empty:
                today_q = df_q[df_q.index.date == today]
                rth = today_q[today_q.index.time >= dtime(9, 30)]
                if not rth.empty:
                    q_open = float(rth["open"].iloc[0])
                    q_curr = self.get_realtime_price("QQQ") or float(rth["close"].iloc[-1])
                    regime = "BULL_MARKET" if q_curr >= q_open * 0.998 else "BEAR_MARKET"
                else:
                    rth = None
        except Exception as e:
            logger.warning(f"[QQQ Regime] Could not compute intraday regime: {e}")
            regime, rth = None, None
        self._qqq_regime_cache = {"date": today, "ts": time.time(), "regime": regime, "df": rth}
        return regime, rth

    # Backward compatibility alias
    _evaluate_institutional_v_recovery_entry = _evaluate_zed_institutional_entry

    # ─────────────────────────────────────────────────────────────────────────
    # 4. MULTI-TIER ETF ORDER EXECUTION & DB ORDERS SYNCHRONIZATION
    # ─────────────────────────────────────────────────────────────────────────

    def _get_etf_level_for_strategy(self, strategy_name: str) -> int:
        """Determines target ETF level based on strategy rules."""
        s = strategy_name.lower()
        if "zed" in s or "institutional" in s or "sweep" in s or "liquidity" in s:
            return 3  # Level 3: Diamond Hands
        elif "reactor" in s or "fade" in s or "catalyst" in s or "marketopen" in s:
            return 2  # Level 2: Steady Grind
        elif "investor" in s or s.startswith("l1") or "dca" in s or "index" in s or "boomer" in s:
            return 1  # Level 1: Boomer Haven
        return 3

    def _is_blacklisted(self, ticker: str) -> bool:
        today = datetime.now(self.tz_est).date().isoformat()
        return self.ticker_blacklist.get(str(ticker).upper()) == today

    def _blacklist_ticker(self, ticker: str, reason: str):
        """Stops all new orders in `ticker` for the rest of the trading day."""
        tk = str(ticker).upper()
        today = datetime.now(self.tz_est).date().isoformat()
        if self.ticker_blacklist.get(tk) == today:
            return
        self.ticker_blacklist[tk] = today
        logger.warning(f"[BLACKLIST] {tk} blacklisted for {today}: {reason}")
        self._persist_state()

    def _get_asset(self, client: TradingClient, ticker: str) -> Optional[Any]:
        today = datetime.now(self.tz_est).date()
        cached = self._asset_cache.get(ticker.upper())
        if cached and cached[0] == today:
            return cached[1]
        asset = client.get_asset(ticker)
        self._asset_cache[ticker.upper()] = (today, asset)
        return asset

    def _short_allowed(self, etf_ctx: "EtfAccountContext", ticker: str, price: float) -> Tuple[bool, str, bool]:
        """(allowed, reason, definitive). Shorts need price >= MIN_SHORT_PRICE and an asset that is
        tradable, shortable and easy_to_borrow. `definitive` False = transient lookup failure."""
        if price < MIN_SHORT_PRICE:
            return False, f"price ${price:.2f} below the ${MIN_SHORT_PRICE:.2f} short minimum", True
        if self.dry_run or not etf_ctx.trading_client:
            return True, "", True
        try:
            asset = self._get_asset(etf_ctx.trading_client, ticker)
        except Exception as e:
            if _is_client_error(e):
                return False, f"asset lookup rejected: {e}", True
            return False, f"asset lookup failed: {e}", False
        if not getattr(asset, "tradable", True):
            return False, "asset not tradable", True
        if not getattr(asset, "shortable", False):
            return False, "asset cannot be sold short", True
        if not getattr(asset, "easy_to_borrow", False):
            return False, "asset not easy to borrow", True
        return True, "", True

    def _execute_live_trade(
        self,
        strategy_name: str,
        ticker: str,
        side: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        reason: str,
        sig: ReactorSignal,
        ctx: Dict[str, Any],
        be_trigger_r: float = 1.2,
        eod_flatten_time: dtime = dtime(15, 50),
    ):
        """Sizes position by conviction-weighted risk, submits to Alpaca, and records to DB."""
        target_level = self._get_etf_level_for_strategy(strategy_name)
        etf_ctx = self.etf_accounts.get(target_level)
        if not etf_ctx:
            logger.error(f"ETF account context for Level {target_level} not found. Aborting execution.")
            return

        if self._is_blacklisted(ticker):
            logger.debug(f"[{ticker}] Blacklisted for today; skipping {strategy_name} entry.")
            return

        # Strict single-position protection: prevent duplicate orders for same ticker on this ETF
        if any(p.get("ticker") == ticker and p.get("etf_level") == target_level for p in self.active_positions.values()):
            logger.info(f"[{ticker}] Active position already open in ETF Level {target_level}. Skipping duplicate execution.")
            return

        if ctx.get("trades_taken", 0) >= 1:
            logger.info(f"[{ticker}] Maximum daily trades already reached (1/1). Skipping execution.")
            return

        # Shorts: shortable / easy-to-borrow / minimum price, checked BEFORE submitting.
        if side.upper() == "SELL":
            allowed, why, definitive = self._short_allowed(etf_ctx, ticker, entry_price)
            if not allowed:
                logger.warning(f"[{ticker}] Short entry skipped ({strategy_name}): {why}")
                if definitive:
                    self._blacklist_ticker(ticker, why)
                return

        # Mark trade immediately to lock out race conditions
        ctx["trades_taken"] = ctx.get("trades_taken", 0) + 1

        # Conviction-weighted sizing: 1.0% to 2.5%
        comp_score = getattr(sig, "composite_conviction", 0.70)
        norm_score = max(0.0, min(1.0, (comp_score - 0.70) / 0.30))
        risk_pct = 0.010 + (norm_score * 0.015)

        risk_per_share = abs(entry_price - stop_loss)
        if risk_per_share <= 0:
            ctx["trades_taken"] = max(0, ctx.get("trades_taken", 1) - 1)
            return

        portfolio_to_risk = etf_ctx.portfolio_value or (100000.0 if target_level == 2 else 1000000.0)

        # Strict 5% portfolio allocation cap per trade (prevents going all in)
        MAX_TRADE_ALLOCATION_PCT = etf_ctx.max_trade_pct
        max_trade_notional = portfolio_to_risk * MAX_TRADE_ALLOCATION_PCT
        max_qty_from_capital = floor(max_trade_notional / max(0.01, entry_price))

        # Risk-based lot sizing (1.0% to 2.5% risk budget)
        qty_from_risk = floor((portfolio_to_risk * risk_pct) / risk_per_share)

        # Strictly cap quantity so position never exceeds 5% of portfolio value
        qty = min(qty_from_risk, max_qty_from_capital)

        # Ensure at least 1 share if affordable
        if qty < 1 and entry_price <= max_trade_notional * 1.10:
            qty = 1

        # Check broker buying power buffer
        if etf_ctx.buying_power > 0:
            max_bp_qty = floor((etf_ctx.buying_power * 0.90) / max(0.01, entry_price))
            qty = min(qty, max_bp_qty)

        if qty <= 0:
            logger.warning(
                f"[{ticker}] Calculated quantity is 0 shares (ETF L{target_level} 5% Cap=${max_trade_notional:,.2f} | "
                f"Entry=${entry_price:.2f}). Skipping order execution."
            )
            ctx["trades_taken"] = max(0, ctx.get("trades_taken", 1) - 1)
            return

        total_amount = round(qty * entry_price, 2)
        pos_id = f"L{target_level}_{strategy_name}_{ticker}_{datetime.now().strftime('%H%M%S')}"

        actual_alloc_pct = (total_amount / portfolio_to_risk) if portfolio_to_risk > 0 else 0.0
        logger.info(
            f"[ORDER TRIGGER] Level {target_level} ({etf_ctx.name}) | {strategy_name} | {ticker} {side} {qty} shares @ ${entry_price:.2f} | "
            f"Notional=${total_amount:,.2f} ({actual_alloc_pct:.2%} of L{target_level} PV, <=5% cap) | "
            f"SL=${stop_loss:.2f} | TP=${take_profit:.2f} | Risk=${risk_per_share * qty:,.2f} | {reason}"
        )

        alpaca_order_id = None
        if not self.dry_run:
            if not etf_ctx.trading_client:
                logger.error(f"[Alpaca Error] Trading client for ETF Level {target_level} not initialized. Cannot execute order.")
                return

            try:
                # Alpaca bracket validation safety guard: ensure SL & TP are strictly on correct sides of entry
                min_spread = max(0.05, round(entry_price * 0.005, 2))
                if side.upper() == "BUY":
                    if stop_loss >= entry_price - min_spread:
                        stop_loss = round(entry_price - min_spread, 2)
                    if take_profit <= entry_price + min_spread:
                        take_profit = round(entry_price + min_spread, 2)
                else:  # SELL / Short
                    if stop_loss <= entry_price + min_spread:
                        stop_loss = round(entry_price + min_spread, 2)
                    if take_profit >= entry_price - min_spread:
                        take_profit = round(entry_price - min_spread, 2)

                order_side = OrderSide.BUY if side.upper() == "BUY" else OrderSide.SELL
                req = MarketOrderRequest(
                    symbol=ticker,
                    qty=qty,
                    side=order_side,
                    time_in_force=TimeInForce.DAY,
                    order_class=OrderClass.BRACKET,
                    take_profit=TakeProfitRequest(limit_price=round(take_profit, 2)),
                    stop_loss=StopLossRequest(stop_price=round(stop_loss, 2)),
                )
                submitted = etf_ctx.trading_client.submit_order(order_data=req)
                alpaca_order_id = str(submitted.id)
                logger.info(f"[Alpaca L{target_level} Bracket Order Placed] Order ID: {alpaca_order_id} | Status: {submitted.status}")

                self._sleep(1.0)
                _, _, fill_px = self._order_fill_info(etf_ctx.trading_client, alpaca_order_id)
                if fill_px:
                    entry_price = fill_px
                    total_amount = round(qty * entry_price, 2)
                    logger.info(f"[Alpaca Fill Confirmed] Actual Fill Price: ${entry_price:.2f} (Total: ${total_amount:,.2f})")
            except Exception as e:
                logger.error(f"[Alpaca L{target_level} Order REJECTED/FAILED] Could not submit {side} order for {ticker}: {e}")
                ctx["trades_taken"] = max(0, ctx.get("trades_taken", 1) - 1)
                if _is_client_error(e):
                    # A 4xx will be rejected again next tick: stop retrying this ticker today.
                    self._blacklist_ticker(ticker, f"broker rejected order (HTTP {_api_status(e)}): {e}")
                return

        # Record into active positions state
        pos_record = {
            "pos_id": pos_id,
            "alpaca_order_id": alpaca_order_id,
            "strategy": strategy_name,
            "ticker": ticker,
            "side": side,
            "entry_price": entry_price,
            "quantity": qty,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "initial_risk": risk_per_share,
            "be_trigger_r": be_trigger_r,
            "breakeven_ratchet": False,
            "eod_flatten_time": eod_flatten_time,
            "entry_time": datetime.now(self.tz_est),
            "status": "OPEN",
            "etf_level": target_level,
            "db_order_id": None,
        }

        # Write to MySQL `orders` table with exact etf_level and prefix
        db_id = self._record_order_to_database(pos_record, total_amount, etf_level=target_level)
        pos_record["db_order_id"] = db_id

        self.active_positions[pos_id] = pos_record
        etf_ctx.active_positions[pos_id] = pos_record
        self._persist_state()
        self._sync_sub_accounts_database()

        # Send Real-Time Alert to Telegram Trades Bot (@gotti_trades_bot)
        self._notify_trade_opened(pos_record, total_amount, reason)

    def _record_order_to_database(self, pos: Dict[str, Any], total_amount: float, etf_level: int = 3) -> Optional[int]:
        """Inserts trade record into MySQL `orders` table with etf_level."""
        conn = None
        cursor = None
        try:
            conn = get_mysql_connection()
            cursor = conn.cursor()
            order_date_str = pos["entry_time"].strftime("%d/%m/%y")
            query = """
            INSERT INTO orders (
                order_date, symbol, name, etf_level, status, buy_price, sell_price, profit, order_amount, total_amount, order_type
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
            """
            buy_px = pos["entry_price"] if pos["side"] == "BUY" else None
            sell_px = pos["entry_price"] if pos["side"] == "SELL" else None
            strat_name = pos['strategy']
            # Do not add [L1], [L2], [L3] to order names per user requirement
            full_name = f"{strat_name} Live" if not strat_name.endswith("Live") else strat_name

            params = (
                order_date_str,
                pos["ticker"],
                full_name,
                etf_level,
                str(pos.get("status", "Open")).strip().capitalize(),
                buy_px,
                sell_px,
                pos.get("profit"),
                pos["quantity"],
                total_amount,
                pos["side"].capitalize(),
            )
            cursor.execute(query, params)
            conn.commit()
            db_id = cursor.lastrowid
            logger.info(f"Recorded order in MySQL `orders` table (ID: {db_id}, ETF: L{etf_level}, Name: {full_name}).")
            return db_id
        except Exception as e:
            logger.error(f"Failed to record order to MySQL `orders` table: {e}")
            return None
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def _update_order_in_database(self, pos: Dict[str, Any], exit_price: float, profit: float):
        """Updates closed order status and realized P&L in MySQL `orders` table."""
        if not pos.get("db_order_id"):
            return
        conn = None
        cursor = None
        try:
            conn = get_mysql_connection()
            cursor = conn.cursor()
            query = """
            UPDATE orders 
            SET status = 'Closed', 
                sell_price = COALESCE(sell_price, %s),
                buy_price = COALESCE(buy_price, %s),
                profit = %s
            WHERE id = %s;
            """
            s_px = exit_price if pos["side"] == "BUY" else pos["entry_price"]
            b_px = pos["entry_price"] if pos["side"] == "BUY" else exit_price
            cursor.execute(query, (s_px, b_px, round(profit, 2), pos["db_order_id"]))
            conn.commit()
            logger.info(f"Updated MySQL `orders` table for Order #{pos['db_order_id']}: Status=Closed, Profit=${profit:+,.2f}")
        except Exception as e:
            logger.error(f"Failed to update order in MySQL: {e}")
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    # ─────────────────────────────────────────────────────────────────────────
    # 5. ACTIVE POSITION MANAGEMENT & EOD FLATTEN
    # ─────────────────────────────────────────────────────────────────────────

    def _eod_flatten_dt(self, pos: Dict[str, Any], now_est: datetime, close_dt: Optional[datetime]) -> datetime:
        """The position's flatten time expressed relative to the ACTUAL session close: a 15:55
        flatten means 'close - 5 min', i.e. 12:55 on a 13:00 early-close day."""
        eod = pos.get("eod_flatten_time") or dtime(15, 50)
        if isinstance(eod, str):
            try:
                eod = dtime(*[int(x) for x in eod.split(":")])
            except Exception:
                eod = dtime(15, 50)
        minutes_before_close = max(0, 16 * 60 - (eod.hour * 60 + eod.minute))
        if close_dt is not None:
            return close_dt - timedelta(minutes=minutes_before_close)
        return now_est.replace(hour=eod.hour, minute=eod.minute, second=0, microsecond=0)

    def manage_active_positions(self, now_est: datetime):
        """
        Monitors open positions, applies Breakeven Ratchets (moving the broker stop leg),
        and executes strict EOD flattening before the actual market close. Each position is
        isolated: one failure never prevents the others from being flattened.
        """
        bounds = self.get_session_bounds(now_est)
        close_dt = bounds[1] if bounds else None
        changed = False
        for pos_id, pos in list(self.active_positions.items()):
            try:
                if self._manage_single_position(pos, now_est, close_dt):
                    changed = True
            except Exception as e:
                logger.error(f"[{pos.get('ticker')}] Position management error ({pos_id}): {e}", exc_info=True)
        if changed:
            self._persist_state()

    def _manage_single_position(self, pos: Dict[str, Any], now_est: datetime, close_dt: Optional[datetime]) -> bool:
        """Returns True if local state changed."""
        ticker = pos["ticker"]
        side = pos["side"]
        entry_p = float(pos["entry_price"])
        initial_risk = float(pos.get("initial_risk") or 0.0)
        is_l1 = pos.get("etf_level") == 1 or pos.get("strategy") == "Index_DCA"
        live_px = self.get_realtime_price(ticker)
        changed = False

        # 1. Breakeven stop ratchet: move the broker's stop leg first, then the local stop.
        if (
            live_px and not is_l1 and initial_risk > 0
            and not pos.get("breakeven_ratchet", False) and not pos.get("be_ratchet_gave_up")
        ):
            gain = (live_px - entry_p) if side == "BUY" else (entry_p - live_px)
            r_mult = gain / initial_risk
            if r_mult >= pos.get("be_trigger_r", 1.2):
                if self._move_broker_stop(pos, entry_p):
                    pos["stop_loss"] = entry_p
                    pos["breakeven_ratchet"] = True
                    logger.info(f"[BREAKEVEN RATCHET] {ticker} reached +{r_mult:.1f}R! Stop moved to entry (${entry_p:.2f}).")
                else:
                    failures = pos.get("be_ratchet_failures", 0) + 1
                    pos["be_ratchet_failures"] = failures
                    if failures >= 3:
                        pos["be_ratchet_gave_up"] = True
                        self._alert(f"[BREAKEVEN RATCHET] Could not move the broker stop for {ticker} after 3 attempts; original stop remains.")
                changed = True

        # 2. Strict EOD flatten (never for Level 1 buy & hold)
        if is_l1:
            return changed
        entry_time = pos.get("entry_time")
        entry_day = None
        if isinstance(entry_time, datetime):
            entry_day = (entry_time.astimezone(self.tz_est) if entry_time.tzinfo else entry_time).date()
        carried_overnight = entry_day is not None and entry_day < now_est.date()
        eod_dt = self._eod_flatten_dt(pos, now_est, close_dt)
        if now_est >= eod_dt or carried_overnight:
            logger.info(
                f"[EOD FLATTEN] Flattening {ticker} ({pos['strategy']}) at {now_est.strftime('%H:%M:%S')} ET "
                f"(flatten time {eod_dt.strftime('%H:%M')}{', carried overnight' if carried_overnight else ''})."
            )
            return self._close_position(pos, exit_price=live_px or entry_p, exit_reason="EOD_FLATTEN") or changed

        # 3. Local TP/SL only when no broker bracket protects the position (dry-run / imported).
        has_bracket = bool(pos.get("alpaca_order_id")) and not self.dry_run
        if live_px and not has_bracket:
            hit = None
            if side == "BUY":
                if live_px >= pos["take_profit"]:
                    hit = (pos["take_profit"], "HIT_TAKE_PROFIT")
                elif live_px <= pos["stop_loss"]:
                    hit = (pos["stop_loss"], "STOPPED_OUT")
            else:
                if live_px <= pos["take_profit"]:
                    hit = (pos["take_profit"], "HIT_TAKE_PROFIT")
                elif live_px >= pos["stop_loss"]:
                    hit = (pos["stop_loss"], "STOPPED_OUT")
            if hit:
                return self._close_position(pos, exit_price=hit[0], exit_reason=hit[1]) or changed
        return changed

    def _move_broker_stop(self, pos: Dict[str, Any], new_stop: float) -> bool:
        """replace_order on the open stop leg of the position's bracket. Positions without a broker
        bracket (dry-run / imported) only have the local stop, so there is nothing to move."""
        if self.dry_run or not pos.get("alpaca_order_id"):
            return True
        etf_ctx = self.etf_accounts.get(pos.get("etf_level", 3))
        client = etf_ctx.trading_client if etf_ctx else None
        if client is None:
            return False
        ticker = pos["ticker"]
        try:
            parent = client.get_order_by_id(pos["alpaca_order_id"], filter=GetOrderByIdRequest(nested=True))
            stop_leg = None
            for leg in (getattr(parent, "legs", None) or []):
                otype = _enum_val(getattr(leg, "order_type", None) or getattr(leg, "type", None))
                if otype in ("stop", "stop_limit") and _enum_val(getattr(leg, "status", None)) in OPEN_ORDER_STATES:
                    stop_leg = leg
                    break
            if stop_leg is None:
                logger.warning(f"[BREAKEVEN RATCHET] {ticker}: no open stop leg on order {pos['alpaca_order_id']}.")
                return False
            price = round(new_stop, 2) if new_stop >= 1 else round(new_stop, 4)
            client.replace_order_by_id(stop_leg.id, ReplaceOrderRequest(stop_price=price))
            logger.info(f"[BREAKEVEN RATCHET] {ticker}: broker stop leg {stop_leg.id} replaced -> ${price}")
            return True
        except Exception as e:
            logger.warning(f"[BREAKEVEN RATCHET] {ticker}: replace_order failed: {e}")
            return False

    def _broker_flatten(self, etf_ctx: "EtfAccountContext", ticker: str,
                        qty: Optional[float] = None) -> Tuple[bool, Optional[float], str]:
        """
        Cancels the ticker's open orders (bracket legs), closes the position (all, or `qty`
        shares) with retries, and confirms with get_open_position().
        Returns (confirmed, fill_price_or_None, detail).
        """
        client = etf_ctx.trading_client
        try:
            for o in client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[ticker])) or []:
                try:
                    client.cancel_order_by_id(o.id)
                except Exception as e:
                    logger.warning(f"[Close {ticker}] Could not cancel open order {o.id}: {e}")
        except Exception as e:
            logger.warning(f"[Close {ticker}] Could not list open orders: {e}")

        held = self._broker_position_qty(client, ticker)
        if held is None:
            return False, None, "could not read the broker position"
        if held == 0:
            return True, None, "already flat"

        keep = 0.0 if qty is None or qty >= abs(held) else abs(held) - float(qty)
        fill_px: Optional[float] = None
        last_err = ""
        for attempt in range(1, CLOSE_MAX_ATTEMPTS + 1):
            try:
                if keep > 0:
                    order = client.close_position(ticker, close_options=ClosePositionRequest(qty=str(int(abs(held) - keep))))
                else:
                    order = client.close_position(ticker)
                order_id = getattr(order, "id", None)
                if order_id is not None:
                    status, filled_qty, px = self._wait_for_fill(client, order_id)
                    if px:
                        fill_px = px
                    if status is not None and status not in OPEN_ORDER_STATES and status != "filled" and filled_qty <= 0:
                        last_err = f"close order {order_id} ended '{status}'"
            except Exception as e:
                if _is_not_found(e):
                    return True, fill_px, "already flat"
                last_err = f"close_position failed: {e}"
                logger.warning(f"[Close {ticker}] attempt {attempt}/{CLOSE_MAX_ATTEMPTS}: {e}")

            held_now = self._broker_position_qty(client, ticker)
            if held_now is not None:
                if abs(held_now) <= keep + 1e-9:
                    return True, fill_px, ""
                held = held_now
            if attempt < CLOSE_MAX_ATTEMPTS:
                self._sleep(1.0 * attempt)
        return False, fill_px, last_err or f"position still open at the broker ({held:g} shares)"

    def _close_position(self, pos: Dict[str, Any], exit_price: float, exit_reason: str) -> bool:
        """
        Flattens the position at its ETF tier's broker and, ONLY once the close is confirmed,
        finalizes P&L / DB / local state (removing it from active_positions). If the close cannot
        be confirmed the position stays tracked (retried next tick) and an alert is raised.
        Returns True when the position was closed and finalized.
        """
        ticker = pos["ticker"]
        target_level = pos.get("etf_level", 3)
        etf_ctx = self.etf_accounts.get(target_level)

        if self.dry_run:
            self._finalize_close(pos, exit_price, exit_reason, price_source="simulated")
            return True
        if pos.get("close_failures") and time.time() - pos.get("last_close_attempt_ts", 0) < CLOSE_RETRY_INTERVAL_SEC:
            return False  # recent failed attempt: don't cancel/resubmit a (possibly queued) close every tick
        pos["last_close_attempt_ts"] = time.time()
        if not etf_ctx or not etf_ctx.trading_client:
            self._report_close_failure(pos, f"no trading client for ETF Level {target_level}")
            return False

        ok, fill_px, detail = self._broker_flatten(etf_ctx, ticker)
        if not ok:
            self._report_close_failure(pos, detail)
            return False
        if fill_px is None:
            fill_px = self._lookup_exit_fill(etf_ctx.trading_client, pos)
        self._finalize_close(
            pos, fill_px if fill_px else exit_price, exit_reason,
            price_source="broker_fill" if fill_px else "estimate",
        )
        return True

    def _report_close_failure(self, pos: Dict[str, Any], detail: str):
        failures = pos.get("close_failures", 0) + 1
        pos["close_failures"] = failures
        pos["last_close_error"] = str(detail)[:300]
        msg = (
            f"[CLOSE FAILED] L{pos.get('etf_level', 3)} {pos['ticker']} {pos['side']} {pos['quantity']} "
            f"({pos.get('strategy')}): {detail}. Position is still tracked and will be retried; its bracket "
            f"stop/TP legs may already be cancelled - check the broker."
        )
        if failures == 1 or failures % 20 == 0:
            self._alert(msg)
        else:
            logger.error(msg)
        self._persist_state()

    def _remove_position(self, pos: Dict[str, Any]):
        pid = pos.get("pos_id")
        if pid not in self.active_positions or self.active_positions.get(pid) is not pos:
            pid = next((k for k, v in self.active_positions.items() if v is pos), pid)
        self.active_positions.pop(pid, None)
        etf_ctx = self.etf_accounts.get(pos.get("etf_level", 3))
        if etf_ctx is not None:
            etf_ctx.active_positions.pop(pid, None)

    def _finalize_close(self, pos: Dict[str, Any], exit_price: float, exit_reason: str,
                        price_source: str = "estimate", profit_override: Optional[float] = None):
        """Books a CONFIRMED close: P&L, DB row, local removal, notifications."""
        side = pos["side"]
        qty = pos["quantity"]
        if profit_override is not None:
            profit = profit_override
        elif side == "BUY":
            profit = (exit_price - pos["entry_price"]) * qty
        else:
            profit = (pos["entry_price"] - exit_price) * qty

        pos["status"] = exit_reason
        pos["exit_price"] = exit_price
        pos["exit_price_source"] = price_source
        pos["exit_time"] = datetime.now(self.tz_est)
        pos["profit"] = profit

        logger.info(
            f"[POSITION CLOSED] L{pos.get('etf_level', 3)} | {pos['strategy']} | {pos['ticker']} | "
            f"Exit: ${exit_price:.2f} ({price_source}) | P&L: ${profit:+,.2f} | Reason: {exit_reason}"
        )

        self._remove_position(pos)
        self._update_order_in_database(pos, exit_price, profit)
        self.daily_completed_trades.append(pos)
        self._notify_trade_closed(pos, exit_price, profit, exit_reason)
        self._sync_sub_accounts_database()
        self._persist_state()

    def _notify_trade_opened(self, pos: Dict[str, Any], notional: float, reason: str):
        """Dispatches rich HTML alert to Telegram @gotti_trades_bot upon new execution."""
        lvl = pos.get("etf_level", 3)
        lvl_icons = {
            1: "🛡️ [Level 1: Boomer Haven ETF]",
            2: "⚖️ [Level 2: Steady Grind ETF]",
            3: "🚀 [Level 3: Diamond Hands ETF]",
        }
        lvl_header = lvl_icons.get(lvl, f"[Level {lvl} ETF]")
        side_icon = "🟢 BUY" if pos["side"] == "BUY" else "🔴 SELL"
        msg = (
            "🚀 <b>NEW TRADE EXECUTED</b>\n\n"
            f"<b>Portfolio Tier:</b> <code>{lvl_header}</code>\n"
            f"<b>Strategy:</b> <code>{pos['strategy']}</code>\n"
            f"<b>Asset:</b> <b>{pos['ticker']}</b> | {side_icon}\n"
            f"<b>Quantity:</b> <code>{pos['quantity']:,}</code> shares\n"
            f"<b>Entry Price:</b> <code>${pos['entry_price']:.2f}</code> (Alpaca Executed)\n"
            f"<b>Total Capital:</b> <code>${notional:,.2f}</code> (<=5% cap)\n"
            f"<b>Bracket SL:</b> <code>${pos['stop_loss']:.2f}</code> | <b>TP:</b> <code>${pos['take_profit']:.2f}</code>\n"
            f"<b>Broker Order ID:</b> <code>{pos.get('alpaca_order_id') or 'N/A'}</code>\n"
            f"<b>Confluence:</b> <i>{html.escape(reason)}</i>\n\n"
            f"<i>⚡ Tracked live on {lvl_header}</i>"
        )
        self._notify_telegram(msg)

    def _notify_trade_closed(self, pos: Dict[str, Any], exit_price: float, profit: float, exit_reason: str):
        """Dispatches rich HTML alert to Telegram @gotti_trades_bot upon position close."""
        lvl = pos.get("etf_level", 3)
        lvl_icons = {
            1: "🛡️ [Level 1: Boomer Haven ETF]",
            2: "⚖️ [Level 2: Steady Grind ETF]",
            3: "🚀 [Level 3: Diamond Hands ETF]",
        }
        lvl_header = lvl_icons.get(lvl, f"[Level {lvl} ETF]")
        pnl_badge = "🟢" if profit > 0 else ("🔴" if profit < 0 else "⚪")
        cost = pos["quantity"] * pos["entry_price"]
        pct = (profit / cost * 100) if cost > 0 else 0.0
        msg = (
            "🏁 <b>POSITION CLOSED</b>\n\n"
            f"<b>Portfolio Tier:</b> <code>{lvl_header}</code>\n"
            f"<b>Strategy:</b> <code>{pos['strategy']}</code>\n"
            f"<b>Asset:</b> <b>{pos['ticker']}</b> ({pos['side']})\n"
            f"<b>Exit Price:</b> <code>${exit_price:.2f}</code> (Entry: ${pos['entry_price']:.2f})\n"
            f"<b>Realized P&L:</b> {pnl_badge} <b><code>${profit:+,.2f}</code></b> (<b>{pct:+.2f}%</b>)\n"
            f"<b>Exit Reason:</b> <code>{exit_reason}</code>\n"
            f"<b>Executed At:</b> <code>{datetime.now(self.tz_est).strftime('%H:%M:%S EST')}</code>\n\n"
            "<i>💡 Use /trades or /pnl in @gotti_trades_bot to view updated performance.</i>"
        )
        self._notify_telegram(msg)

    def _update_account_balances(self):
        """Refreshes account balance and portfolio value from Alpaca broker across all ETF tiers."""
        if not self.dry_run:
            for lvl, etf_ctx in self.etf_accounts.items():
                if etf_ctx.trading_client:
                    try:
                        acct = etf_ctx.trading_client.get_account()
                        etf_ctx.portfolio_value = float(acct.portfolio_value or etf_ctx.portfolio_value)
                        etf_ctx.buying_power = float(acct.buying_power or etf_ctx.buying_power)
                        etf_ctx.cash = float(acct.cash or etf_ctx.cash)
                    except Exception:
                        pass
            if 3 in self.etf_accounts:
                self.portfolio_value = self.etf_accounts[3].portfolio_value
                self.buying_power = self.etf_accounts[3].buying_power

    def _housekeeping(self, phase: str):
        """Runs every main-loop iteration: healthcheck heartbeat, singleton-lock keepalive and
        periodic broker reconciliation."""
        self._touch_heartbeat()
        if self._lock is not None and not self._lock.refresh():
            self._alert("[SINGLETON LOCK] Another live trader instance now owns 'gotti_live_trader'; stopping to avoid double orders.")
            self.running = False
            return
        if phase not in ("WEEKEND", "HOLIDAY") and time.time() - self.last_reconcile_time >= RECONCILE_INTERVAL_SEC:
            self.last_reconcile_time = time.time()
            self._run_step("broker reconciliation", self._reconcile_positions_with_broker)

    def run_all_the_time(self):
        """Main service daemon loop executing continuously 24/7 with real-time observer."""
        logger.info("=" * 90)
        logger.info(" GOTTI LIVE NEWS TRADER SERVICE STARTED (REAL-TIME EVENT OBSERVER MODE)")
        logger.info(f" Enabled Strategies: {', '.join(self.enabled_strategies)}")
        logger.info(f" Mode: {'DRY-RUN' if self.dry_run else ('PAPER' if self.paper else 'LIVE')}")
        logger.info(f" Initial Portfolio: ${self.portfolio_value:,.2f}")
        logger.info(" Signal Pipeline: Real-Time WebSocket Push (<5ms) + Sub-Second DB Watcher (0ms lag)")
        logger.info("=" * 90)

        # Start real-time signal observer (WebSocket + reactive DB change detector)
        self.observer.start()

        try:
            while self.running:
                try:
                    now_est = datetime.now(self.tz_est)
                    phase, _ = self.get_market_session_state(now_est)

                    self._housekeeping(phase)
                    if not self.running:
                        break

                    # Reset daily state on date change
                    self._check_and_reset_daily_session(now_est)

                    if phase == "REGULAR_TRADING":
                        # Instant wake on incoming signal event OR 1.0s market tick for live evaluation
                        sig_event = self.observer.get_event(timeout=1.0)
                        if sig_event:
                            self._on_instant_signal_observed(sig_event)

                        self.evaluate_live_market()
                        self._emit_heartbeat(status="ACTIVE_TRADING")

                    elif phase == "PRE_MARKET":
                        # Pre-market: wait for live signal push or 3s tick
                        sig_event = self.observer.get_event(timeout=3.0)
                        if sig_event:
                            self._on_instant_signal_observed(sig_event)
                        self._emit_heartbeat(status="PRE_MARKET_MONITORING")

                    elif phase == "AFTER_HOURS":
                        # After the (possibly early) close: flatten anything still open, queue catalysts
                        if self.active_positions:
                            self.manage_active_positions(now_est)
                        sig_event = self.observer.get_event(timeout=10.0)
                        if sig_event:
                            self._on_instant_signal_observed(sig_event)
                        self._emit_heartbeat(status="AFTER_HOURS_QUEUE")

                    elif phase in ("WEEKEND", "HOLIDAY"):
                        # Market closed all day: wait for events or 60s tick
                        self._emit_heartbeat(status=f"{phase}_IDLE")
                        sig_event = self.observer.get_event(timeout=60.0)
                        if sig_event:
                            self._on_instant_signal_observed(sig_event)

                    else:  # OVERNIGHT
                        # Overnight phase: wait for catalysts or 30s tick
                        self._emit_heartbeat(status="OVERNIGHT_SLEEP")
                        sig_event = self.observer.get_event(timeout=30.0)
                        if sig_event:
                            self._on_instant_signal_observed(sig_event)

                except KeyboardInterrupt:
                    logger.info("Service manually interrupted.")
                    break
                except Exception as e:
                    logger.error(f"Unexpected error in live service loop: {e}", exc_info=True)
                    time.sleep(2)
        finally:
            # Graceful shutdown
            logger.info("Stopping real-time observer and flushing state...")
            self.observer.stop()
            self._persist_state()
            self._emit_heartbeat(status="STOPPED")
            logger.info("Live News Trader Service shut down cleanly.")


def main():
    parser = argparse.ArgumentParser(description="Gotti Live News Trading Service (Alpaca, 3 ETF tiers)")
    parser.add_argument(
        "--mode", choices=["paper", "live"], default="paper",
        help="Execution mode (default: paper). 'live' additionally requires env ALLOW_LIVE_TRADING=1",
    )
    parser.add_argument("--dry-run", action="store_true", help="Simulate orders without submitting to Alpaca")
    parser.add_argument("--once", action="store_true", help="Run a single evaluation cycle and exit (for testing/cron)")
    parser.add_argument(
        "--strategies",
        type=str,
        default=",".join(DEFAULT_STRATEGIES),
        help=(
            "Comma-separated list of strategies to run. The Level 1 Graham/King-of-the-Hill engine is "
            f"opt-in: add {L1_STRATEGY_NAME} to enable it."
        ),
    )

    args = parser.parse_args()

    if args.mode == "live" and os.getenv("ALLOW_LIVE_TRADING") != "1":
        logger.critical("--mode live refused: set ALLOW_LIVE_TRADING=1 in the environment to trade a live account.")
        sys.exit(2)

    active_strats = [s.strip() for s in args.strategies.split(",") if s.strip()]
    is_paper = (args.mode == "paper")

    lock = _SingletonLock()
    if not lock.acquire():
        logger.critical("Another live trader instance is already running (lock 'gotti_live_trader'). Exiting.")
        sys.exit(3)

    try:
        service = LiveNewsTraderService(
            paper=is_paper,
            dry_run=args.dry_run,
            strategies=active_strats,
        )
        service._lock = lock

        if args.once:
            logger.info("Running single evaluation cycle (--once)...")
            now_est = datetime.now(service.tz_est)
            service._check_and_reset_daily_session(now_est)
            service.poll_new_live_signals()
            if service.get_market_session_state(now_est)[0] == "REGULAR_TRADING":
                service.evaluate_live_market()
            else:
                logger.info("Market is not in its regular session; skipping strategy evaluation.")
            service._emit_heartbeat(status="COMPLETED_ONCE")
            logger.info("Single evaluation cycle complete.")
        else:
            service.run_all_the_time()
    finally:
        lock.release()


if __name__ == "__main__":
    main()
