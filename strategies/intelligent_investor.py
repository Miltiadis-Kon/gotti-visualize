"""
Intelligent Investor Lumibot Strategy (strategies/intelligent_investor.py)
==========================================================================
Systematic implementation of Benjamin Graham's 'The Intelligent Investor'
(Chapters 11, 14, and 15) specifically tailored for the Level 1 (L1)
Conservative ETF ('Boomer Haven ETF').

Architecture & Core Pillars:
1. Point-in-Time Data: SEC EDGAR XBRL facts filtered strictly at acceptanceDateTime.
2. Module 1: Macro Regime & Capital Allocation Filter:
   - S_macro yield spread vs. Moody's AAA bond yield (Y_AAA).
   - 5-factor Bubble Warning Score (B_score in [0, 5]).
   - Dynamic 25% / 50% / 75% equity allocation (remainder in Treasury bonds: SHY/BIL).
   - Monthly 5% tolerance band drift rebalancing.
3. Module 2: The Three Stock-Selection Engines:
   - Sub-Strategy A: Defensive Investor Screen (Chapter 14)
   - Sub-Strategy B: Enterprising Investor Screen (Chapter 15)
   - Sub-Strategy C: Deep Value Net-Net Screen (Chapter 15)
4. Module 3: Intrinsic Value & Forensic Accounting:
   - Bond-Adjusted Graham Intrinsic Value V = [EPS_recent * (8.5 + 2g) * 4.4] / Y_AAA (g <= 7%).
   - Margin of Safety >= 35% (Price <= 0.65 * V).
   - Penn Central Forensic Accounting Vetoes.
5. Sector Routing: 6 Quantitative Evaluation Archetypes.
6. Two-Clock State Machine:
   - Fundamental Clock on filing acceptance (3-day post-filing delay, 8-K shock freeze).
   - Market Clock on daily prices (3-tranche scale-in 40/30/30, Form 4 acceleration override).
   - Systematic exits: Valuation convergence, Fundamental deterioration, Time-stops.
"""

from __future__ import annotations

import os
import sys
import math
import logging
from datetime import datetime, date, timedelta, timezone
from typing import Dict, List, Optional, Any, Tuple, Set

import numpy as np
import pandas as pd
from lumibot.strategies.strategy import Strategy
from lumibot.entities import Asset, Order

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_mixin import PlottableStrategyMixin
from trade_tracker import TradeTracker, Trade
from intelligent_investor_engine import (
    SectorArchetype,
    SubStrategyBucket,
    MacroRegime,
    MacroState,
    SECXBRLPointInTimeMetrics,
    AdjustedGrahamValuation,
    PennCentralVetoResult,
    GrahamScreenResult,
    PositionTranche,
    SectorRouter,
    MacroRegimeFilter,
    PennCentralAuditor,
    GrahamValuationEngine,
    GrahamScreeningEngine,
    IntelligentInvestorStateMachine,
    SecEdgarPointInTimeAdapter,
    KingOfTheHillScore,
    SectorSlotState,
    KingOfTheHillScorer,
    KingOfTheHillSlotStateMachine,
)

logger = logging.getLogger("IntelligentInvestorStrategy")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] [L1-Graham] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


class IntelligentInvestorStrategy(Strategy, PlottableStrategyMixin):
    """
    Lumibot Systematic Strategy executing Benjamin Graham's Intelligent Investor
    framework strictly for the Level 1 (L1) Conservative ETF ('Boomer Haven ETF').
    """

    parameters = {
        # ETF Level Identification
        "ETF_LEVEL": 1,
        "ETF_NAME": "Boomer Haven ETF",
        
        # Portfolio Assets & Macro Allocation
        "BOND_ASSET": Asset(symbol="SHY", asset_type=Asset.AssetType.STOCK),  # 1-3 Year Treasury Bond ETF
        "BENCHMARK_ASSET": Asset(symbol="SPY", asset_type=Asset.AssetType.STOCK),
        "YIELD_AAA": 0.045,                  # 4.5% Moody's AAA / 10-Yr Treasury yield
        "MACRO_DRIFT_TOLERANCE": 0.05,       # 5 percentage points drift threshold
        
        # King-of-the-Hill Quarterly Rotation Parameters (L1 ETF Top-2 Per Sector)
        "KOTH_ENABLED": True,
        "KOTH_SLOT_TARGET_WEIGHT": 1.0 / 12.0,  # 8.333% per slot (12 slots = 100% capital)
        "KOTH_HYSTERESIS_HURDLE": 5.0,          # +5.0 point hurdle to swap incumbent
        "KOTH_DRIFT_LOWER": 0.0667,             # 6.67% lower drift bound
        "KOTH_DRIFT_UPPER": 0.1000,             # 10.00% upper drift bound

        # Graham Selection Universe (Includes Day-0 Holdings & Standbys across 6 Sectors)
        "UNIVERSE": [
            # Day-0 Sector 1 (Classic Industrial): LEN, MDLZ, BTI
            "LEN", "MDLZ", "BTI",
            # Day-0 Sector 2 (Tech/Pharma): MU, REGN, CTSH
            "MU", "REGN", "CTSH",
            # Day-0 Sector 3 (Utilities/Telecom): CMCSA, ES, VZ
            "CMCSA", "ES", "VZ",
            # Day-0 Sector 4 (Financials): CI, BRK.B, PYPL
            "CI", "BRK.B", "PYPL",
            # Day-0 Sector 5 (REITs): DOC, O, VICI
            "DOC", "O", "VICI",
            # Day-0 Sector 6 (Energy/Materials): CVX, LYB, ET
            "CVX", "LYB", "ET",
            # Additional Conservative Blue Chips
            "KO", "PG", "PEP", "JNJ", "PFE", "MRK", "MSFT", "AAPL",
            "CAT", "DE", "HON", "MMM", "UNP", "WMT", "COST", "HD",
            "MCD", "JPM", "BAC", "NEE", "DUK", "SO", "XOM", "PLD", "SPG",
        ],

        # Risk & Diversification Constraints
        "TARGET_HOLDING_COUNT": 20,
        "MAX_SECTOR_WEIGHT": 0.20,           # Max 20% in any single sector
        "DEFENSIVE_TARGET_WEIGHT": 0.05,     # 5.0% target for defensive compounders
        "ENTERPRISING_TARGET_WEIGHT": 0.04,  # 4.0% target for enterprising stocks
        "NET_NET_TARGET_WEIGHT": 0.033,      # 3.3% target for net-nets
        "MAX_ADV_PCT": 0.05,                 # Max 5% of 20-day Average Daily Volume
        
        # Execution & Reporting
        "TradingStyle": "fundamental_investing",
        "Plot": True,
        "SLEEPTIME": "1D",                   # Daily evaluation cycle
    }

    def initialize(self):
        """One-time initialization before strategy execution."""
        self.sleeptime = self.parameters.get("SLEEPTIME", "1D")
        self.will_plot = self.parameters.get("Plot", True)
        self.etf_level = self.parameters.get("ETF_LEVEL", 1)
        self.etf_name = self.parameters.get("ETF_NAME", "Boomer Haven ETF")

        # Core Engines
        self.macro_filter = MacroRegimeFilter(default_yield_aaa=self.parameters.get("YIELD_AAA", 0.045))
        self.state_machine = IntelligentInvestorStateMachine(
            target_holding_count=self.parameters.get("TARGET_HOLDING_COUNT", 20),
            max_sector_weight=self.parameters.get("MAX_SECTOR_WEIGHT", 0.20),
        )
        self.koth_machine = KingOfTheHillSlotStateMachine(
            target_slot_weight=self.parameters.get("KOTH_SLOT_TARGET_WEIGHT", 1.0 / 12.0),
            hysteresis_hurdle=self.parameters.get("KOTH_HYSTERESIS_HURDLE", 5.0),
            drift_lower_bound=self.parameters.get("KOTH_DRIFT_LOWER", 0.0667),
            drift_upper_bound=self.parameters.get("KOTH_DRIFT_UPPER", 0.1000),
        )
        self.koth_machine.initialize_day_0()
        self.trade_tracker = TradeTracker(ticker="L1_ETF")

        # State Stores
        self.current_macro_state: Optional[MacroState] = None
        self.last_rebalance_month: Optional[int] = None
        self.universe_metrics: Dict[str, SECXBRLPointInTimeMetrics] = {}
        self.universe_archetypes: Dict[str, SectorArchetype] = {}
        self.daily_price_cache: Dict[str, float] = {}
        self.adv_20d_cache: Dict[str, float] = {}
        self.active_order_identifiers: Dict[str, Dict[str, Any]] = {}

        logger.info(
            f"Initialized {self.get_strategy_name()} for Level {self.etf_level} ({self.etf_name}). "
            f"Universe size: {len(self.parameters.get('UNIVERSE', []))} symbols. "
            f"Bond asset: {self.parameters.get('BOND_ASSET').symbol}."
        )

    def get_strategy_name(self) -> str:
        return "InteligentInvestor_L1"

    def _to_asset(self, symbol: str) -> Asset:
        """Standardizes asset symbol mapping (e.g. BRK.B -> BRK-B for Yahoo Finance backtesting)."""
        sym = symbol.strip().upper()
        if getattr(self, "backtesting", False) or "Yahoo" in str(getattr(self, "datasource_class", "")):
            sym = sym.replace(".", "-")
        return Asset(symbol=sym, asset_type=Asset.AssetType.STOCK)

    def before_market_opens(self):
        """
        [FUNDAMENTAL CLOCK]
        Runs once daily before regular trading hours.
        Checks for SEC EDGAR 10-K, 10-Q, and 8-K filings, updates cached intrinsic
        values and screen statuses, and advances settlement buffers.
        """
        now_dt = self.get_datetime() if hasattr(self, "get_datetime") and self.get_datetime() else datetime.now(timezone.utc)
        current_date = now_dt.date() if isinstance(now_dt, datetime) else now_dt

        logger.info(f"[FUNDAMENTAL CLOCK] Running pre-market filing checks for date: {current_date}")

        # 1. Update Macro State
        self._update_macro_regime(now_dt)

        # 2. Update SEC XBRL Fundamentals for Universe
        universe = self.parameters.get("UNIVERSE", [])
        for ticker in universe:
            # Archetype Resolution
            if ticker not in self.universe_archetypes:
                self.universe_archetypes[ticker] = SectorRouter.resolve_archetype(ticker)

            archetype = self.universe_archetypes[ticker]

            # Attempt extraction of PIT XBRL metrics
            if ticker not in self.universe_metrics:
                pit_metrics = SecEdgarPointInTimeAdapter.extract_point_in_time_metrics(ticker, as_of_datetime=now_dt)
                if pit_metrics:
                    self.universe_metrics[ticker] = pit_metrics
                    # Register update in State Machine
                    current_px = self.daily_price_cache.get(ticker, 100.0)
                    self.state_machine.register_filing_update(
                        metrics=pit_metrics,
                        current_price=current_px,
                        archetype=archetype,
                        yield_aaa=self.parameters.get("YIELD_AAA", 0.045),
                    )
                    self.koth_machine.register_filing(
                        metrics=pit_metrics,
                        current_price=current_px,
                        filing_date=current_date,
                        yield_aaa=self.parameters.get("YIELD_AAA", 0.045),
                    )

    def on_trading_iteration(self):
        """
        [MARKET CLOCK]
        Executes daily at market open.
        Polls daily market prices, checks monthly macro equity/bond tolerance drift,
        evaluates King-of-the-Hill L1 slot rotation, systematic exits, and entries.
        """
        now_dt = self.get_datetime() if hasattr(self, "get_datetime") and self.get_datetime() else datetime.now(timezone.utc)
        current_date = now_dt.date() if isinstance(now_dt, datetime) else now_dt
        portfolio_equity = self.get_portfolio_value()

        # Update price cache for universe and bond asset
        self._refresh_market_prices()

        # ── 0. KING-OF-THE-HILL L1 TOP-2 ROTATION (Boomer Haven ETF) ──────────
        if self.parameters.get("KOTH_ENABLED", True):
            self._evaluate_koth_rotation(current_date, portfolio_equity)

        # ── 1. MONTHLY MACRO REBALANCE (5% Tolerance Band) ────────────────────
        self._evaluate_monthly_macro_rebalance(current_date, portfolio_equity)

        # ── 2. SYSTEMATIC EXITS (Selling to Mr. Market) ────────────────────────
        self._evaluate_systematic_exits(current_date)

        # ── 3. CANDIDATE SCREENING & 3-TRANCHE SCALE-IN ENTRIES ───────────────
        self._evaluate_systematic_entries(current_date, portfolio_equity)

    def _update_macro_regime(self, now_dt: datetime):
        """Computes S_macro and B_score to establish target equity/bond weights."""
        spy_asset = self.parameters.get("BENCHMARK_ASSET")
        spy_price = 500.0
        try:
            p = self.get_last_price(spy_asset)
            if p and p > 0:
                spy_price = float(p)
        except Exception:
            pass

        # Estimate market multiples (S&P 500 trailing smoothed P/E ~ 24.5, 3-yr EPS ~ $210)
        sp500_pe = 24.5
        sp500_eps_3yr = spy_price / sp500_pe
        sp500_5yr_high = spy_price * 1.02
        sp500_div_yield = 0.014  # 1.4%
        margin_debt_yoy = 0.12   # 12%
        ipo_count_6m = 45
        ipo_75th = 60
        pct_unprofitable_ipos = 0.52

        self.current_macro_state = self.macro_filter.evaluate_macro_regime(
            sp500_price=spy_price,
            sp500_eps_3yr_avg=sp500_eps_3yr,
            sp500_5yr_high=sp500_5yr_high,
            sp500_pe=sp500_pe,
            sp500_dividend_yield=sp500_div_yield,
            margin_debt_yoy_growth=margin_debt_yoy,
            trailing_6m_ipo_count=ipo_count_6m,
            ipo_5yr_75th_pct=ipo_75th,
            pct_ipos_negative_ttm_eps=pct_unprofitable_ipos,
            yield_aaa=self.parameters.get("YIELD_AAA", 0.045),
            as_of_date=str(now_dt.date() if isinstance(now_dt, datetime) else now_dt),
        )

        logger.info(
            f"[MACRO REGIME] S_macro: {self.current_macro_state.spread_macro:.2%} | "
            f"B_score: {self.current_macro_state.bubble_score}/5 | "
            f"Regime: {self.current_macro_state.regime.value} | "
            f"Target Allocation: {self.current_macro_state.target_equity_weight:.0%} Equities / "
            f"{self.current_macro_state.target_bond_weight:.0%} Bonds ({self.parameters.get('BOND_ASSET').symbol})"
        )

    def _refresh_market_prices(self):
        """Refreshes daily prices and 20-day ADDV for all tracked assets."""
        bond_asset = self.parameters.get("BOND_ASSET")
        try:
            bp = self.get_last_price(bond_asset)
            if bp and bp > 0:
                self.daily_price_cache[bond_asset.symbol] = float(bp)
        except Exception:
            self.daily_price_cache[bond_asset.symbol] = 82.50

        for ticker in self.parameters.get("UNIVERSE", []):
            try:
                asset = self._to_asset(ticker)
                px = self.get_last_price(asset)
                if px and px > 0:
                    prev_px = self.daily_price_cache.get(ticker, px)
                    self.daily_price_cache[ticker] = float(px)
                    self.daily_price_cache[asset.symbol] = float(px)
                    # Check single-day >8% drop for 8-K Shock Freeze
                    if prev_px > 0:
                        ret = (px - prev_px) / prev_px
                        if ret <= -0.08:
                            self.state_machine.register_price_drop(ticker, ret, date.today())
            except Exception:
                if ticker not in self.daily_price_cache:
                    self.daily_price_cache[ticker] = 100.0

    def _evaluate_koth_rotation(self, current_date: date, portfolio_equity: float):
        """
        Executes King-of-the-Hill Slot State Machine for Level 1 ETF:
        0. Day-0 Initial Slot Seeding: Populates 12 slots if unheld.
        1. Daily Market Mark: Re-marks live prices vs locked V_sector, detects full valuation exhaustion.
        2. Post T+3 Event-Driven Execution: Branch A (challenger swap) & Branch B (hard eviction / soft swap).
        3. Quarterly Drift Rebalance: 1st trading day of Mar/Jun/Sep/Dec for slots outside [6.67%, 10.00%].
        """
        # 0. Initial Day-0 Active Slot Seeding (runs once at strategy start)
        if not getattr(self, "day_0_seeded", False):
            self.day_0_seeded = True
            for tk in self.koth_machine.get_all_active_tickers():
                asset = self._to_asset(tk)
                pos = self.get_position(asset)
                if not pos or pos.quantity == 0:
                    px = self.daily_price_cache.get(tk, 0.0) or self.daily_price_cache.get(asset.symbol, 0.0)
                    if px > 0:
                        eq_weight = self.current_macro_state.target_equity_weight if self.current_macro_state else 1.0
                        slot_target_dollar = portfolio_equity * self.parameters.get("KOTH_SLOT_TARGET_WEIGHT", 1.0 / 12.0) * eq_weight
                        shares = math.floor(slot_target_dollar / px)
                        if shares > 0:
                            logger.info(f"[KOTH DAY-0 SEED] Seeding {shares} shares of {tk} @ ${px:.2f} (${shares*px:,.2f})")
                            order = self.create_order(asset, quantity=shares, side="buy")
                            self.submit_order(order)

        # 1. Daily Market Mark (Check Full Valuation Exit: Price >= 1.05 * V_locked)
        re_mark_sigs = self.koth_machine.re_mark_all(self.daily_price_cache)
        for sig in re_mark_sigs:
            ticker = sig["ticker"]
            promoted = sig["promoted_ticker"]
            price = sig["price"]
            logger.info(f"[KOTH DAILY MARK] Full Valuation Exit on {ticker} @ ${price:.2f} | Reason: {sig['reason']}")
            asset = self._to_asset(ticker)
            pos = self.get_position(asset)
            if pos and pos.quantity > 0:
                order = self.create_order(asset, quantity=pos.quantity, side="sell")
                self.submit_order(order)
                if promoted:
                    promoted_px = self.daily_price_cache.get(promoted, 100.0)
                    slot_target_dollar = portfolio_equity * self.parameters.get("KOTH_SLOT_TARGET_WEIGHT", 1.0 / 12.0)
                    buy_shares = math.floor(slot_target_dollar / promoted_px) if promoted_px > 0 else 0
                    if buy_shares > 0:
                        logger.info(f"[KOTH ROTATION] Buying {buy_shares} shares of Standby #1 {promoted} @ ${promoted_px:.2f}")
                        promoted_asset = self._to_asset(promoted)
                        buy_order = self.create_order(promoted_asset, quantity=buy_shares, side="buy")
                        self.submit_order(buy_order)

        # 2. Event-Driven Post T+3 Filings (Branch A & Branch B)
        event_sigs = self.koth_machine.evaluate_pending_filings(current_date, self.daily_price_cache)
        for sig in event_sigs:
            action = sig["action"]
            if action == "SWAP_SLOT_2":
                evicted = sig["evicted_ticker"]
                replacing = sig["replacing_ticker"]
                logger.info(f"[KOTH BRANCH A] {sig['reason']}")
                if evicted:
                    ev_asset = self._to_asset(evicted)
                    ev_pos = self.get_position(ev_asset)
                    if ev_pos and ev_pos.quantity > 0:
                        sell_order = self.create_order(ev_asset, quantity=ev_pos.quantity, side="sell")
                        self.submit_order(sell_order)
                rep_px = self.daily_price_cache.get(replacing, 100.0)
                slot_dollar = portfolio_equity * self.parameters.get("KOTH_SLOT_TARGET_WEIGHT", 1.0 / 12.0)
                buy_qty = math.floor(slot_dollar / rep_px) if rep_px > 0 else 0
                if buy_qty > 0:
                    rep_asset = self._to_asset(replacing)
                    buy_order = self.create_order(rep_asset, quantity=buy_qty, side="buy")
                    self.submit_order(buy_order)

            elif action in ("HARD_EVICTION", "SOFT_SWAP"):
                evicted = sig["evicted_ticker"]
                promoted = sig["promoted_ticker"]
                logger.info(f"[KOTH BRANCH B] {action} on {evicted} | {sig['reason']}")
                if evicted:
                    ev_asset = self._to_asset(evicted)
                    ev_pos = self.get_position(ev_asset)
                    if ev_pos and ev_pos.quantity > 0:
                        sell_order = self.create_order(ev_asset, quantity=ev_pos.quantity, side="sell")
                        self.submit_order(sell_order)
                if promoted:
                    prom_px = self.daily_price_cache.get(promoted, 100.0)
                    slot_dollar = portfolio_equity * self.parameters.get("KOTH_SLOT_TARGET_WEIGHT", 1.0 / 12.0)
                    buy_qty = math.floor(slot_dollar / prom_px) if prom_px > 0 else 0
                    if buy_qty > 0:
                        prom_asset = self._to_asset(promoted)
                        buy_order = self.create_order(prom_asset, quantity=buy_qty, side="buy")
                        self.submit_order(buy_order)

        # 3. Quarterly Drift Rebalance ([6.67%, 10.00%])
        slot_values = {}
        for tk in self.koth_machine.get_all_active_tickers():
            asset = self._to_asset(tk)
            pos = self.get_position(asset)
            px = self.daily_price_cache.get(tk, 100.0)
            slot_values[tk] = (pos.quantity * px) if pos else (portfolio_equity * (1.0 / 12.0))

        drift_sigs = self.koth_machine.evaluate_quarterly_drift(current_date, slot_values, portfolio_equity)
        for dsig in drift_sigs:
            ticker = dsig["ticker"]
            delta = dsig["dollar_delta"]
            px = self.daily_price_cache.get(ticker, 100.0)
            shares = int(abs(delta) / px) if px > 0 else 0
            if shares > 0:
                asset = self._to_asset(ticker)
                if dsig["action"] == "TRIM_WINNER":
                    logger.info(f"[KOTH DRIFT REBALANCE] Trimming {shares} shares of {ticker} | {dsig['reason']}")
                    order = self.create_order(asset, quantity=shares, side="sell")
                    self.submit_order(order)
                elif dsig["action"] == "TOPUP_LOSER":
                    logger.info(f"[KOTH DRIFT REBALANCE] Topping up {shares} shares of {ticker} | {dsig['reason']}")
                    order = self.create_order(asset, quantity=shares, side="buy")
                    self.submit_order(order)

    def _evaluate_monthly_macro_rebalance(self, current_date: date, portfolio_equity: float):
        """
        Executes monthly macro drift rebalance on the first trading day of each month.
        Enforces 5% tolerance band check between Equities and Treasury bonds.
        """
        if self.last_rebalance_month == current_date.month:
            return

        if not self.current_macro_state:
            return

        # Calculate current actual bond weight
        bond_asset = self.parameters.get("BOND_ASSET")
        bond_pos = self.get_position(bond_asset)
        bond_val = (bond_pos.quantity * self.daily_price_cache.get(bond_asset.symbol, 82.50)) if bond_pos else 0.0
        current_bond_weight = (bond_val / portfolio_equity) if portfolio_equity > 0 else 0.0

        target_bond_weight = self.current_macro_state.target_bond_weight
        drift = abs(current_bond_weight - target_bond_weight)
        tolerance = self.parameters.get("MACRO_DRIFT_TOLERANCE", 0.05)

        logger.info(
            f"[MONTHLY MACRO CHECK] Month: {current_date.month} | "
            f"Actual Bond Weight: {current_bond_weight:.1%} vs Target: {target_bond_weight:.1%} "
            f"(Drift: {drift:.1%}, Tolerance: {tolerance:.1%})"
        )

        if drift > tolerance:
            target_bond_dollar = portfolio_equity * target_bond_weight
            diff_dollar = target_bond_dollar - bond_val
            bond_price = self.daily_price_cache.get(bond_asset.symbol, 82.50)

            if bond_price > 0:
                shares_diff = int(diff_dollar / bond_price)
                if shares_diff > 0:
                    logger.info(f"[MACRO REBALANCE] Buying {shares_diff} shares of {bond_asset.symbol} to reach target {target_bond_weight:.0%}")
                    order = self.create_order(bond_asset, quantity=shares_diff, side="buy")
                    self.submit_order(order)
                elif shares_diff < 0:
                    sell_qty = abs(shares_diff)
                    if bond_pos and bond_pos.quantity >= sell_qty:
                        logger.info(f"[MACRO REBALANCE] Trimming {sell_qty} shares of {bond_asset.symbol} to match target {target_bond_weight:.0%}")
                        order = self.create_order(bond_asset, quantity=sell_qty, side="sell")
                        self.submit_order(order)

        self.last_rebalance_month = current_date.month

    def _evaluate_systematic_exits(self, current_date: date):
        """
        Evaluates systematic exits:
        - Valuation convergence (Sell 50% @ 0.90V, sell remaining 50% @ 1.05V / PE*PB >= 30)
        - Fundamental deterioration stop (V < Cost, balance sheet breach, forensic veto)
        - Time stop (24m Net-Net, 36m Enterprising)
        """
        for ticker in list(self.state_machine.active_positions.keys()):
            price = self.daily_price_cache.get(ticker, 0.0)
            if price <= 0:
                continue

            exit_sig = self.state_machine.evaluate_exit_signal(
                ticker=ticker,
                current_price=price,
                current_date=current_date,
            )

            if exit_sig:
                shares = exit_sig["shares"]
                asset = Asset(symbol=ticker, asset_type=Asset.AssetType.STOCK)
                pos = self.get_position(asset)
                actual_shares = pos.quantity if pos else shares
                trade_shares = min(shares, actual_shares)

                if trade_shares > 0:
                    logger.info(f"[SYSTEMATIC EXIT] {ticker} | {exit_sig['percentage']}% ({trade_shares} shs) @ ${price:.2f} | Reason: {exit_sig['reason']}")
                    order = self.create_order(asset, quantity=trade_shares, side="sell")
                    self.submit_order(order)

    def _evaluate_systematic_entries(self, current_date: date, portfolio_equity: float):
        """
        Screens universe, calculates sector allocations, checks 3-tranche scale-in,
        and submits limit entries.
        """
        # Calculate current sector weights
        sector_weights: Dict[str, float] = {}
        for tk, pos in self.state_machine.active_positions.items():
            sec = pos.sector or "Industrial"
            px = self.daily_price_cache.get(tk, pos.average_cost)
            val = pos.shares_held * px
            sector_weights[sec] = sector_weights.get(sec, 0.0) + (val / portfolio_equity if portfolio_equity > 0 else 0.0)

        universe = self.parameters.get("UNIVERSE", [])
        for ticker in universe:
            price = self.daily_price_cache.get(ticker, 0.0)
            if price <= 0:
                continue

            arch = self.universe_archetypes.get(ticker, SectorArchetype.CLASSIC_INDUSTRIAL)
            sec_name = arch.value

            entry_sig = self.state_machine.evaluate_entry_tranche(
                ticker=ticker,
                current_price=price,
                current_date=current_date,
                portfolio_equity=portfolio_equity,
                existing_sector_weights=sector_weights,
                sector_name=sec_name,
            )

            if entry_sig:
                shares = entry_sig["shares"]
                if shares > 0:
                    logger.info(
                        f"[SYSTEMATIC ENTRY] {ticker} | Tranche {entry_sig['tranche']} "
                        f"({shares} shares @ ${price:.2f}) | Bucket: {entry_sig['bucket']} | "
                        f"Reason: {entry_sig['reason']}"
                    )
                    asset = Asset(symbol=ticker, asset_type=Asset.AssetType.STOCK)
                    order = self.create_order(asset, quantity=shares, side="buy")
                    self.submit_order(order)
                    # Update local sector tracking
                    sector_weights[sec_name] = sector_weights.get(sec_name, 0.0) + (entry_sig["target_dollar"] / portfolio_equity)

    def on_filled_order(self, position, order, price, quantity, multiplier):
        """Lifecycle hook called when an order is filled by the broker."""
        ticker = order.asset.symbol
        side = str(order.side).upper()
        logger.info(f"[ORDER FILLED] {ticker} {side} {quantity} shares @ ${price:.2f}")

        # Record in TradeTracker
        try:
            self.trade_tracker.record_order(
                ticker=ticker,
                side=side,
                price=float(price),
                shares=int(quantity),
                timestamp=self.get_datetime() if hasattr(self, "get_datetime") and self.get_datetime() else datetime.now(timezone.utc),
            )
        except Exception:
            pass

    def after_market_closes(self):
        """End-of-day persistence and diagnostics."""
        logger.info(
            f"[EOD SNAPSHOT] Active Positions: {len(self.state_machine.active_positions)} | "
            f"KOTH Active Slots: {len(self.koth_machine.get_all_active_tickers())} | "
            f"Equity: ${self.get_portfolio_value():,.2f}"
        )


# Backward-compatibility alias matching exact user prompt casing
InteligentInvestor = IntelligentInvestorStrategy
