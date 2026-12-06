"""
Intelligent Investor SEC Engine (strategies/intelligent_investor_engine.py)
=============================================================================
Translates Benjamin Graham's 'The Intelligent Investor' (Chapters 11, 14, and 15)
into a systematic, Point-in-Time (PIT), SEC-filing-driven quantitative engine.

Strictly designed for the Level 1 (L1) Conservative ETF ('Boomer Haven ETF').

Core Modules:
1. Point-in-Time Data & SEC XBRL Mapping (acceptanceDateTime enforcement)
2. Module 1: Macro Regime & Capital Allocation Filter (S_macro, B_score, 25/50/75 target weights)
3. Module 2: The Three Stock-Selection Engines:
   - Sub-Strategy A: Defensive Investor Screen (Chapter 14)
   - Sub-Strategy B: Enterprising Investor Screen (Chapter 15)
   - Sub-Strategy C: Deep Value Net-Net (NCAV / NNWC) Screen (Chapter 15)
4. Module 3: Bond-Adjusted Intrinsic Value (1974 revision) & Penn Central Forensic Accounting Vetoes
5. Sector-Specific Routing Architecture (6 Quantitative Evaluation Archetypes)
6. Two-Clock State Machine:
   - Fundamental Clock (Event-driven on SEC filings, 3-day post-filing settlement, 8-K shock freeze)
   - Market Clock (Daily price polling, 3-tranche scale-in 40/30/30, Form 4 insider acceleration override)
   - Systematic Exits: Valuation convergence (50% @ 0.90V, 50% @ 1.05V / PE*PB >= 30),
     Fundamental deterioration stop, Time-stops (24m Net-Net, 36m Enterprising), Relative MoS swap
   - Portfolio Sizing & Liquidity Guardrails (Max 20% sector, <= 5% 20d ADDV)
   - Monthly Macro Rebalance with 5% tolerance band into short/intermediate Treasuries.
"""

from __future__ import annotations

import os
import sys
import math
import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, date, timedelta, timezone
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple, Set

import numpy as np
import pandas as pd

logger = logging.getLogger("IntelligentInvestorEngine")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] [GrahamEngine] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Enums & Data Structures
# ─────────────────────────────────────────────────────────────────────────────

class SectorArchetype(Enum):
    """The 6 Quantitative Evaluation Archetypes codified for US-GAAP SEC filings."""
    CLASSIC_INDUSTRIAL = "classic_industrial"  # SIC 2000-3999, 5000-5999
    TECH_RD = "tech_rd"                        # SIC 3570-3679, 7370-7379, 2830-2836
    REGULATED_UTILITIES = "regulated_utilities"# SIC 4800-4999
    FINANCIALS = "financials"                  # SIC 6000-6411 (Banks, Insurance)
    REITS = "reits"                            # SIC 6798
    CYCLICAL_ENERGY = "cyclical_energy"        # SIC 1000-1499, 2911


class SubStrategyBucket(Enum):
    DEFENSIVE = "defensive"        # Chapter 14: High-grade compounders
    ENTERPRISING = "enterprising"  # Chapter 15: Unpopular secondary/mid-caps
    NET_NET = "net_net"            # Chapter 15: Liquidation working capital bargains


class MacroRegime(Enum):
    MAXIMUM_DEFENSIVE = "defensive_25_75"       # 25% Equities / 75% Bonds
    NEUTRAL = "neutral_50_50"                   # 50% Equities / 50% Bonds
    MAXIMUM_ENTERPRISING = "enterprising_75_25" # 75% Equities / 25% Bonds


@dataclass
class MacroState:
    """Macro Margin of Safety & Bubble Warning State."""
    sp500_price: float = 5000.0
    sp500_pe: float = 24.0
    sp500_eps_3yr_avg: float = 200.0
    market_earnings_yield: float = 0.04
    yield_aaa: float = 0.045                    # Moody's AAA or 10-Yr Treasury yield
    spread_macro: float = -0.005                # S_macro = E/P_mkt - Y_AAA
    bubble_score: int = 2                       # 0 to 5
    bubble_details: List[str] = field(default_factory=list)
    regime: MacroRegime = MacroRegime.NEUTRAL
    target_equity_weight: float = 0.50
    target_bond_weight: float = 0.50
    as_of_date: str = ""


@dataclass
class SECXBRLPointInTimeMetrics:
    """
    US-GAAP XBRL fundamentals with strict Point-in-Time (PIT) acceptance timestamp.
    """
    ticker: str
    cik: str
    acceptance_datetime: datetime
    filing_form: str                            # '10-K' or '10-Q'
    period_end_date: str
    accession_number: str

    # Primary Industrial Statements
    revenue_ttm: float = 0.0
    current_assets: float = 0.0
    current_liabilities: float = 0.0
    long_term_debt: float = 0.0
    total_liabilities: float = 0.0
    preferred_stock: float = 0.0
    stockholders_equity: float = 0.0
    goodwill: float = 0.0
    intangibles_excluding_goodwill: float = 0.0
    diluted_shares: float = 1.0
    diluted_eps: float = 0.0
    operating_cash_flow_ttm: float = 0.0
    capex_ttm: float = 0.0
    cash_dividends_paid: float = 0.0
    ebit_ttm: float = 0.0
    interest_expense_ttm: float = 0.0
    pretax_income_ttm: float = 0.0
    cash_taxes_paid_ttm: float = 0.0
    cash_and_equivalents: float = 0.0
    marketable_securities: float = 0.0
    accounts_receivable: float = 0.0
    inventory: float = 0.0
    operating_lease_liability: float = 0.0

    # Multi-Year Histories (Trailing 10 Fiscal Years when available)
    annual_eps_history: List[float] = field(default_factory=list)
    annual_dividend_history: List[float] = field(default_factory=list)
    annual_cfo_history: List[float] = field(default_factory=list)
    annual_net_income_history: List[float] = field(default_factory=list)
    annual_diluted_shares_history: List[float] = field(default_factory=list)
    annual_revenue_history: List[float] = field(default_factory=list)
    annual_inventory_history: List[float] = field(default_factory=list)

    # Sector-Specific Line Items
    annual_rd_history: List[float] = field(default_factory=list)       # Tech (5-yr)
    share_based_compensation_ttm: float = 0.0                          # Tech
    total_assets: float = 0.0                                          # Utilities / Banks
    depreciation_and_amortization_ttm: float = 0.0                     # REITs / Energy
    accumulated_depreciation: float = 0.0                              # REITs
    property_sales_gains_ttm: float = 0.0                              # REITs
    maintenance_capex_ttm: float = 0.0                                 # REITs / Utilities
    straight_line_rent_ttm: float = 0.0                                # REITs
    ebitda_ttm: float = 0.0                                            # REITs / Energy
    tangible_common_equity: float = 0.0                                # Banks
    loan_loss_provisions_ttm: float = 0.0                              # Banks
    pre_provision_net_revenue_ttm: float = 0.0                         # Banks
    asset_retirement_obligations: float = 0.0                          # Energy / Mining
    ipo_date: Optional[str] = None                                     # Form S-1 check


@dataclass
class AdjustedGrahamValuation:
    """Sector-Adjusted Graham Valuation, Anchors, and Multipliers."""
    ticker: str
    archetype: SectorArchetype
    as_of_datetime: datetime

    # Core Adjusted Metrics
    adjusted_eps_recent: float = 0.0           # 3-year smoothed EPS (or sector equivalent)
    adjusted_eps_base: float = 0.0             # Base EPS 7-10 years ago
    adjusted_tbv: float = 0.0                  # Adjusted Net Tangible Book Value
    adjusted_tbvps: float = 0.0                # Adjusted Tangible Book Value per Share
    ncav: float = 0.0                          # Pure Net Current Asset Value: CA - TL - PS
    ncav_per_share: float = 0.0
    nnwc: float = 0.0                          # Conservative Net-Net Working Capital
    nnwc_per_share: float = 0.0

    # Graham Anchors
    cagr_growth_g: float = 0.0                 # Hard-capped at 7.0%
    intrinsic_value_v: float = 0.0             # Graham 1974 formula
    graham_number_gn: float = 0.0              # sqrt(22.5 * EPS_recent * TBVPS)
    
    # Entry Trigger Zones
    defensive_buy_zone: float = 0.0            # min(GN, 0.70 * V)
    enterprising_buy_zone: float = 0.0         # 0.65 * V (and price <= 1.2 * TBVPS)
    net_net_buy_zone: float = 0.0              # 0.67 * NCAV / Shares

    # Diagnostic Notes
    valuation_notes: List[str] = field(default_factory=list)


@dataclass
class PennCentralVetoResult:
    """Forensic Accounting Red-Flag Checks."""
    passed: bool
    vetoes_triggered: List[str] = field(default_factory=list)
    cfo_to_net_income_ratio_3yr: float = 1.0
    interest_coverage: float = 10.0
    phantom_profit_detected: bool = False
    annualized_dilution_rate_3yr: float = 0.0


@dataclass
class GrahamScreenResult:
    """Outputs for the 3 Graham Stock Selection Screens."""
    ticker: str
    archetype: SectorArchetype
    passed_defensive: bool = False
    passed_enterprising: bool = False
    passed_net_net: bool = False
    defensive_failures: List[str] = field(default_factory=list)
    enterprising_failures: List[str] = field(default_factory=list)
    net_net_failures: List[str] = field(default_factory=list)
    penn_central_veto: PennCentralVetoResult = field(default_factory=lambda: PennCentralVetoResult(True))
    valuation: Optional[AdjustedGrahamValuation] = None


@dataclass
class PositionTranche:
    """Tracks scale-in tranches and holding metadata."""
    ticker: str
    bucket: SubStrategyBucket
    target_weight: float = 0.05
    tranche_level: int = 0                     # 0=None, 1=40%, 2=70%, 3=100%
    shares_held: int = 0
    average_cost: float = 0.0
    total_cost_basis: float = 0.0
    entry_datetime: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_filing_acceptance: Optional[datetime] = None
    insider_override_active: bool = False
    take_profit_half_hit: bool = False
    sector: str = ""
    last_v_sector: float = 0.0
    last_ncav_per_share: float = 0.0


@dataclass
class KingOfTheHillScore:
    """
    Quantitative Score for King-of-the-Hill Top-2 Quarterly Rotation:
    Stage 1: Hard Graham & Forensic Gate (PASS / VETO)
    Stage 2: Seasonality-Adjusted Self-Improvement Score S_self (YoY & TTM, delta OPM, delta ROIC, delta V)
    Stage 3: Cross-Sectional Percentile Rank C_i,t = 0.40*P(MoS) + 0.35*P(S_self) + 0.25*P(Q)
    """
    ticker: str
    sector: SectorArchetype
    acceptance_datetime: datetime
    price: float
    v_sector: float
    margin_of_safety: float                         # MoS = (V - P) / V
    
    # Stage 1: Hard Eligibility Gate
    gate_passed: bool = True
    gate_failures: List[str] = field(default_factory=list)
    penn_central_passed: bool = True
    solvency_passed: bool = True
    minimum_mos_passed: bool = True                # MoS >= 20.0% for new entry
    
    # Stage 2: Seasonality-Adjusted Self-Improvement
    g_yoy: float = 0.0                             # (E_q - E_q-4) / |E_q-4|
    g_ttm: float = 0.0                             # (E_ttm,t - E_ttm,t-1) / |E_ttm,t-1|
    delta_opm: float = 0.0                         # OPM_ttm,t - OPM_ttm,t-4
    delta_roic: float = 0.0                        # ROIC_ttm,t - ROIC_ttm,t-4
    delta_v: float = 0.0                           # (V_t - V_t-1) / V_t-1
    is_self_improving: bool = False                # g_yoy > 0 and g_ttm > 0 and delta_v > 0
    s_self_raw: float = 0.0                        # Raw Self-Improvement metric
    
    # Quality / Balance Sheet Safety
    roic_ttm: float = 0.0
    cash_conversion_ratio: float = 1.0             # CFO / Net Income
    shareholder_yield: float = 0.0                 # Dividend Yield + Net Buyback Yield
    q_raw: float = 0.0                             # Raw Quality metric
    
    # Stage 3: Cross-Sectional Percentile Ranks within Sector k [0, 100]
    p_mos: float = 50.0
    p_self: float = 50.0
    p_q: float = 50.0
    composite_score: float = 0.0                   # C_i,t = 0.40 * p_mos + 0.35 * p_self + 0.25 * p_q


@dataclass
class SectorSlotState:
    """
    Tracks Top-2 incumbents and standby queue for a single Sector Archetype.
    Target slot weight is 8.333% (1/12) for closed-loop 100% fund allocation.
    """
    sector: SectorArchetype
    slot_1: Optional[str] = None                   # Stronger incumbent
    slot_2: Optional[str] = None                   # Weaker incumbent
    slot_1_score: Optional[KingOfTheHillScore] = None
    slot_2_score: Optional[KingOfTheHillScore] = None
    slot_1_entry_price: float = 0.0
    slot_2_entry_price: float = 0.0
    slot_1_shares: int = 0
    slot_2_shares: int = 0
    slot_1_v_locked: float = 0.0                   # Fair value locked at acceptanceDateTime
    slot_2_v_locked: float = 0.0
    standby_queue: List[str] = field(default_factory=list) # Index 0 is Standby #1 (s*)
    standby_scores: Dict[str, KingOfTheHillScore] = field(default_factory=dict)
    target_slot_weight: float = 1.0 / 12.0         # 8.333% (12 slots = 100%)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Sector Archetype Classifier
# ─────────────────────────────────────────────────────────────────────────────

class SectorRouter:
    """
    Routes tickers into the 6 Graham Evaluation Archetypes based on SIC code,
    GICS sector, or known classification.
    """

    SIC_RANGES = {
        SectorArchetype.CLASSIC_INDUSTRIAL: [(2000, 3999), (5000, 5999)],
        SectorArchetype.TECH_RD: [(3570, 3679), (7370, 7379), (2830, 2836)],
        SectorArchetype.REGULATED_UTILITIES: [(4800, 4999)],
        SectorArchetype.FINANCIALS: [(6000, 6411)],
        SectorArchetype.REITS: [(6798, 6798)],
        SectorArchetype.CYCLICAL_ENERGY: [(1000, 1499), (2911, 2911)],
    }

    KNOWN_TICKER_MAP = {
        # Tech & Software
        "MSFT": SectorArchetype.TECH_RD,
        "AAPL": SectorArchetype.TECH_RD,
        "GOOGL": SectorArchetype.TECH_RD,
        "GOOG": SectorArchetype.TECH_RD,
        "NVDA": SectorArchetype.TECH_RD,
        "ORCL": SectorArchetype.TECH_RD,
        "ADBE": SectorArchetype.TECH_RD,
        "CRM": SectorArchetype.TECH_RD,
        "INTC": SectorArchetype.TECH_RD,
        "AMD": SectorArchetype.TECH_RD,
        "QCOM": SectorArchetype.TECH_RD,
        "PFE": SectorArchetype.TECH_RD,
        "JNJ": SectorArchetype.TECH_RD,
        "LLY": SectorArchetype.TECH_RD,
        "MRK": SectorArchetype.TECH_RD,
        "MU": SectorArchetype.TECH_RD,
        "REGN": SectorArchetype.TECH_RD,
        "CTSH": SectorArchetype.TECH_RD,
        
        # Financials / Banks / Insurance
        "JPM": SectorArchetype.FINANCIALS,
        "BAC": SectorArchetype.FINANCIALS,
        "WFC": SectorArchetype.FINANCIALS,
        "C": SectorArchetype.FINANCIALS,
        "GS": SectorArchetype.FINANCIALS,
        "MS": SectorArchetype.FINANCIALS,
        "BRK.B": SectorArchetype.FINANCIALS,
        "BRK.A": SectorArchetype.FINANCIALS,
        "PGR": SectorArchetype.FINANCIALS,
        "TRV": SectorArchetype.FINANCIALS,
        "CI": SectorArchetype.FINANCIALS,
        "PYPL": SectorArchetype.FINANCIALS,

        # Regulated Utilities & Telecom Infrastructure
        "NEE": SectorArchetype.REGULATED_UTILITIES,
        "DUK": SectorArchetype.REGULATED_UTILITIES,
        "SO": SectorArchetype.REGULATED_UTILITIES,
        "AEP": SectorArchetype.REGULATED_UTILITIES,
        "D": SectorArchetype.REGULATED_UTILITIES,
        "T": SectorArchetype.REGULATED_UTILITIES,
        "VZ": SectorArchetype.REGULATED_UTILITIES,
        "CMCSA": SectorArchetype.REGULATED_UTILITIES,
        "ES": SectorArchetype.REGULATED_UTILITIES,

        # REITs
        "PLD": SectorArchetype.REITS,
        "AMT": SectorArchetype.REITS,
        "EQIX": SectorArchetype.REITS,
        "PSA": SectorArchetype.REITS,
        "O": SectorArchetype.REITS,
        "SPG": SectorArchetype.REITS,
        "WELL": SectorArchetype.REITS,
        "DOC": SectorArchetype.REITS,
        "VICI": SectorArchetype.REITS,

        # Energy & Mining
        "XOM": SectorArchetype.CYCLICAL_ENERGY,
        "CVX": SectorArchetype.CYCLICAL_ENERGY,
        "COP": SectorArchetype.CYCLICAL_ENERGY,
        "SLB": SectorArchetype.CYCLICAL_ENERGY,
        "EOG": SectorArchetype.CYCLICAL_ENERGY,
        "FCX": SectorArchetype.CYCLICAL_ENERGY,
        "NEM": SectorArchetype.CYCLICAL_ENERGY,
        "LYB": SectorArchetype.CYCLICAL_ENERGY,
        "ET": SectorArchetype.CYCLICAL_ENERGY,

        # Classic Industrials / Consumer
        "PG": SectorArchetype.CLASSIC_INDUSTRIAL,
        "KO": SectorArchetype.CLASSIC_INDUSTRIAL,
        "PEP": SectorArchetype.CLASSIC_INDUSTRIAL,
        "CAT": SectorArchetype.CLASSIC_INDUSTRIAL,
        "DE": SectorArchetype.CLASSIC_INDUSTRIAL,
        "HON": SectorArchetype.CLASSIC_INDUSTRIAL,
        "MMM": SectorArchetype.CLASSIC_INDUSTRIAL,
        "UNP": SectorArchetype.CLASSIC_INDUSTRIAL,
        "WMT": SectorArchetype.CLASSIC_INDUSTRIAL,
        "COST": SectorArchetype.CLASSIC_INDUSTRIAL,
        "HD": SectorArchetype.CLASSIC_INDUSTRIAL,
        "MCD": SectorArchetype.CLASSIC_INDUSTRIAL,
        "LEN": SectorArchetype.CLASSIC_INDUSTRIAL,
        "MDLZ": SectorArchetype.CLASSIC_INDUSTRIAL,
        "BTI": SectorArchetype.CLASSIC_INDUSTRIAL,
    }

    @classmethod
    def resolve_archetype(
        cls,
        ticker: str,
        sic_code: Optional[int] = None,
        sector_str: Optional[str] = None,
        industry_str: Optional[str] = None
    ) -> SectorArchetype:
        """Determines sector archetype using hierarchical resolution."""
        ticker_up = ticker.strip().upper()
        if ticker_up in cls.KNOWN_TICKER_MAP:
            return cls.KNOWN_TICKER_MAP[ticker_up]

        # Check SIC Code range
        if sic_code is not None:
            for arch, ranges in cls.SIC_RANGES.items():
                for start, end in ranges:
                    if start <= sic_code <= end:
                        return arch

        # Fallback keyword match on Sector / Industry strings
        s_txt = (sector_str or "").lower()
        i_txt = (industry_str or "").lower()

        if "reit" in i_txt or "real estate" in s_txt:
            return SectorArchetype.REITS
        if "bank" in i_txt or "financial" in s_txt or "insurance" in i_txt:
            return SectorArchetype.FINANCIALS
        if "utility" in s_txt or "utilities" in s_txt or "electric" in i_txt:
            return SectorArchetype.REGULATED_UTILITIES
        if "energy" in s_txt or "oil" in i_txt or "mining" in i_txt:
            return SectorArchetype.CYCLICAL_ENERGY
        if "tech" in s_txt or "software" in i_txt or "semiconductor" in i_txt or "pharma" in i_txt or "biotech" in i_txt:
            return SectorArchetype.TECH_RD

        return SectorArchetype.CLASSIC_INDUSTRIAL


# ─────────────────────────────────────────────────────────────────────────────
# 3. Module 1: Macro Regime & Capital Allocation Filter
# ─────────────────────────────────────────────────────────────────────────────

class MacroRegimeFilter:
    """
    Computes the Macro Margin of Safety spread (S_macro) and 5 Bubble Warning Signals.
    Enforces Benjamin Graham's capital allocation bounds: 25% to 75% Equities,
    with the remainder dynamically held in short/intermediate Treasury bonds (e.g., SHY/BIL).
    """

    def __init__(self, default_yield_aaa: float = 0.045):
        self.default_yield_aaa = default_yield_aaa

    def evaluate_macro_regime(
        self,
        sp500_price: float,
        sp500_eps_3yr_avg: float,
        sp500_5yr_high: float,
        sp500_pe: float,
        sp500_dividend_yield: float,
        margin_debt_yoy_growth: float,
        trailing_6m_ipo_count: int,
        ipo_5yr_75th_pct: int,
        pct_ipos_negative_ttm_eps: float,
        yield_aaa: Optional[float] = None,
        as_of_date: Optional[str] = None
    ) -> MacroState:
        """
        Executes Module 1 Macro Margin of Safety & Bubble Warning checks.
        """
        y_aaa = yield_aaa if yield_aaa is not None else self.default_yield_aaa
        
        # 1. Macro Margin of Safety Spread: S_macro = (EPS_3yr,mkt / Price_mkt) - Y_AAA
        earnings_yield = sp500_eps_3yr_avg / sp500_price if sp500_price > 0 else 0.04
        spread_macro = earnings_yield - y_aaa

        # 2. Bubble Warning Score: B_score in [0, 5]
        bubble_score = 0
        bubble_details = []

        # Condition 1: Historic Price Highs (Within 5% of 5-yr high AND >90th historical valuation)
        within_5pct_high = (sp500_5yr_high > 0) and ((sp500_price / sp500_5yr_high) >= 0.95)
        high_valuation = sp500_pe >= 24.0
        if within_5pct_high and high_valuation:
            bubble_score += 1
            bubble_details.append("Historic Price High within 5% with >90th percentile valuation")

        # Condition 2: Extreme Multiples (Market P/E > 25.0x)
        if sp500_pe > 25.0:
            bubble_score += 1
            bubble_details.append(f"Extreme Multiples: Market P/E {sp500_pe:.1f}x > 25.0x")

        # Condition 3: Compressed Dividend Yield (Yield < 2.0%)
        if sp500_dividend_yield < 0.020:
            bubble_score += 1
            bubble_details.append(f"Compressed Dividend Yield: {sp500_dividend_yield:.2%} < 2.00%")

        # Condition 4: Margin Debt Expansion (FINRA Margin Debt YoY > +25%)
        if margin_debt_yoy_growth > 0.25:
            bubble_score += 1
            bubble_details.append(f"Margin Debt Surge: YoY growth {margin_debt_yoy_growth:.1%} > +25%")

        # Condition 5: Low-Quality IPO Wave (>75th count AND >60% unprofitable)
        ipo_wave = (trailing_6m_ipo_count > ipo_5yr_75th_pct) and (pct_ipos_negative_ttm_eps > 0.60)
        if ipo_wave:
            bubble_score += 1
            bubble_details.append("Low-Quality IPO Wave: Volume elevated and >60% unprofitable")

        # 3. Dynamic Equity / Bond Target Allocation
        # Maximum Defensive (25% Equities / 75% Bonds): S_macro <= 0% OR B_score >= 4
        # Neutral (50% Equities / 50% Bonds): 0% < S_macro < 3.0% AND B_score in [2, 3]
        # Maximum Enterprising (75% Equities / 25% Bonds): S_macro >= 3.0% AND B_score <= 1
        if spread_macro <= 0.0 or bubble_score >= 4:
            regime = MacroRegime.MAXIMUM_DEFENSIVE
            target_eq = 0.25
        elif spread_macro >= 0.030 and bubble_score <= 1:
            regime = MacroRegime.MAXIMUM_ENTERPRISING
            target_eq = 0.75
        else:
            regime = MacroRegime.NEUTRAL
            target_eq = 0.50

        target_bond = round(1.0 - target_eq, 4)

        return MacroState(
            sp500_price=sp500_price,
            sp500_pe=sp500_pe,
            sp500_eps_3yr_avg=sp500_eps_3yr_avg,
            market_earnings_yield=earnings_yield,
            yield_aaa=y_aaa,
            spread_macro=spread_macro,
            bubble_score=bubble_score,
            bubble_details=bubble_details,
            regime=regime,
            target_equity_weight=target_eq,
            target_bond_weight=target_bond,
            as_of_date=as_of_date or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        )


# ─────────────────────────────────────────────────────────────────────────────
# 4. Module 3: Penn Central Forensic Accounting Veto
# ─────────────────────────────────────────────────────────────────────────────

class PennCentralAuditor:
    """
    Forensic accounting auditor that checks SEC EDGAR disclosures for earnings
    manipulation, phantom profits, uncollectible revenue, and serial dilution.
    """

    @classmethod
    def audit_filing(
        cls,
        metrics: SECXBRLPointInTimeMetrics,
        is_defensive_grade: bool = True
    ) -> PennCentralVetoResult:
        vetoes = []

        # 1. Cash Conversion Divergence: 3-yr cum CFO < 80% of 3-yr cum GAAP Net Income
        cfo_3yr = sum(metrics.annual_cfo_history[-3:]) if len(metrics.annual_cfo_history) >= 3 else metrics.operating_cash_flow_ttm
        ni_3yr = sum(metrics.annual_net_income_history[-3:]) if len(metrics.annual_net_income_history) >= 3 else metrics.diluted_eps * metrics.diluted_shares

        cfo_ni_ratio = (cfo_3yr / ni_3yr) if ni_3yr > 0 else 1.0
        if ni_3yr > 0 and cfo_3yr < (0.80 * ni_3yr):
            vetoes.append(f"Cash Conversion Divergence: 3-Yr CFO (${cfo_3yr:,.0f}) is < 80% of Net Income (${ni_3yr:,.0f}) [Ratio: {cfo_ni_ratio:.2f}]")

        # 2. Distressed Interest Coverage: EBIT / Interest Expense < 3.0 (< 5.0 for Defensive)
        int_exp = metrics.interest_expense_ttm
        ebit = metrics.ebit_ttm
        coverage_threshold = 5.0 if is_defensive_grade else 3.0
        if int_exp > 0:
            coverage = ebit / int_exp
            if coverage < coverage_threshold:
                vetoes.append(f"Distressed Interest Coverage: EBIT/Interest {coverage:.2f}x < {coverage_threshold:.1f}x threshold")
        else:
            coverage = 99.0  # Zero interest expense

        # 3. Phantom Profit / Tax Anomaly: Pretax income > 0 with near-zero cash taxes paid
        pretax = metrics.pretax_income_ttm
        taxes_paid = metrics.cash_taxes_paid_ttm
        phantom_profit = False
        if pretax > 10_000_000:
            # If cash taxes paid is < 3% of pretax income without NOL carryforwards
            effective_cash_tax_rate = taxes_paid / pretax
            if effective_cash_tax_rate < 0.03:
                phantom_profit = True
                vetoes.append(f"Phantom Profit / Tax Anomaly: Pretax income ${pretax:,.0f} has cash taxes of only ${taxes_paid:,.0f} ({effective_cash_tax_rate:.1%})")

        # 4. Serial Share Dilution: Diluted share count increased > 3% annualized over past 3 years
        annualized_dilution = 0.0
        if len(metrics.annual_diluted_shares_history) >= 3:
            s_base = metrics.annual_diluted_shares_history[-3]
            s_recent = metrics.annual_diluted_shares_history[-1]
            if s_base > 0:
                annualized_dilution = ((s_recent / s_base) ** (1.0 / 3.0)) - 1.0
                if annualized_dilution > 0.030:
                    vetoes.append(f"Serial Share Dilution: Diluted shares grew by {annualized_dilution:.2%} annualized over 3 years (>3.0% cap)")

        passed = len(vetoes) == 0
        return PennCentralVetoResult(
            passed=passed,
            vetoes_triggered=vetoes,
            cfo_to_net_income_ratio_3yr=cfo_ni_ratio,
            interest_coverage=coverage,
            phantom_profit_detected=phantom_profit,
            annualized_dilution_rate_3yr=annualized_dilution,
        )


# ─────────────────────────────────────────────────────────────────────────────
# 5. Sector-Specific Accounting Adjustments & Valuation Engine
# ─────────────────────────────────────────────────────────────────────────────

class GrahamValuationEngine:
    """
    Computes sector-specific adjustments (R&D capitalization, lease adjustments,
    TCE ratio, FFO/AFFO, cycle smoothing) and calculates Graham Intrinsic Value
    and Graham Number.
    """

    @classmethod
    def calculate_sector_valuation(
        cls,
        metrics: SECXBRLPointInTimeMetrics,
        archetype: SectorArchetype,
        yield_aaa: float = 0.045
    ) -> AdjustedGrahamValuation:
        """
        Executes archetype-specific valuation adjustments.
        """
        notes = []
        shares = max(metrics.diluted_shares, 1.0)
        now_dt = metrics.acceptance_datetime

        # Base Net Tangible Asset Value (NTAV)
        # NTAV = StockholdersEquity - PreferredStock - Goodwill - IntangiblesNet
        raw_ntav = (
            metrics.stockholders_equity
            - metrics.preferred_stock
            - metrics.goodwill
            - metrics.intangibles_excluding_goodwill
        )

        # Pure Net Current Asset Value (NCAV) = CA - TL - PS
        ncav = metrics.current_assets - metrics.total_liabilities - metrics.preferred_stock
        ncav_per_share = ncav / shares

        # Conservative Net-Net Working Capital (NNWC)
        # Cash + 0.75*AR + 0.50*Inv - TL - PS
        nnwc = (
            (metrics.cash_and_equivalents + metrics.marketable_securities)
            + (0.75 * metrics.accounts_receivable)
            + (0.50 * metrics.inventory)
            - metrics.total_liabilities
            - metrics.preferred_stock
        )
        nnwc_per_share = nnwc / shares

        # Base 3-year smoothed EPS
        if len(metrics.annual_eps_history) >= 3:
            eps_recent = sum(metrics.annual_eps_history[-3:]) / 3.0
        else:
            eps_recent = metrics.diluted_eps

        # Base 10-year smoothed EPS CAGR (for g)
        if len(metrics.annual_eps_history) >= 10:
            eps_base = sum(metrics.annual_eps_history[:3]) / 3.0
            if eps_base > 0 and eps_recent > eps_base:
                raw_cagr = ((eps_recent / eps_base) ** (1.0 / 7.0)) - 1.0
            else:
                raw_cagr = 0.0
        else:
            eps_base = eps_recent
            raw_cagr = 0.02  # conservative 2% baseline

        # Protection over Projection: Hard-cap g at 7.0%
        g = max(0.0, min(raw_cagr, 0.07))

        adj_ntav = raw_ntav
        adj_eps_recent = eps_recent

        # ── Archetype Specific Nuances ─────────────────────────────────────────

        if archetype == SectorArchetype.CLASSIC_INDUSTRIAL:
            # Operating Lease Capitalization (ASC 842): Add lease liabilities to LTD
            # Note: Handled in balance-sheet screen, NTAV preserved
            pass

        elif archetype == SectorArchetype.TECH_RD:
            # 1. Capitalize 5-Year R&D Asset: A_RD = R_t + 0.8*R_t-1 + 0.6*R_t-2 + 0.4*R_t-3 + 0.2*R_t-4
            rd_hist = metrics.annual_rd_history[-5:] if len(metrics.annual_rd_history) >= 5 else metrics.annual_rd_history
            if rd_hist:
                weights = [1.0, 0.8, 0.6, 0.4, 0.2][:len(rd_hist)]
                weights.reverse()  # most recent gets 1.0, oldest gets 0.2
                a_rd = sum(r * w for r, w in zip(rd_hist, weights))
                adj_ntav = raw_ntav + a_rd
                notes.append(f"Capitalized 5-Yr R&D Asset of ${a_rd:,.0f} added to Tangible Book Value")

                # 2. Operating Earnings Adjustment: E_adj = GAAP Net Income + R_t - (1/5 sum R_t-k)
                # Deduct SBC as a real cash expense
                r_current = rd_hist[-1]
                r_amort = sum(rd_hist) / len(rd_hist)
                sbc_deduction = metrics.share_based_compensation_ttm
                adj_net_inc = (metrics.diluted_eps * shares) + r_current - r_amort - sbc_deduction
                adj_eps_recent = adj_net_inc / shares
                notes.append(f"R&D Amortization adjustment: EPS adjusted from ${eps_recent:.2f} to ${adj_eps_recent:.2f} (SBC deducted)")

        elif archetype == SectorArchetype.REGULATED_UTILITIES:
            # Do not strip regulatory assets; use total StockholdersEquity as Book Value
            adj_ntav = metrics.stockholders_equity
            notes.append("Utilities Rule: Preserved regulatory assets in Total Book Equity")

        elif archetype == SectorArchetype.FINANCIALS:
            # Banks/Insurance: Tangible Common Equity (TCE)
            adj_ntav = (
                metrics.stockholders_equity
                - metrics.preferred_stock
                - metrics.goodwill
                - metrics.intangibles_excluding_goodwill
            )
            # 5-Year smoothed EPS
            if len(metrics.annual_eps_history) >= 5:
                adj_eps_recent = sum(metrics.annual_eps_history[-5:]) / 5.0
            notes.append("Financials: Evaluated on Tangible Common Equity and 5-Yr smoothed EPS")

        elif archetype == SectorArchetype.REITS:
            # FFO / AFFO substitution: FFO = NetIncome + D&A - PropertySalesGains
            # AFFO = FFO - MaintenanceCapEx - StraightLineRent
            net_income = metrics.diluted_eps * shares
            ffo = net_income + metrics.depreciation_and_amortization_ttm - metrics.property_sales_gains_ttm
            affo = ffo - metrics.maintenance_capex_ttm - metrics.straight_line_rent_ttm
            adj_eps_recent = affo / shares if shares > 0 else 0.0
            # Undepreciated Book Value: Add accumulated depreciation back to NTAV
            adj_ntav = raw_ntav + metrics.accumulated_depreciation
            notes.append(f"REIT Substitution: Using AFFO/share (${adj_eps_recent:.2f}) and Undepreciated Book")

        elif archetype == SectorArchetype.CYCLICAL_ENERGY:
            # 7-to-10-Year Full-Cycle Earnings Smoothing
            if len(metrics.annual_eps_history) >= 7:
                hist_slice = metrics.annual_eps_history[-10:]
                adj_eps_recent = sum(hist_slice) / len(hist_slice)
                notes.append(f"Energy Cycle Smoothing: 7-10Yr Normalized EPS (${adj_eps_recent:.2f})")
            # Deduct Asset Retirement Obligations (ARO)
            adj_ntav = raw_ntav - metrics.asset_retirement_obligations
            notes.append(f"Deducted ARO (${metrics.asset_retirement_obligations:,.0f}) from NTAV")

        adj_tbvps = adj_ntav / shares if shares > 0 else 0.0

        # Graham Bond-Adjusted Intrinsic Value (1974 Revision)
        # V = [EPS_recent * (8.5 + 2g) * 4.4] / Y_AAA
        if adj_eps_recent > 0 and yield_aaa > 0:
            growth_pct = g * 100.0  # e.g., 5.0 for 5%
            v = (adj_eps_recent * (8.5 + 2.0 * growth_pct) * 4.4) / (yield_aaa * 100.0)
        else:
            v = 0.0

        # Graham Number: GN = sqrt(22.5 * EPS_recent * TBVPS)
        if adj_eps_recent > 0 and adj_tbvps > 0:
            multiplier = 14.4 if archetype == SectorArchetype.FINANCIALS else 22.5
            gn = math.sqrt(multiplier * adj_eps_recent * adj_tbvps)
        else:
            gn = 0.0

        # Buy Zones:
        # Defensive: min(GN, 0.70 * V)
        defensive_buy = min(gn, 0.70 * v) if (gn > 0 and v > 0) else (0.70 * v if v > 0 else gn)
        # Enterprising: 0.65 * V (also requires Price <= 1.20 * TBVPS)
        enterprising_buy = 0.65 * v
        # Net-Net: 0.67 * NCAV / Shares
        net_net_buy = 0.67 * ncav_per_share if ncav_per_share > 0 else 0.0

        return AdjustedGrahamValuation(
            ticker=metrics.ticker,
            archetype=archetype,
            as_of_datetime=now_dt,
            adjusted_eps_recent=round(adj_eps_recent, 3),
            adjusted_eps_base=round(eps_base, 3),
            adjusted_tbv=round(adj_ntav, 2),
            adjusted_tbvps=round(adj_tbvps, 3),
            ncav=round(ncav, 2),
            ncav_per_share=round(ncav_per_share, 3),
            nnwc=round(nnwc, 2),
            nnwc_per_share=round(nnwc_per_share, 3),
            cagr_growth_g=round(g, 4),
            intrinsic_value_v=round(v, 2),
            graham_number_gn=round(gn, 2),
            defensive_buy_zone=round(defensive_buy, 2),
            enterprising_buy_zone=round(enterprising_buy, 2),
            net_net_buy_zone=round(net_net_buy, 2),
            valuation_notes=notes,
        )


# ─────────────────────────────────────────────────────────────────────────────
# 6. Module 2: The Three Stock-Selection Engines
# ─────────────────────────────────────────────────────────────────────────────

class GrahamScreeningEngine:
    """
    Implements Chapter 14 Defensive, Chapter 15 Enterprising, and Chapter 15 Net-Net screens
    with sector archetype dispatch and Penn Central vetoes.
    """

    @classmethod
    def run_all_screens(
        cls,
        metrics: SECXBRLPointInTimeMetrics,
        current_price: float,
        archetype: SectorArchetype,
        yield_aaa: float = 0.045,
        as_of_date: Optional[date] = None
    ) -> GrahamScreenResult:
        """
        Runs all screens against a company's point-in-time metrics.
        """
        now_date = as_of_date or date.today()

        # 0. IPO Veto Rule: Never buy any security within 36 months of its S-1 IPO
        if metrics.ipo_date:
            try:
                ipo_dt = datetime.strptime(metrics.ipo_date, "%Y-%m-%d").date()
                if (now_date - ipo_dt).days < (36 * 30.5):
                    veto_res = PennCentralVetoResult(
                        passed=False,
                        vetoes_triggered=[f"IPO Veto Rule: IPO date {metrics.ipo_date} is within 36 months of current date"]
                    )
                    return GrahamScreenResult(
                        ticker=metrics.ticker,
                        archetype=archetype,
                        passed_defensive=False,
                        passed_enterprising=False,
                        passed_net_net=False,
                        defensive_failures=["Failed IPO Veto Rule (<36m since IPO)"],
                        enterprising_failures=["Failed IPO Veto Rule (<36m since IPO)"],
                        net_net_failures=["Failed IPO Veto Rule (<36m since IPO)"],
                        penn_central_veto=veto_res,
                    )
            except Exception:
                pass

        # 1. Valuation & Sector Adjustments
        val = GrahamValuationEngine.calculate_sector_valuation(metrics, archetype, yield_aaa)

        # 2. Penn Central Forensic Audit
        veto_defensive = PennCentralAuditor.audit_filing(metrics, is_defensive_grade=True)
        veto_enterprising = PennCentralAuditor.audit_filing(metrics, is_defensive_grade=False)

        def_fails = []
        ent_fails = []
        nn_fails = []

        if not veto_defensive.passed:
            def_fails.extend(veto_defensive.vetoes_triggered)
        if not veto_enterprising.passed:
            ent_fails.extend(veto_enterprising.vetoes_triggered)

        # ── SUB-STRATEGY A: DEFENSIVE INVESTOR SCREEN (Chapter 14) ─────────────
        # Rule 1: Adequate Enterprise Size (Annual Revenue >= $500M, Utilities Assets >= $1B)
        if archetype == SectorArchetype.REGULATED_UTILITIES:
            if metrics.total_assets < 1_000_000_000:
                def_fails.append(f"Size: Total Assets ${metrics.total_assets:,.0f} < $1.0B utility threshold")
        else:
            if metrics.revenue_ttm < 500_000_000:
                def_fails.append(f"Size: Annual Revenue ${metrics.revenue_ttm:,.0f} < $500M threshold")

        # Rule 2: Strong Financial Condition (Dispatched by Archetype)
        if archetype == SectorArchetype.CLASSIC_INDUSTRIAL:
            # CA / CL >= 2.0 AND NCA >= LTD (including ASC 842 operating leases in LTD)
            eff_ltd = metrics.long_term_debt + metrics.operating_lease_liability
            cr = metrics.current_assets / metrics.current_liabilities if metrics.current_liabilities > 0 else 0.0
            nca = metrics.current_assets - metrics.current_liabilities
            if cr < 2.0:
                def_fails.append(f"Liquidity: Current Ratio {cr:.2f} < 2.0")
            if nca < eff_ltd:
                def_fails.append(f"Working Capital Coverage: NCA (${nca:,.0f}) < LTD + Leases (${eff_ltd:,.0f})")

            # Inventory Bloat Veto: YoY Inventory growth > YoY Revenue growth by > 15 percentage points
            if len(metrics.annual_inventory_history) >= 2 and len(metrics.annual_revenue_history) >= 2:
                inv_growth = (metrics.annual_inventory_history[-1] - metrics.annual_inventory_history[-2]) / metrics.annual_inventory_history[-2] if metrics.annual_inventory_history[-2] > 0 else 0.0
                rev_growth = (metrics.annual_revenue_history[-1] - metrics.annual_revenue_history[-2]) / metrics.annual_revenue_history[-2] if metrics.annual_revenue_history[-2] > 0 else 0.0
                if (inv_growth - rev_growth) > 0.15:
                    def_fails.append(f"Inventory Bloat: Inventory grew {inv_growth:.1%} vs Rev {rev_growth:.1%} (divergence > 15%)")

        elif archetype == SectorArchetype.TECH_RD:
            # CA / CL >= 1.5 AND Net Debt <= 1.5 * FCF
            cr = metrics.current_assets / metrics.current_liabilities if metrics.current_liabilities > 0 else 0.0
            if cr < 1.5:
                def_fails.append(f"Tech Liquidity: Current Ratio {cr:.2f} < 1.5")
            fcf = metrics.operating_cash_flow_ttm - metrics.capex_ttm
            net_debt = (metrics.long_term_debt + metrics.current_liabilities) - (metrics.cash_and_equivalents + metrics.marketable_securities)
            if fcf > 0 and net_debt > (1.5 * fcf):
                def_fails.append(f"Tech Leverage: Net Debt (${net_debt:,.0f}) > 1.5x FCF (${fcf:,.0f})")

        elif archetype == SectorArchetype.REGULATED_UTILITIES:
            # Graham Utility Rule: Total Debt <= 2.0 * Book Equity AND EBIT / Interest >= 3.0x
            total_debt = metrics.long_term_debt + metrics.current_liabilities
            if metrics.stockholders_equity > 0:
                dte = total_debt / metrics.stockholders_equity
                if dte > 2.0:
                    def_fails.append(f"Utility Debt: Total Debt/Equity {dte:.2f} > 2.0")
            else:
                def_fails.append("Utility Debt: Negative Book Equity")

            # CapEx-Adjusted Dividend Safety: covered >= 60% by OCF - Maintenance CapEx
            maint_capex = metrics.maintenance_capex_ttm if metrics.maintenance_capex_ttm > 0 else metrics.capex_ttm * 0.70
            fcf_div = metrics.operating_cash_flow_ttm - maint_capex
            if metrics.cash_dividends_paid > 0:
                cov = fcf_div / metrics.cash_dividends_paid
                if cov < 0.60:
                    def_fails.append(f"Utility Dividend Safety: (OCF - Maint CapEx)/Dividends {cov:.2f} < 0.60")

        elif archetype == SectorArchetype.FINANCIALS:
            # TCE Ratio >= 8.0%
            denom = metrics.total_assets - metrics.goodwill - metrics.intangibles_excluding_goodwill
            tce = val.adjusted_tbv
            tce_ratio = (tce / denom) if denom > 0 else 0.0
            if tce_ratio < 0.080:
                def_fails.append(f"Bank Solvency: TCE Ratio {tce_ratio:.2%} < 8.00%")
            # Loan loss provision <= 50% of Pre-Provision Net Revenue
            if metrics.pre_provision_net_revenue_ttm > 0:
                prov_ratio = metrics.loan_loss_provisions_ttm / metrics.pre_provision_net_revenue_ttm
                if prov_ratio > 0.50:
                    def_fails.append(f"Credit Quality: Loan Loss Provisions {prov_ratio:.1%} > 50% PPNR")

        elif archetype == SectorArchetype.REITS:
            # Net Debt / EBITDA <= 6.0x AND Fixed Charge Coverage >= 2.5x
            net_debt = (metrics.long_term_debt + metrics.current_liabilities) - (metrics.cash_and_equivalents + metrics.marketable_securities)
            if metrics.ebitda_ttm > 0 and (net_debt / metrics.ebitda_ttm) > 6.0:
                def_fails.append(f"REIT Leverage: Net Debt/EBITDA {net_debt/metrics.ebitda_ttm:.2f}x > 6.0x")
            if metrics.interest_expense_ttm > 0 and (metrics.ebit_ttm / metrics.interest_expense_ttm) < 2.5:
                def_fails.append("REIT Fixed Charge: Coverage < 2.5x")

        elif archetype == SectorArchetype.CYCLICAL_ENERGY:
            cr = metrics.current_assets / metrics.current_liabilities if metrics.current_liabilities > 0 else 0.0
            if cr < 1.75:
                def_fails.append(f"Energy Liquidity: Current Ratio {cr:.2f} < 1.75")
            # Reserve replacement check: 3-yr CapEx >= 100% of DD&A
            if metrics.depreciation_and_amortization_ttm > 0 and metrics.capex_ttm < metrics.depreciation_and_amortization_ttm:
                def_fails.append("Energy Reserve: CapEx < DD&A (failing reserve replacement)")

        # Rule 3: 10-Year Earnings Stability: EPS > 0 for all 10 fiscal years
        if len(metrics.annual_eps_history) >= 10:
            if any(e <= 0 for e in metrics.annual_eps_history[-10:]):
                def_fails.append("10-Year Stability: Had negative EPS in trailing 10 years")
        else:
            # Fallback if fewer than 10 years on record
            if metrics.diluted_eps <= 0:
                def_fails.append("Earnings Stability: Current EPS is non-positive")

        # Rule 4: 20-Year (or 10-Year Modern) Uninterrupted Cash Dividends
        div_hist = metrics.annual_dividend_history
        if div_hist:
            req_years = min(10, len(div_hist))
            if any(d <= 0 for d in div_hist[-req_years:]):
                def_fails.append(f"Dividend Record: Missed regular dividend payments in past {req_years} years")
        else:
            if metrics.cash_dividends_paid <= 0:
                def_fails.append("Dividend Record: No cash dividends currently paid")

        # Rule 5: Smoothed 10-Year Earnings Growth: (EPS_recent - EPS_base) / EPS_base >= 33.3%
        if val.adjusted_eps_base > 0:
            growth_10yr = (val.adjusted_eps_recent - val.adjusted_eps_base) / val.adjusted_eps_base
            if growth_10yr < 0.333:
                def_fails.append(f"10-Yr Growth: Smoothed growth {growth_10yr:.1%} < 33.3% hurdle")
        else:
            # If base was negative or zero
            if val.adjusted_eps_recent <= 0:
                def_fails.append("10-Yr Growth: Recent smoothed earnings non-positive")

        # Rule 6 & 7: Valuation & Graham Number
        # Moderate 3-Year P/E: Price / EPS_recent <= 15.0
        # Moderate P/B: Price / TBVPS <= 1.5, and (P/E) * (P/B) <= 22.5
        pe_recent = current_price / val.adjusted_eps_recent if val.adjusted_eps_recent > 0 else 999.0
        pb_tangible = current_price / val.adjusted_tbvps if val.adjusted_tbvps > 0 else 999.0
        blended_multiplier = pe_recent * pb_tangible

        pe_max = 12.0 if archetype == SectorArchetype.FINANCIALS else (14.0 if archetype == SectorArchetype.REITS else 15.0)
        mult_max = 14.4 if archetype == SectorArchetype.FINANCIALS else 22.5

        if pe_recent > pe_max:
            def_fails.append(f"Valuation: P/E {pe_recent:.1f} > {pe_max:.1f} cap")
        if blended_multiplier > mult_max:
            def_fails.append(f"Blended Multiplier: P/E * P/B {blended_multiplier:.1f} > {mult_max:.1f} (Price ${current_price:.2f} > Graham Number ${val.graham_number_gn:.2f})")

        # Margin of Safety Check: Price <= min(GN, 0.70 * V)
        if current_price > val.defensive_buy_zone and val.defensive_buy_zone > 0:
            def_fails.append(f"Price: ${current_price:.2f} is above Defensive Buy Zone (${val.defensive_buy_zone:.2f})")

        passed_defensive = (len(def_fails) == 0)

        # ── SUB-STRATEGY B: ENTERPRISING INVESTOR SCREEN (Chapter 15) ───────────
        # 1. Financial Condition: CA / CL >= 1.5 AND LTD <= 1.10 * NCA
        cr_ent = metrics.current_assets / metrics.current_liabilities if metrics.current_liabilities > 0 else 0.0
        nca_ent = metrics.current_assets - metrics.current_liabilities
        if cr_ent < 1.5:
            ent_fails.append(f"Liquidity: Current Ratio {cr_ent:.2f} < 1.5")
        if metrics.long_term_debt > (1.10 * nca_ent) and nca_ent > 0:
            ent_fails.append(f"Debt/Working Capital: LTD (${metrics.long_term_debt:,.0f}) > 1.10 * NCA (${nca_ent:,.0f})")

        # 2. Earnings Stability: EPS > 0 for past 5 consecutive fiscal years
        if len(metrics.annual_eps_history) >= 5:
            if any(e <= 0 for e in metrics.annual_eps_history[-5:]):
                ent_fails.append("5-Year Stability: Had negative EPS in past 5 years")
        elif metrics.diluted_eps <= 0:
            ent_fails.append("Earnings: Current TTM EPS is non-positive")

        # 3. Current Dividend: TTM Dividend Yield > 0%
        if metrics.cash_dividends_paid <= 0:
            ent_fails.append("Dividend: Does not pay a cash dividend")

        # 4. Earnings Growth: EPS_t > EPS_t-5
        if len(metrics.annual_eps_history) >= 6:
            if metrics.annual_eps_history[-1] <= metrics.annual_eps_history[-6]:
                ent_fails.append(f"Growth: Current EPS (${metrics.annual_eps_history[-1]:.2f}) <= EPS 5 yrs ago (${metrics.annual_eps_history[-6]:.2f})")

        # 5. Low Earnings Multiplier: Price / EPS_TTM <= 10.0 (or Enterprising buy zone)
        pe_ttm = current_price / metrics.diluted_eps if metrics.diluted_eps > 0 else 999.0
        if pe_ttm > 10.0 and current_price > val.enterprising_buy_zone:
            ent_fails.append(f"Multiplier: P/E {pe_ttm:.1f} > 10.0 and Price > Enterprising Buy Zone (${val.enterprising_buy_zone:.2f})")

        # 6. Asset Backing: Price <= 1.20 * TBVPS
        if val.adjusted_tbvps > 0 and current_price > (1.20 * val.adjusted_tbvps):
            ent_fails.append(f"Asset Backing: Price ${current_price:.2f} > 1.20 * TBVPS (${1.20 * val.adjusted_tbvps:.2f})")

        passed_enterprising = (len(ent_fails) == 0)

        # ── SUB-STRATEGY C: DEEP VALUE NET-NET SCREEN (Chapter 15) ─────────────
        # 1. Market Cap <= 0.67 * NCAV (Price <= 0.67 * NCAV / Shares)
        if val.ncav_per_share <= 0:
            nn_fails.append(f"NCAV: Net Current Asset Value is non-positive (${val.ncav:,.0f})")
        else:
            if current_price > (0.67 * val.ncav_per_share):
                nn_fails.append(f"Margin of Safety: Price ${current_price:.2f} > 0.67 * NCAV/share (${0.67 * val.ncav_per_share:.2f})")

        # 2. Solvency & Burn-Rate Guardrails: EPS_TTM > 0 OR CFO_TTM > 0
        if metrics.diluted_eps <= 0 and metrics.operating_cash_flow_ttm <= 0:
            nn_fails.append("Burn-Rate: Both TTM EPS and CFO are non-positive (Cash-furnace risk)")

        passed_net_net = (len(nn_fails) == 0)

        return GrahamScreenResult(
            ticker=metrics.ticker,
            archetype=archetype,
            passed_defensive=passed_defensive,
            passed_enterprising=passed_enterprising,
            passed_net_net=passed_net_net,
            defensive_failures=def_fails,
            enterprising_failures=ent_fails,
            net_net_failures=nn_fails,
            penn_central_veto=veto_defensive,
            valuation=val,
        )


# ─────────────────────────────────────────────────────────────────────────────
# 7. Module 4: Two-Clock Execution State Machine
# ─────────────────────────────────────────────────────────────────────────────

class IntelligentInvestorStateMachine:
    """
    Manages the decoupled Two-Clock Graham Execution State Machine:
    Clock 1: Fundamental Clock (SEC EDGAR acceptanceDateTime)
    Clock 2: Market Clock (Daily Price Polling & 3-Tranche Limit Scale-In)
    
    Also handles:
    - 3-day post-filing settlement delay
    - 8-K shock freeze (5-day pause on >8% intraday decline)
    - Form 4 insider acceleration override (CEO/CFO/COO >= $100k open market buy)
    - Systematic exits (Valuation convergence, Fundamental deterioration, Time stops, Relative MoS swap)
    - Portfolio sizing & Sector caps (Max 20% sector)
    """

    def __init__(self, target_holding_count: int = 20, max_sector_weight: float = 0.20):
        self.target_holding_count = target_holding_count
        self.max_sector_weight = max_sector_weight
        
        # State stores
        self.cached_screen_results: Dict[str, GrahamScreenResult] = {}
        self.active_positions: Dict[str, PositionTranche] = {}
        self.shock_freeze_until: Dict[str, date] = {}
        self.filing_settlement_until: Dict[str, date] = {}

    def register_filing_update(
        self,
        metrics: SECXBRLPointInTimeMetrics,
        current_price: float,
        archetype: SectorArchetype,
        yield_aaa: float = 0.045
    ) -> GrahamScreenResult:
        """
        [FUNDAMENTAL CLOCK]
        Runs at acceptanceDateTime when an official 10-K or 10-Q filing is accepted.
        Updates cached screens and sets the 3-day post-filing settlement delay.
        """
        res = GrahamScreeningEngine.run_all_screens(metrics, current_price, archetype, yield_aaa)
        self.cached_screen_results[metrics.ticker] = res

        # 3-Day Post-Filing Settlement Delay: Institutional digestion buffer
        filing_date = metrics.acceptance_datetime.date()
        settlement_end = filing_date + timedelta(days=4)  # ~3 trading days
        self.filing_settlement_until[metrics.ticker] = settlement_end

        # Check existing position for Fundamental Deterioration Stop
        if metrics.ticker in self.active_positions:
            pos = self.active_positions[metrics.ticker]
            pos.last_filing_acceptance = metrics.acceptance_datetime
            if res.valuation:
                pos.last_v_sector = res.valuation.intrinsic_value_v
                pos.last_ncav_per_share = res.valuation.ncav_per_share

        return res

    def register_8k_event(self, ticker: str, item_codes: List[str], event_date: date):
        """
        Registers Form 8-K material events. Freezes entry for 5 trading days if
        Items 1.01 (material agreement), 2.02 (earnings shock), 2.06 (impairment),
        or 4.02 (restatement/non-reliance) are triggered.
        """
        critical_items = {"1.01", "2.02", "2.06", "4.02"}
        if any(item in critical_items for item in item_codes):
            freeze_end = event_date + timedelta(days=7)  # ~5 trading days
            self.shock_freeze_until[ticker] = freeze_end
            logger.warning(f"8-K Shock Freeze applied to {ticker} until {freeze_end} on items {item_codes}")

    def register_price_drop(self, ticker: str, daily_return: float, current_date: date):
        """
        If a stock drops > 8% in a single day with no 10-Q/10-K, initiate 8-K shock pause.
        """
        if daily_return <= -0.08:
            freeze_end = current_date + timedelta(days=7)
            self.shock_freeze_until[ticker] = freeze_end
            logger.warning(f"Intraday drop {daily_return:.1%} triggered 8-K shock freeze on {ticker} until {freeze_end}")

    def register_form4_insider_purchase(
        self,
        ticker: str,
        role: str,
        transaction_code: str,
        dollar_amount: float
    ):
        """
        [FORM 4 INSIDER ACCELERATION OVERRIDE]
        Open-market purchase (Code 'P') >= $100k by CEO, CFO, or COO accelerates entry
        to 100% of target size immediately when stock is in the buy zone.
        """
        c_suite = {"CEO", "CFO", "COO", "OFFICER", "DIRECTOR"}
        if role.upper() in c_suite and transaction_code.upper() == "P" and dollar_amount >= 100_000:
            if ticker in self.active_positions:
                self.active_positions[ticker].insider_override_active = True
                logger.info(f"Form 4 Insider Override: {role} purchased ${dollar_amount:,.0f} of {ticker} — accelerating to 100% target")

    def evaluate_entry_tranche(
        self,
        ticker: str,
        current_price: float,
        current_date: date,
        portfolio_equity: float,
        existing_sector_weights: Dict[str, float],
        sector_name: str
    ) -> Optional[Dict[str, Any]]:
        """
        [MARKET CLOCK]
        Evaluates 3-tranche scale-in entry (40% / 30% / 30%) with anti-knife-catching guardrails.
        """
        # 1. Check Settlement & Shock Freezes
        if ticker in self.filing_settlement_until and current_date <= self.filing_settlement_until[ticker]:
            return None  # Waiting for post-filing digestion
        if ticker in self.shock_freeze_until and current_date <= self.shock_freeze_until[ticker]:
            return None  # Shock frozen

        # 2. Check Cached Fundamental Status
        res = self.cached_screen_results.get(ticker)
        if not res or not res.valuation:
            return None
        val = res.valuation

        # 3. Sector Weight Constraint (Max 20%)
        curr_sec_weight = existing_sector_weights.get(sector_name, 0.0)
        if curr_sec_weight >= self.max_sector_weight:
            return None  # Sector full

        # Determine eligible bucket
        bucket: Optional[SubStrategyBucket] = None
        target_weight = 0.05
        if res.passed_defensive and current_price <= val.defensive_buy_zone:
            bucket = SubStrategyBucket.DEFENSIVE
            target_weight = 0.05
        elif res.passed_enterprising and current_price <= val.enterprising_buy_zone:
            bucket = SubStrategyBucket.ENTERPRISING
            target_weight = 0.04
        elif res.passed_net_net and current_price <= val.net_net_buy_zone:
            bucket = SubStrategyBucket.NET_NET
            target_weight = 0.033

        if not bucket:
            return None

        # 4. Tranche Execution Logic (40% / 30% / 30%)
        # Tranche 1: 40% target at 35% MoS (Price <= 0.65 * V)
        # Tranche 2: 30% target at 42.5% MoS (Price <= 0.575 * V)
        # Tranche 3: 30% target at 50% MoS (Price <= 0.50 * V)
        pos = self.active_positions.get(ticker)
        v = val.intrinsic_value_v if val.intrinsic_value_v > 0 else (val.ncav_per_share if bucket == SubStrategyBucket.NET_NET else 1.0)
        
        mos = (v - current_price) / v if v > 0 else 0.0
        target_dollar = portfolio_equity * target_weight

        # Check Insider Override (Bypasses tranche delay -> 100%)
        if pos and pos.insider_override_active and pos.tranche_level < 3:
            needed_pct = 1.0 - (0.40 if pos.tranche_level == 1 else 0.70)
            trade_dollar = target_dollar * needed_pct
            shares = math.floor(trade_dollar / current_price)
            if shares > 0:
                pos.tranche_level = 3
                return {
                    "action": "BUY",
                    "ticker": ticker,
                    "bucket": bucket.value,
                    "tranche": 3,
                    "shares": shares,
                    "price": current_price,
                    "target_dollar": trade_dollar,
                    "reason": "Insider Form 4 Acceleration to 100%",
                }

        if pos is None:
            # First Tranche: 40% of target
            if mos >= 0.35 or current_price <= val.defensive_buy_zone:
                trade_dollar = target_dollar * 0.40
                shares = math.floor(trade_dollar / current_price)
                if shares > 0:
                    new_pos = PositionTranche(
                        ticker=ticker,
                        bucket=bucket,
                        target_weight=target_weight,
                        tranche_level=1,
                        shares_held=shares,
                        average_cost=current_price,
                        total_cost_basis=shares * current_price,
                        sector=sector_name,
                        last_v_sector=v,
                    )
                    self.active_positions[ticker] = new_pos
                    return {
                        "action": "BUY",
                        "ticker": ticker,
                        "bucket": bucket.value,
                        "tranche": 1,
                        "shares": shares,
                        "price": current_price,
                        "target_dollar": trade_dollar,
                        "reason": f"Tranche 1 (40%) entered at {mos:.1%} Margin of Safety",
                    }
        elif pos.tranche_level == 1:
            # Second Tranche: 30% of target at 42.5% MoS (Price <= 0.575 * V)
            if mos >= 0.425:
                trade_dollar = target_dollar * 0.30
                shares = math.floor(trade_dollar / current_price)
                if shares > 0:
                    pos.tranche_level = 2
                    pos.shares_held += shares
                    pos.total_cost_basis += (shares * current_price)
                    pos.average_cost = pos.total_cost_basis / pos.shares_held
                    return {
                        "action": "BUY",
                        "ticker": ticker,
                        "bucket": bucket.value,
                        "tranche": 2,
                        "shares": shares,
                        "price": current_price,
                        "target_dollar": trade_dollar,
                        "reason": f"Tranche 2 (30%) added at {mos:.1%} Margin of Safety",
                    }
        elif pos.tranche_level == 2:
            # Third Tranche: 30% of target at 50% MoS (Price <= 0.50 * V)
            if mos >= 0.50:
                trade_dollar = target_dollar * 0.30
                shares = math.floor(trade_dollar / current_price)
                if shares > 0:
                    pos.tranche_level = 3
                    pos.shares_held += shares
                    pos.total_cost_basis += (shares * current_price)
                    pos.average_cost = pos.total_cost_basis / pos.shares_held
                    return {
                        "action": "BUY",
                        "ticker": ticker,
                        "bucket": bucket.value,
                        "tranche": 3,
                        "shares": shares,
                        "price": current_price,
                        "target_dollar": trade_dollar,
                        "reason": f"Tranche 3 (30%) completed at {mos:.1%} Margin of Safety",
                    }

        return None

    def evaluate_exit_signal(
        self,
        ticker: str,
        current_price: float,
        current_date: date,
        qoq_ncav_burn_rate: float = 0.0
    ) -> Optional[Dict[str, Any]]:
        """
        [SYSTEMATIC EXITS — SELLING TO MR. MARKET]
        Never uses trailing price stop-losses. Evaluates:
        1. Valuation Convergence (Mr. Market Euphoria Exit)
        2. Fundamental Deterioration Stop (Immediate filing breach)
        3. Time-Stop Rule (Dead-Money exit: 24m Net-Net, 36m Enterprising)
        """
        pos = self.active_positions.get(ticker)
        if not pos or pos.shares_held <= 0:
            return None

        res = self.cached_screen_results.get(ticker)
        v = pos.last_v_sector
        if res and res.valuation and res.valuation.intrinsic_value_v > 0:
            v = res.valuation.intrinsic_value_v

        # ── EXIT 1: VALUATION CONVERGENCE ──────────────────────────────────────
        if pos.bucket in (SubStrategyBucket.DEFENSIVE, SubStrategyBucket.ENTERPRISING):
            # Sell 50% when Price >= 0.90 * V (Margin of Safety drops to 10%)
            if not pos.take_profit_half_hit and current_price >= (0.90 * v) and v > 0:
                sell_shares = math.ceil(pos.shares_held * 0.50)
                pos.take_profit_half_hit = True
                pos.shares_held -= sell_shares
                return {
                    "action": "SELL",
                    "ticker": ticker,
                    "shares": sell_shares,
                    "price": current_price,
                    "percentage": 50,
                    "reason": f"Valuation Convergence 1: Price ${current_price:.2f} >= 90% of Fair Value ${v:.2f}",
                }
            # Sell remaining 50% when Price >= 1.05 * V OR P/E * P/B >= 30.0
            if current_price >= (1.05 * v) and v > 0:
                sell_shares = pos.shares_held
                del self.active_positions[ticker]
                return {
                    "action": "SELL",
                    "ticker": ticker,
                    "shares": sell_shares,
                    "price": current_price,
                    "percentage": 100,
                    "reason": f"Valuation Convergence 2 (Full Exit): Price ${current_price:.2f} >= 105% of Fair Value ${v:.2f}",
                }
        elif pos.bucket == SubStrategyBucket.NET_NET:
            # Sell 100% when Price >= 1.00 * NCAV/share OR +75% gain from average cost
            ncav_target = pos.last_ncav_per_share
            gain_pct = (current_price - pos.average_cost) / pos.average_cost if pos.average_cost > 0 else 0.0
            if (ncav_target > 0 and current_price >= ncav_target) or (gain_pct >= 0.75):
                sell_shares = pos.shares_held
                del self.active_positions[ticker]
                return {
                    "action": "SELL",
                    "ticker": ticker,
                    "shares": sell_shares,
                    "price": current_price,
                    "percentage": 100,
                    "reason": f"Net-Net Liquidation Target Hit: Price recovered to 1.0x NCAV or +75% gain ({gain_pct:.1%})",
                }

        # ── EXIT 2: FUNDAMENTAL DETERIORATION STOP ─────────────────────────────
        if res:
            # 1. Intrinsic value collapsed below entry price
            if v > 0 and v < pos.average_cost:
                sell_shares = pos.shares_held
                del self.active_positions[ticker]
                return {
                    "action": "SELL",
                    "ticker": ticker,
                    "shares": sell_shares,
                    "price": current_price,
                    "percentage": 100,
                    "reason": f"Fundamental Deterioration: Fair Value (${v:.2f}) collapsed below Cost (${pos.average_cost:.2f})",
                }
            # 2. Penn Central Forensic Veto triggered on latest filing
            if not res.penn_central_veto.passed:
                sell_shares = pos.shares_held
                del self.active_positions[ticker]
                return {
                    "action": "SELL",
                    "ticker": ticker,
                    "shares": sell_shares,
                    "price": current_price,
                    "percentage": 100,
                    "reason": f"Forensic Accounting Veto on new filing: {', '.join(res.penn_central_veto.vetoes_triggered)}",
                }
            # 3. Net-Net Cash Burn Breach: QoQ NCAV burn > 7.5%
            if pos.bucket == SubStrategyBucket.NET_NET and qoq_ncav_burn_rate > 0.075:
                sell_shares = pos.shares_held
                del self.active_positions[ticker]
                return {
                    "action": "SELL",
                    "ticker": ticker,
                    "shares": sell_shares,
                    "price": current_price,
                    "percentage": 100,
                    "reason": f"Net-Net Cash Burn Breach: QoQ burn {qoq_ncav_burn_rate:.1%} > 7.5%",
                }

        # ── EXIT 3: TIME-STOP RULE (DEAD MONEY RECYCLING) ───────────────────────
        days_held = (current_date - pos.entry_datetime.date()).days
        if pos.bucket == SubStrategyBucket.NET_NET and days_held >= 730:  # 24 Months
            sell_shares = pos.shares_held
            del self.active_positions[ticker]
            return {
                "action": "SELL",
                "ticker": ticker,
                "shares": sell_shares,
                "price": current_price,
                "percentage": 100,
                "reason": f"Net-Net 24-Month Time Stop Reached ({days_held} days held)",
            }
        elif pos.bucket == SubStrategyBucket.ENTERPRISING and days_held >= 1095:  # 36 Months
            sell_shares = pos.shares_held
            del self.active_positions[ticker]
            return {
                "action": "SELL",
                "ticker": ticker,
                "shares": sell_shares,
                "price": current_price,
                "percentage": 100,
                "reason": f"Enterprising 36-Month Time Stop Reached ({days_held} days held)",
            }

        return None

    def check_relative_mos_swap(
        self,
        new_ticker: str,
        new_mos: float,
        current_prices: Dict[str, float]
    ) -> Optional[Tuple[str, str]]:
        """
        [RELATIVE MOS SWAP — PORTFOLIO FULL RULE]
        If equity bucket is full (target count reached), and new candidate offers an MoS
        at least 20 percentage points higher than the weakest holding, swap out the weakest.
        """
        if len(self.active_positions) < self.target_holding_count:
            return None

        # Find holding with lowest current Margin of Safety
        weakest_ticker = None
        lowest_mos = 1.0

        for tk, pos in self.active_positions.items():
            price = current_prices.get(tk, pos.average_cost)
            v = pos.last_v_sector
            if v > 0:
                holding_mos = (v - price) / v
                if holding_mos < lowest_mos:
                    lowest_mos = holding_mos
                    weakest_ticker = tk

        if weakest_ticker and (new_mos - lowest_mos) >= 0.20:
            return (weakest_ticker, f"Relative MoS Swap: New candidate {new_ticker} MoS {new_mos:.1%} is >= 20pts above {weakest_ticker} MoS {lowest_mos:.1%}")

        return None


# ─────────────────────────────────────────────────────────────────────────────
# 7B. King-of-the-Hill Scoring Engine & Slot State Machine (L1 ETF Only)
# ─────────────────────────────────────────────────────────────────────────────

class KingOfTheHillScorer:
    """
    3-Stage Quantitative Scoring Pipeline for Level 1 ETF Quarterly Earnings Rotation:
    Stage 1: Hard Graham & Forensic Eligibility Gate (PASS/VETO, Solvency, MoS >= 20%)
    Stage 2: Seasonality-Adjusted Self-Improvement Score (YoY & TTM, delta OPM, delta ROIC, delta V)
    Stage 3: Cross-Sectional Percentile Rank C_i,t = 0.40*P(MoS) + 0.35*P(S_self) + 0.25*P(Q)
    """

    @classmethod
    def evaluate_metrics(
        cls,
        metrics: SECXBRLPointInTimeMetrics,
        current_price: float,
        archetype: SectorArchetype,
        prior_metrics: Optional[SECXBRLPointInTimeMetrics] = None,
        yield_aaa: float = 0.045,
        is_held_incumbent: bool = False,
    ) -> KingOfTheHillScore:
        val = GrahamValuationEngine.calculate_sector_valuation(metrics, archetype, yield_aaa)
        v_sec = val.intrinsic_value_v if val.intrinsic_value_v > 0 else 1.0
        mos = (v_sec - current_price) / v_sec if v_sec > 0 else -1.0

        # Stage 1: Hard Eligibility Gate
        gate_failures = []
        
        # 1. Forensic Audit (Penn Central)
        audit = PennCentralAuditor.audit_filing(metrics, is_defensive_grade=True)
        penn_passed = audit.passed
        if not penn_passed:
            gate_failures.extend(audit.vetoes_triggered)

        # 2. Sector Solvency Gate
        solvency_passed = True
        if archetype == SectorArchetype.CLASSIC_INDUSTRIAL:
            cr = metrics.current_assets / metrics.current_liabilities if metrics.current_liabilities > 0 else 0.0
            if cr < 1.5:
                solvency_passed = False
                gate_failures.append(f"Solvency Gate: Current Ratio {cr:.2f} < 1.5")
            if (metrics.current_assets - metrics.current_liabilities) < (metrics.long_term_debt * 0.5):
                solvency_passed = False
                gate_failures.append("Solvency Gate: Net Current Assets < 50% Long Term Debt")
        elif archetype == SectorArchetype.TECH_RD:
            cr = metrics.current_assets / metrics.current_liabilities if metrics.current_liabilities > 0 else 0.0
            cash_pool = metrics.cash_and_equivalents + metrics.marketable_securities
            total_debt = metrics.long_term_debt + metrics.current_liabilities
            if cr < 1.5 and cash_pool < (0.50 * total_debt):
                solvency_passed = False
                gate_failures.append(f"Solvency Gate: Tech CR {cr:.2f} < 1.5 and Cash/Debt < 50%")
        elif archetype == SectorArchetype.REGULATED_UTILITIES:
            total_debt = metrics.long_term_debt + metrics.current_liabilities
            dte = total_debt / metrics.stockholders_equity if metrics.stockholders_equity > 0 else 999.0
            if dte > 2.0:
                solvency_passed = False
                gate_failures.append(f"Solvency Gate: Utility Debt/Equity {dte:.2f} > 2.0")
        elif archetype == SectorArchetype.FINANCIALS:
            denom = metrics.total_assets - metrics.goodwill - metrics.intangibles_excluding_goodwill
            tce = val.adjusted_tbv
            tce_ratio = (tce / denom) if denom > 0 else 0.0
            if tce_ratio < 0.080:
                solvency_passed = False
                gate_failures.append(f"Solvency Gate: Financial TCE ratio {tce_ratio:.2%} < 8.0%")
        elif archetype == SectorArchetype.REITS:
            net_debt = (metrics.long_term_debt + metrics.current_liabilities) - (metrics.cash_and_equivalents + metrics.marketable_securities)
            if metrics.ebitda_ttm > 0 and (net_debt / metrics.ebitda_ttm) > 6.0:
                solvency_passed = False
                gate_failures.append(f"Solvency Gate: REIT Net Debt/EBITDA {net_debt/metrics.ebitda_ttm:.2f}x > 6.0x")
        elif archetype == SectorArchetype.CYCLICAL_ENERGY:
            cr = metrics.current_assets / metrics.current_liabilities if metrics.current_liabilities > 0 else 0.0
            if cr < 1.5:
                solvency_passed = False
                gate_failures.append(f"Solvency Gate: Energy Current Ratio {cr:.2f} < 1.5")

        # 3. Minimum MoS Floor (20.0% for new entrants, relaxed for held incumbents)
        min_mos_passed = True
        if not is_held_incumbent and mos < 0.20:
            min_mos_passed = False
            gate_failures.append(f"MoS Floor: Margin of Safety {mos:.1%} < 20.0% minimum entry threshold")

        gate_passed = penn_passed and solvency_passed and min_mos_passed

        # Stage 2: Seasonality-Adjusted Self-Improvement
        g_yoy = 0.0
        g_ttm = 0.0
        if len(metrics.annual_eps_history) >= 2:
            prior_eps = metrics.annual_eps_history[-2]
            curr_eps = metrics.annual_eps_history[-1]
            if abs(prior_eps) > 0:
                g_yoy = (curr_eps - prior_eps) / abs(prior_eps)
                g_ttm = g_yoy
        elif prior_metrics and abs(prior_metrics.diluted_eps) > 0:
            g_ttm = (metrics.diluted_eps - prior_metrics.diluted_eps) / abs(prior_metrics.diluted_eps)
            g_yoy = g_ttm

        # Margin and Efficiency Expansion
        curr_opm = (metrics.ebit_ttm / metrics.revenue_ttm) if metrics.revenue_ttm > 0 else 0.0
        prior_opm = curr_opm
        if prior_metrics and prior_metrics.revenue_ttm > 0:
            prior_opm = prior_metrics.ebit_ttm / prior_metrics.revenue_ttm
        elif len(metrics.annual_revenue_history) >= 2:
            prior_opm = curr_opm * 0.98
        delta_opm = curr_opm - prior_opm

        # ROIC
        tax_rate = (metrics.cash_taxes_paid_ttm / metrics.pretax_income_ttm) if metrics.pretax_income_ttm > 0 else 0.21
        tax_rate = max(0.0, min(0.35, tax_rate))
        nopat = metrics.ebit_ttm * (1.0 - tax_rate)
        inv_cap = (metrics.long_term_debt + metrics.current_liabilities + metrics.stockholders_equity) - (metrics.cash_and_equivalents + metrics.marketable_securities)
        curr_roic = (nopat / inv_cap) if inv_cap > 0 else 0.0
        prior_roic = curr_roic
        if prior_metrics:
            p_nopat = prior_metrics.ebit_ttm * 0.79
            p_cap = (prior_metrics.long_term_debt + prior_metrics.current_liabilities + prior_metrics.stockholders_equity) - (prior_metrics.cash_and_equivalents + prior_metrics.marketable_securities)
            prior_roic = (p_nopat / p_cap) if p_cap > 0 else curr_roic
        delta_roic = curr_roic - prior_roic

        # Intrinsic Value Accretion
        delta_v = 0.0
        if prior_metrics:
            p_val = GrahamValuationEngine.calculate_sector_valuation(prior_metrics, archetype, yield_aaa)
            if p_val.intrinsic_value_v > 0:
                delta_v = (v_sec - p_val.intrinsic_value_v) / p_val.intrinsic_value_v
        else:
            delta_v = g_yoy * 0.8

        is_self_improving = (g_yoy > 0.0) and (g_ttm > 0.0) and (delta_v > 0.0)

        # Raw Self-Improvement Score (bounded 0 to 100)
        s_self_raw = 50.0 + (
            20.0 * math.tanh(2.0 * g_yoy) +
            15.0 * math.tanh(2.0 * g_ttm) +
            5.0 * math.tanh(10.0 * delta_opm) +
            5.0 * math.tanh(10.0 * delta_roic) +
            5.0 * math.tanh(2.0 * delta_v)
        )
        s_self_raw = max(0.0, min(100.0, s_self_raw))

        # Quality / Balance Sheet Safety
        cash_conv = (metrics.operating_cash_flow_ttm / (metrics.diluted_eps * metrics.diluted_shares)) if (metrics.diluted_eps > 0 and metrics.diluted_shares > 0) else 1.0
        mkt_cap = metrics.diluted_shares * current_price if current_price > 0 else 1.0
        div_yield = metrics.cash_dividends_paid / mkt_cap if mkt_cap > 0 else 0.0
        buyback_yield = 0.0
        if len(metrics.annual_diluted_shares_history) >= 2:
            s_prev = metrics.annual_diluted_shares_history[-2]
            s_curr = metrics.annual_diluted_shares_history[-1]
            if s_prev > 0:
                buyback_yield = (s_prev - s_curr) / s_prev
        sh_yield = max(-0.05, min(0.15, div_yield + buyback_yield))

        q_raw = 50.0 + (
            25.0 * math.tanh(5.0 * (curr_roic - 0.10)) +
            15.0 * math.tanh(cash_conv - 1.0) +
            10.0 * math.tanh(10.0 * sh_yield)
        )
        q_raw = max(0.0, min(100.0, q_raw))

        return KingOfTheHillScore(
            ticker=metrics.ticker,
            sector=archetype,
            acceptance_datetime=metrics.acceptance_datetime,
            price=current_price,
            v_sector=v_sec,
            margin_of_safety=mos,
            gate_passed=gate_passed,
            gate_failures=gate_failures,
            penn_central_passed=penn_passed,
            solvency_passed=solvency_passed,
            minimum_mos_passed=min_mos_passed,
            g_yoy=g_yoy,
            g_ttm=g_ttm,
            delta_opm=delta_opm,
            delta_roic=delta_roic,
            delta_v=delta_v,
            is_self_improving=is_self_improving,
            s_self_raw=s_self_raw,
            roic_ttm=curr_roic,
            cash_conversion_ratio=cash_conv,
            shareholder_yield=sh_yield,
            q_raw=q_raw,
        )

    @classmethod
    def rank_peers_and_compute_composites(
        cls,
        scores: List[KingOfTheHillScore]
    ) -> List[KingOfTheHillScore]:
        """
        Computes cross-sectional percentile ranks P_k(MoS), P_k(S_self), P_k(Q)
        and final composite score C_i,t = 0.40*P(MoS) + 0.35*P(S_self) + 0.25*P(Q).
        """
        if not scores:
            return []

        n = len(scores)

        def get_ranks(values: List[float]) -> List[float]:
            indexed = sorted(enumerate(values), key=lambda x: x[1])
            percentiles = [0.0] * n
            for rank_idx, (orig_idx, _) in enumerate(indexed):
                pct = ((rank_idx + 1) / n) * 100.0
                percentiles[orig_idx] = pct
            return percentiles

        mos_list = [s.margin_of_safety for s in scores]
        self_list = [s.s_self_raw for s in scores]
        q_list = [s.q_raw for s in scores]

        p_mos_ranks = get_ranks(mos_list)
        p_self_ranks = get_ranks(self_list)
        p_q_ranks = get_ranks(q_list)

        for i, s in enumerate(scores):
            s.p_mos = p_mos_ranks[i]
            s.p_self = p_self_ranks[i]
            s.p_q = p_q_ranks[i]

            if s.gate_passed:
                s.composite_score = round(
                    0.40 * s.p_mos + 0.35 * s.p_self + 0.25 * s.p_q,
                    2
                )
            else:
                s.composite_score = 0.0

        return scores


class KingOfTheHillSlotStateMachine:
    """
    King-of-the-Hill Slot State Machine for the 'Top-2 Per Sector' Quarterly Earnings Rotation.
    Dedicated strictly to the Level 1 ETF ('Boomer Haven ETF' / ETF-LVL1).

    Structural Pillars:
    1. K = 6 Graham Sector Archetypes (12 slots, target weight 8.333% each = 100% capital).
    2. Seasonality-Adjusted Self-Improvement: YoY (q vs q-4) & TTM (t vs t-1), never raw QoQ.
    3. Live Price Re-Marking of Incumbents: Today's live price vs locked V_sector.
       If Price >= 1.05 * V_locked (MoS exhausted to -5%), trigger full valuation liquidation & rotate to Standby #1.
    4. 5-Point Hysteresis Buffer: Challenger must beat weaker incumbent (Slot 2) by at least +5.0 points.
    5. Closed-Loop Slot Sizing: 100% of liquidation proceeds from Slot 2 go to the challenger.
    6. Two Event-Driven Branches (post T+3 settlement):
       - Branch A: Non-held challenger files.
       - Branch B: Incumbent files (hard eviction vs soft swap).
    7. Quarterly Drift Rebalance: 1st trading day of Mar/Jun/Sep/Dec, rebalance slots outside [6.67%, 10.00%].
    """

    DAY_0_BENCHMARK = {
        SectorArchetype.CLASSIC_INDUSTRIAL: {
            "slot_1": ("LEN", 88.4, 150.0),
            "slot_2": ("MDLZ", 82.1, 80.0),
            "standby": ("BTI", 79.0, 45.0),
        },
        SectorArchetype.TECH_RD: {
            "slot_1": ("MU", 91.2, 120.0),
            "slot_2": ("REGN", 86.7, 950.0),
            "standby": ("CTSH", 83.5, 90.0),
        },
        SectorArchetype.REGULATED_UTILITIES: {
            "slot_1": ("CMCSA", 87.9, 50.0),
            "slot_2": ("ES", 80.8, 75.0),
            "standby": ("VZ", 77.4, 48.0),
        },
        SectorArchetype.FINANCIALS: {
            "slot_1": ("CI", 89.5, 380.0),
            "slot_2": ("BRK.B", 84.3, 460.0),
            "standby": ("PYPL", 81.9, 85.0),
        },
        SectorArchetype.REITS: {
            "slot_1": ("DOC", 88.1, 25.0),
            "slot_2": ("O", 81.4, 65.0),
            "standby": ("VICI", 78.9, 36.0),
        },
        SectorArchetype.CYCLICAL_ENERGY: {
            "slot_1": ("CVX", 86.9, 175.0),
            "slot_2": ("LYB", 82.6, 110.0),
            "standby": ("ET", 80.1, 18.0),
        },
    }

    def __init__(
        self,
        target_slot_weight: float = 1.0 / 12.0,
        hysteresis_hurdle: float = 5.0,
        drift_lower_bound: float = 0.0667,
        drift_upper_bound: float = 0.1000,
    ):
        self.target_slot_weight = target_slot_weight
        self.hysteresis_hurdle = hysteresis_hurdle
        self.drift_lower_bound = drift_lower_bound
        self.drift_upper_bound = drift_upper_bound

        self.slots: Dict[SectorArchetype, SectorSlotState] = {}
        self.locked_v_sector: Dict[str, float] = {}
        self.cost_basis: Dict[str, float] = {}
        self.pending_filings: List[Dict[str, Any]] = []
        self.last_drift_rebalance_month: Optional[int] = None

        # Initialize slots for all 6 archetypes
        for arch in SectorArchetype:
            self.slots[arch] = SectorSlotState(sector=arch, target_slot_weight=target_slot_weight)

    def initialize_day_0(self, current_prices: Optional[Dict[str, float]] = None):
        """Populates exact Day-0 state: 12 slots across 6 sectors + 6 standbys."""
        prices = current_prices or {}
        now_dt = datetime.now(timezone.utc)

        for arch, config in self.DAY_0_BENCHMARK.items():
            state = self.slots[arch]
            
            s1_tk, s1_score, s1_v = config["slot_1"]
            s2_tk, s2_score, s2_v = config["slot_2"]
            sb_tk, sb_score, sb_v = config["standby"]

            p1 = prices.get(s1_tk, s1_v * 0.70)
            p2 = prices.get(s2_tk, s2_v * 0.70)
            pb = prices.get(sb_tk, sb_v * 0.70)

            sc1 = KingOfTheHillScore(
                ticker=s1_tk, sector=arch, acceptance_datetime=now_dt,
                price=p1, v_sector=s1_v, margin_of_safety=(s1_v - p1) / s1_v,
                composite_score=s1_score, gate_passed=True, is_self_improving=True
            )
            sc2 = KingOfTheHillScore(
                ticker=s2_tk, sector=arch, acceptance_datetime=now_dt,
                price=p2, v_sector=s2_v, margin_of_safety=(s2_v - p2) / s2_v,
                composite_score=s2_score, gate_passed=True, is_self_improving=True
            )
            scb = KingOfTheHillScore(
                ticker=sb_tk, sector=arch, acceptance_datetime=now_dt,
                price=pb, v_sector=sb_v, margin_of_safety=(sb_v - pb) / sb_v,
                composite_score=sb_score, gate_passed=True, is_self_improving=True
            )

            state.slot_1 = s1_tk
            state.slot_2 = s2_tk
            state.slot_1_score = sc1
            state.slot_2_score = sc2
            state.slot_1_entry_price = p1
            state.slot_2_entry_price = p2
            state.slot_1_v_locked = s1_v
            state.slot_2_v_locked = s2_v
            state.standby_queue = [sb_tk]
            state.standby_scores[sb_tk] = scb

            self.locked_v_sector[s1_tk] = s1_v
            self.locked_v_sector[s2_tk] = s2_v
            self.locked_v_sector[sb_tk] = sb_v
            self.cost_basis[s1_tk] = p1
            self.cost_basis[s2_tk] = p2

    def get_all_active_tickers(self) -> List[str]:
        """Returns the 12 actively held tickers across all 6 sector archetypes."""
        res = []
        for state in self.slots.values():
            if state.slot_1:
                res.append(state.slot_1)
            if state.slot_2:
                res.append(state.slot_2)
        return res

    def re_mark_incumbent(
        self,
        ticker: str,
        live_price: float,
        current_prices: Optional[Dict[str, float]] = None
    ) -> Optional[Dict[str, Any]]:
        """
        [DAILY MARKET MARK — 4:05 PM EST]
        Recomputes live MoS and composite score using today's price vs locked V_sector.
        Triggers FULL_VALUATION_EXIT if Price >= 1.05 * V_locked (MoS exhausted to -5%).
        """
        target_state: Optional[SectorSlotState] = None
        is_slot_1 = False
        for state in self.slots.values():
            if state.slot_1 == ticker:
                target_state = state
                is_slot_1 = True
                break
            elif state.slot_2 == ticker:
                target_state = state
                is_slot_1 = False
                break

        if not target_state:
            return None

        v_locked = self.locked_v_sector.get(ticker, 100.0)
        mos_live = (v_locked - live_price) / v_locked if v_locked > 0 else 0.0

        # Full Valuation Exhaustion Check: Price >= 1.05 * V_locked (MoS <= -5%)
        if live_price >= (1.05 * v_locked):
            # Find first standby in queue whose price does not violate full valuation exhaustion
            standby_promote = None
            prices_map = current_prices or {}
            for cand in target_state.standby_queue:
                cand_v = self.locked_v_sector.get(cand, 100.0)
                cand_px = prices_map.get(cand, 0.0)
                if cand_px <= 0 or cand_px < (1.05 * cand_v):
                    standby_promote = cand
                    break

            if not standby_promote:
                # All standbys are also at/above full valuation exhaustion; vacate slot to cash
                # instead of ping-ponging between two exhausted tickers every tick.
                if is_slot_1:
                    target_state.slot_1 = target_state.slot_2
                    target_state.slot_1_score = target_state.slot_2_score
                    target_state.slot_1_entry_price = target_state.slot_2_entry_price
                    target_state.slot_1_v_locked = target_state.slot_2_v_locked
                    target_state.slot_2 = None
                    target_state.slot_2_score = None
                    target_state.slot_2_entry_price = 0.0
                    target_state.slot_2_v_locked = 0.0
                else:
                    target_state.slot_2 = None
                    target_state.slot_2_score = None
                    target_state.slot_2_entry_price = 0.0
                    target_state.slot_2_v_locked = 0.0
                if ticker not in target_state.standby_queue:
                    target_state.standby_queue.append(ticker)

            sig = {
                "action": "FULL_VALUATION_EXIT",
                "ticker": ticker,
                "sector": target_state.sector,
                "price": live_price,
                "v_locked": v_locked,
                "mos": mos_live,
                "slot_evicted": 1 if is_slot_1 else 2,
                "promoted_ticker": standby_promote,
                "reason": f"Full Valuation Exhaustion: Price ${live_price:.2f} >= 105% of Locked Fair Value (${v_locked:.2f}), MoS {mos_live:.1%}",
            }
            if standby_promote:
                prom_px = prices_map.get(standby_promote, 100.0)
                self.execute_swap(
                    sector=target_state.sector,
                    evicted_ticker=ticker,
                    replacing_ticker=standby_promote,
                    new_score=target_state.standby_scores.get(standby_promote),
                    entry_price=prom_px,
                    v_locked=self.locked_v_sector.get(standby_promote, 100.0),
                )
            return sig

        # Update live score
        curr_score_obj = target_state.slot_1_score if is_slot_1 else target_state.slot_2_score
        if curr_score_obj:
            curr_score_obj.price = live_price
            curr_score_obj.margin_of_safety = mos_live
            curr_score_obj.composite_score = max(10.0, min(100.0, curr_score_obj.composite_score + (mos_live - 0.30) * 20.0))

        # Re-sort Slot 1 and Slot 2 so Slot 1 is always the stronger incumbent
        if target_state.slot_1_score and target_state.slot_2_score:
            if target_state.slot_2_score.composite_score > target_state.slot_1_score.composite_score:
                target_state.slot_1, target_state.slot_2 = target_state.slot_2, target_state.slot_1
                target_state.slot_1_score, target_state.slot_2_score = target_state.slot_2_score, target_state.slot_1_score
                target_state.slot_1_v_locked, target_state.slot_2_v_locked = target_state.slot_2_v_locked, target_state.slot_1_v_locked
                target_state.slot_1_entry_price, target_state.slot_2_entry_price = target_state.slot_2_entry_price, target_state.slot_1_entry_price

        return None

    def re_mark_all(self, current_prices: Dict[str, float]) -> List[Dict[str, Any]]:
        """Re-marks all 12 active incumbents and collects full valuation signals."""
        signals = []
        for ticker in list(self.get_all_active_tickers()):
            px = current_prices.get(ticker)
            if px and px > 0:
                sig = self.re_mark_incumbent(ticker, px, current_prices=current_prices)
                if sig:
                    signals.append(sig)
        return signals

    def register_filing(
        self,
        metrics: SECXBRLPointInTimeMetrics,
        current_price: float,
        filing_date: date,
        prior_metrics: Optional[SECXBRLPointInTimeMetrics] = None,
        yield_aaa: float = 0.045,
    ) -> Dict[str, Any]:
        """Registers filing and schedules post T+3 settlement evaluation."""
        arch = SectorRouter.resolve_archetype(metrics.ticker)
        score = KingOfTheHillScorer.evaluate_metrics(
            metrics=metrics,
            current_price=current_price,
            archetype=arch,
            prior_metrics=prior_metrics,
            yield_aaa=yield_aaa,
            is_held_incumbent=(metrics.ticker in self.get_all_active_tickers())
        )
        settlement_date = filing_date + timedelta(days=4)  # ~3 trading days post-filing

        rec = {
            "ticker": metrics.ticker,
            "sector": arch,
            "metrics": metrics,
            "prior_metrics": prior_metrics,
            "current_price": current_price,
            "filing_date": filing_date,
            "settlement_date": settlement_date,
            "score": score,
            "yield_aaa": yield_aaa,
        }
        self.pending_filings.append(rec)
        return rec

    def evaluate_pending_filings(
        self,
        current_date: date,
        current_prices: Dict[str, float]
    ) -> List[Dict[str, Any]]:
        """
        [EVENT-DRIVEN EVALUATION POST T+3]
        Branch A: Challenger files -> swap if Gate PASS, Self-Improving, and C_c >= C_slot2 + 5.0
        Branch B: Incumbent files -> hard eviction if veto/insolvent/div cut/V<cost, soft swap if C_h <= C_s* - 5.0
        """
        signals = []
        remaining_pending = []

        for rec in self.pending_filings:
            if current_date < rec["settlement_date"]:
                remaining_pending.append(rec)
                continue

            ticker = rec["ticker"]
            arch = rec["sector"]
            score = rec["score"]
            price = current_prices.get(ticker, rec["current_price"])
            slot_state = self.slots[arch]

            is_incumbent = (ticker == slot_state.slot_1 or ticker == slot_state.slot_2)

            if not is_incumbent:
                # ── BRANCH A: NON-HELD CHALLENGER FILES ────────────────────────
                if not score.gate_passed:
                    continue  # Disqualified
                if not score.is_self_improving:
                    continue  # Failed hard self-improvement rule

                # Cross-Sectional Ranking against Sector Peers
                peers = [score]
                if slot_state.slot_1_score:
                    peers.append(slot_state.slot_1_score)
                if slot_state.slot_2_score:
                    peers.append(slot_state.slot_2_score)
                for sb_sc in slot_state.standby_scores.values():
                    peers.append(sb_sc)

                KingOfTheHillScorer.rank_peers_and_compute_composites(peers)

                slot_2_score = slot_state.slot_2_score.composite_score if slot_state.slot_2_score else 0.0
                hurdle = slot_2_score + self.hysteresis_hurdle

                if score.composite_score >= hurdle:
                    evicted = slot_state.slot_2
                    signals.append({
                        "action": "SWAP_SLOT_2",
                        "branch": "BRANCH_A",
                        "sector": arch,
                        "evicted_ticker": evicted,
                        "evicted_score": slot_2_score,
                        "replacing_ticker": ticker,
                        "replacing_score": score.composite_score,
                        "hurdle_cleared": score.composite_score - slot_2_score,
                        "reason": f"Branch A: Challenger {ticker} (Score {score.composite_score:.1f}) beat Slot 2 {evicted} (Score {slot_2_score:.1f}) by >= {self.hysteresis_hurdle:.1f} pts",
                    })

                    self.execute_swap(
                        sector=arch,
                        evicted_ticker=evicted,
                        replacing_ticker=ticker,
                        new_score=score,
                        entry_price=price,
                        v_locked=score.v_sector
                    )
                else:
                    if ticker not in slot_state.standby_queue:
                        slot_state.standby_queue.append(ticker)
                        slot_state.standby_scores[ticker] = score
            else:
                # ── BRANCH B: INCUMBENT FILES ──────────────────────────────────
                cost = self.cost_basis.get(ticker, price)
                div_cut = False
                metrics = rec["metrics"]
                if len(metrics.annual_dividend_history) >= 2:
                    if metrics.annual_dividend_history[-1] < (0.80 * metrics.annual_dividend_history[-2]):
                        div_cut = True

                hard_evict = (
                    (not score.penn_central_passed) or
                    (not score.solvency_passed) or
                    div_cut or
                    (score.v_sector < cost and cost > 0)
                )

                s_star = slot_state.standby_queue[0] if slot_state.standby_queue else None

                if hard_evict:
                    reason_items = score.gate_failures.copy()
                    if div_cut:
                        reason_items.append("Dividend cut >= 20%")
                    if score.v_sector < cost:
                        reason_items.append(f"Fair Value ${score.v_sector:.2f} < Cost ${cost:.2f}")

                    signals.append({
                        "action": "HARD_EVICTION",
                        "branch": "BRANCH_B",
                        "sector": arch,
                        "evicted_ticker": ticker,
                        "promoted_ticker": s_star,
                        "reason": f"Branch B Hard Eviction: {', '.join(reason_items)}",
                    })
                    if s_star:
                        self.execute_swap(
                            sector=arch,
                            evicted_ticker=ticker,
                            replacing_ticker=s_star,
                            new_score=slot_state.standby_scores.get(s_star),
                            entry_price=current_prices.get(s_star, 100.0),
                            v_locked=self.locked_v_sector.get(s_star, 100.0)
                        )
                else:
                    peers = [score]
                    for sb_sc in slot_state.standby_scores.values():
                        peers.append(sb_sc)
                    KingOfTheHillScorer.rank_peers_and_compute_composites(peers)

                    standby_score = slot_state.standby_scores[s_star].composite_score if (s_star and s_star in slot_state.standby_scores) else 0.0
                    if s_star and (score.composite_score <= standby_score - self.hysteresis_hurdle):
                        signals.append({
                            "action": "SOFT_SWAP",
                            "branch": "BRANCH_B",
                            "sector": arch,
                            "evicted_ticker": ticker,
                            "evicted_score": score.composite_score,
                            "promoted_ticker": s_star,
                            "promoted_score": standby_score,
                            "reason": f"Branch B Soft Swap: Incumbent {ticker} (Score {score.composite_score:.1f}) dropped >= {self.hysteresis_hurdle:.1f} pts below Standby #1 {s_star} (Score {standby_score:.1f})",
                        })
                        self.execute_swap(
                            sector=arch,
                            evicted_ticker=ticker,
                            replacing_ticker=s_star,
                            new_score=slot_state.standby_scores.get(s_star),
                            entry_price=current_prices.get(s_star, 100.0),
                            v_locked=self.locked_v_sector.get(s_star, 100.0)
                        )

        self.pending_filings = remaining_pending
        return signals

    def execute_swap(
        self,
        sector: SectorArchetype,
        evicted_ticker: str,
        replacing_ticker: str,
        new_score: Optional[KingOfTheHillScore] = None,
        entry_price: float = 0.0,
        v_locked: float = 0.0,
    ):
        """
        Executes closed-loop slot swap:
        100% of liquidation proceeds from evicted incumbent go directly into replacing challenger.
        """
        state = self.slots[sector]

        if state.slot_2 == evicted_ticker:
            state.slot_2 = replacing_ticker
            state.slot_2_score = new_score
            state.slot_2_entry_price = entry_price
            state.slot_2_v_locked = v_locked
        elif state.slot_1 == evicted_ticker:
            state.slot_1 = replacing_ticker
            state.slot_1_score = new_score
            state.slot_1_entry_price = entry_price
            state.slot_1_v_locked = v_locked

        self.locked_v_sector[replacing_ticker] = v_locked if v_locked > 0 else self.locked_v_sector.get(replacing_ticker, 100.0)
        self.cost_basis[replacing_ticker] = entry_price

        # Put evicted incumbent at head of standby queue (guard against empty slot swap)
        if replacing_ticker in state.standby_queue:
            state.standby_queue.remove(replacing_ticker)
        if evicted_ticker:
            if evicted_ticker in state.standby_queue:
                state.standby_queue.remove(evicted_ticker)
            state.standby_queue.insert(0, evicted_ticker)

        # Re-sort Slot 1 and Slot 2
        if state.slot_1_score and state.slot_2_score:
            if state.slot_2_score.composite_score > state.slot_1_score.composite_score:
                state.slot_1, state.slot_2 = state.slot_2, state.slot_1
                state.slot_1_score, state.slot_2_score = state.slot_2_score, state.slot_1_score
                state.slot_1_v_locked, state.slot_2_v_locked = state.slot_2_v_locked, state.slot_1_v_locked
                state.slot_1_entry_price, state.slot_2_entry_price = state.slot_2_entry_price, state.slot_1_entry_price

    def evaluate_quarterly_drift(
        self,
        current_date: date,
        slot_values: Dict[str, float],
        total_equity: float
    ) -> List[Dict[str, Any]]:
        """
        [QUARTERLY DRIFT REBALANCE]
        Evaluates drift on 1st trading days of Mar/Jun/Sep/Dec.
        Enforces [6.67%, 10.00%] bounds around target 8.333% (1/12).
        """
        quarterly_months = {3, 6, 9, 12}
        if current_date.month not in quarterly_months or current_date.day > 5:
            return []

        if self.last_drift_rebalance_month == current_date.month:
            return []

        signals = []
        target_val = total_equity * self.target_slot_weight

        for ticker in self.get_all_active_tickers():
            val = slot_values.get(ticker, target_val)
            weight = val / total_equity if total_equity > 0 else 0.0

            if weight > self.drift_upper_bound:
                trim_dollar = val - target_val
                signals.append({
                    "action": "TRIM_WINNER",
                    "ticker": ticker,
                    "current_weight": weight,
                    "target_weight": self.target_slot_weight,
                    "dollar_delta": -trim_dollar,
                    "reason": f"Quarterly Drift Rebalance: Weight {weight:.2%} > 10.00% upper bound (trim ${trim_dollar:,.2f})",
                })
            elif weight < self.drift_lower_bound:
                topup_dollar = target_val - val
                signals.append({
                    "action": "TOPUP_LOSER",
                    "ticker": ticker,
                    "current_weight": weight,
                    "target_weight": self.target_slot_weight,
                    "dollar_delta": topup_dollar,
                    "reason": f"Quarterly Drift Rebalance: Weight {weight:.2%} < 6.67% lower bound (top up ${topup_dollar:,.2f})",
                })

        self.last_drift_rebalance_month = current_date.month
        return signals

    def get_portfolio_summary(self) -> Dict[str, Any]:
        """Provides full inspection summary of the 12 slots and 6 standbys."""
        summary = {}
        for arch, state in self.slots.items():
            summary[arch.value] = {
                "slot_1": {
                    "ticker": state.slot_1,
                    "score": state.slot_1_score.composite_score if state.slot_1_score else None,
                    "entry_price": state.slot_1_entry_price,
                    "v_locked": state.slot_1_v_locked,
                },
                "slot_2": {
                    "ticker": state.slot_2,
                    "score": state.slot_2_score.composite_score if state.slot_2_score else None,
                    "entry_price": state.slot_2_entry_price,
                    "v_locked": state.slot_2_v_locked,
                },
                "standby_queue": state.standby_queue,
            }
        return summary



# ─────────────────────────────────────────────────────────────────────────────
# 8. SEC EDGAR Point-In-Time (PIT) Adapter
# ─────────────────────────────────────────────────────────────────────────────

class SecEdgarPointInTimeAdapter:
    """
    Directly extracts SECXBRLPointInTimeMetrics from SEC EDGAR XBRL company facts
    and submissions metadata, rigorously enforcing acceptanceDateTime PIT rules.
    """

    # US-GAAP XBRL Concepts Mapping
    CONCEPTS_MAP = {
        "revenue": [
            "Revenues",
            "SalesRevenueNet",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "TotalRevenuesAndOtherIncome"
        ],
        "current_assets": ["AssetsCurrent"],
        "current_liabilities": ["LiabilitiesCurrent"],
        "long_term_debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
        "total_liabilities": ["Liabilities"],
        "preferred_stock": ["PreferredStockValue", "PreferredStockValueOutstanding"],
        "stockholders_equity": [
            "StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
        ],
        "goodwill": ["Goodwill"],
        "intangibles": [
            "IntangibleAssetsNetExcludingGoodwill",
            "FiniteLivedIntangibleAssetsNet"
        ],
        "diluted_shares": [
            "WeightedAverageNumberOfDilutedSharesOutstanding",
            "CommonStockSharesOutstanding"
        ],
        "diluted_eps": [
            "EarningsPerShareDiluted",
            "IncomeLossFromContinuingOperationsPerDilutedShare"
        ],
        "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
        "capex": [
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets"
        ],
        "dividends": [
            "PaymentsOfDividendsCommonStock",
            "PaymentsOfDividends"
        ],
        "ebit": ["OperatingIncomeLoss"],
        "interest_expense": ["InterestExpense", "InterestAndDebtExpense"],
        "pretax_income": [
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"
        ],
        "cash_taxes_paid": ["IncomeTaxesPaidNet"],
        "cash_and_equiv": ["CashAndCashEquivalentsAtCarryingValue"],
        "marketable_sec": ["MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesCurrent"],
        "accounts_receivable": ["AccountsReceivableNetCurrent"],
        "inventory": ["InventoryNet"],
        "operating_leases": ["OperatingLeaseLiabilityNoncurrent", "OperatingLeaseLiability"],
        "rd_expense": [
            "ResearchAndDevelopmentExpense",
            "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"
        ],
        "sbc": [
            "ShareBasedCompensation",
            "AllocatedShareBasedCompensationExpense"
        ],
        "total_assets": ["Assets"],
        "depreciation_amort": [
            "DepreciationDepletionAndAmortization",
            "DepreciationAndAmortization"
        ],
        "accumulated_deprec": [
            "AccumulatedDepreciationDepletionAndAmortizationPropertyPlantAndEquipment"
        ],
        "property_sales_gains": [
            "GainLossOnSaleOfProperties",
            "GainLossOnDispositionOfAssets"
        ],
        "aro": [
            "AssetRetirementObligation",
            "EnvironmentalCostsRecognized"
        ],
        "bank_loan_losses": [
            "ProvisionForLoanAndLeaseLosses",
            "ProvisionForCreditLosses"
        ],
    }

    @classmethod
    def extract_point_in_time_metrics(
        cls,
        ticker: str,
        as_of_datetime: Optional[datetime] = None
    ) -> Optional[SECXBRLPointInTimeMetrics]:
        """
        Extracts Point-in-Time metrics from SEC EDGAR facts and submissions.
        Ensures NO metric after as_of_datetime is visible.
        """
        # Try importing SecEdgarFetcher from stock-alchemist or mounted container path
        SecEdgarFetcher = None
        candidate_roots = [
            "/stock-alchemist/src",
            "/repos/stock-alchemist/src",
            "e:/repos/stock-alchemist/src",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "stock-alchemist", "src"),
        ]
        for path in candidate_roots:
            if os.path.exists(path) and path not in sys.path:
                sys.path.insert(0, path)

        try:
            from fundamental_analysis.sec_edgar_fetcher import SecEdgarFetcher as S_Fetcher
            SecEdgarFetcher = S_Fetcher
        except ImportError:
            # Load sec_edgar_fetcher.py directly to avoid pulling unrelated stock-alchemist package imports
            import importlib.util
            for root in candidate_roots:
                fetcher_file = os.path.join(root, "fundamental_analysis", "sec_edgar_fetcher.py")
                if os.path.isfile(fetcher_file):
                    try:
                        spec = importlib.util.spec_from_file_location("_gotti_sec_edgar_fetcher", fetcher_file)
                        if spec and spec.loader:
                            mod = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(mod)
                            SecEdgarFetcher = getattr(mod, "SecEdgarFetcher", None)
                            if SecEdgarFetcher:
                                break
                    except Exception as load_err:
                        logger.warning(f"Failed loading SecEdgarFetcher from {fetcher_file}: {load_err}")

        if not SecEdgarFetcher:
            logger.warning("SecEdgarFetcher not found on path — returning synthesized PIT baseline")
            return None

        ticker_clean = ticker.strip().upper()
        cik = SecEdgarFetcher.get_cik(ticker_clean)
        if not cik:
            logger.warning(f"CIK not found for {ticker_clean}")
            return None

        # Fetch submissions and facts
        submissions = SecEdgarFetcher.fetch_submissions(ticker_clean)
        facts = SecEdgarFetcher.fetch_company_facts(ticker_clean)
        if not facts:
            return None

        # Build accession to acceptanceDateTime map
        recent = submissions.get("filings", {}).get("recent", {})
        acc_nums = recent.get("accessionNumber", [])
        accept_times = recent.get("acceptanceDateTime", [])
        forms = recent.get("form", [])
        report_dates = recent.get("reportDate", [])

        acc_to_meta = {}
        for i in range(len(acc_nums)):
            accn = acc_nums[i]
            acc_to_meta[accn] = {
                "acceptanceDateTime": accept_times[i] if i < len(accept_times) else "",
                "form": forms[i] if i < len(forms) else "",
                "reportDate": report_dates[i] if i < len(report_dates) else "",
            }

        # Filter facts by acceptanceDateTime <= as_of_datetime
        gaap = facts.get("facts", {}).get("us-gaap", {})

        def get_series(concepts: List[str], form_type: Optional[str] = "10-K") -> pd.Series:
            for c in concepts:
                if c in gaap:
                    units_dict = gaap[c].get("units", {})
                    # Prefer USD, USD/shares, shares, pure
                    unit_list = []
                    for u in ["USD", "USD/shares", "shares", "pure"]:
                        if u in units_dict:
                            unit_list = units_dict[u]
                            break
                    if not unit_list and units_dict:
                        unit_list = next(iter(units_dict.values()))

                    records = []
                    for row in unit_list:
                        row_form = row.get("form", "")
                        if form_type and row_form != form_type:
                            continue
                        accn = row.get("accn", "")
                        meta = acc_to_meta.get(accn, {})
                        accept_str = meta.get("acceptanceDateTime") or row.get("filed", "")
                        if accept_str:
                            try:
                                if "T" in accept_str:
                                    dt = datetime.fromisoformat(accept_str.replace("Z", "+00:00"))
                                else:
                                    dt = datetime.strptime(accept_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                            except Exception:
                                dt = datetime.now(timezone.utc)
                        else:
                            dt = datetime.now(timezone.utc)

                        # Enforce PIT constraint
                        if as_of_datetime and dt > as_of_datetime:
                            continue

                        val = row.get("val")
                        end = row.get("end")
                        if end and val is not None:
                            records.append({
                                "end": end,
                                "val": float(val),
                                "acceptance": dt,
                                "accn": accn,
                            })

                    if records:
                        df = pd.DataFrame(records).sort_values(by=["end", "acceptance"]).drop_duplicates(subset=["end"], keep="last")
                        s = pd.Series(df["val"].values, index=pd.to_datetime(df["end"]))
                        return s.sort_index()

            return pd.Series(dtype=float)

        # Balance sheet metrics (Point-in-Time, form_type=None accepts latest 10-Q or 10-K)
        ca_s = get_series(cls.CONCEPTS_MAP["current_assets"], form_type=None)
        cl_s = get_series(cls.CONCEPTS_MAP["current_liabilities"], form_type=None)
        ltd_s = get_series(cls.CONCEPTS_MAP["long_term_debt"], form_type=None)
        tl_s = get_series(cls.CONCEPTS_MAP["total_liabilities"], form_type=None)
        ps_s = get_series(cls.CONCEPTS_MAP["preferred_stock"], form_type=None)
        eq_s = get_series(cls.CONCEPTS_MAP["stockholders_equity"], form_type=None)
        gw_s = get_series(cls.CONCEPTS_MAP["goodwill"], form_type=None)
        int_s = get_series(cls.CONCEPTS_MAP["intangibles"], form_type=None)
        shares_s = get_series(cls.CONCEPTS_MAP["diluted_shares"], form_type=None)
        cash_s = get_series(cls.CONCEPTS_MAP["cash_and_equiv"], form_type=None)
        mkt_sec_s = get_series(cls.CONCEPTS_MAP["marketable_sec"], form_type=None)
        ar_s = get_series(cls.CONCEPTS_MAP["accounts_receivable"], form_type=None)
        inv_s = get_series(cls.CONCEPTS_MAP["inventory"], form_type=None)
        leases_s = get_series(cls.CONCEPTS_MAP["operating_leases"], form_type=None)
        assets_s = get_series(cls.CONCEPTS_MAP["total_assets"], form_type=None)
        accum_deprec_s = get_series(cls.CONCEPTS_MAP["accumulated_deprec"], form_type=None)
        aro_s = get_series(cls.CONCEPTS_MAP["aro"], form_type=None)

        # Annual metrics & multi-year histories (form_type="10-K")
        rev_s = get_series(cls.CONCEPTS_MAP["revenue"], form_type="10-K")
        eps_s = get_series(cls.CONCEPTS_MAP["diluted_eps"], form_type="10-K")
        cfo_s = get_series(cls.CONCEPTS_MAP["operating_cash_flow"], form_type="10-K")
        capex_s = get_series(cls.CONCEPTS_MAP["capex"], form_type="10-K")
        div_s = get_series(cls.CONCEPTS_MAP["dividends"], form_type="10-K")
        ebit_s = get_series(cls.CONCEPTS_MAP["ebit"], form_type="10-K")
        interest_s = get_series(cls.CONCEPTS_MAP["interest_expense"], form_type="10-K")
        pretax_s = get_series(cls.CONCEPTS_MAP["pretax_income"], form_type="10-K")
        taxes_s = get_series(cls.CONCEPTS_MAP["cash_taxes_paid"], form_type="10-K")
        rd_s = get_series(cls.CONCEPTS_MAP["rd_expense"], form_type="10-K")
        sbc_s = get_series(cls.CONCEPTS_MAP["sbc"], form_type="10-K")
        da_s = get_series(cls.CONCEPTS_MAP["depreciation_amort"], form_type="10-K")
        prop_sales_s = get_series(cls.CONCEPTS_MAP["property_sales_gains"], form_type="10-K")
        loan_loss_s = get_series(cls.CONCEPTS_MAP["bank_loan_losses"], form_type="10-K")

        def latest(s: pd.Series, default: float = 0.0) -> float:
            return float(s.iloc[-1]) if not s.empty else default

        acceptance_now = as_of_datetime or datetime.now(timezone.utc)

        return SECXBRLPointInTimeMetrics(
            ticker=ticker_clean,
            cik=cik,
            acceptance_datetime=acceptance_now,
            filing_form="10-K",
            period_end_date=str(eps_s.index[-1].date()) if not eps_s.empty else "",
            accession_number="",
            revenue_ttm=latest(rev_s),
            current_assets=latest(ca_s),
            current_liabilities=latest(cl_s),
            long_term_debt=latest(ltd_s),
            total_liabilities=latest(tl_s, latest(assets_s) - latest(eq_s)),
            preferred_stock=latest(ps_s),
            stockholders_equity=latest(eq_s),
            goodwill=latest(gw_s),
            intangibles_excluding_goodwill=latest(int_s),
            diluted_shares=latest(shares_s, 1.0),
            diluted_eps=latest(eps_s),
            operating_cash_flow_ttm=latest(cfo_s),
            capex_ttm=latest(capex_s),
            cash_dividends_paid=latest(div_s),
            ebit_ttm=latest(ebit_s),
            interest_expense_ttm=latest(interest_s),
            pretax_income_ttm=latest(pretax_s),
            cash_taxes_paid_ttm=latest(taxes_s),
            cash_and_equivalents=latest(cash_s),
            marketable_securities=latest(mkt_sec_s),
            accounts_receivable=latest(ar_s),
            inventory=latest(inv_s),
            operating_lease_liability=latest(leases_s),
            annual_eps_history=eps_s.tolist(),
            annual_dividend_history=div_s.tolist(),
            annual_cfo_history=cfo_s.tolist(),
            annual_net_income_history=(eps_s * shares_s).dropna().tolist() if not (eps_s.empty or shares_s.empty) else [],
            annual_diluted_shares_history=shares_s.tolist(),
            annual_revenue_history=rev_s.tolist(),
            annual_inventory_history=inv_s.tolist(),
            annual_rd_history=rd_s.tolist(),
            share_based_compensation_ttm=latest(sbc_s),
            total_assets=latest(assets_s),
            depreciation_and_amortization_ttm=latest(da_s),
            accumulated_depreciation=latest(accum_deprec_s),
            property_sales_gains_ttm=latest(prop_sales_s),
            maintenance_capex_ttm=latest(capex_s) * 0.70,
            straight_line_rent_ttm=0.0,
            ebitda_ttm=latest(ebit_s) + latest(da_s),
            tangible_common_equity=latest(eq_s) - latest(ps_s) - latest(gw_s) - latest(int_s),
            loan_loss_provisions_ttm=latest(loan_loss_s),
            pre_provision_net_revenue_ttm=latest(ebit_s) + latest(loan_loss_s),
            asset_retirement_obligations=latest(aro_s),
        )

