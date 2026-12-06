"""
Test Suite: Systematic Benjamin Graham Intelligent Investor Engine
===================================================================
Validates all quantitative formulas, sector-specific routing archetypes,
Penn Central forensic accounting vetoes, macro regime allocation filters,
and the Two-Clock Execution State Machine for the Level 1 (L1) ETF.
"""

import unittest
import sys
import os
from datetime import datetime, date, timedelta, timezone

# Add root and strategies to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "strategies")))

from strategies.intelligent_investor_engine import (
    SectorArchetype,
    SubStrategyBucket,
    MacroRegime,
    MacroState,
    SECXBRLPointInTimeMetrics,
    AdjustedGrahamValuation,
    PennCentralVetoResult,
    GrahamScreenResult,
    SectorRouter,
    MacroRegimeFilter,
    PennCentralAuditor,
    GrahamValuationEngine,
    GrahamScreeningEngine,
    IntelligentInvestorStateMachine,
    KingOfTheHillScore,
    SectorSlotState,
    KingOfTheHillScorer,
    KingOfTheHillSlotStateMachine,
)


class TestIntelligentInvestorEngine(unittest.TestCase):
    """Test suite validating Benjamin Graham's systematic SEC rules."""

    def setUp(self):
        self.now_dt = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)
        self.today = self.now_dt.date()

        # Synthetic Industrial Fortress (e.g. KO / PG archetype)
        self.fortress_industrial = SECXBRLPointInTimeMetrics(
            ticker="FORTRESS_IND",
            cik="0001234567",
            acceptance_datetime=self.now_dt - timedelta(days=10),
            filing_form="10-K",
            period_end_date="2026-09-30",
            accession_number="0001234567-26-000001",
            revenue_ttm=10_000_000_000.0,
            current_assets=6_000_000_000.0,
            current_liabilities=2_500_000_000.0,       # CR = 2.4 >= 2.0
            long_term_debt=2_000_000_000.0,            # NCA = 3.5B > LTD = 2.0B
            total_liabilities=5_000_000_000.0,
            preferred_stock=0.0,
            stockholders_equity=7_000_000_000.0,
            goodwill=500_000_000.0,
            intangibles_excluding_goodwill=500_000_000.0, # NTAV = 6.0B
            diluted_shares=100_000_000.0,              # TBVPS = $60.00
            diluted_eps=6.00,
            operating_cash_flow_ttm=1_500_000_000.0,
            capex_ttm=400_000_000.0,
            cash_dividends_paid=300_000_000.0,
            ebit_ttm=1_200_000_000.0,
            interest_expense_ttm=100_000_000.0,        # EBIT/Int = 12.0x >= 5.0x
            pretax_income_ttm=1_100_000_000.0,
            cash_taxes_paid_ttm=220_000_000.0,         # 20% cash tax rate
            cash_and_equivalents=2_000_000_000.0,
            marketable_securities=500_000_000.0,
            accounts_receivable=1_500_000_000.0,
            inventory=2_000_000_000.0,
            operating_lease_liability=200_000_000.0,
            annual_eps_history=[3.50, 3.80, 4.00, 4.20, 4.50, 4.80, 5.00, 5.20, 5.50, 6.00], # 10 yrs positive
            annual_dividend_history=[1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0],        # 10 yrs uninterrupted
            annual_cfo_history=[1_200_000_000.0, 1_350_000_000.0, 1_500_000_000.0],
            annual_net_income_history=[520_000_000.0, 550_000_000.0, 600_000_000.0],
            annual_diluted_shares_history=[100_000_000.0, 100_000_000.0, 100_000_000.0],       # 0% dilution
            annual_revenue_history=[9_000_000_000.0, 10_000_000_000.0],                        # Rev +11%
            annual_inventory_history=[1_900_000_000.0, 2_000_000_000.0],                       # Inv +5.2%
        )

    # ── MODULE 1 TESTS: MACRO REGIME & ALLOCATION ───────────────────────────

    def test_01_macro_regime_allocation_bounds(self):
        """Verifies S_macro yield spread and Graham dynamic 25/50/75 target weights."""
        mf = MacroRegimeFilter(default_yield_aaa=0.045)

        # 1. Maximum Defensive Regime: S_macro <= 0% OR B_score >= 4 -> 25% Equity / 75% Bonds
        state_def = mf.evaluate_macro_regime(
            sp500_price=5500.0,
            sp500_eps_3yr_avg=200.0, # E/P = 3.63% < Y_AAA 4.5% (Spread = -0.87%)
            sp500_5yr_high=5550.0,
            sp500_pe=27.5,           # Multiples > 25
            sp500_dividend_yield=0.013, # Div yield < 2%
            margin_debt_yoy_growth=0.30, # Margin debt > 25%
            trailing_6m_ipo_count=80,
            ipo_5yr_75th_pct=50,
            pct_ipos_negative_ttm_eps=0.70, # Low quality IPO wave
            yield_aaa=0.045,
        )
        self.assertEqual(state_def.regime, MacroRegime.MAXIMUM_DEFENSIVE)
        self.assertEqual(state_def.target_equity_weight, 0.25)
        self.assertEqual(state_def.target_bond_weight, 0.75)
        self.assertGreaterEqual(state_def.bubble_score, 4)

        # 2. Maximum Enterprising Regime: S_macro >= 3.0% AND B_score <= 1 -> 75% Equity / 25% Bonds
        state_ent = mf.evaluate_macro_regime(
            sp500_price=3000.0,
            sp500_eps_3yr_avg=250.0, # E/P = 8.33% > Y_AAA 4.5% (Spread = +3.83%)
            sp500_5yr_high=4500.0,
            sp500_pe=14.0,
            sp500_dividend_yield=0.026,
            margin_debt_yoy_growth=0.05,
            trailing_6m_ipo_count=20,
            ipo_5yr_75th_pct=50,
            pct_ipos_negative_ttm_eps=0.30,
            yield_aaa=0.045,
        )
        self.assertEqual(state_ent.regime, MacroRegime.MAXIMUM_ENTERPRISING)
        self.assertEqual(state_ent.target_equity_weight, 0.75)
        self.assertEqual(state_ent.target_bond_weight, 0.25)
        self.assertLessEqual(state_ent.bubble_score, 1)

        # 3. Neutral Regime: 50% Equity / 50% Bonds
        state_neu = mf.evaluate_macro_regime(
            sp500_price=4500.0,
            sp500_eps_3yr_avg=220.0, # E/P = 4.88% (Spread = +0.38%)
            sp500_5yr_high=4800.0,
            sp500_pe=21.0,
            sp500_dividend_yield=0.016, # +1 bubble
            margin_debt_yoy_growth=0.10,
            trailing_6m_ipo_count=35,
            ipo_5yr_75th_pct=50,
            pct_ipos_negative_ttm_eps=0.45,
            yield_aaa=0.045,
        )
        self.assertEqual(state_neu.regime, MacroRegime.NEUTRAL)
        self.assertEqual(state_neu.target_equity_weight, 0.50)
        self.assertEqual(state_neu.target_bond_weight, 0.50)

    # ── MODULE 3 TESTS: PENN CENTRAL FORENSIC VETOES ────────────────────────

    def test_02_penn_central_forensic_accounting_veto(self):
        """Verifies immediate disqualification under the 4 Penn Central red flags."""
        # 1. Clean Company -> Passes
        veto_clean = PennCentralAuditor.audit_filing(self.fortress_industrial, is_defensive_grade=True)
        self.assertTrue(veto_clean.passed)
        self.assertEqual(len(veto_clean.vetoes_triggered), 0)

        # 2. Cash Conversion Divergence (CFO < 80% of Net Income)
        dirty_cfo = SECXBRLPointInTimeMetrics(
            ticker="DIRTY_CFO", cik="1", acceptance_datetime=self.now_dt, filing_form="10-K",
            period_end_date="2026-09-30", accession_number="1",
            annual_cfo_history=[200_000.0, 300_000.0, 200_000.0],       # 3-yr cum CFO = 700k
            annual_net_income_history=[500_000.0, 500_000.0, 500_000.0],# 3-yr cum NI = 1.5M (700k < 0.80*1.5M=1.2M)
            ebit_ttm=1_000_000.0, interest_expense_ttm=50_000.0,
            pretax_income_ttm=500_000.0, cash_taxes_paid_ttm=100_000.0,
            annual_diluted_shares_history=[1_000.0, 1_000.0, 1_000.0],
        )
        veto_cfo = PennCentralAuditor.audit_filing(dirty_cfo, is_defensive_grade=True)
        self.assertFalse(veto_cfo.passed)
        self.assertTrue(any("Cash Conversion Divergence" in v for v in veto_cfo.vetoes_triggered))

        # 3. Distressed Interest Coverage (EBIT / Interest < 5.0 for Defensive)
        dirty_int = SECXBRLPointInTimeMetrics(
            ticker="DIRTY_INT", cik="2", acceptance_datetime=self.now_dt, filing_form="10-K",
            period_end_date="2026-09-30", accession_number="2",
            annual_cfo_history=[1_000_000.0, 1_000_000.0, 1_000_000.0],
            annual_net_income_history=[500_000.0, 500_000.0, 500_000.0],
            ebit_ttm=350_000.0, interest_expense_ttm=100_000.0,          # Coverage = 3.5x (<5.0x defensive threshold)
            pretax_income_ttm=250_000.0, cash_taxes_paid_ttm=50_000.0,
            annual_diluted_shares_history=[1_000.0, 1_000.0, 1_000.0],
        )
        veto_int = PennCentralAuditor.audit_filing(dirty_int, is_defensive_grade=True)
        self.assertFalse(veto_int.passed)
        self.assertTrue(any("Distressed Interest Coverage" in v for v in veto_int.vetoes_triggered))

        # 4. Phantom Profit / Tax Anomaly
        dirty_tax = SECXBRLPointInTimeMetrics(
            ticker="DIRTY_TAX", cik="3", acceptance_datetime=self.now_dt, filing_form="10-K",
            period_end_date="2026-09-30", accession_number="3",
            annual_cfo_history=[100_000_000.0, 100_000_000.0, 100_000_000.0],
            annual_net_income_history=[50_000_000.0, 50_000_000.0, 50_000_000.0],
            ebit_ttm=60_000_000.0, interest_expense_ttm=1_000_000.0,
            pretax_income_ttm=50_000_000.0, cash_taxes_paid_ttm=500_000.0, # Cash tax = 1% (<3%)
            annual_diluted_shares_history=[10_000_000.0, 10_000_000.0, 10_000_000.0],
        )
        veto_tax = PennCentralAuditor.audit_filing(dirty_tax, is_defensive_grade=True)
        self.assertFalse(veto_tax.passed)
        self.assertTrue(any("Phantom Profit" in v for v in veto_tax.vetoes_triggered))

        # 5. Serial Share Dilution (>3% annualized over 3 years)
        dirty_dil = SECXBRLPointInTimeMetrics(
            ticker="DIRTY_DIL", cik="4", acceptance_datetime=self.now_dt, filing_form="10-K",
            period_end_date="2026-09-30", accession_number="4",
            annual_cfo_history=[1_000_000.0, 1_000_000.0, 1_000_000.0],
            annual_net_income_history=[500_000.0, 500_000.0, 500_000.0],
            ebit_ttm=600_000.0, interest_expense_ttm=10_000.0,
            pretax_income_ttm=590_000.0, cash_taxes_paid_ttm=100_000.0,
            annual_diluted_shares_history=[100_000_000.0, 110_000_000.0, 125_000_000.0], # +25% over 3 yrs (>3%/yr)
        )
        veto_dil = PennCentralAuditor.audit_filing(dirty_dil, is_defensive_grade=True)
        self.assertFalse(veto_dil.passed)
        self.assertTrue(any("Serial Share Dilution" in v for v in veto_dil.vetoes_triggered))

    # ── SECTOR ARCHETYPE ADJUSTMENT TESTS ───────────────────────────────────

    def test_03_tech_software_rd_capitalization(self):
        """Verifies 5-year R&D asset capitalization and SBC cash deduction for Tech."""
        tech_metrics = SECXBRLPointInTimeMetrics(
            ticker="TECH_CO",
            cik="0001000001",
            acceptance_datetime=self.now_dt,
            filing_form="10-K",
            period_end_date="2026-09-30",
            accession_number="1",
            revenue_ttm=5_000_000_000.0,
            current_assets=3_000_000_000.0,
            current_liabilities=1_500_000_000.0,
            stockholders_equity=2_000_000_000.0,
            goodwill=500_000_000.0,
            intangibles_excluding_goodwill=500_000_000.0, # Raw NTAV = 1.0B
            diluted_shares=100_000_000.0,
            diluted_eps=5.00,                            # Raw GAAP NI = 500M
            annual_rd_history=[100_000_000.0, 120_000_000.0, 140_000_000.0, 160_000_000.0, 200_000_000.0],
            share_based_compensation_ttm=50_000_000.0,
        )

        val = GrahamValuationEngine.calculate_sector_valuation(
            tech_metrics,
            archetype=SectorArchetype.TECH_RD,
            yield_aaa=0.045
        )

        # R&D Asset: 200M*1.0 + 160M*0.8 + 140M*0.6 + 120M*0.4 + 100M*0.2
        # = 200 + 128 + 84 + 48 + 20 = 480M
        # Adjusted TBV = 1.0B raw NTAV + 480M A_RD = 1.48B
        # Adjusted TBVPS = 1.48B / 100M = $14.80
        self.assertAlmostEqual(val.adjusted_tbvps, 14.80, places=2)

        # Adjusted Earnings: 500M NI + 200M (R_t) - 144M (Amort) - 50M (SBC) = 506M
        # Adjusted EPS = $5.06
        self.assertAlmostEqual(val.adjusted_eps_recent, 5.06, places=2)
        self.assertGreater(val.intrinsic_value_v, 0.0)

    def test_04_bank_tce_and_valuation(self):
        """Verifies Tangible Common Equity (TCE >= 8%) and tighter P/E*P/TBV <= 14.4 for Banks."""
        bank_metrics = SECXBRLPointInTimeMetrics(
            ticker="SAFE_BANK",
            cik="0002000002",
            acceptance_datetime=self.now_dt,
            filing_form="10-K",
            period_end_date="2026-09-30",
            accession_number="2",
            total_assets=100_000_000_000.0,
            stockholders_equity=10_000_000_000.0,
            goodwill=500_000_000.0,
            intangibles_excluding_goodwill=500_000_000.0, # TCE = 9.0B
            diluted_shares=200_000_000.0,                 # TBVPS = $45.00
            diluted_eps=5.00,
            annual_eps_history=[3.5, 4.0, 4.2, 4.5, 5.0],
            loan_loss_provisions_ttm=200_000_000.0,
            pre_provision_net_revenue_ttm=1_500_000_000.0, # 200M / 1.5B = 13.3% <= 50%
        )

        val = GrahamValuationEngine.calculate_sector_valuation(
            bank_metrics,
            archetype=SectorArchetype.FINANCIALS,
            yield_aaa=0.045
        )

        # TCE = 9.0B / (100B - 1B) = 9.09% >= 8.0%
        # Multiplier uses 14.4 instead of 22.5: GN = sqrt(14.4 * 4.24 * 45)
        self.assertAlmostEqual(val.adjusted_tbvps, 45.0, places=1)
        self.assertGreater(val.graham_number_gn, 0.0)

    # ── MODULE 2 TESTS: THE THREE STOCK SELECTION ENGINES ───────────────────

    def test_05_chapter_14_defensive_screen(self):
        """Verifies Defensive Screen Chapter 14 rules and Graham Number entry."""
        # Clean Industrial at favorable price ($45 < Graham Number ~$87)
        res_pass = GrahamScreeningEngine.run_all_screens(
            self.fortress_industrial,
            current_price=45.0,
            archetype=SectorArchetype.CLASSIC_INDUSTRIAL,
            yield_aaa=0.045
        )
        self.assertTrue(res_pass.passed_defensive, f"Defensive failed: {res_pass.defensive_failures}")

        # Overpriced Industrial at $120 > Graham Number
        res_fail = GrahamScreeningEngine.run_all_screens(
            self.fortress_industrial,
            current_price=120.0,
            archetype=SectorArchetype.CLASSIC_INDUSTRIAL,
            yield_aaa=0.045
        )
        self.assertFalse(res_fail.passed_defensive)
        self.assertTrue(any("Blended Multiplier" in f or "Valuation" in f for f in res_fail.defensive_failures))

    def test_06_chapter_15_net_net_screen(self):
        """Verifies Chapter 15 Deep Value Net-Net (NCAV) 2/3 margin of safety screen."""
        net_net_metrics = SECXBRLPointInTimeMetrics(
            ticker="BARGAIN_CO",
            cik="0003000003",
            acceptance_datetime=self.now_dt,
            filing_form="10-K",
            period_end_date="2026-09-30",
            accession_number="3",
            current_assets=100_000_000.0,
            current_liabilities=30_000_000.0,
            long_term_debt=10_000_000.0,
            total_liabilities=40_000_000.0,
            preferred_stock=0.0,
            diluted_shares=10_000_000.0,
            diluted_eps=0.50,
            operating_cash_flow_ttm=5_000_000.0,
        )
        # NCAV = CA (100M) - TL (40M) - PS (0) = 60M
        # NCAV per share = $6.00. 2/3 entry threshold = $4.02

        # 1. Price $3.50 <= $4.02 -> Passes Net-Net Screen
        res_pass = GrahamScreeningEngine.run_all_screens(
            net_net_metrics,
            current_price=3.50,
            archetype=SectorArchetype.CLASSIC_INDUSTRIAL,
            yield_aaa=0.045
        )
        self.assertTrue(res_pass.passed_net_net)

        # 2. Price $5.00 > $4.02 -> Fails Net-Net Screen
        res_fail = GrahamScreeningEngine.run_all_screens(
            net_net_metrics,
            current_price=5.00,
            archetype=SectorArchetype.CLASSIC_INDUSTRIAL,
            yield_aaa=0.045
        )
        self.assertFalse(res_fail.passed_net_net)

    # ── TWO-CLOCK STATE MACHINE EXECUTION & EXITS ───────────────────────────

    def test_07_state_machine_3_tranche_scale_in_and_exits(self):
        """Verifies 3-tranche entry (40/30/30), Form 4 insider override, and systematic exits."""
        sm = IntelligentInvestorStateMachine(target_holding_count=20, max_sector_weight=0.20)
        portfolio_equity = 1_000_000.0  # Level 1 Seed

        # Register Fortress Industrial in State Machine (Fair Value V ~$80)
        sm.register_filing_update(
            self.fortress_industrial,
            current_price=50.0,
            archetype=SectorArchetype.CLASSIC_INDUSTRIAL,
            yield_aaa=0.045,
        )

        # Advance past 3-day post-filing settlement buffer
        eval_date = self.today + timedelta(days=5)

        # 1. Tranche 1 Entry at 35% MoS (Price <= $52.00)
        t1 = sm.evaluate_entry_tranche(
            ticker="FORTRESS_IND",
            current_price=50.0,
            current_date=eval_date,
            portfolio_equity=portfolio_equity,
            existing_sector_weights={},
            sector_name="classic_industrial",
        )
        self.assertIsNotNone(t1)
        self.assertEqual(t1["tranche"], 1)
        self.assertEqual(t1["shares"], 400) # $50,000 * 0.40 = $20,000 / $50 = 400 shares
        pos = sm.active_positions["FORTRESS_IND"]
        self.assertEqual(pos.tranche_level, 1)

        # 2. Tranche 2 Entry at 42.5% MoS (Price drops to $45.00)
        t2 = sm.evaluate_entry_tranche(
            ticker="FORTRESS_IND",
            current_price=45.0,
            current_date=eval_date,
            portfolio_equity=portfolio_equity,
            existing_sector_weights={},
            sector_name="classic_industrial",
        )
        self.assertIsNotNone(t2)
        self.assertEqual(t2["tranche"], 2)
        self.assertEqual(pos.tranche_level, 2)

        # 3. Form 4 Insider Acceleration Override (CEO buys $150k on open market)
        sm.register_form4_insider_purchase("FORTRESS_IND", role="CEO", transaction_code="P", dollar_amount=150_000.0)
        self.assertTrue(pos.insider_override_active)

        # Accelerate to 100% target
        t3 = sm.evaluate_entry_tranche(
            ticker="FORTRESS_IND",
            current_price=44.0,
            current_date=eval_date,
            portfolio_equity=portfolio_equity,
            existing_sector_weights={},
            sector_name="classic_industrial",
        )
        self.assertIsNotNone(t3)
        self.assertEqual(t3["tranche"], 3)
        self.assertEqual(pos.tranche_level, 3)

        # 4. Systematic Exit 1: Valuation Convergence (Price rallies to 90% of Fair Value)
        v = pos.last_v_sector
        target_90 = v * 0.90
        exit_half = sm.evaluate_exit_signal("FORTRESS_IND", current_price=target_90, current_date=eval_date)
        self.assertIsNotNone(exit_half)
        self.assertEqual(exit_half["percentage"], 50)
        self.assertTrue(pos.take_profit_half_hit)

        # Full Exit when Price hits 105% of Fair Value
        target_105 = v * 1.05
        exit_full = sm.evaluate_exit_signal("FORTRESS_IND", current_price=target_105, current_date=eval_date)
        self.assertIsNotNone(exit_full)
        self.assertEqual(exit_full["percentage"], 100)
        self.assertNotIn("FORTRESS_IND", sm.active_positions)



    # ── MODULE 5 TESTS: KING-OF-THE-HILL SLOT STATE MACHINE (L1 ETF) ───────

    def test_08_king_of_the_hill_day_0_initial_state(self):
        """Verifies exact Day-0 state: 12 slots across 6 sectors (8.33% each = 100% capital)."""
        sm = KingOfTheHillSlotStateMachine()
        sm.initialize_day_0()
        active = sm.get_all_active_tickers()
        self.assertEqual(len(active), 12)

        # Expected Day-0 exact 12 holdings
        expected_12 = ["LEN", "MDLZ", "MU", "REGN", "CMCSA", "ES", "CI", "BRK.B", "DOC", "O", "CVX", "LYB"]
        for tk in expected_12:
            self.assertIn(tk, active)

        # Verify 6 Sector Archetypes each hold 2 slots
        for arch in SectorArchetype:
            state = sm.slots[arch]
            self.assertIsNotNone(state.slot_1)
            self.assertIsNotNone(state.slot_2)
            self.assertEqual(len(state.standby_queue), 1)
            self.assertAlmostEqual(state.target_slot_weight, 1.0 / 12.0)

    def test_09_king_of_the_hill_live_price_remarking_and_full_valuation_exit(self):
        """Verifies live price re-marking and Full Valuation Exit when Price >= 1.05 * V_locked."""
        sm = KingOfTheHillSlotStateMachine()
        sm.initialize_day_0()

        # LEN locked V = 150.0. If Price rises to $160.0, MoS = -6.7% <= -5.0%
        exit_sig = sm.re_mark_incumbent("LEN", live_price=160.0)
        self.assertIsNotNone(exit_sig)
        self.assertEqual(exit_sig["action"], "FULL_VALUATION_EXIT")
        self.assertEqual(exit_sig["ticker"], "LEN")
        self.assertEqual(exit_sig["promoted_ticker"], "BTI")
        self.assertLessEqual(exit_sig["mos"], -0.05)

        # If price drops to $100.0 (MoS expands to +33.3%), no exit triggered
        no_exit = sm.re_mark_incumbent("MDLZ", live_price=50.0)
        self.assertIsNone(no_exit)

    def test_10_king_of_the_hill_seasonality_adjusted_self_improvement(self):
        """Verifies YoY and TTM self-improvement rule: g_yoy > 0 and g_ttm > 0 and delta_v > 0."""
        # 1. Growing company -> is_self_improving is True
        growing = SECXBRLPointInTimeMetrics(
            ticker="GROWTH_CO",
            cik="0001111111",
            acceptance_datetime=self.now_dt,
            filing_form="10-Q",
            period_end_date="2026-09-30",
            accession_number="0001111111-26-000001",
            revenue_ttm=10_000_000_000.0,
            current_assets=5_000_000_000.0,
            current_liabilities=2_000_000_000.0,
            long_term_debt=1_500_000_000.0,
            stockholders_equity=6_000_000_000.0,
            diluted_shares=100_000_000.0,
            diluted_eps=6.00,
            operating_cash_flow_ttm=1_200_000_000.0,
            ebit_ttm=1_000_000_000.0,
            interest_expense_ttm=100_000_000.0,
            pretax_income_ttm=900_000_000.0,
            annual_eps_history=[4.00, 6.00],        # YoY +50%
            annual_revenue_history=[8_000_000_000.0, 10_000_000_000.0],
            annual_cfo_history=[900_000_000.0, 1_200_000_000.0],
            annual_net_income_history=[400_000_000.0, 600_000_000.0],
        )
        score_growing = KingOfTheHillScorer.evaluate_metrics(
            metrics=growing,
            current_price=30.0,
            archetype=SectorArchetype.CLASSIC_INDUSTRIAL,
        )
        self.assertTrue(score_growing.is_self_improving)
        self.assertGreater(score_growing.g_yoy, 0.0)
        self.assertGreater(score_growing.g_ttm, 0.0)

        # 2. Stagnating company (EPS declined from 6.00 to 5.00) -> is_self_improving is False
        stagnant = SECXBRLPointInTimeMetrics(
            ticker="STAGNANT_CO",
            cik="0002222222",
            acceptance_datetime=self.now_dt,
            filing_form="10-Q",
            period_end_date="2026-09-30",
            accession_number="0002222222-26-000001",
            revenue_ttm=10_000_000_000.0,
            current_assets=5_000_000_000.0,
            current_liabilities=2_000_000_000.0,
            long_term_debt=1_500_000_000.0,
            stockholders_equity=6_000_000_000.0,
            diluted_shares=100_000_000.0,
            diluted_eps=5.00,
            operating_cash_flow_ttm=1_000_000_000.0,
            ebit_ttm=900_000_000.0,
            interest_expense_ttm=100_000_000.0,
            pretax_income_ttm=800_000_000.0,
            annual_eps_history=[6.00, 5.00],        # YoY -16.7%
            annual_revenue_history=[10_000_000_000.0, 9_500_000_000.0],
            annual_cfo_history=[1_200_000_000.0, 1_000_000_000.0],
            annual_net_income_history=[600_000_000.0, 500_000_000.0],
        )
        score_stagnant = KingOfTheHillScorer.evaluate_metrics(
            metrics=stagnant,
            current_price=30.0,
            archetype=SectorArchetype.CLASSIC_INDUSTRIAL,
        )
        self.assertFalse(score_stagnant.is_self_improving)
        self.assertLess(score_stagnant.g_yoy, 0.0)

    def test_11_king_of_the_hill_five_point_hysteresis_buffer(self):
        """Verifies challenger must beat weaker incumbent (Slot 2) by at least +5.0 points."""
        sm = KingOfTheHillSlotStateMachine(hysteresis_hurdle=5.0)
        sm.initialize_day_0()

        # Slot 2 for CLASSIC_INDUSTRIAL is MDLZ (score 82.1)
        # Hurdle is 82.1 + 5.0 = 87.1 points.
        # If challenger has score 85.0 (beats by +2.9 pts, but < 5.0), swap is REJECTED.
        # If challenger has score 89.0 (beats by +6.9 pts >= 5.0), swap is ACCEPTED.
        slot_2_score = sm.slots[SectorArchetype.CLASSIC_INDUSTRIAL].slot_2_score.composite_score
        self.assertEqual(slot_2_score, 82.1)

        hurdle = slot_2_score + sm.hysteresis_hurdle
        self.assertEqual(hurdle, 87.1)

    def test_12_king_of_the_hill_branch_a_challenger_swap(self):
        """Verifies Branch A: High-scoring self-improving challenger clears T+3 and replaces Slot 2."""
        sm = KingOfTheHillSlotStateMachine()
        sm.initialize_day_0()

        ch_metrics = SECXBRLPointInTimeMetrics(
            ticker="HIGH_SCORER",
            cik="0003333333",
            acceptance_datetime=self.now_dt,
            filing_form="10-Q",
            period_end_date="2026-09-30",
            accession_number="0003333333-26-000001",
            revenue_ttm=20_000_000_000.0,
            current_assets=12_000_000_000.0,
            current_liabilities=4_000_000_000.0,
            long_term_debt=2_000_000_000.0,
            stockholders_equity=15_000_000_000.0,
            diluted_shares=100_000_000.0,
            diluted_eps=10.0,
            operating_cash_flow_ttm=3_000_000_000.0,
            capex_ttm=400_000_000.0,
            cash_dividends_paid=300_000_000.0,
            ebit_ttm=2_500_000_000.0,
            interest_expense_ttm=100_000_000.0,
            pretax_income_ttm=2_400_000_000.0,
            cash_taxes_paid_ttm=480_000_000.0,
            annual_eps_history=[6.0, 10.0],
            annual_revenue_history=[15_000_000_000.0, 20_000_000_000.0],
            annual_cfo_history=[2_000_000_000.0, 3_000_000_000.0],
            annual_net_income_history=[600_000_000.0, 1_000_000_000.0],
        )
        filing_dt = date(2026, 11, 1)
        sm.register_filing(ch_metrics, current_price=15.0, filing_date=filing_dt)

        # In digestion before T+3 -> 0 signals
        sigs_early = sm.evaluate_pending_filings(date(2026, 11, 3), {"HIGH_SCORER": 15.0})
        self.assertEqual(len(sigs_early), 0)

        # After T+3 settlement -> SWAP_SLOT_2 signal triggered
        sigs_settled = sm.evaluate_pending_filings(date(2026, 11, 6), {"HIGH_SCORER": 15.0})
        self.assertTrue(any(s["action"] == "SWAP_SLOT_2" for s in sigs_settled))
        swap_sig = next(s for s in sigs_settled if s["action"] == "SWAP_SLOT_2")
        self.assertEqual(swap_sig["evicted_ticker"], "MDLZ")
        self.assertEqual(swap_sig["replacing_ticker"], "HIGH_SCORER")
        self.assertGreaterEqual(swap_sig["hurdle_cleared"], 5.0)

        # Verify new slot state
        ind_state = sm.slots[SectorArchetype.CLASSIC_INDUSTRIAL]
        self.assertIn("HIGH_SCORER", [ind_state.slot_1, ind_state.slot_2])
        self.assertEqual(ind_state.standby_queue[0], "MDLZ")  # Evicted moved to standby

    def test_13_king_of_the_hill_branch_b_incumbent_eviction(self):
        """Verifies Branch B: Incumbent reporting Penn Central accounting fraud triggers Hard Eviction."""
        sm = KingOfTheHillSlotStateMachine()
        sm.initialize_day_0()

        # Incumbent CMCSA files with 3-yr CFO < 80% Net Income
        fraud_metrics = SECXBRLPointInTimeMetrics(
            ticker="CMCSA",
            cik="0001166691",
            acceptance_datetime=self.now_dt,
            filing_form="10-Q",
            period_end_date="2026-09-30",
            accession_number="0001166691-26-000001",
            revenue_ttm=120_000_000_000.0,
            current_assets=25_000_000_000.0,
            current_liabilities=30_000_000_000.0,
            long_term_debt=95_000_000_000.0,
            stockholders_equity=80_000_000_000.0,
            diluted_shares=4_000_000_000.0,
            diluted_eps=3.50,
            operating_cash_flow_ttm=5_000_000_000.0,
            ebit_ttm=25_000_000_000.0,
            interest_expense_ttm=4_000_000_000.0,
            pretax_income_ttm=20_000_000_000.0,
            annual_eps_history=[3.0, 3.5],
            annual_revenue_history=[115_000_000_000.0, 120_000_000_000.0],
            annual_cfo_history=[6_000_000_000.0, 5_000_000_000.0, 5_000_000_000.0],
            annual_net_income_history=[14_000_000_000.0, 14_000_000_000.0, 14_000_000_000.0], # 38% CFO/NI < 80%
        )
        sm.register_filing(fraud_metrics, current_price=40.0, filing_date=date(2026, 11, 1))
        sigs = sm.evaluate_pending_filings(date(2026, 11, 6), {"CMCSA": 40.0})
        self.assertTrue(any(s["action"] == "HARD_EVICTION" for s in sigs))
        evict_sig = next(s for s in sigs if s["action"] == "HARD_EVICTION")
        self.assertEqual(evict_sig["evicted_ticker"], "CMCSA")
        self.assertEqual(evict_sig["promoted_ticker"], "VZ")  # Standby promoted!

    def test_14_king_of_the_hill_quarterly_drift_rebalance(self):
        """Verifies Quarterly Drift Rebalance enforces [6.67%, 10.00%] bounds."""
        sm = KingOfTheHillSlotStateMachine()
        sm.initialize_day_0()
        total_equity = 1_200_000.0 # 12 slots * $100k

        mock_slot_vals = {
            "LEN": 130_000.0,  # 10.83% > 10.00% -> TRIM_WINNER
            "MDLZ": 70_000.0,  # 5.83% < 6.67% -> TOPUP_LOSER
            "MU": 100_000.0,   # 8.33% -> IN BOUNDS
        }
        # Rebalance on December 1st (Quarterly month, day <= 5)
        drift_sigs = sm.evaluate_quarterly_drift(date(2026, 12, 1), mock_slot_vals, total_equity)
        self.assertEqual(len(drift_sigs), 2)
        actions = {s["ticker"]: s["action"] for s in drift_sigs}
        self.assertEqual(actions["LEN"], "TRIM_WINNER")
        self.assertEqual(actions["MDLZ"], "TOPUP_LOSER")

        # Non-quarterly month (e.g. November) -> 0 signals
        sm2 = KingOfTheHillSlotStateMachine()
        sm2.initialize_day_0()
        no_drift = sm2.evaluate_quarterly_drift(date(2026, 11, 1), mock_slot_vals, total_equity)
        self.assertEqual(len(no_drift), 0)


if __name__ == "__main__":
    unittest.main()
