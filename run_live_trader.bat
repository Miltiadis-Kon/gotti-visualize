@echo off
title Gotti Live News Trader Service
echo =========================================================================
echo  Starting Gotti Live News Trader Service (24/7 Alpaca daemon, 3 ETF tiers)
echo  Default strategies: News_LiquiditySweep, MarketReactor_Fade,
echo                      ZedStrategy_Institutional, MarketOpen_Catalyst
echo  (add L1_IntelligentInvestor via --strategies to enable the L1 engine)
echo  Config: E:\repos\.env (found automatically; GOTTI_ENV_FILE overrides)
echo  NOTE: refuses to start while another instance (e.g. the Docker
echo        live-news-trader container) holds the gotti_live_trader lock.
echo =========================================================================

cd /d "%~dp0"
if exist ".\venv\Scripts\activate.bat" call ".\venv\Scripts\activate.bat"

python services\live_news_trader_service.py %*
pause
