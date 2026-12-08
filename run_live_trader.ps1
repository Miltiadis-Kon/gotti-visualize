<#
.SYNOPSIS
    Launches the Gotti Live News Trader Service.
.DESCRIPTION
    Runs the live news strategies continuously against the three Alpaca ETF-tier accounts.
    Config is read from the single root env file (E:\repos\.env, found automatically by walking
    up from the repo; set GOTTI_ENV_FILE to override). The service refuses to start while another
    instance (for example the Docker live-news-trader container) holds the gotti_live_trader lock.
    --mode live additionally requires the environment variable ALLOW_LIVE_TRADING=1.
.EXAMPLE
    .\run_live_trader.ps1 -Mode paper
    .\run_live_trader.ps1 -DryRun
    .\run_live_trader.ps1 -Once
    .\run_live_trader.ps1 -Strategies "News_LiquiditySweep,MarketReactor_Fade,L1_IntelligentInvestor"
#>
param (
    [ValidateSet("paper", "live")]
    [string]$Mode = "paper",

    [switch]$DryRun,

    [switch]$Once,

    # Same default as the service / docker-compose. L1_IntelligentInvestor is opt-in.
    [string]$Strategies = "News_LiquiditySweep,MarketReactor_Fade,ZedStrategy_Institutional,MarketOpen_Catalyst"
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$PythonExe = Join-Path $ScriptDir "venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

$Arguments = @("services\live_news_trader_service.py", "--mode", $Mode, "--strategies", $Strategies)

if ($DryRun) {
    $Arguments += "--dry-run"
}

if ($Once) {
    $Arguments += "--once"
}

Write-Host "=========================================================================" -ForegroundColor Cyan
Write-Host " Starting Gotti Live News Trader Service" -ForegroundColor Green
Write-Host " Mode: $Mode | Strategies: $Strategies" -ForegroundColor Yellow
Write-Host "=========================================================================" -ForegroundColor Cyan

& $PythonExe $Arguments
exit $LASTEXITCODE
