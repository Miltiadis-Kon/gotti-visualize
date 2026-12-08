# Signal Theory Equity Strategies (`strategies.signal_therory`)

A strictly **causal (zero-lookahead, non-repainting)** Digital Signal Processing (DSP) trading strategy suite for equities, segmented by timeframe and integrated across:
- **Lumibot** (`StrategyBaseplate` / `PandasDataBacktesting` / `YahooDataBacktesting` / `AlpacaDataBacktesting`)
- **Streamlit Gotti Backtest Runner** (`app_backtest.py`)
- **G Terminal Multi-Strategy Engine & Behavior Tree UI** (`strategy_engine_registry.py` / `kurisko_terminal_server.py`)
- **Local MySQL Institutional Candle Warehouse** (`gotti.candles` + `^VXN`/`^VIX` macro series)

---

## Architecture & Module Map

```text
strategies/signal_therory/
├── __init__.py                     # Package exports & SIGNAL_THEORY_STRATEGIES registry
├── filters.py                      # 7 strictly causal rolling-window DSP estimators
├── base.py                         # SignalTheoryLumibotBase, metrics, OHLCV resampler
├── data_loader.py                  # MySQL gotti.candles multi-TF & NASDAQ/VXN(VIX) loader
├── epfft_scalper.py                # [1] End-Point FFT Sliding Window (1m–5m)
├── kalman_scalper.py               # [2] Kalman Filter Innovation ±2σ (1m–5m)
├── detrended_fft_cycle.py          # [3] Detrended FFT Dominant Cycle (1h–4h)
├── snr_regime_filter.py            # [4] Signal-to-Noise Ratio Regime Filter (1h–4h)
├── wavelet_dwt_trend.py            # [5] Wavelet Multi-Resolution DWT (1D–1W)
├── savgol_hp_trend.py              # [6] Savitzky-Golay / Hodrick-Prescott Trend (1D–1W)
├── macro_xcorr_leadlag.py          # [7] Macro Lead-Lag Cross-Correlation (5m & 1h–4h)
├── run_signal_theory_backtests.py  # Unified multi-timeframe CLI & pipeline runner
└── README.md
```

---

## Strategy Catalog (7 Strategies by Timeframe)

| # | Strategy ID | Timeframe | Core Signal Theory | Entry / Exit Logic |
| :-: | :--- | :--- | :--- | :--- |
| **1** | `epfft_scalp` | `1m–5m` Scalping | Sliding-window OLS-detrended FFT (`hamming`/`blackman`) with spectral noise thresholding & 1-step projection | Enter long on upward reversal from local EPFFT trough $\ge$ threshold; exit on tick/ATR target or downward curve turn |
| **2** | `kalman_innovation` | `1m–5m` Scalping | Recursive 2-state local-trend Kalman filter dynamically updating gain $K_t$ & innovation z-score | Fade $\pm 2\sigma$ microstructure innovation spikes; take quick profit on snapback to Kalman estimate |
| **3** | `detrended_fft_cycle` | `1h–4h` Swing | Linear detrending + top-$K$ dominant FFT harmonics reconstructed via causal IFFT | Enter long when IFFT wave turns up from negative territory above baseline SMA; hold half-cycle or exit at wave peak |
| **4** | `snr_regime` | `1h–4h` Swing | Cauchy-Schwarz normalized rolling Signal-to-Noise Ratio ($\text{SNR} \in [0, 100]$) smoothed by SMA | Enter in direction of momentum when SNR crosses above its SMA; exit when SNR drops below SMA |
| **5** | `wavelet_dwt` | `1D–1W` Long-Term | Symmetric-reflected orthogonal Daubechies (`db4`) DWT with Donoho–Johnstone MAD soft thresholding on detail bands | Enter long when denoised curve & approximation establish positive slope above slow baseline; hold through raw pullbacks |
| **6** | `savgol_hp_trend` | `1D–1W` Long-Term | Causal right-edge Savitzky-Golay polynomial (`pos = W - 1`) & one-sided Hodrick-Prescott filter $(I + \lambda D_2^\top D_2)^{-1} y$ | Stay invested long while causal 1st derivative (`trend_slope`) remains positive; rotate to cash when slope $\le 0$ |
| **7** | `macro_xcorr` | `5m` Scalp & `1h–4h` Swing | Stationary log-return Z-scores, composite macro $M_t = w_1 z_{N,t} - w_2 z_{V,t}$, rolling Pearson $\rho_t(\tau)$, Fisher-$Z$ ($> 2.58$) | Enter at $t+1$ open when coupled ($\rho_t^*$ / Fisher-$Z$), 3-bar lag stable ($\tau_t^* \ge 1$), and $|\tilde{M}_t| > 1\sigma$; exit on $\tau_t^*$ time decay, decoupling ($< 0.30$), or $1.5\times\text{ATR}_{14}$ stop |

---

## Core Interfaces

### 1. Causal DSP Filter Library (`filters.py`)

Every filter satisfies the strict zero-lookahead invariant verified by `pytest`:
$$\forall t \ge 0:\quad F(\text{series}[:t+1])[-1] = F(\text{series})[t] \quad (\text{tolerance} < 10^{-10})$$

```python
from strategies.signal_therory.filters import (
    causal_epfft,               # (close, window=64, window_type="hamming", noise_threshold_pct=0.18)
    causal_kalman_innovation,   # (close, process_noise_q=0.015, meas_noise_r=1.0, velocity_damping=0.80, z_window=50)
    causal_detrended_fft_cycle, # (close, window=128, top_k=3, min_period=6, max_period=64, baseline_sma=50)
    causal_snr_regime,          # (close, lookback=20, sma_period=14)
    causal_wavelet_dwt,         # (close, window=64, wavelet="db4", levels=3, thresh_scale=1.0, slow_baseline=20)
    causal_savgol_hp,           # (close, window=26, method="savgol"|"hp"|"consensus", polyorder=2, hp_lambda=1600.0)
    causal_macro_xcorr,         # (stock_close, nasdaq_close, vix_close, window=50, max_lag=4, w_nasdaq=0.7, w_vix=0.3)
    compute_causal_atr,         # (df, period=14)
)
```

---

### 2. Fast Causal Simulators (Programmatic Backtesting)

Each strategy exposes a typed `*Config`, a `compute_*_signals(df, cfg)` feature enricher, and a `simulate_*(df, ticker, timeframe, cfg)` bar-by-bar simulator returning `{"trades": [...], "metrics": {...}, "df": enriched_df}`:

```python
from strategies.signal_therory import (
    simulate_epfft_scalp,         EPFFTConfig,
    simulate_kalman_scalp,        KalmanScalpConfig,
    simulate_detrended_fft_cycle, DetrendedFFTConfig,
    simulate_snr_regime,          SNRRegimeConfig,
    simulate_wavelet_dwt,         WaveletDWTConfig,
    simulate_savgol_hp,           SavGolHPConfig,
    simulate_macro_xcorr,         MacroXCorrConfig,
    run_xcorr_backtest,           # Standalone ['nasdaq', 'vix', 'stock'] DataFrame backtest
)
```

**Example — Standalone Macro Lead-Lag Cross-Correlation:**
```python
from strategies.signal_therory import run_xcorr_backtest

# df indexed by timestamp with columns ['nasdaq', 'vix', 'stock']
res_df = run_xcorr_backtest(
    df,
    window=50,
    max_lag=4,
    w_nasdaq=0.7,
    w_vix=0.3,
    corr_entry=0.60,
    corr_exit=0.30,
    impulse_thresh=1.0,
    fee_bps=2.0,
    use_fisher_z=True,
)
```

---

### 3. Lumibot Strategy Classes (`StrategyBaseplate` / `SignalTheoryLumibotBase`)

All 7 strategies inherit from `SignalTheoryLumibotBase(StrategyBaseplate)` and populate `self.trade_records` for automatic chart overlays in `app_backtest.py`:

```python
from lumibot.backtesting import PandasDataBacktesting, YahooDataBacktesting
from lumibot.entities import Asset
from strategies.signal_therory import (
    EPFFTScalpStrategy,
    KalmanInnovationScalpStrategy,
    DetrendedFFTCycleStrategy,
    SNRRegimeFilterStrategy,
    WaveletDWTTrendStrategy,
    SavGolHPTrendStrategy,
    SavGolTrendStrategy,
    HPTrendStrategy,
    MacroXCorrLeadLagStrategy,
    MacroXCorrSwingStrategy,
)

results, strat = WaveletDWTTrendStrategy.run_backtest(
    datasource_class=YahooDataBacktesting,
    backtesting_start=start_dt,
    backtesting_end=end_dt,
    budget=100_000,
    parameters={"Ticker": Asset("NVDA", Asset.AssetType.STOCK), "Plot": False},
    show_plot=False,
)
```

---

### 4. Multi-Timeframe Database & Macro Data Loader (`data_loader.py`)

```python
from strategies.signal_therory.data_loader import (
    sample_random_db_tickers,       # Randomly draws N US equities from MySQL gotti.candle_coverage
    load_ticker_timeframes_from_db, # Returns {"5m", "1h", "4h", "1d", "1w"} from gotti.candles
    load_macro_reference_series,    # Returns cached (NASDAQ_close, VXN_or_VIX_close) for '5m'/'1h'/'4h'/'1d'
)
```

---

### 5. CLI Pipeline Runner, UIs & Tests

#### Multi-Timeframe Backtest Pipeline (`run_signal_theory_backtests.py`)
```powershell
# Backtest all 7 strategies on 5 random tickers from MySQL gotti DB:
.\venv\Scripts\python.exe strategies/signal_therory/run_signal_theory_backtests.py --random 5

# Reproducible seed + Lumibot PandasDataBacktesting broker verification:
.\venv\Scripts\python.exe strategies/signal_therory/run_signal_theory_backtests.py --random 5 --seed 2026 --verify-lumibot

# Custom ticker list:
.\venv\Scripts\python.exe strategies/signal_therory/run_signal_theory_backtests.py --tickers NVDA,AAPL,AMD,MU,PANW
```

Outputs are saved automatically to `logs/`:
- `signal_theory_trades_<timestamp>.csv`
- `signal_theory_summary_<timestamp>.csv`
- `signal_theory_per_ticker_<timestamp>.csv`

#### Streamlit Backtest Runner & G Terminal
- **Streamlit UI (`app_backtest.py`):** All 7 Signal Theory strategies (including separate Savitzky-Golay, Hodrick-Prescott, 5m Macro XCorr, and 1H Macro XCorr presets) are selectable directly from the sidebar `Strategy` dropdown.
- **G Terminal (`strategy_engine_registry.py`):** Registered under IDs `epfft_scalp`, `kalman_innovation`, `detrended_fft_cycle`, `snr_regime`, `wavelet_dwt`, `savgol_hp_trend`, and `macro_xcorr` with full Behavior Tree node traces and oscillator panes.

#### Unit & Zero-Lookahead Causality Verification
```powershell
.\venv\Scripts\python.exe -m pytest tests/test_signal_theory.py -v
```
Verifies:
1. Strict zero-lookahead truncation parity (`< 1e-10`) across all 7 DSP filters.
2. Exact Wavelet QMF orthogonality ($W^\top W = I$) and zero-threshold perfect reconstruction.
3. Exact Savitzky-Golay analytical quadratic derivative and Hodrick-Prescott matrix equivalence.
4. Synthetic lagged macro recovery ($\tau^* = 2$, Fisher-$Z > 2.58$) and G Terminal registry traces.
