"""
Signal Theory Equity Strategies (`strategies.signal_therory`)
=============================================================
Six strictly causal (zero-lookahead, rolling-window) digital signal processing
strategies segmented by timeframe:

  [1m – 5m Scalping]
    1. EPFFTScalpStrategy           — Sliding-Window End-Point FFT (Hamming/Blackman + Spectral Denoising)
    2. KalmanInnovationScalpStrategy— State-Space Kalman Filter +-2 SD Innovation Mean-Reversion

  [1h – 4h Swing Trading]
    3. DetrendedFFTCycleStrategy    — Linearly Detrended FFT Dominant Cycle IFFT Reconstruction
    4. SNRRegimeFilterStrategy      — Rolling Signal-to-Noise Ratio (SNR) Regime Filter

  [1D – 1W Long-Term Position]
    5. WaveletDWTTrendStrategy      — Multi-Resolution Daubechies DWT Soft-Threshold Denoising
    6. SavGolHPTrendStrategy        — Causal Right-Edge Savitzky-Golay & Hodrick-Prescott Secular Trend
"""

from strategies.signal_therory.filters import (
    causal_epfft,
    causal_kalman_innovation,
    causal_detrended_fft_cycle,
    causal_snr_regime,
    causal_wavelet_dwt,
    causal_savgol_hp,
    causal_macro_xcorr,
    compute_causal_atr,
)
from strategies.signal_therory.base import (
    SignalTheoryLumibotBase,
    compute_backtest_metrics,
    resample_ohlcv,
)
from strategies.signal_therory.epfft_scalper import (
    EPFFTConfig,
    EPFFTScalpStrategy,
    compute_epfft_signals,
    simulate_epfft_scalp,
)
from strategies.signal_therory.kalman_scalper import (
    KalmanScalpConfig,
    KalmanInnovationScalpStrategy,
    compute_kalman_signals,
    simulate_kalman_scalp,
)
from strategies.signal_therory.detrended_fft_cycle import (
    DetrendedFFTConfig,
    DetrendedFFTCycleStrategy,
    compute_detrended_fft_signals,
    simulate_detrended_fft_cycle,
)
from strategies.signal_therory.snr_regime_filter import (
    SNRRegimeConfig,
    SNRRegimeFilterStrategy,
    compute_snr_regime_signals,
    simulate_snr_regime,
)
from strategies.signal_therory.wavelet_dwt_trend import (
    WaveletDWTConfig,
    WaveletDWTTrendStrategy,
    compute_wavelet_dwt_signals,
    simulate_wavelet_dwt,
)
from strategies.signal_therory.savgol_hp_trend import (
    SavGolHPConfig,
    SavGolHPTrendStrategy,
    SavGolTrendStrategy,
    HPTrendStrategy,
    compute_savgol_hp_signals,
    simulate_savgol_hp,
)
from strategies.signal_therory.macro_xcorr_leadlag import (
    MacroXCorrConfig,
    MacroXCorrLeadLagStrategy,
    MacroXCorrSwingStrategy,
    compute_macro_xcorr_signals,
    run_xcorr_backtest,
    simulate_macro_xcorr,
)

SIGNAL_THEORY_STRATEGIES = [
    {
        "id": "epfft_scalp",
        "name": "1. EPFFT Sliding Window Scalper",
        "timeframe_group": "1m-5m Scalping",
        "default_tf": "5m",
        "cls": EPFFTScalpStrategy,
        "simulator": simulate_epfft_scalp,
    },
    {
        "id": "kalman_innovation",
        "name": "2. Kalman Innovation (+-2 SD) Scalper",
        "timeframe_group": "1m-5m Scalping",
        "default_tf": "5m",
        "cls": KalmanInnovationScalpStrategy,
        "simulator": simulate_kalman_scalp,
    },
    {
        "id": "detrended_fft_cycle",
        "name": "3. Detrended FFT Dominant Cycle",
        "timeframe_group": "1h-4h Swing",
        "default_tf": "1h",
        "cls": DetrendedFFTCycleStrategy,
        "simulator": simulate_detrended_fft_cycle,
    },
    {
        "id": "snr_regime",
        "name": "4. Signal-to-Noise Ratio (SNR) Regime",
        "timeframe_group": "1h-4h Swing",
        "default_tf": "4h",
        "cls": SNRRegimeFilterStrategy,
        "simulator": simulate_snr_regime,
    },
    {
        "id": "wavelet_dwt",
        "name": "5. Wavelet Multi-Resolution Denoising (DWT)",
        "timeframe_group": "1D-1W Long-Term",
        "default_tf": "1d",
        "cls": WaveletDWTTrendStrategy,
        "simulator": simulate_wavelet_dwt,
    },
    {
        "id": "savgol_hp_trend",
        "name": "6. Savitzky-Golay / Hodrick-Prescott Trend",
        "timeframe_group": "1D-1W Long-Term",
        "default_tf": "1w",
        "cls": SavGolHPTrendStrategy,
        "simulator": simulate_savgol_hp,
    },
    {
        "id": "macro_xcorr",
        "name": "7. Macro Lead-Lag Cross-Correlation (NASDAQ + VXN/VIX)",
        "timeframe_group": "5m Scalp & 1h-4h Swing",
        "default_tf": "5m",
        "cls": MacroXCorrLeadLagStrategy,
        "simulator": simulate_macro_xcorr,
    },
]

__all__ = [
    "causal_epfft",
    "causal_kalman_innovation",
    "causal_detrended_fft_cycle",
    "causal_snr_regime",
    "causal_wavelet_dwt",
    "causal_savgol_hp",
    "causal_macro_xcorr",
    "compute_causal_atr",
    "SignalTheoryLumibotBase",
    "compute_backtest_metrics",
    "resample_ohlcv",
    "EPFFTConfig",
    "EPFFTScalpStrategy",
    "compute_epfft_signals",
    "simulate_epfft_scalp",
    "KalmanScalpConfig",
    "KalmanInnovationScalpStrategy",
    "compute_kalman_signals",
    "simulate_kalman_scalp",
    "DetrendedFFTConfig",
    "DetrendedFFTCycleStrategy",
    "compute_detrended_fft_signals",
    "simulate_detrended_fft_cycle",
    "SNRRegimeConfig",
    "SNRRegimeFilterStrategy",
    "compute_snr_regime_signals",
    "simulate_snr_regime",
    "WaveletDWTConfig",
    "WaveletDWTTrendStrategy",
    "compute_wavelet_dwt_signals",
    "simulate_wavelet_dwt",
    "SavGolHPConfig",
    "SavGolHPTrendStrategy",
    "SavGolTrendStrategy",
    "HPTrendStrategy",
    "compute_savgol_hp_signals",
    "simulate_savgol_hp",
    "MacroXCorrConfig",
    "MacroXCorrLeadLagStrategy",
    "MacroXCorrSwingStrategy",
    "compute_macro_xcorr_signals",
    "run_xcorr_backtest",
    "simulate_macro_xcorr",
    "SIGNAL_THEORY_STRATEGIES",
]
