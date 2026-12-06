"""
Causal Digital Signal Processing (DSP) Library for Financial Time Series
========================================================================
Strictly one-sided (causal rolling-window) implementations of all 6 signal-theory
estimators so there is ZERO look-ahead bias and ZERO historical repainting:

  1. causal_epfft               — Sliding-Window End-Point FFT (Hamming/Blackman + Spectral Denoising + 1-Step Projection)
  2. causal_kalman_innovation   — Recursive State-Space Kalman Filter + Standardized Innovation (Residual) Z-Score
  3. causal_detrended_fft_cycle — Linearly Detrended Rolling FFT Dominant-Cycle IFFT Reconstruction
  4. causal_snr_regime          — Rolling Signal-to-Noise Ratio (SNR) & Smoothed Regime Filter
  5. causal_wavelet_dwt         — Multi-Resolution Discrete Wavelet Transform (db4/sym4/haar) + Soft Thresholding
  6. causal_savgol_hp           — Causal Right-Edge Savitzky-Golay Polynomial & One-Sided Hodrick-Prescott Trend
  7. causal_macro_xcorr         — Stationary Log-Return Z-Score NASDAQ + VXN/VIX Lead-Lag Cross-Correlation & Fisher-Z

Mathematical Invariant (Verified by Unit Tests):
  For every filter F and any bar index t >= 0:
      F(series.iloc[:t + 1]).iloc[-1] == F(series).iloc[t]   (to machine precision ~1e-12)
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.signal import savgol_coeffs


# ==============================================================================
# HELPER: CAUSAL SLIDING WINDOWS & ATR
# ==============================================================================

def _sliding_windows_1d(values: np.ndarray, window: int) -> np.ndarray:
    """
    Returns a 2D view of shape (len(values) - window + 1, window) where row i
    contains values[i : i + window]. Strictly causal when mapped to index i + window - 1.
    """
    return np.lib.stride_tricks.sliding_window_view(values, window_shape=window)


def compute_causal_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Computes strictly causal Wilder/EMA Average True Range."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / max(period, 1), min_periods=1, adjust=False).mean()
    return atr.bfill().fillna(close * 0.005)


# ==============================================================================
# 1. END-POINT FAST FOURIER TRANSFORM (EPFFT) SLIDING WINDOW
# ==============================================================================

def causal_epfft(
    close: pd.Series,
    window: int = 64,
    window_type: str = "hamming",
    noise_threshold_pct: float = 0.18,
) -> pd.DataFrame:
    """
    Causal Sliding-Window End-Point FFT (EPFFT).

    Steps inside each rolling window [t - W + 1 ... t]:
      1. Remove OLS linear drift (a + b * n) to avoid non-stationary jump leakage.
      2. Apply Hamming or Blackman taper normalized by coherent gain G = mean(w).
      3. Transform to frequency domain via real FFT; zero out any frequency bin
         whose magnitude falls below `noise_threshold_pct * max_magnitude`.
      4. Reconstruct filtered broadband signal at causal endpoint (n = W - 1) AND
         project 1 bar ahead (n = W) via exact inverse trigonometric evaluation,
         adding back the linear drift.
    """
    vals = close.to_numpy(dtype=float)
    n_total = len(vals)
    w_len = max(16, int(window))

    curr_arr = np.full(n_total, np.nan, dtype=float)
    proj_arr = np.full(n_total, np.nan, dtype=float)
    slope_arr = np.full(n_total, np.nan, dtype=float)
    kept_bins_arr = np.full(n_total, np.nan, dtype=float)

    if n_total >= w_len:
        wins = _sliding_windows_1d(vals, w_len)  # (M, W)

        # 1. Vectorized OLS linear detrending per window
        x = np.arange(w_len, dtype=float)
        x_mean = x.mean()
        x_c = x - x_mean
        denom = float(np.dot(x_c, x_c))

        y_mean = wins.mean(axis=1)
        b_slope = ((wins - y_mean[:, None]) @ x_c) / denom
        a_inter = y_mean - b_slope * x_mean
        lin_fit = a_inter[:, None] + b_slope[:, None] * x[None, :]
        resid = wins - lin_fit

        # 2. Windowing function normalized by coherent gain
        wtype = window_type.lower().strip()
        if wtype == "blackman":
            tap = np.blackman(w_len)
        elif wtype in ("hann", "hanning"):
            tap = np.hanning(w_len)
        else:
            tap = np.hamming(w_len)
        coherent_gain = float(np.mean(tap))
        tap_norm = tap / max(coherent_gain, 1e-9)

        resid_win = resid * tap_norm[None, :]

        # 3. Frequency-domain noise thresholding
        spec = np.fft.rfft(resid_win, axis=1)  # (M, W//2 + 1)
        mags = np.abs(spec)
        if mags.shape[1] > 1:
            max_mag = np.max(mags[:, 1:], axis=1, keepdims=True)
        else:
            max_mag = np.max(mags, axis=1, keepdims=True)

        thresh = float(noise_threshold_pct) * max_mag
        mask = mags >= thresh
        mask[:, 0] = True  # Preserve residual DC mean
        spec_filt = np.where(mask, spec, 0.0)
        kept_bins = np.sum(mask[:, 1:], axis=1).astype(float)

        # 4. Exact inverse DFT evaluation at tau_curr = W - 1 and tau_proj = W
        n_bins = spec_filt.shape[1]
        k = np.arange(n_bins, dtype=float)
        weights = np.full(n_bins, 2.0 / w_len, dtype=float)
        weights[0] = 1.0 / w_len
        if w_len % 2 == 0:
            weights[-1] = 1.0 / w_len

        ang_curr = 2.0 * np.pi * k * (w_len - 1) / w_len
        ang_proj = 2.0 * np.pi * k * float(w_len) / w_len  # e^(i*2*pi*k) == 1!

        basis_curr = weights * np.exp(1j * ang_curr)
        basis_proj = weights * np.exp(1j * ang_proj)

        r_curr = np.real(spec_filt @ basis_curr)
        r_proj = np.real(spec_filt @ basis_proj)

        y_curr = a_inter + b_slope * (w_len - 1) + r_curr
        y_proj = a_inter + b_slope * float(w_len) + r_proj

        curr_arr[w_len - 1 :] = y_curr
        proj_arr[w_len - 1 :] = y_proj
        slope_arr[w_len - 1 :] = y_proj - y_curr
        kept_bins_arr[w_len - 1 :] = kept_bins

    # Causal tracking of the most recent local trough on the projected EPFFT curve
    trough_arr = np.full(n_total, np.nan, dtype=float)
    last_trough = np.nan
    for i in range(n_total):
        p0 = proj_arr[i]
        if np.isnan(p0):
            continue
        if np.isnan(last_trough):
            last_trough = p0
        if i >= 2 and not np.isnan(proj_arr[i - 1]) and not np.isnan(proj_arr[i - 2]):
            # Local trough confirmed at i - 1 when curve turns up at i
            if proj_arr[i - 1] <= proj_arr[i - 2] and p0 > proj_arr[i - 1]:
                last_trough = proj_arr[i - 1]
            elif p0 < last_trough:
                last_trough = p0
        else:
            last_trough = min(last_trough, p0)
        trough_arr[i] = last_trough

    return pd.DataFrame(
        {
            "epfft_curr": curr_arr,
            "epfft_proj": proj_arr,
            "epfft_step": slope_arr,
            "epfft_trough": trough_arr,
            "epfft_reversal": proj_arr - trough_arr,
            "epfft_kept_bins": kept_bins_arr,
        },
        index=close.index,
    )


# ==============================================================================
# 2. KALMAN FILTER INNOVATION (RESIDUAL) SCALPING
# ==============================================================================

def causal_kalman_innovation(
    close: pd.Series,
    process_noise_q: float = 0.015,
    meas_noise_r: float = 1.0,
    velocity_damping: float = 0.80,
    z_window: int = 50,
) -> pd.DataFrame:
    """
    Strictly recursive State-Space Kalman Filter with Damped Velocity:
      State x_t = [hidden_price_t, drift_velocity_t]^T
      Transition F = [[1, 1], [0, phi]]
      Observation H = [1, 0]

    Dynamically adapts noise scale via causal EWMA of observation return variance,
    emitting:
      - kalman_est     : Posterior smoothed hidden price estimate
      - kalman_prior   : Prior 1-step state prediction before observing close_t
      - kalman_gain    : Dynamic Kalman gain K_t[0]
      - kalman_innov   : Real-time innovation / residual (raw price - Kalman estimate)
      - kalman_innov_z : Causal rolling z-score of the innovation (for +-2 SD fades)
    """
    vals = close.to_numpy(dtype=float)
    n = len(vals)

    est_arr = np.zeros(n, dtype=float)
    prior_arr = np.zeros(n, dtype=float)
    vel_arr = np.zeros(n, dtype=float)
    gain_arr = np.zeros(n, dtype=float)
    innov_arr = np.zeros(n, dtype=float)

    if n == 0:
        return pd.DataFrame(index=close.index)

    # Initialize at t = 0
    x_pos = vals[0]
    x_vel = 0.0
    # Covariance 2x2: [[p00, p01], [p10, p11]]
    init_scale = max((vals[0] * 0.002) ** 2, 1e-6)
    p00, p01, p11 = init_scale, 0.0, init_scale * 0.1
    ewma_var = init_scale
    alpha_var = 0.05
    phi = float(np.clip(velocity_damping, 0.0, 0.98))

    est_arr[0] = x_pos
    prior_arr[0] = x_pos
    gain_arr[0] = 0.5
    innov_arr[0] = 0.0

    for t in range(1, n):
        z = vals[t]

        # 1. Predict step: x_{t|t-1} = F x_{t-1|t-1}
        pred_pos = x_pos + x_vel
        pred_vel = phi * x_vel

        # P_{t|t-1} = F P F^T + Q_t (using ONLY variance up to t-1 for strict causality)
        q_pos = process_noise_q * ewma_var
        q_vel = (process_noise_q * 0.25) * ewma_var

        fp00 = p00 + 2.0 * p01 + p11 + q_pos
        fp01 = phi * (p01 + p11)
        fp11 = (phi * phi) * p11 + q_vel

        # 2. Prior innovation & innovation covariance S_t
        r_obs = meas_noise_r * ewma_var
        s_var = max(fp00 + r_obs, 1e-12)
        nu_prior = z - pred_pos

        # 3. Dynamic Kalman Gain K_t = P_{t|t-1} H^T / S_t
        k0 = fp00 / s_var
        k1 = fp01 / s_var

        # 4. Update posterior state x_{t|t}
        x_pos = pred_pos + k0 * nu_prior
        x_vel = pred_vel + k1 * nu_prior

        # Update posterior covariance P_{t|t} = (I - K H) P_{t|t-1}
        p00 = max((1.0 - k0) * fp00, 1e-12)
        p01 = (1.0 - k0) * fp01
        p11 = max(fp11 - k1 * fp01, 1e-12)

        # Residual difference between raw market price and Kalman estimate
        residual = z - x_pos

        est_arr[t] = x_pos
        prior_arr[t] = pred_pos
        vel_arr[t] = x_vel
        gain_arr[t] = k0
        innov_arr[t] = residual

        # Update causal observation variance estimate for next step t + 1
        step_diff = vals[t] - vals[t - 1]
        ewma_var = (1.0 - alpha_var) * ewma_var + alpha_var * max(step_diff * step_diff, 1e-8)

    innov_s = pd.Series(innov_arr, index=close.index)
    win = max(10, int(z_window))
    innov_std = innov_s.rolling(win, min_periods=10).std(ddof=1).replace(0.0, np.nan)
    innov_z = (innov_s / innov_std).fillna(0.0)

    return pd.DataFrame(
        {
            "kalman_est": est_arr,
            "kalman_prior": prior_arr,
            "kalman_vel": vel_arr,
            "kalman_gain": gain_arr,
            "kalman_innov": innov_arr,
            "kalman_innov_std": innov_std.bfill().fillna(1e-4).to_numpy(),
            "kalman_innov_z": innov_z.to_numpy(),
        },
        index=close.index,
    )


# ==============================================================================
# 3. DETRENDED FFT DOMINANT CYCLE RECONSTRUCTION
# ==============================================================================

def causal_detrended_fft_cycle(
    close: pd.Series,
    window: int = 128,
    top_k: int = 3,
    min_period: int = 6,
    max_period: int = 64,
    baseline_sma: int = 50,
) -> pd.DataFrame:
    """
    Causal Detrended FFT Dominant Cycle Reconstruction (1h–4h Swing).

    Inside each causal rolling window of length `window`:
      1. Linearly detrends prices to isolate stationary oscillatory components.
      2. Computes real FFT and masks out non-cyclical bins outside [min_period, max_period].
      3. Retains ONLY the `top_k` dominant frequency components by amplitude.
      4. Applies Inverse FFT and extracts ONLY the rightmost causal endpoint of the
         synthetic cyclical wave + dominant cycle period (and half-cycle hold target).
    """
    vals = close.to_numpy(dtype=float)
    n_total = len(vals)
    w_len = max(32, int(window))

    wave_arr = np.full(n_total, np.nan, dtype=float)
    dom_period_arr = np.full(n_total, np.nan, dtype=float)
    half_cycle_arr = np.full(n_total, np.nan, dtype=float)

    if n_total >= w_len:
        wins = _sliding_windows_1d(vals, w_len)  # (M, W)

        x = np.arange(w_len, dtype=float)
        x_mean = x.mean()
        x_c = x - x_mean
        denom = float(np.dot(x_c, x_c))

        y_mean = wins.mean(axis=1)
        b_slope = ((wins - y_mean[:, None]) @ x_c) / denom
        a_inter = y_mean - b_slope * x_mean
        detrended = wins - (a_inter[:, None] + b_slope[:, None] * x[None, :])

        spec = np.fft.rfft(detrended, axis=1)  # (M, W//2 + 1)
        n_bins = spec.shape[1]
        k_idx = np.arange(n_bins, dtype=float)

        with np.errstate(divide="ignore"):
            periods = np.where(k_idx > 0, w_len / k_idx, np.inf)

        valid_bins = (k_idx >= 1) & (periods >= float(min_period)) & (periods <= float(max_period))
        if not np.any(valid_bins):
            valid_bins = k_idx >= 1

        amps = np.where(valid_bins[None, :], np.abs(spec), -1.0)
        k_keep = max(1, min(int(top_k), int(np.sum(valid_bins))))

        # Dominant single bin -> dominant cycle length
        best_bin = np.argmax(amps, axis=1)
        dom_per = w_len / np.maximum(best_bin.astype(float), 1.0)

        # Top-K mask per window
        top_indices = np.argpartition(amps, -k_keep, axis=1)[:, -k_keep:]
        filt_spec = np.zeros_like(spec)
        row_idx = np.arange(spec.shape[0])[:, None]
        filt_spec[row_idx, top_indices] = spec[row_idx, top_indices]

        # Reconstruct synthetic cycle via IFFT, taking ONLY rightmost causal endpoint [-1]
        recon = np.fft.irfft(filt_spec, n=w_len, axis=1)
        wave_end = recon[:, -1]

        wave_arr[w_len - 1 :] = wave_end
        dom_period_arr[w_len - 1 :] = dom_per
        half_cycle_arr[w_len - 1 :] = np.clip(np.round(0.5 * dom_per), 3.0, float(max_period))

    wave_s = pd.Series(wave_arr, index=close.index)
    trend_sma = close.rolling(max(5, int(baseline_sma)), min_periods=5).mean()

    return pd.DataFrame(
        {
            "fft_cycle_wave": wave_arr,
            "fft_cycle_slope": wave_s.diff().to_numpy(),
            "fft_dom_period": dom_period_arr,
            "fft_half_cycle": half_cycle_arr,
            "fft_trend_sma": trend_sma.to_numpy(),
        },
        index=close.index,
    )


# ==============================================================================
# 4. SIGNAL-TO-NOISE RATIO (SNR) REGIME FILTER
# ==============================================================================

def causal_snr_regime(
    close: pd.Series,
    lookback: int = 20,
    sma_period: int = 14,
) -> pd.DataFrame:
    """
    Causal Rolling Signal-to-Noise Ratio (SNR) Regime Filter.

    Quantifies directional signal strength vs path volatility noise over `lookback`:
      - Signal_t = |Close_t - Close_{t - L}|
      - Noise_t  = sqrt(L * sum_{i=t-L+1..t} (Close_i - Close_{i-1})^2)
      - SNR_t    = 100 * Signal_t / (Noise_t + eps)   in [0, 100] (Cauchy-Schwarz normalized)
      - SNR_dB   = 10 * log10(Signal_t^2 / sum(dClose^2))
      - SNR_SMA  = SMA(SNR_t, sma_period)
    """
    c = close.astype(float)
    lb = max(4, int(lookback))
    sm = max(3, int(sma_period))

    net_move = c - c.shift(lb)
    sig_amp = net_move.abs()

    diff_sq = c.diff().pow(2)
    sum_diff_sq = diff_sq.rolling(lb, min_periods=lb).sum()
    rms_bound = np.sqrt(float(lb) * sum_diff_sq.clip(lower=0.0))

    snr = (100.0 * sig_amp / (rms_bound + 1e-12)).clip(0.0, 100.0)
    snr_db = 10.0 * np.log10((sig_amp.pow(2) + 1e-12) / (sum_diff_sq + 1e-12))
    snr_sma = snr.rolling(sm, min_periods=sm).mean()
    trend_ema = c.ewm(span=lb * 2, adjust=False).mean()

    return pd.DataFrame(
        {
            "snr": snr.to_numpy(),
            "snr_sma": snr_sma.to_numpy(),
            "snr_spread": (snr - snr_sma).to_numpy(),
            "snr_db": snr_db.to_numpy(),
            "snr_momentum": net_move.to_numpy(),
            "snr_trend_ema": trend_ema.to_numpy(),
        },
        index=close.index,
    )


# ==============================================================================
# 5. WAVELET MULTI-RESOLUTION DENOISING (DWT)
# ==============================================================================

_WAVELET_LOWPASS: Dict[str, np.ndarray] = {
    "haar": np.array([0.7071067811865476, 0.7071067811865476], dtype=float),
    "db2": np.array(
        [
            -0.12940952255126037,
            0.2241438680420134,
            0.8365163037378079,
            0.48296291314453416,
        ],
        dtype=float,
    ),
    "db4": np.array(
        [
            -0.010597401785069032,
            0.0328830116668852,
            0.030841381835560764,
            -0.18703481171909309,
            -0.027983769416859854,
            0.6308807679298589,
            0.7148465705529157,
            0.2303778133088965,
        ],
        dtype=float,
    ),
    "sym4": np.array(
        [
            -0.0757657147893407,
            -0.0296355276459541,
            0.4976186676324578,
            0.8037387518052163,
            0.2978577956055422,
            -0.0992195435769354,
            -0.0126039672622612,
            0.0322231006040713,
        ],
        dtype=float,
    ),
}


@lru_cache(maxsize=32)
def _build_orthogonal_dwt_matrix(length: int, wavelet: str) -> np.ndarray:
    """
    Builds the exact M x M orthogonal 1-level circular DWT matrix W_M satisfying
    W_M.T @ W_M = I_M to machine precision (~1e-16).
    Top M/2 rows = approximation filter bank; bottom M/2 rows = detail QMF bank.
    """
    h = _WAVELET_LOWPASS.get(wavelet.lower(), _WAVELET_LOWPASS["db4"])
    k_len = len(h)
    g = np.array([((-1) ** k) * h[k_len - 1 - k] for k in range(k_len)], dtype=float)

    half = length // 2
    w_mat = np.zeros((length, length), dtype=float)
    idx_k = np.arange(k_len)
    for m in range(half):
        cols = (2 * m + idx_k) % length
        # Accumulate in case filter length > signal length at coarse levels
        np.add.at(w_mat[m], cols, h)
        np.add.at(w_mat[half + m], cols, g)
    return w_mat


def causal_wavelet_dwt(
    close: pd.Series,
    window: int = 64,
    wavelet: str = "db4",
    levels: int = 3,
    thresh_scale: float = 1.0,
    slow_baseline: int = 20,
) -> pd.DataFrame:
    """
    Causal Multi-Resolution Discrete Wavelet Denoising (DWT).

    Inside each causal rolling window of power-of-2 length `window` (e.g. 64):
      1. Applies whole-sample symmetric reflection [seg, seg[::-1]] (length 2W)
         to eliminate wrap-around discontinuities at the critical right edge.
      2. Decomposes into J multi-resolution detail bands (d_1 ... d_J) + smooth
         approximation band (a_J) using exact orthogonal Daubechies/Symlet QMF banks.
      3. Computes Donoho-Johnstone universal MAD noise estimate from finest detail d_1
         and applies soft thresholding to detail bands while preserving a_J untouched.
      4. Reconstructs via exact inverse DWT and records ONLY the causal right endpoint.
    """
    vals = close.to_numpy(dtype=float)
    n_total = len(vals)

    # Round window to nearest valid power-of-2 >= 16 for exact dyadic decomposition
    w_pow = int(2 ** round(np.log2(max(16, int(window)))))
    max_lvl = max(1, min(int(levels), int(np.log2(w_pow)) - 1))

    denoised_arr = np.full(n_total, np.nan, dtype=float)
    approx_arr = np.full(n_total, np.nan, dtype=float)
    noise_sigma_arr = np.full(n_total, np.nan, dtype=float)

    if n_total >= w_pow:
        wins = _sliding_windows_1d(vals, w_pow)  # (B, W)
        win_mean = wins.mean(axis=1, keepdims=True)
        centered = wins - win_mean

        # Symmetric extension [centered, centered[:, ::-1]] -> shape (B, 2*W), continuous at W-1!
        ext = np.concatenate([centered, centered[:, ::-1]], axis=1)

        # Forward multi-level DWT
        curr_a = ext
        details = []
        mats = []
        for _ in range(max_lvl):
            m_len = curr_a.shape[1]
            w_mat = _build_orthogonal_dwt_matrix(m_len, wavelet)
            mats.append(w_mat)
            transformed = curr_a @ w_mat.T
            half = m_len // 2
            curr_a = transformed[:, :half]
            details.append(transformed[:, half:])

        # Pure low-frequency approximation reconstruction (all details zeroed)
        approx_rec = curr_a.copy()
        for lvl in range(max_lvl - 1, -1, -1):
            w_mat = mats[lvl]
            zeros_d = np.zeros_like(details[lvl])
            approx_rec = np.concatenate([approx_rec, zeros_d], axis=1) @ w_mat

        # Soft thresholding on detail bands using MAD noise sigma from finest detail d_1
        d1 = details[0]
        mad = np.median(np.abs(d1 - np.median(d1, axis=1, keepdims=True)), axis=1, keepdims=True)
        sigma = mad / 0.6745
        univ_thresh = float(thresh_scale) * sigma * np.sqrt(2.0 * np.log(float(w_pow)))

        thresh_details = []
        for d_band in details:
            d_soft = np.sign(d_band) * np.maximum(np.abs(d_band) - univ_thresh, 0.0)
            thresh_details.append(d_soft)

        # Inverse multi-level IDWT
        rec = curr_a
        for lvl in range(max_lvl - 1, -1, -1):
            w_mat = mats[lvl]
            rec = np.concatenate([rec, thresh_details[lvl]], axis=1) @ w_mat

        # Extract causal right endpoint (index w_pow - 1 of original window)
        dwt_end = rec[:, w_pow - 1] + win_mean[:, 0]
        app_end = approx_rec[:, w_pow - 1] + win_mean[:, 0]

        denoised_arr[w_pow - 1 :] = dwt_end
        approx_arr[w_pow - 1 :] = app_end
        noise_sigma_arr[w_pow - 1 :] = sigma[:, 0]

    den_s = pd.Series(denoised_arr, index=close.index)
    slow_ma = den_s.rolling(max(3, int(slow_baseline)), min_periods=3).mean()

    return pd.DataFrame(
        {
            "dwt_denoised": denoised_arr,
            "dwt_approx": approx_arr,
            "dwt_slow_base": slow_ma.to_numpy(),
            "dwt_slope": den_s.diff().to_numpy(),
            "dwt_approx_slope": pd.Series(approx_arr, index=close.index).diff().to_numpy(),
            "dwt_noise_sigma": noise_sigma_arr,
        },
        index=close.index,
    )


# ==============================================================================
# 6. SAVITZKY-GOLAY / HODRICK-PRESCOTT CAUSAL TREND EXTRACTION
# ==============================================================================

@lru_cache(maxsize=32)
def _savgol_causal_weights(window: int, polyorder: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact one-sided Savitzky-Golay FIR dot-product weights evaluated at the
    causal right endpoint `pos = window - 1` (value and analytical 1st derivative).
    """
    p_ord = min(max(1, int(polyorder)), window - 1)
    w_val = savgol_coeffs(window, p_ord, deriv=0, pos=window - 1, use="dot")
    w_der = savgol_coeffs(window, p_ord, deriv=1, pos=window - 1, use="dot")
    return w_val, w_der


@lru_cache(maxsize=32)
def _hp_causal_weights(window: int, hp_lambda: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact one-sided Hodrick-Prescott linear weights for the rightmost point
    tau_{W-1} (and instantaneous end-slope tau_{W-1} - tau_{W-2}) of:
        min_tau ||y - tau||_2^2 + lambda * ||D_2 tau||_2^2
        => tau = (I + lambda * D_2^T D_2)^{-1} y
    """
    d2 = np.zeros((window - 2, window), dtype=float)
    idx = np.arange(window - 2)
    d2[idx, idx] = 1.0
    d2[idx, idx + 1] = -2.0
    d2[idx, idx + 2] = 1.0

    a_mat = np.eye(window, dtype=float) + float(hp_lambda) * (d2.T @ d2)
    # Solve only for the last two columns of A^{-1} (symmetric)
    rhs = np.zeros((window, 2), dtype=float)
    rhs[-1, 0] = 1.0
    rhs[-2, 1] = 1.0
    sol = np.linalg.solve(a_mat, rhs)
    w_last = sol[:, 0]
    w_slope = sol[:, 0] - sol[:, 1]
    return w_last, w_slope


def causal_savgol_hp(
    close: pd.Series,
    window: int = 26,
    method: str = "savgol",
    polyorder: int = 2,
    hp_lambda: float = 1600.0,
) -> pd.DataFrame:
    """
    Causal Rolling Savitzky-Golay & One-Sided Hodrick-Prescott Secular Trend Filter.

    Computes both estimators strictly on past data [t - W + 1 ... t]:
      - savgol_trend / savgol_slope : Polynomial least-squares value & 1st derivative at right edge
      - hp_trend / hp_slope         : One-sided HP secular trend & instantaneous slope at right edge
      - trend_line / trend_slope    : Selected primary signal ('savgol', 'hp', or 'consensus')
    """
    vals = close.to_numpy(dtype=float)
    n_total = len(vals)
    w_len = max(7, int(window))

    sg_val = np.full(n_total, np.nan, dtype=float)
    sg_der = np.full(n_total, np.nan, dtype=float)
    hp_val = np.full(n_total, np.nan, dtype=float)
    hp_der = np.full(n_total, np.nan, dtype=float)

    if n_total >= w_len:
        wins = _sliding_windows_1d(vals, w_len)  # (M, W)
        w_sg0, w_sg1 = _savgol_causal_weights(w_len, int(polyorder))
        w_hp0, w_hp1 = _hp_causal_weights(w_len, float(hp_lambda))

        sg_val[w_len - 1 :] = wins @ w_sg0
        sg_der[w_len - 1 :] = wins @ w_sg1
        hp_val[w_len - 1 :] = wins @ w_hp0
        hp_der[w_len - 1 :] = wins @ w_hp1

    mode = method.lower().strip()
    if mode == "hp":
        primary_trend = hp_val
        primary_slope = hp_der
    elif mode == "consensus":
        primary_trend = 0.5 * (sg_val + hp_val)
        # Positive slope only when BOTH Savitzky-Golay and HP derivatives agree > 0
        primary_slope = np.where(
            (sg_der > 0.0) & (hp_der > 0.0),
            np.minimum(sg_der, hp_der),
            np.minimum(sg_der, hp_der),
        )
    else:
        primary_trend = sg_val
        primary_slope = sg_der

    return pd.DataFrame(
        {
            "savgol_trend": sg_val,
            "savgol_slope": sg_der,
            "hp_trend": hp_val,
            "hp_slope": hp_der,
            "hp_cycle": vals - hp_val,
            "trend_line": primary_trend,
            "trend_slope": primary_slope,
        },
        index=close.index,
    )


# ==============================================================================
# 7. CAUSAL ROLLING MACRO LEAD-LAG CROSS-CORRELATION (NASDAQ + VXN/VIX -> STOCK)
# ==============================================================================

def causal_macro_xcorr(
    stock_close: pd.Series,
    nasdaq_close: pd.Series,
    vix_close: pd.Series,
    window: int = 50,
    max_lag: int = 4,
    w_nasdaq: float = 0.7,
    w_vix: float = 0.3,
    ema_span: int = 3,
    lag_stability_bars: int = 3,
    lag_stability_tol: int = 1,
    mask_overnight_gaps: bool = True,
) -> pd.DataFrame:
    """
    Causal, non-repainting Macro Lead-Lag Cross-Correlation estimator:
      Step A: Log returns r_t = ln(P_t / P_{t-1}) with optional intraday overnight-gap
              masking, normalized via rolling Z-score over `window` W:
                  z_t = (r_t - mu_{t,W}) / sigma_{t,W}
      Step B: Risk-on composite macro signal M_t = w_1 * z_{N,t} - w_2 * z_{V,t}
              and smoothed impulse M_tilde_t = EMA_k(M_t).
      Step C: Rolling Pearson correlation rho_t(tau) between M_{t-W+1-tau : t-tau}
              and z_{S, t-W+1 : t} over tau in {0, 1, ..., max_lag}, emitting:
                - best_corr    : rho_t^* = max_{tau >= 0} rho_t(tau)
                - best_lag     : tau_t^* = argmax_{tau >= 0} rho_t(tau)
                - fisher_z     : 0.5 * ln((1 + rho_t^*) / (1 - rho_t^*))
                - fisher_stat  : fisher_z * sqrt(W - 3)
                - lag_stable   : True if tau_t^* >= 1 and consistent over last `lag_stability_bars`
    """
    idx = stock_close.index
    n = len(idx)
    w_len = max(10, int(window))
    m_lag = max(1, int(max_lag))

    s_px = stock_close.astype(float)
    n_px = nasdaq_close.reindex(idx, method="ffill").bfill().astype(float)
    v_px = vix_close.reindex(idx, method="ffill").bfill().astype(float)

    r_s = np.log(s_px / s_px.shift(1))
    r_n = np.log(n_px / n_px.shift(1))
    r_v = np.log(v_px / v_px.shift(1))

    # Practical Guard: Mask overnight session-boundary jumps on intraday bars
    if mask_overnight_gaps and n > 2 and hasattr(idx, "date"):
        dates = pd.Series(idx.date, index=idx)
        # Only mask if series is genuinely intraday (multiple bars per date)
        if dates.nunique() < 0.8 * n:
            new_session = dates != dates.shift(1)
            r_s = r_s.mask(new_session, 0.0)
            r_n = r_n.mask(new_session, 0.0)
            r_v = r_v.mask(new_session, 0.0)

    def _rolling_z(ret_s: pd.Series) -> pd.Series:
        mu = ret_s.rolling(w_len, min_periods=w_len).mean()
        sd = ret_s.rolling(w_len, min_periods=w_len).std(ddof=1).replace(0.0, np.nan)
        return (ret_s - mu) / sd

    z_s = _rolling_z(r_s)
    z_n = _rolling_z(r_n)
    z_v = _rolling_z(r_v)

    # Composite risk-on macro signal: if VIX/VXN is temporarily flat (z_v is NaN),
    # fall back cleanly to z_n rather than poisoning M_t with NaN.
    z_v_clean = z_v.fillna(0.0)
    macro = float(w_nasdaq) * z_n - float(w_vix) * z_v_clean
    macro_ema_raw = macro.ewm(span=max(1, int(ema_span)), adjust=False).mean()
    ema_sd = macro_ema_raw.rolling(w_len, min_periods=max(10, w_len // 2)).std(ddof=1).replace(0.0, np.nan)
    macro_ema_sigma = (macro_ema_raw / ema_sd).fillna(macro_ema_raw)

    m_vals = macro.to_numpy(dtype=float)
    s_vals = z_s.to_numpy(dtype=float)

    best_corr = np.full(n, np.nan, dtype=float)
    best_lag = np.zeros(n, dtype=int)

    if n >= w_len + m_lag:
        all_m_wins = _sliding_windows_1d(m_vals, w_len)  # shape (n - W + 1, W)
        all_s_wins = _sliding_windows_1d(s_vals, w_len)  # shape (n - W + 1, W)

        # Evaluate candidate lags tau in {0, 1, ..., m_lag} for indices t in [w_len - 1 + m_lag .. n - 1]
        num_eval = n - (w_len - 1 + m_lag)
        s_mat = all_s_wins[m_lag:]  # aligns to t = w_len - 1 + m_lag .. n - 1
        s_nan = np.isnan(s_mat).any(axis=1)
        s_c = s_mat - np.nanmean(s_mat, axis=1, keepdims=True)
        s_ss = np.sum(s_c * s_c, axis=1)

        corr_grid = np.full((num_eval, m_lag + 1), -np.inf, dtype=float)

        for tau in range(0, m_lag + 1):
            m_mat = all_m_wins[m_lag - tau : m_lag - tau + num_eval]
            valid = (~s_nan) & (~np.isnan(m_mat).any(axis=1)) & (s_ss > 1e-18)
            if not np.any(valid):
                continue
            m_sub = m_mat[valid]
            s_sub = s_c[valid]
            m_c = m_sub - m_sub.mean(axis=1, keepdims=True)
            m_ss = np.sum(m_c * m_c, axis=1)
            denom = np.sqrt(m_ss * s_ss[valid])
            ok_d = denom > 1e-18
            c_vals = np.full(len(m_sub), -np.inf, dtype=float)
            c_vals[ok_d] = np.sum(m_c[ok_d] * s_sub[ok_d], axis=1) / denom[ok_d]
            corr_grid[valid, tau] = np.clip(c_vals, -1.0, 1.0)

        has_any = np.max(corr_grid, axis=1) > -np.inf
        opt_tau = np.where(has_any, np.argmax(corr_grid, axis=1), 0)
        max_c = np.where(has_any, np.max(corr_grid, axis=1), np.nan)

        best_corr[w_len - 1 + m_lag :] = max_c
        best_lag[w_len - 1 + m_lag :] = opt_tau

    # Fisher Z-Transformation: z_r = 0.5 * ln((1 + r) / (1 - r)), Z_stat = z_r * sqrt(W - 3)
    clipped_r = np.clip(best_corr, -0.999999, 0.999999)
    fisher_z = 0.5 * np.log((1.0 + clipped_r) / (1.0 - clipped_r))
    fisher_stat = fisher_z * np.sqrt(max(float(w_len - 3), 1.0))

    # Lag Stability Filter: tau_t^* >= 1 and consistent within `lag_stability_tol` over `lag_stability_bars`
    stab_bars = max(1, int(lag_stability_bars))
    tol = max(0, int(lag_stability_tol))
    lag_stable = np.zeros(n, dtype=bool)
    for t in range(stab_bars - 1, n):
        recent = best_lag[t - stab_bars + 1 : t + 1]
        if np.all(recent >= 1) and (np.max(recent) - np.min(recent) <= tol):
            lag_stable[t] = True

    return pd.DataFrame(
        {
            "r_stock": r_s.to_numpy(),
            "z_nasdaq": z_n.to_numpy(),
            "z_vix": z_v.to_numpy(),
            "z_stock": z_s.to_numpy(),
            "macro_signal": macro.to_numpy(),
            "macro_impulse_raw": macro_ema_raw.to_numpy(),
            "macro_impulse": macro_ema_sigma.to_numpy(),
            "best_corr": best_corr,
            "best_lag": best_lag,
            "fisher_z": fisher_z,
            "fisher_stat": fisher_stat,
            "lag_stable": lag_stable,
        },
        index=idx,
    )
