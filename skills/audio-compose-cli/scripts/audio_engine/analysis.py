"""Acoustic metrics, LUFS/true-peak analysis, spectral bands, stereo ILD/ITD (GCC-PHAT), silence & onset detection."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pyloudnorm as pyln
from scipy import signal

from .model import (
    AudioBuffer,
    EPS,
    ValidationError,
    linear_to_db,
    require_finite_num,
    require_strict_int,
    sec_to_frames,
)

SPECTRAL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub_20_80", 20.0, 80.0),
    ("low_80_250", 80.0, 250.0),
    ("low_mid_250_1000", 250.0, 1000.0),
    ("mid_1000_4000", 1000.0, 4000.0),
    ("sibilance_4000_8000", 4000.0, 8000.0),
    ("air_8000_16000", 8000.0, 16000.0),
    ("ultra_16000_22000", 16000.0, 22000.0),
)


def compute_true_peak_dbtp(samples: np.ndarray, sample_rate: int, *, oversample: int = 4) -> float | None:
    """Estimate ITU-R BS.1770 true peak via polyphase oversampling in float64."""
    if samples.size == 0:
        return None
    x = np.asarray(samples, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        return None
    peak = float(np.max(np.abs(x)))
    if peak <= 0.0:
        return None
    if x.shape[0] < 8:
        return linear_to_db(peak)
    # Process in chunks to keep memory bounded on long files
    chunk_frames = max(sample_rate * 10, 65536)
    pad = 64
    max_tp = peak
    n = x.shape[0]
    for start in range(0, n, chunk_frames):
        s0 = max(0, start - pad)
        s1 = min(n, start + chunk_frames + pad)
        seg = x[s0:s1]
        up = signal.resample_poly(seg, oversample, 1, axis=0)
        trim_l = (start - s0) * oversample
        trim_r = up.shape[0] - (s1 - min(n, start + chunk_frames)) * oversample
        core = up[trim_l:trim_r] if trim_r > trim_l else up
        if core.size:
            seg_peak = float(np.max(np.abs(core)))
            if seg_peak > max_tp:
                max_tp = seg_peak
    return linear_to_db(max_tp)


def compute_integrated_lufs(samples: np.ndarray, sample_rate: int) -> tuple[float | None, str | None]:
    """Compute ITU-R BS.1770-4 integrated loudness via pyloudnorm; return (lufs, note)."""
    if samples.size == 0:
        return None, "empty_audio"
    x = np.asarray(samples, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        return None, "nonfinite_samples"
    if float(np.max(np.abs(x))) <= 1e-12:
        return None, "digital_silence"
    # pyloudnorm requires block_size (default 0.4s) <= duration
    min_frames = int(math.ceil(0.4 * sample_rate))
    if x.shape[0] < min_frames:
        return None, "duration_below_400ms_block"
    try:
        meter = pyln.Meter(sample_rate)
        val = float(meter.integrated_loudness(x))
        if not math.isfinite(val):
            return None, "below_gating_threshold"
        return val, None
    except Exception as exc:
        return None, f"lufs_error:{exc}"


def _k_weight_signal(x64: np.ndarray, sample_rate: int) -> np.ndarray | None:
    """Apply ITU-R BS.1770-4 K-weighting (pre-filter shelf + RLB highpass), returning None if unsupported/nonfinite."""
    if sample_rate < 8000:
        return None
    meter = pyln.Meter(sample_rate)
    y = x64.copy()
    filters_map = getattr(meter, "_filters", None)
    if isinstance(filters_map, dict) and filters_map:
        for flt in filters_map.values():
            b = getattr(flt, "b", None)
            a = getattr(flt, "a", None)
            if b is None or a is None:
                return None
            y = signal.lfilter(b, a, y, axis=0)
    else:
        for kind, params in (
            ("high_shelf", (4.0, 1.0 / math.sqrt(2.0), 1500.0)),
            ("high_pass", (0.0, 0.5, 38.0)),
        ):
            flt = pyln.IIRfilter(params[0], params[1], params[2], sample_rate, kind)
            y = signal.lfilter(flt.b, flt.a, y, axis=0)
    if not np.all(np.isfinite(y)):
        return None
    return y


def compute_loudness_timeline(
    samples: np.ndarray,
    sample_rate: int,
    *,
    hop_ms: float = 100.0,
    include_series: bool = False,
) -> dict[str, Any]:
    """Compute EBU Tech 3341 Momentary (400 ms) and Short-Term (3 s) LUFS dynamics and LRA."""
    def _empty_result(note: str) -> dict[str, Any]:
        return {
            "hop_ms": float(hop_ms) if isinstance(hop_ms, (int, float)) and not isinstance(hop_ms, bool) and math.isfinite(float(hop_ms)) else 100.0,
            "max_momentary_lufs": None,
            "max_momentary_at_s": None,
            "max_short_term_lufs": None,
            "max_short_term_at_s": None,
            "loudness_range_lu": None,
            "max_momentary_jump_db": None,
            "max_momentary_jump_at_s": None,
            "note": note,
        }

    if isinstance(hop_ms, bool) or not isinstance(hop_ms, (int, float)) or not math.isfinite(float(hop_ms)) or float(hop_ms) <= 0.0:
        raise ValidationError(f"hop_ms must be a finite positive number, got {hop_ms!r}")
    if samples.size == 0:
        return _empty_result("empty_audio")
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, np.newaxis]
    if x.shape[1] not in (1, 2):
        return _empty_result("loudness_timeline_only_supported_for_mono_or_stereo")
    if sample_rate < 8000:
        return _empty_result("unsupported_sample_rate_for_k_weighting")
    if not np.all(np.isfinite(x)) or float(np.max(np.abs(x))) <= 1e-12:
        return _empty_result("digital_silence_or_nonfinite")

    n_frames = x.shape[0]
    m_win = int(round(0.4 * sample_rate))
    st_win = int(round(3.0 * sample_rate))
    hop = max(int(round(hop_ms * sample_rate / 1000.0)), 1)

    if n_frames < m_win:
        return _empty_result("duration_below_400ms_momentary_window")

    y = _k_weight_signal(x, sample_rate)
    if y is None:
        return _empty_result("k_weighting_nonfinite")

    # Sum of channel powers (BS.1770-4 channel weight = 1.0 for mono and stereo)
    ch_power = np.sum(y * y, axis=1)
    if not np.all(np.isfinite(ch_power)):
        return _empty_result("k_weighting_nonfinite")
    csum = np.concatenate([[0.0], np.cumsum(ch_power, dtype=np.float64)])
    if not math.isfinite(float(csum[-1])):
        return _empty_result("k_weighting_nonfinite")

    # Momentary (400 ms) sliding windows, always including the exact trailing full window
    m_starts = np.arange(0, n_frames - m_win + 1, hop, dtype=np.int64)
    last_m = n_frames - m_win
    if m_starts.size == 0 or int(m_starts[-1]) != last_m:
        m_starts = np.append(m_starts, last_m)
    m_means = (csum[m_starts + m_win] - csum[m_starts]) / float(m_win)
    m_lufs = np.where(m_means > 1e-18, -0.691 + 10.0 * np.log10(np.maximum(m_means, 1e-18)), -120.0)
    m_peak_idx = int(np.argmax(m_lufs))
    max_m = float(m_lufs[m_peak_idx])
    max_m_at_s = float(m_starts[m_peak_idx]) / float(sample_rate)

    # Momentary positive jumps between consecutive windows (ignoring near-silence floor < -65 LUFS)
    max_jump: float | None = None
    max_jump_at_s: float | None = None
    if m_lufs.size >= 2:
        valid_pair = (m_lufs[:-1] > -65.0) & (m_lufs[1:] > -65.0)
        if np.any(valid_pair):
            diffs = np.where(valid_pair, m_lufs[1:] - m_lufs[:-1], -1e9)
            j_idx = int(np.argmax(diffs))
            if diffs[j_idx] > -1e8:
                max_jump = round(float(max(diffs[j_idx], 0.0)), 4)
                max_jump_at_s = round(float(m_starts[j_idx + 1]) / float(sample_rate), 4)

    # Short-term (3.0 s) sliding windows & EBU R128 LRA
    max_st: float | None = None
    max_st_at_s: float | None = None
    lra_lu: float | None = None
    st_starts_max = np.empty(0, dtype=np.int64)
    st_lufs_max = np.empty(0, dtype=np.float64)
    if n_frames >= st_win:
        # Uniform hop grid for unbiased LRA percentile distribution
        st_starts_reg = np.arange(0, n_frames - st_win + 1, hop, dtype=np.int64)
        st_means_reg = (csum[st_starts_reg + st_win] - csum[st_starts_reg]) / float(st_win)
        st_lufs_reg = np.where(st_means_reg > 1e-18, -0.691 + 10.0 * np.log10(np.maximum(st_means_reg, 1e-18)), -120.0)

        # Include exact trailing window when searching for max short-term peak
        last_st = n_frames - st_win
        if st_starts_reg.size == 0 or int(st_starts_reg[-1]) != last_st:
            st_starts_max = np.append(st_starts_reg, last_st)
            st_means_max = (csum[st_starts_max + st_win] - csum[st_starts_max]) / float(st_win)
            st_lufs_max = np.where(st_means_max > 1e-18, -0.691 + 10.0 * np.log10(np.maximum(st_means_max, 1e-18)), -120.0)
        else:
            st_starts_max = st_starts_reg
            st_lufs_max = st_lufs_reg

        st_idx = int(np.argmax(st_lufs_max))
        st_peak_val = float(st_lufs_max[st_idx])
        if st_peak_val > -119.0:
            max_st = round(st_peak_val, 4)
            max_st_at_s = round(float(st_starts_max[st_idx]) / float(sample_rate), 4)

        # EBU Tech 3342 LRA: absolute gate -70 LUFS, relative gate -20 LU below ungated mean, P95 - P10
        abs_mask = st_lufs_reg > -70.0
        if np.any(abs_mask):
            abs_mean_pow = float(np.mean(st_means_reg[abs_mask]))
            rel_thresh = -0.691 + 10.0 * math.log10(max(abs_mean_pow, 1e-18)) - 20.0
            rel_vals = st_lufs_reg[abs_mask & (st_lufs_reg >= rel_thresh)]
            if rel_vals.size >= 2:
                lra_lu = round(float(np.percentile(rel_vals, 95) - np.percentile(rel_vals, 10)), 4)
            elif rel_vals.size == 1:
                lra_lu = 0.0

    out: dict[str, Any] = {
        "hop_ms": float(hop_ms),
        "max_momentary_lufs": round(max_m, 4) if max_m > -119.0 else None,
        "max_momentary_at_s": round(max_m_at_s, 4) if max_m > -119.0 else None,
        "max_short_term_lufs": max_st,
        "max_short_term_at_s": max_st_at_s,
        "loudness_range_lu": lra_lu,
        "max_momentary_jump_db": max_jump,
        "max_momentary_jump_at_s": max_jump_at_s,
        "note": None if n_frames >= st_win else "duration_below_3s_short_term_window",
    }
    if include_series:
        out["momentary_series"] = [
            {"at_s": round(float(s) / float(sample_rate), 4), "lufs_m": round(float(v), 3) if v > -119.0 else None}
            for s, v in zip(m_starts, m_lufs)
        ]
        out["short_term_series"] = [
            {"at_s": round(float(s) / float(sample_rate), 4), "lufs_s": round(float(v), 3) if v > -119.0 else None}
            for s, v in zip(st_starts_max, st_lufs_max)
        ]
    return out


def compute_spectral_bands_per_channel(samples: np.ndarray, sample_rate: int) -> list[dict[str, float | None]]:
    """Compute Welch PSD band levels in dBFS independently for each channel."""
    x64 = np.asarray(samples, dtype=np.float64)
    if x64.ndim == 1:
        x64 = x64[:, np.newaxis]
    return [compute_spectral_bands(x64[:, c : c + 1], sample_rate) for c in range(x64.shape[1])]


def compute_spectral_bands(samples: np.ndarray, sample_rate: int) -> dict[str, float | None]:
    """Compute channel-power-averaged Welch PSD band levels in dBFS (anti-phase stereo safe)."""
    if samples.shape[0] < 64:
        return {name: None for name, _, _ in SPECTRAL_BANDS}
    x64 = np.asarray(samples, dtype=np.float64)
    if float(np.max(np.abs(x64))) <= 1e-12:
        return {name: None for name, _, _ in SPECTRAL_BANDS}
    nperseg = min(4096, x64.shape[0])
    psd_acc: np.ndarray | None = None
    freqs: np.ndarray | None = None
    for c in range(x64.shape[1]):
        f_c, p_c = signal.welch(x64[:, c], fs=sample_rate, nperseg=nperseg, scaling="density")
        freqs = f_c
        psd_acc = p_c if psd_acc is None else (psd_acc + p_c)
    assert freqs is not None and psd_acc is not None
    psd = psd_acc / float(x64.shape[1])
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    nyq = sample_rate * 0.5
    out: dict[str, float | None] = {}
    for name, f0, f1 in SPECTRAL_BANDS:
        if f0 >= nyq:
            out[name] = None
            continue
        mask = (freqs >= f0) & (freqs < min(f1, nyq))
        if not np.any(mask):
            out[name] = None
            continue
        band_power = float(np.sum(psd[mask]) * df)
        band_rms = math.sqrt(max(band_power, 0.0))
        out[name] = linear_to_db(band_rms)
    return out


def estimate_itd_gcc_phat(
    left: np.ndarray,
    right: np.ndarray,
    sample_rate: int,
    *,
    max_lag_ms: float = 10.0,
    min_confidence: float = 0.50,
) -> dict[str, Any]:
    """Estimate ITD = t_right - t_left via GCC-PHAT. Positive means right arrives later (source on left)."""
    l64 = np.asarray(left, dtype=np.float64)
    r64 = np.asarray(right, dtype=np.float64)
    if l64.size < 64 or float(np.std(l64)) < 1e-9 or float(np.std(r64)) < 1e-9:
        return {"itd_ms": None, "itd_frames": None, "itd_confidence": 0.0, "itd_note": "insufficient_signal"}

    # Use up to 6 seconds from the highest-energy region for bounded FFT cost
    max_samples = min(l64.size, sample_rate * 6)
    if l64.size > max_samples:
        step = max(sample_rate // 2, 1)
        best_start = 0
        best_e = -1.0
        for s in range(0, l64.size - max_samples + 1, step):
            e = float(np.mean(l64[s : s + max_samples] ** 2 + r64[s : s + max_samples] ** 2))
            if e > best_e:
                best_e = e
                best_start = s
        l64 = l64[best_start : best_start + max_samples]
        r64 = r64[best_start : best_start + max_samples]

    l64 = l64 - np.mean(l64)
    r64 = r64 - np.mean(r64)
    n_fft = 1 << int(math.ceil(math.log2(l64.size * 2)))
    fl = np.fft.rfft(l64, n=n_fft)
    fr = np.fft.rfft(r64, n=n_fft)
    cross = fr * np.conj(fl)
    denom = np.abs(cross) + EPS
    cc = np.fft.irfft(cross / denom, n=n_fft)

    max_lag = min(int(math.ceil(max_lag_ms * sample_rate / 1000.0)), n_fft // 2 - 1)
    if max_lag < 1:
        return {"itd_ms": None, "itd_frames": None, "itd_confidence": 0.0, "itd_note": "lag_window_too_small"}

    pos_part = cc[: max_lag + 1]
    neg_part = cc[-max_lag:]
    lags = np.concatenate([np.arange(-max_lag, 0), np.arange(0, max_lag + 1)])
    window = np.concatenate([neg_part, pos_part])

    peak_idx = int(np.argmax(window))
    peak_val = float(window[peak_idx])
    mask = np.ones(window.size, dtype=bool)
    mask[max(0, peak_idx - 2) : min(window.size, peak_idx + 3)] = False
    noise_rms = float(np.sqrt(np.mean(window[mask] ** 2))) if np.any(mask) else EPS
    snr = peak_val / max(noise_rms, EPS)

    # Calibrate against extreme-value maximum of uncorrelated Gaussian noise (~sqrt(2*ln(M)))
    expected_noise_max = math.sqrt(2.0 * math.log(max(window.size, 3)))
    snr_floor = max(expected_noise_max * 1.65, 5.5)
    excess = max(snr - snr_floor, 0.0)
    confidence = float(1.0 - math.exp(-excess / 4.0)) if (peak_val > 0 and excess > 0.0) else 0.0

    lag_frames = float(lags[peak_idx])
    if 0 < peak_idx < window.size - 1:
        y0, y1, y2 = float(window[peak_idx - 1]), float(window[peak_idx]), float(window[peak_idx + 1])
        d = y0 - 2.0 * y1 + y2
        if abs(d) > EPS:
            delta = 0.5 * (y0 - y2) / d
            if abs(delta) <= 1.0:
                lag_frames += delta

    if confidence < min_confidence:
        return {
            "itd_ms": None,
            "itd_frames": None,
            "itd_confidence": round(confidence, 4),
            "itd_note": "low_correlation_confidence",
        }
    return {
        "itd_ms": round(lag_frames * 1000.0 / float(sample_rate), 4),
        "itd_frames": round(lag_frames, 3),
        "itd_confidence": round(confidence, 4),
        "itd_note": None,
    }


def compute_band_stereo_metrics(
    left: np.ndarray,
    right: np.ndarray,
    sample_rate: int,
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    """Compute per-band L/R zero-lag correlation and mono-folddown loss (dB) via full-coverage Welch CSD/PSD."""
    empty_corr: dict[str, float | None] = {name: None for name, _, _ in SPECTRAL_BANDS}
    empty_loss: dict[str, float | None] = {name: None for name, _, _ in SPECTRAL_BANDS}
    if left.size < 64 or right.size != left.size:
        return empty_corr, empty_loss
    l64 = np.asarray(left, dtype=np.float64)
    r64 = np.asarray(right, dtype=np.float64)
    if not (np.all(np.isfinite(l64)) and np.all(np.isfinite(r64))):
        return empty_corr, empty_loss
    if float(np.max(np.abs(l64))) <= 1e-12 and float(np.max(np.abs(r64))) <= 1e-12:
        return empty_corr, empty_loss
    n = l64.size
    nperseg = min(4096, n)
    hop = max(nperseg // 2, 1)
    # Build 50% overlapping window starts and always append the exact trailing window [n - nperseg, n)
    starts = list(range(0, n - nperseg + 1, hop))
    last_s = n - nperseg
    if not starts or starts[-1] != last_s:
        starts.append(last_s)
    win = np.hanning(nperseg).astype(np.float64)
    win_norm = float(np.sum(win * win))
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / float(sample_rate))
    p_ll = np.zeros(freqs.size, dtype=np.float64)
    p_rr = np.zeros(freqs.size, dtype=np.float64)
    s_lr_re = np.zeros(freqs.size, dtype=np.float64)
    for s0 in starts:
        sl = l64[s0 : s0 + nperseg]
        sr_seg = r64[s0 : s0 + nperseg]
        sl_w = (sl - np.mean(sl)) * win
        sr_w = (sr_seg - np.mean(sr_seg)) * win
        fl = np.fft.rfft(sl_w)
        fr = np.fft.rfft(sr_w)
        p_ll += np.real(fl * np.conj(fl))
        p_rr += np.real(fr * np.conj(fr))
        s_lr_re += np.real(fl * np.conj(fr))
    scale = 1.0 / max(len(starts) * win_norm * float(sample_rate), EPS)
    p_ll *= scale
    p_rr *= scale
    s_lr_re *= scale
    # Double interior one-sided bins (Parseval equivalence with Welch one-sided scaling)
    if freqs.size > 2:
        p_ll[1:-1] *= 2.0
        p_rr[1:-1] *= 2.0
        s_lr_re[1:-1] *= 2.0

    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    nyq = sample_rate * 0.5
    total_stereo_pow = 0.5 * (float(np.sum(p_ll)) + float(np.sum(p_rr))) * df
    # Relative band power gate (-60 dB below full-band power) prevents Hann sidelobe leakage from forging false band readings
    band_power_floor = max(1e-18, total_stereo_pow * 1e-6)

    band_corr: dict[str, float | None] = {}
    band_loss: dict[str, float | None] = {}
    for name, f0, f1 in SPECTRAL_BANDS:
        if f0 >= nyq:
            band_corr[name] = None
            band_loss[name] = None
            continue
        mask = (freqs >= f0) & (freqs < min(f1, nyq))
        if not np.any(mask):
            band_corr[name] = None
            band_loss[name] = None
            continue
        var_l = max(float(np.sum(p_ll[mask])) * df, 0.0)
        var_r = max(float(np.sum(p_rr[mask])) * df, 0.0)
        cov_lr = float(np.sum(s_lr_re[mask])) * df
        p_stereo = 0.5 * (var_l + var_r)
        if p_stereo < band_power_floor:
            band_corr[name] = None
            band_loss[name] = None
            continue
        # Mono power E[(0.5*(L+R))^2] = 0.25*(var_l + var_r + 2*cov_lr)
        p_mono = max(0.25 * (var_l + var_r + 2.0 * cov_lr), 0.0)
        ratio = max(p_mono / p_stereo, 1e-6)
        loss_db = max(0.0, -10.0 * math.log10(ratio))
        band_loss[name] = round(min(loss_db, 60.0), 4)
        ch_floor = max(1e-18, p_stereo * 1e-4)
        if var_l >= ch_floor and var_r >= ch_floor:
            r_val = max(-1.0, min(1.0, cov_lr / math.sqrt(var_l * var_r)))
            band_corr[name] = round(r_val, 4)
        else:
            band_corr[name] = None
    return band_corr, band_loss


def analyze_stereo(
    buf: AudioBuffer,
    *,
    window_ms: float = 250.0,
    silence_db: float = -54.0,
) -> dict[str, Any] | None:
    """Compute ILD (positive = left louder), correlation, ITD, per-band correlation, and mono-folddown diagnostics."""
    if buf.channels != 2 or buf.frames == 0:
        return None
    l64 = buf.samples[:, 0].astype(np.float64)
    r64 = buf.samples[:, 1].astype(np.float64)
    has_nonfinite = not (np.all(np.isfinite(l64)) and np.all(np.isfinite(r64)))
    if has_nonfinite:
        l64 = np.where(np.isfinite(l64), l64, 0.0)
        r64 = np.where(np.isfinite(r64), r64, 0.0)
    rms_l = float(np.sqrt(np.mean(l64 * l64)))
    rms_r = float(np.sqrt(np.mean(r64 * r64)))

    ild_db: float | None = None
    if rms_l > 1e-12 and rms_r > 1e-12:
        ild_db = 20.0 * math.log10(rms_l / rms_r)

    l_centered = l64 - np.mean(l64)
    r_centered = r64 - np.mean(r64)
    denom = math.sqrt(float(np.sum(l_centered ** 2) * np.sum(r_centered ** 2)))
    corr = float(np.sum(l_centered * r_centered) / denom) if denom > EPS else None

    p_stereo_all = 0.5 * (float(np.mean(l64 * l64)) + float(np.mean(r64 * r64)))
    mono_folddown_loss_db: float | None = None
    if not has_nonfinite and p_stereo_all > 1e-18:
        mono_all = 0.5 * (l64 + r64)
        p_mono_all = float(np.mean(mono_all * mono_all))
        mono_folddown_loss_db = round(min(max(0.0, -10.0 * math.log10(max(p_mono_all / p_stereo_all, 1e-6))), 60.0), 4)

    win_frames = max(int(round(window_ms * buf.sample_rate / 1000.0)), 16)
    min_local_win = min(buf.frames, max(16, win_frames // 4))
    n_wins = max(1, int(math.ceil(buf.frames / win_frames)))
    thresh_lin = 10.0 ** (silence_db / 20.0)
    win_ilds: list[float] = []
    left_dom = 0
    right_dom = 0
    local_max_loss: float | None = None
    local_max_loss_at_s: float | None = None
    local_min_corr: float | None = None
    local_min_corr_at_s: float | None = None
    for i in range(n_wins):
        s0 = i * win_frames
        s1 = min(buf.frames, s0 + win_frames)
        lw = l64[s0:s1]
        rw = r64[s0:s1]
        wl = float(np.sqrt(np.mean(lw ** 2)))
        wr = float(np.sqrt(np.mean(rw ** 2)))
        if wl < thresh_lin and wr < thresh_lin:
            continue
        w_ild = 20.0 * math.log10(max(wl, 1e-12) / max(wr, 1e-12))
        win_ilds.append(w_ild)
        if w_ild >= 3.0:
            left_dom += 1
        elif w_ild <= -3.0:
            right_dom += 1
        # Require a statistically meaningful window length for local folddown/correlation extremes
        if not has_nonfinite and (s1 - s0) >= min_local_win:
            p_st_w = 0.5 * (wl * wl + wr * wr)
            if p_st_w > 1e-18:
                mw = 0.5 * (lw + rw)
                p_m_w = float(np.mean(mw * mw))
                w_loss = min(max(0.0, -10.0 * math.log10(max(p_m_w / p_st_w, 1e-6))), 60.0)
                if local_max_loss is None or w_loss > local_max_loss:
                    local_max_loss = w_loss
                    local_max_loss_at_s = s0 / float(buf.sample_rate)
            if wl >= thresh_lin and wr >= thresh_lin:
                lc = lw - np.mean(lw)
                rc = rw - np.mean(rw)
                wd = math.sqrt(float(np.sum(lc * lc) * np.sum(rc * rc)))
                if wd > EPS:
                    wc = max(-1.0, min(1.0, float(np.sum(lc * rc) / wd)))
                    if local_min_corr is None or wc < local_min_corr:
                        local_min_corr = wc
                        local_min_corr_at_s = s0 / float(buf.sample_rate)

    itd_info = estimate_itd_gcc_phat(l64, r64, buf.sample_rate)
    if has_nonfinite:
        band_corr = {name: None for name, _, _ in SPECTRAL_BANDS}
        band_loss = {name: None for name, _, _ in SPECTRAL_BANDS}
    else:
        band_corr, band_loss = compute_band_stereo_metrics(l64, r64, buf.sample_rate)

    return {
        "ild_db": round(ild_db, 4) if ild_db is not None else None,
        "ild_convention": "positive_left_louder",
        "correlation": round(corr, 4) if corr is not None else None,
        "band_correlation": band_corr,
        "mono_folddown_loss_db": mono_folddown_loss_db,
        "band_mono_folddown_loss_db": band_loss,
        "local_mono_folddown_max_loss_db": round(local_max_loss, 4) if local_max_loss is not None else None,
        "local_mono_folddown_max_loss_at_s": round(local_max_loss_at_s, 4) if local_max_loss_at_s is not None else None,
        "local_min_correlation": round(local_min_corr, 4) if local_min_corr is not None else None,
        "local_min_correlation_at_s": round(local_min_corr_at_s, 4) if local_min_corr_at_s is not None else None,
        "window_ms": window_ms,
        "active_windows": len(win_ilds),
        "windowed_ild_median_db": round(float(np.median(win_ilds)), 4) if win_ilds else None,
        "windowed_ild_min_db": round(float(np.min(win_ilds)), 4) if win_ilds else None,
        "windowed_ild_max_db": round(float(np.max(win_ilds)), 4) if win_ilds else None,
        "left_dominant_windows": left_dom,
        "right_dominant_windows": right_dom,
        "itd_convention": "positive_right_delayed_source_left",
        **itd_info,
    }


def analyze_seam(
    buf_a: AudioBuffer,
    buf_b: AudioBuffer,
    *,
    overlap_s: float = 0.05,
    probe_s: float = 0.05,
) -> dict[str, Any]:
    """Diagnose butt-join discontinuity, level step, overlap phase correlation, and crossfade midpoint behavior."""
    overlap_s = require_finite_num("overlap_s", overlap_s)
    probe_s = require_finite_num("probe_s", probe_s)
    if overlap_s < 0.0:
        raise ValidationError(f"overlap_s must be >= 0, got {overlap_s}")
    if probe_s <= 0.0:
        raise ValidationError(f"probe_s must be > 0, got {probe_s}")
    if buf_a.sample_rate != buf_b.sample_rate:
        raise ValidationError(f"Sample rate mismatch for seam analysis: {buf_a.sample_rate} != {buf_b.sample_rate}")
    if buf_a.channels != buf_b.channels:
        raise ValidationError(f"Channel mismatch for seam analysis: {buf_a.channels} != {buf_b.channels}")
    if buf_a.frames < 2 or buf_b.frames < 2:
        raise ValidationError("Seam analysis requires both buffers to have at least 2 frames")

    sr = buf_a.sample_rate
    ch = buf_a.channels
    a64 = buf_a.samples.astype(np.float64)
    b64 = buf_b.samples.astype(np.float64)
    if not (np.all(np.isfinite(a64)) and np.all(np.isfinite(b64))):
        raise ValidationError("Seam analysis inputs must contain only finite samples")

    # Direct butt-join discontinuity
    sample_jump = float(np.max(np.abs(b64[0] - a64[-1])))
    expected_step = 0.5 * ((a64[-1] - a64[-2]) + (b64[1] - b64[0]))
    slope_disc = float(np.max(np.abs((b64[0] - a64[-1]) - expected_step)))

    # Edge RMS / floor step across probe window
    probe_f = max(1, min(sec_to_frames(probe_s, sr), buf_a.frames, buf_b.frames))
    tail_probe = a64[-probe_f:]
    head_probe = b64[:probe_f]
    tail_rms = float(np.sqrt(np.mean(tail_probe * tail_probe)))
    head_rms = float(np.sqrt(np.mean(head_probe * head_probe)))
    tail_rms_db = linear_to_db(tail_rms)
    head_rms_db = linear_to_db(head_rms)
    rms_step_db = (head_rms_db - tail_rms_db) if (head_rms_db is not None and tail_rms_db is not None) else None

    per_ch_step: list[float | None] = []
    for c in range(ch):
        t_db = linear_to_db(float(np.sqrt(np.mean(tail_probe[:, c] ** 2))))
        h_db = linear_to_db(float(np.sqrt(np.mean(head_probe[:, c] ** 2))))
        per_ch_step.append(round(h_db - t_db, 4) if (h_db is not None and t_db is not None) else None)

    # Overlap correlation & simulated midpoint RMS change for linear / equal_power / adaptive
    ov = min(sec_to_frames(overlap_s, sr), buf_a.frames, buf_b.frames)
    overlap_corr: float | None = None
    per_ch_corr: list[float | None] = []
    anti_phase_risk = False
    curve_mid_delta_db: dict[str, float | None] = {"linear": None, "equal_power": None, "adaptive": None}

    if ov >= 2:
        t_ov = a64[-ov:]
        h_ov = b64[:ov]
        t_c = t_ov - np.mean(t_ov, axis=0, keepdims=True)
        h_c = h_ov - np.mean(h_ov, axis=0, keepdims=True)
        denom = math.sqrt(float(np.sum(t_c * t_c) * np.sum(h_c * h_c)))
        if denom > EPS:
            overlap_corr = max(-1.0, min(1.0, float(np.sum(t_c * h_c) / denom)))
        else:
            den_u = math.sqrt(float(np.sum(t_ov * t_ov) * np.sum(h_ov * h_ov)))
            if den_u > EPS:
                overlap_corr = max(-1.0, min(1.0, float(np.sum(t_ov * h_ov) / den_u)))
        per_ch_raw: list[float | None] = []
        for c in range(ch):
            d_c = math.sqrt(float(np.sum(t_c[:, c] ** 2) * np.sum(h_c[:, c] ** 2)))
            if d_c > EPS:
                rc_val = max(-1.0, min(1.0, float(np.sum(t_c[:, c] * h_c[:, c]) / d_c)))
                per_ch_raw.append(rc_val)
                per_ch_corr.append(round(rc_val, 4))
            else:
                du_c = math.sqrt(float(np.sum(t_ov[:, c] ** 2) * np.sum(h_ov[:, c] ** 2)))
                if du_c > EPS:
                    rc_val = max(-1.0, min(1.0, float(np.sum(t_ov[:, c] * h_ov[:, c]) / du_c)))
                    per_ch_raw.append(rc_val)
                    per_ch_corr.append(round(rc_val, 4))
                else:
                    per_ch_raw.append(None)
                    per_ch_corr.append(None)
        anti_phase_risk = bool(
            (overlap_corr is not None and overlap_corr < -0.25)
            or any(c is not None and c < -0.25 for c in per_ch_raw)
        )

        # Simulate central third of crossfade vs mean edge power
        mid_a = ov // 3
        mid_b = max(mid_a + 1, (2 * ov) // 3)
        ref_pow = 0.5 * (float(np.mean(t_ov[mid_a:mid_b] ** 2)) + float(np.mean(h_ov[mid_a:mid_b] ** 2)))
        if ref_pow > 1e-18:
            t_grid = np.linspace(0.0, 1.0, ov, dtype=np.float64)
            # Linear
            w_lin_in = t_grid[:, np.newaxis]
            b_lin = t_ov * (1.0 - w_lin_in) + h_ov * w_lin_in
            p_lin = float(np.mean(b_lin[mid_a:mid_b] ** 2))
            curve_mid_delta_db["linear"] = round(10.0 * math.log10(max(p_lin / ref_pow, 1e-6)), 4)
            # Equal power
            w_ep_in = np.sin(t_grid * (math.pi * 0.5))[:, np.newaxis]
            w_ep_out = np.cos(t_grid * (math.pi * 0.5))[:, np.newaxis]
            b_ep = t_ov * w_ep_out + h_ov * w_ep_in
            p_ep = float(np.mean(b_ep[mid_a:mid_b] ** 2))
            curve_mid_delta_db["equal_power"] = round(10.0 * math.log10(max(p_ep / ref_pow, 1e-6)), 4)
            # Adaptive
            r_eff = max(0.0, min(1.0, overlap_corr)) if overlap_corr is not None else 0.0
            s_c = 0.5 * (1.0 - np.cos(math.pi * t_grid))
            u_o = 1.0 - s_c
            u_i = s_c
            den_a = np.sqrt(np.maximum(u_o * u_o + u_i * u_i + 2.0 * r_eff * u_o * u_i, EPS))
            b_ad = t_ov * (u_o / den_a)[:, np.newaxis] + h_ov * (u_i / den_a)[:, np.newaxis]
            p_ad = float(np.mean(b_ad[mid_a:mid_b] ** 2))
            curve_mid_delta_db["adaptive"] = round(10.0 * math.log10(max(p_ad / ref_pow, 1e-6)), 4)

    warnings: list[str] = []
    if sample_jump >= 0.05:
        warnings.append(f"Large butt-join amplitude jump ({sample_jump:.4f}); use a crossfade to avoid audible click.")
    if rms_step_db is not None and abs(rms_step_db) >= 3.0:
        warnings.append(f"Noticeable level step across seam ({rms_step_db:+.2f} dB); match levels or extend crossfade.")
    if anti_phase_risk:
        warnings.append(
            f"Negative overlap correlation detected (overall={overlap_corr}, per_channel={per_ch_corr}); "
            "crossfade may exhibit phase cancellation."
        )

    if overlap_corr is None:
        rec_curve = "adaptive"
    elif overlap_corr >= 0.70:
        rec_curve = "linear"
    elif overlap_corr <= 0.20:
        rec_curve = "equal_power"
    else:
        rec_curve = "adaptive"

    return {
        "sample_rate": sr,
        "channels": ch,
        "probe_frames": probe_f,
        "overlap_frames": ov,
        "end_sample_jump": round(sample_jump, 6),
        "end_sample_jump_dbfs": round(linear_to_db(sample_jump), 4) if sample_jump > 0.0 else None,
        "slope_discontinuity": round(slope_disc, 6),
        "tail_rms_dbfs": round(tail_rms_db, 4) if tail_rms_db is not None else None,
        "head_rms_dbfs": round(head_rms_db, 4) if head_rms_db is not None else None,
        "rms_step_db": round(rms_step_db, 4) if rms_step_db is not None else None,
        "rms_step_per_channel_db": per_ch_step,
        "overlap_correlation": round(overlap_corr, 4) if overlap_corr is not None else None,
        "overlap_correlation_per_channel": per_ch_corr,
        "anti_phase_risk": anti_phase_risk,
        "simulated_midpoint_delta_db": curve_mid_delta_db,
        "recommended_curve": rec_curve,
        "warnings": warnings,
    }


def detect_silence_intervals(
    buf: AudioBuffer,
    *,
    threshold_db: float = -50.0,
    min_silence_s: float = 0.25,
    frame_ms: float = 20.0,
) -> list[dict[str, Any]]:
    """Detect contiguous silence intervals below threshold_db lasting at least min_silence_s."""
    threshold_db = require_finite_num("threshold_db", threshold_db)
    min_silence_s = require_finite_num("min_silence_s", min_silence_s)
    frame_ms = require_finite_num("frame_ms", frame_ms)
    if min_silence_s < 0.0:
        raise ValidationError(f"min_silence_s must be >= 0, got {min_silence_s}")
    if frame_ms <= 0.0:
        raise ValidationError(f"frame_ms must be > 0, got {frame_ms}")
    if buf.frames == 0:
        return []
    win = max(int(round(frame_ms * buf.sample_rate / 1000.0)), 1)
    n_blocks = int(math.ceil(buf.frames / win))
    thresh_lin = 10.0 ** (threshold_db / 20.0)
    is_silent = np.zeros(n_blocks, dtype=bool)
    x64 = buf.samples.astype(np.float64)
    for i in range(n_blocks):
        s0 = i * win
        s1 = min(buf.frames, s0 + win)
        rms = float(np.sqrt(np.mean(x64[s0:s1] ** 2)))
        is_silent[i] = rms < thresh_lin

    intervals: list[dict[str, Any]] = []
    min_frames = int(round(min_silence_s * buf.sample_rate))
    idx = 0
    while idx < n_blocks:
        if not is_silent[idx]:
            idx += 1
            continue
        start_b = idx
        while idx < n_blocks and is_silent[idx]:
            idx += 1
        end_b = idx
        f0 = start_b * win
        f1 = min(buf.frames, end_b * win)
        if f1 - f0 >= min_frames:
            intervals.append({
                "start_frame": f0,
                "end_frame": f1,
                "start_s": round(f0 / buf.sample_rate, 6),
                "end_s": round(f1 / buf.sample_rate, 6),
                "duration_s": round((f1 - f0) / buf.sample_rate, 6),
            })
    return intervals


def detect_active_segments(
    buf: AudioBuffer,
    *,
    threshold_db: float = -50.0,
    min_silence_s: float = 0.25,
    keep_pad_s: float = 0.05,
    min_segment_s: float = 0.10,
) -> list[dict[str, Any]]:
    """Return non-silent segments separated by silence intervals, with optional keep padding."""
    threshold_db = require_finite_num("threshold_db", threshold_db)
    min_silence_s = require_finite_num("min_silence_s", min_silence_s)
    keep_pad_s = require_finite_num("keep_pad_s", keep_pad_s)
    min_segment_s = require_finite_num("min_segment_s", min_segment_s)
    if keep_pad_s < 0.0 or min_segment_s < 0.0:
        raise ValidationError("keep_pad_s and min_segment_s must be >= 0")
    if buf.frames == 0:
        return []
    silences = detect_silence_intervals(buf, threshold_db=threshold_db, min_silence_s=min_silence_s)
    pad_f = int(round(max(keep_pad_s, 0.0) * buf.sample_rate))
    min_f = int(round(max(min_segment_s, 0.0) * buf.sample_rate))

    raw_spans: list[tuple[int, int]] = []
    cursor = 0
    for sil in silences:
        if sil["start_frame"] > cursor:
            raw_spans.append((cursor, sil["start_frame"]))
        cursor = sil["end_frame"]
    if cursor < buf.frames:
        raw_spans.append((cursor, buf.frames))

    segments: list[dict[str, Any]] = []
    for f0, f1 in raw_spans:
        p0 = max(0, f0 - pad_f)
        p1 = min(buf.frames, f1 + pad_f)
        if p1 - p0 < min_f:
            continue
        segments.append({
            "index": len(segments),
            "start_frame": p0,
            "end_frame": p1,
            "start_s": round(p0 / buf.sample_rate, 6),
            "end_s": round(p1 / buf.sample_rate, 6),
            "duration_s": round((p1 - p0) / buf.sample_rate, 6),
        })
    return segments


def detect_clicks(
    buf: AudioBuffer,
    *,
    threshold_sigma: float = 6.0,
    max_click_ms: float = 15.0,
    min_level_db: float = -50.0,
    merge_gap_ms: float = 5.0,
) -> list[dict[str, Any]]:
    """Detect isolated clicks, impulses, or waveform discontinuities independently per channel."""
    threshold_sigma = require_finite_num("threshold_sigma", threshold_sigma)
    max_click_ms = require_finite_num("max_click_ms", max_click_ms)
    min_level_db = require_finite_num("min_level_db", min_level_db)
    merge_gap_ms = require_finite_num("merge_gap_ms", merge_gap_ms)
    if threshold_sigma <= 1.0:
        raise ValidationError(f"threshold_sigma must be > 1.0, got {threshold_sigma}")
    if max_click_ms <= 0.2 or max_click_ms > 100.0:
        raise ValidationError(f"max_click_ms must be in (0.2, 100.0], got {max_click_ms}")
    if merge_gap_ms < 0.0 or merge_gap_ms > 100.0:
        raise ValidationError(f"merge_gap_ms must be in [0.0, 100.0], got {merge_gap_ms}")
    if buf.frames < 64:
        return []

    x64 = buf.samples.astype(np.float64)
    # 2nd-order finite difference accentuates impulses and sample-level step discontinuities
    d2 = np.zeros_like(x64)
    d2[1:-1] = x64[2:] - 2.0 * x64[1:-1] + x64[:-2]
    abs_d2 = np.abs(d2)

    win = min(max(int(round(0.025 * buf.sample_rate)), 64), buf.frames)
    hop = max(win // 4, 16)
    min_lin = 10.0 ** (min_level_db / 20.0)
    # Bound merge gap on very short buffers so distinct clicks near opposite edges never merge across the clip
    raw_merge_gap = max(int(round(merge_gap_ms * buf.sample_rate / 1000.0)), 2)
    merge_gap_f = min(raw_merge_gap, max(buf.frames // 8, 2))
    max_click_f = max(int(round(max_click_ms * buf.sample_rate / 1000.0)), 4)

    # Detect and group candidate spans independently per channel so one channel's click never contaminates another
    per_ch_events: list[dict[str, Any]] = []
    frame_grid = np.arange(buf.frames, dtype=np.float64)
    for c in range(buf.channels):
        res_c = abs_d2[:, c]
        centers: list[int] = []
        mads: list[float] = []
        seen_starts: set[int] = set()
        for raw_s0 in range(0, buf.frames, hop):
            s0 = min(raw_s0, buf.frames - win)
            if s0 in seen_starts:
                continue
            seen_starts.add(s0)
            s1 = s0 + win
            seg = res_c[s0:s1]
            med = float(np.median(seg))
            mad = float(np.median(np.abs(seg - med))) * 1.4826
            centers.append((s0 + s1) // 2)
            mads.append(max(med + mad, 1e-6))
        local_scale = np.interp(frame_grid, np.asarray(centers, dtype=np.float64), np.asarray(mads, dtype=np.float64))
        global_floor = max(float(np.median(res_c)) * 1.4826, 1e-6)
        scale_c = np.maximum(local_scale, global_floor * 0.5)

        z_c = res_c / scale_c
        hits = np.flatnonzero((z_c >= threshold_sigma) & (res_c >= min_lin))
        if hits.size == 0:
            continue

        spans: list[tuple[int, int]] = []
        cur_s = int(hits[0])
        cur_e = int(hits[0]) + 1
        for h in hits[1:]:
            hi = int(h)
            if hi - cur_e <= merge_gap_f:
                cur_e = hi + 1
            else:
                spans.append((cur_s, cur_e))
                cur_s = hi
                cur_e = hi + 1
        spans.append((cur_s, cur_e))

        for f0, f1 in spans:
            if (f1 - f0) > max_click_f:
                continue
            s0 = max(0, f0 - 1)
            s1 = min(buf.frames, f1 + 1)
            seg_peak = float(np.max(np.abs(x64[s0:s1, c])))
            pk_db = linear_to_db(seg_peak)
            score = float(np.max(z_c[f0:f1]))
            per_ch_events.append({
                "start_frame": s0,
                "end_frame": s1,
                "channels": [c],
                "score_sigma": score,
                "peak_dbfs": pk_db,
            })

    # Combine strictly simultaneous stereo clicks (same event within <=2 frames) while keeping offset clicks separate
    per_ch_events.sort(key=lambda e: (e["start_frame"], e["end_frame"], e["channels"][0]))
    combined: list[dict[str, Any]] = []
    for ev in per_ch_events:
        merged_into = False
        for prev in combined:
            if (
                ev["channels"][0] not in prev["channels"]
                and abs(prev["start_frame"] - ev["start_frame"]) <= 2
                and abs(prev["end_frame"] - ev["end_frame"]) <= 2
                and max(prev["start_frame"], ev["start_frame"]) < min(prev["end_frame"], ev["end_frame"])
            ):
                prev["start_frame"] = min(prev["start_frame"], ev["start_frame"])
                prev["end_frame"] = max(prev["end_frame"], ev["end_frame"])
                prev["channels"] = sorted(set(prev["channels"]) | set(ev["channels"]))
                prev["score_sigma"] = max(prev["score_sigma"], ev["score_sigma"])
                if ev["peak_dbfs"] is not None:
                    prev["peak_dbfs"] = ev["peak_dbfs"] if prev["peak_dbfs"] is None else max(prev["peak_dbfs"], ev["peak_dbfs"])
                merged_into = True
                break
        if not merged_into:
            combined.append(ev)

    events: list[dict[str, Any]] = []
    for idx, ev in enumerate(combined):
        s0, s1 = int(ev["start_frame"]), int(ev["end_frame"])
        events.append({
            "index": idx,
            "start_frame": s0,
            "end_frame": s1,
            "channels": ev["channels"],
            "start_s": round(s0 / buf.sample_rate, 6),
            "end_s": round(s1 / buf.sample_rate, 6),
            "duration_ms": round((s1 - s0) * 1000.0 / buf.sample_rate, 3),
            "score_sigma": round(float(ev["score_sigma"]), 2),
            "peak_dbfs": round(float(ev["peak_dbfs"]), 2) if ev["peak_dbfs"] is not None else None,
        })
    return events


def detect_onsets(
    buf: AudioBuffer,
    *,
    hop_ms: float = 10.0,
    threshold_sigma: float = 2.0,
    min_gap_s: float = 0.12,
    min_level_db: float = -55.0,
) -> list[dict[str, Any]]:
    """Detect acoustic onsets / transients using positive log-spectral flux."""
    hop_ms = require_finite_num("hop_ms", hop_ms)
    threshold_sigma = require_finite_num("threshold_sigma", threshold_sigma)
    min_gap_s = require_finite_num("min_gap_s", min_gap_s)
    min_level_db = require_finite_num("min_level_db", min_level_db)
    if hop_ms <= 0.0 or threshold_sigma < 0.0 or min_gap_s < 0.0:
        raise ValidationError("detect_onsets requires hop_ms > 0, threshold_sigma >= 0, min_gap_s >= 0")
    if buf.frames < 256:
        return []
    x64 = buf.samples.astype(np.float64)
    hop = max(int(round(hop_ms * buf.sample_rate / 1000.0)), 32)
    nperseg = min(max(hop * 4, 256), buf.frames)
    noverlap = nperseg - hop
    pow_acc: np.ndarray | None = None
    times: np.ndarray | None = None
    for c in range(buf.channels):
        _, t_c, z_c = signal.stft(x64[:, c], fs=buf.sample_rate, nperseg=nperseg, noverlap=noverlap)
        times = t_c
        p_c = np.abs(z_c) ** 2
        pow_acc = p_c if pow_acc is None else (pow_acc + p_c)
    assert times is not None and pow_acc is not None
    mag = np.log1p(np.sqrt(pow_acc / float(buf.channels)) * 100.0)
    flux = np.sum(np.maximum(np.diff(mag, axis=1, prepend=mag[:, :1]), 0.0), axis=0)
    if flux.size < 3:
        return []
    med = float(np.median(flux))
    mad = float(np.median(np.abs(flux - med))) * 1.4826 + EPS
    threshold = med + threshold_sigma * mad

    min_dist = max(int(round(min_gap_s / (hop / buf.sample_rate))), 1)
    peaks, _ = signal.find_peaks(flux, height=threshold, distance=min_dist)

    events: list[dict[str, Any]] = []
    win_half = max(int(round(0.025 * buf.sample_rate)), 16)
    for pk in peaks:
        t_s = float(times[pk])
        frame = int(round(t_s * buf.sample_rate))
        s0 = max(0, frame - win_half)
        s1 = min(buf.frames, frame + win_half)
        seg = buf.samples[s0:s1].astype(np.float64)
        rms = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
        lvl_db = linear_to_db(rms)
        if lvl_db is None or lvl_db < min_level_db:
            continue
        dominant = "mono"
        ild_local: float | None = None
        if buf.channels == 2 and seg.size:
            rl = float(np.sqrt(np.mean(seg[:, 0] ** 2)))
            rr = float(np.sqrt(np.mean(seg[:, 1] ** 2)))
            ild_local = 20.0 * math.log10(max(rl, 1e-12) / max(rr, 1e-12))
            if ild_local >= 3.0:
                dominant = "left"
            elif ild_local <= -3.0:
                dominant = "right"
            else:
                dominant = "center"
        events.append({
            "at_s": round(t_s, 4),
            "frame": frame,
            "flux_score": round(float((flux[pk] - med) / mad), 3),
            "level_dbfs": round(lvl_db, 2),
            "dominant_side": dominant,
            "local_ild_db": round(ild_local, 2) if ild_local is not None else None,
        })
    return events


def analyze_buffer(
    buf: AudioBuffer,
    *,
    window_ms: float = 250.0,
    silence_db: float = -54.0,
    include_bands: bool = True,
) -> dict[str, Any]:
    """Comprehensive deterministic acoustic inspection report for an AudioBuffer."""
    x64 = buf.samples.astype(np.float64)
    nonfinite = int(np.sum(~np.isfinite(x64)))
    finite_x = np.where(np.isfinite(x64), x64, 0.0)
    clipped = int(np.sum(np.abs(finite_x) >= 1.0 - 1e-7))

    overall_rms = float(np.sqrt(np.mean(finite_x ** 2))) if finite_x.size else 0.0
    per_ch_rms = [
        linear_to_db(float(np.sqrt(np.mean(finite_x[:, c] ** 2)))) if finite_x.shape[0] else None
        for c in range(buf.channels)
    ]
    dc_offset = [
        round(float(np.mean(finite_x[:, c])), 6) if finite_x.shape[0] else 0.0
        for c in range(buf.channels)
    ]
    sample_peak = float(np.max(np.abs(finite_x))) if finite_x.size else 0.0
    sample_peak_db = linear_to_db(sample_peak)
    rms_db = linear_to_db(overall_rms)
    tp_db = compute_true_peak_dbtp(finite_x, buf.sample_rate)
    lufs, lufs_note = compute_integrated_lufs(finite_x, buf.sample_rate)

    crest = (sample_peak_db - rms_db) if (sample_peak_db is not None and rms_db is not None) else None
    silences = detect_silence_intervals(buf, threshold_db=silence_db, min_silence_s=0.25)
    silent_frames = sum(s["end_frame"] - s["start_frame"] for s in silences)
    silence_ratio = (silent_frames / buf.frames) if buf.frames else 1.0

    loudness_dyn = compute_loudness_timeline(finite_x, buf.sample_rate, hop_ms=100.0, include_series=False)
    report: dict[str, Any] = {
        "sample_rate": buf.sample_rate,
        "channels": buf.channels,
        "frames": buf.frames,
        "duration_s": round(buf.duration_s, 6),
        "rms_dbfs": round(rms_db, 4) if rms_db is not None else None,
        "rms_per_channel_dbfs": [round(v, 4) if v is not None else None for v in per_ch_rms],
        "sample_peak_dbfs": round(sample_peak_db, 4) if sample_peak_db is not None else None,
        "true_peak_dbtp": round(tp_db, 4) if tp_db is not None else None,
        "integrated_lufs": round(lufs, 4) if lufs is not None else None,
        "lufs_note": lufs_note,
        "loudness_dynamics": loudness_dyn,
        "crest_factor_db": round(crest, 4) if crest is not None else None,
        "dc_offset_per_channel": dc_offset,
        "clipped_samples": clipped,
        "nonfinite_samples": nonfinite,
        "silence_threshold_db": silence_db,
        "silence_ratio": round(silence_ratio, 4),
        "active_duration_s": round((buf.frames - silent_frames) / buf.sample_rate, 6) if buf.frames else 0.0,
        "silence_intervals_count": len(silences),
    }
    if include_bands:
        bands = compute_spectral_bands(finite_x, buf.sample_rate)
        report["spectral_bands_dbfs"] = {
            k: (round(v, 4) if v is not None else None) for k, v in bands.items()
        }
        if buf.channels == 2:
            per_ch_b = compute_spectral_bands_per_channel(finite_x, buf.sample_rate)
            report["spectral_bands_per_channel_dbfs"] = [
                {k: (round(v, 4) if v is not None else None) for k, v in ch_b.items()}
                for ch_b in per_ch_b
            ]
    if buf.channels == 2:
        report["stereo"] = analyze_stereo(buf, window_ms=window_ms, silence_db=silence_db)
    return report
