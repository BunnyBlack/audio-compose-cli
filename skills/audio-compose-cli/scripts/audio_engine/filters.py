"""Deterministic float64 tone shaping & restoration: SOS filters, RBJ EQ, Match EQ, spectral denoise, de-esser."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal

from .model import AudioBuffer, EPS, ValidationError, db_to_linear, linear_to_db


def _apply_sos_filter(buf: AudioBuffer, sos: np.ndarray, *, zero_phase: bool = False) -> np.ndarray:
    x64 = buf.samples.astype(np.float64)
    if x64.shape[0] == 0:
        return buf.samples.copy()
    if zero_phase:
        min_len = 3 * (sos.shape[0] * 2 + 1) + 1
        if x64.shape[0] < min_len:
            raise ValidationError(
                f"Audio too short ({x64.shape[0]} frames) for --zero-phase filtering (requires >= {min_len} frames)"
            )
        y = signal.sosfiltfilt(sos, x64, axis=0)
    else:
        y = signal.sosfilt(sos, x64, axis=0)
    return y.astype(np.float32)


def highpass_filter(
    buf: AudioBuffer,
    cutoff_hz: float,
    *,
    order: int = 4,
    zero_phase: bool = False,
) -> tuple[AudioBuffer, dict[str, Any]]:
    nyq = buf.sample_rate * 0.5
    if not (0.5 < cutoff_hz < nyq * 0.99):
        raise ValidationError(f"highpass cutoff_hz must be in (0.5, {nyq * 0.99:.1f}), got {cutoff_hz}")
    if not (1 <= order <= 12):
        raise ValidationError(f"filter order must be in [1, 12], got {order}")
    sos = signal.butter(order, cutoff_hz / nyq, btype="highpass", output="sos")
    out = _apply_sos_filter(buf, sos, zero_phase=zero_phase)
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "cutoff_hz": float(cutoff_hz),
        "order": int(order),
        "zero_phase": bool(zero_phase),
    }


def lowpass_filter(
    buf: AudioBuffer,
    cutoff_hz: float,
    *,
    order: int = 4,
    zero_phase: bool = False,
) -> tuple[AudioBuffer, dict[str, Any]]:
    nyq = buf.sample_rate * 0.5
    if not (10.0 < cutoff_hz < nyq * 0.99):
        raise ValidationError(f"lowpass cutoff_hz must be in (10.0, {nyq * 0.99:.1f}), got {cutoff_hz}")
    if not (1 <= order <= 12):
        raise ValidationError(f"filter order must be in [1, 12], got {order}")
    sos = signal.butter(order, cutoff_hz / nyq, btype="lowpass", output="sos")
    out = _apply_sos_filter(buf, sos, zero_phase=zero_phase)
    warnings = []
    if cutoff_hz < 14000.0 and buf.sample_rate >= 44100:
        warnings.append(
            f"Global lowpass at {cutoff_hz:.0f} Hz removes upper-band air/micro-transients; "
            "consider a peaking EQ or de-esser if high-frequency detail matters."
        )
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "cutoff_hz": float(cutoff_hz),
        "order": int(order),
        "zero_phase": bool(zero_phase),
        "warnings": warnings,
    }


def _rbj_biquad_sos(freq_hz: float, sample_rate: int, gain_db: float, q: float, filter_type: str) -> np.ndarray:
    nyq = sample_rate * 0.5
    if not (1.0 < freq_hz < nyq * 0.98):
        raise ValidationError(f"EQ frequency {freq_hz} Hz out of valid range (1.0, {nyq * 0.98:.1f})")
    if q <= 0.05 or q > 30.0:
        raise ValidationError(f"EQ Q must be in (0.05, 30.0], got {q}")
    if abs(gain_db) > 36.0:
        raise ValidationError(f"EQ gain_db must be in [-36, 36], got {gain_db}")

    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sample_rate)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    if filter_type == "peaking":
        b0 = 1.0 + alpha * A
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / A
    elif filter_type == "lowshelf":
        sq = 2.0 * math.sqrt(A) * alpha
        b0 = A * ((A + 1.0) - (A - 1.0) * cos_w0 + sq)
        b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) - (A - 1.0) * cos_w0 - sq)
        a0 = (A + 1.0) + (A - 1.0) * cos_w0 + sq
        a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w0)
        a2 = (A + 1.0) + (A - 1.0) * cos_w0 - sq
    elif filter_type == "highshelf":
        sq = 2.0 * math.sqrt(A) * alpha
        b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + sq)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - sq)
        a0 = (A + 1.0) - (A - 1.0) * cos_w0 + sq
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
        a2 = (A + 1.0) - (A - 1.0) * cos_w0 - sq
    else:
        raise ValidationError(f"Unknown EQ filter_type {filter_type!r}; use peaking, lowshelf, or highshelf")

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def parametric_eq(
    buf: AudioBuffer,
    *,
    frequency_hz: float,
    gain_db: float,
    q: float = 1.0,
    filter_type: str = "peaking",
) -> tuple[AudioBuffer, dict[str, Any]]:
    sos = _rbj_biquad_sos(frequency_hz, buf.sample_rate, gain_db, q, filter_type)
    out = _apply_sos_filter(buf, sos, zero_phase=False)
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "frequency_hz": float(frequency_hz),
        "gain_db": float(gain_db),
        "q": float(q),
        "filter_type": filter_type,
    }


def extract_spectral_fingerprint(
    buf: AudioBuffer,
    *,
    n_fft: int = 4096,
    bands_per_octave: int = 3,
    min_freq_hz: float = 31.5,
    max_freq_hz: float | None = None,
) -> dict[str, Any]:
    """Compute a smooth log-frequency spectral envelope (1/N-octave bands) for Match EQ."""
    if buf.frames < 128:
        raise ValidationError("Audio too short to extract spectral fingerprint")
    nyq = buf.sample_rate * 0.5
    hi_hz = min(max_freq_hz or (nyq * 0.92), nyq * 0.95)
    x64 = buf.samples.astype(np.float64)
    nperseg = min(n_fft, x64.shape[0])
    psd_acc: np.ndarray | None = None
    freqs: np.ndarray | None = None
    for c in range(buf.channels):
        f_c, p_c = signal.welch(x64[:, c], fs=buf.sample_rate, nperseg=nperseg, scaling="density")
        freqs = f_c
        psd_acc = p_c if psd_acc is None else (psd_acc + p_c)
    assert freqs is not None and psd_acc is not None
    psd = psd_acc / float(buf.channels)

    n_octaves = math.log2(hi_hz / min_freq_hz)
    n_bands = max(8, int(round(n_octaves * bands_per_octave)) + 1)
    centers = np.geomspace(min_freq_hz, hi_hz, n_bands)
    half_factor = 2.0 ** (0.5 / bands_per_octave)

    levels_db: list[float] = []
    valid_centers: list[float] = []
    for fc in centers:
        lo = fc / half_factor
        hi = fc * half_factor
        mask = (freqs >= lo) & (freqs <= hi)
        if np.any(mask):
            val = float(10.0 * math.log10(max(float(np.mean(psd[mask])), 1e-18)))
            valid_centers.append(round(float(fc), 2))
            levels_db.append(round(val, 4))

    # Normalize curve relative to its own median so Match EQ transfers timbre, not overall loudness
    med = float(np.median(levels_db)) if levels_db else 0.0
    rel_db = [round(v - med, 4) for v in levels_db]
    return {
        "sample_rate": buf.sample_rate,
        "bands_per_octave": bands_per_octave,
        "center_frequencies_hz": valid_centers,
        "absolute_db": levels_db,
        "relative_db": rel_db,
        "median_db": round(med, 4),
    }


def apply_match_eq(
    buf: AudioBuffer,
    reference_fingerprint: dict[str, Any],
    *,
    strength: float = 0.75,
    max_gain_db: float = 6.0,
    min_freq_hz: float = 60.0,
    max_freq_hz: float = 16000.0,
    fir_taps: int = 1025,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Apply regularized linear-phase Match EQ toward a reference spectral fingerprint.

    Applies the identical symmetric FIR filter to all channels to preserve binaural ILD/ITD.
    """
    if not (0.0 <= strength <= 1.0):
        raise ValidationError(f"Match EQ strength must be in [0.0, 1.0], got {strength}")
    if max_gain_db <= 0.0 or max_gain_db > 18.0:
        raise ValidationError(f"max_gain_db must be in (0, 18], got {max_gain_db}")
    if fir_taps % 2 == 0 or fir_taps < 65:
        raise ValidationError(f"fir_taps must be an odd integer >= 65, got {fir_taps}")

    src_fp = extract_spectral_fingerprint(
        buf,
        bands_per_octave=int(reference_fingerprint.get("bands_per_octave", 3)),
    )
    ref_freqs = np.asarray(reference_fingerprint["center_frequencies_hz"], dtype=np.float64)
    ref_rel = np.asarray(reference_fingerprint["relative_db"], dtype=np.float64)
    src_freqs = np.asarray(src_fp["center_frequencies_hz"], dtype=np.float64)
    src_rel = np.asarray(src_fp["relative_db"], dtype=np.float64)

    nyq = buf.sample_rate * 0.5
    hi_limit = min(max_freq_hz, nyq * 0.94)
    grid_freqs = np.geomspace(max(min_freq_hz, 20.0), hi_limit, 48)
    ref_interp = np.interp(np.log2(grid_freqs), np.log2(ref_freqs), ref_rel)
    src_interp = np.interp(np.log2(grid_freqs), np.log2(src_freqs), src_rel)

    raw_diff = (ref_interp - src_interp) * float(strength)
    # Soft-clip & regularize difference so deep notches in source aren't wildly boosted
    clamped_diff = np.tanh(raw_diff / max_gain_db) * max_gain_db

    # Smooth along frequency grid (3-point kernel)
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    smooth_diff = np.convolve(np.pad(clamped_diff, 1, mode="edge"), kernel, mode="valid")

    # Build firwin2 frequency/gain anchors from 0 to nyq (taper to 0 dB outside [min_freq_hz, hi_limit])
    f_pts = np.concatenate([[0.0, max(min_freq_hz * 0.5, 10.0)], grid_freqs, [min(hi_limit * 1.05, nyq * 0.98), nyq]])
    g_db_pts = np.concatenate([[0.0, 0.0], smooth_diff, [0.0, 0.0]])
    # Ensure strictly non-decreasing unique frequency points
    f_pts = np.clip(f_pts, 0.0, nyq)
    for i in range(1, f_pts.size):
        if f_pts[i] <= f_pts[i - 1]:
            f_pts[i] = min(nyq, f_pts[i - 1] + 1e-3)
    f_pts[-1] = nyq

    gains_lin = np.power(10.0, g_db_pts / 20.0)
    taps = signal.firwin2(fir_taps, f_pts, gains_lin, fs=buf.sample_rate)

    x64 = buf.samples.astype(np.float64)
    out = np.empty_like(x64)
    for c in range(buf.channels):
        out[:, c] = signal.fftconvolve(x64[:, c], taps, mode="same")

    return AudioBuffer(samples=out.astype(np.float32), sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "strength": float(strength),
        "max_gain_db": float(max_gain_db),
        "applied_min_db": round(float(np.min(smooth_diff)), 3),
        "applied_max_db": round(float(np.max(smooth_diff)), 3),
        "fir_taps": int(fir_taps),
    }


def spectral_denoise(
    buf: AudioBuffer,
    *,
    noise_buf: AudioBuffer | None = None,
    noise_start_s: float | None = None,
    noise_end_s: float | None = None,
    prop_decrease: float = 0.70,
    threshold_sigma: float = 1.5,
    protect_above_hz: float | None = None,
    n_fft: int = 2048,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Deterministic STFT spectral-gating denoiser preserving stereo phase and optional HF air."""
    if not (0.0 <= prop_decrease <= 1.0):
        raise ValidationError(f"prop_decrease must be in [0.0, 1.0], got {prop_decrease}")
    if buf.frames < 256:
        return buf.copy(), {"skipped": True, "reason": "audio_too_short"}

    nperseg = min(n_fft, buf.frames)
    hop = nperseg // 4
    noverlap = nperseg - hop

    if noise_buf is not None:
        if noise_buf.sample_rate != buf.sample_rate:
            raise ValidationError("Noise profile sample rate must match input sample rate")
        noise_src = noise_buf.samples.astype(np.float64)
        noise_source_mode = "external_clip"
    elif noise_start_s is not None and noise_end_s is not None:
        f0 = int(round(noise_start_s * buf.sample_rate))
        f1 = int(round(noise_end_s * buf.sample_rate))
        if f0 < 0 or f1 > buf.frames or f1 - f0 < 128:
            raise ValidationError(f"Invalid noise window [{noise_start_s}s, {noise_end_s}s)")
        noise_src = buf.samples[f0:f1].astype(np.float64)
        noise_source_mode = "time_window"
    else:
        noise_src = None
        noise_source_mode = "auto_quietest_10pct"

    x64 = buf.samples.astype(np.float64)
    out = np.empty_like(x64)
    for c in range(buf.channels):
        freqs, _, zxx = signal.stft(x64[:, c], fs=buf.sample_rate, nperseg=nperseg, noverlap=noverlap)
        mag = np.abs(zxx)

        if noise_src is not None:
            nc = noise_src[:, min(c, noise_src.shape[1] - 1)]
            _, _, n_zxx = signal.stft(nc, fs=buf.sample_rate, nperseg=min(nperseg, nc.shape[0]), noverlap=min(noverlap, max(nc.shape[0] - 1, 0)))
            if n_zxx.shape[0] != zxx.shape[0]:
                # Fallback if noise window was shorter than nperseg
                n_mag = np.abs(signal.stft(np.pad(nc, (0, max(0, nperseg - nc.shape[0]))), fs=buf.sample_rate, nperseg=nperseg, noverlap=noverlap)[2])
            else:
                n_mag = np.abs(n_zxx)
            n_mean = np.mean(n_mag, axis=1, keepdims=True)
            n_std = np.std(n_mag, axis=1, keepdims=True)
        else:
            frame_energy = np.mean(mag ** 2, axis=0)
            k = max(1, int(math.ceil(frame_energy.size * 0.10)))
            quiet_idx = np.argsort(frame_energy)[:k]
            n_mag = mag[:, quiet_idx]
            n_mean = np.mean(n_mag, axis=1, keepdims=True)
            n_std = np.std(n_mag, axis=1, keepdims=True)

        thresh = n_mean + threshold_sigma * n_std
        # Smooth soft mask (Wiener-like gain floor = 1 - prop_decrease)
        ratio = mag / np.maximum(thresh, EPS)
        soft_mask = np.clip((ratio - 0.5) / 1.5, 0.0, 1.0)
        # Smooth mask over time (3-frame moving average) to avoid musical noise
        if soft_mask.shape[1] >= 3:
            k_t = np.array([[0.25, 0.5, 0.25]], dtype=np.float64)
            soft_mask = signal.convolve2d(soft_mask, k_t, mode="same", boundary="symm")
        gain = (1.0 - prop_decrease) + prop_decrease * soft_mask

        if protect_above_hz is not None:
            # Smoothly taper reduction toward 1.0 above protect_above_hz
            protect_w = np.clip((freqs - protect_above_hz * 0.85) / max(protect_above_hz * 0.30, 1.0), 0.0, 1.0)[:, np.newaxis]
            gain = gain * (1.0 - protect_w) + 1.0 * protect_w

        _, recon = signal.istft(zxx * gain, fs=buf.sample_rate, nperseg=nperseg, noverlap=noverlap)
        if recon.shape[0] < buf.frames:
            recon = np.pad(recon, (0, buf.frames - recon.shape[0]))
        out[:, c] = recon[: buf.frames]

    return AudioBuffer(samples=out.astype(np.float32), sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "noise_source_mode": noise_source_mode,
        "prop_decrease": float(prop_decrease),
        "threshold_sigma": float(threshold_sigma),
        "protect_above_hz": protect_above_hz,
    }


def dynamic_deesser(
    buf: AudioBuffer,
    *,
    low_hz: float = 4500.0,
    high_hz: float = 9500.0,
    threshold_db: float = -24.0,
    ratio: float = 4.0,
    max_reduction_db: float = 6.0,
    attack_ms: float = 3.0,
    release_ms: float = 40.0,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Split-band stereo-linked dynamic de-esser attenuating only harsh sibilant peaks."""
    nyq = buf.sample_rate * 0.5
    if not (1000.0 <= low_hz < high_hz < nyq * 0.95):
        raise ValidationError(f"Invalid de-esser band [{low_hz}, {high_hz}] Hz for sample_rate={buf.sample_rate}")
    if ratio < 1.0 or max_reduction_db <= 0.0:
        raise ValidationError("ratio must be >= 1.0 and max_reduction_db > 0")

    x64 = buf.samples.astype(np.float64)
    sos_bp = signal.butter(4, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    sib_band = signal.sosfiltfilt(sos_bp, x64, axis=0) if x64.shape[0] > 30 else signal.sosfilt(sos_bp, x64, axis=0)
    rest_band = x64 - sib_band

    # Stereo-linked detector envelope on sibilant band
    det = np.max(np.abs(sib_band), axis=1)
    att_a = math.exp(-1.0 / max(attack_ms * buf.sample_rate / 1000.0, 1.0))
    rel_a = math.exp(-1.0 / max(release_ms * buf.sample_rate / 1000.0, 1.0))
    env = np.empty_like(det)
    cur = 0.0
    for i in range(det.size):
        v = float(det[i])
        cur = (att_a * cur + (1.0 - att_a) * v) if v > cur else (rel_a * cur + (1.0 - rel_a) * v)
        env[i] = cur

    env_db = 20.0 * np.log10(np.maximum(env, 1e-12))
    over_db = np.maximum(env_db - threshold_db, 0.0)
    reduction_db = np.minimum(over_db * (1.0 - 1.0 / ratio), max_reduction_db)
    gain_lin = np.power(10.0, -reduction_db / 20.0)[:, np.newaxis]

    out = rest_band + sib_band * gain_lin
    return AudioBuffer(samples=out.astype(np.float32), sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "band_hz": [float(low_hz), float(high_hz)],
        "threshold_db": float(threshold_db),
        "ratio": float(ratio),
        "max_applied_reduction_db": round(float(np.max(reduction_db)) if reduction_db.size else 0.0, 3),
    }
