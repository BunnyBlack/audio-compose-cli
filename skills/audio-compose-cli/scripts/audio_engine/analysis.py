"""Acoustic metrics, LUFS/true-peak analysis, spectral bands, stereo ILD/ITD (GCC-PHAT), silence & onset detection."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pyloudnorm as pyln
from scipy import signal

from .model import AudioBuffer, EPS, ValidationError, linear_to_db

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


def analyze_stereo(
    buf: AudioBuffer,
    *,
    window_ms: float = 250.0,
    silence_db: float = -54.0,
) -> dict[str, Any] | None:
    """Compute ILD (positive = left louder), correlation, ITD, and windowed ILD timeline."""
    if buf.channels != 2 or buf.frames == 0:
        return None
    l64 = buf.samples[:, 0].astype(np.float64)
    r64 = buf.samples[:, 1].astype(np.float64)
    rms_l = float(np.sqrt(np.mean(l64 * l64)))
    rms_r = float(np.sqrt(np.mean(r64 * r64)))

    ild_db: float | None = None
    if rms_l > 1e-12 and rms_r > 1e-12:
        ild_db = 20.0 * math.log10(rms_l / rms_r)

    l_centered = l64 - np.mean(l64)
    r_centered = r64 - np.mean(r64)
    denom = math.sqrt(float(np.sum(l_centered ** 2) * np.sum(r_centered ** 2)))
    corr = float(np.sum(l_centered * r_centered) / denom) if denom > EPS else None

    win_frames = max(int(round(window_ms * buf.sample_rate / 1000.0)), 16)
    n_wins = max(1, int(math.ceil(buf.frames / win_frames)))
    thresh_lin = 10.0 ** (silence_db / 20.0)
    win_ilds: list[float] = []
    left_dom = 0
    right_dom = 0
    for i in range(n_wins):
        s0 = i * win_frames
        s1 = min(buf.frames, s0 + win_frames)
        wl = float(np.sqrt(np.mean(l64[s0:s1] ** 2)))
        wr = float(np.sqrt(np.mean(r64[s0:s1] ** 2)))
        if wl < thresh_lin and wr < thresh_lin:
            continue
        w_ild = 20.0 * math.log10(max(wl, 1e-12) / max(wr, 1e-12))
        win_ilds.append(w_ild)
        if w_ild >= 3.0:
            left_dom += 1
        elif w_ild <= -3.0:
            right_dom += 1

    itd_info = estimate_itd_gcc_phat(l64, r64, buf.sample_rate)

    return {
        "ild_db": round(ild_db, 4) if ild_db is not None else None,
        "ild_convention": "positive_left_louder",
        "correlation": round(corr, 4) if corr is not None else None,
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


def detect_silence_intervals(
    buf: AudioBuffer,
    *,
    threshold_db: float = -50.0,
    min_silence_s: float = 0.25,
    frame_ms: float = 20.0,
) -> list[dict[str, Any]]:
    """Detect contiguous silence intervals below threshold_db lasting at least min_silence_s."""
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


def detect_onsets(
    buf: AudioBuffer,
    *,
    hop_ms: float = 10.0,
    threshold_sigma: float = 2.0,
    min_gap_s: float = 0.12,
    min_level_db: float = -55.0,
) -> list[dict[str, Any]]:
    """Detect acoustic onsets / transients using positive log-spectral flux."""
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
        report["stereo"] = analyze_stereo(buf, window_ms=window_ms, silence_db=silence_db)
    return report
