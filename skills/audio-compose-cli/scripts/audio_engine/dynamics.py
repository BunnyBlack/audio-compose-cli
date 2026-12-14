"""Stereo-linked dynamics: LUFS normalization, RMS matching, soft-knee compressor, lookahead true-peak limiter."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage, signal

from .analysis import compute_integrated_lufs, compute_true_peak_dbtp
from .model import AudioBuffer, EPS, ValidationError, db_to_linear, linear_to_db


def normalize_lufs(
    buf: AudioBuffer,
    *,
    target_lufs: float = -23.0,
    max_true_peak_dbtp: float = -1.0,
    clamp_to_peak: bool = True,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Normalize integrated loudness via uniform linear gain with true-peak guard."""
    cur_lufs, note = compute_integrated_lufs(buf.samples, buf.sample_rate)
    if cur_lufs is None:
        raise ValidationError(f"Cannot LUFS-normalize audio: {note}")
    cur_tp = compute_true_peak_dbtp(buf.samples, buf.sample_rate)
    requested_gain_db = float(target_lufs) - cur_lufs
    applied_gain_db = requested_gain_db
    peak_limited = False

    if cur_tp is not None and (cur_tp + requested_gain_db > max_true_peak_dbtp) and clamp_to_peak:
        applied_gain_db = float(max_true_peak_dbtp) - cur_tp
        peak_limited = True

    out = (buf.samples.astype(np.float64) * db_to_linear(applied_gain_db)).astype(np.float32)
    out_buf = AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata))
    after_lufs, _ = compute_integrated_lufs(out_buf.samples, out_buf.sample_rate)
    after_tp = compute_true_peak_dbtp(out_buf.samples, out_buf.sample_rate)
    warnings = []
    if peak_limited:
        warnings.append(
            f"Requested gain {requested_gain_db:+.2f} dB was clamped to {applied_gain_db:+.2f} dB "
            f"to respect true-peak ceiling {max_true_peak_dbtp:.2f} dBTP. "
            "Use dynamics compress/limit before normalize if higher loudness is required."
        )
    return out_buf, {
        "before_lufs": round(cur_lufs, 4),
        "target_lufs": float(target_lufs),
        "requested_gain_db": round(requested_gain_db, 4),
        "applied_gain_db": round(applied_gain_db, 4),
        "after_lufs": round(after_lufs, 4) if after_lufs is not None else None,
        "after_true_peak_dbtp": round(after_tp, 4) if after_tp is not None else None,
        "peak_limited": peak_limited,
        "warnings": warnings,
    }


def match_rms(
    buf: AudioBuffer,
    *,
    target_rms_dbfs: float = -28.0,
    max_true_peak_dbtp: float = -1.0,
    clamp_to_peak: bool = True,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Match overall RMS level in dBFS via uniform linear gain with true-peak guard."""
    x64 = buf.samples.astype(np.float64)
    cur_rms = float(np.sqrt(np.mean(x64 ** 2))) if x64.size else 0.0
    cur_rms_db = linear_to_db(cur_rms)
    if cur_rms_db is None:
        raise ValidationError("Cannot match RMS of silent/empty audio")
    cur_tp = compute_true_peak_dbtp(x64, buf.sample_rate)
    requested_gain_db = float(target_rms_dbfs) - cur_rms_db
    applied_gain_db = requested_gain_db
    peak_limited = False
    if cur_tp is not None and (cur_tp + requested_gain_db > max_true_peak_dbtp) and clamp_to_peak:
        applied_gain_db = float(max_true_peak_dbtp) - cur_tp
        peak_limited = True
    out = (x64 * db_to_linear(applied_gain_db)).astype(np.float32)
    out_buf = AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata))
    after_rms_db = linear_to_db(float(np.sqrt(np.mean(out_buf.samples.astype(np.float64) ** 2))))
    return out_buf, {
        "before_rms_dbfs": round(cur_rms_db, 4),
        "target_rms_dbfs": float(target_rms_dbfs),
        "applied_gain_db": round(applied_gain_db, 4),
        "after_rms_dbfs": round(after_rms_db, 4) if after_rms_db is not None else None,
        "peak_limited": peak_limited,
    }


def compress_stereo_linked(
    buf: AudioBuffer,
    *,
    threshold_db: float = -20.0,
    ratio: float = 3.0,
    knee_db: float = 6.0,
    attack_ms: float = 10.0,
    release_ms: float = 120.0,
    makeup_db: float = 0.0,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Stereo-linked soft-knee feed-forward compressor preserving exact binaural ILD/ITD."""
    if ratio < 1.0 or ratio > 50.0:
        raise ValidationError(f"Compressor ratio must be in [1.0, 50.0], got {ratio}")
    if knee_db < 0.0 or attack_ms < 0.1 or release_ms < 1.0:
        raise ValidationError("Invalid compressor timing/knee parameters")

    x64 = buf.samples.astype(np.float64)
    if x64.shape[0] == 0:
        return buf.copy(), {"max_gain_reduction_db": 0.0}

    # Linked stereo peak detector -> identical gain applied to L and R
    det = np.max(np.abs(x64), axis=1)
    att_a = math.exp(-1.0 / max(attack_ms * buf.sample_rate / 1000.0, 1.0))
    rel_a = math.exp(-1.0 / max(release_ms * buf.sample_rate / 1000.0, 1.0))
    env = np.empty_like(det)
    cur = 0.0
    for i in range(det.size):
        v = float(det[i])
        cur = (att_a * cur + (1.0 - att_a) * v) if v > cur else (rel_a * cur + (1.0 - rel_a) * v)
        env[i] = cur

    env_db = 20.0 * np.log10(np.maximum(env, 1e-12))
    slope = 1.0 - 1.0 / float(ratio)
    if knee_db > 0.0:
        half_k = knee_db * 0.5
        diff = env_db - threshold_db
        gr_db = np.where(
            diff <= -half_k,
            0.0,
            np.where(
                diff >= half_k,
                diff * slope,
                slope * ((diff + half_k) ** 2) / (2.0 * knee_db),
            ),
        )
    else:
        gr_db = np.maximum(env_db - threshold_db, 0.0) * slope

    gain_lin = np.power(10.0, (makeup_db - gr_db) / 20.0)[:, np.newaxis]
    out = (x64 * gain_lin).astype(np.float32)
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "threshold_db": float(threshold_db),
        "ratio": float(ratio),
        "knee_db": float(knee_db),
        "attack_ms": float(attack_ms),
        "release_ms": float(release_ms),
        "makeup_db": float(makeup_db),
        "max_gain_reduction_db": round(float(np.max(gr_db)), 4),
    }


def limit_true_peak(
    buf: AudioBuffer,
    *,
    ceiling_dbtp: float = -1.0,
    lookahead_ms: float = 5.0,
    release_ms: float = 60.0,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Stereo-linked lookahead true-peak limiter verified via 4x oversampled envelope."""
    if not (math.isfinite(ceiling_dbtp) and math.isfinite(lookahead_ms) and math.isfinite(release_ms)):
        raise ValidationError("Limiter parameters must be finite numbers")
    if ceiling_dbtp > 0.0 or ceiling_dbtp < -30.0:
        raise ValidationError(f"ceiling_dbtp must be in [-30.0, 0.0], got {ceiling_dbtp}")
    if lookahead_ms < 0.1 or lookahead_ms > 100.0:
        raise ValidationError(f"lookahead_ms must be in [0.1, 100.0], got {lookahead_ms}")
    if release_ms < 1.0 or release_ms > 5000.0:
        raise ValidationError(f"release_ms must be in [1.0, 5000.0], got {release_ms}")
    x64 = buf.samples.astype(np.float64)
    if x64.shape[0] == 0:
        return buf.copy(), {"max_gain_reduction_db": 0.0}

    # Slight safety margin (-0.05 dB) to ensure 4x oversampled true peak stays <= ceiling_dbtp
    ceiling_lin = db_to_linear(ceiling_dbtp - 0.05)

    # Estimate per-sample 4x oversampled peak envelope
    oversample = 4
    up = signal.resample_poly(x64, oversample, 1, axis=0)
    up_max = np.max(np.abs(up), axis=1)
    # Pool every `oversample` samples back to original frame grid
    n_frames = x64.shape[0]
    padded_len = n_frames * oversample
    if up_max.size < padded_len:
        up_max = np.pad(up_max, (0, padded_len - up_max.size))
    tp_env = np.max(up_max[:padded_len].reshape((n_frames, oversample)), axis=1)
    # Also include raw sample peaks
    tp_env = np.maximum(tp_env, np.max(np.abs(x64), axis=1))

    look_f = max(int(round(lookahead_ms * buf.sample_rate / 1000.0)), 1)
    # Centered maximum filter for zero-latency lookahead peak hold
    held = ndimage.maximum_filter1d(tp_env, size=2 * look_f + 1, mode="nearest")

    # Smooth release + smooth attack window
    rel_a = math.exp(-1.0 / max(release_ms * buf.sample_rate / 1000.0, 1.0))
    smooth_peak = np.empty_like(held)
    cur = 0.0
    for i in range(held.size):
        v = float(held[i])
        cur = v if v > cur else (rel_a * cur + (1.0 - rel_a) * v)
        smooth_peak[i] = cur

    gain = np.where(smooth_peak > ceiling_lin, ceiling_lin / np.maximum(smooth_peak, EPS), 1.0)
    # Gentle smoothing of gain (minimum-bounded so we never overshoot ceiling)
    if look_f >= 3:
        w = np.hanning(look_f)
        w /= np.sum(w)
        gain_sm = np.convolve(np.pad(gain, (look_f // 2, look_f - 1 - look_f // 2), mode="edge"), w, mode="valid")
        gain = np.minimum(gain, gain_sm)

    out = (x64 * gain[:, np.newaxis]).astype(np.float32)
    out_buf = AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata))
    after_tp = compute_true_peak_dbtp(out_buf.samples, out_buf.sample_rate)
    # Final safety micro-trim if polyphase ringing pushed true peak fractionally over ceiling
    if after_tp is not None and after_tp > ceiling_dbtp:
        trim = db_to_linear(ceiling_dbtp - after_tp - 0.02)
        out_buf = AudioBuffer(
            samples=(out_buf.samples.astype(np.float64) * trim).astype(np.float32),
            sample_rate=buf.sample_rate,
            metadata=dict(buf.metadata),
        )
        after_tp = compute_true_peak_dbtp(out_buf.samples, out_buf.sample_rate)

    max_gr_db = float(-20.0 * math.log10(max(float(np.min(gain)), 1e-12)))
    return out_buf, {
        "ceiling_dbtp": float(ceiling_dbtp),
        "lookahead_ms": float(lookahead_ms),
        "release_ms": float(release_ms),
        "max_gain_reduction_db": round(max_gr_db, 4),
        "after_true_peak_dbtp": round(after_tp, 4) if after_tp is not None else None,
    }
