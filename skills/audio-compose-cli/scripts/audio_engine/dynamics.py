"""Stereo-linked dynamics: LUFS normalization, RMS matching, soft-knee compressor, lookahead true-peak limiter."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage, signal

from .analysis import compute_integrated_lufs, compute_true_peak_dbtp
from .model import (
    AudioBuffer,
    EPS,
    ValidationError,
    db_to_linear,
    linear_to_db,
    require_finite_num,
    require_strict_bool,
)


def normalize_lufs(
    buf: AudioBuffer,
    *,
    target_lufs: float = -23.0,
    max_true_peak_dbtp: float = -1.0,
    clamp_to_peak: bool = True,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Normalize integrated loudness via uniform linear gain with true-peak guard."""
    target_lufs = require_finite_num("target_lufs", target_lufs)
    max_true_peak_dbtp = require_finite_num("max_true_peak_dbtp", max_true_peak_dbtp)
    if abs(target_lufs) > 300.0 or abs(max_true_peak_dbtp) > 300.0:
        raise ValidationError("target_lufs and max_true_peak_dbtp must be in [-300.0, 300.0] dB")
    clamp_to_peak = require_strict_bool("clamp_to_peak", clamp_to_peak)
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


def _measure_channel_rms(
    x64: np.ndarray,
    sample_rate: int,
    *,
    active_threshold_db: float | None = None,
    channel: str = "all",
    fixed_mask: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray | None]:
    """Measure linear RMS (and active fraction/mask) on whole buffer or active windows above active_threshold_db."""
    ch_sel = str(channel).lower()
    if ch_sel not in {"all", "left", "right", "max"}:
        raise ValidationError(f"channel must be one of ['all', 'left', 'right', 'max'], got {channel!r}")
    if x64.shape[1] != 2 and ch_sel in {"left", "right"}:
        raise ValidationError(f"channel={ch_sel!r} requires 2-channel stereo audio (got {x64.shape[1]}ch)")

    mask: np.ndarray | None = None
    if fixed_mask is not None:
        mask = fixed_mask
        active_frac = float(np.mean(mask)) if mask.size else 0.0
        sel = x64[mask] if np.any(mask) else np.empty((0, x64.shape[1]), dtype=np.float64)
    elif active_threshold_db is not None:
        thresh_lin = db_to_linear(active_threshold_db)
        win = max(int(round(0.05 * sample_rate)), 16)
        n_blocks = int(math.ceil(x64.shape[0] / win))
        mask = np.zeros(x64.shape[0], dtype=bool)
        for i in range(n_blocks):
            s0 = i * win
            s1 = min(x64.shape[0], s0 + win)
            seg = x64[s0:s1]
            # Evaluate block activity on the target channel(s)
            if ch_sel == "left":
                b_rms = float(np.sqrt(np.mean(seg[:, 0] ** 2)))
            elif ch_sel == "right":
                b_rms = float(np.sqrt(np.mean(seg[:, 1] ** 2)))
            elif ch_sel == "max" and x64.shape[1] == 2:
                b_rms = max(float(np.sqrt(np.mean(seg[:, 0] ** 2))), float(np.sqrt(np.mean(seg[:, 1] ** 2))))
            else:
                b_rms = float(np.sqrt(np.mean(seg ** 2)))
            if b_rms >= thresh_lin:
                mask[s0:s1] = True
        active_frac = float(np.mean(mask)) if mask.size else 0.0
        sel = x64[mask] if np.any(mask) else np.empty((0, x64.shape[1]), dtype=np.float64)
    else:
        active_frac = 1.0
        sel = x64

    if sel.size == 0:
        return 0.0, active_frac, mask
    if ch_sel == "left":
        return float(np.sqrt(np.mean(sel[:, 0] ** 2))), active_frac, mask
    if ch_sel == "right":
        return float(np.sqrt(np.mean(sel[:, 1] ** 2))), active_frac, mask
    if ch_sel == "max" and sel.shape[1] == 2:
        return max(float(np.sqrt(np.mean(sel[:, 0] ** 2))), float(np.sqrt(np.mean(sel[:, 1] ** 2)))), active_frac, mask
    return float(np.sqrt(np.mean(sel ** 2))), active_frac, mask


def match_rms(
    buf: AudioBuffer,
    *,
    target_rms_dbfs: float = -28.0,
    max_true_peak_dbtp: float = -1.0,
    clamp_to_peak: bool = True,
    active_threshold_db: float | None = None,
    channel: str = "all",
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Match overall or active-region RMS level in dBFS via uniform linear gain with true-peak guard."""
    target_rms_dbfs = require_finite_num("target_rms_dbfs", target_rms_dbfs)
    max_true_peak_dbtp = require_finite_num("max_true_peak_dbtp", max_true_peak_dbtp)
    if abs(target_rms_dbfs) > 300.0 or abs(max_true_peak_dbtp) > 300.0:
        raise ValidationError("target_rms_dbfs and max_true_peak_dbtp must be in [-300.0, 300.0] dB")
    clamp_to_peak = require_strict_bool("clamp_to_peak", clamp_to_peak)
    if active_threshold_db is not None:
        active_threshold_db = require_finite_num("active_threshold_db", active_threshold_db)
        if abs(active_threshold_db) > 300.0:
            raise ValidationError(f"active_threshold_db must be in [-300.0, 300.0] dB, got {active_threshold_db}")
    x64 = buf.samples.astype(np.float64)
    cur_rms, active_frac, active_mask = _measure_channel_rms(
        x64,
        buf.sample_rate,
        active_threshold_db=active_threshold_db,
        channel=channel,
    )
    cur_rms_db = linear_to_db(cur_rms)
    if cur_rms_db is None:
        raise ValidationError("Cannot match RMS of silent/empty audio (or no active windows above threshold)")
    cur_tp = compute_true_peak_dbtp(x64, buf.sample_rate)
    requested_gain_db = float(target_rms_dbfs) - cur_rms_db
    applied_gain_db = requested_gain_db
    peak_limited = False
    if cur_tp is not None and (cur_tp + requested_gain_db > max_true_peak_dbtp) and clamp_to_peak:
        applied_gain_db = float(max_true_peak_dbtp) - cur_tp
        peak_limited = True
    out = (x64 * db_to_linear(applied_gain_db)).astype(np.float32)
    out_buf = AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata))
    # Measure post-gain RMS on the exact same active sample mask selected before gain
    after_rms, _, _ = _measure_channel_rms(
        out_buf.samples.astype(np.float64),
        buf.sample_rate,
        channel=channel,
        fixed_mask=active_mask,
    )
    after_rms_db = linear_to_db(after_rms)
    return out_buf, {
        "before_rms_dbfs": round(cur_rms_db, 4),
        "target_rms_dbfs": float(target_rms_dbfs),
        "applied_gain_db": round(applied_gain_db, 4),
        "after_rms_dbfs": round(after_rms_db, 4) if after_rms_db is not None else None,
        "peak_limited": peak_limited,
        "active_threshold_db": float(active_threshold_db) if active_threshold_db is not None else None,
        "active_ratio": round(active_frac, 4),
        "channel": str(channel).lower(),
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
    threshold_db = require_finite_num("threshold_db", threshold_db)
    ratio = require_finite_num("ratio", ratio)
    knee_db = require_finite_num("knee_db", knee_db)
    attack_ms = require_finite_num("attack_ms", attack_ms)
    release_ms = require_finite_num("release_ms", release_ms)
    makeup_db = require_finite_num("makeup_db", makeup_db)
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
    max_gr = round(float(np.max(gr_db)), 4)
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "threshold_db": float(threshold_db),
        "ratio": float(ratio),
        "knee_db": float(knee_db),
        "attack_ms": float(attack_ms),
        "release_ms": float(release_ms),
        "makeup_db": float(makeup_db),
        "max_gain_reduction_db": max_gr,
        "triggered": bool(max_gr > 0.01),
        "active_reduction_ratio": round(float(np.mean(gr_db > 0.05)), 4),
    }


def apply_sidechain_duck(
    target_arr: np.ndarray,
    sidechain_arr: np.ndarray,
    sample_rate: int,
    *,
    threshold_db: float = -36.0,
    reduction_db: float = 2.5,
    ratio: float = 4.0,
    attack_ms: float = 120.0,
    release_ms: float = 500.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stereo-linked feed-forward sidechain ducking on a float64 (frames, ch) or 1D (frames,) track buffer."""
    for pname, pval in (
        ("threshold_db", threshold_db),
        ("reduction_db", reduction_db),
        ("ratio", ratio),
        ("attack_ms", attack_ms),
        ("release_ms", release_ms),
    ):
        if isinstance(pval, bool) or pval is None or not math.isfinite(float(pval)):
            raise ValidationError(f"Sidechain ducking {pname} must be a finite number, got {pval!r}")
    if isinstance(sample_rate, bool) or int(sample_rate) <= 0:
        raise ValidationError(f"sample_rate must be a positive integer, got {sample_rate!r}")
    threshold_db = float(threshold_db)
    reduction_db = float(reduction_db)
    ratio = float(ratio)
    attack_ms = float(attack_ms)
    release_ms = float(release_ms)
    if reduction_db <= 0.0 or reduction_db > 36.0:
        raise ValidationError(f"ducking reduction_db must be in (0, 36], got {reduction_db}")
    if ratio < 1.0 or ratio > 50.0:
        raise ValidationError(f"ducking ratio must be in [1.0, 50.0], got {ratio}")
    if attack_ms < 1.0 or attack_ms > 5000.0 or release_ms < 5.0 or release_ms > 10000.0:
        raise ValidationError("ducking attack_ms must be in [1, 5000] and release_ms in [5, 10000]")

    tgt = np.asarray(target_arr, dtype=np.float64)
    sc = np.asarray(sidechain_arr, dtype=np.float64)
    if tgt.ndim not in (1, 2) or sc.ndim not in (1, 2):
        raise ValidationError(f"Sidechain ducking expects 1D or 2D arrays, got target {tgt.shape} and sidechain {sc.shape}")
    was_1d = tgt.ndim == 1
    tgt_2d = tgt[:, np.newaxis] if was_1d else tgt
    sc_2d = sc[:, np.newaxis] if sc.ndim == 1 else sc
    if not (np.all(np.isfinite(tgt_2d)) and np.all(np.isfinite(sc_2d))):
        raise ValidationError("Sidechain ducking inputs must contain only finite samples")

    n = tgt_2d.shape[0]
    if n == 0 or sc_2d.shape[0] == 0:
        empty_out = tgt.copy()
        return empty_out, {"max_duck_reduction_db": 0.0, "triggered": False, "active_ratio": 0.0}

    # Align sidechain length to target track length (zero-pad if sidechain ends earlier)
    m = min(n, sc_2d.shape[0])
    sc_det = np.zeros(n, dtype=np.float64)
    sc_det[:m] = np.max(np.abs(sc_2d[:m]), axis=1)

    # Smooth RMS-like detector envelope over 20 ms centered window (both edges clipped independently from center)
    win = max(int(round(0.02 * sample_rate)), 1)
    if win > 1 and n >= 2:
        sq = sc_det * sc_det
        cs = np.concatenate([[0.0], np.cumsum(sq, dtype=np.float64)])
        half = win // 2
        centers = np.arange(n, dtype=np.int64)
        idx0 = np.clip(centers - half, 0, n)
        idx1 = np.clip(centers - half + win, 0, n)
        sc_rms = np.sqrt(np.maximum((cs[idx1] - cs[idx0]) / np.maximum(idx1 - idx0, 1), 0.0))
    else:
        sc_rms = sc_det

    sc_db = 20.0 * np.log10(np.maximum(sc_rms, 1e-12))
    over_db = np.maximum(sc_db - threshold_db, 0.0)
    raw_gr_db = np.minimum(over_db * (1.0 - 1.0 / ratio), reduction_db)

    # Smooth gain-reduction trajectory with attack / release ballistics
    att_a = math.exp(-1.0 / max(attack_ms * sample_rate / 1000.0, 1.0))
    rel_a = math.exp(-1.0 / max(release_ms * sample_rate / 1000.0, 1.0))
    sm_gr = np.empty(n, dtype=np.float64)
    cur = 0.0
    for i in range(n):
        v = float(raw_gr_db[i])
        cur = (att_a * cur + (1.0 - att_a) * v) if v > cur else (rel_a * cur + (1.0 - rel_a) * v)
        sm_gr[i] = cur

    gain_lin = np.power(10.0, -sm_gr / 20.0)[:, np.newaxis]
    out_2d = tgt_2d * gain_lin
    out = out_2d[:, 0] if was_1d else out_2d
    max_duck = round(float(np.max(sm_gr)), 4)
    return out, {
        "threshold_db": threshold_db,
        "reduction_db": reduction_db,
        "ratio": ratio,
        "attack_ms": attack_ms,
        "release_ms": release_ms,
        "max_duck_reduction_db": max_duck,
        "triggered": bool(max_duck > 0.01),
        "active_ratio": round(float(np.mean(sm_gr > 0.05)), 4),
    }


def limit_true_peak(
    buf: AudioBuffer,
    *,
    ceiling_dbtp: float = -1.0,
    lookahead_ms: float = 5.0,
    release_ms: float = 60.0,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Stereo-linked lookahead true-peak limiter verified via 4x oversampled envelope."""
    ceiling_dbtp = require_finite_num("ceiling_dbtp", ceiling_dbtp)
    lookahead_ms = require_finite_num("lookahead_ms", lookahead_ms)
    release_ms = require_finite_num("release_ms", release_ms)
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
        "triggered": bool(max_gr_db > 0.01),
        "after_true_peak_dbtp": round(after_tp, 4) if after_tp is not None else None,
    }
