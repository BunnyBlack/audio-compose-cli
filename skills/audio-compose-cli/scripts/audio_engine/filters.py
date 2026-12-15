"""Deterministic float64 tone shaping & restoration: SOS filters, RBJ/dynamic EQ, Match EQ, denoise, de-esser, de-clicker."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy import signal

from .model import (
    AudioBuffer,
    EPS,
    ValidationError,
    db_to_linear,
    linear_to_db,
    require_finite_num,
    require_strict_bool,
    require_strict_int,
    sec_to_frames,
)

VALID_CHANNEL_SELECTORS = ("both", "left", "right", "mid", "side")
SHELF_MAX_Q = 1.0 / math.sqrt(2.0)

_require_finite_num = require_finite_num
_require_strict_int = require_strict_int


def parse_click_regions(
    raw_regions: Any,
    sample_rate: int,
    *,
    total_frames: int | None = None,
    total_channels: int | None = None,
) -> list[tuple[int, int, tuple[int, ...] | None]]:
    """Strictly parse click repair regions (preserving optional per-event channels) without silent truncation."""
    if not isinstance(raw_regions, list):
        raise ValidationError("Click regions must be a list")
    parsed: list[tuple[int, int, tuple[int, ...] | None]] = []
    for idx, item in enumerate(raw_regions):
        chs_out: tuple[int, ...] | None = None
        if isinstance(item, dict) and ("start_frame" in item or "end_frame" in item):
            if "start_frame" not in item or "end_frame" not in item:
                raise ValidationError(f"Click region[{idx}] must specify both start_frame and end_frame")
            a = require_strict_int(f"regions[{idx}].start_frame", item["start_frame"])
            b = require_strict_int(f"regions[{idx}].end_frame", item["end_frame"])
            if "channels" in item and item["channels"] is not None:
                if not isinstance(item["channels"], list) or not item["channels"]:
                    raise ValidationError(f"Click region[{idx}].channels must be a non-empty list of channel indices")
                parsed_chs = [require_strict_int(f"regions[{idx}].channels[{ci}]", cv) for ci, cv in enumerate(item["channels"])]
                if any(c < 0 for c in parsed_chs) or (total_channels is not None and any(c >= total_channels for c in parsed_chs)):
                    raise ValidationError(f"Click region[{idx}].channels out of range: {parsed_chs}")
                chs_out = tuple(sorted(set(parsed_chs)))
        elif isinstance(item, dict) and ("start_s" in item or "end_s" in item):
            if "start_s" not in item or "end_s" not in item:
                raise ValidationError(f"Click region[{idx}] must specify both start_s and end_s")
            s0 = require_finite_num(f"regions[{idx}].start_s", item["start_s"])
            s1 = require_finite_num(f"regions[{idx}].end_s", item["end_s"])
            if s0 < 0.0 or s1 <= s0:
                raise ValidationError(f"Click region[{idx}] requires 0 <= start_s < end_s, got [{s0}, {s1})")
            a = sec_to_frames(s0, sample_rate)
            b = sec_to_frames(s1, sample_rate)
            if "channels" in item and item["channels"] is not None:
                if not isinstance(item["channels"], list) or not item["channels"]:
                    raise ValidationError(f"Click region[{idx}].channels must be a non-empty list of channel indices")
                parsed_chs = [require_strict_int(f"regions[{idx}].channels[{ci}]", cv) for ci, cv in enumerate(item["channels"])]
                if any(c < 0 for c in parsed_chs) or (total_channels is not None and any(c >= total_channels for c in parsed_chs)):
                    raise ValidationError(f"Click region[{idx}].channels out of range: {parsed_chs}")
                chs_out = tuple(sorted(set(parsed_chs)))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            s0 = require_finite_num(f"regions[{idx}][0]", item[0])
            s1 = require_finite_num(f"regions[{idx}][1]", item[1])
            if s0 < 0.0 or s1 <= s0:
                raise ValidationError(f"Click region[{idx}] requires 0 <= start_s < end_s, got [{s0}, {s1})")
            a = sec_to_frames(s0, sample_rate)
            b = sec_to_frames(s1, sample_rate)
        else:
            raise ValidationError(f"Invalid click region entry at index {idx}: {item!r}")
        if a < 0 or a >= b:
            raise ValidationError(f"Click region[{idx}] has invalid frame span [{a}, {b})")
        if total_frames is not None and b > total_frames:
            raise ValidationError(f"Click region[{idx}] end_frame {b} exceeds audio length {total_frames}")
        parsed.append((a, b, chs_out))
    return parsed


def _apply_on_channels(
    buf: AudioBuffer,
    channels: str,
    fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply a float64 (frames, ch) -> (frames, ch) filter to selected channel(s) or Mid/Side."""
    sel = str(channels).lower()
    if sel not in VALID_CHANNEL_SELECTORS:
        raise ValidationError(f"channels must be one of {list(VALID_CHANNEL_SELECTORS)}, got {channels!r}")
    x64 = buf.samples.astype(np.float64)
    if x64.shape[0] == 0 or sel == "both":
        return fn(x64)
    if buf.channels != 2:
        raise ValidationError(f"Channel selector {sel!r} requires 2-channel stereo audio (got {buf.channels}ch)")
    if sel == "left":
        out = x64.copy()
        out[:, 0:1] = fn(x64[:, 0:1])
        return out
    if sel == "right":
        out = x64.copy()
        out[:, 1:2] = fn(x64[:, 1:2])
        return out
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    mid = (x64[:, 0:1] + x64[:, 1:2]) * inv_sqrt2
    side = (x64[:, 0:1] - x64[:, 1:2]) * inv_sqrt2
    if sel == "mid":
        mid = fn(mid)
    else:
        side = fn(side)
    left = (mid + side) * inv_sqrt2
    right = (mid - side) * inv_sqrt2
    return np.concatenate([left, right], axis=1)


def _apply_sos_array(x64: np.ndarray, sos: np.ndarray, *, zero_phase: bool = False) -> np.ndarray:
    if x64.shape[0] == 0:
        return x64.copy()
    if zero_phase:
        min_len = 3 * (sos.shape[0] * 2 + 1) + 1
        if x64.shape[0] < min_len:
            raise ValidationError(
                f"Audio too short ({x64.shape[0]} frames) for --zero-phase filtering (requires >= {min_len} frames)"
            )
        return signal.sosfiltfilt(sos, x64, axis=0)
    return signal.sosfilt(sos, x64, axis=0)


def _apply_sos_filter(
    buf: AudioBuffer,
    sos: np.ndarray,
    *,
    zero_phase: bool = False,
    channels: str = "both",
) -> np.ndarray:
    y = _apply_on_channels(buf, channels, lambda x: _apply_sos_array(x, sos, zero_phase=zero_phase))
    return y.astype(np.float32)


def highpass_filter(
    buf: AudioBuffer,
    cutoff_hz: float,
    *,
    order: int = 4,
    zero_phase: bool = False,
    channels: str = "both",
) -> tuple[AudioBuffer, dict[str, Any]]:
    cutoff_hz = _require_finite_num("highpass cutoff_hz", cutoff_hz)
    order = _require_strict_int("filter order", order)
    nyq = buf.sample_rate * 0.5
    if not (0.5 < cutoff_hz < nyq * 0.99):
        raise ValidationError(f"highpass cutoff_hz must be in (0.5, {nyq * 0.99:.1f}), got {cutoff_hz}")
    if not (1 <= order <= 12):
        raise ValidationError(f"filter order must be in [1, 12], got {order}")
    sos = signal.butter(order, cutoff_hz / nyq, btype="highpass", output="sos")
    out = _apply_sos_filter(buf, sos, zero_phase=zero_phase, channels=channels)
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "cutoff_hz": float(cutoff_hz),
        "order": int(order),
        "zero_phase": bool(zero_phase),
        "channels": str(channels).lower(),
    }


def lowpass_filter(
    buf: AudioBuffer,
    cutoff_hz: float,
    *,
    order: int = 4,
    zero_phase: bool = False,
    channels: str = "both",
) -> tuple[AudioBuffer, dict[str, Any]]:
    cutoff_hz = _require_finite_num("lowpass cutoff_hz", cutoff_hz)
    order = _require_strict_int("filter order", order)
    nyq = buf.sample_rate * 0.5
    if not (10.0 < cutoff_hz < nyq * 0.99):
        raise ValidationError(f"lowpass cutoff_hz must be in (10.0, {nyq * 0.99:.1f}), got {cutoff_hz}")
    if not (1 <= order <= 12):
        raise ValidationError(f"filter order must be in [1, 12], got {order}")
    sos = signal.butter(order, cutoff_hz / nyq, btype="lowpass", output="sos")
    out = _apply_sos_filter(buf, sos, zero_phase=zero_phase, channels=channels)
    warnings = []
    if str(channels).lower() == "both" and cutoff_hz < 14000.0 and buf.sample_rate >= 44100:
        warnings.append(
            f"Global lowpass at {cutoff_hz:.0f} Hz removes upper-band air/micro-transients; "
            "consider a peaking EQ, dynamic EQ, or de-esser if high-frequency detail matters."
        )
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "cutoff_hz": float(cutoff_hz),
        "order": int(order),
        "zero_phase": bool(zero_phase),
        "channels": str(channels).lower(),
        "warnings": warnings,
    }


def _rbj_biquad_sos(freq_hz: float, sample_rate: int, gain_db: float, q: float, filter_type: str) -> np.ndarray:
    freq_hz = _require_finite_num("EQ frequency_hz", freq_hz)
    gain_db = _require_finite_num("EQ gain_db", gain_db)
    q = _require_finite_num("EQ q", q)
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
    channels: str = "both",
) -> tuple[AudioBuffer, dict[str, Any]]:
    sos = _rbj_biquad_sos(frequency_hz, buf.sample_rate, gain_db, q, filter_type)
    out = _apply_sos_filter(buf, sos, zero_phase=False, channels=channels)
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "frequency_hz": float(frequency_hz),
        "gain_db": float(gain_db),
        "q": float(q),
        "filter_type": filter_type,
        "channels": str(channels).lower(),
    }


def _envelope_follower(det: np.ndarray, sample_rate: int, attack_ms: float, release_ms: float) -> np.ndarray:
    att_a = math.exp(-1.0 / max(attack_ms * sample_rate / 1000.0, 1.0))
    rel_a = math.exp(-1.0 / max(release_ms * sample_rate / 1000.0, 1.0))
    env = np.empty_like(det, dtype=np.float64)
    cur = 0.0
    for i in range(det.size):
        v = float(det[i])
        cur = (att_a * cur + (1.0 - att_a) * v) if v > cur else (rel_a * cur + (1.0 - rel_a) * v)
        env[i] = cur
    return env


def _prepare_dynamic_eq_spec(
    sample_rate: int,
    *,
    frequency_hz: float,
    q: float | None = None,
    threshold_db: float = -24.0,
    ratio: float = 3.0,
    range_db: float = -6.0,
    attack_ms: float = 5.0,
    release_ms: float = 60.0,
    filter_type: str = "peaking",
    detect_low_hz: float | None = None,
    detect_high_hz: float | None = None,
    label: str = "dynamic_eq",
) -> dict[str, Any]:
    """Validate and precompute filter/detector SOS coefficients for dynamic EQ and sidechain dynamic EQ."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValidationError(f"{label} sample_rate must be a positive integer, got {sample_rate!r}")
    frequency_hz = _require_finite_num(f"{label} frequency_hz", frequency_hz)
    threshold_db = _require_finite_num(f"{label} threshold_db", threshold_db)
    ratio = _require_finite_num(f"{label} ratio", ratio)
    range_db = _require_finite_num(f"{label} range_db", range_db)
    attack_ms = _require_finite_num(f"{label} attack_ms", attack_ms)
    release_ms = _require_finite_num(f"{label} release_ms", release_ms)

    if filter_type not in {"peaking", "lowshelf", "highshelf"}:
        raise ValidationError(f"Unknown EQ filter_type {filter_type!r}; use peaking, lowshelf, or highshelf")
    if q is None:
        q_val = SHELF_MAX_Q if filter_type in {"lowshelf", "highshelf"} else 2.0
    else:
        q_val = _require_finite_num(f"{label} q", q)
    if filter_type in {"lowshelf", "highshelf"}:
        if not (0.1 <= q_val <= SHELF_MAX_Q):
            raise ValidationError(
                f"{label} {filter_type} requires monotonic Q in [0.1, {SHELF_MAX_Q:.6f}] to prevent shelf resonance overshoot (got {q_val})"
            )
        q_eff = q_val
    else:
        if q_val <= 0.05 or q_val > 30.0:
            raise ValidationError(f"{label} Q must be in (0.05, 30.0], got {q_val}")
        q_eff = q_val

    if ratio < 1.0 or ratio > 50.0:
        raise ValidationError(f"{label} ratio must be in [1.0, 50.0], got {ratio}")
    if abs(range_db) < 0.05 or abs(range_db) > 24.0:
        raise ValidationError(f"{label} range_db magnitude must be in [0.05, 24.0], got {range_db}")
    if attack_ms < 0.1 or attack_ms > 1000.0 or release_ms < 1.0 or release_ms > 5000.0:
        raise ValidationError(f"{label} attack_ms must be in [0.1, 1000] and release_ms in [1, 5000]")

    nyq = sample_rate * 0.5
    is_shelf = filter_type in {"lowshelf", "highshelf"}
    sos_max = _rbj_biquad_sos(frequency_hz, sample_rate, range_db, q_eff, filter_type)
    sos_shelf_half = _rbj_biquad_sos(frequency_hz, sample_rate, range_db * 0.5, q_eff, filter_type) if is_shelf else None

    if (detect_low_hz is None) != (detect_high_hz is None):
        raise ValidationError("Specify both detect_low_hz and detect_high_hz, or omit both")
    if detect_low_hz is not None and detect_high_hz is not None:
        d_lo = _require_finite_num(f"{label} detect_low_hz", detect_low_hz)
        d_hi = _require_finite_num(f"{label} detect_high_hz", detect_high_hz)
        if not (5.0 <= d_lo < d_hi < nyq * 0.97) or (d_lo / nyq) >= (d_hi / nyq) or (d_hi - d_lo) < max(nyq * 1e-6, 1e-6):
            raise ValidationError(f"Invalid detector band [{d_lo}, {d_hi}] Hz for sample_rate={sample_rate}")
        sos_det = signal.butter(2, [d_lo / nyq, d_hi / nyq], btype="bandpass", output="sos")
    elif filter_type == "lowshelf":
        if not (10.0 <= frequency_hz < nyq * 0.92):
            raise ValidationError(
                f"{label} lowshelf frequency_hz must be in [10.0, {nyq * 0.92:.1f}) without explicit detector band, got {frequency_hz}"
            )
        d_lo = 0.0
        d_hi = min(max(frequency_hz * 1.25, frequency_hz + 5.0), nyq * 0.96)
        sos_det = signal.butter(2, d_hi / nyq, btype="lowpass", output="sos")
    elif filter_type == "highshelf":
        if not (20.0 <= frequency_hz < nyq * 0.95):
            raise ValidationError(
                f"{label} highshelf frequency_hz must be in [20.0, {nyq * 0.95:.1f}) without explicit detector band, got {frequency_hz}"
            )
        d_lo = max(min(frequency_hz * 0.8, frequency_hz - 5.0), 10.0)
        d_hi = nyq
        sos_det = signal.butter(2, d_lo / nyq, btype="highpass", output="sos")
    else:
        if not (15.0 <= frequency_hz <= nyq * 0.94):
            raise ValidationError(
                f"{label} peaking frequency_hz must be in [15.0, {nyq * 0.94:.1f}] without explicit detector band, got {frequency_hz}"
            )
        half_bw = frequency_hz / (2.0 * max(q_eff, 0.25))
        d_lo = max(5.0, min(frequency_hz - half_bw, frequency_hz * 0.92))
        d_hi = min(nyq * 0.97, max(frequency_hz + half_bw, frequency_hz * 1.08))
        if not (0.0 < d_lo < frequency_hz < d_hi < nyq * 0.98):
            raise ValidationError(
                f"Could not construct valid default detector band around {frequency_hz} Hz (sample_rate={sample_rate}); "
                "specify detect_low_hz and detect_high_hz explicitly"
            )
        sos_det = signal.butter(2, [d_lo / nyq, d_hi / nyq], btype="bandpass", output="sos")

    g_max_lin = db_to_linear(range_db)
    q_reported = (math.floor(float(q_eff) * 1e6) / 1e6) if is_shelf else round(float(q_eff), 6)
    return {
        "sample_rate": sample_rate,
        "frequency_hz": float(frequency_hz),
        "q_eff": float(q_eff),
        "q_reported": q_reported,
        "filter_type": filter_type,
        "is_shelf": is_shelf,
        "threshold_db": float(threshold_db),
        "ratio": float(ratio),
        "range_db": float(range_db),
        "attack_ms": float(attack_ms),
        "release_ms": float(release_ms),
        "d_lo": float(d_lo),
        "d_hi": float(d_hi),
        "sos_max": sos_max,
        "sos_shelf_half": sos_shelf_half,
        "sos_det": sos_det,
        "denom_lin": g_max_lin - 1.0,
    }


def _compute_dynamic_eq_weights(det_x64: np.ndarray, spec: dict[str, Any]) -> tuple[np.ndarray, float, float]:
    """Compute per-frame dynamic EQ activation weights w in [0, 1] and telemetry from detector signal."""
    n = det_x64.shape[0]
    if n == 0:
        return np.zeros((0, 1), dtype=np.float64), 0.0, 0.0
    sos_det = spec["sos_det"]
    det_sig = signal.sosfiltfilt(sos_det, det_x64, axis=0) if n > 30 else signal.sosfilt(sos_det, det_x64, axis=0)
    det = np.max(np.abs(det_sig), axis=1)
    env = _envelope_follower(det, spec["sample_rate"], spec["attack_ms"], spec["release_ms"])
    # Digital silence (env <= 1e-12) must never trigger dynamic EQ regardless of threshold_db
    env_db = 20.0 * np.log10(np.maximum(env, 1e-12))
    over_db = np.where(env > 1e-12, np.maximum(env_db - spec["threshold_db"], 0.0), 0.0)
    mag_db = np.minimum(over_db * (1.0 - 1.0 / spec["ratio"]), abs(spec["range_db"]))
    max_gain_change = float(np.max(mag_db)) if mag_db.size else 0.0
    active_ratio = float(np.mean(mag_db > 0.05)) if mag_db.size else 0.0
    if max_gain_change <= 1e-6:
        return np.zeros((n, 1), dtype=np.float64), max_gain_change, active_ratio
    signed_db = -mag_db if spec["range_db"] < 0.0 else mag_db
    target_lin = np.power(10.0, signed_db / 20.0)
    w = np.clip((target_lin - 1.0) / spec["denom_lin"], 0.0, 1.0)[:, np.newaxis]
    return w, max_gain_change, active_ratio


def _sos_settling_frames(
    sos: np.ndarray,
    *,
    target_decay: float = 1e-4,
    min_frames: int = 64,
    max_frames: int = 192000,
    include_zeros: bool = False,
) -> int:
    """Estimate impulse-response settling length from SOS maximum pole (and optional zero) radius."""
    try:
        zeros, poles, _ = signal.sos2zpk(sos)
    except Exception:
        return min_frames
    radii: list[float] = []
    if poles.size > 0:
        radii.append(float(np.max(np.abs(poles))))
    if include_zeros and zeros.size > 0:
        z_abs = np.abs(zeros)
        z_eff = np.where(z_abs > 1.0, 1.0 / z_abs, z_abs)
        radii.append(float(np.max(z_eff)))
    if not radii:
        return min_frames
    r_max = max(radii)
    if not (0.0 < r_max < 1.0):
        return max_frames if r_max >= 1.0 else min_frames
    r_eff = min(r_max, 1.0 - 1e-12)
    est = int(math.ceil(math.log(target_decay) / math.log(r_eff)))
    return max(min_frames, min(est, max_frames))


def _apply_dynamic_eq_with_weights(x64: np.ndarray, w: np.ndarray, max_gain_change: float, spec: dict[str, Any]) -> np.ndarray:
    """Apply precomputed activation weights w in [0, 1] to float64 (frames, ch) audio."""
    n = x64.shape[0]
    if n == 0 or max_gain_change <= 1e-6:
        return x64.copy()
    if spec["is_shelf"]:
        # Symmetric self-adjoint zero-padded FFT operator: y = x + sqrt(w) * (P^T (|H_max| - I) P) (sqrt(w) * x).
        # Guarantees exact 0 <= T <= I (cut never increases energy), T >= I (boost never decreases energy),
        # full pole+zero settling zero-padding (since |H(e^jw)| = sqrt(H(z)H(z^-1)) has branch points at both
        # poles and zeros) to eliminate circular wrap-around across arbitrary lengths/sample rates/Q,
        # and exact equivalence to (1 - w)*x + w*H(x) for constant w.
        pad = _sos_settling_frames(
            spec["sos_max"],
            target_decay=1e-7,
            min_frames=64,
            max_frames=4194304,
            include_zeros=True,
        )
        n_fft = 1 << int(math.ceil(math.log2(n + 2 * pad)))
        freqs_s = np.fft.rfftfreq(n_fft, d=1.0 / float(spec["sample_rate"]))
        _, h_s = signal.sosfreqz(spec["sos_max"], worN=freqs_s, fs=spec["sample_rate"])
        delta_h = (np.abs(h_s) - 1.0)[:, np.newaxis]
        sw = np.sqrt(np.clip(w, 0.0, 1.0))
        swx = sw * x64
        xp = np.pad(swx, ((pad, pad), (0, 0)), mode="constant")
        diff = np.fft.irfft(np.fft.rfft(xp, n=n_fft, axis=0) * delta_h, n=n_fft, axis=0)[pad : pad + n]
        return x64 + sw * diff
    y_max = signal.sosfilt(spec["sos_max"], x64, axis=0)
    return x64 + w * (y_max - x64)


def dynamic_eq(
    buf: AudioBuffer,
    *,
    frequency_hz: float,
    q: float | None = None,
    threshold_db: float = -24.0,
    ratio: float = 3.0,
    range_db: float = -6.0,
    attack_ms: float = 5.0,
    release_ms: float = 60.0,
    filter_type: str = "peaking",
    detect_low_hz: float | None = None,
    detect_high_hz: float | None = None,
    channels: str = "both",
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Deterministic stereo-linked (or channel-selected) parametric dynamic EQ.

    Attenuates (negative range_db) or boosts (positive range_db) around frequency_hz only when
    the detector band envelope exceeds threshold_db, using phase-coherent RBJ parallel crossfading.
    Shelf modes enforce monotonic Q <= 1/sqrt(2) (~0.7071) so dynamic cuts/boosts never invert polarity
    or resonate beyond range_db.
    """
    spec = _prepare_dynamic_eq_spec(
        buf.sample_rate,
        frequency_hz=frequency_hz,
        q=q,
        threshold_db=threshold_db,
        ratio=ratio,
        range_db=range_db,
        attack_ms=attack_ms,
        release_ms=release_ms,
        filter_type=filter_type,
        detect_low_hz=detect_low_hz,
        detect_high_hz=detect_high_hz,
        label="dynamic_eq",
    )
    if not np.all(np.isfinite(buf.samples)):
        raise ValidationError("dynamic_eq input must contain only finite samples")

    telemetry: dict[str, float] = {"max_gain_change_db": 0.0, "active_ratio": 0.0}

    def _process(x64: np.ndarray) -> np.ndarray:
        w, max_gc, act_r = _compute_dynamic_eq_weights(x64, spec)
        telemetry["max_gain_change_db"] = max_gc
        telemetry["active_ratio"] = act_r
        return _apply_dynamic_eq_with_weights(x64, w, max_gc, spec)

    out = _apply_on_channels(buf, channels, _process).astype(np.float32)
    max_change = round(telemetry["max_gain_change_db"], 4)
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "frequency_hz": spec["frequency_hz"],
        "q": spec["q_reported"],
        "filter_type": spec["filter_type"],
        "threshold_db": spec["threshold_db"],
        "ratio": spec["ratio"],
        "range_db": spec["range_db"],
        "attack_ms": spec["attack_ms"],
        "release_ms": spec["release_ms"],
        "detect_band_hz": [round(spec["d_lo"], 2), round(spec["d_hi"], 2)],
        "channels": str(channels).lower(),
        "max_applied_gain_change_db": max_change,
        "triggered": bool(max_change > 0.01),
        "active_ratio": round(telemetry["active_ratio"], 4),
    }


def apply_sidechain_dynamic_eq_array(
    target_arr: np.ndarray,
    sidechain_arr: np.ndarray,
    sample_rate: int,
    *,
    frequency_hz: float,
    q: float | None = None,
    threshold_db: float = -30.0,
    ratio: float = 4.0,
    range_db: float = -4.0,
    attack_ms: float = 15.0,
    release_ms: float = 120.0,
    filter_type: str = "peaking",
    detect_low_hz: float | None = None,
    detect_high_hz: float | None = None,
    channels: str = "both",
) -> tuple[np.ndarray, dict[str, Any]]:
    """External sidechain dynamic EQ operating in float64 on (frames, ch) or 1D (frames,) arrays."""
    spec = _prepare_dynamic_eq_spec(
        sample_rate,
        frequency_hz=frequency_hz,
        q=q,
        threshold_db=threshold_db,
        ratio=ratio,
        range_db=range_db,
        attack_ms=attack_ms,
        release_ms=release_ms,
        filter_type=filter_type,
        detect_low_hz=detect_low_hz,
        detect_high_hz=detect_high_hz,
        label="sidechain_dynamic_eq",
    )
    sel = str(channels).lower()
    if sel not in VALID_CHANNEL_SELECTORS:
        raise ValidationError(f"channels must be one of {list(VALID_CHANNEL_SELECTORS)}, got {channels!r}")

    tgt = np.asarray(target_arr, dtype=np.float64)
    sc = np.asarray(sidechain_arr, dtype=np.float64)
    if tgt.ndim not in (1, 2) or sc.ndim not in (1, 2):
        raise ValidationError(
            f"sidechain_dynamic_eq expects 1D or 2D arrays, got target {tgt.shape} and sidechain {sc.shape}"
        )
    was_1d = tgt.ndim == 1
    tgt_2d = tgt[:, np.newaxis] if was_1d else tgt
    sc_2d = sc[:, np.newaxis] if sc.ndim == 1 else sc
    if sel != "both" and tgt_2d.shape[1] != 2:
        raise ValidationError(f"Channel selector {sel!r} requires 2-channel stereo target audio (got {tgt_2d.shape[1]}ch)")
    if not (np.all(np.isfinite(tgt_2d)) and np.all(np.isfinite(sc_2d))):
        raise ValidationError("sidechain_dynamic_eq inputs must contain only finite samples")

    n = tgt_2d.shape[0]
    if n == 0 or sc_2d.shape[0] == 0:
        return tgt.copy(), {
            "frequency_hz": spec["frequency_hz"],
            "q": spec["q_reported"],
            "filter_type": spec["filter_type"],
            "threshold_db": spec["threshold_db"],
            "ratio": spec["ratio"],
            "range_db": spec["range_db"],
            "attack_ms": spec["attack_ms"],
            "release_ms": spec["release_ms"],
            "detect_band_hz": [round(spec["d_lo"], 2), round(spec["d_hi"], 2)],
            "channels": sel,
            "max_applied_gain_change_db": 0.0,
            "triggered": False,
            "active_ratio": 0.0,
        }

    # Align sidechain length to target track length (zero-pad if sidechain ends earlier)
    m = min(n, sc_2d.shape[0])
    sc_aligned = np.zeros((n, sc_2d.shape[1]), dtype=np.float64)
    sc_aligned[:m] = sc_2d[:m]

    w, max_gc, act_r = _compute_dynamic_eq_weights(sc_aligned, spec)
    if max_gc <= 1e-6:
        out_2d = tgt_2d.copy()
    else:
        def _apply_sel(x64: np.ndarray) -> np.ndarray:
            return _apply_dynamic_eq_with_weights(x64, w, max_gc, spec)

        if sel == "both":
            out_2d = _apply_sel(tgt_2d)
        elif sel == "left":
            out_2d = tgt_2d.copy()
            out_2d[:, 0:1] = _apply_sel(tgt_2d[:, 0:1])
        elif sel == "right":
            out_2d = tgt_2d.copy()
            out_2d[:, 1:2] = _apply_sel(tgt_2d[:, 1:2])
        else:
            inv_sqrt2 = 1.0 / math.sqrt(2.0)
            mid = (tgt_2d[:, 0:1] + tgt_2d[:, 1:2]) * inv_sqrt2
            side = (tgt_2d[:, 0:1] - tgt_2d[:, 1:2]) * inv_sqrt2
            if sel == "mid":
                mid = _apply_sel(mid)
            else:
                side = _apply_sel(side)
            out_2d = np.concatenate([(mid + side) * inv_sqrt2, (mid - side) * inv_sqrt2], axis=1)

    max_change = round(max_gc, 4)
    out = out_2d[:, 0] if was_1d else out_2d
    return out, {
        "frequency_hz": spec["frequency_hz"],
        "q": spec["q_reported"],
        "filter_type": spec["filter_type"],
        "threshold_db": spec["threshold_db"],
        "ratio": spec["ratio"],
        "range_db": spec["range_db"],
        "attack_ms": spec["attack_ms"],
        "release_ms": spec["release_ms"],
        "detect_band_hz": [round(spec["d_lo"], 2), round(spec["d_hi"], 2)],
        "channels": sel,
        "max_applied_gain_change_db": max_change,
        "triggered": bool(max_change > 0.01),
        "active_ratio": round(act_r, 4),
    }


def sidechain_dynamic_eq(
    buf: AudioBuffer,
    sidechain_buf: AudioBuffer,
    *,
    frequency_hz: float,
    q: float | None = None,
    threshold_db: float = -30.0,
    ratio: float = 4.0,
    range_db: float = -4.0,
    attack_ms: float = 15.0,
    release_ms: float = 120.0,
    filter_type: str = "peaking",
    detect_low_hz: float | None = None,
    detect_high_hz: float | None = None,
    channels: str = "both",
) -> tuple[AudioBuffer, dict[str, Any]]:
    """External sidechain dynamic EQ on AudioBuffer target keyed by AudioBuffer sidechain."""
    if buf.sample_rate != sidechain_buf.sample_rate:
        raise ValidationError(
            f"Sample rate mismatch for sidechain_dynamic_eq: target {buf.sample_rate} Hz != sidechain {sidechain_buf.sample_rate} Hz"
        )
    out64, meta = apply_sidechain_dynamic_eq_array(
        buf.samples.astype(np.float64),
        sidechain_buf.samples.astype(np.float64),
        buf.sample_rate,
        frequency_hz=frequency_hz,
        q=q,
        threshold_db=threshold_db,
        ratio=ratio,
        range_db=range_db,
        attack_ms=attack_ms,
        release_ms=release_ms,
        filter_type=filter_type,
        detect_low_hz=detect_low_hz,
        detect_high_hz=detect_high_hz,
        channels=channels,
    )
    return AudioBuffer(samples=out64.astype(np.float32), sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), meta


VALID_AUTOMATED_FILTER_PARAMS = ("highshelf_gain_db", "lowshelf_gain_db", "lowpass_hz", "highpass_hz")


def apply_automated_filter_array(
    x64: np.ndarray,
    sample_rate: int,
    param: str,
    curve_values: np.ndarray,
    *,
    frequency_hz: float | None = None,
    q: float | None = None,
    order: int = 2,
    channels: str = "both",
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Apply a time-varying filter parameter curve in float64 using unconditionally stable overlapping static-SOS crossfades."""
    if param not in VALID_AUTOMATED_FILTER_PARAMS:
        raise ValidationError(
            f"Unsupported automated filter param {param!r}; expected one of {list(VALID_AUTOMATED_FILTER_PARAMS)}"
        )
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValidationError(f"sample_rate must be a positive integer, got {sample_rate!r}")
    sel = str(channels).lower()
    if sel not in VALID_CHANNEL_SELECTORS:
        raise ValidationError(f"channels must be one of {list(VALID_CHANNEL_SELECTORS)}, got {channels!r}")
    hop_ms = _require_finite_num("hop_ms", hop_ms)
    if hop_ms <= 0.0:
        raise ValidationError(f"hop_ms must be > 0, got {hop_ms}")

    arr = np.asarray(x64, dtype=np.float64)
    if arr.ndim != 2:
        raise ValidationError(f"apply_automated_filter_array expects 2D (frames, ch) array, got {arr.shape}")
    if sel != "both" and arr.shape[1] != 2:
        raise ValidationError(f"Channel selector {sel!r} requires 2-channel stereo audio (got {arr.shape[1]}ch)")
    n = arr.shape[0]
    vals = np.asarray(curve_values, dtype=np.float64)
    if vals.ndim != 1 or vals.shape[0] != n:
        raise ValidationError(f"curve_values must be 1D with length {n}, got {vals.shape}")
    if not (np.all(np.isfinite(arr)) and np.all(np.isfinite(vals))):
        raise ValidationError("apply_automated_filter_array inputs and curve_values must be finite")

    nyq = sample_rate * 0.5
    if param in {"highshelf_gain_db", "lowshelf_gain_db"}:
        if frequency_hz is None:
            raise ValidationError(f"Automated {param} requires 'frequency_hz'")
        freq_val = _require_finite_num("frequency_hz", frequency_hz)
        if not (1.0 < freq_val < nyq * 0.98):
            raise ValidationError(f"Automated {param} frequency_hz must be in (1.0, {nyq * 0.98:.1f}), got {freq_val}")
        q_val = SHELF_MAX_Q if q is None else _require_finite_num("q", q)
        if not (0.1 <= q_val <= SHELF_MAX_Q):
            raise ValidationError(f"Automated {param} q must be in [0.1, {SHELF_MAX_Q:.6f}], got {q_val}")
        if n > 0 and float(np.max(np.abs(vals))) > 24.0:
            raise ValidationError(f"Automated {param} gain values must stay within [-24.0, 24.0] dB")
        ftype = "highshelf" if param == "highshelf_gain_db" else "lowshelf"

        def _make_sos(v: float) -> np.ndarray:
            return _rbj_biquad_sos(freq_val, sample_rate, v, q_val, ftype)
    else:
        ord_val = _require_strict_int("order", order)
        if not (1 <= ord_val <= 6):
            raise ValidationError(f"Automated {param} order must be an integer in [1, 6], got {ord_val}")
        lo_bound = 10.0 if param == "lowpass_hz" else 0.5
        if n > 0 and (float(np.min(vals)) <= lo_bound or float(np.max(vals)) >= nyq * 0.99):
            raise ValidationError(
                f"Automated {param} cutoff values must stay in ({lo_bound}, {nyq * 0.99:.1f}) Hz"
            )
        btype = "lowpass" if param == "lowpass_hz" else "highpass"

        def _make_sos(v: float) -> np.ndarray:
            return signal.butter(ord_val, v / nyq, btype=btype, output="sos")

    if n == 0:
        return arr.copy()

    hop_ms_f = require_finite_num("hop_ms", hop_ms)
    if hop_ms_f <= 0.0:
        raise ValidationError(f"hop_ms must be > 0, got {hop_ms_f}")
    max_hop = max(n // 2, 1)
    max_hop_ms = (max_hop * 1000.0) / float(sample_rate)
    hop_global = max_hop if hop_ms_f >= max_hop_ms else max(1, min(int(round(hop_ms_f * sample_rate / 1000.0)), max_hop))

    def _build_adaptive_knots() -> tuple[list[int], list[float]]:
        """Error-bounded hybrid knot selection guaranteeing |u - interp(u)| <= step_tol everywhere."""
        if n <= 1:
            return [0, n], [float(vals[0]), float(vals[0])]
        is_freq = param in {"lowpass_hz", "highpass_hz"}
        u = np.log(vals) if is_freq else vals
        step_tol = 0.015 if is_freq else 0.15  # ~1.5% cutoff change or 0.15 dB shelf gain change

        du = np.diff(u)
        # Mandatory boundaries: endpoints + abrupt jumps + regime changes when sparse
        jump_idx = np.flatnonzero(np.abs(du) >= step_tol)
        sgn = np.where(du > 1e-12, 1, np.where(du < -1e-12, -1, 0))
        regime_changes = np.flatnonzero(sgn[1:] != sgn[:-1]) + 1 if sgn.size >= 2 else np.empty(0, dtype=np.int64)

        mandatory: set[int] = {0, n - 1}
        for ji in jump_idx:
            mandatory.add(int(ji))
            mandatory.add(int(ji) + 1)
        # Unconditionally lock EVERY flat-plateau boundary (entry/exit of constant runs where du == 0),
        # independent of how many non-flat direction oscillations occur elsewhere in the curve.
        is_flat = sgn == 0
        if is_flat.size >= 2:
            for fe in np.flatnonzero(is_flat[1:] != is_flat[:-1]) + 1:
                mandatory.add(int(fe))
        if regime_changes.size <= 4096:
            for ri in regime_changes:
                mandatory.add(int(ri))

        knots = sorted(mandatory)
        # Exact stack-based Douglas-Peucker refinement: ZERO silent exit or knot-budget drop!
        # Guarantees |u[i] - interp(knots)[i]| <= step_tol at EVERY single sample i in [0, n),
        # while snapping both ends of any flat-bottom / flat-top plateau.
        kept: set[int] = set(knots)
        stack: list[tuple[int, int]] = [(knots[j], knots[j + 1]) for j in range(len(knots) - 1)]
        while stack:
            a, b = stack.pop()
            if b - a <= 1:
                continue
            ua = float(u[a])
            ub = float(u[b])
            span = b - a
            t_seg = np.arange(1, span, dtype=np.float64) / float(span)
            chord = ua + t_seg * (ub - ua)
            err_seg = np.abs(u[a + 1 : b] - chord)
            rel_i = int(np.argmax(err_seg))
            if float(err_seg[rel_i]) <= step_tol:
                continue
            p_star = a + 1 + rel_i
            u_p = float(u[p_star])
            p_lo = p_star
            while p_lo > a + 1 and abs(float(u[p_lo - 1]) - u_p) <= 1e-12:
                p_lo -= 1
            p_hi = p_star
            while p_hi < b - 1 and abs(float(u[p_hi + 1]) - u_p) <= 1e-12:
                p_hi += 1
            kept.add(p_lo)
            kept.add(p_hi)
            if p_lo > a + 1:
                stack.append((a, p_lo))
            if b > p_hi + 1:
                stack.append((p_hi, b))

        knots_out = sorted(kept)
        if knots_out[-1] < n:
            knots_out.append(n)
        kvals_out = [float(vals[min(pos, n - 1)]) for pos in knots_out]
        return knots_out, kvals_out

    def _filter_osfc(sub: np.ndarray) -> np.ndarray:
        if float(np.max(vals) - np.min(vals)) <= 1e-9:
            return signal.sosfilt(_make_sos(float(vals[0])), sub, axis=0)

        knots, kvals = _build_adaptive_knots()
        hop = hop_global
        n_knots = len(knots)
        # Allow deep pole-settling preroll driven strictly by actual pole radius (never starved by knot count or high SR)
        max_preroll_cap = min(n, max(64, int(round(30.0 * sample_rate))))

        out = np.zeros_like(sub, dtype=np.float64)
        for k in range(n_knots):
            span_start = knots[k - 1] if k > 0 else 0
            span_end = knots[k + 1] if k < n_knots - 1 else n
            if span_end <= span_start:
                continue
            sos_k = _make_sos(kvals[k])
            settle_k = _sos_settling_frames(sos_k, target_decay=1e-7, min_frames=64, max_frames=max_preroll_cap)
            preroll = min(span_start, settle_k)
            seg_out = signal.sosfilt(sos_k, sub[span_start - preroll : span_end], axis=0)[preroll:]
            # Left overlap [knots[k-1], knots[k]) ramps IN from 0 -> 1
            if k > 0:
                l_start = knots[k - 1]
                l_end = knots[k]
                l_len = l_end - l_start
                if l_len > 0:
                    t_l = np.linspace(0.0, 1.0, l_len, endpoint=False, dtype=np.float64)
                    w_in = (0.5 * (1.0 - np.cos(math.pi * t_l)))[:, np.newaxis]
                    out[l_start:l_end] += seg_out[:l_len] * w_in
            # Right overlap [knots[k], knots[k+1]) ramps OUT from 1 -> 0
            if k < n_knots - 1:
                r_start = knots[k]
                r_end = knots[k + 1]
                r_len = r_end - r_start
                if r_len > 0:
                    off = r_start - span_start
                    t_r = np.linspace(0.0, 1.0, r_len, endpoint=False, dtype=np.float64)
                    w_out = (1.0 - 0.5 * (1.0 - np.cos(math.pi * t_r)))[:, np.newaxis]
                    out[r_start:r_end] += seg_out[off : off + r_len] * w_out
        return out

    if sel == "both":
        return _filter_osfc(arr)
    if sel == "left":
        out_arr = arr.copy()
        out_arr[:, 0:1] = _filter_osfc(arr[:, 0:1])
        return out_arr
    if sel == "right":
        out_arr = arr.copy()
        out_arr[:, 1:2] = _filter_osfc(arr[:, 1:2])
        return out_arr
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    mid = (arr[:, 0:1] + arr[:, 1:2]) * inv_sqrt2
    side = (arr[:, 0:1] - arr[:, 1:2]) * inv_sqrt2
    if sel == "mid":
        mid = _filter_osfc(mid)
    else:
        side = _filter_osfc(side)
    return np.concatenate([(mid + side) * inv_sqrt2, (mid - side) * inv_sqrt2], axis=1)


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


def validate_spectral_fingerprint(fp: Any) -> tuple[int, np.ndarray, np.ndarray]:
    """Strictly validate nested spectral fingerprint fields (rejecting bool, np.bool_, NaN/Inf, huge ints)."""
    if not isinstance(fp, dict):
        raise ValidationError("reference_fingerprint must be a JSON object")
    bpo_raw = fp["bands_per_octave"] if "bands_per_octave" in fp else 3
    bpo = require_strict_int("reference_fingerprint.bands_per_octave", bpo_raw)
    if not (1 <= bpo <= 24):
        raise ValidationError(f"reference_fingerprint.bands_per_octave must be in [1, 24], got {bpo}")
    raw_freqs = fp.get("center_frequencies_hz")
    raw_rel = fp.get("relative_db")
    if not isinstance(raw_freqs, (list, tuple, np.ndarray)) or not isinstance(raw_rel, (list, tuple, np.ndarray)):
        raise ValidationError("reference_fingerprint requires list/array 'center_frequencies_hz' and 'relative_db'")
    if isinstance(raw_freqs, np.ndarray) and raw_freqs.ndim != 1:
        raise ValidationError("reference_fingerprint.center_frequencies_hz must be 1D")
    if isinstance(raw_rel, np.ndarray) and raw_rel.ndim != 1:
        raise ValidationError("reference_fingerprint.relative_db must be 1D")
    freqs_list = [require_finite_num(f"reference_fingerprint.center_frequencies_hz[{i}]", v) for i, v in enumerate(raw_freqs)]
    rel_list = [require_finite_num(f"reference_fingerprint.relative_db[{i}]", v) for i, v in enumerate(raw_rel)]
    if len(freqs_list) < 2 or len(freqs_list) != len(rel_list):
        raise ValidationError("reference_fingerprint center_frequencies_hz and relative_db must have equal length >= 2")
    ref_freqs = np.asarray(freqs_list, dtype=np.float64)
    ref_rel = np.asarray(rel_list, dtype=np.float64)
    if float(np.min(ref_freqs)) <= 0.0:
        raise ValidationError("reference_fingerprint.center_frequencies_hz values must be > 0 Hz")
    return bpo, ref_freqs, ref_rel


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
    bpo, ref_freqs, ref_rel = validate_spectral_fingerprint(reference_fingerprint)
    strength = require_finite_num("match_eq strength", strength)
    max_gain_db = require_finite_num("match_eq max_gain_db", max_gain_db)
    min_freq_hz = require_finite_num("match_eq min_freq_hz", min_freq_hz)
    max_freq_hz = require_finite_num("match_eq max_freq_hz", max_freq_hz)
    fir_taps = require_strict_int("match_eq fir_taps", fir_taps)
    if not (0.0 <= strength <= 1.0):
        raise ValidationError(f"Match EQ strength must be in [0.0, 1.0], got {strength}")
    if max_gain_db <= 0.0 or max_gain_db > 18.0:
        raise ValidationError(f"max_gain_db must be in (0, 18], got {max_gain_db}")
    if min_freq_hz <= 0.0 or max_freq_hz <= min_freq_hz:
        raise ValidationError(f"Invalid Match EQ frequency range [{min_freq_hz}, {max_freq_hz}] Hz")
    if fir_taps % 2 == 0 or fir_taps < 65:
        raise ValidationError(f"fir_taps must be an odd integer >= 65, got {fir_taps}")

    src_fp = extract_spectral_fingerprint(
        buf,
        bands_per_octave=bpo,
    )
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
    stereo_linked: bool = False,
    n_fft: int = 2048,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Deterministic STFT spectral-gating denoiser preserving stereo phase and optional HF air."""
    prop_decrease = _require_finite_num("prop_decrease", prop_decrease)
    threshold_sigma = _require_finite_num("threshold_sigma", threshold_sigma)
    n_fft = require_strict_int("n_fft", n_fft)
    stereo_linked = require_strict_bool("stereo_linked", stereo_linked)
    if not (64 <= n_fft <= 65536):
        raise ValidationError(f"n_fft must be an integer in [64, 65536], got {n_fft}")
    if (noise_start_s is None) != (noise_end_s is None):
        raise ValidationError("Specify both noise_start_s and noise_end_s, or omit both")
    if noise_start_s is not None and noise_end_s is not None:
        noise_start_s = _require_finite_num("noise_start_s", noise_start_s)
        noise_end_s = _require_finite_num("noise_end_s", noise_end_s)
        if noise_start_s < 0.0 or noise_end_s <= noise_start_s:
            raise ValidationError(f"Invalid noise window [{noise_start_s}s, {noise_end_s}s)")
    if protect_above_hz is not None:
        protect_above_hz = _require_finite_num("protect_above_hz", protect_above_hz)
        if protect_above_hz <= 0.0:
            raise ValidationError(f"protect_above_hz must be > 0, got {protect_above_hz}")
    if not (0.0 <= prop_decrease <= 1.0):
        raise ValidationError(f"prop_decrease must be in [0.0, 1.0], got {prop_decrease}")
    if threshold_sigma < 0.0:
        raise ValidationError(f"threshold_sigma must be >= 0, got {threshold_sigma}")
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

    def _compute_noise_stats(nc: np.ndarray, mag_fallback: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if noise_src is not None:
            _, _, n_zxx = signal.stft(
                nc,
                fs=buf.sample_rate,
                nperseg=min(nperseg, nc.shape[0]),
                noverlap=min(noverlap, max(nc.shape[0] - 1, 0)),
            )
            if n_zxx.shape[0] != mag_fallback.shape[0]:
                n_mag = np.abs(
                    signal.stft(
                        np.pad(nc, (0, max(0, nperseg - nc.shape[0]))),
                        fs=buf.sample_rate,
                        nperseg=nperseg,
                        noverlap=noverlap,
                    )[2]
                )
            else:
                n_mag = np.abs(n_zxx)
            return np.mean(n_mag, axis=1, keepdims=True), np.std(n_mag, axis=1, keepdims=True)
        frame_energy = np.mean(mag_fallback ** 2, axis=0)
        k = max(1, int(math.ceil(frame_energy.size * 0.10)))
        quiet_idx = np.argsort(frame_energy)[:k]
        n_mag = mag_fallback[:, quiet_idx]
        return np.mean(n_mag, axis=1, keepdims=True), np.std(n_mag, axis=1, keepdims=True)

    def _mask_from_mag(freqs: np.ndarray, mag: np.ndarray, thresh: np.ndarray) -> np.ndarray:
        ratio = mag / np.maximum(thresh, EPS)
        soft_mask = np.clip((ratio - 0.5) / 1.5, 0.0, 1.0)
        if soft_mask.shape[1] >= 3:
            k_t = np.array([[0.25, 0.5, 0.25]], dtype=np.float64)
            soft_mask = signal.convolve2d(soft_mask, k_t, mode="same", boundary="symm")
        gain = (1.0 - prop_decrease) + prop_decrease * soft_mask
        if protect_above_hz is not None:
            protect_w = np.clip(
                (freqs - protect_above_hz * 0.85) / max(protect_above_hz * 0.30, 1.0), 0.0, 1.0
            )[:, np.newaxis]
            gain = gain * (1.0 - protect_w) + 1.0 * protect_w
        return gain

    if stereo_linked and buf.channels == 2:
        freqs, _, z_l = signal.stft(x64[:, 0], fs=buf.sample_rate, nperseg=nperseg, noverlap=noverlap)
        _, _, z_r = signal.stft(x64[:, 1], fs=buf.sample_rate, nperseg=nperseg, noverlap=noverlap)
        mag_linked = np.maximum(np.abs(z_l), np.abs(z_r))
        if noise_src is not None:
            nl_mean, nl_std = _compute_noise_stats(noise_src[:, 0], np.abs(z_l))
            nr_mean, nr_std = _compute_noise_stats(noise_src[:, min(1, noise_src.shape[1] - 1)], np.abs(z_r))
            thresh = np.maximum(nl_mean + threshold_sigma * nl_std, nr_mean + threshold_sigma * nr_std)
        else:
            n_mean, n_std = _compute_noise_stats(np.empty(0), mag_linked)
            thresh = n_mean + threshold_sigma * n_std
        shared_gain = _mask_from_mag(freqs, mag_linked, thresh)
        for c, zxx in enumerate((z_l, z_r)):
            _, recon = signal.istft(zxx * shared_gain, fs=buf.sample_rate, nperseg=nperseg, noverlap=noverlap)
            if recon.shape[0] < buf.frames:
                recon = np.pad(recon, (0, buf.frames - recon.shape[0]))
            out[:, c] = recon[: buf.frames]
    else:
        for c in range(buf.channels):
            freqs, _, zxx = signal.stft(x64[:, c], fs=buf.sample_rate, nperseg=nperseg, noverlap=noverlap)
            mag = np.abs(zxx)
            nc = noise_src[:, min(c, noise_src.shape[1] - 1)] if noise_src is not None else np.empty(0)
            n_mean, n_std = _compute_noise_stats(nc, mag)
            thresh = n_mean + threshold_sigma * n_std
            gain = _mask_from_mag(freqs, mag, thresh)
            _, recon = signal.istft(zxx * gain, fs=buf.sample_rate, nperseg=nperseg, noverlap=noverlap)
            if recon.shape[0] < buf.frames:
                recon = np.pad(recon, (0, buf.frames - recon.shape[0]))
            out[:, c] = recon[: buf.frames]

    return AudioBuffer(samples=out.astype(np.float32), sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "noise_source_mode": noise_source_mode,
        "prop_decrease": float(prop_decrease),
        "threshold_sigma": float(threshold_sigma),
        "protect_above_hz": protect_above_hz,
        "stereo_linked": bool(stereo_linked and buf.channels == 2),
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
    low_hz = _require_finite_num("deess low_hz", low_hz)
    high_hz = _require_finite_num("deess high_hz", high_hz)
    threshold_db = _require_finite_num("deess threshold_db", threshold_db)
    ratio = _require_finite_num("deess ratio", ratio)
    max_reduction_db = _require_finite_num("deess max_reduction_db", max_reduction_db)
    attack_ms = _require_finite_num("deess attack_ms", attack_ms)
    release_ms = _require_finite_num("deess release_ms", release_ms)
    nyq = buf.sample_rate * 0.5
    if not (1000.0 <= low_hz < high_hz < nyq * 0.95):
        raise ValidationError(f"Invalid de-esser band [{low_hz}, {high_hz}] Hz for sample_rate={buf.sample_rate}")
    if ratio < 1.0 or ratio > 50.0 or max_reduction_db <= 0.0 or max_reduction_db > 36.0:
        raise ValidationError("ratio must be in [1.0, 50.0] and max_reduction_db in (0, 36]")
    if attack_ms < 0.1 or attack_ms > 500.0 or release_ms < 1.0 or release_ms > 2000.0:
        raise ValidationError("de-esser attack_ms must be in [0.1, 500] and release_ms in [1, 2000]")

    x64 = buf.samples.astype(np.float64)
    sos_bp = signal.butter(4, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    sib_band = signal.sosfiltfilt(sos_bp, x64, axis=0) if x64.shape[0] > 30 else signal.sosfilt(sos_bp, x64, axis=0)
    rest_band = x64 - sib_band

    # Stereo-linked detector envelope on sibilant band
    det = np.max(np.abs(sib_band), axis=1)
    env = _envelope_follower(det, buf.sample_rate, attack_ms, release_ms)

    env_db = 20.0 * np.log10(np.maximum(env, 1e-12))
    over_db = np.maximum(env_db - threshold_db, 0.0)
    reduction_db = np.minimum(over_db * (1.0 - 1.0 / ratio), max_reduction_db)
    gain_lin = np.power(10.0, -reduction_db / 20.0)[:, np.newaxis]

    out = rest_band + sib_band * gain_lin
    max_red = round(float(np.max(reduction_db)) if reduction_db.size else 0.0, 3)
    active_ratio = round(float(np.mean(reduction_db > 0.05)) if reduction_db.size else 0.0, 4)
    return AudioBuffer(samples=out.astype(np.float32), sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "band_hz": [float(low_hz), float(high_hz)],
        "threshold_db": float(threshold_db),
        "ratio": float(ratio),
        "max_reduction_db": float(max_reduction_db),
        "attack_ms": float(attack_ms),
        "release_ms": float(release_ms),
        "max_applied_reduction_db": max_red,
        "triggered": bool(max_red > 0.01),
        "active_reduction_ratio": active_ratio,
    }


def _interpolate_span_1d(x: np.ndarray, f0: int, f1: int) -> np.ndarray:
    """Reconstruct a short click/discontinuity span [f0, f1) cleanly using boundary context.

    Uses forward-backward AR prediction blended with a cosine crossfade when sufficient
    context exists, falling back to smooth cubic/linear boundary interpolation.
    """
    n = x.shape[0]
    gap = f1 - f0
    if gap <= 0:
        return np.empty(0, dtype=np.float64)
    if f0 <= 0 and f1 >= n:
        raise ValidationError("Cannot reconstruct click span covering entire audio with no boundary context")
    if f0 <= 0:
        return np.full(gap, float(x[f1]), dtype=np.float64)
    if f1 >= n:
        return np.full(gap, float(x[f0 - 1]), dtype=np.float64)

    # Very short spikes (<= 8 samples) or minimal context: cubic Hermite interpolation
    ctx_l = min(f0, max(gap * 4, 32), 256)
    ctx_r = min(n - f1, max(gap * 4, 32), 256)
    order = min(12, ctx_l // 3, ctx_r // 3)
    if gap <= 8 or order < 4:
        t = np.linspace(1.0 / (gap + 1), gap / (gap + 1), gap, dtype=np.float64)
        y0 = float(x[f0 - 1])
        y1 = float(x[f1])
        m0 = float(x[f0 - 1] - x[f0 - 2]) * (gap + 1) if f0 >= 2 else (y1 - y0)
        m1 = float(x[f1 + 1] - x[f1]) * (gap + 1) if f1 + 1 < n else (y1 - y0)
        # Clamp tangents relative to both boundary step and local waveform scale (avoids flattening symmetric crests)
        lim = max(abs(y1 - y0) * 2.5, max(abs(y0), abs(y1)) * 1.5, 1e-6)
        m0 = max(-lim, min(lim, m0))
        m1 = max(-lim, min(lim, m1))
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1
        h10 = t ** 3 - 2 * t ** 2 + t
        h01 = -2 * t ** 3 + 3 * t ** 2
        h11 = t ** 3 - t ** 2
        return h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1

    def _fit_ar(seg: np.ndarray, p: int) -> np.ndarray:
        # Regularized Yule-Walker / least-squares AR(p) predictor
        m = seg.shape[0] - p
        A = np.lib.stride_tricks.sliding_window_view(seg, p)[:m][:, ::-1]
        b = seg[p:]
        reg = 1e-6 * (float(np.mean(seg * seg)) + 1e-12) * np.eye(p, dtype=np.float64)
        try:
            coeffs = np.linalg.solve(A.T @ A + reg, A.T @ b)
        except np.linalg.LinAlgError:
            return np.zeros(p, dtype=np.float64)
        # Stabilize if unstable roots blow up
        if float(np.sum(np.abs(coeffs))) > 4.0:
            coeffs = coeffs * (4.0 / float(np.sum(np.abs(coeffs))))
        return coeffs

    left_seg = x[f0 - ctx_l : f0]
    right_seg = x[f1 : f1 + ctx_r]
    a_fwd = _fit_ar(left_seg, order)
    a_bwd = _fit_ar(right_seg[::-1], order)

    fwd_buf = np.concatenate([left_seg[-order:], np.zeros(gap, dtype=np.float64)])
    for k in range(gap):
        fwd_buf[order + k] = float(np.dot(a_fwd, fwd_buf[k : order + k][::-1]))
    y_fwd = fwd_buf[order:]

    bwd_buf = np.concatenate([right_seg[:order][::-1], np.zeros(gap, dtype=np.float64)])
    for k in range(gap):
        bwd_buf[order + k] = float(np.dot(a_bwd, bwd_buf[k : order + k][::-1]))
    y_bwd = bwd_buf[order:][::-1]

    # Guard against numerical runaway by clamping to surrounding local peak envelope
    env_lim = max(float(np.max(np.abs(left_seg[-min(ctx_l, 32):]))), float(np.max(np.abs(right_seg[:min(ctx_r, 32)]))), 1e-6) * 2.0
    if not (np.all(np.isfinite(y_fwd)) and np.all(np.isfinite(y_bwd))) or np.max(np.abs(y_fwd)) > env_lim or np.max(np.abs(y_bwd)) > env_lim:
        t = np.linspace(1.0 / (gap + 1), gap / (gap + 1), gap, dtype=np.float64)
        return (1.0 - t) * float(x[f0 - 1]) + t * float(x[f1])

    w = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, gap, dtype=np.float64)))
    return (1.0 - w) * y_fwd + w * y_bwd


def _has_sufficient_repair_context(f0: int, f1: int, n_frames: int) -> tuple[bool, str | None]:
    """Verify that [f0, f1) leaves enough unedited boundary context for reliable waveform reconstruction."""
    gap = f1 - f0
    if f0 <= 0 and f1 >= n_frames:
        return False, "no_boundary_context"
    if gap > max(n_frames // 2, 1):
        return False, "span_exceeds_half_audio_duration"
    one_sided = (f0 <= 0) or (f1 >= n_frames)
    if one_sided:
        max_edge_gap = min(16, max(n_frames // 8, 1))
        if gap > max_edge_gap:
            return False, "insufficient_one_sided_edge_context"
    return True, None


def repair_clicks(
    buf: AudioBuffer,
    *,
    regions: list[Any] | None = None,
    threshold_sigma: float = 6.0,
    max_click_ms: float = 15.0,
    min_level_db: float = -50.0,
    pad_ms: float = 0.5,
    return_diff: bool = False,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Repair isolated clicks, pops, or waveform discontinuities per channel while keeping untouched samples bit-exact."""
    from .analysis import detect_clicks

    pad_ms = _require_finite_num("pad_ms", pad_ms)
    if pad_ms < 0.0 or pad_ms > 10.0:
        raise ValidationError(f"pad_ms must be in [0.0, 10.0], got {pad_ms}")
    all_chs = tuple(range(buf.channels))
    spans_by_ch: dict[int, list[tuple[int, int]]] = {c: [] for c in range(buf.channels)}

    if regions is not None:
        for idx, entry in enumerate(regions):
            chs_for_entry: tuple[int, ...] = all_chs
            if isinstance(entry, dict):
                parsed = parse_click_regions([entry], buf.sample_rate, total_frames=buf.frames, total_channels=buf.channels)
                a, b, opt_chs = parsed[0]
                if opt_chs is not None:
                    chs_for_entry = opt_chs
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                a = require_strict_int(f"regions[{idx}][0]", entry[0])
                b = require_strict_int(f"regions[{idx}][1]", entry[1])
            elif isinstance(entry, (list, tuple)) and len(entry) == 3:
                a = require_strict_int(f"regions[{idx}][0]", entry[0])
                b = require_strict_int(f"regions[{idx}][1]", entry[1])
                if entry[2] is not None:
                    if not isinstance(entry[2], (list, tuple)) or not entry[2]:
                        raise ValidationError(f"regions[{idx}] channels must be a non-empty sequence or None")
                    chs_list = [require_strict_int(f"regions[{idx}][2][{ci}]", cv) for ci, cv in enumerate(entry[2])]
                    if any(c < 0 or c >= buf.channels for c in chs_list):
                        raise ValidationError(f"regions[{idx}] channel index out of range for {buf.channels}ch audio")
                    chs_for_entry = tuple(sorted(set(chs_list)))
            else:
                raise ValidationError(f"Invalid declick region entry at index {idx}: {entry!r}")
            if a < 0 or b > buf.frames or a >= b:
                raise ValidationError(f"Invalid declick frame span [{a}, {b}) for {buf.frames} frames")
            for c in chs_for_entry:
                spans_by_ch[c].append((a, b))
        mode = "explicit_regions"
    else:
        detected_events = detect_clicks(
            buf,
            threshold_sigma=threshold_sigma,
            max_click_ms=max_click_ms,
            min_level_db=min_level_db,
        )
        for ev in detected_events:
            ev_chs = tuple(int(c) for c in (ev.get("channels") or all_chs) if 0 <= int(c) < buf.channels) or all_chs
            for c in ev_chs:
                spans_by_ch[c].append((int(ev["start_frame"]), int(ev["end_frame"])))
        mode = "auto_detect"

    pad_f = int(round(pad_ms * buf.sample_rate / 1000.0))
    out = buf.samples.copy()
    x64 = buf.samples.astype(np.float64)
    repaired_records: list[dict[str, Any]] = []
    skipped_records: list[dict[str, Any]] = []
    per_ch_edit_regions: list[dict[str, Any]] = []
    warnings: list[str] = []

    # Expand and merge strictly per channel so one channel's repair never contaminates a clean channel
    def _merge_channel_spans(raw_ch_spans: list[tuple[int, int]], cur_pad: int) -> list[tuple[int, int]]:
        merged_local: list[tuple[int, int]] = []
        for f0, f1 in sorted(raw_ch_spans):
            p0 = max(0, f0 - cur_pad)
            p1 = min(buf.frames, f1 + cur_pad)
            ok_padded, _ = _has_sufficient_repair_context(p0, p1, buf.frames)
            if not ok_padded:
                ok_raw, _ = _has_sufficient_repair_context(f0, f1, buf.frames)
                if ok_raw:
                    p0, p1 = f0, f1
            if merged_local and p0 <= merged_local[-1][1]:
                merged_local[-1] = (merged_local[-1][0], max(merged_local[-1][1], p1))
            else:
                merged_local.append((p0, p1))
        return merged_local

    max_cum_frames = max(buf.frames // 2, 1)
    for c in range(buf.channels):
        ch_spans = spans_by_ch[c]
        if not ch_spans:
            continue
        merged_c = _merge_channel_spans(ch_spans, pad_f)
        # Check cumulative coverage across all spans on this channel; shrink padding before refusing/skipping
        if sum(f1 - f0 for f0, f1 in merged_c) > max_cum_frames and pad_f > 0:
            merged_unpadded = _merge_channel_spans(ch_spans, 0)
            if sum(f1 - f0 for f0, f1 in merged_unpadded) <= max_cum_frames:
                merged_c = merged_unpadded
                warnings.append(
                    f"Reduced declick padding to 0 frames on channel {c} to prevent cumulative coverage from exceeding 50% of audio."
                )
        total_cov = sum(f1 - f0 for f0, f1 in merged_c)
        if total_cov > max_cum_frames:
            if mode == "explicit_regions":
                raise ValidationError(
                    f"Declick regions on channel {c} cumulatively cover {total_cov}/{buf.frames} frames (>50% of audio)"
                )
            for f0, f1 in merged_c:
                skipped_records.append({
                    "start_frame": f0,
                    "end_frame": f1,
                    "channels": [c],
                    "reason": "cumulative_coverage_exceeds_half_audio",
                })
            warnings.append(
                f"Skipped auto-detected click spans on channel {c} because cumulative coverage ({total_cov}/{buf.frames} frames) exceeds 50% of audio."
            )
            continue

        for f0, f1 in merged_c:
            ok_ctx, reason = _has_sufficient_repair_context(f0, f1, buf.frames)
            if not ok_ctx:
                if mode == "explicit_regions":
                    raise ValidationError(
                        f"Declick region [{f0}, {f1}) on channel {c} cannot be reliably reconstructed ({reason})"
                    )
                skipped_records.append({
                    "start_frame": f0,
                    "end_frame": f1,
                    "channels": [c],
                    "reason": reason,
                })
                warnings.append(
                    f"Skipped auto-detected click span [{f0}, {f1}) on channel {c} ({reason})."
                )
                continue
            recon = _interpolate_span_1d(x64[:, c], f0, f1)
            out[f0:f1, c] = recon.astype(np.float32)
            diff_seg = out[f0:f1, c].astype(np.float64) - x64[f0:f1, c]
            max_diff_db = linear_to_db(float(np.max(np.abs(diff_seg)))) if diff_seg.size else None
            per_ch_edit_regions.append({"start_frame": f0, "end_frame": f1, "channels": [c]})
            repaired_records.append({
                "start_frame": f0,
                "end_frame": f1,
                "channels": [c],
                "start_s": round(f0 / buf.sample_rate, 6),
                "end_s": round(f1 / buf.sample_rate, 6),
                "duration_ms": round((f1 - f0) * 1000.0 / buf.sample_rate, 3),
                "max_removed_peak_dbfs": round(max_diff_db, 2) if max_diff_db is not None else None,
            })

    # Group strictly identical [start_frame, end_frame) spans across channels into one summary record
    grouped_repaired: dict[tuple[int, int], dict[str, Any]] = {}
    for rec in sorted(repaired_records, key=lambda r: (r["start_frame"], r["end_frame"], r["channels"][0])):
        key = (int(rec["start_frame"]), int(rec["end_frame"]))
        if key not in grouped_repaired:
            grouped_repaired[key] = dict(rec)
        else:
            prev = grouped_repaired[key]
            prev["channels"] = sorted(set(prev["channels"]) | set(rec["channels"]))
            if rec["max_removed_peak_dbfs"] is not None:
                prev["max_removed_peak_dbfs"] = (
                    rec["max_removed_peak_dbfs"]
                    if prev["max_removed_peak_dbfs"] is None
                    else max(prev["max_removed_peak_dbfs"], rec["max_removed_peak_dbfs"])
                )
    repaired_records = [grouped_repaired[k] for k in sorted(grouped_repaired.keys())]
    per_ch_edit_regions.sort(key=lambda r: (r["start_frame"], r["end_frame"], r["channels"][0]))

    # Compute union frame spans for backward-compatible summary reporting
    union_spans: list[list[int]] = []
    for r in per_ch_edit_regions:
        a, b = int(r["start_frame"]), int(r["end_frame"])
        if union_spans and a <= union_spans[-1][1]:
            union_spans[-1][1] = max(union_spans[-1][1], b)
        else:
            union_spans.append([a, b])

    meta: dict[str, Any] = {
        "mode": mode,
        "repaired_count": len(repaired_records),
        "repaired_regions": repaired_records,
        "skipped_count": len(skipped_records),
        "skipped_regions": skipped_records,
        "edit_regions_frames": union_spans,
        "edit_regions_per_channel": per_ch_edit_regions,
        "is_local_edit": len(per_ch_edit_regions) > 0,
        "warnings": warnings,
    }
    if return_diff:
        diff_samples = (buf.samples.astype(np.float64) - out.astype(np.float64)).astype(np.float32)
        meta["_diff_buffer"] = AudioBuffer(samples=diff_samples, sample_rate=buf.sample_rate, metadata=dict(buf.metadata))
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), meta
