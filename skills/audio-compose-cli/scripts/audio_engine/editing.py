"""Sample-accurate editing primitives: trim, split, fade, pad, gain, and equal-power concat."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .analysis import detect_active_segments
from .model import AudioBuffer, ValidationError, db_to_linear, sec_to_frames


def _fade_curve(length: int, curve: str, *, fade_in: bool) -> np.ndarray:
    if length <= 0:
        return np.ones(0, dtype=np.float64)
    if length == 1:
        return np.zeros(1, dtype=np.float64)
    t = np.linspace(0.0, 1.0, length, dtype=np.float64)
    if not fade_in:
        t = 1.0 - t
    if curve == "linear":
        return t
    if curve == "equal_power":
        return np.sin(t * (math.pi * 0.5))
    if curve == "cosine":
        return 0.5 * (1.0 - np.cos(t * math.pi))
    raise ValidationError(f"Unknown fade curve: {curve!r}; expected linear, equal_power, or cosine")


def trim_audio(
    buf: AudioBuffer,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> tuple[AudioBuffer, dict[str, Any]]:
    f0 = sec_to_frames(start_s, buf.sample_rate)
    f1 = buf.frames if end_s is None else sec_to_frames(end_s, buf.sample_rate)
    if f0 < 0 or f1 > buf.frames or f0 >= f1:
        raise ValidationError(
            f"Invalid trim range [{start_s}s, {end_s}s) -> frames [{f0}, {f1}) for {buf.frames} total frames"
        )
    out = AudioBuffer(samples=buf.samples[f0:f1].copy(), sample_rate=buf.sample_rate, metadata=dict(buf.metadata))
    return out, {"start_frame": f0, "end_frame": f1, "start_s": f0 / buf.sample_rate, "end_s": f1 / buf.sample_rate}


def trim_silence(
    buf: AudioBuffer,
    *,
    threshold_db: float = -50.0,
    keep_pad_s: float = 0.05,
    mode: str = "both",
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Trim leading and/or trailing silence below threshold_db."""
    if mode not in {"both", "start", "end"}:
        raise ValidationError(f"trim_silence mode must be both/start/end, got {mode!r}")
    segs = detect_active_segments(
        buf,
        threshold_db=threshold_db,
        min_silence_s=0.05,
        keep_pad_s=keep_pad_s,
        min_segment_s=0.01,
    )
    if not segs:
        return buf.copy(), {"trimmed": False, "reason": "no_active_signal_above_threshold"}
    f0 = segs[0]["start_frame"] if mode in {"both", "start"} else 0
    f1 = segs[-1]["end_frame"] if mode in {"both", "end"} else buf.frames
    out = AudioBuffer(samples=buf.samples[f0:f1].copy(), sample_rate=buf.sample_rate, metadata=dict(buf.metadata))
    return out, {
        "trimmed": True,
        "start_frame": f0,
        "end_frame": f1,
        "start_s": round(f0 / buf.sample_rate, 6),
        "end_s": round(f1 / buf.sample_rate, 6),
    }


def split_by_times(
    buf: AudioBuffer,
    cut_times_s: list[float],
) -> list[tuple[AudioBuffer, dict[str, Any]]]:
    """Split audio at sorted timestamps in seconds."""
    cuts = sorted(set(sec_to_frames(t, buf.sample_rate) for t in cut_times_s))
    for c in cuts:
        if c <= 0 or c >= buf.frames:
            raise ValidationError(f"Split timestamp frame {c} must be strictly inside (0, {buf.frames})")
    bounds = [0] + cuts + [buf.frames]
    results: list[tuple[AudioBuffer, dict[str, Any]]] = []
    for i in range(len(bounds) - 1):
        f0, f1 = bounds[i], bounds[i + 1]
        seg = AudioBuffer(samples=buf.samples[f0:f1].copy(), sample_rate=buf.sample_rate, metadata=dict(buf.metadata))
        results.append((seg, {
            "index": i,
            "start_frame": f0,
            "end_frame": f1,
            "start_s": round(f0 / buf.sample_rate, 6),
            "end_s": round(f1 / buf.sample_rate, 6),
            "duration_s": round((f1 - f0) / buf.sample_rate, 6),
        }))
    return results


def split_by_silence(
    buf: AudioBuffer,
    *,
    threshold_db: float = -50.0,
    min_silence_s: float = 0.30,
    keep_pad_s: float = 0.05,
    min_segment_s: float = 0.15,
) -> list[tuple[AudioBuffer, dict[str, Any]]]:
    """Split audio into active segments separated by silence."""
    segs = detect_active_segments(
        buf,
        threshold_db=threshold_db,
        min_silence_s=min_silence_s,
        keep_pad_s=keep_pad_s,
        min_segment_s=min_segment_s,
    )
    results: list[tuple[AudioBuffer, dict[str, Any]]] = []
    for info in segs:
        f0, f1 = info["start_frame"], info["end_frame"]
        seg = AudioBuffer(samples=buf.samples[f0:f1].copy(), sample_rate=buf.sample_rate, metadata=dict(buf.metadata))
        results.append((seg, info))
    return results


def apply_fade(
    buf: AudioBuffer,
    *,
    fade_in_s: float = 0.0,
    fade_out_s: float = 0.0,
    curve: str = "equal_power",
) -> tuple[AudioBuffer, dict[str, Any]]:
    in_f = sec_to_frames(fade_in_s, buf.sample_rate)
    out_f = sec_to_frames(fade_out_s, buf.sample_rate)
    if in_f < 0 or out_f < 0:
        raise ValidationError("Fade durations must be non-negative")
    if in_f + out_f > buf.frames:
        raise ValidationError(
            f"Combined fade frames ({in_f} + {out_f}) exceed audio length ({buf.frames})"
        )
    out = buf.samples.copy()
    if in_f > 0:
        env_in = _fade_curve(in_f, curve, fade_in=True)[:, np.newaxis]
        out[:in_f] = (out[:in_f].astype(np.float64) * env_in).astype(np.float32)
    if out_f > 0:
        env_out = _fade_curve(out_f, curve, fade_in=False)[:, np.newaxis]
        out[-out_f:] = (out[-out_f:].astype(np.float64) * env_out).astype(np.float32)
    regions: list[list[int]] = []
    if in_f > 0:
        regions.append([0, in_f])
    if out_f > 0:
        regions.append([buf.frames - out_f, buf.frames])
    is_local = (in_f + out_f) < buf.frames
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "fade_in_frames": in_f,
        "fade_out_frames": out_f,
        "curve": curve,
        "edit_regions_frames": regions,
        "is_local_edit": is_local,
    }


def pad_audio(
    buf: AudioBuffer,
    *,
    before_s: float = 0.0,
    after_s: float = 0.0,
) -> tuple[AudioBuffer, dict[str, Any]]:
    bf = sec_to_frames(before_s, buf.sample_rate)
    af = sec_to_frames(after_s, buf.sample_rate)
    if bf < 0 or af < 0:
        raise ValidationError("Pad durations must be non-negative")
    parts: list[np.ndarray] = []
    if bf > 0:
        parts.append(np.zeros((bf, buf.channels), dtype=np.float32))
    parts.append(buf.samples)
    if af > 0:
        parts.append(np.zeros((af, buf.channels), dtype=np.float32))
    out = np.concatenate(parts, axis=0) if len(parts) > 1 else buf.samples.copy()
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "before_frames": bf,
        "after_frames": af,
    }


def apply_gain(
    buf: AudioBuffer,
    gain_db: float,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    fade_ms: float = 0.0,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Apply linear gain globally or strictly inside [start_s, end_s) with optional smooth boundary ramp."""
    if isinstance(gain_db, bool) or not math.isfinite(float(gain_db)):
        raise ValidationError(f"gain_db must be finite, got {gain_db!r}")
    if isinstance(fade_ms, bool) or not math.isfinite(float(fade_ms)) or float(fade_ms) < 0.0:
        raise ValidationError(f"fade_ms must be finite and >= 0, got {fade_ms}")
    gain_db = float(gain_db)
    fade_ms = float(fade_ms)
    lin = db_to_linear(gain_db)
    out = buf.samples.copy()
    f0 = 0 if start_s is None else sec_to_frames(start_s, buf.sample_rate)
    f1 = buf.frames if end_s is None else sec_to_frames(end_s, buf.sample_rate)
    if f0 < 0 or f1 > buf.frames or f0 >= f1:
        raise ValidationError(f"Invalid gain region [{start_s}, {end_s}) -> frames [{f0}, {f1})")
    is_local = (f0 > 0) or (f1 < buf.frames)
    has_in = f0 > 0
    has_out = f1 < buf.frames
    span_len = f1 - f0
    fade_frames = int(round(fade_ms * buf.sample_rate / 1000.0)) if is_local and fade_ms > 0.0 else 0
    if fade_frames > 0:
        max_fade = (span_len // 2) if (has_in and has_out) else span_len
        fade_frames = min(fade_frames, max_fade)
    if abs(gain_db) > 0.0:
        if fade_frames > 0:
            db_env = np.full(span_len, gain_db, dtype=np.float64)
            if fade_frames == 1:
                ramp_in = np.array([0.5], dtype=np.float64)
            else:
                ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_frames, dtype=np.float64)))
            if has_in:
                db_env[:fade_frames] = gain_db * ramp_in
            if has_out:
                db_env[-fade_frames:] = gain_db * ramp_in[::-1]
            lin_env = np.power(10.0, db_env / 20.0)[:, np.newaxis]
            out[f0:f1] = (out[f0:f1].astype(np.float64) * lin_env).astype(np.float32)
        else:
            out[f0:f1] = (out[f0:f1].astype(np.float64) * lin).astype(np.float32)
    return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "gain_db": float(gain_db),
        "linear_gain": round(lin, 6),
        "fade_ms": float(fade_ms),
        "fade_frames": int(fade_frames),
        "edit_region_frames": [f0, f1],
        "is_local_edit": is_local,
    }


def concat_audio(
    buffers: list[AudioBuffer],
    *,
    crossfade_s: float = 0.0,
    gap_s: float = 0.0,
    curve: str = "equal_power",
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Concatenate buffers with either equal-power crossfade or explicit silence gap."""
    if not buffers:
        raise ValidationError("concat requires at least one audio buffer")
    sr = buffers[0].sample_rate
    ch = buffers[0].channels
    for i, b in enumerate(buffers[1:], start=1):
        if b.sample_rate != sr:
            raise ValidationError(
                f"Sample rate mismatch at input #{i}: {b.sample_rate} Hz != {sr} Hz. "
                "Resample explicitly or enable allow_resample."
            )
        if b.channels != ch:
            raise ValidationError(f"Channel mismatch at input #{i}: {b.channels} != {ch}")

    xf_f = sec_to_frames(crossfade_s, sr)
    gap_f = sec_to_frames(gap_s, sr)
    if xf_f < 0 or gap_f < 0:
        raise ValidationError("crossfade_s and gap_s must be non-negative")
    if xf_f > 0 and gap_f > 0:
        raise ValidationError("Cannot set both crossfade_s > 0 and gap_s > 0 simultaneously")

    cur = buffers[0].samples.astype(np.float64)
    placements: list[dict[str, Any]] = [
        {"index": 0, "start_frame": 0, "end_frame": buffers[0].frames, "start_s": 0.0, "end_s": round(buffers[0].duration_s, 6)}
    ]

    for idx, nxt_buf in enumerate(buffers[1:], start=1):
        nxt = nxt_buf.samples.astype(np.float64)
        if gap_f > 0:
            start_frame = cur.shape[0] + gap_f
            cur = np.concatenate([cur, np.zeros((gap_f, ch), dtype=np.float64), nxt], axis=0)
        elif xf_f > 0:
            ov = min(xf_f, cur.shape[0], nxt.shape[0])
            if ov <= 0:
                start_frame = cur.shape[0]
                cur = np.concatenate([cur, nxt], axis=0)
            else:
                fade_out = _fade_curve(ov, curve, fade_in=False)[:, np.newaxis]
                fade_in = _fade_curve(ov, curve, fade_in=True)[:, np.newaxis]
                blended = cur[-ov:] * fade_out + nxt[:ov] * fade_in
                start_frame = cur.shape[0] - ov
                cur = np.concatenate([cur[:-ov], blended, nxt[ov:]], axis=0)
        else:
            start_frame = cur.shape[0]
            cur = np.concatenate([cur, nxt], axis=0)
        placements.append({
            "index": idx,
            "start_frame": start_frame,
            "end_frame": start_frame + nxt_buf.frames,
            "start_s": round(start_frame / sr, 6),
            "end_s": round((start_frame + nxt_buf.frames) / sr, 6),
        })

    return AudioBuffer(samples=cur.astype(np.float32), sample_rate=sr), {
        "input_count": len(buffers),
        "crossfade_frames": xf_f,
        "gap_frames": gap_f,
        "curve": curve,
        "placements": placements,
    }
