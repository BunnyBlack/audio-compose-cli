"""Stereo & binaural spatial controls: swap, balance, pan, mid-side width, ILD, and sub-sample ITD."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .ffmpeg import sofalizer_convolve
from .model import AudioBuffer, ValidationError, db_to_linear, require_finite_num, require_strict_bool


def _require_stereo(buf: AudioBuffer, op_name: str) -> None:
    if buf.channels != 2:
        raise ValidationError(f"Operation {op_name!r} requires 2-channel stereo audio (got {buf.channels} channels)")


def swap_channels(buf: AudioBuffer) -> tuple[AudioBuffer, dict[str, Any]]:
    _require_stereo(buf, "swap")
    swapped = buf.samples[:, [1, 0]].copy()
    return AudioBuffer(samples=swapped, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "operation": "swap",
        "mapping": ["R->L", "L->R"],
    }


def apply_balance(buf: AudioBuffer, *, left_db: float = 0.0, right_db: float = 0.0) -> tuple[AudioBuffer, dict[str, Any]]:
    """Apply explicit per-channel gain in dB without mixing channels together."""
    _require_stereo(buf, "balance")
    left_db = require_finite_num("left_db", left_db)
    right_db = require_finite_num("right_db", right_db)
    gl = db_to_linear(left_db)
    gr = db_to_linear(right_db)
    out = buf.samples.astype(np.float64)
    out[:, 0] *= gl
    out[:, 1] *= gr
    return AudioBuffer(samples=out.astype(np.float32), sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "left_db": float(left_db),
        "right_db": float(right_db),
    }


def apply_pan(buf: AudioBuffer, pan: float, *, law: str = "constant_power") -> tuple[AudioBuffer, dict[str, Any]]:
    """Pan mono or stereo buffer with pan in [-1.0 (full left), +1.0 (full right)]."""
    pan = require_finite_num("pan", pan)
    if not (-1.0 <= pan <= 1.0):
        raise ValidationError(f"pan must be within [-1.0, 1.0], got {pan}")
    t = (float(pan) + 1.0) * 0.5  # 0 = full left, 1 = full right
    if law == "constant_power":
        gl = math.cos(t * math.pi * 0.5)
        gr = math.sin(t * math.pi * 0.5)
    elif law == "linear":
        gl = 1.0 - t
        gr = t
    else:
        raise ValidationError(f"Unknown pan law: {law!r}; use constant_power or linear")

    x64 = buf.samples.astype(np.float64)
    if buf.channels == 1:
        eff_l, eff_r = gl, gr
        out = np.concatenate([x64 * eff_l, x64 * eff_r], axis=1)
    elif buf.channels == 2:
        norm = math.sqrt(2.0) if law == "constant_power" else 2.0
        eff_l, eff_r = gl * norm, gr * norm
        out = np.empty_like(x64)
        out[:, 0] = x64[:, 0] * eff_l
        out[:, 1] = x64[:, 1] * eff_r
    else:
        raise ValidationError(f"Unsupported channel count for pan: {buf.channels}")
    return AudioBuffer(samples=out.astype(np.float32), sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "pan": float(pan),
        "law": law,
        "left_gain": round(eff_l, 6),
        "right_gain": round(eff_r, 6),
    }


def apply_stereo_width(buf: AudioBuffer, width: float) -> tuple[AudioBuffer, dict[str, Any]]:
    """Mid-side stereo width control: 0.0 = mono, 1.0 = original, >1.0 = wider (max 2.0)."""
    _require_stereo(buf, "width")
    width = require_finite_num("width", width)
    if width < 0.0 or width > 2.5:
        raise ValidationError(f"width must be in [0.0, 2.5], got {width}")
    x64 = buf.samples.astype(np.float64)
    mid = 0.5 * (x64[:, 0] + x64[:, 1])
    side = 0.5 * (x64[:, 0] - x64[:, 1]) * float(width)
    out = np.stack([mid + side, mid - side], axis=1)
    return AudioBuffer(samples=out.astype(np.float32), sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "width": float(width),
    }


def apply_ild(
    buf: AudioBuffer,
    ild_db: float,
    *,
    mode: str = "delta",
    preserve_energy: bool = True,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Adjust Interaural Level Difference (positive = left louder than right).

    mode='delta': shift current ILD by ild_db.
    mode='target': set overall RMS ILD to exact ild_db.
    """
    _require_stereo(buf, "ild")
    ild_db = require_finite_num("ild_db", ild_db)
    if abs(ild_db) > 300.0:
        raise ValidationError(f"ild_db out of representable dB range [-300, 300]: {ild_db}")
    preserve_energy = require_strict_bool("preserve_energy", preserve_energy)
    x64 = buf.samples.astype(np.float64)
    el = float(np.mean(x64[:, 0] ** 2)) if x64.shape[0] else 0.0
    er = float(np.mean(x64[:, 1] ** 2)) if x64.shape[0] else 0.0
    if mode == "delta":
        delta_db = float(ild_db)
    elif mode == "target":
        if el <= 1e-24 or er <= 1e-24:
            raise ValidationError("Cannot compute target ILD when either channel is silent")
        current_ild = 10.0 * math.log10(el / er)
        delta_db = float(ild_db) - current_ild
    else:
        raise ValidationError(f"Unknown ILD mode: {mode!r}; expected delta or target")

    ratio = db_to_linear(delta_db)
    if preserve_energy and (el + er) > 1e-24:
        # Solve gl^2 * el + gr^2 * er = el + er with gl / gr = ratio -> exact total stereo energy invariance
        gr = math.sqrt((el + er) / (ratio * ratio * el + er))
        gl = gr * ratio
    elif preserve_energy:
        gr = math.sqrt(2.0 / (ratio * ratio + 1.0))
        gl = gr * ratio
    else:
        gl = math.sqrt(ratio)
        gr = 1.0 / math.sqrt(ratio)

    out = np.empty_like(x64)
    out[:, 0] = x64[:, 0] * gl
    out[:, 1] = x64[:, 1] * gr
    return AudioBuffer(samples=out.astype(np.float32), sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "mode": mode,
        "requested_ild_db": float(ild_db),
        "applied_delta_db": round(delta_db, 4),
        "left_gain": round(gl, 6),
        "right_gain": round(gr, 6),
        "preserve_energy": preserve_energy,
    }


def _fractional_delay_1d(x: np.ndarray, delay_samples: float) -> np.ndarray:
    """Apply positive fractional delay in samples using zero-padded FFT phase shift (exact & artifact-free)."""
    if delay_samples <= 0.0 or x.size == 0:
        return x.copy()
    int_d = int(math.floor(delay_samples))
    frac = delay_samples - int_d
    n = x.size
    if frac < 1e-9:
        out = np.zeros(n, dtype=np.float64)
        if int_d < n:
            out[int_d:] = x[: n - int_d]
        return out
    n_fft = 1 << int(math.ceil(math.log2(n + int_d + 64)))
    spec = np.fft.rfft(x, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft)
    phase = np.exp(-2j * math.pi * freqs * delay_samples)
    shifted = np.fft.irfft(spec * phase, n=n_fft)[:n]
    return shifted


def apply_itd(buf: AudioBuffer, itd_ms: float) -> tuple[AudioBuffer, dict[str, Any]]:
    """Apply Interaural Time Difference: itd_ms = t_right - t_left.

    Positive itd_ms delays the RIGHT channel (perceived source on LEFT).
    Negative itd_ms delays the LEFT channel (perceived source on RIGHT).
    """
    _require_stereo(buf, "itd")
    itd_ms = require_finite_num("itd_ms", itd_ms)
    if abs(itd_ms) > 20.0:
        raise ValidationError(f"itd_ms must be within [-20.0, 20.0] ms, got {itd_ms}")
    delay_samples = abs(float(itd_ms)) * buf.sample_rate / 1000.0
    out = buf.samples.astype(np.float64).copy()
    if itd_ms > 0.0:
        out[:, 1] = _fractional_delay_1d(out[:, 1], delay_samples)
        delayed_ch = "right"
    elif itd_ms < 0.0:
        out[:, 0] = _fractional_delay_1d(out[:, 0], delay_samples)
        delayed_ch = "left"
    else:
        delayed_ch = "none"
    return AudioBuffer(samples=out.astype(np.float32), sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
        "itd_ms": float(itd_ms),
        "delay_samples": round(delay_samples, 4),
        "delayed_channel": delayed_ch,
        "convention": "positive_right_delayed_source_left",
    }


def apply_binaural_sofa(
    buf: AudioBuffer,
    *,
    sofa_path: Path | str,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    radius_m: float | None = None,
    gain_db: float = 0.0,
    interpolate: bool = True,
    normalize: bool = True,
    conv_type: str = "freq",
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Spatialize mono or stereo audio into stereo binaural output using a SOFA HRTF dataset."""
    return sofalizer_convolve(
        buf,
        sofa_path=sofa_path,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        radius_m=radius_m,
        gain_db=gain_db,
        interpolate=interpolate,
        normalize=normalize,
        conv_type=conv_type,
    )
