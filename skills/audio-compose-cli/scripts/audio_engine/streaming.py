"""Bounded-memory streaming inspection and frame-level feature analysis for long audio files."""

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

from .ffmpeg import find_ffmpeg, find_ffprobe
from .io import NATIVE_READ_EXTS, probe_audio_header
from .model import ValidationError, linear_to_db, sanitize_json, validate_distinct_paths


def _safe_db(value: float, floor_db: float = -120.0) -> float:
    res = linear_to_db(float(value), floor_db=floor_db)
    return floor_db if res is None else float(res)


DEFAULT_STREAM_BANDS: list[tuple[str, float, float]] = [
    ("sub_0_40", 0.0, 40.0),
    ("sub_40_80", 40.0, 80.0),
    ("low_80_250", 80.0, 250.0),
    ("low_mid_250_1000", 250.0, 1000.0),
    ("mid_1000_4000", 1000.0, 4000.0),
    ("band_4000_8000", 4000.0, 8000.0),
    ("band_8000_16000", 8000.0, 16000.0),
    ("band_16000_24000", 16000.0, 24000.0),
]


def _parse_bands(bands: list[dict[str, Any]] | None) -> list[tuple[str, float, float]]:
    if not bands:
        return list(DEFAULT_STREAM_BANDS)
    out: list[tuple[str, float, float]] = []
    for idx, b in enumerate(bands):
        if not isinstance(b, dict) or "name" not in b or "low_hz" not in b or "high_hz" not in b:
            raise ValidationError(f"bands[{idx}] must contain 'name', 'low_hz', and 'high_hz'")
        name = str(b["name"]).strip()
        lo = float(b["low_hz"])
        hi = float(b["high_hz"])
        if not name or not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi <= lo:
            raise ValidationError(f"Invalid band definition bands[{idx}]: {b}")
        out.append((name, lo, hi))
    return out


def _iter_ffmpeg_pipe_blocks(path: Path, block_frames: int):
    """Bounded-memory streaming decode via FFmpeg pipe for non-native formats."""
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    if not ffmpeg or not ffprobe:
        raise ValidationError(f"FFmpeg/ffprobe required to stream non-native format: {path}")

    p_cmd = [
        ffprobe,
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels",
        "-of", "json",
        str(path),
    ]
    pres = subprocess.run(p_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if pres.returncode != 0:
        raise ValidationError(f"ffprobe failed on {path}: {pres.stderr.strip()}")
    streams = (json.loads(pres.stdout).get("streams") or [])
    if not streams:
        raise ValidationError(f"No audio stream found in {path}")
    sr = int(streams[0]["sample_rate"])
    ch = int(streams[0]["channels"])

    hdr_frames: int | None = None
    hdr_estimated = True
    try:
        hdr = probe_audio_header(path)
        if int(hdr.get("frames", 0)) > 0:
            hdr_frames = int(hdr["frames"])
            hdr_estimated = bool(hdr.get("frames_estimated", False))
    except Exception:
        hdr_frames = None
        hdr_estimated = True

    d_cmd = [
        ffmpeg,
        "-nostdin",
        "-v", "error",
        "-i", str(path),
        "-map", "0:a:0",
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", str(ch),
        "-ar", str(sr),
        "pipe:1",
    ]
    frame_bytes = 4 * ch
    chunk_bytes = block_frames * frame_bytes
    proc = subprocess.Popen(d_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None

    err_chunks: list[bytes] = []
    err_cap = 65536

    def _drain_stderr() -> None:
        total_err = 0
        while True:
            chunk = proc.stderr.read(4096)
            if not chunk:
                break
            if total_err < err_cap:
                err_chunks.append(chunk[: err_cap - total_err])
                total_err += len(chunk)

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_err.start()

    leftover = b""
    seen_ffmpeg_frames = 0
    try:
        while True:
            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break
            buf = leftover + raw
            rem = len(buf) % frame_bytes
            if rem:
                leftover = buf[-rem:]
                buf = buf[:-rem]
            else:
                leftover = b""
            if buf:
                arr = np.frombuffer(buf, dtype="<f4").reshape((-1, ch)).copy()
                seen_ffmpeg_frames += len(arr)
                yield sr, ch, hdr_frames, "ffmpeg_pipe", arr
        rc = proc.wait()
        t_err.join(timeout=2)
        err = b"".join(err_chunks).decode("utf-8", "replace").strip()
        if rc != 0:
            raise ValidationError(f"FFmpeg streaming decode failed for {path}: {err}")
        if leftover:
            raise ValidationError(
                f"FFmpeg streaming decode returned truncated trailing sample bytes ({len(leftover)} B) for {path}"
            )
        if hdr_frames is not None and not hdr_estimated:
            # Enforce tight truncation check only when container header provides authoritative stream duration
            # (skip bitrate-estimated raw ADTS/MP3 guesses where ffprobe warns duration may be inaccurate).
            max_short = max(2304, int(round(0.05 * sr)))
            if hdr_frames > max_short and seen_ffmpeg_frames < (hdr_frames - max_short):
                raise ValidationError(
                    f"FFmpeg streaming decode truncated unexpectedly for {path}: decoded {seen_ffmpeg_frames} frames vs probed ~{hdr_frames} (tol={max_short})"
                )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        t_err.join(timeout=2)


def _iter_audio_blocks(path: Path, block_frames: int):
    """Yield (sample_rate, channels, expected_total_frames_or_None, decoder, block_f32).

    Fallback from native SoundFile to FFmpeg is ONLY permitted before any block has been
    yielded. Any mid-stream read error aborts immediately instead of double-counting frames.
    """
    if path.suffix.lower() in NATIVE_READ_EXTS:
        yielded_any = False
        try:
            with sf.SoundFile(str(path), "r") as f:
                sr = int(f.samplerate)
                ch = int(f.channels)
                total = int(f.frames)
                seen = 0
                while True:
                    blk = f.read(block_frames, dtype="float32", always_2d=True)
                    if len(blk) == 0:
                        break
                    yielded_any = True
                    seen += len(blk)
                    yield sr, ch, total, "soundfile_stream", blk
                if total > 0 and seen != total:
                    raise ValidationError(
                        f"Truncated native stream on {path}: header reported {total} frames, read {seen}"
                    )
            return
        except ValidationError:
            raise
        except Exception as exc:
            if yielded_any:
                raise ValidationError(f"Mid-stream read failure on {path}: {exc}") from exc

    yield from _iter_ffmpeg_pipe_blocks(path, block_frames)


class _StreamingTruePeak:
    """Two-sided overlap 4x oversampled true-peak tracker with zero boundary overshoot."""

    def __init__(self, pad: int = 64) -> None:
        self.pad = int(pad)
        self.max_tp = 0.0
        self._buf: np.ndarray | None = None
        self._is_start = True

    def _eval_slice(self, seg: np.ndarray, valid_start: int, valid_end: int) -> None:
        if valid_end <= valid_start or len(seg) == 0:
            return
        if len(seg) >= 8:
            up = signal.resample_poly(seg, up=4, down=1, axis=0)
            u0 = valid_start * 4
            u1 = valid_end * 4
            if u1 > u0:
                self.max_tp = max(self.max_tp, float(np.max(np.abs(up[u0:u1]))))
        else:
            self.max_tp = max(self.max_tp, float(np.max(np.abs(seg[valid_start:valid_end]))))

    def push(self, blk: np.ndarray) -> None:
        if len(blk) == 0:
            return
        cur = blk if self._buf is None else np.vstack([self._buf, blk])
        # Only evaluate up to len(cur) - pad so every evaluated sample has real future context
        if len(cur) > 2 * self.pad:
            valid_start = 0 if self._is_start else self.pad
            valid_end = len(cur) - self.pad
            self._eval_slice(cur, valid_start, valid_end)
            self._is_start = False
            # Keep [valid_end - pad : len(cur)] = 2*pad frames (pad past + pad pending future)
            self._buf = cur[valid_end - self.pad :].copy()
        else:
            self._buf = cur.copy()

    def finalize(self) -> float:
        if self._buf is not None and len(self._buf) > 0:
            valid_start = 0 if self._is_start else self.pad
            self._eval_slice(self._buf, valid_start, len(self._buf))
            self._buf = None
        return self.max_tp


class _StreamingWelchPSD:
    """Chunk-size invariant streaming Welch PSD accumulator (50% overlapping Hann windows)."""

    def __init__(self, sr: int, nperseg: int = 4096) -> None:
        self.sr = int(sr)
        self.nperseg = int(nperseg)
        self.hop = self.nperseg // 2
        self.win = np.hanning(self.nperseg).astype(np.float64)
        self.scale = 1.0 / (float(self.sr) * float(np.sum(self.win * self.win)))
        self.freqs = np.fft.rfftfreq(self.nperseg, d=1.0 / self.sr)
        self.psd_sum: np.ndarray | None = None
        self.win_count = 0
        self._carry: np.ndarray | None = None

    def push(self, blk: np.ndarray) -> None:
        if len(blk) == 0:
            return
        cur = blk if self._carry is None else np.vstack([self._carry, blk])
        pos = 0
        n_avail = len(cur)
        while pos + self.nperseg <= n_avail:
            seg = cur[pos : pos + self.nperseg]
            # Detrend constant mean per window to match scipy.signal.welch default detrend='constant'
            seg = seg - np.mean(seg, axis=0, keepdims=True)
            spec = np.fft.rfft(seg * self.win[:, None], axis=0)
            p = (spec.real * spec.real + spec.imag * spec.imag) * self.scale
            if self.nperseg % 2 == 0:
                p[1:-1, :] *= 2.0
            else:
                p[1:, :] *= 2.0
            p_mean = np.mean(p, axis=1)
            if self.psd_sum is None:
                self.psd_sum = p_mean
            else:
                self.psd_sum += p_mean
            self.win_count += 1
            pos += self.hop
        self._carry = cur[pos:].copy() if pos < n_avail else None

    def finalize(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        if self.win_count > 0 and self.psd_sum is not None:
            return self.freqs, self.psd_sum / float(self.win_count)
        # Short file (< nperseg frames): fall back to single Hann periodogram on all remaining samples
        if self._carry is not None and len(self._carry) >= 8:
            seg = self._carry - np.mean(self._carry, axis=0, keepdims=True)
            n = len(seg)
            w = np.hanning(n).astype(np.float64)
            scale = 1.0 / (float(self.sr) * max(float(np.sum(w * w)), 1e-24))
            spec = np.fft.rfft(seg * w[:, None], axis=0)
            p = (spec.real * spec.real + spec.imag * spec.imag) * scale
            if n % 2 == 0:
                p[1:-1, :] *= 2.0
            else:
                p[1:, :] *= 2.0
            return np.fft.rfftfreq(n, d=1.0 / self.sr), np.mean(p, axis=1)
        return None, None


class _ChanStereoCov:
    """Numerically stable streaming Pearson correlation via Chan's parallel centered-moment merge."""

    def __init__(self) -> None:
        self.n = 0
        self.mean_l = 0.0
        self.mean_r = 0.0
        self.m2_l = 0.0
        self.m2_r = 0.0
        self.c_lr = 0.0

    def push(self, l_arr: np.ndarray, r_arr: np.ndarray) -> None:
        nb = len(l_arr)
        if nb == 0:
            return
        ml_b = float(np.mean(l_arr))
        mr_b = float(np.mean(r_arr))
        dl_b = l_arr - ml_b
        dr_b = r_arr - mr_b
        m2l_b = float(np.sum(dl_b * dl_b))
        m2r_b = float(np.sum(dr_b * dr_b))
        clr_b = float(np.sum(dl_b * dr_b))
        if self.n == 0:
            self.n = nb
            self.mean_l = ml_b
            self.mean_r = mr_b
            self.m2_l = m2l_b
            self.m2_r = m2r_b
            self.c_lr = clr_b
            return
        na = self.n
        ntot = na + nb
        delta_l = ml_b - self.mean_l
        delta_r = mr_b - self.mean_r
        factor = (na * nb) / float(ntot)
        self.mean_l += delta_l * (nb / float(ntot))
        self.mean_r += delta_r * (nb / float(ntot))
        self.m2_l += m2l_b + delta_l * delta_l * factor
        self.m2_r += m2r_b + delta_r * delta_r * factor
        self.c_lr += clr_b + delta_l * delta_r * factor
        self.n = ntot

    def correlation(self) -> float:
        denom = math.sqrt(max(0.0, self.m2_l) * max(0.0, self.m2_r))
        if denom <= 1e-18:
            return 0.0
        return float(np.clip(self.c_lr / denom, -1.0, 1.0))


def inspect_audio_streaming(
    path: Path | str,
    *,
    block_s: float = 10.0,
    window_ms: float = 250.0,
    silence_db: float = -54.0,
    bands: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute bounded-memory, chunk-size invariant acoustic metrics across long audio files."""
    p = Path(path)
    if not p.exists():
        raise ValidationError(f"Input audio file not found: {p}")
    if not math.isfinite(block_s) or block_s <= 0.1:
        raise ValidationError(f"block_s must be finite and > 0.1, got {block_s}")
    if not math.isfinite(window_ms) or window_ms <= 0.0:
        raise ValidationError(f"window_ms must be finite and > 0, got {window_ms}")

    band_spec = _parse_bands(bands)
    info_sr: int | None = None
    info_ch: int | None = None
    decoder_used = "unknown"
    seen_frames = 0

    sum_sq_ch: np.ndarray | None = None
    sum_ch: np.ndarray | None = None
    peak_ch: np.ndarray | None = None
    nonfinite = 0
    clipped = 0
    over_full_scale = 0
    full_scale = 0

    tp_tracker = _StreamingTruePeak(pad=64)
    welch_tracker: _StreamingWelchPSD | None = None
    cov_tracker = _ChanStereoCov()
    sum_sq_mono = 0.0

    # Windowed silence & stereo ILD accumulators (exact chunk-size invariance via carry buffer)
    win_frames = 0
    win_carry: np.ndarray | None = None
    sil_lin = 10.0 ** (silence_db / 20.0)
    silent_frames = 0
    active_win_count = 0
    left_dom = 0
    right_dom = 0
    ild_min: float | None = None
    ild_max: float | None = None
    # Bounded-memory ILD histogram (0.1 dB bins across [-120, +120]) for exact-to-0.1dB median on arbitrary length
    ild_hist = np.zeros(2401, dtype=np.int64)

    def _record_ild(val: float) -> None:
        nonlocal ild_min, ild_max, active_win_count, left_dom, right_dom
        active_win_count += 1
        if ild_min is None or val < ild_min:
            ild_min = val
        if ild_max is None or val > ild_max:
            ild_max = val
        if val >= 3.0:
            left_dom += 1
        elif val <= -3.0:
            right_dom += 1
        bidx = int(np.clip(round((val + 120.0) * 10.0), 0, 2400))
        ild_hist[bidx] += 1

    block_frames = int(round(block_s * 48000))
    if p.suffix.lower() in NATIVE_READ_EXTS:
        try:
            hd = sf.info(str(p))
            block_frames = max(4096, int(round(block_s * hd.samplerate)))
        except Exception:
            pass

    for sr, ch, _, dec_name, blk in _iter_audio_blocks(p, block_frames):
        if info_sr is None:
            info_sr = sr
            info_ch = ch
            decoder_used = dec_name
            sum_sq_ch = np.zeros(ch, dtype=np.float64)
            sum_ch = np.zeros(ch, dtype=np.float64)
            peak_ch = np.zeros(ch, dtype=np.float64)
            win_frames = max(16, int(round(window_ms * 1e-3 * sr)))
            welch_tracker = _StreamingWelchPSD(sr, nperseg=4096)

        x64 = blk.astype(np.float64, copy=False)
        finite_mask = np.isfinite(x64)
        nonfinite += int(np.size(x64) - np.count_nonzero(finite_mask))
        clean = np.where(finite_mask, x64, 0.0)
        abs_x = np.abs(clean)

        sum_sq_ch += np.sum(clean * clean, axis=0)
        sum_ch += np.sum(clean, axis=0)
        peak_ch = np.maximum(peak_ch, np.max(abs_x, axis=0))
        over_full_scale += int(np.count_nonzero(abs_x > 1.0))
        full_scale += int(np.count_nonzero(abs_x >= 1.0 - 1e-6))
        clipped += int(np.count_nonzero(abs_x >= 1.0 - 1e-7))
        if ch == 2:
            cov_tracker.push(clean[:, 0], clean[:, 1])
            mono_blk = 0.5 * (clean[:, 0] + clean[:, 1])
            sum_sq_mono += float(np.sum(mono_blk * mono_blk))

        tp_tracker.push(clean)
        assert welch_tracker is not None
        welch_tracker.push(clean)

        wbuf = clean if win_carry is None else np.vstack([win_carry, clean])
        n_win = len(wbuf) // win_frames
        if n_win > 0:
            usable = wbuf[: n_win * win_frames].reshape(n_win, win_frames, ch)
            rms_w_ch = np.sqrt(np.mean(usable * usable, axis=1))
            rms_w_all = np.sqrt(np.mean(usable * usable, axis=(1, 2)))
            silent_frames += int(np.count_nonzero(rms_w_all < sil_lin)) * win_frames
            if ch == 2:
                # Match batch analyze_stereo active criterion: either channel >= threshold
                active_mask = (rms_w_ch[:, 0] >= sil_lin) | (rms_w_ch[:, 1] >= sil_lin)
                if np.any(active_mask):
                    for a, b in zip(rms_w_ch[active_mask, 0], rms_w_ch[active_mask, 1]):
                        _record_ild(_safe_db(float(a)) - _safe_db(float(b)))
        rem = len(wbuf) % win_frames
        win_carry = wbuf[-rem:].copy() if rem > 0 else None
        seen_frames += len(blk)

    if info_sr is None or info_ch is None or seen_frames == 0 or welch_tracker is None:
        raise ValidationError(f"Audio file contains zero readable frames: {p}")

    # Flush trailing partial window weighted by its exact frame count (continuous, no cliff jump)
    if win_carry is not None and len(win_carry) > 0:
        rms_tail_all = math.sqrt(float(np.mean(win_carry * win_carry)))
        if rms_tail_all < sil_lin:
            silent_frames += len(win_carry)
        if info_ch == 2:
            rl_t = math.sqrt(float(np.mean(win_carry[:, 0] ** 2)))
            rr_t = math.sqrt(float(np.mean(win_carry[:, 1] ** 2)))
            if rl_t >= sil_lin or rr_t >= sil_lin:
                _record_ild(_safe_db(rl_t) - _safe_db(rr_t))

    tp_max = tp_tracker.finalize()
    psd_freqs, psd_avg = welch_tracker.finalize()

    rms_ch = np.sqrt(sum_sq_ch / seen_frames)
    rms_all = math.sqrt(float(np.sum(sum_sq_ch)) / (seen_frames * info_ch))
    peak_all = float(np.max(peak_ch))
    rms_db = linear_to_db(rms_all)
    peak_db = linear_to_db(peak_all)
    tp_db = linear_to_db(tp_max)
    crest_db = (peak_db - rms_db) if (peak_db is not None and rms_db is not None) else None
    dc_ch = [round(float(v / seen_frames), 6) for v in sum_ch]

    bands_db: dict[str, float] = {}
    bands_density: dict[str, float] = {}
    if psd_avg is not None and psd_freqs is not None and len(psd_freqs) >= 2:
        df = float(psd_freqs[1] - psd_freqs[0])
        nyq = info_sr * 0.5
        for name, lo, hi in band_spec:
            hi_eff = min(hi, nyq)
            if hi_eff <= lo:
                bands_db[name] = -120.0
                bands_density[name] = -120.0
                continue
            if hi_eff >= nyq - 1e-9:
                mask = (psd_freqs >= lo) & (psd_freqs <= hi_eff)
            else:
                mask = (psd_freqs >= lo) & (psd_freqs < hi_eff)
            power = float(np.sum(psd_avg[mask])) * df
            bands_db[name] = round(_safe_db(math.sqrt(max(power, 0.0))), 4)
            bw_khz = max((hi_eff - lo) / 1000.0, 1e-6)
            bands_density[name] = round(_safe_db(math.sqrt(max(power / bw_khz, 0.0))), 4)

    stereo_info: dict[str, Any] | None = None
    if info_ch == 2:
        rl_all, rr_all = float(rms_ch[0]), float(rms_ch[1])
        ild_overall: float | None = (
            20.0 * math.log10(rl_all / rr_all) if (rl_all > 1e-12 and rr_all > 1e-12) else None
        )
        corr_val: float | None = (
            round(cov_tracker.correlation(), 4) if (rl_all > 1e-12 and rr_all > 1e-12) else None
        )
        ild_med: float | None = None
        if active_win_count > 0:
            csum = np.cumsum(ild_hist)
            lo_rank = (active_win_count + 1) // 2
            hi_rank = (active_win_count + 2) // 2
            lo_idx = int(np.searchsorted(csum, lo_rank))
            hi_idx = int(np.searchsorted(csum, hi_rank))
            ild_med = round(0.5 * ((lo_idx * 0.1 - 120.0) + (hi_idx * 0.1 - 120.0)), 4)
        p_stereo_all = 0.5 * (rl_all * rl_all + rr_all * rr_all)
        mono_folddown_loss_db: float | None = None
        if p_stereo_all > 1e-18:
            p_mono_all = sum_sq_mono / float(seen_frames)
            mono_folddown_loss_db = round(
                min(max(0.0, -10.0 * math.log10(max(p_mono_all / p_stereo_all, 1e-6))), 60.0), 4
            )
        stereo_info = {
            "ild_db": round(ild_overall, 4) if ild_overall is not None else None,
            "ild_convention": "positive_left_louder",
            "correlation": corr_val,
            "mono_folddown_loss_db": mono_folddown_loss_db,
            "window_ms": float(window_ms),
            "active_windows": active_win_count,
            "windowed_ild_median_db": ild_med,
            "windowed_ild_min_db": round(ild_min, 4) if ild_min is not None else None,
            "windowed_ild_max_db": round(ild_max, 4) if ild_max is not None else None,
            "left_dominant_windows": left_dom,
            "right_dominant_windows": right_dom,
        }

    sil_ratio = (silent_frames / seen_frames) if seen_frames > 0 else 0.0
    dur_s = seen_frames / float(info_sr)
    active_dur_s = (seen_frames - silent_frames) / float(info_sr)
    return {
        "sample_rate": info_sr,
        "channels": info_ch,
        "frames": seen_frames,
        "duration_s": round(dur_s, 6),
        "streaming_mode": True,
        "decoder": decoder_used,
        "bounded_io": True,
        "rms_dbfs": round(rms_db, 4) if rms_db is not None else None,
        "rms_per_channel_dbfs": [
            (round(v_db, 4) if (v_db := linear_to_db(float(v))) is not None else None) for v in rms_ch
        ],
        "sample_peak_dbfs": round(peak_db, 4) if peak_db is not None else None,
        "true_peak_dbtp": round(tp_db, 4) if tp_db is not None else None,
        "integrated_lufs": None,
        "lufs_note": "not_computed_in_streaming_mode",
        "loudness_dynamics": {
            "hop_ms": None,
            "max_momentary_lufs": None,
            "max_momentary_at_s": None,
            "max_short_term_lufs": None,
            "max_short_term_at_s": None,
            "loudness_range_lu": None,
            "max_momentary_jump_db": None,
            "max_momentary_jump_at_s": None,
            "note": "not_computed_in_streaming_mode",
        },
        "crest_factor_db": round(crest_db, 4) if crest_db is not None else None,
        "dc_offset_per_channel": dc_ch,
        "clipped_samples": clipped,
        "over_full_scale_samples": over_full_scale,
        "full_scale_samples": full_scale,
        "nonfinite_samples": nonfinite,
        "silence_threshold_db": float(silence_db),
        "silence_ratio": round(sil_ratio, 4),
        "active_duration_s": round(active_dur_s, 4),
        "spectral_bands_dbfs": bands_db,
        "spectral_bands_density_dbfs_per_khz": bands_density,
        "stereo": stereo_info,
    }


def analyze_frames_streaming(
    path: Path | str,
    *,
    out_path: Path | str,
    window_ms: float = 100.0,
    hop_ms: float = 20.0,
    highpass_hz: float | None = None,
    bands: list[dict[str, Any]] | None = None,
    block_s: float = 10.0,
) -> dict[str, Any]:
    """Stream frame-windowed acoustic telemetry to a JSONL file with chunk-size invariance."""
    p = Path(path)
    out_p = Path(out_path)
    if not p.exists():
        raise ValidationError(f"Input audio file not found: {p}")
    validate_distinct_paths([p], [out_p], allow_overwrite=True)
    if not math.isfinite(block_s) or block_s <= 0.1:
        raise ValidationError(f"block_s must be finite and > 0.1, got {block_s}")
    if not (math.isfinite(window_ms) and math.isfinite(hop_ms)) or window_ms <= 0.0 or hop_ms <= 0.0 or hop_ms > window_ms:
        raise ValidationError(f"Require 0 < hop_ms <= window_ms, got window_ms={window_ms}, hop_ms={hop_ms}")
    if highpass_hz is not None and (not math.isfinite(highpass_hz) or highpass_hz <= 0.0):
        raise ValidationError(f"highpass_hz must be positive finite, got {highpass_hz}")

    band_spec = _parse_bands(bands)
    info_sr: int | None = None
    info_ch: int | None = None
    decoder_used = "unknown"
    win_frames = 0
    hop_frames = 0
    hann: np.ndarray | None = None
    freqs: np.ndarray | None = None
    band_masks: list[tuple[str, np.ndarray]] = []

    hp_sos = None
    hp_zi = None

    carry_raw: np.ndarray | None = None
    carry_hp: np.ndarray | None = None
    next_start_frame = 0
    prev_mag: np.ndarray | None = None
    row_count = 0

    block_frames = int(round(block_s * 48000))
    if p.suffix.lower() in NATIVE_READ_EXTS:
        try:
            hd = sf.info(str(p))
            block_frames = max(4096, int(round(block_s * hd.samplerate)))
        except Exception:
            pass

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.parent / f".{out_p.name}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp_p.open("w", encoding="utf-8", newline=os.linesep) as fout:
            for sr, ch, _, dec_name, blk in _iter_audio_blocks(p, block_frames):
                if info_sr is None:
                    info_sr = sr
                    info_ch = ch
                    decoder_used = dec_name
                    win_frames = max(16, int(round(window_ms * 1e-3 * sr)))
                    hop_frames = max(1, int(round(hop_ms * 1e-3 * sr)))
                    hann = np.hanning(win_frames).astype(np.float64)
                    freqs = np.fft.rfftfreq(win_frames, d=1.0 / sr)
                    nyq = sr * 0.5
                    for name, lo, hi in band_spec:
                        hi_eff = min(hi, nyq)
                        if hi_eff <= lo:
                            mask = np.zeros_like(freqs, dtype=bool)
                        elif hi_eff >= nyq - 1e-9:
                            mask = (freqs >= lo) & (freqs <= hi_eff)
                        else:
                            mask = (freqs >= lo) & (freqs < hi_eff)
                        band_masks.append((name, mask))
                    if highpass_hz is not None:
                        if highpass_hz >= nyq:
                            raise ValidationError(f"highpass_hz ({highpass_hz}) must be below Nyquist ({nyq})")
                        hp_sos = signal.butter(2, highpass_hz, btype="highpass", fs=sr, output="sos")
                        zi_base = signal.sosfilt_zi(hp_sos)
                        hp_zi = np.zeros((zi_base.shape[0], zi_base.shape[1], ch), dtype=np.float64)

                raw64 = np.where(np.isfinite(blk), blk.astype(np.float64, copy=False), 0.0)
                if hp_sos is not None:
                    hp64, hp_zi = signal.sosfilt(hp_sos, raw64, axis=0, zi=hp_zi)
                else:
                    hp64 = None

                buf_raw = raw64 if carry_raw is None else np.vstack([carry_raw, raw64])
                buf_hp = (hp64 if carry_hp is None else np.vstack([carry_hp, hp64])) if hp64 is not None else None

                pos = 0
                n_avail = len(buf_raw)
                assert hann is not None
                win_norm = float(np.sum(hann * hann)) * win_frames

                while pos + win_frames <= n_avail:
                    seg = buf_raw[pos : pos + win_frames]
                    f0 = next_start_frame
                    f1 = f0 + win_frames

                    rms_ch = np.sqrt(np.mean(seg * seg, axis=0))
                    rms_all = math.sqrt(float(np.mean(seg * seg)))
                    pk = float(np.max(np.abs(seg)))

                    # Mean power spectrum across all channels (exact Parseval for odd and even FFT lengths)
                    spec_ch = np.fft.rfft(seg * hann[:, None], axis=0)
                    pwr_ch = (spec_ch.real * spec_ch.real + spec_ch.imag * spec_ch.imag) / max(win_norm, 1e-24)
                    if win_frames % 2 == 0:
                        if len(pwr_ch) > 2:
                            pwr_ch[1:-1, :] *= 2.0
                    else:
                        if len(pwr_ch) > 1:
                            pwr_ch[1:, :] *= 2.0
                    pwr = np.mean(pwr_ch, axis=1)
                    mag = np.sqrt(np.maximum(pwr, 0.0))

                    if prev_mag is None:
                        flux = 0.0
                    else:
                        diff = mag - prev_mag
                        pos_diff = np.maximum(diff, 0.0)
                        flux = float(np.sqrt(np.mean(pos_diff * pos_diff)) / (np.sqrt(np.mean(mag * mag)) + 1e-12))
                    prev_mag = mag

                    bands_db = {}
                    for bname, mask in band_masks:
                        bp = float(np.sum(pwr[mask])) if np.any(mask) else 0.0
                        bands_db[bname] = round(_safe_db(math.sqrt(max(bp, 0.0))), 2)

                    row: dict[str, Any] = {
                        "start_frame": f0,
                        "end_frame": f1,
                        "start_s": round(f0 / float(info_sr), 4),
                        "end_s": round(f1 / float(info_sr), 4),
                        "rms_db": round(_safe_db(rms_all), 2),
                        "peak_db": round(_safe_db(pk), 2),
                        "over_full_scale": pk > 1.0,
                        "flux": round(flux, 4),
                        "bands_db": bands_db,
                    }
                    if ch == 2:
                        rl_db = _safe_db(float(rms_ch[0]))
                        rr_db = _safe_db(float(rms_ch[1]))
                        s0 = seg[:, 0] - float(np.mean(seg[:, 0]))
                        s1 = seg[:, 1] - float(np.mean(seg[:, 1]))
                        den = math.sqrt(float(np.sum(s0 * s0) * np.sum(s1 * s1)))
                        corr = float(np.clip(float(np.sum(s0 * s1)) / den, -1.0, 1.0)) if den > 1e-18 else 0.0
                        row["rms_l_db"] = round(rl_db, 2)
                        row["rms_r_db"] = round(rr_db, 2)
                        row["ild_db"] = round(rl_db - rr_db, 2)
                        row["correlation"] = round(corr, 4)

                    if buf_hp is not None:
                        hseg = buf_hp[pos : pos + win_frames]
                        hrms_ch = np.sqrt(np.mean(hseg * hseg, axis=0))
                        row["hp_rms_db"] = round(_safe_db(math.sqrt(float(np.mean(hseg * hseg)))), 2)
                        if ch == 2:
                            hl_db = _safe_db(float(hrms_ch[0]))
                            hr_db = _safe_db(float(hrms_ch[1]))
                            hs0 = hseg[:, 0] - float(np.mean(hseg[:, 0]))
                            hs1 = hseg[:, 1] - float(np.mean(hseg[:, 1]))
                            hden = math.sqrt(float(np.sum(hs0 * hs0) * np.sum(hs1 * hs1)))
                            hcorr = float(np.clip(float(np.sum(hs0 * hs1)) / hden, -1.0, 1.0)) if hden > 1e-18 else 0.0
                            row["hp_rms_l_db"] = round(hl_db, 2)
                            row["hp_rms_r_db"] = round(hr_db, 2)
                            row["hp_ild_db"] = round(hl_db - hr_db, 2)
                            row["hp_correlation"] = round(hcorr, 4)

                    fout.write(
                        json.dumps(sanitize_json(row), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
                    )
                    row_count += 1
                    pos += hop_frames
                    next_start_frame += hop_frames

                carry_raw = buf_raw[pos:].copy() if pos < n_avail else None
                carry_hp = buf_hp[pos:].copy() if (buf_hp is not None and pos < n_avail) else None
        os.replace(tmp_p, out_p)
    except Exception:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        raise

    return {
        "sample_rate": info_sr,
        "channels": info_ch,
        "decoder": decoder_used,
        "bounded_io": True,
        "spectrum_channel_mode": "mean_power",
        "window_ms": float(window_ms),
        "hop_ms": float(hop_ms),
        "window_frames": win_frames,
        "hop_frames": hop_frames,
        "highpass_hz": highpass_hz,
        "row_count": row_count,
    }
