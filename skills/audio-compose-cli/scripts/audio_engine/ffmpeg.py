"""FFmpeg / FFprobe capability detection, true-peak measurement, media muxing, and Rubber Band wrapper."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .io import load_audio, save_audio
from .model import AudioBuffer, ValidationError, require_finite_num, require_strict_bool, sha256_file

_FLOAT_PCM_CODECS = {"pcm_f32le", "pcm_f32be", "pcm_f64le", "pcm_f64be"}
_LOSSLESS_INTEGER_CODECS = {"flac", "alac", "wavpack", "tta", "ape"}


def _is_integer_audio_codec(audio_codec: str) -> bool:
    c = audio_codec.strip().lower()
    if c in _FLOAT_PCM_CODECS:
        return False
    return c.startswith("pcm_") or c in _LOSSLESS_INTEGER_CODECS


def _check_audio_for_media_encode(audio_path: Path | str, audio_codec: str, *, context: str) -> AudioBuffer:
    abuf = load_audio(audio_path)
    if abuf.frames == 0:
        raise ValidationError(f"Audio source for {context} has zero frames: {audio_path}")
    if not np.all(np.isfinite(abuf.samples)):
        raise ValidationError(f"Cannot encode non-finite audio samples in {context}")
    if _is_integer_audio_codec(audio_codec):
        max_abs = float(np.max(np.abs(abuf.samples)))
        if max_abs > 1.0:
            raise ValidationError(
                f"Refusing silent clipping for integer codec {audio_codec!r} in {context}: "
                f"peak amplitude is {max_abs:.7f} (> 1.0). Apply gain reduction or limiter first."
            )
    return abuf


def verify_media_streams(
    path: Path | str,
    *,
    require_video: bool = True,
    require_audio: bool = True,
) -> dict[str, Any]:
    """Verify rendered container has actual readable packets for required streams."""
    ffprobe = find_ffprobe()
    if not ffprobe:
        raise ValidationError("ffprobe not found on PATH")
    cmd = [
        ffprobe,
        "-v", "error",
        "-count_packets",
        "-show_format",
        "-show_streams",
        "-show_chapters",
        "-of", "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if res.returncode != 0:
        raise ValidationError(f"ffprobe packet audit failed for {path}: {res.stderr.strip()}")
    probe = json.loads(res.stdout)
    streams = probe.get("streams") or []
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if require_video:
        if not v_streams:
            raise ValidationError(f"Media output missing video stream: {path}")
        v_pkts = int(v_streams[0].get("nb_read_packets") or 0)
        if v_pkts <= 0:
            raise ValidationError(f"Media output video stream contains zero readable packets: {path}")
    if require_audio:
        if not a_streams:
            raise ValidationError(f"Media output missing audio stream: {path}")
        a_pkts = int(a_streams[0].get("nb_read_packets") or 0)
        if a_pkts <= 0:
            raise ValidationError(f"Media output audio stream contains zero readable packets: {path}")
        a_dur = float(a_streams[0].get("duration") or probe.get("format", {}).get("duration") or 0.0)
        if a_dur <= 0.0:
            raise ValidationError(f"Media output audio stream has non-positive duration ({a_dur}): {path}")
    return probe

KEY_FILTERS = (
    "ebur128",
    "loudnorm",
    "rubberband",
    "sofalizer",
    "afftdn",
    "arnndn",
    "deesser",
    "acompressor",
    "alimiter",
    "sidechaincompress",
    "acrossfade",
    "silencedetect",
    "stereotools",
)


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def find_ffprobe() -> str | None:
    return shutil.which("ffprobe")


def probe_ffmpeg_capabilities() -> dict[str, Any]:
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    info: dict[str, Any] = {
        "ffmpeg_path": ffmpeg,
        "ffprobe_path": ffprobe,
        "available": bool(ffmpeg and ffprobe),
        "version": None,
        "filters": {},
    }
    if not ffmpeg:
        return info
    vr = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if vr.returncode == 0 and vr.stdout:
        info["version"] = vr.stdout.splitlines()[0].strip()
    fr = subprocess.run([ffmpeg, "-hide_banner", "-filters"], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if fr.returncode == 0:
        text = fr.stdout
        for name in KEY_FILTERS:
            info["filters"][name] = bool(re.search(rf"\s{re.escape(name)}\s", text))
    return info


def ffprobe_media(path: Path | str) -> dict[str, Any]:
    ffprobe = find_ffprobe()
    if not ffprobe:
        raise ValidationError("ffprobe not found on PATH")
    p = Path(path)
    if not p.exists():
        raise ValidationError(f"Media file not found: {p}")
    cmd = [
        ffprobe,
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-show_chapters",
        "-of", "json",
        str(p),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if res.returncode != 0:
        raise ValidationError(f"ffprobe failed for {p}: {res.stderr.strip()}")
    return json.loads(res.stdout)


def measure_ebur128_ffmpeg(path: Path | str) -> dict[str, float | None]:
    """Cross-verify integrated LUFS and true peak (dBTP) using FFmpeg's ebur128 filter."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ValidationError("FFmpeg not found on PATH for --ffmpeg-tp-check")
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-i", str(path),
        "-map", "0:a:0",
        "-af", "ebur128=peak=true",
        "-f", "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if res.returncode != 0:
        raise ValidationError(f"FFmpeg ebur128 measurement failed for {path}: {(res.stderr or '').strip()}")
    text = res.stderr or ""
    summary_idx = text.rfind("Summary:")
    if summary_idx == -1:
        raise ValidationError(f"FFmpeg ebur128 did not emit a Summary block for {path}")
    tail = text[summary_idx:]

    def _extract(pattern: str) -> float | None:
        m = re.search(pattern, tail)
        if not m:
            return None
        val = m.group(1).strip().lower()
        if "inf" in val or "nan" in val:
            return None
        try:
            return float(val)
        except ValueError:
            return None

    return {
        "integrated_lufs_ffmpeg": _extract(r"I:\s*([+-]?(?:\d+(?:\.\d+)?|inf))\s*LUFS"),
        "lra_lu_ffmpeg": _extract(r"LRA:\s*([+-]?(?:\d+(?:\.\d+)?|inf))\s*LU"),
        "true_peak_dbtp_ffmpeg": _extract(r"Peak:\s*([+-]?(?:\d+(?:\.\d+)?|inf))\s*dBFS"),
    }


def extract_audio_from_media(
    media_path: Path | str,
    out_path: Path | str,
    *,
    sample_rate: int | None = None,
    subtype: str = "FLOAT",
) -> dict[str, Any]:
    """Extract audio safely via float decode -> save_audio so integer subtypes enforce finite/no-clip guards."""
    buf = load_audio(
        media_path,
        target_sr=sample_rate,
        allow_resample=(sample_rate is not None),
    )
    encode_meta = save_audio(buf, out_path, subtype=subtype)
    return {
        "encoder": encode_meta.get("encoder"),
        "subtype": encode_meta.get("subtype", subtype.upper()),
        "sample_rate": buf.sample_rate,
        "channels": buf.channels,
    }


def mux_audio_to_video(
    video_path: Path | str,
    audio_path: Path | str,
    out_path: Path | str,
    *,
    offset_s: float = 0.0,
    audio_codec: str = "aac",
    audio_bitrate: str = "256k",
    shortest: bool = False,
) -> dict[str, Any]:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ValidationError("ffmpeg not found on PATH")
    if not math.isfinite(offset_s):
        raise ValidationError(f"offset_s must be finite, got {offset_s}")

    # Validate audio bounds and integer clipping safety upfront
    abuf = _check_audio_for_media_encode(audio_path, audio_codec, context="mux")
    delay_samples = int(round(float(offset_s) * abuf.sample_rate))
    if delay_samples < 0 and abs(delay_samples) >= abuf.frames:
        raise ValidationError(
            f"Negative offset_s ({offset_s}s = {delay_samples} samples) trims away the entire audio ({abuf.duration_s:.4f}s)"
        )

    cmd = [ffmpeg, "-nostdin", "-y", "-v", "error", "-i", str(video_path), "-i", str(audio_path)]
    cmd.extend([
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
    ])
    if delay_samples > 0:
        cmd.extend(["-af", f"adelay={delay_samples}S:all=1"])
    elif delay_samples < 0:
        cmd.extend(["-af", f"atrim=start_sample={abs(delay_samples)},asetpts=PTS-STARTPTS"])
    cmd.extend(["-c:a", audio_codec])
    if audio_codec in {"aac", "libmp3lame", "libopus"}:
        cmd.extend(["-b:a", audio_bitrate])
    if shortest:
        cmd.append("-shortest")
    cmd.extend(["-movflags", "+faststart", str(out_path)])
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if res.returncode != 0:
        raise ValidationError(f"FFmpeg mux failed: {res.stderr.strip()}")
    return {
        "audio_codec": audio_codec,
        "audio_bitrate": audio_bitrate,
        "offset_s": offset_s,
        "offset_samples": delay_samples,
        "shortest": shortest,
    }


def build_ffmetadata_chapters(chapters: list[dict[str, Any]], total_duration_s: float) -> str:
    lines = [";FFMETADATA1"]
    sorted_ch = sorted(chapters, key=lambda c: float(c["start_s"]))
    for i, ch in enumerate(sorted_ch):
        start_ms = int(round(float(ch["start_s"]) * 1000.0))
        if "end_s" in ch and ch["end_s"] is not None:
            end_ms = int(round(float(ch["end_s"]) * 1000.0))
        elif i + 1 < len(sorted_ch):
            end_ms = int(round(float(sorted_ch[i + 1]["start_s"]) * 1000.0))
        else:
            end_ms = int(round(total_duration_s * 1000.0))
        end_ms = max(end_ms, start_ms + 1)
        title = str(ch["title"]).replace("\\", "\\\\").replace("=", "\\=").replace(";", "\\;").replace("#", "\\#")
        lines.extend([
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={start_ms}",
            f"END={end_ms}",
            f"title={title}",
        ])
    return "\n".join(lines) + "\n"


def create_still_video(
    image_path: Path | str,
    audio_path: Path | str,
    out_path: Path | str,
    *,
    fps: int = 24,
    audio_codec: str = "aac",
    audio_bitrate: str = "256k",
    chapters: list[dict[str, Any]] | None = None,
    duration_s: float | None = None,
) -> dict[str, Any]:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ValidationError("ffmpeg not found on PATH")
    abuf = _check_audio_for_media_encode(audio_path, audio_codec, context="still-video")
    target_duration_s = float(duration_s) if duration_s is not None else abuf.duration_s
    if not math.isfinite(target_duration_s) or target_duration_s <= 0.0:
        raise ValidationError(f"still-video requires positive audio duration, got {target_duration_s}")
    meta_file: Path | None = None
    try:
        cmd = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-v", "error",
            "-loop", "1",
            "-framerate", str(int(fps)),
            "-i", str(image_path),
            "-i", str(audio_path),
        ]
        if chapters:
            out_parent = Path(out_path).parent
            out_parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".ffmetadata.txt",
                prefix=".ac_meta_",
                dir=str(out_parent),
                encoding="utf-8",
                delete=False,
            ) as tf:
                tf.write(build_ffmetadata_chapters(chapters, target_duration_s))
                meta_file = Path(tf.name)
            cmd.extend(["-i", str(meta_file), "-map_metadata", "2"])
        cmd.extend([
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-tune", "stillimage",
            "-pix_fmt", "yuv420p",
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:a", audio_codec,
        ])
        if audio_codec in {"aac", "libmp3lame", "libopus"}:
            cmd.extend(["-b:a", audio_bitrate])
        cmd.extend(["-t", f"{target_duration_s:.6f}", "-shortest", "-movflags", "+faststart", str(out_path)])
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if res.returncode != 0:
            raise ValidationError(f"FFmpeg still-video failed: {res.stderr.strip()}")
        return {
            "fps": fps,
            "audio_codec": audio_codec,
            "audio_bitrate": audio_bitrate,
            "duration_s": round(target_duration_s, 6),
            "chapters": len(chapters or []),
        }
    finally:
        if meta_file is not None and meta_file.exists():
            meta_file.unlink(missing_ok=True)


_VALID_RUBBERBAND_CHANNELS = {"auto", "apart", "together"}
_VALID_RUBBERBAND_FORMANTS = {"preserved", "shifted"}
_AUTO_APART_ILD_THRESHOLD_DB = 12.0


def _resolve_rubberband_channels(buf: AudioBuffer, channels: str) -> str:
    """Resolve Rubber Band channel coupling mode.

    High-separation / hard-panned stereo signals (|ILD| >= 12 dB) suffer Mid/Side
    phase-vocoder cancellation bleed under 'together', so 'auto' selects 'apart'.
    """
    if channels not in _VALID_RUBBERBAND_CHANNELS:
        raise ValidationError(f"channels must be one of {sorted(_VALID_RUBBERBAND_CHANNELS)}, got {channels!r}")
    if buf.channels < 2:
        return "apart"
    if channels in {"apart", "together"}:
        return channels
    s = np.asarray(buf.samples, dtype=np.float64)
    rms_l = float(np.sqrt(np.mean(s[:, 0] ** 2))) if s.size else 0.0
    rms_r = float(np.sqrt(np.mean(s[:, 1] ** 2))) if s.size else 0.0
    hi = max(rms_l, rms_r)
    if hi <= 1e-12:
        return "together"
    lo = max(min(rms_l, rms_r), 1e-12)
    ild_abs_db = 20.0 * math.log10(hi / lo)
    return "apart" if ild_abs_db >= _AUTO_APART_ILD_THRESHOLD_DB else "together"


def rubberband_transform(
    buf: AudioBuffer,
    *,
    tempo: float = 1.0,
    pitch_semitones: float = 0.0,
    formant: str = "preserved",
    channels: str = "auto",
) -> AudioBuffer:
    """High-quality time-stretch / pitch-shift via FFmpeg rubberband."""
    if tempo <= 0.1 or tempo > 4.0:
        raise ValidationError(f"tempo must be in (0.1, 4.0], got {tempo}")
    if abs(pitch_semitones) > 24.0:
        raise ValidationError(f"pitch_semitones must be in [-24, 24], got {pitch_semitones}")
    if formant not in _VALID_RUBBERBAND_FORMANTS:
        raise ValidationError(f"formant must be one of {sorted(_VALID_RUBBERBAND_FORMANTS)}, got {formant!r}")
    resolved_channels = _resolve_rubberband_channels(buf, channels)
    if abs(tempo - 1.0) < 1e-6 and abs(pitch_semitones) < 1e-6:
        out_buf = buf.copy()
        out_buf.metadata.update({
            "tempo": tempo,
            "pitch_semitones": pitch_semitones,
            "formant": formant,
            "channels_requested": channels,
            "channels_resolved": resolved_channels,
        })
        return out_buf

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ValidationError("ffmpeg not found on PATH for rubberband transform")
    caps = probe_ffmpeg_capabilities()
    if not caps["filters"].get("rubberband"):
        raise ValidationError("Installed FFmpeg does not include the rubberband filter")

    pitch_scale = 2.0 ** (float(pitch_semitones) / 12.0)
    filt = (
        f"rubberband=tempo={tempo:.6f}:pitch={pitch_scale:.6f}:"
        f"channels={resolved_channels}:formant={formant}:transients=crisp"
    )
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v", "error",
        "-f", "f32le",
        "-ar", str(buf.sample_rate),
        "-ac", str(buf.channels),
        "-i", "pipe:0",
        "-af", filt,
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ar", str(buf.sample_rate),
        "-ac", str(buf.channels),
        "pipe:1",
    ]
    raw = np.ascontiguousarray(buf.samples, dtype="<f4").tobytes()
    proc = subprocess.run(cmd, input=raw, capture_output=True, check=False)
    if proc.returncode != 0:
        raise ValidationError(f"FFmpeg rubberband failed: {proc.stderr.decode('utf-8', 'replace').strip()}")
    arr = np.frombuffer(proc.stdout, dtype="<f4")
    if arr.size % buf.channels != 0:
        arr = arr[: arr.size - (arr.size % buf.channels)]
    return AudioBuffer(
        samples=arr.reshape((-1, buf.channels)).copy(),
        sample_rate=buf.sample_rate,
        metadata={
            **buf.metadata,
            "tempo": tempo,
            "pitch_semitones": pitch_semitones,
            "formant": formant,
            "channels_requested": channels,
            "channels_resolved": resolved_channels,
        },
    )


_VALID_SOFALIZER_TYPES = {"freq", "time"}


def _escape_ffmpeg_filter_value(val: str) -> str:
    """Escape special characters in an FFmpeg filtergraph option value."""
    out = val.replace("\\", "\\\\")
    for ch in (":", "'", ",", ";", "[", "]"):
        out = out.replace(ch, f"\\{ch}")
    return out


def sofalizer_convolve(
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
    """Convolve mono or stereo audio through an external SOFA HRTF file via FFmpeg sofalizer.

    Always returns a 2-channel stereo AudioBuffer matching the input frame count and sample rate.
    """
    if buf.channels not in (1, 2):
        raise ValidationError(f"sofalizer binaural convolution supports 1 or 2 channels (got {buf.channels})")
    azimuth_deg = require_finite_num("azimuth_deg", azimuth_deg)
    elevation_deg = require_finite_num("elevation_deg", elevation_deg)
    gain_db = require_finite_num("gain_db", gain_db)
    interpolate = require_strict_bool("interpolate", interpolate)
    normalize = require_strict_bool("normalize", normalize)
    if not (-360.0 <= azimuth_deg <= 360.0):
        raise ValidationError(f"azimuth_deg must be within [-360, 360], got {azimuth_deg}")
    if not (-90.0 <= elevation_deg <= 90.0):
        raise ValidationError(f"elevation_deg must be within [-90, 90], got {elevation_deg}")
    if not (-60.0 <= gain_db <= 24.0):
        raise ValidationError(f"gain_db must be within [-60, 24], got {gain_db}")
    if radius_m is not None:
        radius_m = require_finite_num("radius_m", radius_m)
        if not (0.0 < radius_m <= 100.0):
            raise ValidationError(f"radius_m must be within (0, 100], got {radius_m}")
    conv_type_norm = str(conv_type).strip().lower()
    if conv_type_norm not in _VALID_SOFALIZER_TYPES:
        raise ValidationError(f"conv_type must be one of {sorted(_VALID_SOFALIZER_TYPES)}, got {conv_type!r}")

    sofa_file = Path(sofa_path).expanduser().resolve()
    if not sofa_file.exists() or not sofa_file.is_file():
        raise ValidationError(f"SOFA file not found: {sofa_file}")

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ValidationError("ffmpeg not found on PATH for binaural SOFA convolution")
    caps = probe_ffmpeg_capabilities()
    if not caps["filters"].get("sofalizer"):
        raise ValidationError("Installed FFmpeg does not include the sofalizer filter")

    if buf.frames == 0:
        empty = np.zeros((0, 2), dtype=np.float32)
        return AudioBuffer(samples=empty, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), {
            "sofa_path": sofa_file.as_posix(),
            "sofa_sha256": sha256_file(sofa_file),
            "azimuth_deg": float(azimuth_deg),
            "elevation_deg": float(elevation_deg),
            "radius_m": float(radius_m) if radius_m is not None else None,
            "gain_db": float(gain_db),
            "interpolate": interpolate,
            "normalize": normalize,
            "conv_type": conv_type_norm,
            "input_channels": buf.channels,
            "output_channels": 2,
        }

    if buf.channels == 1:
        mono_in = np.ascontiguousarray(buf.samples[:, 0], dtype="<f4")
    else:
        mono_in = np.ascontiguousarray(0.5 * (buf.samples[:, 0].astype(np.float64) + buf.samples[:, 1].astype(np.float64)), dtype="<f4")

    # Run FFmpeg with cwd set to sofa_file.parent and pass escaped basename so Windows drive colons never collide.
    sofa_name = _escape_ffmpeg_filter_value(sofa_file.name)
    opts = [
        f"sofa={sofa_name}",
        f"type={conv_type_norm}",
        f"rotation={azimuth_deg:.6f}",
        f"elevation={elevation_deg:.6f}",
        f"interpolate={1 if interpolate else 0}",
        f"normalize={1 if normalize else 0}",
        f"gain={gain_db:.6f}",
    ]
    if radius_m is not None:
        opts.append(f"radius={radius_m:.6f}")
    filt = "aformat=channel_layouts=mono,sofalizer=" + ":".join(opts)

    cmd = [
        ffmpeg,
        "-nostdin",
        "-v", "error",
        "-f", "f32le",
        "-ar", str(buf.sample_rate),
        "-ac", "1",
        "-i", "pipe:0",
        "-af", filt,
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ar", str(buf.sample_rate),
        "-ac", "2",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=mono_in.tobytes(), capture_output=True, cwd=str(sofa_file.parent), check=False)
    if proc.returncode != 0:
        raise ValidationError(f"FFmpeg sofalizer failed: {proc.stderr.decode('utf-8', 'replace').strip()}")
    arr = np.frombuffer(proc.stdout, dtype="<f4")
    if arr.size % 2 != 0:
        arr = arr[: arr.size - 1]
    stereo = arr.reshape((-1, 2)).copy()
    if stereo.shape[0] > buf.frames:
        stereo = stereo[: buf.frames].copy()
    elif stereo.shape[0] < buf.frames:
        pad = np.zeros((buf.frames - stereo.shape[0], 2), dtype=np.float32)
        stereo = np.vstack([stereo, pad])
    if not np.all(np.isfinite(stereo)):
        raise ValidationError("FFmpeg sofalizer produced non-finite samples")

    meta = {
        "sofa_path": sofa_file.as_posix(),
        "sofa_sha256": sha256_file(sofa_file),
        "azimuth_deg": float(azimuth_deg),
        "elevation_deg": float(elevation_deg),
        "radius_m": float(radius_m) if radius_m is not None else None,
        "gain_db": float(gain_db),
        "interpolate": interpolate,
        "normalize": normalize,
        "conv_type": conv_type_norm,
        "input_channels": buf.channels,
        "output_channels": 2,
    }
    return AudioBuffer(samples=stereo, sample_rate=buf.sample_rate, metadata={**buf.metadata, "binaural_sofa": meta}), meta
