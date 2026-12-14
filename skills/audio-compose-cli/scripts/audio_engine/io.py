"""Audio I/O (SoundFile + FFmpeg pipe fallback) and explicit SoXR resampling."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr

from .model import AudioBuffer, ValidationError

NATIVE_READ_EXTS = {".wav", ".flac", ".ogg", ".aif", ".aiff", ".caf"}
NATIVE_WRITE_EXTS = {".wav", ".flac", ".ogg"}
VALID_SUBTYPES = {"FLOAT", "DOUBLE", "PCM_24", "PCM_16", "PCM_32"}


def resample_audio(buf: AudioBuffer, target_sr: int, *, quality: str = "VHQ") -> AudioBuffer:
    """Explicit high-quality resampling using libsoxr."""
    target_sr = int(target_sr)
    if target_sr <= 0:
        raise ValidationError(f"Invalid target sample rate: {target_sr}")
    if target_sr == buf.sample_rate:
        return buf.copy()
    if buf.frames == 0:
        return AudioBuffer(
            samples=np.zeros((0, buf.channels), dtype=np.float32),
            sample_rate=target_sr,
            metadata={**buf.metadata, "resampled_from": buf.sample_rate},
        )
    resampled = soxr.resample(buf.samples, buf.sample_rate, target_sr, quality=quality)
    resampled = np.asarray(resampled, dtype=np.float32)
    if resampled.ndim == 1:
        resampled = resampled[:, np.newaxis]
    return AudioBuffer(
        samples=resampled,
        sample_rate=target_sr,
        metadata={**buf.metadata, "resampled_from": buf.sample_rate, "resample_quality": quality},
    )


def map_channels(buf: AudioBuffer, target_channels: int, *, mono_to_stereo: str = "duplicate") -> AudioBuffer:
    """Explicitly convert channel count when requested; never silently collapse stereo."""
    target_channels = int(target_channels)
    if target_channels not in (1, 2):
        raise ValidationError(f"Only 1 or 2 channels supported, got {target_channels}")
    if buf.channels == target_channels:
        return buf.copy()
    if buf.channels == 1 and target_channels == 2:
        if mono_to_stereo == "duplicate":
            out = np.repeat(buf.samples, 2, axis=1)
        elif mono_to_stereo == "left_only":
            out = np.concatenate([buf.samples, np.zeros_like(buf.samples)], axis=1)
        elif mono_to_stereo == "right_only":
            out = np.concatenate([np.zeros_like(buf.samples), buf.samples], axis=1)
        else:
            raise ValidationError(f"Unknown mono_to_stereo mode: {mono_to_stereo}")
        return AudioBuffer(samples=out, sample_rate=buf.sample_rate, metadata=dict(buf.metadata))
    raise ValidationError(
        f"Refusing silent channel downmix from {buf.channels} to {target_channels} channels; "
        "convert channels explicitly if downmix is intended."
    )


def _decode_via_ffmpeg(path: Path) -> AudioBuffer:
    import json

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise ValidationError(
            f"FFmpeg/FFprobe required to decode {path.suffix or 'container'} files, but not found on PATH"
        )
    probe_json_cmd = [
        ffprobe,
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels,codec_name",
        "-of", "json",
        str(path),
    ]
    prj = subprocess.run(probe_json_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if prj.returncode != 0:
        raise ValidationError(f"ffprobe failed on {path}: {prj.stderr.strip()}")
    info = json.loads(prj.stdout)
    streams = info.get("streams") or []
    if not streams:
        raise ValidationError(f"No audio stream found in {path}")
    sr = int(streams[0]["sample_rate"])
    ch = int(streams[0]["channels"])
    codec = str(streams[0].get("codec_name", "unknown"))

    dec_cmd = [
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
    dr = subprocess.run(dec_cmd, capture_output=True, check=False)
    if dr.returncode != 0:
        raise ValidationError(f"FFmpeg decode failed for {path}: {dr.stderr.decode('utf-8', 'replace').strip()}")
    raw = np.frombuffer(dr.stdout, dtype="<f4")
    if raw.size % ch != 0:
        raw = raw[: raw.size - (raw.size % ch)]
    samples = raw.reshape((-1, ch)).copy()
    return AudioBuffer(
        samples=samples,
        sample_rate=sr,
        metadata={"source_path": str(path), "decoder": "ffmpeg", "codec": codec},
    )


def load_audio(
    path: Path | str,
    *,
    target_sr: int | None = None,
    allow_resample: bool = False,
    target_channels: int | None = None,
    mono_to_stereo: str = "duplicate",
) -> AudioBuffer:
    """Load audio into float32 AudioBuffer without silent downsampling or downmixing."""
    p = Path(path)
    if not p.exists():
        raise ValidationError(f"Input audio file not found: {p}")

    buf: AudioBuffer
    if p.suffix.lower() in NATIVE_READ_EXTS:
        try:
            info = sf.info(str(p))
            data, sr = sf.read(str(p), dtype="float32", always_2d=True)
            buf = AudioBuffer(
                samples=data,
                sample_rate=sr,
                metadata={
                    "source_path": str(p),
                    "decoder": "soundfile",
                    "format": info.format,
                    "subtype": info.subtype,
                },
            )
        except Exception:
            buf = _decode_via_ffmpeg(p)
    else:
        buf = _decode_via_ffmpeg(p)

    if target_sr is not None and buf.sample_rate != int(target_sr):
        if not allow_resample:
            raise ValidationError(
                f"Sample rate mismatch for {p}: got {buf.sample_rate} Hz, expected {target_sr} Hz. "
                "Pass allow_resample=True / --allow-resample to resample explicitly via SoXR."
            )
        buf = resample_audio(buf, int(target_sr))

    if target_channels is not None and buf.channels != int(target_channels):
        buf = map_channels(buf, int(target_channels), mono_to_stereo=mono_to_stereo)

    return buf


def _apply_tpdf_dither(samples: np.ndarray, bits: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lsb = 1.0 / float(1 << (bits - 1))
    noise = (rng.random(samples.shape, dtype=np.float64) - rng.random(samples.shape, dtype=np.float64)) * lsb
    return np.asarray(samples.astype(np.float64) + noise, dtype=np.float32)


def _encode_via_ffmpeg(
    buf: AudioBuffer,
    path: Path,
    *,
    codec: str | None = None,
    bitrate: str = "256k",
) -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValidationError(f"FFmpeg required to encode {path.suffix}, but not found on PATH")
    ext = path.suffix.lower()
    if codec is None:
        codec_map = {
            ".mp3": "libmp3lame",
            ".m4a": "aac",
            ".aac": "aac",
            ".opus": "libopus",
            ".ogg": "libvorbis",
            ".flac": "flac",
            ".wav": "pcm_f32le",
        }
        codec = codec_map.get(ext, "aac")

    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-v", "error",
        "-f", "f32le",
        "-ar", str(buf.sample_rate),
        "-ac", str(buf.channels),
        "-i", "pipe:0",
        "-c:a", codec,
    ]
    if codec in {"libmp3lame", "aac", "libopus", "libvorbis"}:
        cmd.extend(["-b:a", bitrate])
    cmd.extend(["-ar", str(buf.sample_rate), str(path)])

    raw = np.ascontiguousarray(buf.samples, dtype="<f4").tobytes()
    proc = subprocess.run(cmd, input=raw, capture_output=True, check=False)
    if proc.returncode != 0:
        raise ValidationError(f"FFmpeg encode failed for {path}: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return {"encoder": "ffmpeg", "codec": codec, "bitrate": bitrate}


def save_audio(
    buf: AudioBuffer,
    path: Path | str,
    *,
    subtype: str = "FLOAT",
    bitrate: str = "256k",
    dither: str = "none",
    seed: int = 0,
) -> dict[str, Any]:
    """Save AudioBuffer to disk without silent clipping; supports WAV/FLAC via SoundFile and lossy via FFmpeg."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not np.all(np.isfinite(buf.samples)):
        raise ValidationError("Cannot save audio containing NaN or Infinity samples")

    ext = p.suffix.lower() or ".wav"
    out_samples = buf.samples
    subtype_u = subtype.upper()

    if ext in {".wav", ".flac"}:
        if ext == ".flac" and subtype_u == "FLOAT":
            subtype_u = "PCM_24"
        if subtype_u not in VALID_SUBTYPES:
            raise ValidationError(f"Unsupported subtype {subtype!r}; choose from {sorted(VALID_SUBTYPES)}")
        if subtype_u in {"PCM_16", "PCM_24", "PCM_32"}:
            max_abs = float(np.max(np.abs(out_samples))) if out_samples.size else 0.0
            if max_abs > 1.0:
                raise ValidationError(
                    f"Refusing silent clipping for integer output {subtype_u}: peak amplitude is {max_abs:.7f} (> 1.0). "
                    "Apply gain reduction or limiter before saving to integer PCM."
                )
            if dither == "tpdf":
                bits = 16 if subtype_u == "PCM_16" else (24 if subtype_u == "PCM_24" else 32)
                out_samples = np.clip(_apply_tpdf_dither(out_samples, bits, seed), -1.0, 1.0)
            elif dither != "none":
                raise ValidationError(f"Unknown dither mode: {dither}")
        if ext == ".wav":
            # Disable libsndfile PEAK chunk (SFC_SET_ADD_PEAK_CHUNK = 0x1050) for byte-deterministic float WAVs
            with sf.SoundFile(
                str(p),
                mode="w",
                samplerate=buf.sample_rate,
                channels=buf.channels,
                subtype=subtype_u,
                format="WAV",
            ) as fh:
                if hasattr(sf, "_snd") and hasattr(sf, "_ffi") and hasattr(fh, "_file"):
                    sf._snd.sf_command(fh._file, 0x1050, sf._ffi.NULL, 0)
                fh.write(out_samples)
        else:
            sf.write(str(p), out_samples, buf.sample_rate, subtype=subtype_u)
        return {"encoder": "soundfile", "format": ext.lstrip(".").upper(), "subtype": subtype_u, "dither": dither}

    return _encode_via_ffmpeg(buf, p, bitrate=bitrate)
