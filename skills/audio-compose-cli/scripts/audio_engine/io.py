"""Audio I/O (SoundFile + FFmpeg pipe fallback) and explicit SoXR resampling."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr

from .model import AudioBuffer, ValidationError

NATIVE_READ_EXTS = {".wav", ".flac", ".ogg", ".aif", ".aiff", ".caf"}
NATIVE_WRITE_EXTS = {".wav", ".flac", ".ogg"}
VALID_SUBTYPES = {"FLOAT", "DOUBLE", "PCM_24", "PCM_16", "PCM_32"}


def expected_resampled_frames(src_frames: int, src_sr: int, target_sr: int) -> int:
    """Canonical deterministic output frame count for resample_audio (exact parity with timeline validate)."""
    if src_frames <= 0:
        return 0
    if int(src_sr) == int(target_sr):
        return int(src_frames)
    return max(1, int(round(int(src_frames) * float(target_sr) / float(src_sr))))


def resample_audio(buf: AudioBuffer, target_sr: int, *, quality: str = "VHQ") -> AudioBuffer:
    """Explicit high-quality resampling using libsoxr with exact deterministic output frame count."""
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
    target_len = expected_resampled_frames(buf.frames, buf.sample_rate, target_sr)
    if resampled.shape[0] > target_len:
        resampled = resampled[:target_len].copy()
    elif resampled.shape[0] < target_len:
        pad_n = target_len - resampled.shape[0]
        if resampled.shape[0] == 0:
            fill = np.mean(buf.samples.astype(np.float64), axis=0, keepdims=True).astype(np.float32)
            resampled = np.repeat(fill, target_len, axis=0)
        else:
            resampled = np.pad(resampled, ((0, pad_n), (0, 0)), mode="edge")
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


def probe_audio_header(path: Path | str) -> dict[str, Any]:
    """Read basic stream header metadata without decoding full PCM."""
    p = Path(path)
    if not p.exists():
        raise ValidationError(f"Input audio file not found: {p}")
    if p.suffix.lower() in NATIVE_READ_EXTS:
        try:
            info = sf.info(str(p))
            return {
                "sample_rate": int(info.samplerate),
                "channels": int(info.channels),
                "frames": int(info.frames),
                "duration_s": float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0,
                "format": info.format,
                "subtype": info.subtype,
                "seekable": True,
                "frames_estimated": False,
            }
        except Exception:
            pass
    # Probe via ffprobe without full PCM decode
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        cmd = [
            ffprobe,
            "-v", "warning",
            "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate,channels,codec_name,duration,duration_ts,time_base,nb_frames",
            "-show_entries", "format=duration",
            "-of", "json",
            str(p),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if res.returncode == 0:
            j = json.loads(res.stdout)
            streams = j.get("streams") or []
            if streams:
                st = streams[0]
                sr = int(st["sample_rate"])
                ch = int(st["channels"])
                codec_name = str(st.get("codec_name", "unknown"))
                stream_dur = st.get("duration")
                fmt_dur = (j.get("format") or {}).get("duration")
                dur_str = stream_dur or fmt_dur
                dur = float(dur_str) if dur_str is not None else 0.0
                nb = st.get("nb_frames")
                dur_ts = st.get("duration_ts")
                tb = str(st.get("time_base", ""))
                bitrate_estimated = "estimating duration from bitrate" in (res.stderr or "").lower()
                # nb_frames on compressed codecs (AAC/MP3/Opus) is codec packet count, NOT PCM sample frames.
                if codec_name.lower().startswith("pcm_") and nb is not None and str(nb).isdigit() and int(nb) > 0:
                    frames = int(nb)
                    frames_estimated = False
                elif tb == f"1/{sr}" and dur_ts is not None and str(dur_ts).isdigit() and int(dur_ts) > 0 and not bitrate_estimated:
                    frames = int(dur_ts)
                    frames_estimated = False
                elif dur > 0.0:
                    frames = int(round(dur * sr))
                    frames_estimated = bool(bitrate_estimated or (stream_dur is None))
                else:
                    frames = 0
                    frames_estimated = True
                if frames > 0:
                    return {
                        "sample_rate": sr,
                        "channels": ch,
                        "frames": frames,
                        "duration_s": frames / float(sr),
                        "format": codec_name,
                        "subtype": "FLOAT",
                        "seekable": False,
                        "frames_estimated": frames_estimated,
                    }
    raise ValidationError(f"Unable to probe non-native audio header without ffprobe: {p}")


def load_audio_range(
    path: Path | str,
    *,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Bounded range load [start_frame, end_frame) using seekable I/O when available."""
    p = Path(path)
    if not p.exists():
        raise ValidationError(f"Input audio file not found: {p}")
    if isinstance(start_frame, bool) or not isinstance(start_frame, int):
        raise ValidationError(f"start_frame must be an integer, got {start_frame!r}")
    if end_frame is not None and (isinstance(end_frame, bool) or not isinstance(end_frame, int)):
        raise ValidationError(f"end_frame must be an integer or None, got {end_frame!r}")
    f0 = int(start_frame)
    if f0 < 0:
        raise ValidationError(f"start_frame must be >= 0, got {f0}")

    if p.suffix.lower() in NATIVE_READ_EXTS:
        opened_native = False
        try:
            info = sf.info(str(p))
            total = int(info.frames)
            f1 = total if end_frame is None else int(end_frame)
            if f0 >= f1 or f1 > total:
                raise ValidationError(f"Invalid frame range [{f0}, {f1}) for {total} total frames")
            expected_len = f1 - f0
            with sf.SoundFile(str(p), "r") as f:
                opened_native = True
                pos = f.seek(f0)
                if pos != f0:
                    raise ValidationError(f"Seek mismatch on {p}: requested frame {f0}, landed at {pos}")
                data = f.read(expected_len, dtype="float32", always_2d=True)
            if len(data) != expected_len:
                raise ValidationError(
                    f"Short read on {p}: requested {expected_len} frames [{f0}, {f1}), got {len(data)}"
                )
            buf = AudioBuffer(
                samples=data,
                sample_rate=int(info.samplerate),
                metadata={
                    "source_path": str(p),
                    "decoder": "soundfile_range",
                    "format": info.format,
                    "subtype": info.subtype,
                    "source_total_frames": total,
                },
            )
            return buf, {
                "start_frame": f0,
                "end_frame": f1,
                "source_total_frames": total,
                "start_s": f0 / float(info.samplerate),
                "end_s": f1 / float(info.samplerate),
                "bounded_io": True,
            }
        except ValidationError:
            raise
        except Exception as exc:
            if opened_native:
                raise ValidationError(f"Native bounded read failed for {p}: {exc}") from exc

    # Bounded streaming slice via FFmpeg pipe (never allocates full decoded PCM buffer in RAM)
    hdr = probe_audio_header(p)
    sr = int(hdr["sample_rate"])
    ch = int(hdr["channels"])
    est_total = int(hdr["frames"])
    if end_frame is not None and f0 >= int(end_frame):
        raise ValidationError(f"Invalid frame range [{f0}, {end_frame}) for {p}")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValidationError(f"ffmpeg is required to read non-native format range: {p}")

    d_cmd = [
        ffmpeg,
        "-nostdin",
        "-v", "error",
        "-i", str(p),
        "-map", "0:a:0",
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", str(ch),
        "-ar", str(sr),
        "pipe:1",
    ]
    frame_bytes = 4 * ch
    chunk_bytes = 65536 * frame_bytes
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

    chunks: list[np.ndarray] = []
    leftover = b""
    seen = 0
    stopped_early = False
    try:
        while True:
            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break
            buf_bytes = leftover + raw
            rem = len(buf_bytes) % frame_bytes
            if rem:
                leftover = buf_bytes[-rem:]
                buf_bytes = buf_bytes[:-rem]
            else:
                leftover = b""
            if not buf_bytes:
                continue
            arr = np.frombuffer(buf_bytes, dtype="<f4").reshape((-1, ch))
            blk_start = seen
            blk_end = seen + len(arr)
            seen = blk_end

            lo = max(f0, blk_start)
            hi = blk_end if end_frame is None else min(int(end_frame), blk_end)
            if hi > lo:
                chunks.append(arr[lo - blk_start : hi - blk_start].copy())
            if end_frame is not None and seen >= int(end_frame):
                stopped_early = True
                break
    finally:
        if stopped_early and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        elif proc.poll() is None:
            proc.kill()
            proc.wait()
        t_err.join(timeout=2)

    if not stopped_early:
        if leftover:
            raise ValidationError(f"FFmpeg range decode returned truncated trailing sample bytes ({len(leftover)} B) for {p}")
        if proc.returncode != 0:
            err_msg = b"".join(err_chunks).decode("utf-8", "replace").strip()
            raise ValidationError(f"FFmpeg range decode failed for {p}: {err_msg}")

    out_samples = np.vstack(chunks) if chunks else np.zeros((0, ch), dtype=np.float32)
    f1 = seen if end_frame is None else int(end_frame)
    if end_frame is not None and len(out_samples) != (f1 - f0):
        raise ValidationError(
            f"Short read on {p}: requested {f1 - f0} frames [{f0}, {f1}), got {len(out_samples)} (decoded total={seen})"
        )
    if len(out_samples) == 0:
        raise ValidationError(f"Invalid frame range [{f0}, {f1}) for {seen} total frames")

    sub = AudioBuffer(
        samples=out_samples,
        sample_rate=sr,
        metadata={
            "source_path": str(p),
            "decoder": "ffmpeg_pipe_range",
            "codec": hdr.get("format", "unknown"),
            "source_total_frames": seen if not stopped_early else max(est_total, seen),
        },
    )
    return sub, {
        "start_frame": f0,
        "end_frame": f1,
        "source_total_frames": seen if not stopped_early else max(est_total, seen),
        "start_s": f0 / float(sr),
        "end_s": f1 / float(sr),
        "bounded_io": True,
    }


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
