"""Declarative JSON v1 multitrack timeline engine: validation, effects, automation, mixing, and rendering."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import analyze_buffer
from .dynamics import compress_stereo_linked, limit_true_peak, match_rms, normalize_lufs
from .editing import apply_fade, apply_gain
from .ffmpeg import rubberband_transform
from .filters import (
    apply_match_eq,
    dynamic_deesser,
    extract_spectral_fingerprint,
    highpass_filter,
    lowpass_filter,
    parametric_eq,
    spectral_denoise,
)
from .io import load_audio
from .model import AudioBuffer, SCHEMA_VERSION, ValidationError, db_to_linear, sec_to_frames, sha256_file
from .spatial import apply_balance, apply_ild, apply_itd, apply_pan, apply_stereo_width, swap_channels

ALLOWED_TOP_KEYS = {"schema_version", "project", "sources", "tracks", "master", "qa", "chapters", "external_files"}
ALLOWED_PROJECT_KEYS = {"sample_rate", "channels", "allow_resample", "mono_to_stereo"}
ALLOWED_TRACK_KEYS = {"id", "gain_db", "mute", "pan", "clips", "effects", "automation"}
ALLOWED_CLIP_KEYS = {
    "source",
    "at_s",
    "in_s",
    "out_s",
    "fade_in_s",
    "fade_out_s",
    "fade_curve",
    "gain_db",
    "loop_to_s",
    "effects",
}
ALLOWED_MASTER_KEYS = {"effects", "format", "subtype", "bitrate", "dither", "seed"}
ALLOWED_QA_KEYS = {
    "max_true_peak_dbtp",
    "max_clipped_samples",
    "require_finite",
    "min_lufs",
    "max_lufs",
    "min_ild_db",
    "max_ild_db",
}
ALLOWED_EFFECT_TYPES = {
    "gain",
    "highpass",
    "lowpass",
    "eq",
    "match_eq",
    "denoise",
    "deess",
    "compress",
    "limit",
    "normalize",
    "match_rms",
    "swap",
    "balance",
    "pan",
    "width",
    "ild",
    "itd",
    "time",
}
STEREO_ONLY_EFFECTS = {"swap", "balance", "width", "ild", "itd"}


def load_recipe_file(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ValidationError(f"Recipe file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ValidationError("PyYAML is required to load .yaml/.yml recipes (pip install PyYAML)") from exc
        data = yaml.safe_load(text)
    else:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"Invalid JSON in recipe {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError("Recipe must be a JSON/YAML object")
    # Support replaying from a previous command report that wraps its recipe under "recipe"
    if "recipe" in data and isinstance(data["recipe"], dict) and "tracks" not in data:
        return dict(data["recipe"])
    return data


def _check_unknown_keys(obj: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = set(obj.keys()) - allowed
    if unknown:
        raise ValidationError(f"Unknown keys in {context}: {sorted(unknown)}")


def apply_single_effect(
    buf: AudioBuffer,
    effect: dict[str, Any],
    *,
    base_dir: Path | None = None,
) -> tuple[AudioBuffer, dict[str, Any]]:
    if not isinstance(effect, dict) or "type" not in effect:
        raise ValidationError("Each effect must be an object with a 'type' field")
    etype = str(effect["type"]).lower()
    params = {k: v for k, v in effect.items() if k != "type"}

    if etype == "gain":
        return apply_gain(buf, float(params["gain_db"]), start_s=params.get("start_s"), end_s=params.get("end_s"))
    if etype == "highpass":
        return highpass_filter(
            buf,
            float(params["cutoff_hz"]),
            order=int(params.get("order", 4)),
            zero_phase=bool(params.get("zero_phase", False)),
        )
    if etype == "lowpass":
        return lowpass_filter(
            buf,
            float(params["cutoff_hz"]),
            order=int(params.get("order", 4)),
            zero_phase=bool(params.get("zero_phase", False)),
        )
    if etype == "eq":
        return parametric_eq(
            buf,
            frequency_hz=float(params["frequency_hz"]),
            gain_db=float(params["gain_db"]),
            q=float(params.get("q", 1.0)),
            filter_type=str(params.get("filter_type", "peaking")),
        )
    if etype == "match_eq":
        ref_fp = params.get("reference_fingerprint")
        if ref_fp is None:
            ref_path = params.get("reference_path")
            if not ref_path:
                raise ValidationError("match_eq requires 'reference_fingerprint' or 'reference_path'")
            rp = Path(ref_path)
            if not rp.is_absolute() and base_dir is not None:
                rp = base_dir / rp
            if rp.suffix.lower() == ".json":
                ref_fp = json.loads(rp.read_text(encoding="utf-8"))
                if "fingerprint" in ref_fp:
                    ref_fp = ref_fp["fingerprint"]
            else:
                rbuf = load_audio(rp, target_sr=buf.sample_rate, allow_resample=True)
                ref_fp = extract_spectral_fingerprint(rbuf)
        return apply_match_eq(
            buf,
            ref_fp,
            strength=float(params.get("strength", 0.75)),
            max_gain_db=float(params.get("max_gain_db", 6.0)),
            min_freq_hz=float(params.get("min_freq_hz", 60.0)),
            max_freq_hz=float(params.get("max_freq_hz", 16000.0)),
            fir_taps=int(params.get("fir_taps", 1025)),
        )
    if etype == "denoise":
        nbuf = None
        if params.get("noise_path"):
            npth = Path(params["noise_path"])
            if not npth.is_absolute() and base_dir is not None:
                npth = base_dir / npth
            nbuf = load_audio(npth, target_sr=buf.sample_rate, allow_resample=False)
        return spectral_denoise(
            buf,
            noise_buf=nbuf,
            noise_start_s=params.get("noise_start_s"),
            noise_end_s=params.get("noise_end_s"),
            prop_decrease=float(params.get("prop_decrease", 0.70)),
            threshold_sigma=float(params.get("threshold_sigma", 1.5)),
            protect_above_hz=params.get("protect_above_hz"),
        )
    if etype == "deess":
        return dynamic_deesser(
            buf,
            low_hz=float(params.get("low_hz", 4500.0)),
            high_hz=float(params.get("high_hz", 9500.0)),
            threshold_db=float(params.get("threshold_db", -24.0)),
            ratio=float(params.get("ratio", 4.0)),
            max_reduction_db=float(params.get("max_reduction_db", 6.0)),
        )
    if etype == "compress":
        return compress_stereo_linked(
            buf,
            threshold_db=float(params.get("threshold_db", -20.0)),
            ratio=float(params.get("ratio", 3.0)),
            knee_db=float(params.get("knee_db", 6.0)),
            attack_ms=float(params.get("attack_ms", 10.0)),
            release_ms=float(params.get("release_ms", 120.0)),
            makeup_db=float(params.get("makeup_db", 0.0)),
        )
    if etype == "limit":
        return limit_true_peak(
            buf,
            ceiling_dbtp=float(params.get("ceiling_dbtp", -1.0)),
            lookahead_ms=float(params.get("lookahead_ms", 5.0)),
            release_ms=float(params.get("release_ms", 60.0)),
        )
    if etype == "normalize":
        return normalize_lufs(
            buf,
            target_lufs=float(params.get("target_lufs", -23.0)),
            max_true_peak_dbtp=float(params.get("max_true_peak_dbtp", -1.0)),
            clamp_to_peak=bool(params.get("clamp_to_peak", True)),
        )
    if etype == "match_rms":
        return match_rms(
            buf,
            target_rms_dbfs=float(params.get("target_rms_dbfs", -28.0)),
            max_true_peak_dbtp=float(params.get("max_true_peak_dbtp", -1.0)),
            clamp_to_peak=bool(params.get("clamp_to_peak", True)),
        )
    if etype == "swap":
        return swap_channels(buf)
    if etype == "balance":
        return apply_balance(buf, left_db=float(params.get("left_db", 0.0)), right_db=float(params.get("right_db", 0.0)))
    if etype == "pan":
        return apply_pan(buf, float(params["pan"]), law=str(params.get("law", "constant_power")))
    if etype == "width":
        return apply_stereo_width(buf, float(params["width"]))
    if etype == "ild":
        return apply_ild(
            buf,
            float(params["ild_db"]),
            mode=str(params.get("mode", "delta")),
            preserve_energy=bool(params.get("preserve_energy", True)),
        )
    if etype == "itd":
        return apply_itd(buf, float(params["itd_ms"]))
    if etype == "time":
        ch_mode = str(params.get("channels", "auto"))
        formant = str(params.get("formant", "preserved"))
        out = rubberband_transform(
            buf,
            tempo=float(params.get("tempo", 1.0)),
            pitch_semitones=float(params.get("pitch_semitones", 0.0)),
            formant=formant,
            channels=ch_mode,
        )
        return out, {
            "tempo": float(params.get("tempo", 1.0)),
            "pitch_semitones": float(params.get("pitch_semitones", 0.0)),
            "formant": formant,
            "channels_requested": ch_mode,
            "channels_resolved": out.metadata.get("channels_resolved", ch_mode),
        }
    raise ValidationError(f"Unknown effect type: {etype!r}")


def apply_effect_chain(
    buf: AudioBuffer,
    effects: list[dict[str, Any]],
    *,
    base_dir: Path | None = None,
) -> tuple[AudioBuffer, list[dict[str, Any]]]:
    cur = buf
    log: list[dict[str, Any]] = []
    for eff in effects:
        cur, meta = apply_single_effect(cur, eff, base_dir=base_dir)
        log.append({"type": eff["type"], **meta})
    return cur, log


_REQUIRED_EFFECT_NUMBERS: dict[str, tuple[str, ...]] = {
    "gain": ("gain_db",),
    "highpass": ("cutoff_hz",),
    "lowpass": ("cutoff_hz",),
    "eq": ("frequency_hz", "gain_db"),
    "pan": ("pan",),
    "width": ("width",),
    "ild": ("ild_db",),
    "itd": ("itd_ms",),
    "match_rms": ("target_rms_dbfs",),
}


def _probe_source_header(path: Path) -> tuple[int, int]:
    """Read (sample_rate, channels) from audio header without full PCM decode."""
    import soundfile as sf
    try:
        info = sf.info(str(path))
        return int(info.samplerate), int(info.channels)
    except Exception:
        from .ffmpeg import ffprobe_media
        data = ffprobe_media(path)
        for s in data.get("streams") or []:
            if s.get("codec_type") == "audio":
                return int(s["sample_rate"]), int(s["channels"])
        raise ValidationError(f"No readable audio stream found in source: {path}")


def _validate_and_resolve_effects(
    effects: list[Any],
    *,
    context: str,
    channels: int,
    cwd: Path,
    external_files: dict[str, dict[str, Any]],
    expected_ext_hashes: dict[str, str],
) -> list[dict[str, Any]]:
    if not isinstance(effects, list):
        raise ValidationError(f"{context} must be a list")
    out: list[dict[str, Any]] = []
    for idx, eff in enumerate(effects):
        if not isinstance(eff, dict) or "type" not in eff:
            raise ValidationError(f"{context}[{idx}] must be an object with 'type'")
        etype = str(eff["type"]).lower()
        if etype not in ALLOWED_EFFECT_TYPES:
            raise ValidationError(f"Unknown effect type {eff['type']!r} in {context}[{idx}]")
        if channels != 2 and (etype in STEREO_ONLY_EFFECTS or etype == "pan"):
            raise ValidationError(
                f"Effect {etype!r} in {context}[{idx}] is incompatible with {channels}-channel project"
            )
        for req_key in _REQUIRED_EFFECT_NUMBERS.get(etype, ()):
            if req_key not in eff or eff[req_key] is None or isinstance(eff[req_key], bool):
                raise ValidationError(f"Effect {etype!r} in {context}[{idx}] missing required numeric field {req_key!r}")
            if not math.isfinite(float(eff[req_key])):
                raise ValidationError(f"Effect {etype!r} in {context}[{idx}].{req_key} must be finite")
        if etype == "match_eq" and not eff.get("reference_fingerprint") and not eff.get("reference_path"):
            raise ValidationError(
                f"Effect 'match_eq' in {context}[{idx}] requires 'reference_fingerprint' or 'reference_path'"
            )
        if etype == "time":
            ch_mode = str(eff.get("channels", "auto"))
            if ch_mode not in {"auto", "apart", "together"}:
                raise ValidationError(
                    f"Effect 'time' in {context}[{idx}].channels must be one of ['apart', 'auto', 'together'], got {ch_mode!r}"
                )
            formant_mode = str(eff.get("formant", "preserved"))
            if formant_mode not in {"preserved", "shifted"}:
                raise ValidationError(
                    f"Effect 'time' in {context}[{idx}].formant must be one of ['preserved', 'shifted'], got {formant_mode!r}"
                )
        norm_eff = dict(eff)
        norm_eff["type"] = etype
        for path_key in ("noise_path", "reference_path"):
            if norm_eff.get(path_key):
                rp = Path(str(norm_eff[path_key]))
                if not rp.is_absolute():
                    rp = (cwd / rp).resolve()
                if not rp.exists():
                    raise ValidationError(f"{context}[{idx}].{path_key} file not found: {rp}")
                rp_str = rp.as_posix()
                actual_sha = sha256_file(rp)
                prev_sha = expected_ext_hashes.get(rp_str)
                if prev_sha and actual_sha != prev_sha:
                    raise ValidationError(
                        f"External effect file {rp_str} SHA-256 mismatch: expected {prev_sha[:12]}..., got {actual_sha[:12]}..."
                    )
                external_files[rp_str] = {"path": rp_str, "sha256": actual_sha, "role": f"{context}[{idx}].{path_key}"}
                norm_eff[path_key] = rp_str
        out.append(norm_eff)
    return out


def validate_recipe(recipe: dict[str, Any], *, base_dir: Path | None = None) -> dict[str, Any]:
    """Validate and resolve a timeline recipe without rendering audio."""
    if not isinstance(recipe, dict):
        raise ValidationError("Recipe must be a dict")
    _check_unknown_keys(recipe, ALLOWED_TOP_KEYS, "recipe")

    sv = int(recipe.get("schema_version", SCHEMA_VERSION))
    if sv != SCHEMA_VERSION:
        raise ValidationError(f"Unsupported schema_version {sv}; expected {SCHEMA_VERSION}")

    proj = recipe.get("project") or {}
    if not isinstance(proj, dict):
        raise ValidationError("'project' must be an object")
    _check_unknown_keys(proj, ALLOWED_PROJECT_KEYS, "project")
    sr = int(proj.get("sample_rate", 48000))
    ch = int(proj.get("channels", 2))
    allow_resample = bool(proj.get("allow_resample", False))
    mono_to_stereo = str(proj.get("mono_to_stereo", "duplicate"))
    if sr <= 0 or ch not in (1, 2):
        raise ValidationError(f"Invalid project format: sample_rate={sr}, channels={ch}")

    sources = recipe.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise ValidationError("'sources' must be a non-empty object mapping source_id -> {path}")

    cwd = base_dir or Path.cwd()
    resolved_sources: dict[str, dict[str, Any]] = {}
    for sid, sdef in sources.items():
        if isinstance(sdef, str):
            raw_path = sdef
            expected_sha = None
        elif isinstance(sdef, dict) and "path" in sdef:
            raw_path = str(sdef["path"])
            expected_sha = sdef.get("sha256")
        else:
            raise ValidationError(f"Source {sid!r} must be a path string or object with 'path'")
        sp = Path(raw_path)
        if not sp.is_absolute():
            sp = (cwd / sp).resolve()
        if not sp.exists():
            raise ValidationError(f"Source {sid!r} file not found: {sp}")
        actual_sha = sha256_file(sp)
        if expected_sha and actual_sha != expected_sha:
            raise ValidationError(
                f"Source {sid!r} SHA-256 mismatch (file changed since recipe was created): "
                f"expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
            )
        src_sr, src_ch = _probe_source_header(sp)
        if src_sr != sr and not allow_resample:
            raise ValidationError(
                f"Source {sid!r} sample rate ({src_sr} Hz) != project sample_rate ({sr} Hz); set project.allow_resample=true"
            )
        if src_ch != ch and not (src_ch == 1 and ch == 2):
            raise ValidationError(
                f"Source {sid!r} has {src_ch} channel(s), incompatible with {ch}-channel project (silent downmix refused)"
            )
        resolved_sources[sid] = {"path": sp.as_posix(), "sha256": actual_sha}

    prev_ext = recipe.get("external_files") or {}
    expected_ext_hashes: dict[str, str] = {}
    if isinstance(prev_ext, dict):
        for k, v in prev_ext.items():
            if isinstance(v, dict) and v.get("sha256"):
                expected_ext_hashes[str(v.get("path", k))] = str(v["sha256"])
    external_files: dict[str, dict[str, Any]] = {}

    tracks = recipe.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        raise ValidationError("'tracks' must be a non-empty list")

    seen_ids: set[str] = set()
    resolved_tracks: list[dict[str, Any]] = []
    for t_idx, trk in enumerate(tracks):
        if not isinstance(trk, dict):
            raise ValidationError(f"Track #{t_idx} must be an object")
        _check_unknown_keys(trk, ALLOWED_TRACK_KEYS, f"track[{t_idx}]")
        tid = str(trk.get("id", f"track_{t_idx}"))
        if tid in seen_ids:
            raise ValidationError(f"Duplicate track id: {tid!r}")
        seen_ids.add(tid)
        if trk.get("pan") is not None and ch != 2:
            raise ValidationError(f"Track {tid!r} pan requires a 2-channel stereo project (got {ch}ch)")
        clips = trk.get("clips") or []
        if not isinstance(clips, list):
            raise ValidationError(f"Track {tid!r} 'clips' must be a list")
        resolved_clips: list[dict[str, Any]] = []
        for c_idx, clip in enumerate(clips):
            if not isinstance(clip, dict):
                raise ValidationError(f"Track {tid!r} clip #{c_idx} must be an object")
            _check_unknown_keys(clip, ALLOWED_CLIP_KEYS, f"track[{tid}].clips[{c_idx}]")
            src_id = clip.get("source")
            if src_id not in resolved_sources:
                raise ValidationError(f"Track {tid!r} clip #{c_idx} references unknown source {src_id!r}")
            at_s = float(clip.get("at_s", 0.0))
            in_s = float(clip.get("in_s", 0.0))
            out_s = clip.get("out_s")
            fin_s = float(clip.get("fade_in_s", 0.0))
            fout_s = float(clip.get("fade_out_s", 0.0))
            if not (math.isfinite(at_s) and math.isfinite(in_s) and math.isfinite(fin_s) and math.isfinite(fout_s)):
                raise ValidationError(f"Track {tid!r} clip #{c_idx} has non-finite timing values")
            if at_s < 0.0 or in_s < 0.0:
                raise ValidationError(f"Track {tid!r} clip #{c_idx} has negative at_s or in_s")
            if fin_s < 0.0 or fout_s < 0.0:
                raise ValidationError(f"Track {tid!r} clip #{c_idx} fade_in_s and fade_out_s must be non-negative")
            if out_s is not None:
                out_f_val = float(out_s)
                if not math.isfinite(out_f_val) or out_f_val <= in_s:
                    raise ValidationError(f"Track {tid!r} clip #{c_idx} out_s must be finite and > in_s")
            if clip.get("loop_to_s") is not None:
                lt_val = float(clip["loop_to_s"])
                if not math.isfinite(lt_val) or lt_val <= at_s:
                    raise ValidationError(f"Track {tid!r} clip #{c_idx} loop_to_s must be finite and strictly greater than at_s")
            rc = dict(clip)
            if rc.get("effects"):
                rc["effects"] = _validate_and_resolve_effects(
                    rc["effects"],
                    context=f"track[{tid}].clips[{c_idx}].effects",
                    channels=ch,
                    cwd=cwd,
                    external_files=external_files,
                    expected_ext_hashes=expected_ext_hashes,
                )
            resolved_clips.append(rc)

        auto = trk.get("automation") or []
        if not isinstance(auto, list):
            raise ValidationError(f"Track {tid!r} 'automation' must be a list")
        prev_t = -1.0
        for pt in auto:
            if not isinstance(pt, dict) or "at_s" not in pt or "gain_db" not in pt:
                raise ValidationError(f"Track {tid!r} automation point must have 'at_s' and 'gain_db'")
            t_val = float(pt["at_s"])
            g_val = float(pt["gain_db"])
            if not (math.isfinite(t_val) and math.isfinite(g_val)):
                raise ValidationError(f"Track {tid!r} automation point has non-finite values")
            if t_val < prev_t:
                raise ValidationError(f"Track {tid!r} automation points must be sorted by at_s")
            prev_t = t_val

        rt = dict(trk)
        rt["id"] = tid
        rt["clips"] = resolved_clips
        if rt.get("effects"):
            rt["effects"] = _validate_and_resolve_effects(
                rt["effects"],
                context=f"track[{tid}].effects",
                channels=ch,
                cwd=cwd,
                external_files=external_files,
                expected_ext_hashes=expected_ext_hashes,
            )
        resolved_tracks.append(rt)

    master = recipe.get("master") or {}
    if not isinstance(master, dict):
        raise ValidationError("'master' must be an object")
    _check_unknown_keys(master, ALLOWED_MASTER_KEYS, "master")
    master_effects = _validate_and_resolve_effects(
        list(master.get("effects") or []),
        context="master.effects",
        channels=ch,
        cwd=cwd,
        external_files=external_files,
        expected_ext_hashes=expected_ext_hashes,
    )

    qa = recipe.get("qa") or {}
    if not isinstance(qa, dict):
        raise ValidationError("'qa' must be an object")
    _check_unknown_keys(qa, ALLOWED_QA_KEYS, "qa")
    for qk, qv in qa.items():
        if qk == "require_finite" or qv is None:
            continue
        if isinstance(qv, bool) or not math.isfinite(float(qv)):
            raise ValidationError(f"QA rule {qk!r} must be a finite number, got {qv!r}")

    return {
        "schema_version": sv,
        "project": {
            "sample_rate": sr,
            "channels": ch,
            "allow_resample": allow_resample,
            "mono_to_stereo": mono_to_stereo,
        },
        "sources": resolved_sources,
        "external_files": external_files,
        "tracks": resolved_tracks,
        "master": {
            "effects": master_effects,
            "format": str(master.get("format", "wav")),
            "subtype": str(master.get("subtype", "FLOAT")),
            "bitrate": str(master.get("bitrate", "256k")),
            "dither": str(master.get("dither", "none")),
            "seed": int(master.get("seed", 0)),
        },
        "qa": dict(qa),
        "chapters": list(recipe.get("chapters") or []),
    }


def _apply_db_automation(track_arr: np.ndarray, sample_rate: int, points: list[dict[str, Any]]) -> None:
    if not points or track_arr.shape[0] == 0:
        return
    n = track_arr.shape[0]
    xs = np.array([sec_to_frames(float(p["at_s"]), sample_rate) for p in points], dtype=np.float64)
    ys = np.array([float(p["gain_db"]) for p in points], dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    gain_db_curve = np.interp(idx, xs, ys, left=ys[0], right=ys[-1])
    gain_lin = np.power(10.0, gain_db_curve / 20.0)[:, np.newaxis]
    track_arr *= gain_lin


def render_timeline(
    recipe: dict[str, Any],
    *,
    base_dir: Path | None = None,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Render a validated JSON v1 multitrack timeline in float64 precision."""
    resolved = validate_recipe(recipe, base_dir=base_dir)
    proj = resolved["project"]
    sr = proj["sample_rate"]
    ch = proj["channels"]
    allow_resample = proj["allow_resample"]
    mono_to_stereo = proj["mono_to_stereo"]

    # Decode all sources once
    loaded_sources: dict[str, AudioBuffer] = {}
    source_metrics: dict[str, dict[str, Any]] = {}
    for sid, sinfo in resolved["sources"].items():
        sbuf = load_audio(
            sinfo["path"],
            target_sr=sr,
            allow_resample=allow_resample,
            target_channels=ch,
            mono_to_stereo=mono_to_stereo,
        )
        loaded_sources[sid] = sbuf
        source_metrics[sid] = {
            "sample_rate": sbuf.sample_rate,
            "channels": sbuf.channels,
            "frames": sbuf.frames,
            "duration_s": round(sbuf.duration_s, 6),
        }

    # First pass: render individual clips and compute initial timeline length
    rendered_tracks: list[tuple[dict[str, Any], list[tuple[int, AudioBuffer, dict[str, Any]]]]] = []
    collected_warnings: list[str] = []
    total_frames = 0
    for trk in resolved["tracks"]:
        if trk.get("mute", False):
            continue
        clip_items: list[tuple[int, AudioBuffer, dict[str, Any]]] = []
        for clip in trk.get("clips") or []:
            src = loaded_sources[clip["source"]]
            in_f = sec_to_frames(float(clip.get("in_s", 0.0)), sr)
            out_f = src.frames if clip.get("out_s") is None else sec_to_frames(float(clip["out_s"]), sr)
            if in_f < 0 or out_f > src.frames or in_f >= out_f:
                raise ValidationError(
                    f"Clip range [{in_f}, {out_f}) out of bounds for source {clip['source']!r} ({src.frames} frames)"
                )
            cbuf = AudioBuffer(samples=src.samples[in_f:out_f].copy(), sample_rate=sr)

            # Optional clip loop/trim to exact end time (useful for room-tone beds)
            loop_to_s = clip.get("loop_to_s")
            at_f = sec_to_frames(float(clip.get("at_s", 0.0)), sr)
            if loop_to_s is not None:
                target_end_f = sec_to_frames(float(loop_to_s), sr)
                need_f = max(0, target_end_f - at_f)
                if need_f <= 0:
                    raise ValidationError(f"Clip loop_to_s ({loop_to_s}) must be after at_s")
                if need_f > cbuf.frames and cbuf.frames > 0:
                    reps = int(math.ceil(need_f / cbuf.frames))
                    tiled = np.tile(cbuf.samples, (reps, 1))[:need_f]
                    cbuf = AudioBuffer(samples=tiled, sample_rate=sr)
                elif need_f < cbuf.frames:
                    cbuf = AudioBuffer(samples=cbuf.samples[:need_f].copy(), sample_rate=sr)

            if clip.get("effects"):
                cbuf, clog = apply_effect_chain(cbuf, clip["effects"], base_dir=base_dir)
                for item in clog:
                    collected_warnings.extend(item.get("warnings") or [])
            if clip.get("gain_db"):
                cbuf, _ = apply_gain(cbuf, float(clip["gain_db"]))
            fin = float(clip.get("fade_in_s", 0.0))
            fout = float(clip.get("fade_out_s", 0.0))
            if fin > 0.0 or fout > 0.0:
                cbuf, _ = apply_fade(
                    cbuf,
                    fade_in_s=fin,
                    fade_out_s=fout,
                    curve=str(clip.get("fade_curve", "equal_power")),
                )

            end_f = at_f + cbuf.frames
            total_frames = max(total_frames, end_f)
            clip_items.append((at_f, cbuf, {
                "source": clip["source"],
                "at_frame": at_f,
                "end_frame": end_f,
                "in_frame": in_f,
                "out_frame": out_f,
            }))
        rendered_tracks.append((trk, clip_items))

    if total_frames == 0:
        raise ValidationError("Timeline has zero active frames to render")

    # Second pass: allocate each track strictly to its own clip span before applying track effects
    track_arrays: list[np.ndarray] = []
    track_summaries: list[dict[str, Any]] = []
    for trk, clip_items in rendered_tracks:
        if not clip_items:
            continue
        track_frames = max(at_f + cbuf.frames for at_f, cbuf, _ in clip_items)
        t_arr = np.zeros((track_frames, ch), dtype=np.float64)
        placements: list[dict[str, Any]] = []
        for at_f, cbuf, pinfo in clip_items:
            t_arr[at_f : at_f + cbuf.frames] += cbuf.samples.astype(np.float64)
            placements.append(pinfo)

        t_buf = AudioBuffer(samples=t_arr.astype(np.float32), sample_rate=sr)
        if trk.get("effects"):
            t_buf, tlog = apply_effect_chain(t_buf, trk["effects"], base_dir=base_dir)
            for item in tlog:
                collected_warnings.extend(item.get("warnings") or [])
        if trk.get("pan") is not None:
            t_buf, _ = apply_pan(t_buf, float(trk["pan"]))
        if t_buf.channels != ch:
            raise ValidationError(
                f"Track {trk.get('id')!r} produced {t_buf.channels} channels, expected {ch}"
            )

        t64 = t_buf.samples.astype(np.float64)
        if trk.get("automation"):
            _apply_db_automation(t64, sr, trk["automation"])
        if trk.get("gain_db"):
            t64 *= db_to_linear(float(trk["gain_db"]))

        track_arrays.append(t64)
        track_summaries.append({
            "id": trk.get("id"),
            "gain_db": float(trk.get("gain_db", 0.0)),
            "rendered_frames": int(t64.shape[0]),
            "clips_rendered": placements,
        })

    bus_frames = max(arr.shape[0] for arr in track_arrays)
    master_bus = np.zeros((bus_frames, ch), dtype=np.float64)
    for t64 in track_arrays:
        master_bus[: t64.shape[0]] += t64

    pre_master_buf = AudioBuffer(samples=master_bus.astype(np.float32), sample_rate=sr)
    pre_master_metrics = analyze_buffer(pre_master_buf, include_bands=False)

    final_buf = pre_master_buf
    master_effects_log: list[dict[str, Any]] = []
    if resolved["master"]["effects"]:
        final_buf, master_effects_log = apply_effect_chain(
            final_buf,
            resolved["master"]["effects"],
            base_dir=base_dir,
        )
        for item in master_effects_log:
            collected_warnings.extend(item.get("warnings") or [])

    return final_buf, {
        "resolved_recipe": resolved,
        "sources_summary": source_metrics,
        "tracks_summary": track_summaries,
        "pre_master_metrics": pre_master_metrics,
        "master_effects": master_effects_log,
        "warnings": collected_warnings,
    }
