"""Declarative JSON v1 multitrack timeline engine: validation, effects, automation, mixing, and rendering."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import analyze_buffer
from .dynamics import apply_sidechain_duck, compress_stereo_linked, limit_true_peak, match_rms, normalize_lufs
from .editing import apply_fade, apply_gain
from .ffmpeg import rubberband_transform
from .filters import (
    SHELF_MAX_Q,
    VALID_CHANNEL_SELECTORS,
    apply_match_eq,
    dynamic_deesser,
    dynamic_eq,
    extract_spectral_fingerprint,
    highpass_filter,
    lowpass_filter,
    parametric_eq,
    parse_click_regions,
    repair_clicks,
    spectral_denoise,
)
from .io import load_audio
from .model import (
    AudioBuffer,
    SCHEMA_VERSION,
    ValidationError,
    db_to_linear,
    require_finite_num,
    require_strict_bool,
    require_strict_int,
    sec_to_frames,
    sha256_file,
)
from .spatial import apply_balance, apply_ild, apply_itd, apply_pan, apply_stereo_width, swap_channels

ALLOWED_TOP_KEYS = {"schema_version", "project", "sources", "tracks", "master", "qa", "chapters", "external_files"}
ALLOWED_PROJECT_KEYS = {"sample_rate", "channels", "allow_resample", "mono_to_stereo"}
ALLOWED_TRACK_KEYS = {"id", "gain_db", "mute", "pan", "clips", "effects", "automation", "ducking"}
ALLOWED_DUCKING_KEYS = {"source_track", "threshold_db", "reduction_db", "ratio", "attack_ms", "release_ms"}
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
    "max_sample_peak_dbfs",
    "max_clipped_samples",
    "require_finite",
    "min_lufs",
    "max_lufs",
    "max_momentary_lufs",
    "max_short_term_lufs",
    "max_lra_lu",
    "min_ild_db",
    "max_ild_db",
}
ALLOWED_EFFECT_TYPES = {
    "gain",
    "highpass",
    "lowpass",
    "eq",
    "dynamic_eq",
    "match_eq",
    "denoise",
    "deess",
    "declick",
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
ALLOWED_EFFECT_KEYS: dict[str, set[str]] = {
    "gain": {"type", "gain_db", "start_s", "end_s", "fade_ms"},
    "highpass": {"type", "cutoff_hz", "order", "zero_phase", "channels"},
    "lowpass": {"type", "cutoff_hz", "order", "zero_phase", "channels"},
    "eq": {"type", "frequency_hz", "gain_db", "q", "filter_type", "channels"},
    "dynamic_eq": {
        "type",
        "frequency_hz",
        "q",
        "threshold_db",
        "ratio",
        "range_db",
        "attack_ms",
        "release_ms",
        "filter_type",
        "detect_low_hz",
        "detect_high_hz",
        "channels",
    },
    "match_eq": {"type", "reference_fingerprint", "reference_path", "strength", "max_gain_db", "min_freq_hz", "max_freq_hz", "fir_taps"},
    "denoise": {"type", "noise_path", "noise_start_s", "noise_end_s", "prop_decrease", "threshold_sigma", "protect_above_hz", "stereo_linked", "n_fft"},
    "deess": {"type", "low_hz", "high_hz", "threshold_db", "ratio", "max_reduction_db", "attack_ms", "release_ms"},
    "declick": {"type", "regions", "threshold_sigma", "max_click_ms", "min_level_db", "pad_ms"},
    "compress": {"type", "threshold_db", "ratio", "knee_db", "attack_ms", "release_ms", "makeup_db"},
    "limit": {"type", "ceiling_dbtp", "lookahead_ms", "release_ms"},
    "normalize": {"type", "target_lufs", "max_true_peak_dbtp", "clamp_to_peak"},
    "match_rms": {"type", "target_rms_dbfs", "max_true_peak_dbtp", "clamp_to_peak", "active_threshold_db", "channel"},
    "swap": {"type"},
    "balance": {"type", "left_db", "right_db"},
    "pan": {"type", "pan", "law"},
    "width": {"type", "width"},
    "ild": {"type", "ild_db", "mode", "preserve_energy"},
    "itd": {"type", "itd_ms"},
    "time": {"type", "tempo", "pitch_semitones", "formant", "channels"},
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
    if etype not in ALLOWED_EFFECT_KEYS:
        raise ValidationError(f"Unknown effect type: {etype!r}")
    _check_unknown_keys(effect, ALLOWED_EFFECT_KEYS[etype], f"effect[{etype}]")
    params = {k: v for k, v in effect.items() if k != "type"}

    if etype == "gain":
        return apply_gain(
            buf,
            float(params["gain_db"]),
            start_s=params.get("start_s"),
            end_s=params.get("end_s"),
            fade_ms=float(params.get("fade_ms", 0.0)),
        )
    if etype == "highpass":
        return highpass_filter(
            buf,
            float(params["cutoff_hz"]),
            order=int(params.get("order", 4)),
            zero_phase=bool(params.get("zero_phase", False)),
            channels=str(params.get("channels", "both")),
        )
    if etype == "lowpass":
        return lowpass_filter(
            buf,
            float(params["cutoff_hz"]),
            order=int(params.get("order", 4)),
            zero_phase=bool(params.get("zero_phase", False)),
            channels=str(params.get("channels", "both")),
        )
    if etype == "eq":
        return parametric_eq(
            buf,
            frequency_hz=float(params["frequency_hz"]),
            gain_db=float(params["gain_db"]),
            q=float(params.get("q", 1.0)),
            filter_type=str(params.get("filter_type", "peaking")),
            channels=str(params.get("channels", "both")),
        )
    if etype == "dynamic_eq":
        return dynamic_eq(
            buf,
            frequency_hz=float(params["frequency_hz"]),
            q=float(params["q"]) if params.get("q") is not None else None,
            threshold_db=float(params.get("threshold_db", -24.0)),
            ratio=float(params.get("ratio", 3.0)),
            range_db=float(params.get("range_db", -6.0)),
            attack_ms=float(params.get("attack_ms", 5.0)),
            release_ms=float(params.get("release_ms", 60.0)),
            filter_type=str(params.get("filter_type", "peaking")),
            detect_low_hz=float(params["detect_low_hz"]) if params.get("detect_low_hz") is not None else None,
            detect_high_hz=float(params["detect_high_hz"]) if params.get("detect_high_hz") is not None else None,
            channels=str(params.get("channels", "both")),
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
            stereo_linked=bool(params.get("stereo_linked", False)),
            n_fft=int(params.get("n_fft", 2048)),
        )
    if etype == "deess":
        return dynamic_deesser(
            buf,
            low_hz=float(params.get("low_hz", 4500.0)),
            high_hz=float(params.get("high_hz", 9500.0)),
            threshold_db=float(params.get("threshold_db", -24.0)),
            ratio=float(params.get("ratio", 4.0)),
            max_reduction_db=float(params.get("max_reduction_db", 6.0)),
            attack_ms=float(params.get("attack_ms", 3.0)),
            release_ms=float(params.get("release_ms", 40.0)),
        )
    if etype == "declick":
        raw_regions = params.get("regions")
        parsed_regions = (
            parse_click_regions(raw_regions, buf.sample_rate, total_frames=buf.frames, total_channels=buf.channels)
            if raw_regions is not None
            else None
        )
        return repair_clicks(
            buf,
            regions=parsed_regions,
            threshold_sigma=float(params.get("threshold_sigma", 6.0)),
            max_click_ms=float(params.get("max_click_ms", 15.0)),
            min_level_db=float(params.get("min_level_db", -50.0)),
            pad_ms=float(params.get("pad_ms", 0.5)),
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
            active_threshold_db=float(params["active_threshold_db"]) if params.get("active_threshold_db") is not None else None,
            channel=str(params.get("channel", "all")),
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
    "dynamic_eq": ("frequency_hz",),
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


_req_num = require_finite_num
_req_bool = require_strict_bool


def _validate_and_resolve_effects(
    effects: list[Any],
    *,
    context: str,
    sample_rate: int,
    channels: int,
    cwd: Path,
    external_files: dict[str, dict[str, Any]],
    expected_ext_hashes: dict[str, str],
) -> list[dict[str, Any]]:
    if not isinstance(effects, list):
        raise ValidationError(f"{context} must be a list")
    nyq = sample_rate * 0.5
    out: list[dict[str, Any]] = []
    for idx, eff in enumerate(effects):
        if not isinstance(eff, dict) or "type" not in eff:
            raise ValidationError(f"{context}[{idx}] must be an object with 'type'")
        etype = str(eff["type"]).lower()
        if etype not in ALLOWED_EFFECT_TYPES:
            raise ValidationError(f"Unknown effect type {eff['type']!r} in {context}[{idx}]")
        ec = f"{context}[{idx}] ({etype})"
        _check_unknown_keys(eff, ALLOWED_EFFECT_KEYS[etype], ec)
        if channels != 2 and (etype in STEREO_ONLY_EFFECTS or etype == "pan"):
            raise ValidationError(
                f"Effect {etype!r} in {context}[{idx}] is incompatible with {channels}-channel project"
            )
        if etype in {"highpass", "lowpass", "eq", "dynamic_eq"} and "channels" in eff:
            if not isinstance(eff["channels"], str):
                raise ValidationError(
                    f"Effect {etype!r} in {context}[{idx}].channels must be one of {list(VALID_CHANNEL_SELECTORS)}, got {eff['channels']!r}"
                )
            ch_sel = eff["channels"].lower()
            if ch_sel not in VALID_CHANNEL_SELECTORS:
                raise ValidationError(
                    f"Effect {etype!r} in {context}[{idx}].channels must be one of {list(VALID_CHANNEL_SELECTORS)}, got {ch_sel!r}"
                )
            if ch_sel != "both" and channels != 2:
                raise ValidationError(
                    f"Effect {etype!r} in {context}[{idx}].channels={ch_sel!r} requires a 2-channel stereo project"
                )
        for req_key in _REQUIRED_EFFECT_NUMBERS.get(etype, ()):
            if req_key not in eff:
                raise ValidationError(f"Effect {etype!r} in {context}[{idx}] missing required numeric field {req_key!r}")
            _req_num(f"{ec}.{req_key}", eff[req_key])

        # Semantic parameter validation matching DSP constraints so `timeline validate` catches errors up front
        if etype == "gain":
            if "fade_ms" in eff:
                fms = _req_num(f"{ec}.fade_ms", eff["fade_ms"])
                if fms < 0.0:
                    raise ValidationError(f"{ec}.fade_ms must be >= 0, got {fms}")
            g_s0 = _req_num(f"{ec}.start_s", eff["start_s"]) if eff.get("start_s") is not None else None
            g_s1 = _req_num(f"{ec}.end_s", eff["end_s"]) if eff.get("end_s") is not None else None
            if g_s0 is not None and g_s0 < 0.0:
                raise ValidationError(f"{ec}.start_s must be >= 0, got {g_s0}")
            if g_s1 is not None and g_s1 <= 0.0:
                raise ValidationError(f"{ec}.end_s must be > 0, got {g_s1}")
            if g_s0 is not None and g_s1 is not None:
                if g_s1 <= g_s0 or sec_to_frames(g_s1, sample_rate) <= sec_to_frames(g_s0, sample_rate):
                    raise ValidationError(f"{ec} requires end_s > start_s (non-empty frame span), got [{g_s0}, {g_s1})")
        elif etype in {"highpass", "lowpass"}:
            cut = _req_num(f"{ec}.cutoff_hz", eff["cutoff_hz"])
            lo_b = 0.5 if etype == "highpass" else 10.0
            if not (lo_b < cut < nyq * 0.99):
                raise ValidationError(f"{ec}.cutoff_hz must be in ({lo_b}, {nyq * 0.99:.1f}), got {cut}")
            if "order" in eff:
                ord_v = require_strict_int(f"{ec}.order", eff["order"])
                if not (1 <= ord_v <= 12):
                    raise ValidationError(f"{ec}.order must be an integer in [1, 12], got {ord_v}")
            if "zero_phase" in eff:
                _req_bool(f"{ec}.zero_phase", eff["zero_phase"])
        elif etype == "eq":
            fq = _req_num(f"{ec}.frequency_hz", eff["frequency_hz"])
            gdb = _req_num(f"{ec}.gain_db", eff["gain_db"])
            qv = _req_num(f"{ec}.q", eff.get("q", 1.0))
            ft = str(eff.get("filter_type", "peaking"))
            if ft not in {"peaking", "lowshelf", "highshelf"}:
                raise ValidationError(f"{ec}.filter_type invalid: {ft!r}")
            if not (1.0 < fq < nyq * 0.98) or not (0.05 < qv <= 30.0) or abs(gdb) > 36.0:
                raise ValidationError(f"{ec} EQ parameters out of valid range")
        elif etype == "dynamic_eq":
            fq = _req_num(f"{ec}.frequency_hz", eff["frequency_hz"])
            if not (1.0 < fq < nyq * 0.98):
                raise ValidationError(f"{ec}.frequency_hz {fq} out of valid range (1.0, {nyq * 0.98:.1f})")
            ft = str(eff.get("filter_type", "peaking"))
            if ft not in {"peaking", "lowshelf", "highshelf"}:
                raise ValidationError(f"{ec}.filter_type invalid: {ft!r}")
            if "q" in eff and eff["q"] is not None:
                qv = _req_num(f"{ec}.q", eff["q"])
                if ft in {"lowshelf", "highshelf"} and not (0.1 <= qv <= SHELF_MAX_Q):
                    raise ValidationError(f"{ec}.q for {ft} must be in [0.1, {SHELF_MAX_Q:.6f}], got {qv}")
                if ft == "peaking" and not (0.05 < qv <= 30.0):
                    raise ValidationError(f"{ec}.q must be in (0.05, 30.0], got {qv}")
            _req_num(f"{ec}.threshold_db", eff.get("threshold_db", -24.0))
            rat = _req_num(f"{ec}.ratio", eff.get("ratio", 3.0))
            rng = _req_num(f"{ec}.range_db", eff.get("range_db", -6.0))
            att = _req_num(f"{ec}.attack_ms", eff.get("attack_ms", 5.0))
            rel = _req_num(f"{ec}.release_ms", eff.get("release_ms", 60.0))
            if not (1.0 <= rat <= 50.0) or not (0.05 <= abs(rng) <= 24.0):
                raise ValidationError(f"{ec} ratio/range_db out of valid range")
            if not (0.1 <= att <= 1000.0) or not (1.0 <= rel <= 5000.0):
                raise ValidationError(f"{ec} attack_ms/release_ms out of valid range")
            d_lo_raw, d_hi_raw = eff.get("detect_low_hz"), eff.get("detect_high_hz")
            if (d_lo_raw is None) != (d_hi_raw is None):
                raise ValidationError(f"{ec} must specify both detect_low_hz and detect_high_hz, or omit both")
            if d_lo_raw is not None and d_hi_raw is not None:
                d_lo = _req_num(f"{ec}.detect_low_hz", d_lo_raw)
                d_hi = _req_num(f"{ec}.detect_high_hz", d_hi_raw)
                if not (5.0 <= d_lo < d_hi < nyq * 0.97):
                    raise ValidationError(f"{ec} invalid detector band [{d_lo}, {d_hi}] Hz")
            else:
                if ft == "peaking" and not (15.0 <= fq <= nyq * 0.94):
                    raise ValidationError(f"{ec}.frequency_hz must be in [15.0, {nyq * 0.94:.1f}] without explicit detector band")
                if ft == "lowshelf" and not (10.0 <= fq < nyq * 0.92):
                    raise ValidationError(f"{ec}.frequency_hz out of valid lowshelf range")
                if ft == "highshelf" and not (20.0 <= fq < nyq * 0.95):
                    raise ValidationError(f"{ec}.frequency_hz out of valid highshelf range")
        elif etype == "denoise":
            pd = _req_num(f"{ec}.prop_decrease", eff.get("prop_decrease", 0.70))
            ts = _req_num(f"{ec}.threshold_sigma", eff.get("threshold_sigma", 1.5))
            if not (0.0 <= pd <= 1.0) or ts < 0.0:
                raise ValidationError(f"{ec} prop_decrease/threshold_sigma out of valid range")
            if "n_fft" in eff:
                nfft = require_strict_int(f"{ec}.n_fft", eff["n_fft"])
                if not (64 <= nfft <= 65536):
                    raise ValidationError(f"{ec}.n_fft must be in [64, 65536], got {nfft}")
            ns0, ns1 = eff.get("noise_start_s"), eff.get("noise_end_s")
            if (ns0 is None) != (ns1 is None):
                raise ValidationError(f"{ec} must specify both noise_start_s and noise_end_s, or omit both")
            if ns0 is not None and ns1 is not None:
                v0 = _req_num(f"{ec}.noise_start_s", ns0)
                v1 = _req_num(f"{ec}.noise_end_s", ns1)
                if v0 < 0.0 or v1 <= v0 or (sec_to_frames(v1, sample_rate) - sec_to_frames(v0, sample_rate)) < 128:
                    raise ValidationError(f"{ec} invalid noise window [{v0}, {v1}) (must be >= 128 frames)")
            if "protect_above_hz" in eff and eff["protect_above_hz"] is not None:
                pah = _req_num(f"{ec}.protect_above_hz", eff["protect_above_hz"])
                if pah <= 0.0:
                    raise ValidationError(f"{ec}.protect_above_hz must be > 0")
            if "stereo_linked" in eff:
                _req_bool(f"{ec}.stereo_linked", eff["stereo_linked"])
        elif etype == "deess":
            lo = _req_num(f"{ec}.low_hz", eff.get("low_hz", 4500.0))
            hi = _req_num(f"{ec}.high_hz", eff.get("high_hz", 9500.0))
            _req_num(f"{ec}.threshold_db", eff.get("threshold_db", -24.0))
            rat = _req_num(f"{ec}.ratio", eff.get("ratio", 4.0))
            mr = _req_num(f"{ec}.max_reduction_db", eff.get("max_reduction_db", 6.0))
            att = _req_num(f"{ec}.attack_ms", eff.get("attack_ms", 3.0))
            rel = _req_num(f"{ec}.release_ms", eff.get("release_ms", 40.0))
            if not (1000.0 <= lo < hi < nyq * 0.95):
                raise ValidationError(f"{ec} invalid de-esser band [{lo}, {hi}] Hz")
            if not (1.0 <= rat <= 50.0) or not (0.0 < mr <= 36.0):
                raise ValidationError(f"{ec} ratio/max_reduction_db out of valid range")
            if not (0.1 <= att <= 500.0) or not (1.0 <= rel <= 2000.0):
                raise ValidationError(f"{ec} attack_ms/release_ms out of valid range")
        elif etype == "declick":
            ts = _req_num(f"{ec}.threshold_sigma", eff.get("threshold_sigma", 6.0))
            mc = _req_num(f"{ec}.max_click_ms", eff.get("max_click_ms", 15.0))
            _req_num(f"{ec}.min_level_db", eff.get("min_level_db", -50.0))
            pm = _req_num(f"{ec}.pad_ms", eff.get("pad_ms", 0.5))
            if ts <= 1.0 or not (0.2 < mc <= 100.0) or not (0.0 <= pm <= 10.0):
                raise ValidationError(f"{ec} declick numeric parameters out of valid range")
            if eff.get("regions") is not None:
                parse_click_regions(eff["regions"], sample_rate, total_channels=channels)
        elif etype == "compress":
            _req_num(f"{ec}.threshold_db", eff.get("threshold_db", -20.0))
            rat = _req_num(f"{ec}.ratio", eff.get("ratio", 3.0))
            kn = _req_num(f"{ec}.knee_db", eff.get("knee_db", 6.0))
            att = _req_num(f"{ec}.attack_ms", eff.get("attack_ms", 10.0))
            rel = _req_num(f"{ec}.release_ms", eff.get("release_ms", 120.0))
            _req_num(f"{ec}.makeup_db", eff.get("makeup_db", 0.0))
            if not (1.0 <= rat <= 50.0) or kn < 0.0 or att < 0.1 or rel < 1.0:
                raise ValidationError(f"{ec} compressor parameters out of valid range")
        elif etype == "limit":
            ceil = _req_num(f"{ec}.ceiling_dbtp", eff.get("ceiling_dbtp", -1.0))
            la = _req_num(f"{ec}.lookahead_ms", eff.get("lookahead_ms", 5.0))
            rel = _req_num(f"{ec}.release_ms", eff.get("release_ms", 60.0))
            if not (-30.0 <= ceil <= 0.0) or not (0.1 <= la <= 100.0) or not (1.0 <= rel <= 5000.0):
                raise ValidationError(f"{ec} limiter parameters out of valid range")
        elif etype == "match_rms":
            _req_num(f"{ec}.target_rms_dbfs", eff.get("target_rms_dbfs", -28.0))
            _req_num(f"{ec}.max_true_peak_dbtp", eff.get("max_true_peak_dbtp", -1.0))
            if "clamp_to_peak" in eff:
                _req_bool(f"{ec}.clamp_to_peak", eff["clamp_to_peak"])
            if "active_threshold_db" in eff and eff["active_threshold_db"] is not None:
                _req_num(f"{ec}.active_threshold_db", eff["active_threshold_db"])
            ch_sel = str(eff.get("channel", "all")).lower()
            if ch_sel not in {"all", "left", "right", "max"}:
                raise ValidationError(f"{ec}.channel must be one of ['all', 'left', 'right', 'max'], got {ch_sel!r}")
            if ch_sel in {"left", "right"} and channels != 2:
                raise ValidationError(f"{ec}.channel={ch_sel!r} requires a 2-channel stereo project")
        elif etype == "normalize":
            _req_num(f"{ec}.target_lufs", eff.get("target_lufs", -23.0))
            _req_num(f"{ec}.max_true_peak_dbtp", eff.get("max_true_peak_dbtp", -1.0))
            if "clamp_to_peak" in eff:
                _req_bool(f"{ec}.clamp_to_peak", eff["clamp_to_peak"])
        elif etype == "balance":
            _req_num(f"{ec}.left_db", eff.get("left_db", 0.0))
            _req_num(f"{ec}.right_db", eff.get("right_db", 0.0))
        elif etype == "pan":
            pv = _req_num(f"{ec}.pan", eff["pan"])
            if not (-1.0 <= pv <= 1.0):
                raise ValidationError(f"{ec}.pan must be in [-1.0, 1.0], got {pv}")
            law = str(eff.get("law", "constant_power"))
            if law not in {"constant_power", "linear"}:
                raise ValidationError(f"{ec}.law must be 'constant_power' or 'linear', got {law!r}")
        elif etype == "width":
            wv = _req_num(f"{ec}.width", eff["width"])
            if not (0.0 <= wv <= 2.5):
                raise ValidationError(f"{ec}.width must be in [0.0, 2.5], got {wv}")
        elif etype == "ild":
            _req_num(f"{ec}.ild_db", eff["ild_db"])
            md = str(eff.get("mode", "delta"))
            if md not in {"delta", "target"}:
                raise ValidationError(f"{ec}.mode must be 'delta' or 'target', got {md!r}")
            if "preserve_energy" in eff:
                _req_bool(f"{ec}.preserve_energy", eff["preserve_energy"])
        elif etype == "itd":
            iv = _req_num(f"{ec}.itd_ms", eff["itd_ms"])
            if abs(iv) > 20.0:
                raise ValidationError(f"{ec}.itd_ms must be in [-20.0, 20.0], got {iv}")
        elif etype == "match_eq":
            if not eff.get("reference_fingerprint") and not eff.get("reference_path"):
                raise ValidationError(
                    f"Effect 'match_eq' in {context}[{idx}] requires 'reference_fingerprint' or 'reference_path'"
                )
            st = _req_num(f"{ec}.strength", eff.get("strength", 0.75))
            mg = _req_num(f"{ec}.max_gain_db", eff.get("max_gain_db", 6.0))
            fmin = _req_num(f"{ec}.min_freq_hz", eff.get("min_freq_hz", 60.0))
            fmax = _req_num(f"{ec}.max_freq_hz", eff.get("max_freq_hz", 16000.0))
            ftaps = require_strict_int(f"{ec}.fir_taps", eff.get("fir_taps", 1025))
            if not (0.0 <= st <= 1.0) or not (0.0 < mg <= 18.0):
                raise ValidationError(f"{ec} strength/max_gain_db out of valid range")
            if fmin <= 0.0 or fmax <= fmin:
                raise ValidationError(f"{ec} invalid frequency range [{fmin}, {fmax}] Hz")
            if ftaps < 65 or ftaps % 2 == 0:
                raise ValidationError(f"{ec}.fir_taps must be an odd integer >= 65, got {ftaps}")
        elif etype == "time":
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
    sr = require_strict_int("project.sample_rate", proj.get("sample_rate", 48000))
    ch = require_strict_int("project.channels", proj.get("channels", 2))
    allow_resample = _req_bool("project.allow_resample", proj["allow_resample"]) if "allow_resample" in proj else False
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
        if "mute" in trk:
            _req_bool(f"track[{tid}].mute", trk["mute"])
        if "gain_db" in trk and trk["gain_db"] is not None:
            _req_num(f"track[{tid}].gain_db", trk["gain_db"])
        if trk.get("pan") is not None:
            if ch != 2:
                raise ValidationError(f"Track {tid!r} pan requires a 2-channel stereo project (got {ch}ch)")
            tp = _req_num(f"track[{tid}].pan", trk["pan"])
            if not (-1.0 <= tp <= 1.0):
                raise ValidationError(f"Track {tid!r} pan must be in [-1.0, 1.0], got {tp}")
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
                    sample_rate=sr,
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

        if trk.get("ducking") is not None:
            duck = trk["ducking"]
            if not isinstance(duck, dict):
                raise ValidationError(f"Track {tid!r} 'ducking' must be an object")
            _check_unknown_keys(duck, ALLOWED_DUCKING_KEYS, f"track[{tid}].ducking")
            src_trk = duck.get("source_track")
            if not isinstance(src_trk, str) or not src_trk.strip():
                raise ValidationError(f"Track {tid!r} ducking requires non-empty 'source_track'")
            if src_trk == tid:
                raise ValidationError(f"Track {tid!r} ducking cannot reference itself as source_track")
            for dk in ("threshold_db", "reduction_db", "ratio", "attack_ms", "release_ms"):
                if dk in duck:
                    _req_num(f"track[{tid}].ducking.{dk}", duck[dk])
            red = _req_num(f"track[{tid}].ducking.reduction_db", duck.get("reduction_db", 2.5))
            rat = _req_num(f"track[{tid}].ducking.ratio", duck.get("ratio", 4.0))
            att = _req_num(f"track[{tid}].ducking.attack_ms", duck.get("attack_ms", 120.0))
            rel = _req_num(f"track[{tid}].ducking.release_ms", duck.get("release_ms", 500.0))
            if not (0.0 < red <= 36.0):
                raise ValidationError(f"Track {tid!r} ducking.reduction_db must be in (0, 36], got {red}")
            if not (1.0 <= rat <= 50.0):
                raise ValidationError(f"Track {tid!r} ducking.ratio must be in [1.0, 50.0], got {rat}")
            if not (1.0 <= att <= 5000.0) or not (5.0 <= rel <= 10000.0):
                raise ValidationError(f"Track {tid!r} ducking attack_ms/release_ms out of valid range")

        rt = dict(trk)
        rt["id"] = tid
        rt["clips"] = resolved_clips
        if rt.get("effects"):
            rt["effects"] = _validate_and_resolve_effects(
                rt["effects"],
                context=f"track[{tid}].effects",
                sample_rate=sr,
                channels=ch,
                cwd=cwd,
                external_files=external_files,
                expected_ext_hashes=expected_ext_hashes,
            )
        resolved_tracks.append(rt)

    # Validate ducking source_track references across all tracks
    all_track_ids = {t["id"] for t in resolved_tracks}
    for rt in resolved_tracks:
        if rt.get("ducking"):
            src_trk = rt["ducking"]["source_track"]
            if src_trk not in all_track_ids:
                raise ValidationError(
                    f"Track {rt['id']!r} ducking references unknown source_track {src_trk!r}; available: {sorted(all_track_ids)}"
                )

    master = recipe.get("master") or {}
    if not isinstance(master, dict):
        raise ValidationError("'master' must be an object")
    _check_unknown_keys(master, ALLOWED_MASTER_KEYS, "master")
    master_effects = _validate_and_resolve_effects(
        list(master.get("effects") or []),
        context="master.effects",
        sample_rate=sr,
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
        if qk == "require_finite":
            _req_bool("qa.require_finite", qv)
            continue
        if qv is None:
            continue
        if qk == "max_clipped_samples":
            mc = require_strict_int("qa.max_clipped_samples", qv)
            if mc < 0:
                raise ValidationError(f"QA rule {qk!r} must be >= 0, got {mc}")
            continue
        qnum = _req_num(f"qa.{qk}", qv)
        if qk == "max_lra_lu" and qnum < 0:
            raise ValidationError(f"QA rule {qk!r} must be >= 0, got {qnum}")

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

            clog: list[dict[str, Any]] = []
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
                "effects": clog,
            }))
        rendered_tracks.append((trk, clip_items))

    if total_frames == 0:
        raise ValidationError("Timeline has zero active frames to render")

    # Second pass: allocate each track strictly to its own clip span before applying track effects
    track_arrays_by_id: dict[str, np.ndarray] = {}
    track_order: list[tuple[dict[str, Any], dict[str, Any]]] = []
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
        tlog: list[dict[str, Any]] = []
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

        tid = str(trk.get("id"))
        track_arrays_by_id[tid] = t64
        summary_entry: dict[str, Any] = {
            "id": tid,
            "gain_db": float(trk.get("gain_db", 0.0)),
            "rendered_frames": int(t64.shape[0]),
            "effects": tlog,
            "clips_rendered": placements,
        }
        track_order.append((trk, summary_entry))

    # Third pass: optional sidechain ducking against pre-ducking source track buffers
    final_track_arrays: list[np.ndarray] = []
    track_summaries: list[dict[str, Any]] = []
    for trk, summary_entry in track_order:
        tid = summary_entry["id"]
        t64 = track_arrays_by_id[tid]
        if trk.get("ducking"):
            duck = trk["ducking"]
            src_id = str(duck["source_track"])
            sc_arr = track_arrays_by_id.get(src_id)
            if sc_arr is not None:
                t64, duck_meta = apply_sidechain_duck(
                    t64,
                    sc_arr,
                    sr,
                    threshold_db=float(duck.get("threshold_db", -36.0)),
                    reduction_db=float(duck.get("reduction_db", 2.5)),
                    ratio=float(duck.get("ratio", 4.0)),
                    attack_ms=float(duck.get("attack_ms", 120.0)),
                    release_ms=float(duck.get("release_ms", 500.0)),
                )
                summary_entry["ducking"] = {"source_track": src_id, **duck_meta}
            else:
                summary_entry["ducking"] = {
                    "source_track": src_id,
                    "triggered": False,
                    "max_duck_reduction_db": 0.0,
                    "active_ratio": 0.0,
                    "skipped": True,
                    "reason": "source_track_muted_or_empty",
                }
                collected_warnings.append(
                    f"Track {tid!r} ducking skipped because source_track {src_id!r} is muted or empty."
                )
        final_track_arrays.append(t64)
        track_summaries.append(summary_entry)

    bus_frames = max(arr.shape[0] for arr in final_track_arrays)
    master_bus = np.zeros((bus_frames, ch), dtype=np.float64)
    for t64 in final_track_arrays:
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
