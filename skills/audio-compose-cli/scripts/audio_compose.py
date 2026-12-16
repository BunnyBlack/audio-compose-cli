"""Deterministic, DAW-free audio editing & composition CLI for AI Agents."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

TOOL_VERSION = "0.1.0"
SCHEMA_VERSION = 1

_KEY_FFMPEG_FILTERS = (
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


class _ArgparseValidationError(Exception):
    """Raised by JsonArgumentParser on CLI syntax/argument validation errors."""


class JsonArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that routes usage/validation failures to JSON stdout + exit code 1."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise _ArgparseValidationError(message)


def _probe_ffmpeg_lightweight() -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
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
        for name in _KEY_FFMPEG_FILTERS:
            info["filters"][name] = bool(re.search(rf"\s{re.escape(name)}\s", text))
    return info


def _cmd_doctor(_args: argparse.Namespace) -> dict[str, Any]:
    """Bootstrap-safe environment check that works even when audio dependencies are missing."""
    pkgs = ["numpy", "scipy", "soundfile", "pyloudnorm", "soxr", "PIL", "yaml", "pedalboard", "pytest"]
    versions: dict[str, str | None] = {}
    for name in pkgs:
        if importlib.util.find_spec(name) is None:
            versions[name] = None
        else:
            try:
                mod = __import__(name)
                versions[name] = str(getattr(mod, "__version__", "installed"))
            except Exception as exc:
                versions[name] = f"import_error:{exc}"
    ff = _probe_ffmpeg_lightweight()
    vst3_host: dict[str, Any] = {
        "available": bool(versions.get("pedalboard") and not str(versions["pedalboard"]).startswith("import_error:")),
        "backend": "pedalboard",
        "version": versions.get("pedalboard"),
        "discovered_count": 0,
    }
    try:
        from audio_engine.plugins import probe_vst3_host  # type: ignore[import-not-found]
        vst3_host = probe_vst3_host()
    except Exception:
        pass
    core_required = ("numpy", "scipy", "soundfile", "pyloudnorm", "soxr", "PIL")
    missing = [k for k in core_required if not versions.get(k) or str(versions[k]).startswith("import_error:")]
    core_ok = len(missing) == 0
    return {
        "status": "ok" if core_ok else "error",
        "command": "doctor",
        "schema_version": SCHEMA_VERSION,
        "tool_version": TOOL_VERSION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "missing_core_packages": missing,
        "ffmpeg": ff,
        "vst3_host": vst3_host,
        "core_ready": core_ok,
    }


def _load_engine():
    try:
        import audio_engine as eng  # type: ignore[import-not-found]
        return eng
    except ImportError as exc:
        raise ImportError(
            f"Missing required audio dependency ({exc}). Run 'audio-compose doctor' to inspect installed packages."
        ) from exc


def _add_common_output_args(p: argparse.ArgumentParser, *, timeline_mode: bool = False) -> None:
    p.add_argument("--out", required=True, help="Output file path")
    p.add_argument("--json-out", default=None, help="Optional JSON report path (default: <out>.json)")
    p.add_argument(
        "--subtype",
        default=None if timeline_mode else "FLOAT",
        help="PCM/float subtype for WAV/FLAC (FLOAT, PCM_24, PCM_16, PCM_32)",
    )
    p.add_argument(
        "--bitrate",
        default=None if timeline_mode else "256k",
        help="Bitrate for lossy formats (e.g. 256k, 320k)",
    )
    p.add_argument(
        "--dither",
        default=None if timeline_mode else "none",
        choices=["none", "tpdf"],
        help="Dither mode for integer PCM output",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None if timeline_mode else 0,
        help="Deterministic seed for dithering",
    )
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output files (never inputs)")
    p.add_argument("--max-true-peak", type=float, default=None, help="QA gate: max allowed true peak in dBTP")
    p.add_argument("--max-clipped", type=int, default=None, help="QA gate: max allowed clipped samples")
    p.add_argument("--ffmpeg-tp-check", action="store_true", help="Cross-check true peak via FFmpeg ebur128")


def _qa_from_args(args: argparse.Namespace) -> dict[str, Any]:
    qa: dict[str, Any] = {"require_finite": True}
    if getattr(args, "max_true_peak", None) is not None:
        qa["max_true_peak_dbtp"] = args.max_true_peak
    if getattr(args, "max_clipped", None) is not None:
        qa["max_clipped_samples"] = args.max_clipped
    return qa


def _cmd_inspect(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    from audio_engine.model import file_transaction, validate_distinct_paths

    in_path = Path(args.input)
    jout = Path(args.json_out) if args.json_out else None
    if jout is not None:
        validate_distinct_paths([in_path], [jout], allow_overwrite=args.overwrite)
    input_sha_before = eng.sha256_file(in_path)
    if getattr(args, "stream", False):
        metrics = eng.inspect_audio_streaming(
            in_path,
            block_s=args.block_s,
            window_ms=args.window_ms,
            silence_db=args.silence_db,
        )
    else:
        buf = eng.load_audio(in_path)
        metrics = eng.analyze_buffer(buf, window_ms=args.window_ms, silence_db=args.silence_db, include_bands=True)
    if args.ffmpeg_tp_check:
        metrics.update(eng.measure_ebur128_ffmpeg(in_path))
    probe = eng.ffprobe_media(in_path) if args.probe else None
    input_sha_after = eng.sha256_file(in_path)
    if input_sha_after != input_sha_before:
        raise eng.ValidationError(
            f"Input file {in_path} changed during inspect ({input_sha_before[:12]} -> {input_sha_after[:12]})"
        )
    report: dict[str, Any] = {
        "status": "ok",
        "command": "inspect",
        "schema_version": SCHEMA_VERSION,
        "input_path": in_path.resolve().as_posix(),
        "sha256": input_sha_before,
        "metrics": metrics,
        "ffprobe": probe,
    }
    if jout is not None:
        with file_transaction([jout]):
            jout.write_text(eng.dumps_strict_json(report) + "\n", encoding="utf-8")
        report["json_out"] = jout.resolve().as_posix()
    return report


def _cmd_verify(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    in_path = Path(args.input)
    buf = eng.load_audio(in_path)
    metrics = eng.analyze_buffer(buf, include_bands=True)
    if args.ffmpeg_tp_check:
        ff_m = eng.measure_ebur128_ffmpeg(in_path)
        metrics.update(ff_m)
        if ff_m.get("true_peak_dbtp_ffmpeg") is not None and metrics.get("true_peak_dbtp") is not None:
            metrics["true_peak_dbtp"] = round(
                max(float(metrics["true_peak_dbtp"]), float(ff_m["true_peak_dbtp_ffmpeg"])), 4
            )
    qa: dict[str, Any] = {"require_finite": True}
    if args.recipe:
        rec = eng.load_recipe_file(args.recipe)
        qa.update(rec.get("qa") or {})
    if args.max_true_peak is not None:
        qa["max_true_peak_dbtp"] = args.max_true_peak
    if args.max_sample_peak is not None:
        qa["max_sample_peak_dbfs"] = args.max_sample_peak
    if args.max_clipped is not None:
        qa["max_clipped_samples"] = args.max_clipped
    if args.min_lufs is not None:
        qa["min_lufs"] = args.min_lufs
    if args.max_lufs is not None:
        qa["max_lufs"] = args.max_lufs
    if args.max_momentary_lufs is not None:
        qa["max_momentary_lufs"] = args.max_momentary_lufs
    if args.max_short_term_lufs is not None:
        qa["max_short_term_lufs"] = args.max_short_term_lufs
    if args.max_lra is not None:
        qa["max_lra_lu"] = args.max_lra
    if args.min_ild is not None:
        qa["min_ild_db"] = args.min_ild
    if args.max_ild is not None:
        qa["max_ild_db"] = args.max_ild

    passed, violations, suggest = eng.evaluate_qa_gate(metrics, qa)
    report = {
        "status": "ok" if passed else "quality_gate_failed",
        "command": "verify",
        "schema_version": SCHEMA_VERSION,
        "input_path": in_path.resolve().as_posix(),
        "sha256": eng.sha256_file(in_path),
        "qa_rules": qa,
        "metrics": metrics,
        "checks": {"quality_gate": passed},
        "violations": violations,
        "suggest": suggest,
    }
    if not passed:
        raise eng.QualityGateError(
            f"Verification failed with {len(violations)} violation(s)",
            violations=violations,
            suggest=suggest,
            report=report,
        )
    return report


def _cmd_visualize_sheet(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    from audio_engine.model import file_transaction, validate_distinct_paths

    in_path = Path(args.input)
    out_path = Path(args.out)
    jout = Path(args.json_out) if args.json_out else None
    all_outputs = [out_path] + ([jout] if jout is not None else [])
    validate_distinct_paths([in_path], all_outputs, allow_overwrite=args.overwrite)

    buf = eng.load_audio(in_path)
    title = args.title or f"Diagnostic Sheet: {in_path.name}"
    with file_transaction(all_outputs):
        res = eng.render_diagnostic_sheet(buf, out_path, title=title, width=args.width, height=args.height)
        report: dict[str, Any] = {
            "status": "ok",
            "command": "visualize sheet",
            "schema_version": SCHEMA_VERSION,
            "input_path": in_path.resolve().as_posix(),
            "output_path": out_path.resolve().as_posix(),
            "image_size": [res["width"], res["height"]],
            "sha256": eng.sha256_file(out_path),
            "metrics": res["metrics"],
        }
        if jout is not None:
            report["json_out"] = jout.resolve().as_posix()
            jout.write_text(eng.dumps_strict_json(report) + "\n", encoding="utf-8")
    return report


def _run_single_input_transform(
    command: str,
    args: argparse.Namespace,
    fn,
    *,
    extra_inputs: list[Path] | None = None,
    recipe_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    eng = _load_engine()
    in_path = Path(args.input)
    out_path = Path(args.out)
    json_out = Path(args.json_out) if args.json_out else None
    buf = eng.load_audio(in_path)
    before = eng.analyze_buffer(buf, include_bands=False)
    out_buf, op_meta = fn(eng, buf)

    edit_regions: list[tuple[int, int]] | None = None
    invariance_buf = None
    if op_meta.get("is_local_edit"):
        if op_meta.get("edit_regions_frames") is not None:
            edit_regions = [(int(r[0]), int(r[1])) for r in op_meta["edit_regions_frames"]]
            invariance_buf = buf
        elif op_meta.get("edit_region_frames") is not None:
            f0, f1 = op_meta["edit_region_frames"]
            edit_regions = [(int(f0), int(f1))]
            invariance_buf = buf

    return eng.write_audio_with_audit(
        command=command,
        out_buf=out_buf,
        out_path=out_path,
        json_out=json_out,
        input_paths=[in_path] + list(extra_inputs or []),
        before_metrics=before,
        recipe={"command": command, "input": in_path.resolve().as_posix(), **(recipe_extra or {})},
        operation_meta=op_meta,
        subtype=args.subtype,
        bitrate=args.bitrate,
        dither=args.dither,
        seed=args.seed,
        allow_overwrite=args.overwrite,
        qa_rules=_qa_from_args(args),
        input_buf_for_invariance=invariance_buf,
        edit_regions_frames=edit_regions,
        cross_check_ffmpeg=args.ffmpeg_tp_check,
    )


def _cmd_analyze_frames(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    from audio_engine.model import file_transaction, validate_distinct_paths

    in_path = Path(args.input)
    out_path = Path(args.out)
    jout = Path(args.json_out) if args.json_out else None
    all_outputs = [out_path] + ([jout] if jout is not None else [])
    all_inputs = [in_path]
    bands = None
    if args.bands:
        bp = Path(args.bands)
        if not bp.exists():
            raise eng.ValidationError(f"Bands JSON file not found: {bp}")
        all_inputs.append(bp)
        bdata = json.loads(bp.read_text(encoding="utf-8"))
        bands = bdata.get("bands", bdata) if isinstance(bdata, dict) else bdata
    validate_distinct_paths(all_inputs, all_outputs, allow_overwrite=args.overwrite)

    input_sha_before = eng.sha256_file(in_path)
    with file_transaction(all_outputs):
        meta = eng.analyze_frames_streaming(
            in_path,
            out_path=out_path,
            window_ms=args.window_ms,
            hop_ms=args.hop_ms,
            highpass_hz=args.highpass_hz,
            bands=bands,
            block_s=args.block_s,
        )
        input_sha_after = eng.sha256_file(in_path)
        if input_sha_after != input_sha_before:
            raise eng.ValidationError(
                f"Input file {in_path} changed during frame analysis ({input_sha_before[:12]} -> {input_sha_after[:12]})"
            )
        report: dict[str, Any] = {
            "status": "ok",
            "command": "analyze frames",
            "schema_version": SCHEMA_VERSION,
            "input_path": in_path.resolve().as_posix(),
            "input_sha256": input_sha_before,
            "output_path": out_path.resolve().as_posix(),
            "output_sha256": eng.sha256_file(out_path),
            "analysis": meta,
        }
        if jout is not None:
            report["json_out"] = jout.resolve().as_posix()
            jout.write_text(eng.dumps_strict_json(report) + "\n", encoding="utf-8")
    return report


def _cmd_analyze_seam(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    from audio_engine.model import file_transaction, validate_distinct_paths

    in_a = Path(args.input)
    in_b = Path(args.second) if args.second else in_a
    jout = Path(args.json_out) if args.json_out else None
    same_file = args.second is None or (in_a.resolve() == in_b.resolve())
    all_inputs = [in_a] if same_file else [in_a, in_b]
    if jout is not None:
        validate_distinct_paths(all_inputs, [jout], allow_overwrite=args.overwrite)

    buf_a = eng.load_audio(in_a)
    buf_b = buf_a if same_file else eng.load_audio(
        in_b,
        target_sr=buf_a.sample_rate,
        allow_resample=args.allow_resample,
        target_channels=buf_a.channels,
    )
    seam = eng.analyze_seam(buf_a, buf_b, overlap_s=args.overlap_s, probe_s=args.probe_s)
    report: dict[str, Any] = {
        "status": "ok",
        "command": "analyze seam",
        "schema_version": SCHEMA_VERSION,
        "mode": "self_loop" if args.second is None else "pair",
        "first_path": in_a.resolve().as_posix(),
        "second_path": in_b.resolve().as_posix(),
        "seam": seam,
        "warnings": seam.get("warnings") or [],
    }
    if jout is not None:
        with file_transaction([jout]):
            jout.write_text(eng.dumps_strict_json(report) + "\n", encoding="utf-8")
        report["json_out"] = jout.resolve().as_posix()
    return report


def _cmd_edit_trim_bounded(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    from audio_engine.model import sec_to_frames

    in_path = Path(args.input)
    out_path = Path(args.out)
    json_out = Path(args.json_out) if args.json_out else None

    use_frames = (args.start_frame is not None) or (args.end_frame is not None)
    if use_frames and (args.start_s is not None or args.end_s is not None):
        raise eng.ValidationError("Specify either --start-frame/--end-frame or --start-s/--end-s, not both")

    hdr = eng.probe_audio_header(in_path)
    sr = int(hdr["sample_rate"])
    total = int(hdr["frames"])

    if use_frames:
        f0 = 0 if args.start_frame is None else int(args.start_frame)
        f1_req: int | None = None if args.end_frame is None else int(args.end_frame)
    else:
        s0 = 0.0 if args.start_s is None else float(args.start_s)
        if not math.isfinite(s0) or s0 < 0.0:
            raise eng.ValidationError(f"--start-s must be finite and >= 0, got {s0}")
        if args.end_s is not None:
            s1 = float(args.end_s)
            if not math.isfinite(s1) or s1 <= s0:
                raise eng.ValidationError(f"--end-s ({s1}) must be finite and strictly greater than --start-s ({s0})")
            f1_req = sec_to_frames(s1, sr)
        else:
            f1_req = None
        f0 = sec_to_frames(s0, sr)

    out_buf, op_meta = eng.load_audio_range(in_path, start_frame=f0, end_frame=f1_req)
    f1 = int(op_meta["end_frame"])
    actual_total = int(op_meta.get("source_total_frames", total))
    before = {
        "sample_rate": sr,
        "channels": int(hdr["channels"]),
        "frames": actual_total,
        "duration_s": round(actual_total / float(sr), 6) if sr > 0 else round(float(hdr["duration_s"]), 6),
        "bounded_read": bool(op_meta["bounded_io"]),
    }
    return eng.write_audio_with_audit(
        command="edit trim",
        out_buf=out_buf,
        out_path=out_path,
        json_out=json_out,
        input_paths=[in_path],
        before_metrics=before,
        recipe={
            "command": "edit trim",
            "input": in_path.resolve().as_posix(),
            "start_frame": f0,
            "end_frame": f1,
            "start_s": op_meta["start_s"],
            "end_s": op_meta["end_s"],
        },
        operation_meta=op_meta,
        subtype=args.subtype,
        bitrate=args.bitrate,
        dither=args.dither,
        seed=args.seed,
        allow_overwrite=args.overwrite,
        qa_rules=_qa_from_args(args),
        cross_check_ffmpeg=args.ffmpeg_tp_check,
    )


_ALLOWED_EXPORT_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".opus"}
_LOSSLESS_EXPORT_EXTS = {".wav", ".flac"}


def _require_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer (not bool/float), got {val!r}")
    return int(val)


def _cmd_edit_export_ranges(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    from audio_engine.model import file_transaction, validate_distinct_paths

    in_path = Path(args.input)
    ranges_path = Path(args.ranges)
    out_dir = Path(args.out_dir)
    if not ranges_path.exists():
        raise eng.ValidationError(f"Ranges file not found: {ranges_path}")

    raw_ext = str(args.ext).strip().lower()
    ext = raw_ext if raw_ext.startswith(".") else f".{raw_ext}"
    if ext not in _ALLOWED_EXPORT_EXTS:
        raise eng.ValidationError(f"Unsupported --ext {args.ext!r}; allowed: {sorted(_ALLOWED_EXPORT_EXTS)}")

    rdata = json.loads(ranges_path.read_text(encoding="utf-8"))
    if not isinstance(rdata, dict) or not isinstance(rdata.get("ranges"), list) or not rdata["ranges"]:
        raise eng.ValidationError("Ranges JSON must be an object with a non-empty 'ranges' list")

    hdr = eng.probe_audio_header(in_path)
    sr = int(hdr["sample_rate"])
    ch = int(hdr["channels"])
    total = int(hdr["frames"])

    out_dir_resolved = out_dir.resolve()
    parsed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    out_files: list[Path] = []

    for idx, item in enumerate(rdata["ranges"]):
        if not isinstance(item, dict):
            raise eng.ValidationError(f"ranges[{idx}] must be an object")
        rid = str(item.get("id") or f"range_{idx+1:04d}").strip()
        if not rid or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", rid) or ".." in rid:
            raise eng.ValidationError(f"Invalid range id at ranges[{idx}]: {rid!r}")
        if rid in seen_ids:
            raise eng.ValidationError(f"Duplicate range id: {rid!r}")
        seen_ids.add(rid)

        if "start_frame" not in item or "end_frame" not in item:
            raise eng.ValidationError(f"ranges[{idx}] ({rid}) requires integer 'start_frame' and 'end_frame'")
        try:
            f0 = _require_strict_int(item["start_frame"], f"ranges[{idx}].start_frame")
            f1 = _require_strict_int(item["end_frame"], f"ranges[{idx}].end_frame")
            pad_b = _require_strict_int(item.get("pad_before_frames", 0), f"ranges[{idx}].pad_before_frames")
            pad_a = _require_strict_int(item.get("pad_after_frames", 0), f"ranges[{idx}].pad_after_frames")
        except ValueError as exc:
            raise eng.ValidationError(str(exc)) from exc

        if f0 < 0 or f1 > total or f0 >= f1 or pad_b < 0 or pad_a < 0:
            raise eng.ValidationError(
                f"Invalid frame bounds in ranges[{idx}] ({rid}): [{f0}, {f1}) pad=({pad_b},{pad_a}) for total={total}"
            )
        rf0 = max(0, f0 - pad_b)
        rf1 = min(total, f1 + pad_a)
        gain_db = float(item.get("gain_db", 0.0))
        fade_in_s = float(item.get("fade_in_s", 0.0))
        fade_out_s = float(item.get("fade_out_s", 0.0))
        fade_curve = str(item.get("fade_curve", "equal_power"))
        if not (math.isfinite(gain_db) and math.isfinite(fade_in_s) and math.isfinite(fade_out_s)):
            raise eng.ValidationError(f"Non-finite gain/fade in ranges[{idx}] ({rid})")
        if fade_in_s < 0.0 or fade_out_s < 0.0:
            raise eng.ValidationError(f"Negative fade_in_s/fade_out_s in ranges[{idx}] ({rid})")

        out_f = (out_dir / f"{rid}{ext}").resolve()
        try:
            out_f.relative_to(out_dir_resolved)
        except ValueError as exc:
            raise eng.ValidationError(f"Output path escapes --out-dir: {out_f}") from exc
        out_files.append(out_f)
        parsed.append({
            "id": rid,
            "requested_start_frame": f0,
            "requested_end_frame": f1,
            "actual_start_frame": rf0,
            "actual_end_frame": rf1,
            "expected_frames": rf1 - rf0,
            "gain_db": gain_db,
            "fade_in_s": fade_in_s,
            "fade_out_s": fade_out_s,
            "fade_curve": fade_curve,
            "out_path": out_f,
        })

    manifest_path = Path(args.json_out) if args.json_out else (out_dir / f"{in_path.stem}_ranges.json")
    validate_distinct_paths([in_path, ranges_path], out_files + [manifest_path], allow_overwrite=args.overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_sha_before = eng.sha256_file(in_path)

    exported: list[dict[str, Any]] = []
    with file_transaction(out_files + [manifest_path]):
        for spec in parsed:
            seg_buf, _ = eng.load_audio_range(
                in_path, start_frame=spec["actual_start_frame"], end_frame=spec["actual_end_frame"]
            )
            if abs(spec["gain_db"]) > 1e-9:
                seg_buf, _ = eng.apply_gain(seg_buf, spec["gain_db"])
            if spec["fade_in_s"] > 0.0 or spec["fade_out_s"] > 0.0:
                seg_buf, _ = eng.apply_fade(
                    seg_buf,
                    fade_in_s=spec["fade_in_s"],
                    fade_out_s=spec["fade_out_s"],
                    curve=spec["fade_curve"],
                )
            eng.save_audio(
                seg_buf,
                spec["out_path"],
                subtype=args.subtype,
                bitrate=args.bitrate,
                dither=args.dither,
                seed=args.seed,
            )
            reloaded = eng.load_audio(spec["out_path"])
            if reloaded.sample_rate != sr or reloaded.channels != ch:
                raise eng.ValidationError(
                    f"Readback format mismatch for {spec['id']}: got {reloaded.sample_rate}Hz/{reloaded.channels}ch, "
                    f"expected {sr}Hz/{ch}ch"
                )
            if ext in _LOSSLESS_EXPORT_EXTS:
                if reloaded.frames != spec["expected_frames"]:
                    raise eng.ValidationError(
                        f"Readback frame count mismatch for {spec['id']}: got {reloaded.frames}, expected {spec['expected_frames']}"
                    )
            else:
                # Lossy codecs may add priming/padding frames, never silently drop >=5% or >1152 frames.
                max_short = min(1152, int(round(spec["expected_frames"] * 0.05)))
                max_pad = max(3500, int(round(0.08 * sr)))
                min_ok = max(1, spec["expected_frames"] - max_short)
                if reloaded.frames < min_ok:
                    raise eng.ValidationError(
                        f"Lossy readback truncated for {spec['id']}: got {reloaded.frames}, expected >= {min_ok} (requested {spec['expected_frames']})"
                    )
                if reloaded.frames > spec["expected_frames"] + max_pad:
                    raise eng.ValidationError(
                        f"Lossy readback unexpectedly long for {spec['id']}: got {reloaded.frames}, expected <= {spec['expected_frames'] + max_pad}"
                    )
            m = eng.analyze_buffer(reloaded, include_bands=False)
            exported.append({
                "id": spec["id"],
                "path": spec["out_path"].resolve().as_posix(),
                "requested_start_frame": spec["requested_start_frame"],
                "requested_end_frame": spec["requested_end_frame"],
                "actual_start_frame": spec["actual_start_frame"],
                "actual_end_frame": spec["actual_end_frame"],
                "frames": reloaded.frames,
                "duration_s": round(reloaded.duration_s, 6),
                "gain_db": spec["gain_db"],
                "sha256": eng.sha256_file(spec["out_path"]),
                "pcm_sha256": eng.sha256_pcm(reloaded.samples),
                "rms_dbfs": m["rms_dbfs"],
                "sample_peak_dbfs": m["sample_peak_dbfs"],
                "true_peak_dbtp": m["true_peak_dbtp"],
                "ild_db": (m.get("stereo") or {}).get("ild_db"),
            })

        # Verify source file was not mutated mid-batch
        input_sha_after = eng.sha256_file(in_path)
        if input_sha_after != input_sha_before:
            raise eng.ValidationError(
                f"Input file {in_path} changed during batch export ({input_sha_before[:12]} -> {input_sha_after[:12]})"
            )

        report = {
            "status": "ok",
            "command": "edit export-ranges",
            "schema_version": SCHEMA_VERSION,
            "input_path": in_path.resolve().as_posix(),
            "input_sha256": input_sha_before,
            "sample_rate": sr,
            "channels": ch,
            "source_total_frames": total,
            "out_dir": out_dir_resolved.as_posix(),
            "json_out": manifest_path.resolve().as_posix(),
            "exported_count": len(exported),
            "exports": exported,
        }
        manifest_path.write_text(eng.dumps_strict_json(report) + "\n", encoding="utf-8")
    return report


def _cmd_edit_split(args: argparse.Namespace, *, by_silence: bool) -> dict[str, Any]:
    eng = _load_engine()
    from audio_engine.model import file_transaction, validate_distinct_paths

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    buf = eng.load_audio(in_path)
    if by_silence:
        parts = eng.split_by_silence(
            buf,
            threshold_db=args.threshold_db,
            min_silence_s=args.min_silence_s,
            keep_pad_s=args.keep_pad_s,
            min_segment_s=args.min_segment_s,
        )
        cmd_name = "edit split-silence"
    else:
        cuts = [float(x) for x in args.at]
        parts = eng.split_by_times(buf, cuts)
        cmd_name = "edit split"

    out_dir.mkdir(parents=True, exist_ok=True)
    ext = args.ext if args.ext.startswith(".") else f".{args.ext}"
    prefix = args.prefix or in_path.stem
    out_files = [out_dir / f"{prefix}_{i+1:03d}{ext}" for i in range(len(parts))]
    manifest_path = Path(args.json_out) if args.json_out else (out_dir / f"{prefix}_split.json")
    validate_distinct_paths([in_path], out_files + [manifest_path], allow_overwrite=args.overwrite)

    written: list[dict[str, Any]] = []
    with file_transaction(out_files + [manifest_path]):
        for seg_path, (seg_buf, seg_info) in zip(out_files, parts):
            eng.save_audio(seg_buf, seg_path, subtype=args.subtype, bitrate=args.bitrate)
            reloaded = eng.load_audio(seg_path)
            m = eng.analyze_buffer(reloaded, include_bands=False)
            written.append({
                **seg_info,
                "path": seg_path.resolve().as_posix(),
                "sha256": eng.sha256_file(seg_path),
                "pcm_sha256": eng.sha256_pcm(reloaded.samples),
                "rms_dbfs": m["rms_dbfs"],
                "sample_peak_dbfs": m["sample_peak_dbfs"],
                "true_peak_dbtp": m["true_peak_dbtp"],
                "ild_db": (m.get("stereo") or {}).get("ild_db"),
            })
        report = {
            "status": "ok",
            "command": cmd_name,
            "schema_version": SCHEMA_VERSION,
            "input_path": in_path.resolve().as_posix(),
            "out_dir": out_dir.resolve().as_posix(),
            "json_out": manifest_path.resolve().as_posix(),
            "segment_count": len(written),
            "segments": written,
        }
        manifest_path.write_text(eng.dumps_strict_json(report) + "\n", encoding="utf-8")
    return report


def _cmd_edit_concat(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    in_paths = [Path(p) for p in args.inputs]
    out_path = Path(args.out)
    json_out = Path(args.json_out) if args.json_out else None
    first = eng.load_audio(in_paths[0])
    target_sr = args.sample_rate or first.sample_rate
    bufs = [
        eng.load_audio(p, target_sr=target_sr, allow_resample=args.allow_resample, target_channels=first.channels)
        for p in in_paths
    ]
    out_buf, op_meta = eng.concat_audio(bufs, crossfade_s=args.crossfade_s, gap_s=args.gap_s, curve=args.curve)
    return eng.write_audio_with_audit(
        command="edit concat",
        out_buf=out_buf,
        out_path=out_path,
        json_out=json_out,
        input_paths=in_paths,
        before_metrics={"input_count": len(in_paths), "durations_s": [round(b.duration_s, 4) for b in bufs]},
        recipe={
            "command": "edit concat",
            "inputs": [p.resolve().as_posix() for p in in_paths],
            "crossfade_s": args.crossfade_s,
            "gap_s": args.gap_s,
            "curve": args.curve,
        },
        operation_meta=op_meta,
        subtype=args.subtype,
        bitrate=args.bitrate,
        dither=args.dither,
        seed=args.seed,
        allow_overwrite=args.overwrite,
        qa_rules=_qa_from_args(args),
        cross_check_ffmpeg=args.ffmpeg_tp_check,
    )


def _cmd_mix_overlay(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    base_p = Path(args.base)
    over_p = Path(args.overlay)
    base_buf = eng.load_audio(base_p)
    recipe = {
        "schema_version": SCHEMA_VERSION,
        "project": {
            "sample_rate": args.sample_rate or base_buf.sample_rate,
            "channels": base_buf.channels,
            "allow_resample": args.allow_resample,
        },
        "sources": {
            "base": {"path": base_p.resolve().as_posix()},
            "overlay": {"path": over_p.resolve().as_posix()},
        },
        "tracks": [
            {"id": "base", "gain_db": args.base_gain_db, "clips": [{"source": "base", "at_s": 0.0}]},
            {
                "id": "overlay",
                "gain_db": args.overlay_gain_db,
                "clips": [{
                    "source": "overlay",
                    "at_s": args.at_s,
                    "fade_in_s": args.fade_in_s,
                    "fade_out_s": args.fade_out_s,
                }],
            },
        ],
        "master": {"subtype": args.subtype, "bitrate": args.bitrate, "dither": args.dither, "seed": args.seed},
        "qa": _qa_from_args(args),
    }
    out_buf, meta = eng.render_timeline(recipe)
    return eng.write_audio_with_audit(
        command="mix overlay",
        out_buf=out_buf,
        out_path=Path(args.out),
        json_out=Path(args.json_out) if args.json_out else None,
        input_paths=[base_p, over_p],
        before_metrics=meta["pre_master_metrics"],
        recipe=meta["resolved_recipe"],
        operation_meta={"tracks_summary": meta["tracks_summary"]},
        subtype=args.subtype,
        bitrate=args.bitrate,
        dither=args.dither,
        seed=args.seed,
        allow_overwrite=args.overwrite,
        qa_rules=recipe["qa"],
        cross_check_ffmpeg=args.ffmpeg_tp_check,
        warnings=meta.get("warnings"),
    )


def _cmd_timeline_validate(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    rec_path = Path(args.recipe)
    raw = eng.load_recipe_file(rec_path)
    resolved = eng.validate_recipe(raw, base_dir=Path.cwd())
    return {
        "status": "ok",
        "command": "timeline validate",
        "schema_version": SCHEMA_VERSION,
        "recipe_path": rec_path.resolve().as_posix(),
        "valid": True,
        "resolved_recipe": resolved,
    }


def _cmd_timeline_render(args: argparse.Namespace, *, preview_mode: bool = False) -> dict[str, Any]:
    eng = _load_engine()
    rec_path = Path(args.recipe)
    raw = eng.load_recipe_file(rec_path)
    out_buf, meta = eng.render_timeline(raw, base_dir=Path.cwd())
    resolved = meta["resolved_recipe"]
    master = dict(resolved["master"])

    # Merge explicit CLI overrides cleanly over recipe master & QA settings, and persist into saved recipe
    subtype = args.subtype if args.subtype is not None else master.get("subtype", "FLOAT")
    bitrate = args.bitrate if args.bitrate is not None else master.get("bitrate", "256k")
    dither = args.dither if args.dither is not None else master.get("dither", "none")
    seed = args.seed if args.seed is not None else int(master.get("seed", 0))
    master.update({"subtype": subtype, "bitrate": bitrate, "dither": dither, "seed": seed})

    qa = dict(resolved.get("qa") or {})
    qa.update(_qa_from_args(args))
    resolved = {**resolved, "master": master, "qa": qa}

    if preview_mode:
        png_out = Path(args.out)
        audio_out = Path(args.audio_out) if args.audio_out else png_out.with_suffix(".wav")
        json_out = Path(args.json_out) if args.json_out else png_out.with_suffix(".json")
        cmd_name = "timeline preview"
    else:
        audio_out = Path(args.out)
        png_out = Path(args.sheet_out) if getattr(args, "sheet_out", None) else None
        json_out = Path(args.json_out) if args.json_out else audio_out.with_suffix(".json")
        cmd_name = "timeline render"

    source_paths = [Path(s["path"]) for s in resolved["sources"].values()]
    external_paths = [Path(e["path"]) for e in (resolved.get("external_files") or {}).values()]
    all_inputs = source_paths + external_paths + [rec_path]

    return eng.write_audio_with_audit(
        command=cmd_name,
        out_buf=out_buf,
        out_path=audio_out,
        json_out=json_out,
        input_paths=all_inputs,
        before_metrics={"sources": meta["sources_summary"], "pre_master": meta["pre_master_metrics"]},
        recipe=resolved,
        operation_meta={"tracks_summary": meta["tracks_summary"], "master_effects": meta["master_effects"]},
        subtype=subtype,
        bitrate=bitrate,
        dither=dither,
        seed=seed,
        allow_overwrite=args.overwrite,
        qa_rules=qa,
        cross_check_ffmpeg=args.ffmpeg_tp_check,
        sheet_out=png_out,
        sheet_title=f"{cmd_name}: {audio_out.name}",
        warnings=meta.get("warnings"),
    )


def _cmd_tone_fingerprint(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    from audio_engine.model import file_transaction, validate_distinct_paths

    in_path = Path(args.input)
    out_path = Path(args.out)
    validate_distinct_paths([in_path], [out_path], allow_overwrite=args.overwrite)
    buf = eng.load_audio(in_path)
    fp = eng.extract_spectral_fingerprint(buf, bands_per_octave=args.bands_per_octave)
    report = {
        "status": "ok",
        "command": "tone fingerprint",
        "schema_version": SCHEMA_VERSION,
        "input_path": in_path.resolve().as_posix(),
        "output_path": out_path.resolve().as_posix(),
        "sha256": eng.sha256_file(in_path),
        "fingerprint": fp,
    }
    with file_transaction([out_path]):
        out_path.write_text(eng.dumps_strict_json(report) + "\n", encoding="utf-8")
    return report


def _cmd_tone_match_eq(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    ref_path = Path(args.reference)
    if ref_path.suffix.lower() == ".json":
        raw = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_fp = raw["fingerprint"] if "fingerprint" in raw else raw
    else:
        rbuf = eng.load_audio(ref_path)
        ref_fp = eng.extract_spectral_fingerprint(rbuf)
    return _run_single_input_transform(
        "tone match-eq",
        args,
        lambda e, b: e.apply_match_eq(
            b,
            ref_fp,
            strength=args.strength,
            max_gain_db=args.max_gain_db,
            min_freq_hz=args.min_freq_hz,
            max_freq_hz=args.max_freq_hz,
            fir_taps=args.fir_taps,
        ),
        extra_inputs=[ref_path],
        recipe_extra={"reference": ref_path.resolve().as_posix(), "strength": args.strength, "max_gain_db": args.max_gain_db},
    )


def _cmd_tone_sidechain_dynamic_eq(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    in_path = Path(args.input)
    sc_path = Path(args.sidechain)
    hdr = eng.probe_audio_header(in_path)
    sc_hdr = eng.probe_audio_header(sc_path)
    target_sr = int(hdr["sample_rate"])
    sc_orig_sr = int(sc_hdr["sample_rate"])
    sc_buf = eng.load_audio(sc_path, target_sr=target_sr, allow_resample=args.allow_resample)
    return _run_single_input_transform(
        "tone sidechain-dynamic-eq",
        args,
        lambda e, b: e.sidechain_dynamic_eq(
            b,
            sc_buf,
            frequency_hz=args.frequency_hz,
            q=args.q,
            threshold_db=args.threshold_db,
            ratio=args.ratio,
            range_db=args.range_db,
            attack_ms=args.attack_ms,
            release_ms=args.release_ms,
            filter_type=args.filter_type,
            detect_low_hz=args.detect_low_hz,
            detect_high_hz=args.detect_high_hz,
            channels=args.channels,
        ),
        extra_inputs=[sc_path],
        recipe_extra={
            "sidechain": sc_path.resolve().as_posix(),
            "allow_resample": bool(args.allow_resample),
            "sidechain_original_sample_rate": sc_orig_sr,
            "sidechain_resampled": bool(sc_orig_sr != target_sr),
            "frequency_hz": args.frequency_hz,
            "q": args.q,
            "threshold_db": args.threshold_db,
            "ratio": args.ratio,
            "range_db": args.range_db,
            "attack_ms": args.attack_ms,
            "release_ms": args.release_ms,
            "filter_type": args.filter_type,
            "detect_low_hz": args.detect_low_hz,
            "detect_high_hz": args.detect_high_hz,
            "channels": args.channels,
        },
    )


def _cmd_restore_declick(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()

    in_path = Path(args.input)
    out_path = Path(args.out)
    json_out = Path(args.json_out) if args.json_out else None
    diff_path = Path(args.diff_out) if args.diff_out else None
    extra_inputs: list[Path] = []
    parsed_regions: list[tuple[int, int]] | None = None

    buf = eng.load_audio(in_path)
    before = eng.analyze_buffer(buf, include_bands=False)

    if args.regions:
        rp = Path(args.regions)
        if not rp.exists():
            raise eng.ValidationError(f"Regions file not found: {rp}")
        extra_inputs.append(rp)
        rdata = json.loads(rp.read_text(encoding="utf-8"))
        items = rdata.get("events", rdata.get("regions", rdata)) if isinstance(rdata, dict) else rdata
        if not isinstance(items, list):
            raise eng.ValidationError("Regions JSON must be a list or an object with 'events'/'regions' list")
        parsed_regions = eng.parse_click_regions(
            items, buf.sample_rate, total_frames=buf.frames, total_channels=buf.channels
        )

    out_buf, op_meta = eng.repair_clicks(
        buf,
        regions=parsed_regions,
        threshold_sigma=args.threshold_sigma,
        max_click_ms=args.max_click_ms,
        min_level_db=args.min_level_db,
        pad_ms=args.pad_ms,
        return_diff=diff_path is not None,
    )
    diff_buf = op_meta.pop("_diff_buffer", None)

    edit_regions = [(int(r[0]), int(r[1])) for r in op_meta["edit_regions_frames"]]
    edit_regions_per_ch = op_meta.get("edit_regions_per_channel")

    return eng.write_audio_with_audit(
        command="restore declick",
        out_buf=out_buf,
        out_path=out_path,
        json_out=json_out,
        input_paths=[in_path] + extra_inputs,
        before_metrics=before,
        recipe={
            "command": "restore declick",
            "input": in_path.resolve().as_posix(),
            "regions": Path(args.regions).resolve().as_posix() if args.regions else None,
            "threshold_sigma": args.threshold_sigma,
            "max_click_ms": args.max_click_ms,
            "min_level_db": args.min_level_db,
            "pad_ms": args.pad_ms,
            "diff_out": diff_path.resolve().as_posix() if diff_path else None,
        },
        operation_meta=op_meta,
        subtype=args.subtype,
        bitrate=args.bitrate,
        dither=args.dither,
        seed=args.seed,
        allow_overwrite=args.overwrite,
        qa_rules=_qa_from_args(args),
        input_buf_for_invariance=buf,
        edit_regions_frames=edit_regions,
        edit_regions_per_channel=edit_regions_per_ch,
        diff_buf=diff_buf,
        diff_out=diff_path,
        cross_check_ffmpeg=args.ffmpeg_tp_check,
    )


def _parse_plugin_params(params_json: str | None, param_items: list[str] | None) -> dict[str, Any]:
    from audio_engine.model import ValidationError

    merged: dict[str, Any] = {}
    if params_json:
        raw_str = str(params_json).strip()
        p_path = Path(raw_str)
        if not raw_str.startswith("{") and p_path.exists() and p_path.is_file():
            raw_str = p_path.read_text(encoding="utf-8")
        try:
            loaded = json.loads(raw_str)
        except Exception as exc:
            raise ValidationError(f"Invalid --params-json payload: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValidationError("--params-json must decode to a JSON object")
        merged.update(loaded)
    if param_items:
        for item in param_items:
            if "=" not in item:
                raise ValidationError(f"Invalid --param entry {item!r}; expected key=value")
            k, raw_v = item.split("=", 1)
            k = k.strip()
            if not k:
                raise ValidationError(f"Empty parameter key in --param {item!r}")
            v_str = raw_v.strip()
            try:
                val = json.loads(v_str)
            except Exception:
                val = v_str
            merged[k] = val
    return merged


def _cmd_plugin_list(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    host = eng.probe_vst3_host(
        plugin_dirs=args.plugin_dir or None,
        include_system_dirs=not args.no_system_dirs,
    )
    return {
        "status": "ok",
        "command": "plugin list",
        "schema_version": SCHEMA_VERSION,
        "vst3_host": host,
    }


def _cmd_plugin_inspect(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    info = eng.inspect_vst3_plugin(
        args.plugin,
        base_dir=Path.cwd(),
        plugin_dirs=args.plugin_dir or None,
        include_system_dirs=not args.no_system_dirs,
        include_all_values=args.all_values,
    )
    return {
        "status": "ok",
        "command": "plugin inspect",
        "schema_version": SCHEMA_VERSION,
        **info,
    }


def _cmd_plugin_apply(args: argparse.Namespace) -> dict[str, Any]:
    params = _parse_plugin_params(args.params_json, args.param)
    return _run_single_input_transform(
        "plugin apply",
        args,
        lambda e, b: e.apply_vst3_plugin(
            b,
            plugin=args.plugin,
            params=params,
            input_gain_db=args.input_gain_db,
            output_gain_db=args.output_gain_db,
            warmup_s=args.warmup_s,
            tail_s=args.tail_s,
            preserve_length=not args.keep_tail,
            force_stereo=not args.no_force_stereo,
            base_dir=Path.cwd(),
            plugin_dirs=args.plugin_dir or None,
            include_system_dirs=not args.no_system_dirs,
        ),
        recipe_extra={
            "plugin": args.plugin,
            "params": params,
            "input_gain_db": args.input_gain_db,
            "output_gain_db": args.output_gain_db,
            "warmup_s": args.warmup_s,
            "tail_s": args.tail_s,
            "preserve_length": not args.keep_tail,
            "force_stereo": not args.no_force_stereo,
        },
    )


def _cmd_events(args: argparse.Namespace, *, kind: str) -> dict[str, Any]:
    eng = _load_engine()
    from audio_engine.model import file_transaction, validate_distinct_paths

    in_path = Path(args.input)
    out_p = Path(args.out) if args.out else None
    if out_p is not None:
        validate_distinct_paths([in_path], [out_p], allow_overwrite=args.overwrite)
    buf = eng.load_audio(in_path)
    if kind == "silence":
        events = eng.detect_silence_intervals(buf, threshold_db=args.threshold_db, min_silence_s=args.min_silence_s)
        cmd_name = "events silence"
    elif kind == "clicks":
        events = eng.detect_clicks(
            buf,
            threshold_sigma=args.threshold_sigma,
            max_click_ms=args.max_click_ms,
            min_level_db=args.min_level_db,
            merge_gap_ms=args.merge_gap_ms,
        )
        cmd_name = "events clicks"
    else:
        events = eng.detect_onsets(
            buf,
            hop_ms=args.hop_ms,
            threshold_sigma=args.threshold_sigma,
            min_gap_s=args.min_gap_s,
            min_level_db=args.min_level_db,
        )
        cmd_name = "events onset"
    report: dict[str, Any] = {
        "status": "ok",
        "command": cmd_name,
        "schema_version": SCHEMA_VERSION,
        "input_path": in_path.resolve().as_posix(),
        "event_count": len(events),
        "events": events,
    }
    if out_p is not None:
        with file_transaction([out_p]):
            if out_p.suffix.lower() == ".csv":
                fields = list(events[0].keys()) if events else ["at_s"]
                with out_p.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    for ev in events:
                        w.writerow(ev)
            else:
                out_p.write_text(eng.dumps_strict_json(report) + "\n", encoding="utf-8")
        report["output_path"] = out_p.resolve().as_posix()
    return report


def _cmd_media_extract(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    from audio_engine.model import file_transaction, validate_distinct_paths

    in_path = Path(args.input)
    out_path = Path(args.out)
    validate_distinct_paths([in_path], [out_path], allow_overwrite=args.overwrite)
    with file_transaction([out_path]):
        meta = eng.extract_audio_from_media(in_path, out_path, sample_rate=args.sample_rate, subtype=args.subtype)
        buf = eng.load_audio(out_path)
        metrics = eng.analyze_buffer(buf, include_bands=False)
        out_sha = eng.sha256_file(out_path)
    return {
        "status": "ok",
        "command": "media extract",
        "schema_version": SCHEMA_VERSION,
        "input_path": in_path.resolve().as_posix(),
        "output_path": out_path.resolve().as_posix(),
        "sha256": out_sha,
        "extract": meta,
        "metrics": metrics,
    }


def _cmd_media_mux(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    from audio_engine.model import file_transaction, validate_distinct_paths

    v_path = Path(args.video)
    a_path = Path(args.audio)
    out_path = Path(args.out)
    validate_distinct_paths([v_path, a_path], [out_path], allow_overwrite=args.overwrite)
    with file_transaction([out_path]):
        meta = eng.mux_audio_to_video(
            v_path,
            a_path,
            out_path,
            offset_s=args.offset_s,
            audio_codec=args.audio_codec,
            audio_bitrate=args.audio_bitrate,
            shortest=args.shortest,
        )
        probe = eng.verify_media_streams(out_path, require_video=True, require_audio=True)
        out_sha = eng.sha256_file(out_path)
    return {
        "status": "ok",
        "command": "media mux",
        "schema_version": SCHEMA_VERSION,
        "video_path": v_path.resolve().as_posix(),
        "audio_path": a_path.resolve().as_posix(),
        "output_path": out_path.resolve().as_posix(),
        "sha256": out_sha,
        "mux": meta,
        "streams": [
            {"codec_type": s.get("codec_type"), "codec_name": s.get("codec_name"), "duration": s.get("duration")}
            for s in (probe.get("streams") or [])
        ],
    }


def _cmd_media_still_video(args: argparse.Namespace) -> dict[str, Any]:
    eng = _load_engine()
    from audio_engine.model import file_transaction, validate_distinct_paths

    i_path = Path(args.image)
    a_path = Path(args.audio)
    out_path = Path(args.out)
    chapters = None
    extra_in = [i_path, a_path]
    if args.chapters:
        ch_path = Path(args.chapters)
        extra_in.append(ch_path)
        raw = json.loads(ch_path.read_text(encoding="utf-8"))
        chapters = raw["chapters"] if isinstance(raw, dict) and "chapters" in raw else raw
    validate_distinct_paths(extra_in, [out_path], allow_overwrite=args.overwrite)
    with file_transaction([out_path]):
        meta = eng.create_still_video(
            i_path,
            a_path,
            out_path,
            fps=args.fps,
            audio_codec=args.audio_codec,
            audio_bitrate=args.audio_bitrate,
            chapters=chapters,
        )
        probe = eng.verify_media_streams(out_path, require_video=True, require_audio=True)
        out_sha = eng.sha256_file(out_path)
    return {
        "status": "ok",
        "command": "media still-video",
        "schema_version": SCHEMA_VERSION,
        "image_path": i_path.resolve().as_posix(),
        "audio_path": a_path.resolve().as_posix(),
        "output_path": out_path.resolve().as_posix(),
        "sha256": out_sha,
        "still_video": meta,
        "chapters_count": len(probe.get("chapters") or []),
        "streams": [
            {"codec_type": s.get("codec_type"), "codec_name": s.get("codec_name"), "duration": s.get("duration")}
            for s in (probe.get("streams") or [])
        ],
    }


def build_parser() -> JsonArgumentParser:
    parser = JsonArgumentParser(
        prog="audio-compose",
        description="Deterministic, DAW-free audio editing, multitrack composition, and QA CLI for AI Agents.",
    )
    sub = parser.add_subparsers(dest="group", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check installed Python packages and FFmpeg filter capabilities")
    p_doc.set_defaults(handler=_cmd_doctor)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect audio metrics (LUFS, true peak, spectral bands, stereo ILD/ITD)")
    p_ins.add_argument("--input", required=True)
    p_ins.add_argument("--window-ms", type=float, default=250.0)
    p_ins.add_argument("--silence-db", type=float, default=-54.0)
    p_ins.add_argument("--stream", action="store_true", help="Use bounded-memory streaming inspection for long files")
    p_ins.add_argument("--block-s", type=float, default=10.0, help="Block duration in seconds for --stream mode")
    p_ins.add_argument("--ffmpeg-tp-check", action="store_true")
    p_ins.add_argument("--probe", action="store_true", help="Include raw ffprobe metadata")
    p_ins.add_argument("--json-out", default=None)
    p_ins.add_argument("--overwrite", action="store_true")
    p_ins.set_defaults(handler=_cmd_inspect)

    # analyze
    p_an = sub.add_parser("analyze", help="Streaming time-series acoustic measurements")
    an_sub = p_an.add_subparsers(dest="action", required=True)
    p_af = an_sub.add_parser("frames", help="Stream windowed frame telemetry (RMS, bands, ILD, corr, flux) to JSONL")
    p_af.add_argument("--input", required=True)
    p_af.add_argument("--out", required=True, help="Output JSONL file path")
    p_af.add_argument("--window-ms", type=float, default=100.0)
    p_af.add_argument("--hop-ms", type=float, default=20.0)
    p_af.add_argument("--highpass-hz", type=float, default=None, help="Optional parallel causal highpass analysis cutoff")
    p_af.add_argument("--bands", default=None, help="Optional custom band definitions JSON file")
    p_af.add_argument("--block-s", type=float, default=10.0)
    p_af.add_argument("--json-out", default=None)
    p_af.add_argument("--overwrite", action="store_true")
    p_af.set_defaults(handler=_cmd_analyze_frames)

    p_as = an_sub.add_parser("seam", help="Diagnose butt-join discontinuity, level step, and overlap phase correlation (pair or self-loop)")
    p_as.add_argument("--input", required=True, help="First audio file (or single file for self-loop seam inspection)")
    p_as.add_argument("--second", default=None, help="Optional second audio file (omit to inspect self-loop tail->head seam)")
    p_as.add_argument("--overlap-s", type=float, default=0.05, help="Overlap duration in seconds for crossfade correlation simulation")
    p_as.add_argument("--probe-s", type=float, default=0.05, help="Edge probe window in seconds for level/floor step measurement")
    p_as.add_argument("--allow-resample", action="store_true")
    p_as.add_argument("--json-out", default=None)
    p_as.add_argument("--overwrite", action="store_true")
    p_as.set_defaults(handler=_cmd_analyze_seam)

    # verify
    p_ver = sub.add_parser("verify", help="Verify an audio file against QA gates (exit code 2 on violation)")
    p_ver.add_argument("--input", required=True)
    p_ver.add_argument("--recipe", default=None, help="Optional recipe or previous JSON report with qa rules")
    p_ver.add_argument("--max-true-peak", type=float, default=None)
    p_ver.add_argument("--max-sample-peak", type=float, default=None)
    p_ver.add_argument("--max-clipped", type=int, default=None)
    p_ver.add_argument("--min-lufs", type=float, default=None)
    p_ver.add_argument("--max-lufs", type=float, default=None)
    p_ver.add_argument("--max-momentary-lufs", type=float, default=None)
    p_ver.add_argument("--max-short-term-lufs", type=float, default=None)
    p_ver.add_argument("--max-lra", type=float, default=None)
    p_ver.add_argument("--min-ild", type=float, default=None)
    p_ver.add_argument("--max-ild", type=float, default=None)
    p_ver.add_argument("--ffmpeg-tp-check", action="store_true")
    p_ver.set_defaults(handler=_cmd_verify)

    # visualize
    p_vis = sub.add_parser("visualize", help="Generate visual acoustic diagnostic sheets")
    vis_sub = p_vis.add_subparsers(dest="action", required=True)
    p_vs = vis_sub.add_parser("sheet", help="Render 2x2 PNG diagnostic sheet (waveform, spectrogram, loudness, stereo)")
    p_vs.add_argument("--input", required=True)
    p_vs.add_argument("--out", required=True)
    p_vs.add_argument("--json-out", default=None)
    p_vs.add_argument("--title", default=None)
    p_vs.add_argument("--width", type=int, default=1600)
    p_vs.add_argument("--height", type=int, default=1000)
    p_vs.add_argument("--overwrite", action="store_true")
    p_vs.set_defaults(handler=_cmd_visualize_sheet)

    # edit
    p_ed = sub.add_parser("edit", help="Sample-accurate editing primitives")
    ed_sub = p_ed.add_subparsers(dest="action", required=True)

    p_tr = ed_sub.add_parser("trim", help="Trim audio to [start_s, end_s) or [start_frame, end_frame) with bounded I/O")
    p_tr.add_argument("--input", required=True)
    p_tr.add_argument("--start-s", type=float, default=None)
    p_tr.add_argument("--end-s", type=float, default=None)
    p_tr.add_argument("--start-frame", type=int, default=None)
    p_tr.add_argument("--end-frame", type=int, default=None)
    _add_common_output_args(p_tr)
    p_tr.set_defaults(handler=_cmd_edit_trim_bounded)

    p_er = ed_sub.add_parser("export-ranges", help="Batch export [start_frame, end_frame) slices via bounded seekable I/O")
    p_er.add_argument("--input", required=True)
    p_er.add_argument("--ranges", required=True, help="JSON manifest containing 'ranges' array")
    p_er.add_argument("--out-dir", required=True)
    p_er.add_argument("--ext", default=".wav")
    p_er.add_argument("--subtype", default="FLOAT")
    p_er.add_argument("--bitrate", default="256k")
    p_er.add_argument("--dither", choices=["none", "tpdf"], default="none")
    p_er.add_argument("--seed", type=int, default=0)
    p_er.add_argument("--json-out", default=None)
    p_er.add_argument("--overwrite", action="store_true")
    p_er.set_defaults(handler=_cmd_edit_export_ranges)

    p_ts = ed_sub.add_parser("trim-silence", help="Trim leading/trailing silence")
    p_ts.add_argument("--input", required=True)
    p_ts.add_argument("--threshold-db", type=float, default=-50.0)
    p_ts.add_argument("--keep-pad-s", type=float, default=0.05)
    p_ts.add_argument("--mode", choices=["both", "start", "end"], default="both")
    _add_common_output_args(p_ts)
    p_ts.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "edit trim-silence", a,
            lambda e, b: e.trim_silence(b, threshold_db=a.threshold_db, keep_pad_s=a.keep_pad_s, mode=a.mode),
            recipe_extra={"threshold_db": a.threshold_db, "keep_pad_s": a.keep_pad_s, "mode": a.mode},
        )
    )

    p_sp = ed_sub.add_parser("split", help="Split audio at explicit timestamps (seconds)")
    p_sp.add_argument("--input", required=True)
    p_sp.add_argument("--at", nargs="+", required=True, help="Cut timestamps in seconds")
    p_sp.add_argument("--out-dir", required=True)
    p_sp.add_argument("--prefix", default=None)
    p_sp.add_argument("--ext", default=".wav")
    p_sp.add_argument("--subtype", default="FLOAT")
    p_sp.add_argument("--bitrate", default="256k")
    p_sp.add_argument("--json-out", default=None)
    p_sp.add_argument("--overwrite", action="store_true")
    p_sp.set_defaults(handler=lambda a: _cmd_edit_split(a, by_silence=False))

    p_sps = ed_sub.add_parser("split-silence", help="Split audio into non-silent segments")
    p_sps.add_argument("--input", required=True)
    p_sps.add_argument("--threshold-db", type=float, default=-50.0)
    p_sps.add_argument("--min-silence-s", type=float, default=0.30)
    p_sps.add_argument("--keep-pad-s", type=float, default=0.05)
    p_sps.add_argument("--min-segment-s", type=float, default=0.15)
    p_sps.add_argument("--out-dir", required=True)
    p_sps.add_argument("--prefix", default=None)
    p_sps.add_argument("--ext", default=".wav")
    p_sps.add_argument("--subtype", default="FLOAT")
    p_sps.add_argument("--bitrate", default="256k")
    p_sps.add_argument("--json-out", default=None)
    p_sps.add_argument("--overwrite", action="store_true")
    p_sps.set_defaults(handler=lambda a: _cmd_edit_split(a, by_silence=True))

    p_fd = ed_sub.add_parser("fade", help="Apply fade-in and/or fade-out")
    p_fd.add_argument("--input", required=True)
    p_fd.add_argument("--fade-in-s", type=float, default=0.0)
    p_fd.add_argument("--fade-out-s", type=float, default=0.0)
    p_fd.add_argument("--curve", choices=["equal_power", "linear", "cosine"], default="equal_power")
    _add_common_output_args(p_fd)
    p_fd.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "edit fade", a, lambda e, b: e.apply_fade(b, fade_in_s=a.fade_in_s, fade_out_s=a.fade_out_s, curve=a.curve),
            recipe_extra={"fade_in_s": a.fade_in_s, "fade_out_s": a.fade_out_s, "curve": a.curve},
        )
    )

    p_pd = ed_sub.add_parser("pad", help="Pad silence before and/or after audio")
    p_pd.add_argument("--input", required=True)
    p_pd.add_argument("--before-s", type=float, default=0.0)
    p_pd.add_argument("--after-s", type=float, default=0.0)
    _add_common_output_args(p_pd)
    p_pd.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "edit pad", a, lambda e, b: e.pad_audio(b, before_s=a.before_s, after_s=a.after_s),
            recipe_extra={"before_s": a.before_s, "after_s": a.after_s},
        )
    )

    p_gn = ed_sub.add_parser("gain", help="Apply linear gain (globally or within [start_s, end_s))")
    p_gn.add_argument("--input", required=True)
    p_gn.add_argument("--gain-db", type=float, required=True)
    p_gn.add_argument("--start-s", type=float, default=None)
    p_gn.add_argument("--end-s", type=float, default=None)
    p_gn.add_argument("--fade-ms", type=float, default=0.0, help="Smooth boundary ramp duration (ms) for local gain edits")
    _add_common_output_args(p_gn)
    p_gn.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "edit gain", a, lambda e, b: e.apply_gain(b, a.gain_db, start_s=a.start_s, end_s=a.end_s, fade_ms=a.fade_ms),
            recipe_extra={"gain_db": a.gain_db, "start_s": a.start_s, "end_s": a.end_s, "fade_ms": a.fade_ms},
        )
    )

    p_cc = ed_sub.add_parser("concat", help="Concatenate multiple audio files with crossfade or silence gap")
    p_cc.add_argument("--inputs", nargs="+", required=True)
    p_cc.add_argument("--crossfade-s", type=float, default=0.0)
    p_cc.add_argument("--gap-s", type=float, default=0.0)
    p_cc.add_argument("--curve", choices=["equal_power", "linear", "cosine", "adaptive"], default="equal_power")
    p_cc.add_argument("--sample-rate", type=int, default=None)
    p_cc.add_argument("--allow-resample", action="store_true")
    _add_common_output_args(p_cc)
    p_cc.set_defaults(handler=_cmd_edit_concat)

    p_rs = ed_sub.add_parser("resample", help="Explicitly resample audio via libsoxr")
    p_rs.add_argument("--input", required=True)
    p_rs.add_argument("--sample-rate", type=int, required=True)
    p_rs.add_argument("--quality", default="VHQ", choices=["QQ", "LQ", "MQ", "HQ", "VHQ"])
    _add_common_output_args(p_rs)
    p_rs.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "edit resample", a,
            lambda e, b: (e.resample_audio(b, a.sample_rate, quality=a.quality), {"target_sr": a.sample_rate, "quality": a.quality}),
            recipe_extra={"sample_rate": a.sample_rate, "quality": a.quality},
        )
    )

    # timeline
    p_tl = sub.add_parser("timeline", help="Declarative JSON/YAML multitrack timeline engine")
    tl_sub = p_tl.add_subparsers(dest="action", required=True)

    p_tlv = tl_sub.add_parser("validate", help="Validate timeline recipe and verify source hashes")
    p_tlv.add_argument("--recipe", required=True)
    p_tlv.set_defaults(handler=_cmd_timeline_validate)

    p_tlp = tl_sub.add_parser("preview", help="Render timeline + 2x2 diagnostic sheet PNG")
    p_tlp.add_argument("--recipe", required=True)
    p_tlp.add_argument("--audio-out", default=None, help="Preview audio path (default: <out>.wav)")
    _add_common_output_args(p_tlp, timeline_mode=True)
    p_tlp.set_defaults(handler=lambda a: _cmd_timeline_render(a, preview_mode=True))

    p_tlr = tl_sub.add_parser("render", help="Render final audio from a verified timeline recipe")
    p_tlr.add_argument("--recipe", required=True)
    p_tlr.add_argument("--sheet-out", default=None, help="Optional diagnostic PNG path")
    _add_common_output_args(p_tlr, timeline_mode=True)
    p_tlr.set_defaults(handler=lambda a: _cmd_timeline_render(a, preview_mode=False))

    # mix
    p_mx = sub.add_parser("mix", help="Quick mixing helpers compiled onto the timeline engine")
    mx_sub = p_mx.add_subparsers(dest="action", required=True)
    p_ov = mx_sub.add_parser("overlay", help="Overlay one audio clip onto a base track at a given offset")
    p_ov.add_argument("--base", required=True)
    p_ov.add_argument("--overlay", required=True)
    p_ov.add_argument("--at-s", type=float, default=0.0)
    p_ov.add_argument("--base-gain-db", type=float, default=0.0)
    p_ov.add_argument("--overlay-gain-db", type=float, default=0.0)
    p_ov.add_argument("--fade-in-s", type=float, default=0.0)
    p_ov.add_argument("--fade-out-s", type=float, default=0.0)
    p_ov.add_argument("--sample-rate", type=int, default=None)
    p_ov.add_argument("--allow-resample", action="store_true")
    _add_common_output_args(p_ov)
    p_ov.set_defaults(handler=_cmd_mix_overlay)

    # tone
    p_tn = sub.add_parser("tone", help="Tone shaping: highpass, lowpass, parametric/dynamic EQ, fingerprint, match-eq")
    tn_sub = p_tn.add_subparsers(dest="action", required=True)

    p_hp = tn_sub.add_parser("highpass", help="Apply Butterworth high-pass filter")
    p_hp.add_argument("--input", required=True)
    p_hp.add_argument("--cutoff-hz", type=float, required=True)
    p_hp.add_argument("--order", type=int, default=4)
    p_hp.add_argument("--zero-phase", action="store_true")
    p_hp.add_argument("--channels", choices=["both", "left", "right", "mid", "side"], default="both")
    _add_common_output_args(p_hp)
    p_hp.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "tone highpass", a,
            lambda e, b: e.highpass_filter(b, a.cutoff_hz, order=a.order, zero_phase=a.zero_phase, channels=a.channels),
            recipe_extra={"cutoff_hz": a.cutoff_hz, "order": a.order, "zero_phase": a.zero_phase, "channels": a.channels},
        )
    )

    p_lp = tn_sub.add_parser("lowpass", help="Apply Butterworth low-pass filter")
    p_lp.add_argument("--input", required=True)
    p_lp.add_argument("--cutoff-hz", type=float, required=True)
    p_lp.add_argument("--order", type=int, default=4)
    p_lp.add_argument("--zero-phase", action="store_true")
    p_lp.add_argument("--channels", choices=["both", "left", "right", "mid", "side"], default="both")
    _add_common_output_args(p_lp)
    p_lp.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "tone lowpass", a,
            lambda e, b: e.lowpass_filter(b, a.cutoff_hz, order=a.order, zero_phase=a.zero_phase, channels=a.channels),
            recipe_extra={"cutoff_hz": a.cutoff_hz, "order": a.order, "zero_phase": a.zero_phase, "channels": a.channels},
        )
    )

    p_eq = tn_sub.add_parser("eq", help="Apply RBJ parametric EQ (peaking, lowshelf, highshelf)")
    p_eq.add_argument("--input", required=True)
    p_eq.add_argument("--frequency-hz", type=float, required=True)
    p_eq.add_argument("--gain-db", type=float, required=True)
    p_eq.add_argument("--q", type=float, default=1.0)
    p_eq.add_argument("--filter-type", choices=["peaking", "lowshelf", "highshelf"], default="peaking")
    p_eq.add_argument("--channels", choices=["both", "left", "right", "mid", "side"], default="both")
    _add_common_output_args(p_eq)
    p_eq.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "tone eq", a,
            lambda e, b: e.parametric_eq(
                b, frequency_hz=a.frequency_hz, gain_db=a.gain_db, q=a.q, filter_type=a.filter_type, channels=a.channels
            ),
            recipe_extra={
                "frequency_hz": a.frequency_hz, "gain_db": a.gain_db, "q": a.q, "filter_type": a.filter_type, "channels": a.channels
            },
        )
    )

    p_deq = tn_sub.add_parser("dynamic-eq", help="Apply stereo-linked parametric dynamic EQ (cut or boost above threshold)")
    p_deq.add_argument("--input", required=True)
    p_deq.add_argument("--frequency-hz", type=float, required=True)
    p_deq.add_argument("--q", type=float, default=None, help="Filter Q (default: 2.0 for peaking, 0.7071 monotonic for lowshelf/highshelf)")
    p_deq.add_argument("--threshold-db", type=float, default=-24.0)
    p_deq.add_argument("--ratio", type=float, default=3.0)
    p_deq.add_argument("--range-db", type=float, default=-6.0, help="Max dynamic gain change in dB (negative=cut, positive=boost)")
    p_deq.add_argument("--attack-ms", type=float, default=5.0)
    p_deq.add_argument("--release-ms", type=float, default=60.0)
    p_deq.add_argument("--filter-type", choices=["peaking", "lowshelf", "highshelf"], default="peaking")
    p_deq.add_argument("--detect-low-hz", type=float, default=None)
    p_deq.add_argument("--detect-high-hz", type=float, default=None)
    p_deq.add_argument("--channels", choices=["both", "left", "right", "mid", "side"], default="both")
    _add_common_output_args(p_deq)
    p_deq.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "tone dynamic-eq", a,
            lambda e, b: e.dynamic_eq(
                b,
                frequency_hz=a.frequency_hz,
                q=a.q,
                threshold_db=a.threshold_db,
                ratio=a.ratio,
                range_db=a.range_db,
                attack_ms=a.attack_ms,
                release_ms=a.release_ms,
                filter_type=a.filter_type,
                detect_low_hz=a.detect_low_hz,
                detect_high_hz=a.detect_high_hz,
                channels=a.channels,
            ),
            recipe_extra={
                "frequency_hz": a.frequency_hz,
                "q": a.q,
                "threshold_db": a.threshold_db,
                "ratio": a.ratio,
                "range_db": a.range_db,
                "attack_ms": a.attack_ms,
                "release_ms": a.release_ms,
                "filter_type": a.filter_type,
                "detect_low_hz": a.detect_low_hz,
                "detect_high_hz": a.detect_high_hz,
                "channels": a.channels,
            },
        )
    )

    p_fp = tn_sub.add_parser("fingerprint", help="Extract smoothed log-frequency spectral fingerprint JSON")
    p_fp.add_argument("--input", required=True)
    p_fp.add_argument("--out", required=True)
    p_fp.add_argument("--bands-per-octave", type=int, default=3)
    p_fp.add_argument("--overwrite", action="store_true")
    p_fp.set_defaults(handler=_cmd_tone_fingerprint)

    p_meq = tn_sub.add_parser("match-eq", help="Align macro spectral envelope to a reference audio or fingerprint JSON")
    p_meq.add_argument("--input", required=True)
    p_meq.add_argument("--reference", required=True, help="Reference audio file or fingerprint JSON")
    p_meq.add_argument("--strength", type=float, default=0.75)
    p_meq.add_argument("--max-gain-db", type=float, default=6.0)
    p_meq.add_argument("--min-freq-hz", type=float, default=60.0)
    p_meq.add_argument("--max-freq-hz", type=float, default=16000.0)
    p_meq.add_argument("--fir-taps", type=int, default=1025)
    _add_common_output_args(p_meq)
    p_meq.set_defaults(handler=_cmd_tone_match_eq)

    p_sdeq = tn_sub.add_parser("sidechain-dynamic-eq", help="Apply external sidechain dynamic EQ keyed by a second audio file")
    p_sdeq.add_argument("--input", required=True, help="Target audio file to shape")
    p_sdeq.add_argument("--sidechain", required=True, help="Key/sidechain audio file driving dynamic gain")
    p_sdeq.add_argument("--frequency-hz", type=float, required=True)
    p_sdeq.add_argument("--q", type=float, default=None, help="Filter Q (default: 2.0 for peaking, 0.7071 monotonic for shelves)")
    p_sdeq.add_argument("--threshold-db", type=float, default=-30.0)
    p_sdeq.add_argument("--ratio", type=float, default=4.0)
    p_sdeq.add_argument("--range-db", type=float, default=-4.0)
    p_sdeq.add_argument("--attack-ms", type=float, default=15.0)
    p_sdeq.add_argument("--release-ms", type=float, default=120.0)
    p_sdeq.add_argument("--filter-type", choices=["peaking", "lowshelf", "highshelf"], default="peaking")
    p_sdeq.add_argument("--detect-low-hz", type=float, default=None)
    p_sdeq.add_argument("--detect-high-hz", type=float, default=None)
    p_sdeq.add_argument("--channels", choices=["both", "left", "right", "mid", "side"], default="both")
    p_sdeq.add_argument("--allow-resample", action="store_true")
    _add_common_output_args(p_sdeq)
    p_sdeq.set_defaults(handler=_cmd_tone_sidechain_dynamic_eq)

    # restore
    p_re = sub.add_parser("restore", help="Audio restoration: spectral denoise, dynamic de-esser, and click repair")
    re_sub = p_re.add_subparsers(dest="action", required=True)

    p_dn = re_sub.add_parser("denoise", help="Deterministic STFT spectral-gating denoise")
    p_dn.add_argument("--input", required=True)
    p_dn.add_argument("--noise-clip", default=None, help="Optional separate noise-only WAV clip")
    p_dn.add_argument("--noise-start-s", type=float, default=None)
    p_dn.add_argument("--noise-end-s", type=float, default=None)
    p_dn.add_argument("--prop-decrease", type=float, default=0.70)
    p_dn.add_argument("--threshold-sigma", type=float, default=1.5)
    p_dn.add_argument("--protect-above-hz", type=float, default=None, help="Protect upper-band air above this Hz")
    p_dn.add_argument("--stereo-linked", action="store_true", help="Share a single stereo time-frequency gain mask to preserve ILD")
    _add_common_output_args(p_dn)
    p_dn.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "restore denoise", a,
            lambda e, b: e.spectral_denoise(
                b,
                noise_buf=e.load_audio(a.noise_clip, target_sr=b.sample_rate) if a.noise_clip else None,
                noise_start_s=a.noise_start_s,
                noise_end_s=a.noise_end_s,
                prop_decrease=a.prop_decrease,
                threshold_sigma=a.threshold_sigma,
                protect_above_hz=a.protect_above_hz,
                stereo_linked=a.stereo_linked,
            ),
            extra_inputs=[Path(a.noise_clip)] if a.noise_clip else [],
            recipe_extra={
                "noise_clip": Path(a.noise_clip).resolve().as_posix() if a.noise_clip else None,
                "noise_start_s": a.noise_start_s,
                "noise_end_s": a.noise_end_s,
                "prop_decrease": a.prop_decrease,
                "threshold_sigma": a.threshold_sigma,
                "protect_above_hz": a.protect_above_hz,
                "stereo_linked": a.stereo_linked,
            },
        )
    )

    p_de = re_sub.add_parser("deess", help="Split-band stereo-linked dynamic de-esser")
    p_de.add_argument("--input", required=True)
    p_de.add_argument("--low-hz", type=float, default=4500.0)
    p_de.add_argument("--high-hz", type=float, default=9500.0)
    p_de.add_argument("--threshold-db", type=float, default=-24.0)
    p_de.add_argument("--ratio", type=float, default=4.0)
    p_de.add_argument("--max-reduction-db", type=float, default=6.0)
    p_de.add_argument("--attack-ms", type=float, default=3.0)
    p_de.add_argument("--release-ms", type=float, default=40.0)
    _add_common_output_args(p_de)
    p_de.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "restore deess", a,
            lambda e, b: e.dynamic_deesser(
                b,
                low_hz=a.low_hz,
                high_hz=a.high_hz,
                threshold_db=a.threshold_db,
                ratio=a.ratio,
                max_reduction_db=a.max_reduction_db,
                attack_ms=a.attack_ms,
                release_ms=a.release_ms,
            ),
            recipe_extra={
                "low_hz": a.low_hz,
                "high_hz": a.high_hz,
                "threshold_db": a.threshold_db,
                "ratio": a.ratio,
                "max_reduction_db": a.max_reduction_db,
                "attack_ms": a.attack_ms,
                "release_ms": a.release_ms,
            },
        )
    )

    p_dc = re_sub.add_parser("declick", help="Repair isolated clicks/discontinuities locally (bit-exact outside repaired spans)")
    p_dc.add_argument("--input", required=True)
    p_dc.add_argument("--regions", default=None, help="Optional JSON file from 'events clicks' or explicit regions list")
    p_dc.add_argument("--threshold-sigma", type=float, default=6.0)
    p_dc.add_argument("--max-click-ms", type=float, default=15.0)
    p_dc.add_argument("--min-level-db", type=float, default=-50.0)
    p_dc.add_argument("--pad-ms", type=float, default=0.5)
    p_dc.add_argument("--diff-out", default=None, help="Optional WAV output containing strictly the removed signal residual")
    _add_common_output_args(p_dc)
    p_dc.set_defaults(handler=_cmd_restore_declick)

    # dynamics
    p_dy = sub.add_parser("dynamics", help="Stereo-linked loudness & dynamics control")
    dy_sub = p_dy.add_subparsers(dest="action", required=True)

    p_nm = dy_sub.add_parser("normalize", help="Normalize integrated LUFS with true-peak ceiling guard")
    p_nm.add_argument("--input", required=True)
    p_nm.add_argument("--target-lufs", type=float, default=-23.0)
    p_nm.add_argument("--peak-ceiling", type=float, default=-1.0)
    p_nm.add_argument("--no-clamp-peak", action="store_true")
    _add_common_output_args(p_nm)
    p_nm.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "dynamics normalize", a,
            lambda e, b: e.normalize_lufs(
                b, target_lufs=a.target_lufs, max_true_peak_dbtp=a.peak_ceiling, clamp_to_peak=not a.no_clamp_peak
            ),
            recipe_extra={"target_lufs": a.target_lufs, "peak_ceiling": a.peak_ceiling},
        )
    )

    p_mr = dy_sub.add_parser("match-rms", help="Match overall or active-region RMS in dBFS with true-peak guard")
    p_mr.add_argument("--input", required=True)
    p_mr.add_argument("--target-rms-dbfs", type=float, required=True)
    p_mr.add_argument("--peak-ceiling", type=float, default=-1.0)
    p_mr.add_argument("--active-threshold-db", type=float, default=None, help="Measure RMS only on active windows above this dBFS")
    p_mr.add_argument("--channel", choices=["all", "left", "right", "max"], default="all")
    _add_common_output_args(p_mr)
    p_mr.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "dynamics match-rms", a,
            lambda e, b: e.match_rms(
                b,
                target_rms_dbfs=a.target_rms_dbfs,
                max_true_peak_dbtp=a.peak_ceiling,
                active_threshold_db=a.active_threshold_db,
                channel=a.channel,
            ),
            recipe_extra={
                "target_rms_dbfs": a.target_rms_dbfs,
                "peak_ceiling": a.peak_ceiling,
                "active_threshold_db": a.active_threshold_db,
                "channel": a.channel,
            },
        )
    )

    p_cp = dy_sub.add_parser("compress", help="Stereo-linked soft-knee compressor")
    p_cp.add_argument("--input", required=True)
    p_cp.add_argument("--threshold-db", type=float, default=-20.0)
    p_cp.add_argument("--ratio", type=float, default=3.0)
    p_cp.add_argument("--knee-db", type=float, default=6.0)
    p_cp.add_argument("--attack-ms", type=float, default=10.0)
    p_cp.add_argument("--release-ms", type=float, default=120.0)
    p_cp.add_argument("--makeup-db", type=float, default=0.0)
    _add_common_output_args(p_cp)
    p_cp.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "dynamics compress", a,
            lambda e, b: e.compress_stereo_linked(
                b, threshold_db=a.threshold_db, ratio=a.ratio, knee_db=a.knee_db,
                attack_ms=a.attack_ms, release_ms=a.release_ms, makeup_db=a.makeup_db,
            ),
            recipe_extra={"threshold_db": a.threshold_db, "ratio": a.ratio, "makeup_db": a.makeup_db},
        )
    )

    p_lm = dy_sub.add_parser("limit", help="Stereo-linked lookahead true-peak limiter")
    p_lm.add_argument("--input", required=True)
    p_lm.add_argument("--ceiling-dbtp", type=float, default=-1.0)
    p_lm.add_argument("--lookahead-ms", type=float, default=5.0)
    p_lm.add_argument("--release-ms", type=float, default=60.0)
    _add_common_output_args(p_lm)
    p_lm.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "dynamics limit", a,
            lambda e, b: e.limit_true_peak(
                b, ceiling_dbtp=a.ceiling_dbtp, lookahead_ms=a.lookahead_ms, release_ms=a.release_ms
            ),
            recipe_extra={"ceiling_dbtp": a.ceiling_dbtp},
        )
    )

    # stereo
    p_st = sub.add_parser("stereo", help="Stereo & binaural spatial controls")
    st_sub = p_st.add_subparsers(dest="action", required=True)

    p_sw = st_sub.add_parser("swap", help="Swap left and right channels")
    p_sw.add_argument("--input", required=True)
    _add_common_output_args(p_sw)
    p_sw.set_defaults(handler=lambda a: _run_single_input_transform("stereo swap", a, lambda e, b: e.swap_channels(b)))

    p_bl = st_sub.add_parser("balance", help="Adjust left and right channel gains independently (dB)")
    p_bl.add_argument("--input", required=True)
    p_bl.add_argument("--left-db", type=float, default=0.0)
    p_bl.add_argument("--right-db", type=float, default=0.0)
    _add_common_output_args(p_bl)
    p_bl.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "stereo balance", a, lambda e, b: e.apply_balance(b, left_db=a.left_db, right_db=a.right_db),
            recipe_extra={"left_db": a.left_db, "right_db": a.right_db},
        )
    )

    p_pn = st_sub.add_parser("pan", help="Pan audio (-1.0 left to +1.0 right)")
    p_pn.add_argument("--input", required=True)
    p_pn.add_argument("--pan", type=float, required=True)
    p_pn.add_argument("--law", choices=["constant_power", "linear"], default="constant_power")
    _add_common_output_args(p_pn)
    p_pn.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "stereo pan", a, lambda e, b: e.apply_pan(b, a.pan, law=a.law),
            recipe_extra={"pan": a.pan, "law": a.law},
        )
    )

    p_wd = st_sub.add_parser("width", help="Mid-side stereo width (0=mono, 1=original, >1=wider)")
    p_wd.add_argument("--input", required=True)
    p_wd.add_argument("--width", type=float, required=True)
    _add_common_output_args(p_wd)
    p_wd.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "stereo width", a, lambda e, b: e.apply_stereo_width(b, a.width),
            recipe_extra={"width": a.width},
        )
    )

    p_il = st_sub.add_parser("ild", help="Set or shift Interaural Level Difference (+dB = left louder)")
    p_il.add_argument("--input", required=True)
    p_il.add_argument("--ild-db", type=float, required=True)
    p_il.add_argument("--mode", choices=["delta", "target"], default="delta")
    p_il.add_argument("--no-preserve-energy", action="store_true")
    _add_common_output_args(p_il)
    p_il.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "stereo ild", a,
            lambda e, b: e.apply_ild(b, a.ild_db, mode=a.mode, preserve_energy=not a.no_preserve_energy),
            recipe_extra={"ild_db": a.ild_db, "mode": a.mode},
        )
    )

    p_it = st_sub.add_parser("itd", help="Apply sub-sample Interaural Time Difference (+ms delays right / source left)")
    p_it.add_argument("--input", required=True)
    p_it.add_argument("--itd-ms", type=float, required=True)
    _add_common_output_args(p_it)
    p_it.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "stereo itd", a, lambda e, b: e.apply_itd(b, a.itd_ms),
            recipe_extra={"itd_ms": a.itd_ms},
        )
    )

    p_bn = st_sub.add_parser("binaural", help="Spatialize audio to binaural stereo using an external SOFA HRTF file")
    p_bn.add_argument("--input", required=True)
    p_bn.add_argument("--sofa", required=True, help="Path to a standard .sofa HRTF dataset")
    p_bn.add_argument("--azimuth-deg", type=float, default=0.0, help="Horizontal azimuth rotation in degrees (FFmpeg sofalizer convention)")
    p_bn.add_argument("--elevation-deg", type=float, default=0.0, help="Vertical elevation in degrees [-90, 90]")
    p_bn.add_argument("--radius-m", type=float, default=None, help="Optional source radius in meters (for multi-distance SOFA datasets)")
    p_bn.add_argument("--gain-db", type=float, default=0.0, help="Output gain adjustment inside sofalizer (dB)")
    p_bn.add_argument("--conv-type", choices=["freq", "time"], default="freq", help="Convolution domain (freq or time)")
    p_bn.add_argument("--no-interpolate", action="store_true", help="Disable HRTF interpolation between neighboring angles")
    p_bn.add_argument("--no-normalize", action="store_true", help="Disable sofalizer internal IR normalization")
    _add_common_output_args(p_bn)
    p_bn.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "stereo binaural",
            a,
            lambda e, b: e.apply_binaural_sofa(
                b,
                sofa_path=a.sofa,
                azimuth_deg=a.azimuth_deg,
                elevation_deg=a.elevation_deg,
                radius_m=a.radius_m,
                gain_db=a.gain_db,
                interpolate=not a.no_interpolate,
                normalize=not a.no_normalize,
                conv_type=a.conv_type,
            ),
            extra_inputs=[Path(a.sofa)],
            recipe_extra={
                "sofa_path": Path(a.sofa).resolve().as_posix(),
                "azimuth_deg": a.azimuth_deg,
                "elevation_deg": a.elevation_deg,
                "radius_m": a.radius_m,
                "gain_db": a.gain_db,
                "interpolate": not a.no_interpolate,
                "normalize": not a.no_normalize,
                "conv_type": a.conv_type,
            },
        )
    )

    # plugin (optional detachable VST3 host)
    p_pl = sub.add_parser("plugin", help="Optional detachable VST3 plugin host (list, inspect, apply)")
    pl_sub = p_pl.add_subparsers(dest="action", required=True)

    p_pll = pl_sub.add_parser("list", help="List available local and system VST3 plugins")
    p_pll.add_argument("--plugin-dir", action="append", default=None, help="Additional directory to scan for .vst3 plugins")
    p_pll.add_argument("--no-system-dirs", action="store_true", help="Scan only explicit/env/local plugins/ directories")
    p_pll.set_defaults(handler=_cmd_plugin_list)

    p_pli = pl_sub.add_parser("inspect", help="Inspect parameter schema of a local or system VST3 plugin")
    p_pli.add_argument("--plugin", required=True, help="Explicit .vst3 path or plugin name discovered in plugin dirs")
    p_pli.add_argument("--plugin-dir", action="append", default=None, help="Additional directory to search for plugins")
    p_pli.add_argument("--no-system-dirs", action="store_true", help="Search only explicit/env/local plugins/ directories")
    p_pli.add_argument("--all-values", action="store_true", help="Emit complete valid_values lists instead of previews")
    p_pli.set_defaults(handler=_cmd_plugin_inspect)

    p_pla = pl_sub.add_parser("apply", help="Process audio offline through a local or system VST3 plugin")
    p_pla.add_argument("--input", required=True)
    p_pla.add_argument("--plugin", required=True, help="Explicit .vst3 path or plugin name discovered in plugin dirs")
    p_pla.add_argument("--params-json", default=None, help="JSON object string or path to JSON file of plugin parameters")
    p_pla.add_argument("--param", action="append", default=None, help="Repeatable key=value parameter override (JSON-typed or string)")
    p_pla.add_argument("--input-gain-db", type=float, default=0.0, help="Pre-plugin headroom gain in dB")
    p_pla.add_argument("--output-gain-db", type=float, default=0.0, help="Post-plugin makeup gain in dB")
    p_pla.add_argument("--warmup-s", type=float, default=0.25, help="Silent warm-up duration (s) to settle plugin smoothers")
    p_pla.add_argument("--tail-s", type=float, default=0.0, help="Extra trailing silence (s) fed through plugin for ring-out")
    p_pla.add_argument("--keep-tail", action="store_true", help="Keep trailing tail_s frames instead of trimming to input length")
    p_pla.add_argument("--no-force-stereo", action="store_true", help="Keep mono inputs mono instead of duplicating to stereo")
    p_pla.add_argument("--plugin-dir", action="append", default=None, help="Additional directory to search for plugins")
    p_pla.add_argument("--no-system-dirs", action="store_true", help="Search only explicit/env/local plugins/ directories")
    _add_common_output_args(p_pla)
    p_pla.set_defaults(handler=_cmd_plugin_apply)

    # time
    p_tm = sub.add_parser("time", help="Time-stretch and pitch-shift via FFmpeg Rubber Band")
    tm_sub = p_tm.add_subparsers(dest="action", required=True)

    def _run_time_stretch(e: Any, b: Any, a: Any) -> tuple[Any, dict[str, Any]]:
        out = e.rubberband_transform(b, tempo=a.tempo, formant=a.formant, channels=a.channels)
        return out, {
            "tempo": a.tempo,
            "formant": a.formant,
            "channels_requested": a.channels,
            "channels_resolved": out.metadata.get("channels_resolved", a.channels),
        }

    def _run_time_pitch(e: Any, b: Any, a: Any) -> tuple[Any, dict[str, Any]]:
        out = e.rubberband_transform(b, pitch_semitones=a.semitones, formant=a.formant, channels=a.channels)
        return out, {
            "semitones": a.semitones,
            "formant": a.formant,
            "channels_requested": a.channels,
            "channels_resolved": out.metadata.get("channels_resolved", a.channels),
        }

    p_ts2 = tm_sub.add_parser("stretch", help="Change tempo without altering pitch (e.g. 0.95 = 5% slower)")
    p_ts2.add_argument("--input", required=True)
    p_ts2.add_argument("--tempo", type=float, required=True)
    p_ts2.add_argument("--formant", choices=["preserved", "shifted"], default="preserved")
    p_ts2.add_argument(
        "--channels",
        choices=["auto", "apart", "together"],
        default="auto",
        help="Stereo coupling mode: 'auto' uses 'apart' when |ILD| >= 12 dB to avoid Mid/Side bleed",
    )
    _add_common_output_args(p_ts2)
    p_ts2.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "time stretch", a,
            lambda e, b: _run_time_stretch(e, b, a),
            recipe_extra={"tempo": a.tempo, "formant": a.formant, "channels": a.channels},
        )
    )

    p_pt = tm_sub.add_parser("pitch", help="Shift pitch in semitones without altering duration")
    p_pt.add_argument("--input", required=True)
    p_pt.add_argument("--semitones", type=float, required=True)
    p_pt.add_argument("--formant", choices=["preserved", "shifted"], default="preserved")
    p_pt.add_argument(
        "--channels",
        choices=["auto", "apart", "together"],
        default="auto",
        help="Stereo coupling mode: 'auto' uses 'apart' when |ILD| >= 12 dB to avoid Mid/Side bleed",
    )
    _add_common_output_args(p_pt)
    p_pt.set_defaults(
        handler=lambda a: _run_single_input_transform(
            "time pitch", a,
            lambda e, b: _run_time_pitch(e, b, a),
            recipe_extra={"semitones": a.semitones, "formant": a.formant, "channels": a.channels},
        )
    )

    # events
    p_ev = sub.add_parser("events", help="Detect silence intervals and acoustic onset/transient timestamps")
    ev_sub = p_ev.add_subparsers(dest="action", required=True)

    p_es = ev_sub.add_parser("silence", help="Export silence intervals as JSON or CSV")
    p_es.add_argument("--input", required=True)
    p_es.add_argument("--threshold-db", type=float, default=-50.0)
    p_es.add_argument("--min-silence-s", type=float, default=0.25)
    p_es.add_argument("--out", default=None)
    p_es.add_argument("--overwrite", action="store_true")
    p_es.set_defaults(handler=lambda a: _cmd_events(a, kind="silence"))

    p_eo = ev_sub.add_parser("onset", help="Export transient/onset timestamps with stereo dominance as JSON or CSV")
    p_eo.add_argument("--input", required=True)
    p_eo.add_argument("--hop-ms", type=float, default=10.0)
    p_eo.add_argument("--threshold-sigma", type=float, default=2.0)
    p_eo.add_argument("--min-gap-s", type=float, default=0.12)
    p_eo.add_argument("--min-level-db", type=float, default=-55.0)
    p_eo.add_argument("--out", default=None)
    p_eo.add_argument("--overwrite", action="store_true")
    p_eo.set_defaults(handler=lambda a: _cmd_events(a, kind="onset"))

    p_ec = ev_sub.add_parser("clicks", help="Detect isolated clicks/impulses/discontinuities as JSON or CSV")
    p_ec.add_argument("--input", required=True)
    p_ec.add_argument("--threshold-sigma", type=float, default=6.0)
    p_ec.add_argument("--max-click-ms", type=float, default=15.0)
    p_ec.add_argument("--min-level-db", type=float, default=-50.0)
    p_ec.add_argument("--merge-gap-ms", type=float, default=5.0)
    p_ec.add_argument("--out", default=None)
    p_ec.add_argument("--overwrite", action="store_true")
    p_ec.set_defaults(handler=lambda a: _cmd_events(a, kind="clicks"))

    # media
    p_md = sub.add_parser("media", help="Audio-video alignment, extraction, muxing, and still-image video export")
    md_sub = p_md.add_subparsers(dest="action", required=True)

    p_ex = md_sub.add_parser("extract", help="Extract audio track from video container to WAV")
    p_ex.add_argument("--input", required=True)
    p_ex.add_argument("--out", required=True)
    p_ex.add_argument("--sample-rate", type=int, default=None)
    p_ex.add_argument("--subtype", default="FLOAT", choices=["FLOAT", "PCM_24", "PCM_16", "PCM_32"])
    p_ex.add_argument("--overwrite", action="store_true")
    p_ex.set_defaults(handler=_cmd_media_extract)

    p_mxv = md_sub.add_parser("mux", help="Mux audio onto video with optional sync offset (seconds)")
    p_mxv.add_argument("--video", required=True)
    p_mxv.add_argument("--audio", required=True)
    p_mxv.add_argument("--out", required=True)
    p_mxv.add_argument("--offset-s", type=float, default=0.0, help="Positive delays audio relative to video")
    p_mxv.add_argument("--audio-codec", default="aac")
    p_mxv.add_argument("--audio-bitrate", default="256k")
    p_mxv.add_argument("--shortest", action="store_true")
    p_mxv.add_argument("--overwrite", action="store_true")
    p_mxv.set_defaults(handler=_cmd_media_mux)

    p_sv = md_sub.add_parser("still-video", help="Package audio + static cover image into MP4 with optional chapters")
    p_sv.add_argument("--image", required=True)
    p_sv.add_argument("--audio", required=True)
    p_sv.add_argument("--out", required=True)
    p_sv.add_argument("--fps", type=int, default=24)
    p_sv.add_argument("--audio-codec", default="aac")
    p_sv.add_argument("--audio-bitrate", default="256k")
    p_sv.add_argument("--chapters", default=None, help="Optional JSON file with [{start_s, title}, ...]")
    p_sv.add_argument("--overwrite", action="store_true")
    p_sv.set_defaults(handler=_cmd_media_still_video)

    return parser


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="strict")
            except Exception:
                pass


def _print_json_safe(payload: dict[str, Any]) -> None:
    try:
        from audio_engine.model import dumps_strict_json
        text = dumps_strict_json(payload)
    except Exception:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    try:
        print(text)
    except UnicodeEncodeError:
        sys.stdout.buffer.write((text + "\n").encode("utf-8"))
        sys.stdout.buffer.flush()


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        result = args.handler(args)
        _print_json_safe(result)
        return 0 if result.get("status") == "ok" else 1
    except _ArgparseValidationError as exc:
        _print_json_safe({"status": "error", "error": str(exc)})
        return 1
    except SystemExit as exc:
        # --help exits with code 0 cleanly; any non-zero SystemExit maps to exit code 1
        code = int(exc.code) if isinstance(exc.code, int) else 1
        return 0 if code == 0 else 1
    except Exception as exc:
        if exc.__class__.__name__ == "QualityGateError":
            payload = getattr(exc, "report", None) or {
                "status": "quality_gate_failed",
                "error": str(exc),
                "violations": getattr(exc, "violations", []),
                "suggest": getattr(exc, "suggest", []),
            }
            _print_json_safe(payload)
            return 2
        details = getattr(exc, "details", None)
        payload = {"status": "error", "error": str(exc)}
        if details:
            payload["details"] = details
        _print_json_safe(payload)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
