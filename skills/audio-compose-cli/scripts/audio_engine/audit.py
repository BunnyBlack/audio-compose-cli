"""Disk readback audit, local-edit invariance checks, strict QA gate evaluation, and atomic output orchestration."""

from __future__ import annotations

import math
import platform
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import analyze_buffer
from .diagnostics import render_diagnostic_sheet
from .ffmpeg import measure_ebur128_ffmpeg
from .io import load_audio, save_audio
from .model import (
    AudioBuffer,
    QualityGateError,
    SCHEMA_VERSION,
    TOOL_VERSION,
    ValidationError,
    dumps_strict_json,
    file_transaction,
    sha256_file,
    sha256_pcm,
    validate_distinct_paths,
)

ALLOWED_QA_KEYS = {
    "max_true_peak_dbtp",
    "max_clipped_samples",
    "require_finite",
    "min_lufs",
    "max_lufs",
    "min_ild_db",
    "max_ild_db",
}


def _finite_threshold(name: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ValidationError(f"QA threshold {name!r} must be numeric, got boolean")
    val = float(value)
    if not math.isfinite(val):
        raise ValidationError(f"QA threshold {name!r} must be finite, got {value!r}")
    return val


def evaluate_qa_gate(
    metrics: dict[str, Any],
    qa_rules: dict[str, Any] | None,
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    """Evaluate acoustic metrics against strict QA rules; unavailable required metrics fail explicitly."""
    if not qa_rules:
        return True, [], []

    unknown = set(qa_rules.keys()) - ALLOWED_QA_KEYS
    if unknown:
        raise ValidationError(f"Unknown QA rule keys: {sorted(unknown)}")

    violations: list[dict[str, Any]] = []
    suggest: list[str] = []
    frames = int(metrics.get("frames", 0))

    if qa_rules.get("require_finite", True):
        nf = int(metrics.get("nonfinite_samples", 0))
        if nf > 0:
            violations.append({"rule": "require_finite", "actual": nf, "expected": 0})
            suggest.append("Inspect filter stability or input samples for NaN/Infinity values.")

    if qa_rules.get("max_clipped_samples") is not None:
        max_clip = int(_finite_threshold("max_clipped_samples", qa_rules["max_clipped_samples"]))
        if max_clip < 0:
            raise ValidationError("max_clipped_samples must be >= 0")
        if frames == 0:
            violations.append({"rule": "max_clipped_samples", "actual": None, "limit": max_clip, "reason": "empty_audio"})
            suggest.append("Audio contains zero frames; cannot verify clipping.")
        else:
            actual_clip = int(metrics.get("clipped_samples", 0))
            if actual_clip > max_clip:
                violations.append({"rule": "max_clipped_samples", "actual": actual_clip, "limit": max_clip})
                suggest.append("Reduce gain or apply 'dynamics limit' before rendering.")

    if qa_rules.get("max_true_peak_dbtp") is not None:
        limit_tp = _finite_threshold("max_true_peak_dbtp", qa_rules["max_true_peak_dbtp"])
        actual_tp = metrics.get("true_peak_dbtp")
        if frames == 0 or actual_tp is None:
            violations.append({
                "rule": "max_true_peak_dbtp",
                "actual": None,
                "limit": limit_tp,
                "reason": "empty_audio" if frames == 0 else "true_peak_unavailable",
            })
            suggest.append("True peak is unavailable (empty audio or digital silence); verify non-silent audio content.")
        elif float(actual_tp) > limit_tp + 1e-3:
            violations.append({"rule": "max_true_peak_dbtp", "actual": actual_tp, "limit": limit_tp})
            suggest.append(
                f"True peak {actual_tp:.2f} dBTP exceeds limit {limit_tp:.2f} dBTP; "
                f"reduce gain by at least {float(actual_tp) - limit_tp + 0.1:.2f} dB or add 'dynamics limit'."
            )

    lufs = metrics.get("integrated_lufs")
    if qa_rules.get("min_lufs") is not None:
        min_l = _finite_threshold("min_lufs", qa_rules["min_lufs"])
        if lufs is None:
            violations.append({
                "rule": "min_lufs",
                "actual": None,
                "limit": min_l,
                "reason": metrics.get("lufs_note") or "metric_unavailable",
            })
            suggest.append("Integrated LUFS is unavailable (silence or < 0.4s); verify signal level and duration.")
        elif float(lufs) < min_l:
            violations.append({"rule": "min_lufs", "actual": lufs, "limit": min_l})
            suggest.append("Increase level via 'dynamics normalize' or 'dynamics compress' + 'limit'.")

    if qa_rules.get("max_lufs") is not None:
        max_l = _finite_threshold("max_lufs", qa_rules["max_lufs"])
        if lufs is None:
            violations.append({
                "rule": "max_lufs",
                "actual": None,
                "limit": max_l,
                "reason": metrics.get("lufs_note") or ("empty_audio" if frames == 0 else "metric_unavailable"),
            })
            suggest.append("Integrated LUFS is unavailable (silence or < 0.4s); cannot certify max_lufs.")
        elif float(lufs) > max_l:
            violations.append({"rule": "max_lufs", "actual": lufs, "limit": max_l})
            suggest.append("Lower master gain or normalize to a quieter LUFS target.")

    stereo = metrics.get("stereo") or {}
    ild = stereo.get("ild_db")
    if qa_rules.get("min_ild_db") is not None:
        min_ild = _finite_threshold("min_ild_db", qa_rules["min_ild_db"])
        if ild is None:
            violations.append({
                "rule": "min_ild_db",
                "actual": None,
                "limit": min_ild,
                "reason": "stereo_ild_unavailable",
            })
            suggest.append("ILD requires 2-channel stereo audio with non-silent channels.")
        elif float(ild) < min_ild:
            violations.append({"rule": "min_ild_db", "actual": ild, "limit": min_ild})
            suggest.append("Adjust stereo balance or ILD toward the left channel.")

    if qa_rules.get("max_ild_db") is not None:
        max_ild = _finite_threshold("max_ild_db", qa_rules["max_ild_db"])
        if ild is None:
            violations.append({
                "rule": "max_ild_db",
                "actual": None,
                "limit": max_ild,
                "reason": "stereo_ild_unavailable",
            })
            suggest.append("ILD requires 2-channel stereo audio with non-silent channels.")
        elif float(ild) > max_ild:
            violations.append({"rule": "max_ild_db", "actual": ild, "limit": max_ild})
            suggest.append("Adjust stereo balance or ILD toward the right channel.")

    return len(violations) == 0, violations, suggest


def verify_disk_readback(
    out_path: Path,
    expected_buf: AudioBuffer,
    *,
    subtype: str = "FLOAT",
    input_buf: AudioBuffer | None = None,
    edit_regions_frames: list[tuple[int, int]] | None = None,
    cross_check_ffmpeg: bool = False,
) -> dict[str, Any]:
    """Re-open rendered audio from disk and verify format, length, exact float samples, and local invariance."""
    reloaded = load_audio(out_path)
    ext = out_path.suffix.lower()
    is_lossless_float = (ext == ".wav" and subtype.upper() in {"FLOAT", "DOUBLE"})

    checks: dict[str, Any] = {
        "disk_readback": True,
        "sample_rate_match": reloaded.sample_rate == expected_buf.sample_rate,
        "channels_match": reloaded.channels == expected_buf.channels,
        "frames_match": reloaded.frames == expected_buf.frames,
        "exact_float_match": None,
        "changed_samples_outside_edit_region": None,
    }
    if not (checks["sample_rate_match"] and checks["channels_match"]):
        raise ValidationError(
            f"Readback format mismatch for {out_path}: got {reloaded.sample_rate}Hz/{reloaded.channels}ch, "
            f"expected {expected_buf.sample_rate}Hz/{expected_buf.channels}ch"
        )
    if ext in {".wav", ".flac"} and not checks["frames_match"]:
        raise ValidationError(
            f"Readback frame count mismatch for {out_path}: got {reloaded.frames}, expected {expected_buf.frames}"
        )

    if is_lossless_float:
        exact = bool(np.array_equal(reloaded.samples, expected_buf.samples))
        checks["exact_float_match"] = exact
        if not exact:
            max_diff = float(np.max(np.abs(reloaded.samples - expected_buf.samples)))
            raise ValidationError(f"Float WAV readback mismatch (max_abs_diff={max_diff})")

    if (
        input_buf is not None
        and edit_regions_frames is not None
        and is_lossless_float
        and reloaded.frames == input_buf.frames
        and reloaded.channels == input_buf.channels
    ):
        outside_mask = np.ones(reloaded.frames, dtype=bool)
        for f0, f1 in edit_regions_frames:
            outside_mask[max(0, f0) : min(reloaded.frames, f1)] = False
        changed = int(np.sum(reloaded.samples[outside_mask] != input_buf.samples[outside_mask])) if np.any(outside_mask) else 0
        checks["changed_samples_outside_edit_region"] = changed
        if changed != 0:
            raise ValidationError(
                f"Local edit invariant violated: {changed} samples changed outside {edit_regions_frames}"
            )

    after_metrics = analyze_buffer(reloaded, include_bands=True)
    if cross_check_ffmpeg:
        ff_m = measure_ebur128_ffmpeg(out_path)
        after_metrics.update(ff_m)
        if ff_m.get("true_peak_dbtp_ffmpeg") is not None and after_metrics.get("true_peak_dbtp") is not None:
            after_metrics["true_peak_dbtp"] = round(
                max(float(after_metrics["true_peak_dbtp"]), float(ff_m["true_peak_dbtp_ffmpeg"])), 4
            )
    return {"reloaded": reloaded, "checks": checks, "after_metrics": after_metrics}


def write_audio_with_audit(
    *,
    command: str,
    out_buf: AudioBuffer,
    out_path: Path,
    json_out: Path | None,
    input_paths: list[Path],
    before_metrics: dict[str, Any] | None,
    recipe: dict[str, Any],
    operation_meta: dict[str, Any] | None = None,
    subtype: str = "FLOAT",
    bitrate: str = "256k",
    dither: str = "none",
    seed: int = 0,
    allow_overwrite: bool = False,
    qa_rules: dict[str, Any] | None = None,
    input_buf_for_invariance: AudioBuffer | None = None,
    edit_regions_frames: list[tuple[int, int]] | None = None,
    cross_check_ffmpeg: bool = False,
    sheet_out: Path | None = None,
    sheet_title: str | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Atomically write audio, optional diagnostic PNG, and JSON report with disk readback + SHA-256 + QA gate."""
    sidecar = json_out if json_out is not None else out_path.with_suffix(".json")
    all_outputs = [out_path, sidecar] + ([sheet_out] if sheet_out is not None else [])
    validate_distinct_paths(input_paths, all_outputs, allow_overwrite=allow_overwrite)

    input_hashes_before = {p.as_posix(): sha256_file(p) for p in input_paths if p.exists()}
    qa_failure: tuple[list[dict[str, Any]], list[str], dict[str, Any]] | None = None

    with file_transaction(all_outputs):
        encode_meta = save_audio(
            out_buf,
            out_path,
            subtype=subtype,
            bitrate=bitrate,
            dither=dither,
            seed=seed,
        )
        out_sha_first = sha256_file(out_path)
        audit = verify_disk_readback(
            out_path,
            out_buf,
            subtype=subtype,
            input_buf=input_buf_for_invariance,
            edit_regions_frames=edit_regions_frames,
            cross_check_ffmpeg=cross_check_ffmpeg,
        )
        reloaded_buf = audit["reloaded"]
        after_metrics = audit["after_metrics"]
        checks = audit["checks"]

        sheet_info = None
        if sheet_out is not None:
            sheet_info = render_diagnostic_sheet(
                reloaded_buf,
                sheet_out,
                title=sheet_title or f"{command}: {out_path.name}",
            )

        input_unchanged = all(
            p.exists() and sha256_file(p) == input_hashes_before[p.as_posix()]
            for p in input_paths
            if p.as_posix() in input_hashes_before
        )
        checks["input_unchanged"] = input_unchanged
        if not input_unchanged:
            raise ValidationError("Input file hash changed during processing")

        passed, violations, suggest = evaluate_qa_gate(after_metrics, qa_rules)
        checks["quality_gate"] = passed

        all_warnings = list(warnings or [])
        if operation_meta and isinstance(operation_meta.get("warnings"), list):
            all_warnings.extend(operation_meta["warnings"])

        report: dict[str, Any] = {
            "status": "ok" if passed else "quality_gate_failed",
            "command": command,
            "schema_version": SCHEMA_VERSION,
            "output_path": out_path.resolve().as_posix(),
            "json_out": sidecar.resolve().as_posix(),
            "encode": encode_meta,
            "operation": operation_meta or {},
            "metrics": {
                "before": before_metrics,
                "after": after_metrics,
            },
            "checks": checks,
            "violations": violations,
            "warnings": all_warnings,
            "suggest": suggest,
            "recipe": recipe,
            "hashes": {
                "inputs": input_hashes_before,
                "output": out_sha_first,
                "output_pcm_sha256": sha256_pcm(reloaded_buf.samples),
            },
            "versions": {
                "audio_compose_cli": TOOL_VERSION,
                "python": platform.python_version(),
            },
        }
        if sheet_info is not None and sheet_out is not None:
            report["diagnostic_sheet"] = sheet_out.resolve().as_posix()
            report["hashes"]["diagnostic_sheet"] = sha256_file(sheet_out)

        if not passed:
            report["output_written"] = False
            report["rolled_back"] = True
            qa_failure = (violations, suggest, report)
            raise QualityGateError(
                f"QA gate failed with {len(violations)} violation(s)",
                violations=violations,
                suggest=suggest,
                report=report,
            )

        sidecar.write_text(dumps_strict_json(report) + "\n", encoding="utf-8")

        out_sha_after = sha256_file(out_path)
        if out_sha_after != out_sha_first:
            raise ValidationError("Output file changed after sidecar write")

    return report
