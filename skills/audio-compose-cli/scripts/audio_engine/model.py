"""Core data structures, errors, strict JSON sanitization, path guards, and rollback transactions."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

TOOL_VERSION = "0.1.0"
SCHEMA_VERSION = 1
EPS = 1e-12


class AudioComposeError(Exception):
    """Base error with CLI exit code."""

    exit_code: int = 1

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ValidationError(AudioComposeError):
    """Invalid input, parameter, path collision, or I/O error (exit code 1)."""

    exit_code: int = 1


class QualityGateError(AudioComposeError):
    """Rendered audio violated a configured QA gate (exit code 2)."""

    exit_code: int = 2

    def __init__(
        self,
        message: str,
        *,
        violations: list[dict[str, Any]],
        suggest: list[str] | None = None,
        report: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details={"violations": violations, "suggest": suggest or []})
        self.violations = violations
        self.suggest = suggest or []
        self.report = report or {}


@dataclass
class AudioBuffer:
    """In-memory audio buffer with shape (frames, channels), contiguous float32."""

    samples: np.ndarray
    sample_rate: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if arr.ndim != 2:
            raise ValidationError(f"Audio array must be 1D or 2D, got shape {arr.shape}")
        if self.sample_rate <= 0:
            raise ValidationError(f"sample_rate must be positive, got {self.sample_rate}")
        self.samples = np.ascontiguousarray(arr, dtype=np.float32)
        self.sample_rate = int(self.sample_rate)

    @property
    def frames(self) -> int:
        return int(self.samples.shape[0])

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration_s(self) -> float:
        return float(self.frames) / float(self.sample_rate)

    def copy(self) -> "AudioBuffer":
        return AudioBuffer(
            samples=self.samples.copy(),
            sample_rate=self.sample_rate,
            metadata=dict(self.metadata),
        )


def require_finite_num(name: str, value: Any) -> float:
    """Validate that value is a finite real number (rejects bool, np.bool_, None, NaN, Inf, huge ints)."""
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ValidationError(f"{name} must be a finite number, got {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(val):
        raise ValidationError(f"{name} must be finite, got {value!r}")
    return val


def require_strict_int(name: str, value: Any) -> int:
    """Validate that value is an exact integer (rejects bool, np.bool_, float, str)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer (not bool/float/str), got {value!r}")
    return int(value)


def require_strict_bool(name: str, value: Any) -> bool:
    """Validate that value is a true boolean (rejects string 'false', ints, None)."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValidationError(f"{name} must be a boolean (true/false), got {value!r}")
    return bool(value)


def db_to_linear(db: float) -> float:
    val = require_finite_num("db", db)
    if abs(val) > 300.0:
        raise ValidationError(f"dB value out of representable linear range [-300, 300]: {db!r}")
    return float(10.0 ** (val / 20.0))


def linear_to_db(value: float, floor_db: float | None = None) -> float | None:
    if not math.isfinite(value) or value <= 0.0:
        return floor_db
    db = 20.0 * math.log10(value)
    if floor_db is not None and db < floor_db:
        return floor_db
    return float(db)


def sec_to_frames(seconds: float, sample_rate: int) -> int:
    val = require_finite_num("seconds", seconds)
    if abs(val) > 1e9:
        raise ValidationError(f"Timestamp/duration out of representable range [-1e9, 1e9] s: {seconds!r}")
    return int(round(val * float(sample_rate)))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_pcm(samples: np.ndarray) -> str:
    """Canonical SHA-256 of float32 little-endian PCM bytes."""
    arr = np.ascontiguousarray(samples, dtype="<f4")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf with None for strict JSON."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    return str(obj)


def dumps_strict_json(payload: dict[str, Any], *, indent: int | None = 2) -> str:
    clean = sanitize_json(payload)
    return json.dumps(clean, ensure_ascii=False, allow_nan=False, indent=indent)


def _path_key(path: Path) -> str:
    resolved = path.resolve(strict=False)
    text = str(resolved)
    if os.name == "nt":
        text = os.path.normcase(text)
    return text


def _same_existing_file(a: Path, b: Path) -> bool:
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        return False
    return False


def _is_ancestor_or_descendant(a: Path, b: Path) -> bool:
    pa = a.resolve(strict=False)
    pb = b.resolve(strict=False)
    if os.name == "nt":
        ka = os.path.normcase(str(pa))
        kb = os.path.normcase(str(pb))
        sep = os.sep
        return kb.startswith(ka.rstrip(sep) + sep) or ka.startswith(kb.rstrip(sep) + sep)
    return pa in pb.parents or pb in pa.parents


def validate_distinct_paths(
    inputs: Iterable[Path | None],
    outputs: Iterable[Path | None],
    *,
    allow_overwrite: bool = False,
) -> None:
    """Ensure outputs never collide with inputs, with each other, with ancestor/descendant paths, or with existing files unless allowed."""
    in_paths = [Path(p) for p in inputs if p is not None]
    out_paths = [Path(p) for p in outputs if p is not None]

    seen_out: list[tuple[str, Path]] = []
    for out_p in out_paths:
        out_key = _path_key(out_p)
        for in_p in in_paths:
            if out_key == _path_key(in_p) or _same_existing_file(out_p, in_p):
                raise ValidationError(
                    f"Output path must be distinct from input path: {out_p} == {in_p}"
                )
            if _is_ancestor_or_descendant(out_p, in_p):
                raise ValidationError(
                    f"Output path conflicts with input file/directory hierarchy: {out_p} vs {in_p}"
                )
        for prev_key, prev_p in seen_out:
            if out_key == prev_key or _same_existing_file(out_p, prev_p):
                raise ValidationError(
                    f"Output paths must be distinct from each other: {out_p} == {prev_p}"
                )
            if _is_ancestor_or_descendant(out_p, prev_p):
                raise ValidationError(
                    f"Output paths conflict with each other as file/parent directory: {out_p} vs {prev_p}"
                )
        if out_p.exists() and not allow_overwrite:
            raise ValidationError(
                f"Output path already exists (pass --overwrite to replace): {out_p}"
            )
        seen_out.append((out_key, out_p))


@contextmanager
def file_transaction(target_paths: Iterable[Path | None]):
    """Backup existing target files to sibling temp files and restore/clean up on any failure or interrupt.

    Backup directories are preserved by default and only removed after normal commit or confirmed
    complete restore, so an interrupt during rollback never destroys the last backup copy.
    """
    targets = [Path(p) for p in target_paths if p is not None]
    backups: dict[Path, tuple[Path | None, Path | None]] = {}
    cleanup_allowed: set[Path] = set()
    try:
        for p in targets:
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists():
                bdir = Path(tempfile.mkdtemp(prefix=".ac_bak_", dir=str(p.parent)))
                bak = bdir / p.name
                shutil.copy2(p, bak)
                backups[p] = (bak, bdir)
            else:
                backups[p] = (None, None)
        yield
        for _, bdir in backups.values():
            if bdir is not None:
                cleanup_allowed.add(bdir)
    except BaseException as orig_exc:
        restore_failures: list[str] = []
        for p, (bak, bdir) in backups.items():
            try:
                if bak is not None and bak.exists():
                    shutil.copy2(bak, p)
                elif p.exists():
                    p.unlink()
                if bdir is not None:
                    cleanup_allowed.add(bdir)
            except OSError as rest_exc:
                restore_failures.append(f"{p} (backup preserved at {bak}): {rest_exc}")
        if restore_failures:
            raise ValidationError(
                f"{orig_exc}; rollback failed for: {'; '.join(restore_failures)}"
            ) from orig_exc
        raise
    finally:
        for _, bdir in backups.values():
            if bdir is not None and bdir in cleanup_allowed:
                shutil.rmtree(bdir, ignore_errors=True)
