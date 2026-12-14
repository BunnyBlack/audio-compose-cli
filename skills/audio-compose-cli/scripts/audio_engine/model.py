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


def db_to_linear(db: float) -> float:
    return float(10.0 ** (float(db) / 20.0))


def linear_to_db(value: float, floor_db: float | None = None) -> float | None:
    if not math.isfinite(value) or value <= 0.0:
        return floor_db
    db = 20.0 * math.log10(value)
    if floor_db is not None and db < floor_db:
        return floor_db
    return float(db)


def sec_to_frames(seconds: float, sample_rate: int) -> int:
    if not math.isfinite(seconds):
        raise ValidationError(f"Timestamp/duration must be finite, got {seconds}")
    return int(round(float(seconds) * float(sample_rate)))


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


def validate_distinct_paths(
    inputs: Iterable[Path | None],
    outputs: Iterable[Path | None],
    *,
    allow_overwrite: bool = False,
) -> None:
    """Ensure outputs never collide with inputs, with each other, or with existing files unless allowed."""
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
        for prev_key, prev_p in seen_out:
            if out_key == prev_key or _same_existing_file(out_p, prev_p):
                raise ValidationError(
                    f"Output paths must be distinct from each other: {out_p} == {prev_p}"
                )
        if out_p.exists() and not allow_overwrite:
            raise ValidationError(
                f"Output path already exists (pass --overwrite to replace): {out_p}"
            )
        seen_out.append((out_key, out_p))


@contextmanager
def file_transaction(target_paths: Iterable[Path | None]):
    """Backup existing target files to sibling temp files and restore/clean up on any failure."""
    targets = [Path(p) for p in target_paths if p is not None]
    backups: dict[Path, tuple[Path | None, Path | None]] = {}
    preserved_dirs: set[Path] = set()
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
    except Exception as orig_exc:
        restore_failures: list[str] = []
        for p, (bak, bdir) in backups.items():
            try:
                if bak is not None and bak.exists():
                    shutil.copy2(bak, p)
                elif p.exists():
                    p.unlink()
            except OSError as rest_exc:
                if bdir is not None:
                    preserved_dirs.add(bdir)
                restore_failures.append(f"{p} (backup preserved at {bak}): {rest_exc}")
        if restore_failures:
            raise ValidationError(
                f"{orig_exc}; rollback failed for: {'; '.join(restore_failures)}"
            ) from orig_exc
        raise
    finally:
        for _, bdir in backups.values():
            if bdir is not None and bdir not in preserved_dirs:
                shutil.rmtree(bdir, ignore_errors=True)
