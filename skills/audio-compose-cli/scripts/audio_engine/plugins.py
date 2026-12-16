"""Optional, detachable VST3 plugin discovery, inspection, and headless audio processing."""

from __future__ import annotations

import importlib.util
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np

from .model import AudioBuffer, ValidationError, db_to_linear, require_finite_num, require_strict_bool, sha256_file

PLUGIN_DIRS_ENV = "AUDIO_COMPOSE_PLUGIN_DIRS"


def _local_repo_plugins_dir() -> Path | None:
    """Return optional gitignored `<repo_root>/plugins` directory when running from a checkout."""
    # .../skills/audio-compose-cli/scripts/audio_engine/plugins.py -> 5 parents up is repo root
    candidate = Path(__file__).resolve().parents[4] / "plugins"
    if (candidate.parent / "pyproject.toml").exists():
        return candidate
    return None


def _system_vst3_dirs() -> list[Path]:
    sys_name = platform.system().lower()
    dirs: list[Path] = []
    if sys_name == "windows":
        prog_files = os.environ.get("COMMONPROGRAMFILES", r"C:\Program Files\Common Files")
        local_app = os.environ.get("LOCALAPPDATA")
        dirs.append(Path(prog_files) / "VST3")
        if local_app:
            dirs.append(Path(local_app) / "Programs" / "Common" / "VST3")
    elif sys_name == "darwin":
        dirs.append(Path("/Library/Audio/Plug-Ins/VST3"))
        dirs.append(Path.home() / "Library" / "Audio" / "Plug-Ins" / "VST3")
    else:
        dirs.append(Path("/usr/lib/vst3"))
        dirs.append(Path("/usr/local/lib/vst3"))
        dirs.append(Path.home() / ".vst3")
    return dirs


def default_plugin_search_dirs(
    *,
    extra_dirs: list[Path | str] | None = None,
    include_system_dirs: bool = True,
) -> list[Path]:
    """Return deduplicated VST3 search directories in priority order."""
    include_system_dirs = require_strict_bool("include_system_dirs", include_system_dirs)
    raw: list[Path] = []
    if extra_dirs:
        for d in extra_dirs:
            raw.append(Path(d).expanduser())
    env_val = os.environ.get(PLUGIN_DIRS_ENV, "").strip()
    if env_val:
        for part in env_val.split(os.pathsep):
            part = part.strip()
            if part:
                raw.append(Path(part).expanduser())
    repo_plugins = _local_repo_plugins_dir()
    if repo_plugins is not None:
        raw.append(repo_plugins)
    cwd_plugins = Path.cwd() / "plugins"
    raw.append(cwd_plugins)
    if include_system_dirs:
        raw.extend(_system_vst3_dirs())

    seen: set[str] = set()
    out: list[Path] = []
    for p in raw:
        try:
            norm = p.resolve()
        except Exception:
            norm = p
        key = norm.as_posix().lower() if platform.system().lower() == "windows" else norm.as_posix()
        if key not in seen:
            seen.add(key)
            out.append(norm)
    return out


def _walk_vst3_entries(root: Path, *, max_depth: int = 4) -> list[Path]:
    """Find `.vst3` files or `.vst3` bundle directories without recursing inside `.vst3` bundles."""
    if not root.exists() or not root.is_dir():
        return []
    found: list[Path] = []

    def _scan(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(cur.iterdir(), key=lambda x: x.name.lower())
        except OSError:
            return
        for entry in entries:
            if entry.name.lower().endswith(".vst3"):
                found.append(entry.resolve())
            elif entry.is_dir():
                _scan(entry, depth + 1)

    _scan(root, 0)
    return found


def discover_vst3_plugins(
    *,
    plugin_dirs: list[Path | str] | None = None,
    include_system_dirs: bool = True,
) -> list[dict[str, Any]]:
    """Discover installed local and/or system `.vst3` plugins."""
    dirs = default_plugin_search_dirs(extra_dirs=plugin_dirs, include_system_dirs=include_system_dirs)
    seen: set[str] = set()
    plugins: list[dict[str, Any]] = []
    for d in dirs:
        for entry in _walk_vst3_entries(d):
            key = entry.as_posix().lower() if platform.system().lower() == "windows" else entry.as_posix()
            if key in seen:
                continue
            seen.add(key)
            plugins.append({
                "name": entry.stem,
                "filename": entry.name,
                "path": entry.as_posix(),
                "is_bundle_dir": entry.is_dir(),
                "search_dir": d.as_posix(),
            })
    return plugins


def _require_pedalboard():
    if importlib.util.find_spec("pedalboard") is None:
        raise ValidationError(
            "Optional VST3 host dependency 'pedalboard' is not installed. "
            "Install it with: pip install \"audio-compose-cli[vst3]\" (or pip install pedalboard)."
        )
    try:
        import pedalboard  # type: ignore[import-not-found]
        return pedalboard
    except Exception as exc:
        raise ValidationError(f"Failed to import optional VST3 host 'pedalboard': {exc}") from exc


def probe_vst3_host(
    *,
    plugin_dirs: list[Path | str] | None = None,
    include_system_dirs: bool = True,
) -> dict[str, Any]:
    """Inspect VST3 host availability and discovered local/system plugins without loading binaries."""
    spec = importlib.util.find_spec("pedalboard")
    version: str | None = None
    available = False
    if spec is not None:
        try:
            import pedalboard  # type: ignore[import-not-found]
            version = str(getattr(pedalboard, "__version__", "installed"))
            available = True
        except Exception as exc:
            version = f"import_error:{exc}"
    dirs = default_plugin_search_dirs(extra_dirs=plugin_dirs, include_system_dirs=include_system_dirs)
    discovered = discover_vst3_plugins(plugin_dirs=plugin_dirs, include_system_dirs=include_system_dirs)
    repo_plugins = _local_repo_plugins_dir()
    return {
        "available": available,
        "backend": "pedalboard",
        "version": version,
        "env_var": PLUGIN_DIRS_ENV,
        "local_plugins_dir": repo_plugins.as_posix() if repo_plugins is not None else None,
        "local_plugins_dir_exists": bool(repo_plugins is not None and repo_plugins.exists()),
        "search_dirs": [d.as_posix() for d in dirs if d.exists()],
        "discovered_count": len(discovered),
        "plugins": discovered,
    }


def resolve_vst3_plugin_path(
    plugin: Path | str,
    *,
    base_dir: Path | None = None,
    plugin_dirs: list[Path | str] | None = None,
    include_system_dirs: bool = True,
) -> Path:
    """Resolve an explicit `.vst3` path or a detachable plugin name from configured plugin directories."""
    raw = str(plugin).strip()
    if not raw:
        raise ValidationError("plugin must be a non-empty path or plugin name")
    p = Path(raw).expanduser()
    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        if base_dir is not None:
            candidates.append((base_dir / p).resolve())
        candidates.append((Path.cwd() / p).resolve())
    for cand in candidates:
        if cand.exists() and cand.name.lower().endswith(".vst3"):
            return cand.resolve()

    discovered = discover_vst3_plugins(plugin_dirs=plugin_dirs, include_system_dirs=include_system_dirs)
    needle = raw.lower()
    needle_no_ext = needle[:-5] if needle.endswith(".vst3") else needle
    for item in discovered:
        if item["filename"].lower() == needle or item["name"].lower() == needle_no_ext:
            return Path(item["path"]).resolve()

    dirs = default_plugin_search_dirs(extra_dirs=plugin_dirs, include_system_dirs=include_system_dirs)
    dir_summary = ", ".join(d.as_posix() for d in dirs)
    raise ValidationError(
        f"VST3 plugin not found: {plugin!r}. Provide an explicit .vst3 path, place it in the local plugins/ directory, "
        f"or set {PLUGIN_DIRS_ENV}. Searched: [{dir_summary}]"
    )


def _json_safe_param_value(val: Any) -> Any:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, str) or val is None:
        return val
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return round(fv, 6) if np.isfinite(fv) else None
    if isinstance(val, (list, tuple)):
        return [_json_safe_param_value(x) for x in val]
    return str(val)


def inspect_vst3_plugin(
    plugin: Path | str,
    *,
    base_dir: Path | None = None,
    plugin_dirs: list[Path | str] | None = None,
    include_system_dirs: bool = True,
    include_all_values: bool = False,
) -> dict[str, Any]:
    """Load a VST3 plugin and return its JSON-serializable parameter schema."""
    include_all_values = require_strict_bool("include_all_values", include_all_values)
    pb = _require_pedalboard()
    resolved = resolve_vst3_plugin_path(
        plugin,
        base_dir=base_dir,
        plugin_dirs=plugin_dirs,
        include_system_dirs=include_system_dirs,
    )
    inst = pb.load_plugin(str(resolved))
    params_out: dict[str, Any] = {}
    for pname, param in inst.parameters.items():
        cur_val = getattr(inst, pname)
        valid_vals = list(param.valid_values) if getattr(param, "valid_values", None) else []
        entry: dict[str, Any] = {
            "value": _json_safe_param_value(cur_val),
            "raw_value": _json_safe_param_value(getattr(param, "raw_value", None)),
            "range": _json_safe_param_value(getattr(param, "range", None)),
            "valid_values_count": len(valid_vals),
        }
        if include_all_values:
            entry["valid_values"] = [_json_safe_param_value(x) for x in valid_vals]
        elif valid_vals:
            if len(valid_vals) <= 12:
                entry["valid_values"] = [_json_safe_param_value(x) for x in valid_vals]
            else:
                entry["valid_values_preview"] = [
                    *[_json_safe_param_value(x) for x in valid_vals[:6]],
                    "...",
                    *[_json_safe_param_value(x) for x in valid_vals[-3:]],
                ]
        params_out[pname] = entry

    return {
        "plugin_name": str(getattr(inst, "name", resolved.stem)),
        "plugin_path": resolved.as_posix(),
        "plugin_sha256": sha256_file(resolved) if resolved.is_file() else None,
        "parameter_count": len(params_out),
        "parameters": params_out,
    }


def apply_vst3_plugin(
    buf: AudioBuffer,
    *,
    plugin: Path | str,
    params: dict[str, Any] | None = None,
    input_gain_db: float = 0.0,
    output_gain_db: float = 0.0,
    warmup_s: float = 0.25,
    tail_s: float = 0.0,
    preserve_length: bool = True,
    force_stereo: bool = True,
    base_dir: Path | None = None,
    plugin_dirs: list[Path | str] | None = None,
    include_system_dirs: bool = True,
) -> tuple[AudioBuffer, dict[str, Any]]:
    """Process an AudioBuffer through a local/system VST3 plugin deterministically."""
    if buf.channels not in (1, 2):
        raise ValidationError(f"VST3 plugin processing supports 1 or 2 channels (got {buf.channels})")
    input_gain_db = require_finite_num("input_gain_db", input_gain_db)
    output_gain_db = require_finite_num("output_gain_db", output_gain_db)
    warmup_s = require_finite_num("warmup_s", warmup_s)
    tail_s = require_finite_num("tail_s", tail_s)
    preserve_length = require_strict_bool("preserve_length", preserve_length)
    force_stereo = require_strict_bool("force_stereo", force_stereo)
    if not (-60.0 <= input_gain_db <= 24.0):
        raise ValidationError(f"input_gain_db must be within [-60, 24], got {input_gain_db}")
    if not (-60.0 <= output_gain_db <= 24.0):
        raise ValidationError(f"output_gain_db must be within [-60, 24], got {output_gain_db}")
    if not (0.0 <= warmup_s <= 5.0):
        raise ValidationError(f"warmup_s must be within [0, 5.0], got {warmup_s}")
    if not (0.0 <= tail_s <= 30.0):
        raise ValidationError(f"tail_s must be within [0, 30.0], got {tail_s}")
    if params is not None and not isinstance(params, dict):
        raise ValidationError("params must be a JSON object mapping parameter_name -> value")

    pb = _require_pedalboard()
    resolved = resolve_vst3_plugin_path(
        plugin,
        base_dir=base_dir,
        plugin_dirs=plugin_dirs,
        include_system_dirs=include_system_dirs,
    )
    inst = pb.load_plugin(str(resolved))
    inst.reset()

    applied_params: dict[str, Any] = {}
    if params:
        known = set(inst.parameters.keys())
        for key, val in params.items():
            if not isinstance(key, str) or key not in known:
                sample_keys = sorted(known)[:15]
                raise ValidationError(
                    f"Unknown VST3 parameter {key!r} for plugin {getattr(inst, 'name', resolved.stem)!r}. "
                    f"Available parameters (first 15): {sample_keys}"
                )
            p_obj = inst.parameters[key]
            prange = getattr(p_obj, "range", None)
            is_bool_param = bool(
                prange and isinstance(prange[0], (bool, np.bool_)) and isinstance(prange[1], (bool, np.bool_))
            )
            if isinstance(val, bool) and not is_bool_param:
                raise ValidationError(f"VST3 parameter {key!r} does not accept boolean values")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and not np.isfinite(float(val)):
                raise ValidationError(f"VST3 parameter {key!r} must be finite, got {val!r}")
            try:
                setattr(inst, key, val)
            except Exception as exc:
                raise ValidationError(f"Invalid value {val!r} for VST3 parameter {key!r}: {exc}") from exc
            applied_params[key] = _json_safe_param_value(getattr(inst, key))

    if buf.frames == 0:
        out_ch = 2 if (force_stereo and buf.channels == 1) else buf.channels
        empty = np.zeros((0, out_ch), dtype=np.float32)
        meta = {
            "plugin_name": str(getattr(inst, "name", resolved.stem)),
            "plugin_path": resolved.as_posix(),
            "plugin_sha256": sha256_file(resolved) if resolved.is_file() else None,
            "applied_params": applied_params,
            "input_gain_db": float(input_gain_db),
            "output_gain_db": float(output_gain_db),
            "warmup_s": float(warmup_s),
            "tail_s": float(tail_s),
            "preserve_length": preserve_length,
            "force_stereo": force_stereo,
            "input_channels": buf.channels,
            "output_channels": out_ch,
            "pre_output_peak": 0.0,
        }
        return AudioBuffer(samples=empty, sample_rate=buf.sample_rate, metadata=dict(buf.metadata)), meta

    in_gain = db_to_linear(input_gain_db)
    x = (buf.samples.astype(np.float64) * in_gain).astype(np.float32)
    if x.shape[1] == 1 and force_stereo:
        x_in = np.concatenate([x, x], axis=1)
    else:
        x_in = x
    n_ch = x_in.shape[1]
    # pedalboard processes (channels, frames) float32 arrays
    pb_in = np.ascontiguousarray(x_in.T, dtype=np.float32)

    warmup_frames = int(round(warmup_s * buf.sample_rate))
    if warmup_frames > 0:
        warm = np.zeros((n_ch, warmup_frames), dtype=np.float32)
        _ = inst(warm, float(buf.sample_rate), reset=False)

    tail_frames = int(round(tail_s * buf.sample_rate))
    if tail_frames > 0:
        pb_feed = np.concatenate([pb_in, np.zeros((n_ch, tail_frames), dtype=np.float32)], axis=1)
    else:
        pb_feed = pb_in

    rendered = inst(pb_feed, float(buf.sample_rate), reset=False)
    rendered = np.asarray(rendered, dtype=np.float32)
    if rendered.ndim == 1:
        rendered = rendered[np.newaxis, :]
    if preserve_length:
        if rendered.shape[1] > buf.frames:
            rendered = rendered[:, : buf.frames]
        elif rendered.shape[1] < buf.frames:
            pad = np.zeros((rendered.shape[0], buf.frames - rendered.shape[1]), dtype=np.float32)
            rendered = np.concatenate([rendered, pad], axis=1)

    st = rendered.T.astype(np.float64)
    if not np.all(np.isfinite(st)):
        raise ValidationError(f"VST3 plugin {getattr(inst, 'name', resolved.stem)!r} produced non-finite samples")
    pre_out_peak = float(np.max(np.abs(st))) if st.size else 0.0
    if abs(output_gain_db) > 1e-9:
        st *= db_to_linear(output_gain_db)

    out_buf = AudioBuffer(
        samples=st.astype(np.float32),
        sample_rate=buf.sample_rate,
        metadata={**buf.metadata, "vst3_plugin": str(getattr(inst, "name", resolved.stem))},
    )
    meta = {
        "plugin_name": str(getattr(inst, "name", resolved.stem)),
        "plugin_path": resolved.as_posix(),
        "plugin_sha256": sha256_file(resolved) if resolved.is_file() else None,
        "applied_params": applied_params,
        "input_gain_db": float(input_gain_db),
        "output_gain_db": float(output_gain_db),
        "warmup_s": float(warmup_s),
        "tail_s": float(tail_s),
        "preserve_length": preserve_length,
        "force_stereo": force_stereo,
        "input_channels": buf.channels,
        "output_channels": out_buf.channels,
        "pre_output_peak": round(pre_out_peak, 6),
    }
    return out_buf, meta
