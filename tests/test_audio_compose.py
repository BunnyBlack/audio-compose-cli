"""Synthetic regression and FFmpeg integration test suite for audio-compose-cli."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "skills" / "audio-compose-cli" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audio_compose  # noqa: E402
from audio_engine import (  # noqa: E402
    AudioBuffer,
    analyze_buffer,
    apply_fade,
    apply_ild,
    apply_itd,
    apply_match_eq,
    apply_pan,
    compress_stereo_linked,
    concat_audio,
    dynamic_deesser,
    extract_spectral_fingerprint,
    highpass_filter,
    limit_true_peak,
    load_audio,
    parametric_eq,
    probe_ffmpeg_capabilities,
    render_diagnostic_sheet,
    save_audio,
    spectral_denoise,
)

SR = 48000
FF_CAPS = probe_ffmpeg_capabilities()
HAS_FFMPEG = FF_CAPS["available"]
HAS_RUBBERBAND = HAS_FFMPEG and bool(FF_CAPS["filters"].get("rubberband"))
HAS_EBUR128 = HAS_FFMPEG and bool(FF_CAPS["filters"].get("ebur128"))


@pytest.fixture
def workdir() -> Path:
    base = REPO_ROOT / "temp" / f"pytest_run_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    yield base
    shutil.rmtree(base, ignore_errors=True)


def _sine(freq_hz: float, duration_s: float, amp: float = 0.5, sr: int = SR, channels: int = 2, phase: float = 0.0) -> AudioBuffer:
    t = np.arange(int(round(duration_s * sr)), dtype=np.float64) / float(sr)
    wave = amp * np.sin(2.0 * math.pi * freq_hz * t + phase)
    arr = np.repeat(wave[:, np.newaxis], channels, axis=1)
    return AudioBuffer(samples=arr.astype(np.float32), sample_rate=sr)


def _run_cli(argv: list[str], capsys) -> tuple[int, dict]:
    code = audio_compose.main(argv)
    out = capsys.readouterr().out.strip()
    data = json.loads(out)
    return code, data


def test_doctor_and_strict_json(capsys):
    code, data = _run_cli(["doctor"], capsys)
    assert code == 0
    assert data["status"] == "ok"
    assert data["core_ready"] is True
    assert data["packages"]["numpy"] is not None
    assert data["packages"]["soundfile"] is not None


def test_rms_accuracy_1khz_sine():
    buf = _sine(1000.0, 2.0, amp=0.5, channels=2)
    m = analyze_buffer(buf)
    expected_rms_db = 20.0 * math.log10(0.5 / math.sqrt(2.0))
    assert abs(m["rms_dbfs"] - expected_rms_db) <= 0.01
    assert abs(m["sample_peak_dbfs"] - (20.0 * math.log10(0.5))) <= 0.01
    assert m["clipped_samples"] == 0
    assert m["nonfinite_samples"] == 0


def test_digital_silence_and_50ms_short_clip_json_safe(workdir, capsys):
    sil_p = workdir / "silence.wav"
    short_p = workdir / "short_50ms.wav"
    save_audio(AudioBuffer(np.zeros((SR, 2), dtype=np.float32), SR), sil_p)
    save_audio(_sine(440.0, 0.05, amp=0.25), short_p)

    c1, d1 = _run_cli(["inspect", "--input", str(sil_p)], capsys)
    assert c1 == 0
    assert d1["metrics"]["integrated_lufs"] is None
    assert d1["metrics"]["rms_dbfs"] is None

    c2, d2 = _run_cli(["inspect", "--input", str(short_p)], capsys)
    assert c2 == 0
    assert d2["metrics"]["integrated_lufs"] is None
    assert d2["metrics"]["lufs_note"] == "duration_below_400ms_block"


def test_stereo_ild_itd_and_correlation():
    # 2:1 amplitude ratio -> +6.0206 dB ILD (positive = left louder)
    s = _sine(500.0, 1.0, amp=0.25, channels=1).samples[:, 0]
    stereo_2_1 = AudioBuffer(np.stack([s * 2.0, s], axis=1), SR)
    m = analyze_buffer(stereo_2_1)
    assert abs(m["stereo"]["ild_db"] - 6.0206) <= 0.01
    assert abs(m["stereo"]["correlation"] - 1.0) <= 1e-3

    # Anti-phase -> correlation -1.0
    anti = AudioBuffer(np.stack([s, -s], axis=1), SR)
    assert abs(analyze_buffer(anti)["stereo"]["correlation"] - (-1.0)) <= 1e-3

    # Independent noise -> correlation near 0
    rng = np.random.default_rng(42)
    ind = AudioBuffer(rng.normal(0.0, 0.1, size=(SR * 2, 2)).astype(np.float32), SR)
    assert abs(analyze_buffer(ind)["stereo"]["correlation"]) < 0.05

    # Broadband noise delayed by +24 frames on right channel -> ITD = +0.5 ms @ 48 kHz
    mono_n = rng.normal(0.0, 0.15, size=(SR * 2,)).astype(np.float32)
    base_st = AudioBuffer(np.stack([mono_n, mono_n], axis=1), SR)
    delayed, _ = apply_itd(base_st, 0.5)
    m_itd = analyze_buffer(delayed)
    assert m_itd["stereo"]["itd_ms"] is not None
    assert abs(m_itd["stereo"]["itd_ms"] - 0.5) <= (1000.0 / SR)
    assert abs(m_itd["stereo"]["itd_frames"] - 24.0) <= 1.0


def test_true_peak_exceeds_sample_peak_on_phase_shifted_12khz():
    # At 48 kHz, 12 kHz sampled at pi/4, 3pi/4, 5pi/4, 7pi/4 has sample peak cos(pi/4)=0.7071 (-3.01 dB)
    # while true continuous peak is 1.0 (0 dBTP)!
    amp = 0.8
    buf = _sine(12000.0, 0.5, amp=amp, sr=48000, phase=math.pi / 4.0)
    # Taper edges smoothly
    env = np.ones(buf.frames, dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, 2000, dtype=np.float32)
    env[:2000] = ramp
    env[-2000:] = ramp[::-1]
    buf = AudioBuffer(buf.samples * env[:, np.newaxis], 48000)
    m = analyze_buffer(buf)
    assert m["true_peak_dbtp"] - m["sample_peak_dbfs"] > 2.5


def test_local_gain_invariance_and_noop_float_readback(workdir, capsys):
    src = workdir / "orig.wav"
    out = workdir / "local_gain.wav"
    rng = np.random.default_rng(7)
    raw = rng.normal(0.0, 0.1, size=(SR * 2, 2)).astype(np.float32)
    save_audio(AudioBuffer(raw, SR), src)

    # Local gain strictly in [0.5s, 1.0s)
    code, data = _run_cli(
        ["edit", "gain", "--input", str(src), "--gain-db", "-6.0", "--start-s", "0.5", "--end-s", "1.0", "--out", str(out)],
        capsys,
    )
    assert code == 0
    assert data["checks"]["exact_float_match"] is True
    assert data["checks"]["changed_samples_outside_edit_region"] == 0
    assert data["checks"]["input_unchanged"] is True

    # No-op gain 0 dB -> exact bit-for-bit float match with original
    noop = workdir / "noop.wav"
    c2, _ = _run_cli(["edit", "gain", "--input", str(src), "--gain-db", "0.0", "--out", str(noop)], capsys)
    assert c2 == 0
    assert np.array_equal(load_audio(noop).samples, raw)


def test_split_silence_and_concat_equal_power(workdir, capsys):
    tone = _sine(600.0, 0.4, amp=0.3).samples
    sil = np.zeros((int(0.5 * SR), 2), dtype=np.float32)
    combined = np.concatenate([sil, tone, sil, tone, sil], axis=0)
    src = workdir / "multi.wav"
    save_audio(AudioBuffer(combined, SR), src)

    split_dir = workdir / "clips"
    code, data = _run_cli(
        ["edit", "split-silence", "--input", str(src), "--threshold-db", "-45", "--min-silence-s", "0.3", "--keep-pad-s", "0.02", "--out-dir", str(split_dir)],
        capsys,
    )
    assert code == 0
    assert data["segment_count"] == 2

    # Concat equal-power crossfade test on constant signals: gain_a^2 + gain_b^2 = 1
    a = AudioBuffer(np.ones((SR, 2), dtype=np.float32) * 0.4, SR)
    b = AudioBuffer(np.ones((SR, 2), dtype=np.float32) * 0.4, SR)
    cat, meta = concat_audio([a, b], crossfade_s=0.25, curve="equal_power")
    expected_frames = SR + SR - int(0.25 * SR)
    assert cat.frames == expected_frames
    # Check midpoint of crossfade: 0.4*(sin(pi/4)+cos(pi/4)) = 0.4*sqrt(2)
    mid_idx = SR - int(0.25 * SR) // 2
    assert abs(float(cat.samples[mid_idx, 0]) - (0.4 * math.sqrt(2.0))) < 1e-3


def test_mixed_sample_rate_rejected_without_flag(workdir, capsys):
    p48 = workdir / "a48.wav"
    p96 = workdir / "b96.wav"
    save_audio(_sine(440.0, 0.5, sr=48000), p48)
    save_audio(_sine(440.0, 0.5, sr=96000), p96)

    out1 = workdir / "cat_fail.wav"
    c1, d1 = _run_cli(["edit", "concat", "--inputs", str(p48), str(p96), "--out", str(out1)], capsys)
    assert c1 == 1
    assert d1["status"] == "error"
    assert not out1.exists()

    out2 = workdir / "cat_ok.wav"
    c2, d2 = _run_cli(["edit", "concat", "--inputs", str(p48), str(p96), "--allow-resample", "--out", str(out2)], capsys)
    assert c2 == 0
    assert d2["metrics"]["after"]["sample_rate"] == 48000


def test_eq_match_eq_denoise_deess_dynamics_preserve_stereo():
    # Parametric EQ boost at 1000 Hz by +6 dB
    s1k = _sine(1000.0, 1.0, amp=0.2)
    boosted, _ = parametric_eq(s1k, frequency_hz=1000.0, gain_db=6.0, q=1.5)
    diff_db = analyze_buffer(boosted)["rms_dbfs"] - analyze_buffer(s1k)["rms_dbfs"]
    assert abs(diff_db - 6.0) < 0.3

    # Match EQ moves a bright noise closer to a warm reference while preserving stereo ILD
    rng = np.random.default_rng(123)
    white = rng.normal(0.0, 0.1, size=(SR * 2, 2)).astype(np.float32)
    white[:, 0] *= 2.0  # +6 dB left ILD
    src_buf = AudioBuffer(white, SR)
    ref_buf, _ = parametric_eq(AudioBuffer(rng.normal(0.0, 0.1, size=(SR * 2, 2)).astype(np.float32), SR), frequency_hz=200.0, gain_db=6.0, filter_type="lowshelf")
    fp_ref = extract_spectral_fingerprint(ref_buf)
    matched, _ = apply_match_eq(src_buf, fp_ref, strength=0.8, max_gain_db=6.0)
    # ILD preserved because identical symmetric FIR applied to both channels
    assert abs(analyze_buffer(matched)["stereo"]["ild_db"] - analyze_buffer(src_buf)["stereo"]["ild_db"]) < 0.05

    # Spectral denoise reduces stationary noise floor
    noise = rng.normal(0.0, 0.03, size=(SR * 2, 2)).astype(np.float32)
    clean_tone = _sine(800.0, 2.0, amp=0.3).samples
    noisy_buf = AudioBuffer(np.concatenate([noise[:SR // 2], clean_tone[:SR] + noise[:SR], noise[:SR // 2]], axis=0), SR)
    denoised, _ = spectral_denoise(noisy_buf, noise_start_s=0.0, noise_end_s=0.4, prop_decrease=0.8)
    before_floor = float(np.sqrt(np.mean(noisy_buf.samples[: SR // 3] ** 2)))
    after_floor = float(np.sqrt(np.mean(denoised.samples[: SR // 3] ** 2)))
    assert after_floor < before_floor * 0.5

    # De-esser attenuates 6.5 kHz burst while leaving 400 Hz tone almost untouched
    low_t = _sine(400.0, 1.0, amp=0.2).samples
    sib_t = _sine(6500.0, 1.0, amp=0.25).samples
    de_in = AudioBuffer(low_t + sib_t, SR)
    de_out, de_meta = dynamic_deesser(de_in, low_hz=4500.0, high_hz=9500.0, threshold_db=-24.0, ratio=6.0, max_reduction_db=8.0)
    assert de_meta["max_applied_reduction_db"] > 3.0
    assert analyze_buffer(de_out)["spectral_bands_dbfs"]["sibilance_4000_8000"] < analyze_buffer(de_in)["spectral_bands_dbfs"]["sibilance_4000_8000"] - 2.0

    # Stereo-linked compressor preserves ILD + true-peak limiter enforces ceiling
    hot = AudioBuffer(np.stack([s1k.samples[:, 0] * 6.0, s1k.samples[:, 1] * 3.0], axis=1), SR)
    comp, _ = compress_stereo_linked(hot, threshold_db=-12.0, ratio=4.0)
    assert abs(analyze_buffer(comp)["stereo"]["ild_db"] - 6.0206) < 0.05

    lim, _ = limit_true_peak(hot, ceiling_dbtp=-1.0)
    assert analyze_buffer(lim)["true_peak_dbtp"] <= -1.0 + 0.05


def test_timeline_preview_render_qa_gate_and_reproducibility(workdir, capsys):
    # Use Chinese + spaces in path to verify Windows Unicode path hygiene
    sub = workdir / "中文 路径 测试"
    sub.mkdir(parents=True, exist_ok=True)
    src_a = sub / "pulse_a.wav"
    src_b = sub / "bed_b.wav"

    a_arr = np.zeros((SR, 2), dtype=np.float32)
    a_arr[1000:1100, 0] = 0.5
    save_audio(AudioBuffer(a_arr, SR), src_a)
    save_audio(_sine(300.0, 0.5, amp=0.15), src_b)

    recipe = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2, "allow_resample": False},
        "sources": {"a": {"path": str(src_a)}, "b": {"path": str(src_b)}},
        "tracks": [
            {"id": "lead", "gain_db": 0.0, "clips": [{"source": "a", "at_s": 0.25}]},
            {
                "id": "bed",
                "gain_db": -12.0,
                "clips": [{"source": "b", "at_s": 0.0, "loop_to_s": 1.25}],
                "automation": [{"at_s": 0.0, "gain_db": 0.0}, {"at_s": 1.25, "gain_db": -6.0}],
            },
        ],
        "master": {"effects": [{"type": "limit", "ceiling_dbtp": -1.0}], "subtype": "FLOAT"},
        "qa": {"max_true_peak_dbtp": -1.0, "max_clipped_samples": 0, "require_finite": True},
    }
    rec_p = sub / "session.json"
    rec_p.write_text(json.dumps(recipe), encoding="utf-8")

    # Validate
    cv, dv = _run_cli(["timeline", "validate", "--recipe", str(rec_p)], capsys)
    assert cv == 0 and dv["valid"] is True

    # Preview (PNG + WAV + JSON)
    prev_png = sub / "round1.png"
    prev_wav = sub / "round1.wav"
    cp, dp = _run_cli(["timeline", "preview", "--recipe", str(rec_p), "--out", str(prev_png), "--audio-out", str(prev_wav)], capsys)
    assert cp == 0
    assert prev_png.exists() and prev_wav.exists()
    with Image.open(prev_png) as im:
        assert im.size == (1600, 1000)

    # Render twice from preview report -> bit-exact deterministic PCM
    fin1 = sub / "final1.wav"
    fin2 = sub / "final2.wav"
    c1, d1 = _run_cli(["timeline", "render", "--recipe", str(prev_png.with_suffix(".json")), "--out", str(fin1)], capsys)
    c2, d2 = _run_cli(["timeline", "render", "--recipe", str(prev_png.with_suffix(".json")), "--out", str(fin2)], capsys)
    assert c1 == 0 and c2 == 0
    assert d1["hashes"]["output"] == d2["hashes"]["output"]
    assert load_audio(fin1).frames == int(1.25 * SR)

    # Verify QA gate failure returns exit code 2
    cf, df = _run_cli(["verify", "--input", str(fin1), "--max-true-peak", "-40.0"], capsys)
    assert cf == 2
    assert df["status"] == "quality_gate_failed"
    assert len(df["violations"]) >= 1


def test_path_collision_and_rollback(workdir, capsys, monkeypatch):
    src = workdir / "in.wav"
    save_audio(_sine(440.0, 0.5, amp=0.2), src)

    # Output == input must fail with exit code 1 even with --overwrite
    c1, _ = _run_cli(["edit", "gain", "--input", str(src), "--gain-db", "-3", "--out", str(src), "--overwrite"], capsys)
    assert c1 == 1

    # Simulated sidecar failure rolls back audio output cleanly
    out = workdir / "will_rollback.wav"
    jout = workdir / "will_rollback.json"

    orig_write_text = Path.write_text

    def boom(self, *a, **kw):
        if self == jout:
            raise OSError("Simulated disk full on sidecar")
        return orig_write_text(self, *a, **kw)

    monkeypatch.setattr(Path, "write_text", boom)
    c2, _ = _run_cli(["edit", "gain", "--input", str(src), "--gain-db", "-3", "--out", str(out), "--json-out", str(jout)], capsys)
    assert c2 == 1
    assert not out.exists()
    assert not jout.exists()


def test_events_onset_and_csv_export(workdir, capsys):
    # Two clean bursts: left at 0.3s, right at 0.9s
    arr = np.zeros((int(1.5 * SR), 2), dtype=np.float32)
    b = _sine(1500.0, 0.08, amp=0.5, channels=1).samples[:, 0]
    arr[int(0.3 * SR) : int(0.3 * SR) + b.size, 0] = b
    arr[int(0.9 * SR) : int(0.9 * SR) + b.size, 1] = b
    src = workdir / "bursts.wav"
    csv_out = workdir / "onsets.csv"
    save_audio(AudioBuffer(arr, SR), src)

    code, data = _run_cli(["events", "onset", "--input", str(src), "--out", str(csv_out)], capsys)
    assert code == 0
    assert data["event_count"] >= 2
    sides = [e["dominant_side"] for e in data["events"]]
    assert "left" in sides and "right" in sides
    assert csv_out.exists()


@pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg not available on PATH")
def test_ffmpeg_rubberband_and_media_roundtrip(workdir, capsys):
    src = workdir / "tone.wav"
    save_audio(_sine(440.0, 1.5, amp=0.3), src)

    if HAS_RUBBERBAND:
        stretched = workdir / "fast.wav"
        c_rb, d_rb = _run_cli(["time", "stretch", "--input", str(src), "--tempo", "1.25", "--out", str(stretched), "--ffmpeg-tp-check"], capsys)
        assert c_rb == 0
        assert abs(d_rb["metrics"]["after"]["duration_s"] - 1.2) < 0.15
        assert d_rb["metrics"]["after"]["true_peak_dbtp_ffmpeg"] is not None

    # Pre-existing <out>.ffmetadata.txt must NEVER be overwritten or deleted
    cover = workdir / "cover.png"
    Image.new("RGB", (320, 240), (30, 40, 60)).save(cover)
    chap = workdir / "chapters.json"
    chap.write_text(json.dumps([{"start_s": 0.0, "title": "Part 1"}, {"start_s": 0.7, "title": "Part 2"}]), encoding="utf-8")
    mp4 = workdir / "still.mp4"
    precious = mp4.with_suffix(".ffmetadata.txt")
    precious.write_text("DO NOT DELETE ME", encoding="utf-8")

    c_sv, d_sv = _run_cli(
        ["media", "still-video", "--image", str(cover), "--audio", str(src), "--chapters", str(chap), "--out", str(mp4)],
        capsys,
    )
    assert c_sv == 0
    assert mp4.exists()
    assert d_sv["chapters_count"] == 2
    assert precious.exists() and precious.read_text(encoding="utf-8") == "DO NOT DELETE ME"

    extracted = workdir / "extracted.wav"
    c_ex, _ = _run_cli(["media", "extract", "--input", str(mp4), "--out", str(extracted)], capsys)
    assert c_ex == 0
    assert extracted.exists()

    # Audible offset verification on mux: burst at 0.30s muxed with +0.25s offset -> appears around ~0.55s
    burst_arr = np.zeros((int(1.5 * SR), 2), dtype=np.float32)
    b = _sine(1000.0, 0.10, amp=0.5, channels=1).samples[:, 0]
    burst_arr[int(0.30 * SR) : int(0.30 * SR) + b.size, :] = b[:, np.newaxis]
    burst_wav = workdir / "burst.wav"
    save_audio(AudioBuffer(burst_arr, SR), burst_wav)

    muxed = workdir / "muxed.mp4"
    c_mx, d_mx = _run_cli(
        ["media", "mux", "--video", str(mp4), "--audio", str(burst_wav), "--offset-s", "0.25", "--out", str(muxed)],
        capsys,
    )
    assert c_mx == 0
    assert muxed.exists()
    assert len(d_mx["streams"]) >= 2
    # Decode muxed audio and check burst onset shifted forward relative to 0.30s
    mux_dec = load_audio(muxed)
    env = np.max(np.abs(mux_dec.samples), axis=1)
    first_loud = int(np.argmax(env > 0.15)) / float(mux_dec.sample_rate)
    assert first_loud >= 0.45  # shifted well past original 0.30s


def test_p0_argparse_json_and_exit_code_1(capsys):
    code, data = _run_cli(["inspect"], capsys)
    assert code == 1
    assert data["status"] == "error"
    assert "input" in data["error"].lower()


def test_p0_external_effect_inputs_and_preview_rollback(workdir, capsys, monkeypatch):
    import audio_engine.audit as audit_mod

    src = workdir / "src.wav"
    ref = workdir / "ref.wav"
    noise = workdir / "noise.wav"
    save_audio(_sine(500.0, 1.0, amp=0.25), src)
    save_audio(_sine(300.0, 1.0, amp=0.25), ref)
    rng = np.random.default_rng(11)
    save_audio(AudioBuffer(rng.normal(0.0, 0.01, size=(SR, 2)).astype(np.float32), SR), noise)

    recipe = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2},
        "sources": {"s": {"path": str(src)}},
        "tracks": [{
            "id": "t1",
            "clips": [{"source": "s", "at_s": 0.0}],
            "effects": [
                {"type": "denoise", "noise_path": str(noise), "prop_decrease": 0.5},
                {"type": "match_eq", "reference_path": str(ref), "strength": 0.5},
            ],
        }],
    }
    rec_p = workdir / "ext.json"
    rec_p.write_text(json.dumps(recipe), encoding="utf-8")

    # Attempting to overwrite external noise_path or reference_path MUST fail even with --overwrite
    c1, _ = _run_cli(["timeline", "render", "--recipe", str(rec_p), "--out", str(noise), "--overwrite"], capsys)
    c2, _ = _run_cli(["timeline", "render", "--recipe", str(rec_p), "--out", str(ref), "--overwrite"], capsys)
    assert c1 == 1 and c2 == 1

    # Injected PNG failure during timeline preview MUST roll back existing WAV and JSON
    prev_png = workdir / "p.png"
    prev_wav = workdir / "p.wav"
    prev_json = workdir / "p.json"
    prev_wav.write_bytes(b"OLD_WAV_BYTES")
    prev_json.write_text("OLD_JSON", encoding="utf-8")

    monkeypatch.setattr(audit_mod, "render_diagnostic_sheet", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("PNG fail")))
    c3, _ = _run_cli(
        ["timeline", "preview", "--recipe", str(rec_p), "--out", str(prev_png), "--audio-out", str(prev_wav), "--json-out", str(prev_json), "--overwrite"],
        capsys,
    )
    assert c3 == 1
    assert prev_wav.read_bytes() == b"OLD_WAV_BYTES"
    assert prev_json.read_text(encoding="utf-8") == "OLD_JSON"
    assert not prev_png.exists()

    # visualize sheet --json-out <input> must fail before creating PNG
    vis_png = workdir / "vis_fail.png"
    c4, _ = _run_cli(["visualize", "sheet", "--input", str(src), "--out", str(vis_png), "--json-out", str(src), "--overwrite"], capsys)
    assert c4 == 1
    assert not vis_png.exists()


def test_p0_integer_clipping_and_strict_qa_gates(workdir, capsys):
    hot_p = workdir / "hot.wav"
    save_audio(_sine(440.0, 0.5, amp=1.25), hot_p, subtype="FLOAT")

    # PCM_32 and media extract PCM_24 must refuse silent clipping
    c1, _ = _run_cli(["edit", "gain", "--input", str(hot_p), "--gain-db", "0.0", "--subtype", "PCM_32", "--out", str(workdir / "c32.wav")], capsys)
    c2, _ = _run_cli(["media", "extract", "--input", str(hot_p), "--subtype", "PCM_24", "--out", str(workdir / "ex24.wav")], capsys)
    assert c1 == 1 and c2 == 1

    # Silence fails --min-lufs, mono fails --min-ild, empty WAV fails --max-true-peak, NaN fails exit 1
    sil_p = workdir / "sil.wav"
    mono_p = workdir / "mono.wav"
    empty_p = workdir / "empty.wav"
    save_audio(AudioBuffer(np.zeros((SR, 2), dtype=np.float32), SR), sil_p)
    save_audio(_sine(440.0, 0.6, amp=0.2, channels=1), mono_p)
    save_audio(AudioBuffer(np.zeros((0, 2), dtype=np.float32), SR), empty_p)

    cs, _ = _run_cli(["verify", "--input", str(sil_p), "--min-lufs", "-20"], capsys)
    cm, _ = _run_cli(["verify", "--input", str(mono_p), "--min-ild", "5"], capsys)
    ce, _ = _run_cli(["verify", "--input", str(empty_p), "--max-true-peak", "-1"], capsys)
    cn, _ = _run_cli(["verify", "--input", str(mono_p), "--max-true-peak", "nan"], capsys)
    assert cs == 2 and cm == 2 and ce == 2 and cn == 1


@pytest.mark.skipif(not HAS_EBUR128, reason="FFmpeg ebur128 filter unavailable")
def test_p0_ffmpeg_true_peak_cross_check(workdir, capsys):
    src = workdir / "tp.wav"
    save_audio(_sine(1000.0, 1.0, amp=0.5), src)
    code, data = _run_cli(["inspect", "--input", str(src), "--ffmpeg-tp-check"], capsys)
    assert code == 0
    assert data["metrics"]["true_peak_dbtp_ffmpeg"] is not None
    assert data["metrics"]["integrated_lufs_ffmpeg"] is not None


def test_p1_replay_overrides_and_float_wav_determinism(workdir, capsys):
    import time

    src = workdir / "src.wav"
    save_audio(_sine(440.0, 0.6, amp=0.25), src)
    rec = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2},
        "sources": {"s": {"path": str(src)}},
        "tracks": [{"id": "t1", "clips": [{"source": "s", "at_s": 0.0}]}],
        "master": {"subtype": "PCM_16", "dither": "none", "seed": 0},
    }
    rec_p = workdir / "rec.json"
    rec_p.write_text(json.dumps(rec), encoding="utf-8")

    # Override to PCM_24 + tpdf + seed 21 -> replay from report must preserve all three
    r1 = workdir / "r1.wav"
    c1, d1 = _run_cli(["timeline", "render", "--recipe", str(rec_p), "--subtype", "PCM_24", "--dither", "tpdf", "--seed", "21", "--out", str(r1)], capsys)
    assert c1 == 0
    assert d1["recipe"]["master"]["subtype"] == "PCM_24"
    assert d1["recipe"]["master"]["dither"] == "tpdf"
    assert d1["recipe"]["master"]["seed"] == 21

    r2 = workdir / "r2.wav"
    c2, d2 = _run_cli(["timeline", "render", "--recipe", str(r1.with_suffix(".json")), "--out", str(r2)], capsys)
    assert c2 == 0
    assert d2["encode"]["subtype"] == "PCM_24"
    assert d2["encode"]["dither"] == "tpdf"
    assert d2["hashes"]["output"] == d1["hashes"]["output"]

    # Explicit --subtype FLOAT must override recipe PCM_16, and float WAV hash must be identical after 1.1s delay
    f1 = workdir / "f1.wav"
    f2 = workdir / "f2.wav"
    cf1, df1 = _run_cli(["timeline", "render", "--recipe", str(rec_p), "--subtype", "FLOAT", "--out", str(f1)], capsys)
    time.sleep(1.1)
    cf2, df2 = _run_cli(["timeline", "render", "--recipe", str(rec_p), "--subtype", "FLOAT", "--out", str(f2)], capsys)
    assert cf1 == 0 and cf2 == 0
    assert df1["encode"]["subtype"] == "FLOAT"
    assert df1["hashes"]["output"] == df2["hashes"]["output"]
    assert df1["hashes"]["output_pcm_sha256"] == df2["hashes"]["output_pcm_sha256"]


def test_p1_ild_energy_pan_itd_antiphase_and_edge_cases(workdir, capsys):
    # Asymmetric 2:1 -> target 0 dB ILD preserves exact total stereo power
    s = _sine(500.0, 1.0, amp=0.25, channels=1).samples[:, 0]
    asym = AudioBuffer(np.stack([s * 2.0, s], axis=1), SR)
    orig_power = float(np.mean(asym.samples.astype(np.float64) ** 2))
    bal, _ = apply_ild(asym, 0.0, mode="target", preserve_energy=True)
    new_power = float(np.mean(bal.samples.astype(np.float64) ** 2))
    assert abs(new_power - orig_power) / orig_power < 1e-4

    # Stereo center pan reports effective unity gains
    _, pmeta = apply_pan(asym, 0.0)
    assert abs(pmeta["left_gain"] - 1.0) < 1e-5 and abs(pmeta["right_gain"] - 1.0) < 1e-5

    # 10 independent noise trials must ALL return itd_ms=None; +5ms delay must measure +5ms
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        ind = AudioBuffer(rng.normal(0.0, 0.1, size=(SR, 2)).astype(np.float32), SR)
        assert analyze_buffer(ind)["stereo"]["itd_ms"] is None

    rng = np.random.default_rng(999)
    n_mono = rng.normal(0.0, 0.15, size=(SR * 2,)).astype(np.float32)
    d5, _ = apply_itd(AudioBuffer(np.stack([n_mono, n_mono], axis=1), SR), 5.0)
    assert abs(analyze_buffer(d5)["stereo"]["itd_ms"] - 5.0) <= (1000.0 / SR)

    # Anti-phase stereo sine must NOT cancel in spectral bands, fingerprint, or spectrogram
    anti = AudioBuffer(np.stack([s, -s], axis=1), SR)
    m_anti = analyze_buffer(anti)
    assert m_anti["spectral_bands_dbfs"]["low_mid_250_1000"] is not None
    assert m_anti["spectral_bands_dbfs"]["low_mid_250_1000"] > -20.0
    fp_inphase = extract_spectral_fingerprint(AudioBuffer(np.stack([s, s], axis=1), SR))
    fp_anti = extract_spectral_fingerprint(anti)
    assert max(fp_anti["absolute_db"]) > -45.0
    assert abs(max(fp_anti["absolute_db"]) - max(fp_inphase["absolute_db"])) < 1e-3

    # Short --zero-phase must raise ValidationError; 1-frame fade-out must zero the sample
    tiny = _sine(440.0, 0.0002, amp=0.5)
    with pytest.raises(Exception):
        highpass_filter(tiny, 100.0, order=4, zero_phase=True)
    one_f = AudioBuffer(np.ones((1, 2), dtype=np.float32) * 0.5, SR)
    faded_1, _ = apply_fade(one_f, fade_out_s=1.0 / SR)
    assert float(np.max(np.abs(faded_1.samples))) == 0.0

    # Local fade invariance check on disk
    f_src = workdir / "f_in.wav"
    f_out = workdir / "f_out.wav"
    save_audio(_sine(440.0, 1.0, amp=0.3), f_src)
    cf, df = _run_cli(["edit", "fade", "--input", str(f_src), "--fade-in-s", "0.1", "--fade-out-s", "0.1", "--out", str(f_out)], capsys)
    assert cf == 0
    assert df["checks"]["changed_samples_outside_edit_region"] == 0

    # Full-scale 0 dBFS audio diagnostic sheet succeeds cleanly
    fs_png = workdir / "fs.png"
    render_diagnostic_sheet(_sine(1000.0, 0.6, amp=1.0), fs_png)
    assert fs_png.exists()

    # Unknown effect & mono pan rejected by timeline validate
    bad_rec = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 1},
        "sources": {"s": {"path": str(f_src)}},
        "tracks": [{"id": "t1", "pan": 0.5, "clips": [{"source": "s", "at_s": 0.0}]}],
    }
    bad_p = workdir / "bad_mono_pan.json"
    bad_p.write_text(json.dumps(bad_rec), encoding="utf-8")
    cb, _ = _run_cli(["timeline", "validate", "--recipe", str(bad_p)], capsys)
    assert cb == 1


def test_r2_qa_unavailable_metrics_fail_consistently(workdir, capsys):
    short_loud = workdir / "loud_50ms.wav"
    sil_p = workdir / "sil2.wav"
    save_audio(_sine(1000.0, 0.05, amp=0.8), short_loud)
    save_audio(AudioBuffer(np.zeros((SR, 2), dtype=np.float32), SR), sil_p)

    c1, d1 = _run_cli(["verify", "--input", str(short_loud), "--max-lufs", "-50"], capsys)
    c2, d2 = _run_cli(["verify", "--input", str(sil_p), "--max-lufs", "-50"], capsys)
    c3, d3 = _run_cli(["verify", "--input", str(sil_p), "--max-true-peak", "-1"], capsys)
    assert c1 == 2 and d1["status"] == "quality_gate_failed"
    assert c2 == 2 and d2["status"] == "quality_gate_failed"
    assert c3 == 2 and d3["status"] == "quality_gate_failed"


def test_r2_timeline_validation_strict_and_per_track_stretch(workdir, capsys):
    stereo_p = workdir / "st.wav"
    short_p = workdir / "short_250ms.wav"
    save_audio(_sine(440.0, 1.0, amp=0.25, channels=2), stereo_p)
    save_audio(_sine(660.0, 0.25, amp=0.25, channels=2), short_p)

    # Missing required params, stereo->mono source, and NaN loop_to_s must all fail validate
    bad_cases = [
        {"schema_version": 1, "project": {"sample_rate": SR, "channels": 2}, "sources": {"s": {"path": str(stereo_p)}},
         "tracks": [{"id": "t1", "clips": [{"source": "s", "at_s": 0.0}], "effects": [{"type": "gain"}]}]},
        {"schema_version": 1, "project": {"sample_rate": SR, "channels": 2}, "sources": {"s": {"path": str(stereo_p)}},
         "tracks": [{"id": "t1", "clips": [{"source": "s", "at_s": 0.0}], "effects": [{"type": "match_eq"}]}]},
        {"schema_version": 1, "project": {"sample_rate": SR, "channels": 1}, "sources": {"s": {"path": str(stereo_p)}},
         "tracks": [{"id": "t1", "clips": [{"source": "s", "at_s": 0.0}]}]},
        {"schema_version": 1, "project": {"sample_rate": SR, "channels": 2}, "sources": {"s": {"path": str(stereo_p)}},
         "tracks": [{"id": "t1", "clips": [{"source": "s", "at_s": 0.0, "loop_to_s": "nan"}]}]},
    ]
    for i, rec in enumerate(bad_cases):
        rp = workdir / f"bad_{i}.json"
        rp.write_text(json.dumps(rec), encoding="utf-8")
        code, _ = _run_cli(["timeline", "validate", "--recipe", str(rp)], capsys)
        assert code == 1, f"bad_case #{i} should have failed validate"

    if HAS_RUBBERBAND:
        # 0.25s track stretched at tempo=0.5 (~0.5s) beside 1.0s track -> output stays ~1.0s (48000 frames), not ~2.0s
        rec_t = {
            "schema_version": 1,
            "project": {"sample_rate": SR, "channels": 2},
            "sources": {"long": {"path": str(stereo_p)}, "short": {"path": str(short_p)}},
            "tracks": [
                {"id": "long", "clips": [{"source": "long", "at_s": 0.0}]},
                {"id": "short", "clips": [{"source": "short", "at_s": 0.0}], "effects": [{"type": "time", "tempo": 0.5}]},
            ],
        }
        rt_p = workdir / "track_stretch_recipe.json"
        rt_p.write_text(json.dumps(rec_t), encoding="utf-8")
        out_t = workdir / "track_stretch_out.wav"
        ct, dt = _run_cli(["timeline", "render", "--recipe", str(rt_p), "--out", str(out_t)], capsys)
        assert ct == 0
        assert dt["metrics"]["after"]["frames"] == SR


@pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg not available on PATH")
def test_r2_mux_safety_exact_sample_delay_and_windows_unicode(workdir, capsys):
    src = workdir / "one_sec.wav"
    hot = workdir / "hot_15.wav"
    save_audio(_sine(440.0, 1.0, amp=0.3), src)
    save_audio(_sine(440.0, 1.0, amp=1.5), hot, subtype="FLOAT")

    cover = workdir / "cov.png"
    Image.new("RGB", (160, 120), (20, 30, 40)).save(cover)
    vid = workdir / "vid.mp4"
    cs, _ = _run_cli(["media", "still-video", "--image", str(cover), "--audio", str(src), "--out", str(vid)], capsys)
    assert cs == 0

    # Excessive negative offset must fail and preserve pre-existing output
    existing = workdir / "keep.mp4"
    existing.write_bytes(b"KEEP_EXISTING_MP4")
    c_neg, _ = _run_cli(
        ["media", "mux", "--video", str(vid), "--audio", str(src), "--offset-s", "-1.5", "--out", str(existing), "--overwrite"],
        capsys,
    )
    assert c_neg == 1
    assert existing.read_bytes() == b"KEEP_EXISTING_MP4"

    # Integer PCM mux codec must refuse >1.0 float input
    c_clip, _ = _run_cli(
        ["media", "mux", "--video", str(vid), "--audio", str(hot), "--audio-codec", "pcm_s16le", "--out", str(workdir / "clip.mkv")],
        capsys,
    )
    assert c_clip == 1

    # Exact sample-accurate +5 and +10 sample delay on lossless PCM mux
    imp = np.zeros((SR, 2), dtype=np.float32)
    imp[1000, :] = 0.8
    imp_p = workdir / "imp.wav"
    save_audio(AudioBuffer(imp, SR), imp_p)
    for n_samp in (5, 10):
        out_mkv = workdir / f"imp_{n_samp}.mkv"
        cm, _ = _run_cli(
            ["media", "mux", "--video", str(vid), "--audio", str(imp_p), "--offset-s", f"{n_samp / SR:.9f}", "--audio-codec", "pcm_f32le", "--out", str(out_mkv)],
            capsys,
        )
        assert cm == 0
        dec = load_audio(out_mkv)
        assert int(np.argmax(np.abs(dec.samples[:, 0]))) == 1000 + n_samp

    # Real subprocess test with Chinese + emoji filename under default locale
    uni_dir = workdir / "中文测试_🎧"
    uni_dir.mkdir(parents=True, exist_ok=True)
    uni_in = uni_dir / "示例音频_🎵.wav"
    uni_out = uni_dir / "输出_🎵.wav"
    save_audio(_sine(440.0, 0.6, amp=0.3), uni_in)

    proc = subprocess.run(
        [sys.executable, "-B", str(SCRIPTS_DIR / "audio_compose.py"), "inspect", "--input", str(uni_in), "--ffmpeg-tp-check"],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    parsed = json.loads(proc.stdout.decode("utf-8"))
    assert parsed["metrics"]["true_peak_dbtp_ffmpeg"] is not None

    proc2 = subprocess.run(
        [sys.executable, "-B", str(SCRIPTS_DIR / "audio_compose.py"), "edit", "gain", "--input", str(uni_in), "--gain-db", "-3", "--out", str(uni_out)],
        capture_output=True,
        check=False,
    )
    assert proc2.returncode == 0
    parsed2 = json.loads(proc2.stdout.decode("utf-8"))
    assert parsed2["status"] == "ok"


@pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg not available on PATH")
def test_r3_empty_still_video_zero_packet_video_and_strict_integer_ceiling(workdir, capsys):
    cover = workdir / "cov3.png"
    Image.new("RGB", (160, 120), (15, 25, 35)).save(cover)

    # 1. Zero-frame WAV must fail still-video immediately (never hang looping)
    empty_wav = workdir / "empty0.wav"
    save_audio(AudioBuffer(np.zeros((0, 2), dtype=np.float32), SR), empty_wav)
    c_emp, _ = _run_cli(["media", "still-video", "--image", str(cover), "--audio", str(empty_wav), "--out", str(workdir / "never.mp4")], capsys)
    assert c_emp == 1
    assert not (workdir / "never.mp4").exists()

    # 2. Strict > 1.0 ceiling across pcm_s64le mux, pcm_s16le still-video, and 1.0000001192 float32 peak
    hot_15 = workdir / "hot15.wav"
    save_audio(_sine(440.0, 0.5, amp=1.5), hot_15, subtype="FLOAT")
    barely_over = workdir / "over_eps.wav"
    over_arr = np.zeros((SR // 2, 2), dtype=np.float32)
    over_arr[100, 0] = np.float32(1.0000001192)
    save_audio(AudioBuffer(over_arr, SR), barely_over, subtype="FLOAT")

    valid_wav = workdir / "valid.wav"
    save_audio(_sine(440.0, 0.5, amp=0.3), valid_wav)
    vid = workdir / "v.mp4"
    assert _run_cli(["media", "still-video", "--image", str(cover), "--audio", str(valid_wav), "--out", str(vid)], capsys)[0] == 0

    c_s64, _ = _run_cli(["media", "mux", "--video", str(vid), "--audio", str(hot_15), "--audio-codec", "pcm_s64le", "--out", str(workdir / "s64.mkv")], capsys)
    c_sv16, _ = _run_cli(["media", "still-video", "--image", str(cover), "--audio", str(hot_15), "--audio-codec", "pcm_s16le", "--out", str(workdir / "sv16.mkv")], capsys)
    c_eps_mux, _ = _run_cli(["media", "mux", "--video", str(vid), "--audio", str(barely_over), "--audio-codec", "pcm_s32le", "--out", str(workdir / "eps.mkv")], capsys)
    c_eps_wav, _ = _run_cli(["edit", "gain", "--input", str(barely_over), "--gain-db", "0.0", "--subtype", "PCM_32", "--out", str(workdir / "eps32.wav")], capsys)
    assert c_s64 == 1 and c_sv16 == 1 and c_eps_mux == 1 and c_eps_wav == 1

    # 3. Video container with 0 readable video packets must fail mux and preserve existing output
    zero_pkt_mkv = workdir / "zero_vid.mkv"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1",
         "-t", "0", "-c:v", "libx264", str(zero_pkt_mkv)],
        check=True,
    )
    keep_out = workdir / "keep_valid.mkv"
    keep_out.write_bytes(b"KEEP_ME")
    c_zvid, _ = _run_cli(
        ["media", "mux", "--video", str(zero_pkt_mkv), "--audio", str(valid_wav), "--out", str(keep_out), "--overwrite"],
        capsys,
    )
    assert c_zvid == 1
    assert keep_out.read_bytes() == b"KEEP_ME"


@pytest.mark.skipif(not HAS_RUBBERBAND, reason="FFmpeg rubberband filter not available")
def test_rubberband_channel_mode_prevents_high_ild_crosstalk(workdir, capsys):
    # Hard-panned stereo signal with transients on Right and near-silent Left (|ILD| > 40 dB)
    n = int(SR * 1.5)
    t = np.arange(n, dtype=np.float64) / SR
    right = 0.20 * np.sin(2.0 * np.pi * 440.0 * t)
    # Add short broadband impulses to stress phase-vocoder Mid/Side cancellation
    rng = np.random.default_rng(1234)
    for pos in (int(0.3 * SR), int(0.7 * SR), int(1.1 * SR)):
        right[pos : pos + 400] += 0.35 * rng.standard_normal(400) * np.hanning(400)
    left = 1e-4 * rng.standard_normal(n)  # ~ -80 dBFS quiet opposite channel
    hard_panned = AudioBuffer(samples=np.stack([left, right], axis=1).astype(np.float32), sample_rate=SR)
    src = workdir / "hard_panned.wav"
    save_audio(hard_panned, src, subtype="FLOAT")

    # 1. Default --channels auto must resolve to 'apart' and prevent crosstalk into quiet Left channel
    out_auto = workdir / "hp_auto.wav"
    c_auto, d_auto = _run_cli(
        ["time", "stretch", "--input", str(src), "--tempo", "0.93", "--out", str(out_auto)],
        capsys,
    )
    assert c_auto == 0
    assert d_auto["operation"]["channels_requested"] == "auto"
    assert d_auto["operation"]["channels_resolved"] == "apart"
    assert d_auto["metrics"]["after"]["rms_per_channel_dbfs"][0] < -65.0
    assert d_auto["metrics"]["after"]["stereo"]["ild_db"] < -40.0

    # 2. Centered stereo with --channels auto must resolve to 'together'
    centered = workdir / "centered.wav"
    save_audio(_sine(440.0, 1.0, amp=0.25, channels=2), centered, subtype="FLOAT")
    out_ctr = workdir / "ctr_auto.wav"
    c_ctr, d_ctr = _run_cli(
        ["time", "stretch", "--input", str(centered), "--tempo", "0.95", "--out", str(out_ctr)],
        capsys,
    )
    assert c_ctr == 0
    assert d_ctr["operation"]["channels_resolved"] == "together"

    # 3. Timeline validate must reject invalid time.channels and accept valid time.channels
    bad_rec = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2},
        "sources": {"s": {"path": str(src)}},
        "tracks": [{"id": "t", "clips": [{"source": "s", "at_s": 0.0}], "effects": [{"type": "time", "tempo": 0.95, "channels": "bad"}]}],
    }
    bad_p = workdir / "bad_time_channels.json"
    bad_p.write_text(json.dumps(bad_rec), encoding="utf-8")
    c_bad, _ = _run_cli(["timeline", "validate", "--recipe", str(bad_p)], capsys)
    assert c_bad == 1

    good_rec = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2},
        "sources": {"s": {"path": str(src)}},
        "tracks": [{"id": "t", "clips": [{"source": "s", "at_s": 0.0}], "effects": [{"type": "time", "tempo": 0.95, "channels": "apart"}]}],
    }
    good_p = workdir / "good_time_channels.json"
    good_p.write_text(json.dumps(good_rec), encoding="utf-8")
    c_good, _ = _run_cli(["timeline", "validate", "--recipe", str(good_p)], capsys)
    assert c_good == 0


def test_streaming_inspect_analyze_frames_and_bounded_range_export(workdir, capsys):
    # Synthesize 3.0s stereo float WAV: 1.5s Left-dominant 500 Hz + 1.5s Right-dominant 2000 Hz + >0 dBFS float peak
    n = SR * 3
    t = np.arange(n, dtype=np.float64) / SR
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    half = SR * 3 // 2
    left[:half] = 0.25 * np.sin(2.0 * np.pi * 500.0 * t[:half])
    right[:half] = 0.01 * np.sin(2.0 * np.pi * 500.0 * t[:half])
    left[half:] = 0.01 * np.sin(2.0 * np.pi * 2000.0 * t[half:])
    right[half:] = 0.20 * np.sin(2.0 * np.pi * 2000.0 * t[half:])
    left[1000] = 1.25  # float32 >0 dBFS peak (recoverable)

    src = workdir / "long_synth.wav"
    save_audio(AudioBuffer(samples=np.stack([left, right], axis=1).astype(np.float32), sample_rate=SR), src, subtype="FLOAT")

    # 1. inspect --stream matches full inspect within tight tolerances & reports over_full_scale_samples
    c_full, d_full = _run_cli(["inspect", "--input", str(src)], capsys)
    c_str, d_str = _run_cli(["inspect", "--input", str(src), "--stream", "--block-s", "1.0"], capsys)
    assert c_full == 0 and c_str == 0
    assert abs(d_full["metrics"]["rms_dbfs"] - d_str["metrics"]["rms_dbfs"]) < 1e-3
    assert abs(d_full["metrics"]["sample_peak_dbfs"] - d_str["metrics"]["sample_peak_dbfs"]) < 1e-3
    assert abs(d_full["metrics"]["true_peak_dbtp"] - d_str["metrics"]["true_peak_dbtp"]) < 0.05
    assert abs(d_full["metrics"]["stereo"]["ild_db"] - d_str["metrics"]["stereo"]["ild_db"]) < 1e-3
    assert d_str["metrics"]["over_full_scale_samples"] == 1
    assert "spectral_bands_density_dbfs_per_khz" in d_str["metrics"]

    # 2. analyze frames must be invariant to block_s (chunk size)
    jl_a = workdir / "frames_a.jsonl"
    jl_b = workdir / "frames_b.jsonl"
    ca, da = _run_cli(
        ["analyze", "frames", "--input", str(src), "--out", str(jl_a), "--window-ms", "100", "--hop-ms", "50", "--highpass-hz", "40", "--block-s", "0.7"],
        capsys,
    )
    cb, db = _run_cli(
        ["analyze", "frames", "--input", str(src), "--out", str(jl_b), "--window-ms", "100", "--hop-ms", "50", "--highpass-hz", "40", "--block-s", "1.3"],
        capsys,
    )
    assert ca == 0 and cb == 0
    assert da["analysis"]["row_count"] == db["analysis"]["row_count"]
    assert jl_a.read_text(encoding="utf-8") == jl_b.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in jl_a.read_text(encoding="utf-8").splitlines()]
    assert rows[2]["ild_db"] > 20.0  # first half is Left dominant
    assert rows[-3]["ild_db"] < -20.0  # second half is Right dominant
    assert "hp_ild_db" in rows[0]

    # 3. edit trim --start-frame/--end-frame performs bounded read with bit-exact FLOAT sample match
    tr_out = workdir / "trimmed_frames.wav"
    c_tr, d_tr = _run_cli(
        ["edit", "trim", "--input", str(src), "--start-frame", "24000", "--end-frame", "72000", "--out", str(tr_out), "--subtype", "FLOAT"],
        capsys,
    )
    assert c_tr == 0
    assert d_tr["operation"]["bounded_io"] is True
    assert d_tr["metrics"]["after"]["frames"] == 48000
    reloaded_tr = load_audio(tr_out)
    full_src = load_audio(src)
    assert np.array_equal(reloaded_tr.samples, full_src.samples[24000:72000])

    # Mixing --start-frame and --start-s must be rejected
    c_mix, _ = _run_cli(
        ["edit", "trim", "--input", str(src), "--start-frame", "0", "--end-s", "1.0", "--out", str(workdir / "bad_mix.wav")],
        capsys,
    )
    assert c_mix == 1

    # 4. edit export-ranges exports multiple slices with padding/gain/fade and enforces atomic rollback
    ranges_spec = {
        "schema_version": 1,
        "ranges": [
            {"id": "part_left", "start_frame": 12000, "end_frame": 36000, "pad_before_frames": 2400, "pad_after_frames": 2400, "gain_db": -6.0206, "fade_in_s": 0.01, "fade_out_s": 0.01},
            {"id": "part_right", "start_frame": 84000, "end_frame": 120000},
        ],
    }
    rf = workdir / "ranges.json"
    rf.write_text(json.dumps(ranges_spec), encoding="utf-8")
    exp_dir = workdir / "exported_ranges"
    c_er, d_er = _run_cli(
        ["edit", "export-ranges", "--input", str(src), "--ranges", str(rf), "--out-dir", str(exp_dir), "--subtype", "FLOAT"],
        capsys,
    )
    assert c_er == 0
    assert d_er["exported_count"] == 2
    assert d_er["exports"][0]["frames"] == 28800
    assert d_er["exports"][1]["frames"] == 36000
    assert np.array_equal(load_audio(exp_dir / "part_right.wav").samples, full_src.samples[84000:120000])

    # 5. Exact digital-zero channel in inspect --stream and analyze frames must not crash (floor=-120 dB)
    z_left = np.zeros(SR, dtype=np.float32)
    z_right = (0.2 * np.sin(2.0 * np.pi * 440.0 * np.arange(SR) / SR)).astype(np.float32)
    z_src = workdir / "one_ch_zero.wav"
    save_audio(AudioBuffer(samples=np.stack([z_left, z_right], axis=1), sample_rate=SR), z_src, subtype="FLOAT")
    cz1, dz1 = _run_cli(["inspect", "--input", str(z_src), "--stream", "--block-s", "0.6"], capsys)
    cz2, dz2 = _run_cli(
        ["analyze", "frames", "--input", str(z_src), "--out", str(workdir / "z_frames.jsonl"), "--window-ms", "100", "--hop-ms", "50", "--highpass-hz", "40"],
        capsys,
    )
    assert cz1 == 0 and cz2 == 0
    assert dz1["metrics"]["stereo"]["ild_db"] is None
    assert dz1["metrics"]["stereo"]["windowed_ild_median_db"] < -80.0
    assert dz2["analysis"]["row_count"] > 0


def test_streaming_adversarial_edge_cases_and_rollback(workdir, capsys):
    from audio_engine.streaming import analyze_frames_streaming

    # 1. Cross-block true peak: smooth Hann pulse peaked at exact 1.0s block boundary
    n = SR * 2
    t = np.arange(n, dtype=np.float64) / SR
    env = np.zeros(n, dtype=np.float64)
    win_len = 2000
    env[SR - win_len // 2 : SR + win_len // 2] = 0.95 * np.hanning(win_len)
    pulse = np.stack([env, env], axis=1).astype(np.float32)
    p_wav = workdir / "cross_block_peak.wav"
    save_audio(AudioBuffer(samples=pulse, sample_rate=SR), p_wav, subtype="FLOAT")
    _, d_full = _run_cli(["inspect", "--input", str(p_wav)], capsys)
    _, d_1s = _run_cli(["inspect", "--input", str(p_wav), "--stream", "--block-s", "1.0"], capsys)
    _, d_11s = _run_cli(["inspect", "--input", str(p_wav), "--stream", "--block-s", "1.1"], capsys)
    assert abs(d_1s["metrics"]["true_peak_dbtp"] - d_full["metrics"]["true_peak_dbtp"]) < 0.02
    assert abs(d_11s["metrics"]["true_peak_dbtp"] - d_full["metrics"]["true_peak_dbtp"]) < 0.02

    # 2. Non-stationary trailing tail Welch PSD invariance across block sizes (1.0s silence + 0.1s 2kHz sine)
    n2 = int(SR * 1.1)
    ns = np.zeros((n2, 2), dtype=np.float32)
    tail_t = np.arange(n2 - SR, dtype=np.float64) / SR
    tail_sig = (0.25 * np.sin(2.0 * np.pi * 2000.0 * tail_t)).astype(np.float32)
    ns[SR:, 0] = tail_sig
    ns[SR:, 1] = tail_sig
    ns_wav = workdir / "nonstationary_tail.wav"
    save_audio(AudioBuffer(samples=ns, sample_rate=SR), ns_wav, subtype="FLOAT")
    _, dw1 = _run_cli(["inspect", "--input", str(ns_wav), "--stream", "--block-s", "1.0"], capsys)
    _, dw2 = _run_cli(["inspect", "--input", str(ns_wav), "--stream", "--block-s", "3.0"], capsys)
    assert abs(dw1["metrics"]["spectral_bands_dbfs"]["mid_1000_4000"] - dw2["metrics"]["spectral_bands_dbfs"]["mid_1000_4000"]) < 0.05

    # 3. High-DC low-variance Pearson correlation accuracy + short all-zero silence_ratio=1.0
    rng = np.random.default_rng(77)
    dc_l = 0.5 + 1e-3 * rng.standard_normal(SR)
    dc_r = 0.5 + 1e-3 * rng.standard_normal(SR)
    ref_corr = float(np.corrcoef(dc_l, dc_r)[0, 1])
    dc_wav = workdir / "high_dc.wav"
    save_audio(AudioBuffer(samples=np.stack([dc_l, dc_r], axis=1).astype(np.float32), sample_rate=SR), dc_wav, subtype="FLOAT")
    _, d_dc = _run_cli(["inspect", "--input", str(dc_wav), "--stream", "--block-s", "0.4"], capsys)
    assert abs(d_dc["metrics"]["stereo"]["correlation"] - ref_corr) < 0.002

    zero_short = workdir / "zero_1000.wav"
    save_audio(AudioBuffer(samples=np.zeros((1000, 2), dtype=np.float32), sample_rate=SR), zero_short, subtype="FLOAT")
    _, d_zs = _run_cli(["inspect", "--input", str(zero_short), "--stream"], capsys)
    assert d_zs["metrics"]["silence_ratio"] == 1.0
    assert d_zs["metrics"]["active_duration_s"] == 0.0

    # 4. Nyquist Parseval accuracy on alternating +/-0.5 signal (even & odd window lengths)
    alt = np.tile(np.array([[0.5, 0.5], [-0.5, -0.5]], dtype=np.float32), (SR // 2, 1))
    nyq_wav = workdir / "nyquist_alt.wav"
    save_audio(AudioBuffer(samples=alt, sample_rate=SR), nyq_wav, subtype="FLOAT")
    nyq_jl = workdir / "nyq_frames.jsonl"
    c_nyq, _ = _run_cli(
        ["analyze", "frames", "--input", str(nyq_wav), "--out", str(nyq_jl), "--window-ms", "100", "--hop-ms", "50"],
        capsys,
    )
    assert c_nyq == 0
    nyq_row = json.loads(nyq_jl.read_text(encoding="utf-8").splitlines()[0])
    assert abs(nyq_row["bands_db"]["band_16000_24000"] - (-6.02)) < 0.3

    # 5. Path safety: --bands overwrite blocked, --ext path traversal blocked, API input==output blocked
    bands_cfg = workdir / "bands.json"
    bands_cfg.write_text(json.dumps([{"name": "all", "low_hz": 0, "high_hz": 24000}]), encoding="utf-8")
    c_ov, _ = _run_cli(
        ["analyze", "frames", "--input", str(p_wav), "--bands", str(bands_cfg), "--out", str(bands_cfg), "--overwrite"],
        capsys,
    )
    assert c_ov == 1
    assert "all" in bands_cfg.read_text(encoding="utf-8")

    same_blocked = False
    try:
        analyze_frames_streaming(p_wav, out_path=p_wav)
    except Exception:
        same_blocked = True
    assert same_blocked

    # 6. Strict validation & rollback when 2nd export-ranges entry fails integer PCM clipping
    hot = np.zeros((SR, 2), dtype=np.float32)
    hot[: SR // 2, :] = 0.2
    hot[SR // 2 :, :] = 1.5  # will fail PCM_24 silent-clip guard on 2nd slice!
    hot_wav = workdir / "hot_second_half.wav"
    save_audio(AudioBuffer(samples=hot, sample_rate=SR), hot_wav, subtype="FLOAT")

    bad_ext_rf = workdir / "rf_ext.json"
    bad_ext_rf.write_text(json.dumps({"ranges": [{"id": "ok1", "start_frame": 0, "end_frame": 4800}]}), encoding="utf-8")
    c_ext, _ = _run_cli(
        ["edit", "export-ranges", "--input", str(hot_wav), "--ranges", str(bad_ext_rf), "--out-dir", str(workdir / "e1"), "--ext", "wav/../../evil.wav"],
        capsys,
    )
    assert c_ext == 1

    # Reject non-int float frame & negative fade & negative block-s & negative start-s
    bad_float_rf = workdir / "rf_float.json"
    bad_float_rf.write_text(json.dumps({"ranges": [{"id": "f1", "start_frame": 0.5, "end_frame": 4800}]}), encoding="utf-8")
    assert _run_cli(["edit", "export-ranges", "--input", str(hot_wav), "--ranges", str(bad_float_rf), "--out-dir", str(workdir / "e2")], capsys)[0] == 1
    assert _run_cli(["analyze", "frames", "--input", str(hot_wav), "--out", str(workdir / "negb.jsonl"), "--block-s", "-1"], capsys)[0] == 1
    assert _run_cli(["edit", "trim", "--input", str(hot_wav), "--start-s", "-0.00001", "--out", str(workdir / "negs.wav")], capsys)[0] == 1

    # Rollback test: pre-existing first file must be restored if 2nd slice fails PCM_24 clip check
    rb_dir = workdir / "rb_ranges"
    rb_dir.mkdir(parents=True, exist_ok=True)
    keep_first = rb_dir / "s1.wav"
    keep_first.write_bytes(b"ORIGINAL_S1_BYTES")
    rb_rf = workdir / "rf_rb.json"
    rb_rf.write_text(
        json.dumps({
            "ranges": [
                {"id": "s1", "start_frame": 0, "end_frame": 4800},
                {"id": "s2", "start_frame": SR // 2, "end_frame": SR // 2 + 4800},
            ]
        }),
        encoding="utf-8",
    )
    c_rb, _ = _run_cli(
        ["edit", "export-ranges", "--input", str(hot_wav), "--ranges", str(rb_rf), "--out-dir", str(rb_dir), "--subtype", "PCM_24", "--overwrite"],
        capsys,
    )
    assert c_rb == 1
    assert keep_first.read_bytes() == b"ORIGINAL_S1_BYTES"
    assert not (rb_dir / "s2.wav").exists()


def test_r2_streaming_hardlink_nyquist_ild_and_silence(workdir):
    import os
    from audio_engine.streaming import analyze_frames_streaming, inspect_audio_streaming

    # 1. Hardlink collision via direct Python API must NOT truncate original audio (P0-R2-01)
    src = workdir / "hl_src.wav"
    t = np.arange(SR, dtype=np.float64) / SR
    sig = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    save_audio(AudioBuffer(samples=np.stack([sig, sig], axis=1), sample_rate=SR), src, subtype="FLOAT")
    orig_size = src.stat().st_size
    hl_out = workdir / "hl_alias.jsonl"
    os.link(src, hl_out)
    blocked = False
    try:
        analyze_frames_streaming(src, out_path=hl_out)
    except Exception:
        blocked = True
    assert blocked
    assert src.stat().st_size == orig_size and orig_size > 0

    # 2. 32 kHz & 16 kHz alternating-polarity 3ch Nyquist must NOT double-count (P1-R2-03)
    for test_sr in (32000, 16000):
        alt3 = np.tile(np.array([[0.5, 0.5, 0.5], [-0.5, -0.5, -0.5]], dtype=np.float32), (test_sr // 2, 1))
        w3 = workdir / f"nyq3_{test_sr}.wav"
        save_audio(AudioBuffer(samples=alt3, sample_rate=test_sr), w3, subtype="FLOAT")
        jl3 = workdir / f"nyq3_{test_sr}.jsonl"
        analyze_frames_streaming(w3, out_path=jl3, window_ms=100.0, hop_ms=50.0)
        row3 = json.loads(jl3.read_text(encoding="utf-8").splitlines()[0])
        total_pwr = sum(10.0 ** (v / 10.0) for v in row3["bands_db"].values() if v > -119.0)
        total_db = 10.0 * math.log10(max(total_pwr, 1e-24))
        assert abs(total_db - (-6.02)) < 0.35, f"sr={test_sr}: got {total_db}"

    # 3. Even-count active windows (+20 dB and -20 dB) must yield median 0.0 dB (P1-R2-04)
    w_len = int(SR * 0.25)
    t_w = np.arange(w_len, dtype=np.float64) / SR
    tone = np.sin(2.0 * np.pi * 1000.0 * t_w)
    ev_l = np.concatenate([0.5 * tone, 0.05 * tone]).astype(np.float32)
    ev_r = np.concatenate([0.05 * tone, 0.5 * tone]).astype(np.float32)
    ev_wav = workdir / "even_ild.wav"
    save_audio(AudioBuffer(samples=np.stack([ev_l, ev_r], axis=1), sample_rate=SR), ev_wav, subtype="FLOAT")
    ev_res = inspect_audio_streaming(ev_wav, window_ms=250.0, silence_db=-54.0)
    assert ev_res["stereo"]["active_windows"] == 2
    assert abs(ev_res["stereo"]["windowed_ild_median_db"]) < 0.2

    # 4. Trailing silence must never jump discontinuously across 1000 / 5999 / 6000 zero frames (P1-R2-05)
    act_block = np.stack([0.25 * tone, 0.25 * tone], axis=1).astype(np.float32)
    for z_tail in (1000, 5999, 6000):
        arr = np.vstack([act_block, np.zeros((z_tail, 2), dtype=np.float32)])
        zw = workdir / f"trail_z_{z_tail}.wav"
        save_audio(AudioBuffer(samples=arr, sample_rate=SR), zw, subtype="FLOAT")
        zr = inspect_audio_streaming(zw, window_ms=250.0, silence_db=-54.0)
        assert abs(zr["active_duration_s"] - 0.25) < 0.002, f"z_tail={z_tail}: got {zr['active_duration_s']}"


def test_r2_streaming_ffmpeg_nonnative_and_lossy_truncation(workdir, capsys, monkeypatch):
    import shutil
    from audio_engine.io import load_audio_range, probe_audio_header
    from audio_engine.streaming import inspect_audio_streaming
    import audio_engine as eng_mod
    import audio_engine.streaming as stream_mod

    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("ffmpeg/ffprobe unavailable in this environment")

    t = np.arange(SR * 2, dtype=np.float64) / SR
    sig = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    src = workdir / "ff_src_2s.wav"
    save_audio(AudioBuffer(samples=np.stack([sig, sig], axis=1), sample_rate=SR), src, subtype="FLOAT")

    # 1. Non-native M4A/Opus/ADTS-AAC probe, stream inspect, bounded load_audio_range, and omit-end edit trim
    m4a_path = workdir / "non_native_2s.m4a"
    save_audio(AudioBuffer(samples=np.stack([sig, sig], axis=1), sample_rate=SR), m4a_path, bitrate="128k")
    hdr = probe_audio_header(m4a_path)
    assert hdr["sample_rate"] == SR and hdr["channels"] == 2
    assert 90000 <= hdr["frames"] <= 104000
    rng_buf, rng_meta = load_audio_range(m4a_path, start_frame=2000, end_frame=6000)
    assert rng_meta["bounded_io"] is True
    assert rng_buf.frames == 4000

    # Verify omit-end edit trim works cleanly on M4A, Opus, and raw ADTS AAC (and stream inspect handles ADTS AAC!)
    aac_path = workdir / "adts_2s.aac"
    opus_path = workdir / "op_2s.opus"
    save_audio(AudioBuffer(samples=np.stack([sig, sig], axis=1), sample_rate=SR), aac_path, bitrate="128k")
    save_audio(AudioBuffer(samples=np.stack([sig, sig], axis=1), sample_rate=SR), opus_path, bitrate="96k")
    aac_ins = inspect_audio_streaming(aac_path)
    assert aac_ins["frames"] > 80000
    for tag, fmt_p in (("m4a", m4a_path), ("aac", aac_path), ("opus", opus_path)):
        c_t, d_t = _run_cli(
            ["edit", "trim", "--input", str(fmt_p), "--start-s", "0.25", "--out", str(workdir / f"trim_{tag}.wav")],
            capsys,
        )
        assert c_t == 0, f"omit-end trim failed for {tag}: {d_t}"
        assert d_t["metrics"]["after"]["frames"] > 70000

    # 2. FFmpeg streaming decode 10% truncation (probed 96,000 vs decoded ~86,000) MUST be rejected (P1-R2-02)
    short_m4a = workdir / "short_1p75s.m4a"
    save_audio(AudioBuffer(samples=np.stack([sig[: int(SR * 1.75)], sig[: int(SR * 1.75)]], axis=1), sample_rate=SR), short_m4a, bitrate="128k")
    orig_probe = stream_mod.probe_audio_header
    monkeypatch.setattr(stream_mod, "probe_audio_header", lambda p: {**orig_probe(p), "frames": SR * 2})
    trunc_blocked = False
    try:
        inspect_audio_streaming(short_m4a)
    except Exception:
        trunc_blocked = True
    assert trunc_blocked
    monkeypatch.setattr(stream_mod, "probe_audio_header", orig_probe)

    # 3. Lossy MP3 10%-loss truncation (21,600 vs 24,000) AND short-clip truncation (400 vs 4,000) MUST be rejected (P1-R2-06)
    orig_save = eng_mod.save_audio

    def _save_90pct(buf, path, **kwargs):
        short_buf = AudioBuffer(samples=buf.samples[: int(buf.frames * 0.90)].copy(), sample_rate=buf.sample_rate)
        return orig_save(short_buf, path, **kwargs)

    rf_mp3_24k = workdir / "rf_mp3_24k.json"
    rf_mp3_24k.write_text(json.dumps({"ranges": [{"id": "m24", "start_frame": 0, "end_frame": 24000}]}), encoding="utf-8")
    monkeypatch.setattr(eng_mod, "save_audio", _save_90pct)
    c_90, _ = _run_cli(
        ["edit", "export-ranges", "--input", str(src), "--ranges", str(rf_mp3_24k), "--out-dir", str(workdir / "mp3_90"), "--ext", ".mp3"],
        capsys,
    )
    assert c_90 == 1

    def _save_10pct(buf, path, **kwargs):
        short_buf = AudioBuffer(samples=buf.samples[: max(1, buf.frames // 10)].copy(), sample_rate=buf.sample_rate)
        return orig_save(short_buf, path, **kwargs)

    rf_mp3_4k = workdir / "rf_mp3_4k.json"
    rf_mp3_4k.write_text(json.dumps({"ranges": [{"id": "m4", "start_frame": 0, "end_frame": 4000}]}), encoding="utf-8")
    monkeypatch.setattr(eng_mod, "save_audio", _save_10pct)
    c_10, _ = _run_cli(
        ["edit", "export-ranges", "--input", str(src), "--ranges", str(rf_mp3_4k), "--out-dir", str(workdir / "mp3_10"), "--ext", ".mp3"],
        capsys,
    )
    assert c_10 == 1


def test_dynamic_eq_and_channel_selectors(workdir, capsys):
    # Stereo signal: steady 300 Hz fundamental + loud 3200 Hz resonant burst in middle [0.5s, 1.0s), left 6 dB louder
    n = int(SR * 1.5)
    t = np.arange(n, dtype=np.float64) / SR
    base = 0.08 * np.sin(2.0 * np.pi * 300.0 * t)
    burst = np.zeros(n, dtype=np.float64)
    b0, b1 = int(0.5 * SR), int(1.0 * SR)
    burst[b0:b1] = 0.35 * np.sin(2.0 * np.pi * 3200.0 * t[b0:b1])
    sig = base + burst
    arr = np.stack([sig, sig * 0.5], axis=1).astype(np.float32)  # ILD = +6.02 dB
    src = workdir / "dyn_src.wav"
    save_audio(AudioBuffer(arr, SR), src, subtype="FLOAT")

    out_deq = workdir / "dyn_cut.wav"
    code, data = _run_cli(
        [
            "tone", "dynamic-eq",
            "--input", str(src),
            "--frequency-hz", "3200",
            "--q", "3.0",
            "--threshold-db", "-24",
            "--ratio", "6.0",
            "--range-db", "-8.0",
            "--attack-ms", "2.0",
            "--release-ms", "30.0",
            "--out", str(out_deq),
        ],
        capsys,
    )
    assert code == 0
    assert data["operation"]["triggered"] is True
    assert data["operation"]["max_applied_gain_change_db"] > 4.0
    # Stereo-linked ILD preserved closely
    assert abs(data["metrics"]["after"]["stereo"]["ild_db"] - data["metrics"]["before"]["stereo"]["ild_db"]) < 0.15

    res_buf = load_audio(out_deq)
    # Quiet region [0.1s, 0.4s) should be virtually untouched
    q0, q1 = int(0.1 * SR), int(0.4 * SR)
    quiet_diff = float(np.max(np.abs(res_buf.samples[q0:q1] - arr[q0:q1])))
    assert quiet_diff < 1e-4
    # Burst region RMS must drop significantly while fundamental remains
    m0, m1 = int(0.6 * SR), int(0.9 * SR)
    before_burst_rms = float(np.sqrt(np.mean(arr[m0:m1, 0].astype(np.float64) ** 2)))
    after_burst_rms = float(np.sqrt(np.mean(res_buf.samples[m0:m1, 0].astype(np.float64) ** 2)))
    assert after_burst_rms < before_burst_rms * 0.65

    # Channel selector --channels right on tone lowpass must leave Left bit-exact untouched
    out_r = workdir / "lp_right.wav"
    c_r, d_r = _run_cli(
        ["tone", "lowpass", "--input", str(src), "--cutoff-hz", "2000", "--channels", "right", "--out", str(out_r)],
        capsys,
    )
    assert c_r == 0
    assert d_r["operation"]["channels"] == "right"
    r_buf = load_audio(out_r)
    assert np.array_equal(r_buf.samples[:, 0], arr[:, 0])
    assert not np.array_equal(r_buf.samples[:, 1], arr[:, 1])

    # Mid/Side channel selector works cleanly on stereo EQ
    out_side = workdir / "eq_side.wav"
    c_s, d_s = _run_cli(
        ["tone", "eq", "--input", str(src), "--frequency-hz", "1000", "--gain-db", "-3.0", "--channels", "side", "--out", str(out_side)],
        capsys,
    )
    assert c_s == 0
    assert d_s["operation"]["channels"] == "side"


def test_events_clicks_and_restore_declick_local_invariance(workdir, capsys):
    # Clean 1.0s stereo 440 Hz sine with two isolated synthetic spikes
    n = SR
    t = np.arange(n, dtype=np.float64) / SR
    clean = np.stack([0.15 * np.sin(2.0 * np.pi * 440.0 * t), 0.12 * np.sin(2.0 * np.pi * 440.0 * t)], axis=1)
    dirty = clean.copy()
    dirty[12000 : 12003, 0] += np.array([0.55, -0.45, 0.30])
    dirty[12000 : 12003, 1] += np.array([0.40, -0.35, 0.25])
    dirty[30000 : 30004, 0] += np.array([0.60, -0.55, 0.40, -0.25])
    src = workdir / "clicks_in.wav"
    save_audio(AudioBuffer(dirty.astype(np.float32), SR), src, subtype="FLOAT")

    ev_json = workdir / "clicks.json"
    c_ev, d_ev = _run_cli(
        ["events", "clicks", "--input", str(src), "--threshold-sigma", "6.0", "--out", str(ev_json)],
        capsys,
    )
    assert c_ev == 0
    assert d_ev["event_count"] == 2
    assert abs(d_ev["events"][0]["start_frame"] - 12000) <= 5
    assert abs(d_ev["events"][1]["start_frame"] - 30000) <= 5

    # Repair using explicit detected regions + --diff-out, verifying local invariance == 0
    repaired_p = workdir / "clicks_fixed.wav"
    diff_p = workdir / "clicks_diff.wav"
    c_rep, d_rep = _run_cli(
        [
            "restore", "declick",
            "--input", str(src),
            "--regions", str(ev_json),
            "--pad-ms", "0.5",
            "--diff-out", str(diff_p),
            "--out", str(repaired_p),
        ],
        capsys,
    )
    assert c_rep == 0
    assert d_rep["operation"]["repaired_count"] == 2
    assert d_rep["checks"]["changed_samples_outside_edit_region"] == 0
    assert diff_p.exists()

    fixed_buf = load_audio(repaired_p)
    err_before = float(np.max(np.abs(dirty - clean)))
    err_after = float(np.max(np.abs(fixed_buf.samples.astype(np.float64) - clean)))
    assert err_after < err_before * 0.15


def test_loudness_dynamics_short_term_qa_and_verify(workdir, capsys):
    # 4.0s stereo: -19 LUFS base (stays above BS.1770-4 -10 LU relative gate) with a loud 0.5s spike (~ -6.9 LUFS) at t=[2.0s, 2.5s)
    n = SR * 4
    t = np.arange(n, dtype=np.float64) / SR
    sig = 0.12 * np.sin(2.0 * np.pi * 1000.0 * t)
    sig[int(2.0 * SR) : int(2.5 * SR)] = 0.50 * np.sin(2.0 * np.pi * 1000.0 * t[int(2.0 * SR) : int(2.5 * SR)])
    arr = np.stack([sig, sig * 0.8], axis=1).astype(np.float32)
    src = workdir / "lufs_spike.wav"
    save_audio(AudioBuffer(arr, SR), src, subtype="FLOAT")

    c_ins, d_ins = _run_cli(["inspect", "--input", str(src)], capsys)
    assert c_ins == 0
    ldyn = d_ins["metrics"]["loudness_dynamics"]
    assert ldyn["max_momentary_lufs"] is not None
    assert ldyn["max_short_term_lufs"] is not None
    assert ldyn["loudness_range_lu"] is not None
    assert 1.8 <= ldyn["max_momentary_at_s"] <= 2.4
    assert ldyn["max_momentary_lufs"] > d_ins["metrics"]["integrated_lufs"] + 4.0
    # Per-channel spectral bands reported for stereo
    assert len(d_ins["metrics"]["spectral_bands_per_channel_dbfs"]) == 2

    # QA gate must catch momentary spike and sample peak violation with exit code 2
    c_fail, d_fail = _run_cli(
        [
            "verify",
            "--input", str(src),
            "--max-momentary-lufs", "-12.0",
            "--max-sample-peak", "-10.0",
        ],
        capsys,
    )
    assert c_fail == 2
    rules = {v["rule"] for v in d_fail["violations"]}
    assert "max_momentary_lufs" in rules
    assert "max_sample_peak_dbfs" in rules

    # Passing generous thresholds succeeds with exit code 0
    c_ok, _ = _run_cli(
        [
            "verify",
            "--input", str(src),
            "--max-momentary-lufs", "-3.0",
            "--max-short-term-lufs", "-5.0",
            "--max-sample-peak", "-3.0",
            "--max-lra", "30.0",
        ],
        capsys,
    )
    assert c_ok == 0


def test_deess_timing_strict_effect_validation_and_telemetry(workdir, capsys):
    # Signal with sharp 6.5 kHz burst to verify attack_ms / release_ms passthrough
    n = SR
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    sig[int(0.2 * SR) : int(0.6 * SR)] = 0.25 * np.sin(2.0 * np.pi * 6500.0 * t[int(0.2 * SR) : int(0.6 * SR)])
    src = workdir / "sib.wav"
    save_audio(AudioBuffer(np.stack([sig, sig], axis=1).astype(np.float32), SR), src, subtype="FLOAT")

    out_fast = workdir / "de_fast.wav"
    out_slow = workdir / "de_slow.wav"
    c1, d1 = _run_cli(
        ["restore", "deess", "--input", str(src), "--threshold-db", "-30", "--attack-ms", "1.0", "--release-ms", "10.0", "--out", str(out_fast)],
        capsys,
    )
    c2, d2 = _run_cli(
        ["restore", "deess", "--input", str(src), "--threshold-db", "-30", "--attack-ms", "150.0", "--release-ms", "300.0", "--out", str(out_slow)],
        capsys,
    )
    assert c1 == 0 and c2 == 0
    assert d1["operation"]["attack_ms"] == 1.0 and d1["operation"]["triggered"] is True
    assert d2["operation"]["attack_ms"] == 150.0
    assert not np.array_equal(load_audio(out_fast).samples, load_audio(out_slow).samples)

    # Timeline must reject unknown effect keys instead of silently ignoring them
    bad_rec = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2},
        "sources": {"s": {"path": str(src)}},
        "tracks": [{"id": "t", "clips": [{"source": "s", "at_s": 0.0}], "effects": [{"type": "deess", "bogus_param": 123}]}],
    }
    bad_p = workdir / "bad_eff_key.json"
    bad_p.write_text(json.dumps(bad_rec), encoding="utf-8")
    c_bad, d_bad = _run_cli(["timeline", "validate", "--recipe", str(bad_p)], capsys)
    assert c_bad == 1
    assert "Unknown keys" in d_bad["error"]

    # Valid timeline records per-track and per-clip effect telemetry
    good_rec = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2},
        "sources": {"s": {"path": str(src)}},
        "tracks": [{
            "id": "t",
            "clips": [{"source": "s", "at_s": 0.0, "effects": [{"type": "deess", "threshold_db": -30.0, "attack_ms": 2.0, "release_ms": 30.0}]}],
            "effects": [{"type": "compress", "threshold_db": -25.0, "ratio": 2.0}],
        }],
    }
    good_p = workdir / "good_tel_recipe.json"
    good_p.write_text(json.dumps(good_rec), encoding="utf-8")
    out_tl = workdir / "good_tel.wav"
    c_tl, d_tl = _run_cli(["timeline", "render", "--recipe", str(good_p), "--out", str(out_tl)], capsys)
    assert c_tl == 0
    trk_sum = d_tl["operation"]["tracks_summary"][0]
    assert trk_sum["effects"][0]["triggered"] is True
    assert trk_sum["clips_rendered"][0]["effects"][0]["attack_ms"] == 2.0
    assert trk_sum["clips_rendered"][0]["effects"][0]["triggered"] is True


def test_smooth_local_gain_active_match_rms_stereo_denoise_and_sidechain_ducking(workdir, capsys):
    # 1. Smooth local gain preserves exact invariance outside [start_s, end_s) and softens boundary step
    src_g = workdir / "g_src.wav"
    save_audio(_sine(440.0, 1.0, amp=0.25, channels=2), src_g, subtype="FLOAT")
    out_step = workdir / "g_step.wav"
    out_ramp = workdir / "g_ramp.wav"
    # Choose start_s=0.3005 so 440 Hz sine is near peak amplitude (not a zero crossing) at the boundary
    c_st, _ = _run_cli(["edit", "gain", "--input", str(src_g), "--gain-db", "-12", "--start-s", "0.3005", "--end-s", "0.7", "--out", str(out_step)], capsys)
    c_rm, d_rm = _run_cli(["edit", "gain", "--input", str(src_g), "--gain-db", "-12", "--start-s", "0.3005", "--end-s", "0.7", "--fade-ms", "20", "--out", str(out_ramp)], capsys)
    assert c_st == 0 and c_rm == 0
    assert d_rm["checks"]["changed_samples_outside_edit_region"] == 0
    assert d_rm["operation"]["fade_frames"] > 0
    # At exact boundary frame f0, smooth ramp has far smaller sample jump than hard step
    f0 = int(round(0.3005 * SR))
    s_step = load_audio(out_step).samples
    s_ramp = load_audio(out_ramp).samples
    jump_step = abs(float(s_step[f0, 0] - s_step[f0 - 1, 0]))
    jump_ramp = abs(float(s_ramp[f0, 0] - s_ramp[f0 - 1, 0]))
    assert jump_ramp < jump_step * 0.25

    # 2. Active-region + channel='max' match-rms ignores long silence padding
    n = SR * 2
    t = np.arange(SR, dtype=np.float64) / SR
    active_arr = np.zeros((n, 2), dtype=np.float32)
    active_arr[:SR, 0] = (0.10 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)  # Left active ~ -23 dBFS
    active_arr[:SR, 1] = (0.02 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)  # Right quiet
    src_mr = workdir / "mr_src.wav"
    save_audio(AudioBuffer(active_arr, SR), src_mr, subtype="FLOAT")
    out_mr = workdir / "mr_out.wav"
    c_mr, d_mr = _run_cli(
        [
            "dynamics", "match-rms",
            "--input", str(src_mr),
            "--target-rms-dbfs", "-18.0",
            "--active-threshold-db", "-45.0",
            "--channel", "max",
            "--out", str(out_mr),
        ],
        capsys,
    )
    assert c_mr == 0
    assert abs(d_mr["operation"]["after_rms_dbfs"] - (-18.0)) < 0.2
    assert 0.45 <= d_mr["operation"]["active_ratio"] <= 0.55

    # 3. Stereo-linked denoise preserves ILD closely on asymmetric stereo signal + quiet noise
    rng = np.random.default_rng(77)
    t1 = np.arange(SR, dtype=np.float64) / SR
    tone = 0.20 * np.sin(2.0 * np.pi * 600.0 * t1)
    dn_arr = np.stack([tone + 0.005 * rng.standard_normal(SR), 0.25 * tone + 0.005 * rng.standard_normal(SR)], axis=1).astype(np.float32)
    src_dn = workdir / "dn_src.wav"
    save_audio(AudioBuffer(dn_arr, SR), src_dn, subtype="FLOAT")
    out_dn = workdir / "dn_linked.wav"
    c_dn, d_dn = _run_cli(
        ["restore", "denoise", "--input", str(src_dn), "--prop-decrease", "0.6", "--stereo-linked", "--out", str(out_dn)],
        capsys,
    )
    assert c_dn == 0
    assert d_dn["operation"]["stereo_linked"] is True
    assert abs(d_dn["metrics"]["after"]["stereo"]["ild_db"] - d_dn["metrics"]["before"]["stereo"]["ild_db"]) < 0.5

    # 4. Multitrack sidechain ducking attenuates bed track strictly while key track is active
    bed_p = workdir / "bed.wav"
    key_p = workdir / "key.wav"
    save_audio(_sine(220.0, 2.0, amp=0.15, channels=2), bed_p, subtype="FLOAT")
    key_arr = np.zeros((SR * 2, 2), dtype=np.float32)
    key_t = np.arange(int(0.6 * SR), dtype=np.float64) / SR
    key_sig = (0.20 * np.sin(2.0 * np.pi * 880.0 * key_t)).astype(np.float32)
    key_arr[int(0.6 * SR) : int(1.2 * SR), 0] = key_sig
    key_arr[int(0.6 * SR) : int(1.2 * SR), 1] = key_sig
    save_audio(AudioBuffer(key_arr, SR), key_p, subtype="FLOAT")

    duck_rec = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2},
        "sources": {"bed": {"path": str(bed_p)}, "key": {"path": str(key_p)}},
        "tracks": [
            {
                "id": "bed",
                "clips": [{"source": "bed", "at_s": 0.0}],
                "ducking": {
                    "source_track": "key",
                    "threshold_db": -36.0,
                    "reduction_db": 6.0,
                    "ratio": 6.0,
                    "attack_ms": 20.0,
                    "release_ms": 80.0,
                },
            },
            {
                "id": "key",
                "clips": [{"source": "key", "at_s": 0.0}],
            },
        ],
    }
    duck_json = workdir / "duck.json"
    duck_json.write_text(json.dumps(duck_rec), encoding="utf-8")
    duck_out = workdir / "duck_out.wav"
    c_dk, d_dk = _run_cli(["timeline", "render", "--recipe", str(duck_json), "--out", str(duck_out)], capsys)
    assert c_dk == 0
    bed_sum = next(t for t in d_dk["operation"]["tracks_summary"] if t["id"] == "bed")
    assert bed_sum["ducking"]["triggered"] is True
    assert bed_sum["ducking"]["max_duck_reduction_db"] > 4.0

    dk_buf = load_audio(duck_out)
    # Measure strictly the 220 Hz bed component via exact FFT bin (220 Hz * 0.3 s = 66 cycles, orthogonal to 880 Hz key)
    pre_seg = dk_buf.samples[int(0.1 * SR) : int(0.4 * SR), 0].astype(np.float64)
    mid_seg = dk_buf.samples[int(0.8 * SR) : int(1.1 * SR), 0].astype(np.float64)
    pre_220 = float(np.abs(np.fft.rfft(pre_seg))[66])
    mid_220 = float(np.abs(np.fft.rfft(mid_seg))[66])
    assert 20.0 * math.log10(mid_220 / pre_220) < -4.0

    # Self-ducking must be rejected by timeline validate
    bad_duck = dict(duck_rec)
    bad_duck["tracks"] = [{"id": "bed", "clips": [{"source": "bed", "at_s": 0.0}], "ducking": {"source_track": "bed"}}]
    bad_duck_json = workdir / "bad_duck.json"
    bad_duck_json.write_text(json.dumps(bad_duck), encoding="utf-8")
    c_bd, d_bd = _run_cli(["timeline", "validate", "--recipe", str(bad_duck_json)], capsys)
    assert c_bd == 1
    assert "itself" in d_bd["error"]


def test_r2_diff_out_atomic_transaction_and_lossless_readback(workdir, capsys):
    # Signal with isolated click at 0.2s
    n = SR // 2
    t = np.arange(n, dtype=np.float64) / SR
    sig = 0.20 * np.sin(2.0 * np.pi * 440.0 * t)
    sig[int(0.2 * SR)] += 0.65
    src = workdir / "clk_tx.wav"
    save_audio(AudioBuffer(np.stack([sig, sig], axis=1).astype(np.float32), SR), src, subtype="FLOAT")

    # 1. QA failure must roll back newly created --diff-out
    out_qa = workdir / "qa_out.wav"
    diff_qa = workdir / "qa_diff.wav"
    c_qa, d_qa = _run_cli(
        ["restore", "declick", "--input", str(src), "--out", str(out_qa), "--diff-out", str(diff_qa), "--max-true-peak", "-60"],
        capsys,
    )
    assert c_qa == 2
    assert not out_qa.exists() and not diff_qa.exists()

    # 2. QA failure with --overwrite must restore pre-existing --diff-out bytes
    diff_pre = workdir / "pre_diff.wav"
    diff_pre.write_bytes(b"ORIGINAL_DIFF_BYTES")
    c_ov, _ = _run_cli(
        ["restore", "declick", "--input", str(src), "--out", str(out_qa), "--diff-out", str(diff_pre), "--max-true-peak", "-60", "--overwrite"],
        capsys,
    )
    assert c_ov == 2
    assert diff_pre.read_bytes() == b"ORIGINAL_DIFF_BYTES"

    # 3. Collision between --diff-out and --json-out must be rejected
    c_col, _ = _run_cli(
        ["restore", "declick", "--input", str(src), "--out", str(out_qa), "--diff-out", str(diff_pre), "--json-out", str(diff_pre), "--overwrite"],
        capsys,
    )
    assert c_col == 1
    assert diff_pre.read_bytes() == b"ORIGINAL_DIFF_BYTES"

    # 4. Non-.wav --diff-out must be rejected
    c_ext, _ = _run_cli(
        ["restore", "declick", "--input", str(src), "--out", str(out_qa), "--diff-out", str(workdir / "bad.mp3")],
        capsys,
    )
    assert c_ext == 1

    # 5. Main output PCM_16 + TPDF dither must still write lossless undithered FLOAT diff WAV with exact 0 outside repaired spans
    out_p16 = workdir / "p16_out.wav"
    diff_ok = workdir / "p16_diff.wav"
    c_ok, d_ok = _run_cli(
        [
            "restore", "declick", "--input", str(src), "--out", str(out_p16),
            "--subtype", "PCM_16", "--dither", "tpdf", "--diff-out", str(diff_ok),
        ],
        capsys,
    )
    assert c_ok == 0
    assert d_ok["checks"]["diff_readback_ok"] is True
    assert "diff_pcm_sha256" in d_ok["hashes"]
    diff_reloaded = load_audio(diff_ok)
    outside = np.ones(diff_reloaded.frames, dtype=bool)
    for f0, f1 in d_ok["operation"]["edit_regions_frames"]:
        outside[f0:f1] = False
    assert np.all(diff_reloaded.samples[outside] == 0.0)


def test_r2_dynamic_eq_shelf_monotonic_detector_bounds_and_nan(workdir, capsys):
    from audio_engine import ValidationError, detect_clicks, dynamic_deesser, dynamic_eq, parametric_eq

    # 1. Dynamic lowshelf & highshelf with default Q must be strictly monotonic (no polarity inversion / overshoot)
    for ftype in ("lowshelf", "highshelf"):
        for rng_db in (-6.0, 6.0):
            for freq_test in (200.0, 1000.0, 1375.0, 4000.0):
                b = _sine(freq_test, 0.4, amp=0.20, channels=2)
                out_b, meta = dynamic_eq(b, frequency_hz=1000.0, filter_type=ftype, threshold_db=-60.0, ratio=10.0, range_db=rng_db, attack_ms=1.0, release_ms=20.0)
                # Steady-state second half gain must never invert sign or overshoot |range_db|
                in_rms = float(np.sqrt(np.mean(b.samples[SR // 5 :] ** 2)))
                out_rms = float(np.sqrt(np.mean(out_b.samples[SR // 5 :] ** 2)))
                delta_db = 20.0 * math.log10(out_rms / in_rms)
                if rng_db < 0:
                    assert rng_db - 0.15 <= delta_db <= 0.15, f"{ftype} cut at {freq_test} Hz inverted/overshot: {delta_db}"
                else:
                    assert -0.15 <= delta_db <= rng_db + 0.15, f"{ftype} boost at {freq_test} Hz inverted/overshot: {delta_db}"
                assert meta["q"] <= 0.7072

    # 2. Resonant Q > 0.7071 on dynamic shelf must be rejected
    b_ref = _sine(1000.0, 0.2, amp=0.2, channels=2)
    for bad_q in (2.0, 10.0, 30.0):
        with pytest.raises(ValidationError):
            dynamic_eq(b_ref, frequency_hz=1000.0, q=bad_q, filter_type="lowshelf", range_db=-6.0)

    # 3. Extreme low/near-Nyquist frequencies without explicit detector band raise clean ValidationError (not raw ValueError)
    for bad_f in (5.0, 10.0, 23000.0, 23500.0):
        with pytest.raises(ValidationError):
            dynamic_eq(b_ref, frequency_hz=bad_f, q=30.0, filter_type="peaking", range_db=-6.0)

    # 4. NaN/Inf numeric arguments must raise ValidationError across filters & detectors
    with pytest.raises(ValidationError):
        dynamic_eq(b_ref, frequency_hz=1000.0, attack_ms=float("nan"))
    with pytest.raises(ValidationError):
        dynamic_deesser(b_ref, release_ms=float("nan"))
    with pytest.raises(ValidationError):
        detect_clicks(b_ref, threshold_sigma=float("nan"))

    # 5. Side-channel EQ attenuates Side component while leaving Mid component intact
    t = np.arange(SR // 2, dtype=np.float64) / SR
    mid_s = 0.20 * np.sin(2.0 * np.pi * 1000.0 * t)
    side_s = 0.20 * np.sin(2.0 * np.pi * 1000.0 * t)
    # Construct L=(M+S)/sqrt(2), R=(M-S)/sqrt(2) -> L=0.2*sqrt(2)*sin, R=0
    st = AudioBuffer(np.stack([(mid_s + side_s) / math.sqrt(2.0), (mid_s - side_s) / math.sqrt(2.0)], axis=1).astype(np.float32), SR)
    st_eq, _ = parametric_eq(st, frequency_hz=1000.0, gain_db=-12.0, q=1.0, channels="side")
    m_after = (st_eq.samples[:, 0] + st_eq.samples[:, 1]) / math.sqrt(2.0)
    s_after = (st_eq.samples[:, 0] - st_eq.samples[:, 1]) / math.sqrt(2.0)
    assert abs(20.0 * math.log10(float(np.sqrt(np.mean(m_after[SR // 10 :] ** 2))) / float(np.sqrt(np.mean(mid_s[SR // 10 :] ** 2))))) < 0.1
    assert 20.0 * math.log10(float(np.sqrt(np.mean(s_after[SR // 10 :] ** 2))) / float(np.sqrt(np.mean(side_s[SR // 10 :] ** 2)))) < -10.0


def test_r2_loudness_tail_window_multichannel_lowsr_and_streaming_contract(workdir, capsys):
    from audio_engine import compute_loudness_timeline, evaluate_qa_gate

    # 1. Trailing 99 ms loud burst in a 3.099 s file MUST be caught by max_momentary & max_short_term QA
    n = int(round(3.099 * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = 0.001 * np.sin(2.0 * np.pi * 1000.0 * t)
    sig[int(3.0 * SR) :] = 0.8 * np.sin(2.0 * np.pi * 1000.0 * t[int(3.0 * SR) :])
    tail_p = workdir / "tail_burst.wav"
    save_audio(AudioBuffer(sig[:, np.newaxis].astype(np.float32), SR), tail_p, subtype="FLOAT")

    c_v, d_v = _run_cli(
        ["verify", "--input", str(tail_p), "--max-momentary-lufs", "-20.0", "--max-short-term-lufs", "-30.0"],
        capsys,
    )
    assert c_v == 2
    v_rules = {v["rule"] for v in d_v["violations"]}
    assert "max_momentary_lufs" in v_rules and "max_short_term_lufs" in v_rules

    # 2. LRA failure test on 6 s clip with 12 dB level jump between halves
    t6 = np.arange(SR * 6, dtype=np.float64) / SR
    s6 = np.where(t6 < 3.0, 0.05, 0.25) * np.sin(2.0 * np.pi * 1000.0 * t6)
    lra_p = workdir / "lra_swing.wav"
    save_audio(AudioBuffer(np.stack([s6, s6], axis=1).astype(np.float32), SR), lra_p, subtype="FLOAT")
    c_lra, d_lra = _run_cli(["verify", "--input", str(lra_p), "--max-lra", "2.0"], capsys)
    assert c_lra == 2
    assert any(v["rule"] == "max_lra_lu" for v in d_lra["violations"])
    assert d_lra["metrics"]["loudness_dynamics"]["loudness_range_lu"] > 5.0

    # 3. >2 channels and <8 kHz sample rate return explicit unavailable notes (never Infinity or wrong weights)
    arr4 = np.zeros((SR * 4, 4), dtype=np.float32)
    arr4[:, 3] = (0.1 * np.sin(2.0 * np.pi * 1000.0 * np.arange(SR * 4) / SR)).astype(np.float32)
    r4 = compute_loudness_timeline(arr4, SR)
    assert r4["max_momentary_lufs"] is None and "mono_or_stereo" in (r4["note"] or "")

    arr2k = (0.2 * np.sin(2.0 * np.pi * 400.0 * np.arange(8000) / 2000.0)).astype(np.float32)[:, np.newaxis]
    r2k = compute_loudness_timeline(arr2k, 2000)
    assert r2k["max_momentary_lufs"] is None and "sample_rate" in (r2k["note"] or "")

    # 4. Pure silence QA contract consistency between streaming and full inspect
    sil_p = workdir / "pure_sil.wav"
    save_audio(AudioBuffer(np.zeros((SR, 2), dtype=np.float32), SR), sil_p, subtype="FLOAT")
    c_full, d_full = _run_cli(["inspect", "--input", str(sil_p)], capsys)
    c_str, d_str = _run_cli(["inspect", "--input", str(sil_p), "--stream"], capsys)
    assert c_full == 0 and c_str == 0
    assert d_full["metrics"]["sample_peak_dbfs"] is None and d_str["metrics"]["sample_peak_dbfs"] is None
    ok_f, _, _ = evaluate_qa_gate(d_full["metrics"], {"max_sample_peak_dbfs": -1.0})
    ok_s, _, _ = evaluate_qa_gate(d_str["metrics"], {"max_sample_peak_dbfs": -1.0})
    assert ok_f is False and ok_s is False


def test_r2_declick_full_span_protection_tail_impulse_strict_regions_and_crest(workdir):
    from audio_engine import ValidationError, detect_clicks, parse_click_regions, repair_clicks

    # 1. Short 240-frame stereo with Left start/end clicks and clean Right sine MUST NOT zero out Right or full clip
    t240 = np.arange(240, dtype=np.float64) / SR
    clean_r = (0.20 * np.sin(2.0 * np.pi * 500.0 * t240)).astype(np.float32)
    left_bad = np.zeros(240, dtype=np.float32)
    left_bad[0] = 0.8
    left_bad[-1] = 0.8
    b_short = AudioBuffer(np.stack([left_bad, clean_r], axis=1), SR)
    repaired, meta = repair_clicks(b_short)
    assert np.array_equal(repaired.samples[:, 1], clean_r)  # Untouched clean channel!
    assert float(np.max(np.abs(repaired.samples[:, 1]))) > 0.15

    # 2. Explicit region covering entire audio must be rejected
    with pytest.raises(ValidationError):
        repair_clicks(b_short, regions=[(0, 240)], pad_ms=0.0)

    # 3. Strict region parsing rejects float frames & booleans
    with pytest.raises(ValidationError):
        parse_click_regions([{"start_frame": -0.9, "end_frame": 3.8}], SR, total_frames=240)
    with pytest.raises(ValidationError):
        parse_click_regions([{"start_frame": False, "end_frame": True}], SR, total_frames=240)

    # 4. Last-sample single impulse detected across all hop remainders
    for n_len in (301, 302, 303, 48001, 48002, 48003):
        arr = np.zeros((n_len, 1), dtype=np.float32)
        arr[-1, 0] = 0.7
        evs = detect_clicks(AudioBuffer(arr, SR))
        assert len(evs) == 1, f"missed tail impulse at length {n_len}"

    # 5. Single-sample spike at exact sine crest preserves crest curvature instead of flattening
    t_c = np.arange(2000, dtype=np.float64) / SR
    crest_orig = 0.30 * np.cos(2.0 * np.pi * 400.0 * (t_c - 1000.0 / SR))  # peak 0.30 at idx 1000
    crest_bad = crest_orig.copy()
    crest_bad[1000] = -0.50
    b_crest = AudioBuffer(crest_bad[:, np.newaxis].astype(np.float32), SR)
    b_fix, _ = repair_clicks(b_crest, regions=[(999, 1002)], pad_ms=0.0)
    assert abs(float(b_fix.samples[1000, 0]) - 0.30) < 0.02


def test_r2_timeline_semantic_validation_match_rms_mask_ducking_and_doc_recipe(workdir, capsys):
    from audio_engine import ValidationError, apply_gain, apply_sidechain_duck, match_rms, validate_recipe

    src_m = workdir / "mono.wav"
    src_s = workdir / "stereo.wav"
    save_audio(_sine(440.0, 0.5, amp=0.2, channels=1), src_m, subtype="FLOAT")
    save_audio(_sine(440.0, 0.5, amp=0.2, channels=2), src_s, subtype="FLOAT")

    def _base(ch: int, effs=None, duck=None, qa=None):
        s_p = src_m if ch == 1 else src_s
        trk = {"id": "t1", "clips": [{"source": "s", "at_s": 0.0}]}
        if effs:
            trk["effects"] = effs
        if duck:
            trk["ducking"] = duck
        return {
            "schema_version": 1,
            "project": {"sample_rate": SR, "channels": ch},
            "sources": {"s": {"path": str(s_p)}},
            "tracks": [trk, {"id": "t2", "clips": [{"source": "s", "at_s": 0.0}]}],
            "qa": qa or {},
        }

    # 1. Timeline validate must catch semantic parameter errors before rendering
    bad_recipes = [
        _base(2, effs=[{"type": "dynamic_eq", "frequency_hz": 1000.0, "detect_low_hz": 500.0}]),
        _base(1, effs=[{"type": "match_rms", "target_rms_dbfs": -18.0, "channel": "left"}]),
        _base(2, effs=[{"type": "deess", "attack_ms": -1.0}]),
        _base(2, effs=[{"type": "denoise", "stereo_linked": "false"}]),
        _base(2, duck={"source_track": "t2", "ratio": None}),
        _base(2, duck={"source_track": "t2", "reduction_db": 37.0}),
        _base(2, qa={"max_lra_lu": -1.0}),
    ]
    for br in bad_recipes:
        with pytest.raises(ValidationError):
            validate_recipe(br)

    # 2. match_rms active mask stays fixed before/after gain even when quiet half crosses threshold
    t_h = np.arange(SR // 2, dtype=np.float64) / SR
    a_hi = 0.10 * np.sin(2.0 * np.pi * 440.0 * t_h)
    a_lo = 0.025 * np.sin(2.0 * np.pi * 440.0 * t_h)
    b_two = AudioBuffer(np.concatenate([a_hi, a_lo])[:, np.newaxis].astype(np.float32), SR)
    _, mr_meta = match_rms(b_two, target_rms_dbfs=-15.0, active_threshold_db=-30.0)
    assert abs(mr_meta["after_rms_dbfs"] - (-15.0)) < 0.05

    # 3. apply_sidechain_duck handles 1D arrays without NxN broadcast AND centered RMS window does not leak early
    tgt_1d = np.ones(1000, dtype=np.float64)
    sc_1d = np.zeros((1000, 1), dtype=np.float64)
    sc_1d[899, 0] = 1.0
    duck_1d, _ = apply_sidechain_duck(tgt_1d, sc_1d, SR, threshold_db=-36.0, reduction_db=6.0, ratio=10.0, attack_ms=1.0, release_ms=50.0)
    assert duck_1d.shape == (1000,)
    assert abs(float(duck_1d[400]) - 1.0) < 1e-6  # Centered 20ms window (half=480) at frame 400 covers [0, 880), excludes 899!

    # 4. Muted source_track ducking reports skipped telemetry + warning
    muted_rec = _base(2, duck={"source_track": "t2", "reduction_db": 4.0})
    muted_rec["tracks"][1]["mute"] = True
    mp = workdir / "muted_duck.json"
    mp.write_text(json.dumps(muted_rec), encoding="utf-8")
    c_md, d_md = _run_cli(["timeline", "render", "--recipe", str(mp), "--out", str(workdir / "md.wav")], capsys)
    assert c_md == 0
    t1_sum = d_md["operation"]["tracks_summary"][0]
    assert t1_sum["ducking"]["skipped"] is True and t1_sum["ducking"]["triggered"] is False
    assert any("muted or empty" in w for w in d_md["warnings"])

    # 5. 2-frame local gain with fade_ms > 0 is NOT a silent no-op
    b_tiny = AudioBuffer(np.full((10, 1), 0.5, dtype=np.float32), SR)
    b_g2, _ = apply_gain(b_tiny, -12.0, start_s=4.0 / SR, end_s=6.0 / SR, fade_ms=5.0)
    assert float(b_g2.samples[4, 0]) < 0.45 and float(b_g2.samples[5, 0]) < 0.45
    assert float(b_g2.samples[3, 0]) == 0.5 and float(b_g2.samples[6, 0]) == 0.5

    # 6. Recipe example from references/parameters-and-recipes.md validates cleanly
    doc_path = Path(__file__).resolve().parents[1] / "skills" / "audio-compose-cli" / "references" / "parameters-and-recipes.md"
    doc_text = doc_path.read_text(encoding="utf-8")
    m_json = re.search(r"```json\s*(\{.*?\})\s*```", doc_text, re.DOTALL)
    assert m_json is not None
    doc_rec = json.loads(m_json.group(1))
    src_doc = workdir / "doc_11s.wav"
    save_audio(AudioBuffer(np.zeros((SR * 11, 2), dtype=np.float32), SR), src_doc, subtype="FLOAT")
    doc_rec["sources"]["main_take"]["path"] = str(src_doc)
    doc_rec["sources"]["bed"]["path"] = str(src_doc)
    validate_recipe(doc_rec)


def test_r3_round2_adversarial_counterexamples(workdir, capsys):
    from audio_engine import (
        ValidationError,
        apply_pan,
        compress_stereo_linked,
        detect_clicks,
        detect_onsets,
        dynamic_eq,
        evaluate_qa_gate,
        normalize_lufs,
        parse_click_regions,
        repair_clicks,
        validate_recipe,
        write_audio_with_audit,
    )
    from audio_engine.model import file_transaction, validate_distinct_paths

    # P0-01: Short 240-frame sine with near-edge clicks must NEVER be zeroed out by single-sample hold
    for pair in ([3, 236], [12, 225], [8, 231]):
        x = (0.20 * np.sin(2.0 * np.pi * 500.0 * np.arange(240, dtype=np.float64) / SR)).astype(np.float32)
        x_bad = x.copy()
        x_bad[pair[0]] += 0.8
        x_bad[pair[1]] += 0.8
        out_b, _ = repair_clicks(AudioBuffer(x_bad[:, np.newaxis], SR))
        assert float(np.max(np.abs(out_b.samples))) > 0.15, f"audio collapsed for click pair {pair}"
    with pytest.raises(ValidationError):
        repair_clicks(AudioBuffer(np.zeros((240, 1), dtype=np.float32), SR), regions=[(1, 240)], pad_ms=0.0)

    # P0-02 A/B/C: Per-channel detection, per-channel padding/merging, and events JSON roundtrip preserve clean channel
    hann96 = (0.4 * np.hanning(96)).astype(np.float32)
    x_a = np.zeros((4800, 2), dtype=np.float32)
    x_a[1600, 0] = 0.8
    x_a[1760, 1] = 0.8
    x_a[1600:1696, 1] = hann96
    out_a, _ = repair_clicks(AudioBuffer(x_a, SR), pad_ms=0.0)
    assert np.array_equal(out_a.samples[1600:1696, 1], hann96)

    x_b = np.zeros((4800, 2), dtype=np.float32)
    x_b[1600, 0] = 0.8
    x_b[1920, 1] = 0.8
    x_b[1600:1696, 1] = hann96
    out_b2, _ = repair_clicks(AudioBuffer(x_b, SR), pad_ms=4.0)
    assert np.array_equal(out_b2.samples[1600:1696, 1], hann96)

    hann64 = (0.4 * np.hanning(64)).astype(np.float32)
    x_c = np.zeros((4800, 2), dtype=np.float32)
    x_c[1600, 0] = 0.8
    x_c[1568:1632, 1] = hann64
    buf_c = AudioBuffer(x_c, SR)
    evs_c = detect_clicks(buf_c)
    regs_c = parse_click_regions(evs_c, SR, total_frames=buf_c.frames, total_channels=buf_c.channels)
    out_c, _ = repair_clicks(buf_c, regions=regs_c)
    assert np.array_equal(out_c.samples[1568:1632, 1], hann64)

    # P1-01 & P2-03: Dynamic shelf at +24 dB partial activation must NEVER invert to attenuation; q=0.7072 rejected
    t1 = np.arange(SR, dtype=np.float64) / SR
    for ftype, freq_t in (("lowshelf", 1788.0), ("highshelf", 560.0)):
        s_in = (0.20 * np.sin(2.0 * np.pi * freq_t * t1)).astype(np.float32)
        b_in = AudioBuffer(np.stack([s_in, s_in], axis=1), SR)
        b_out, _ = dynamic_eq(b_in, frequency_hz=1000.0, filter_type=ftype, range_db=24.0, threshold_db=-44.0, ratio=10.0, attack_ms=1.0, release_ms=20.0)
        gain_db = 20.0 * math.log10(float(np.sqrt(np.mean(b_out.samples[SR // 2 :] ** 2))) / float(np.sqrt(np.mean(b_in.samples[SR // 2 :] ** 2))))
        assert gain_db >= -0.02, f"{ftype} boost inverted at {freq_t} Hz: {gain_db}"
    with pytest.raises(ValidationError):
        dynamic_eq(_sine(1000.0, 0.2, amp=0.2, channels=2), frequency_hz=1000.0, q=0.7072, filter_type="lowshelf")

    # P1-02: Timeline validate catches all remaining semantic/bool/int mismatches
    src_s = workdir / "r3_st.wav"
    save_audio(_sine(440.0, 0.5, amp=0.2, channels=2), src_s, subtype="FLOAT")

    def _rec(proj_extra=None, trk_extra=None, effs=None, qa=None):
        proj = {"sample_rate": SR, "channels": 2, **(proj_extra or {})}
        trk = {"id": "t1", "clips": [{"source": "s", "at_s": 0.0}], **(trk_extra or {})}
        if effs:
            trk["effects"] = effs
        return {
            "schema_version": 1,
            "project": proj,
            "sources": {"s": {"path": str(src_s)}},
            "tracks": [trk],
            "qa": qa or {},
        }

    for bad in (
        _rec(effs=[{"type": "dynamic_eq", "frequency_hz": 24000.0, "detect_low_hz": 100.0, "detect_high_hz": 1000.0}]),
        _rec(effs=[{"type": "lowpass", "cutoff_hz": 500.0, "channels": None}]),
        _rec(effs=[{"type": "denoise", "n_fft": 0}]),
        _rec(effs=[{"type": "gain", "gain_db": -3.0, "start_s": 0.06, "end_s": 0.01}]),
        _rec(effs=[{"type": "pan", "pan": 2.0}]),
        _rec(effs=[{"type": "width", "width": -1.0}]),
        _rec(proj_extra={"allow_resample": "false"}),
        _rec(trk_extra={"mute": "false"}),
        _rec(qa={"require_finite": None}),
        _rec(qa={"max_clipped_samples": 1.5}),
    ):
        with pytest.raises(ValidationError):
            validate_recipe(bad)

    # P1-03: Streaming vs full ILD parity on dual-silence & one-channel-zero + NaN ILD QA guard
    sil2 = workdir / "r3_sil2.wav"
    save_audio(AudioBuffer(np.zeros((SR, 2), dtype=np.float32), SR), sil2, subtype="FLOAT")
    _, df_s = _run_cli(["inspect", "--input", str(sil2)], capsys)
    _, ds_s = _run_cli(["inspect", "--input", str(sil2), "--stream"], capsys)
    assert df_s["metrics"]["stereo"]["ild_db"] is None and ds_s["metrics"]["stereo"]["ild_db"] is None
    assert evaluate_qa_gate(df_s["metrics"], {"max_ild_db": 1.0})[0] is False
    assert evaluate_qa_gate(ds_s["metrics"], {"max_ild_db": 1.0})[0] is False
    assert evaluate_qa_gate({"frames": 1, "stereo": {"ild_db": float("nan")}}, {"min_ild_db": -1.0, "max_ild_db": 1.0})[0] is False

    # P1-04: Public DSP/detectors reject NaN/Inf cleanly
    b_ok = _sine(440.0, 0.6, amp=0.2, channels=2)
    with pytest.raises(ValidationError):
        compress_stereo_linked(b_ok, threshold_db=float("nan"))
    with pytest.raises(ValidationError):
        normalize_lufs(b_ok, target_lufs=float("nan"))
    with pytest.raises(ValidationError):
        apply_pan(b_ok, float("nan"))
    with pytest.raises(ValidationError):
        detect_onsets(b_ok, hop_ms=float("nan"))

    # P1-05: file_transaction restores existing file on KeyboardInterrupt (BaseException)
    ki_p = workdir / "ki_target.wav"
    ki_p.write_bytes(b"KEEP_ME_ON_SIGINT")
    with pytest.raises(KeyboardInterrupt):
        with file_transaction([ki_p]):
            ki_p.write_bytes(b"CORRUPTED_PARTIAL")
            raise KeyboardInterrupt()
    assert ki_p.read_bytes() == b"KEEP_ME_ON_SIGINT"

    # P2-01 & P2-02: Unpaired diff_out rejected, ancestor path conflict rejected, zero-click diff WAV audited all-zero
    with pytest.raises(ValidationError):
        write_audio_with_audit(
            command="test",
            out_buf=b_ok,
            out_path=workdir / "u_out.wav",
            json_out=None,
            input_paths=[src_s],
            before_metrics=None,
            recipe={},
            diff_out=workdir / "u_diff.wav",
            diff_buf=None,
        )
    with pytest.raises(ValidationError):
        validate_distinct_paths([], [workdir / "anc.wav", workdir / "anc.wav" / "diff.wav"])

    clean_in = workdir / "clean_no_clicks.wav"
    save_audio(_sine(440.0, 0.5, amp=0.2, channels=2), clean_in, subtype="FLOAT")
    zc_out = workdir / "zc_out.wav"
    zc_diff = workdir / "zc_diff.wav"
    c_zc, d_zc = _run_cli(["restore", "declick", "--input", str(clean_in), "--out", str(zc_out), "--diff-out", str(zc_diff)], capsys)
    assert c_zc == 0
    assert d_zc["operation"]["repaired_count"] == 0
    assert d_zc["checks"]["diff_readback_ok"] is True
    assert d_zc["checks"]["changed_samples_outside_edit_region"] == 0
    assert np.all(load_audio(zc_diff).samples == 0.0)

    # Round-3 counterexamples:
    # 1. Cumulative declick coverage on 109-frame dual-click sine preserves waveform (auto-shrinks padding)
    x109 = (0.2 * np.sin(2.0 * np.pi * 4000.0 * np.arange(109, dtype=np.float64) / SR)).astype(np.float32)
    x109_bad = x109.copy()
    x109_bad[[27, 81]] += 0.8
    out109, meta109 = repair_clicks(AudioBuffer(x109_bad[:, np.newaxis], SR))
    assert float(np.max(np.abs(out109.samples))) > 0.15
    assert any("Reduced declick padding" in w for w in meta109["warnings"])

    # 2. 12-frame dynamic lowshelf boost (+24 dB) stays non-inverting AND reported shelf Q round-trips cleanly
    x12 = (0.2 * np.sin(2.0 * np.pi * 4000.0 * np.arange(12, dtype=np.float64) / SR)).astype(np.float32)
    b12 = AudioBuffer(np.stack([x12, x12], axis=1), SR)
    b12_out, m12 = dynamic_eq(b12, frequency_hz=1000.0, filter_type="lowshelf", range_db=24.0, threshold_db=-54.0, ratio=10.0, attack_ms=0.1, release_ms=20.0)
    assert float(np.sqrt(np.mean(b12_out.samples ** 2))) >= float(np.sqrt(np.mean(b12.samples ** 2))) * 0.98
    dynamic_eq(b12, frequency_hz=1000.0, q=m12["q"], filter_type="lowshelf", range_db=-6.0)
    # 4-sample asymmetric impulse lowshelf boost/cut stays strictly Parseval-monotonic
    b4 = AudioBuffer(np.array([[0.5], [-0.1], [-0.1], [-0.1]], dtype=np.float32), SR)
    rms4_in = float(np.sqrt(np.mean(b4.samples ** 2)))
    b4_cut, _ = dynamic_eq(b4, frequency_hz=1000.0, filter_type="lowshelf", range_db=-24.0, threshold_db=-50.0, ratio=10.0, attack_ms=0.1, release_ms=20.0)
    b4_bst, _ = dynamic_eq(b4, frequency_hz=1000.0, filter_type="lowshelf", range_db=24.0, threshold_db=-50.0, ratio=10.0, attack_ms=0.1, release_ms=20.0)
    assert float(np.sqrt(np.mean(b4_cut.samples ** 2))) <= rms4_in + 1e-6
    assert float(np.sqrt(np.mean(b4_bst.samples ** 2))) >= rms4_in - 1e-6

    # 3. Match EQ NaN/Inf/bool and timeline denoise/gain/match_eq edge validation
    fp_ok = extract_spectral_fingerprint(b_ok)
    with pytest.raises(ValidationError):
        apply_match_eq(b_ok, fp_ok, max_gain_db=float("nan"))
    with pytest.raises(ValidationError):
        apply_match_eq(b_ok, fp_ok, strength=True)
    with pytest.raises(ValidationError):
        apply_match_eq(b_ok, fp_ok, max_freq_hz=float("inf"))
    for bad3 in (
        _rec(effs=[{"type": "denoise", "noise_start_s": 0.0, "noise_end_s": 0.001}]),
        _rec(effs=[{"type": "gain", "gain_db": -3.0, "start_s": 0.1, "end_s": 0.100001}]),
        _rec(effs=[{"type": "match_eq", "reference_fingerprint": fp_ok, "fir_taps": 66}]),
        _rec(effs=[{"type": "match_eq", "reference_fingerprint": fp_ok, "max_gain_db": "NaN"}]),
    ):
        with pytest.raises(ValidationError):
            validate_recipe(bad3)

    # 4. Interrupt during rollback restore preserves backup directory instead of deleting the last copy
    rb_ki_dir = workdir / "rb_ki_preserve"
    rb_ki_dir.mkdir(parents=True, exist_ok=True)
    rb_ki_file = rb_ki_dir / "precious.wav"
    rb_ki_file.write_bytes(b"PRECIOUS_BACKUP")
    orig_copy2 = shutil.copy2
    calls = {"n": 0}

    def _interrupt_on_restore(src_p, dst_p, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:  # 1st call creates backup, 2nd call restores backup
            raise KeyboardInterrupt("mid-restore interrupt")
        return orig_copy2(src_p, dst_p, *args, **kwargs)

    import audio_engine.model as model_mod
    old_copy2 = model_mod.shutil.copy2
    model_mod.shutil.copy2 = _interrupt_on_restore
    try:
        with pytest.raises(KeyboardInterrupt):
            with file_transaction([rb_ki_file]):
                rb_ki_file.write_bytes(b"PARTIAL_CORRUPT")
                raise OSError("disk full")
    finally:
        model_mod.shutil.copy2 = old_copy2
    bak_dirs = list(rb_ki_dir.glob(".ac_bak_*"))
    assert len(bak_dirs) == 1 and (bak_dirs[0] / "precious.wav").read_bytes() == b"PRECIOUS_BACKUP"


def test_p1_seam_analysis_adaptive_crossfade_and_seamless_looping(workdir, capsys):
    from audio_engine import ValidationError, analyze_seam, concat_audio, loop_audio_seamless, validate_recipe

    # 1. Correlated sine overlap (r ~ +1.0): equal_power swells ~+3 dB, adaptive stays ~0 dB
    a_corr = _sine(400.0, 0.5, amp=0.25, channels=2)
    b_corr = _sine(400.0, 0.5, amp=0.25, channels=2)
    seam_c = analyze_seam(a_corr, b_corr, overlap_s=0.10)
    assert seam_c["overlap_correlation"] > 0.99
    assert seam_c["anti_phase_risk"] is False
    assert seam_c["simulated_midpoint_delta_db"]["equal_power"] > 2.4
    assert abs(seam_c["simulated_midpoint_delta_db"]["adaptive"]) < 0.25

    out_ep, _ = concat_audio([a_corr, b_corr], crossfade_s=0.10, curve="equal_power")
    out_ad, m_ad = concat_audio([a_corr, b_corr], crossfade_s=0.10, curve="adaptive")
    ov_f = int(round(0.10 * SR))
    mid_s = a_corr.frames - (2 * ov_f) // 3
    mid_e = a_corr.frames - ov_f // 3
    ref_rms = float(np.sqrt(np.mean(a_corr.samples[:ov_f] ** 2)))
    ep_mid_db = 20.0 * math.log10(float(np.sqrt(np.mean(out_ep.samples[mid_s:mid_e] ** 2))) / ref_rms)
    ad_mid_db = 20.0 * math.log10(float(np.sqrt(np.mean(out_ad.samples[mid_s:mid_e] ** 2))) / ref_rms)
    assert ep_mid_db > 2.4
    assert abs(ad_mid_db) < 0.25
    assert m_ad["seams"][0]["correlation"] > 0.99

    # 2. Uncorrelated noise overlap (r ~ 0.0): linear dips ~-3 dB, adaptive stays ~0 dB
    rng = np.random.default_rng(1234)
    n_a = AudioBuffer((0.15 * rng.standard_normal((SR, 2))).astype(np.float32), SR)
    n_b = AudioBuffer((0.15 * rng.standard_normal((SR, 2))).astype(np.float32), SR)
    seam_n = analyze_seam(n_a, n_b, overlap_s=0.25)
    assert abs(seam_n["overlap_correlation"]) < 0.10
    assert seam_n["simulated_midpoint_delta_db"]["linear"] < -2.0
    assert abs(seam_n["simulated_midpoint_delta_db"]["adaptive"]) < 0.50

    # 3. Anti-phase overlap (r ~ -1.0): bounded gains (no spike) + explicit anti_phase_warning
    b_inv = AudioBuffer(-a_corr.samples.copy(), SR)
    seam_inv = analyze_seam(a_corr, b_inv, overlap_s=0.10)
    assert seam_inv["overlap_correlation"] < -0.99
    assert seam_inv["anti_phase_risk"] is True
    out_inv, m_inv = concat_audio([a_corr, b_inv], crossfade_s=0.10, curve="adaptive")
    assert float(np.max(np.abs(out_inv.samples))) <= float(np.max(np.abs(a_corr.samples))) + 1e-5
    assert m_inv["seams"][0]["anti_phase_warning"] is True
    assert len(m_inv["warnings"]) == 1

    # 4. CLI analyze seam (pair + self-loop) and edit concat --curve adaptive
    p_a = workdir / "seam_a.wav"
    p_b = workdir / "seam_b.wav"
    save_audio(a_corr, p_a, subtype="FLOAT")
    save_audio(b_corr, p_b, subtype="FLOAT")
    c_sp, d_sp = _run_cli(["analyze", "seam", "--input", str(p_a), "--second", str(p_b), "--overlap-s", "0.10"], capsys)
    assert c_sp == 0 and d_sp["mode"] == "pair" and d_sp["seam"]["overlap_correlation"] > 0.99
    c_sl, d_sl = _run_cli(["analyze", "seam", "--input", str(p_a), "--overlap-s", "0.10"], capsys)
    assert c_sl == 0 and d_sl["mode"] == "self_loop"
    p_cc = workdir / "concat_adaptive.wav"
    c_cc, d_cc = _run_cli(
        ["edit", "concat", "--inputs", str(p_a), str(p_b), "--crossfade-s", "0.10", "--curve", "adaptive", "--out", str(p_cc)],
        capsys,
    )
    assert c_cc == 0 and d_cc["operation"]["curve"] == "adaptive"

    # 5. Seamless looping removes butt-join step discontinuity vs raw tile & validates bounds
    # Non-integer-cycle sine has a sharp discontinuity when raw-tiled
    bad_loop = _sine(403.7, 0.5, amp=0.25, channels=2)
    raw_tiled, _ = loop_audio_seamless(bad_loop, int(1.3 * SR), crossfade_s=0.0)
    smooth_loop, m_lp = loop_audio_seamless(bad_loop, int(1.3 * SR), crossfade_s=0.05, curve="adaptive")
    assert raw_tiled.frames == int(1.3 * SR) and smooth_loop.frames == int(1.3 * SR)
    assert m_lp["loop_crossfade_frames"] == int(round(0.05 * SR))
    # Max sample-to-sample jump across loop seam is sharply lower in smooth_loop
    seam_idx = bad_loop.frames
    jump_raw = float(np.max(np.abs(np.diff(raw_tiled.samples[seam_idx - 20 : seam_idx + 20, 0]))))
    jump_sm = float(np.max(np.abs(np.diff(smooth_loop.samples[seam_idx - 500 : seam_idx + 500, 0]))))
    assert jump_sm < jump_raw * 0.4

    loop_src = workdir / "loop_src.wav"
    save_audio(bad_loop, loop_src, subtype="FLOAT")
    tl_loop = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2},
        "sources": {"bed": {"path": str(loop_src)}},
        "tracks": [{
            "id": "bed",
            "clips": [{"source": "bed", "at_s": 0.0, "loop_to_s": 1.3, "loop_crossfade_s": 0.05, "loop_curve": "adaptive"}],
        }],
    }
    tl_loop_p = workdir / "tl_loop.json"
    tl_loop_p.write_text(json.dumps(tl_loop), encoding="utf-8")
    tl_loop_out = workdir / "tl_loop_out.wav"
    c_tl, d_tl = _run_cli(["timeline", "render", "--recipe", str(tl_loop_p), "--out", str(tl_loop_out)], capsys)
    assert c_tl == 0
    assert d_tl["operation"]["tracks_summary"][0]["clips_rendered"][0]["loop"]["loop_crossfade_frames"] == int(round(0.05 * SR))

    # Validation must reject loop_crossfade_s without loop_to_s or > half clip length
    for bad_clip in (
        {"source": "bed", "at_s": 0.0, "loop_crossfade_s": 0.05},
        {"source": "bed", "at_s": 0.0, "loop_to_s": 1.3, "loop_crossfade_s": 0.30},
    ):
        with pytest.raises(ValidationError):
            validate_recipe({
                "schema_version": 1,
                "project": {"sample_rate": SR, "channels": 2},
                "sources": {"bed": {"path": str(loop_src)}},
                "tracks": [{"id": "bed", "clips": [bad_clip]}],
            })


def test_p1_generalized_parameter_automation_and_sidechain_dynamic_eq(workdir, capsys):
    from audio_engine import ValidationError, render_timeline, sidechain_dynamic_eq, validate_recipe

    # Multi-tone stereo bed: 200 Hz (low) + 2500 Hz (mid) + 12000 Hz (high)
    dur_s = 1.6
    n = int(dur_s * SR)
    t = np.arange(n, dtype=np.float64) / SR
    bed_mono = (
        0.10 * np.sin(2.0 * np.pi * 200.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 2500.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 12000.0 * t)
    )
    bed_st = AudioBuffer(np.stack([bed_mono, bed_mono], axis=1).astype(np.float32), SR)
    bed_p = workdir / "auto_bed.wav"
    save_audio(bed_st, bed_p, subtype="FLOAT")

    # 1. Generalized automation lanes: ILD sweep (left -> right) + highshelf sweep + lowpass sweep
    auto_rec = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2},
        "sources": {"bed": {"path": str(bed_p)}},
        "tracks": [{
            "id": "bed",
            "clips": [{"source": "bed", "at_s": 0.0}],
            "automation": [
                {
                    "param": "ild_db",
                    "curve": "s_curve",
                    "preserve_energy": True,
                    "points": [
                        {"at_s": 0.0, "value": 12.0},
                        {"at_s": 0.4, "value": 12.0},
                        {"at_s": 1.2, "value": -12.0},
                        {"at_s": 1.6, "value": -12.0},
                    ],
                },
                {
                    "param": "highshelf_gain_db",
                    "curve": "cosine",
                    "frequency_hz": 6000.0,
                    "points": [
                        {"at_s": 0.0, "value": 0.0},
                        {"at_s": 0.4, "value": 0.0},
                        {"at_s": 1.2, "value": -12.0},
                        {"at_s": 1.6, "value": -12.0},
                    ],
                },
                {
                    "param": "lowpass_hz",
                    "curve": "linear",
                    "order": 2,
                    "points": [
                        {"at_s": 0.0, "value": 18000.0},
                        {"at_s": 0.4, "value": 18000.0},
                        {"at_s": 1.2, "value": 1000.0},
                        {"at_s": 1.6, "value": 1000.0},
                    ],
                },
            ],
        }],
    }
    auto_buf, _ = render_timeline(auto_rec)
    assert np.all(np.isfinite(auto_buf.samples))
    # Early section [0.05s, 0.35s]: left louder by ~+12 dB
    e_l = float(np.sqrt(np.mean(auto_buf.samples[int(0.05 * SR) : int(0.35 * SR), 0] ** 2)))
    e_r = float(np.sqrt(np.mean(auto_buf.samples[int(0.05 * SR) : int(0.35 * SR), 1] ** 2)))
    assert 20.0 * math.log10(e_l / e_r) > 10.5
    # Late section [1.25s, 1.55s]: right louder by ~-12 dB AND 12 kHz strongly attenuated vs 200 Hz
    l_seg = auto_buf.samples[int(1.25 * SR) : int(1.55 * SR)]
    l_l = float(np.sqrt(np.mean(l_seg[:, 0] ** 2)))
    l_r = float(np.sqrt(np.mean(l_seg[:, 1] ** 2)))
    assert 20.0 * math.log10(l_l / l_r) < -10.5
    spec_early = np.abs(np.fft.rfft(auto_buf.samples[int(0.05 * SR) : int(0.35 * SR), 0]))
    spec_late = np.abs(np.fft.rfft(l_seg[:, 1]))
    freqs = np.fft.rfftfreq(l_seg.shape[0], d=1.0 / SR)
    b12k_e = float(np.max(spec_early[(freqs > 11500) & (freqs < 12500)]))
    b12k_l = float(np.max(spec_late[(freqs > 11500) & (freqs < 12500)]))
    assert 20.0 * math.log10(max(b12k_l, 1e-9) / max(b12k_e, 1e-9)) < -18.0

    # Validation rejects mixed legacy/lane automation, stereo-only params on mono, and out-of-range values
    mono_p = workdir / "mono_src.wav"
    save_audio(_sine(440.0, 0.5, amp=0.2, channels=1), mono_p, subtype="FLOAT")
    for bad_auto in (
        [{"at_s": 0.0, "gain_db": 0.0}, {"param": "gain_db", "points": [{"at_s": 0.0, "value": 0.0}]}],
        [{"param": "pan", "points": [{"at_s": 0.0, "value": 2.0}]}],
        [{"param": "highshelf_gain_db", "frequency_hz": 6000.0, "q": 2.0, "points": [{"at_s": 0.0, "value": -6.0}]}],
        [{"param": "lowpass_hz", "points": [{"at_s": 0.5, "value": 4000.0}, {"at_s": 0.2, "value": 8000.0}]}],
    ):
        with pytest.raises(ValidationError):
            validate_recipe({
                "schema_version": 1,
                "project": {"sample_rate": SR, "channels": 2},
                "sources": {"bed": {"path": str(bed_p)}},
                "tracks": [{"id": "bed", "clips": [{"source": "bed", "at_s": 0.0}], "automation": bad_auto}],
            })
    with pytest.raises(ValidationError):
        validate_recipe({
            "schema_version": 1,
            "project": {"sample_rate": SR, "channels": 1},
            "sources": {"m": {"path": str(mono_p)}},
            "tracks": [{"id": "m", "clips": [{"source": "m", "at_s": 0.0}], "automation": [{"param": "ild_db", "points": [{"at_s": 0.0, "value": 3.0}]}]}],
        })

    # 2. Sidechain Dynamic EQ: mono key burst at 2500 Hz carves ONLY 2500 Hz on asymmetric stereo bed
    bed_asym = AudioBuffer(np.stack([bed_mono, 0.25 * bed_mono], axis=1).astype(np.float32), SR)
    key_mono = np.zeros((n, 1), dtype=np.float32)
    k0, k1 = int(0.5 * SR), int(1.2 * SR)
    key_mono[k0:k1, 0] = (0.25 * np.sin(2.0 * np.pi * 2500.0 * t[k0:k1])).astype(np.float32)
    key_buf = AudioBuffer(key_mono, SR)

    sc_out, sc_meta = sidechain_dynamic_eq(
        bed_asym,
        key_buf,
        frequency_hz=2500.0,
        q=2.0,
        threshold_db=-32.0,
        ratio=8.0,
        range_db=-9.0,
        attack_ms=5.0,
        release_ms=40.0,
        detect_low_hz=1500.0,
        detect_high_hz=4000.0,
    )
    assert sc_meta["triggered"] is True and sc_meta["max_applied_gain_change_db"] > 6.0
    # During burst [0.7s, 1.1s]: 2500 Hz cut sharply while 200 Hz and 12000 Hz stay nearly untouched
    m_start, m_end = int(0.7 * SR), int(1.1 * SR)
    f_m = np.fft.rfftfreq(m_end - m_start, d=1.0 / SR)
    in_fft = np.abs(np.fft.rfft(bed_asym.samples[m_start:m_end, 0]))
    out_fft = np.abs(np.fft.rfft(sc_out.samples[m_start:m_end, 0]))
    def _bin_delta(f_target: float) -> float:
        idx = int(np.argmin(np.abs(f_m - f_target)))
        return 20.0 * math.log10(max(float(out_fft[idx]), 1e-12) / max(float(in_fft[idx]), 1e-12))
    assert _bin_delta(2500.0) < -5.0
    assert abs(_bin_delta(200.0)) < 0.8
    assert abs(_bin_delta(12000.0)) < 0.8
    # Stereo ILD preserved identically
    in_ild = 20.0 * math.log10(float(np.sqrt(np.mean(bed_asym.samples[:, 0] ** 2))) / float(np.sqrt(np.mean(bed_asym.samples[:, 1] ** 2))))
    out_ild = 20.0 * math.log10(float(np.sqrt(np.mean(sc_out.samples[:, 0] ** 2))) / float(np.sqrt(np.mean(sc_out.samples[:, 1] ** 2))))
    assert abs(out_ild - in_ild) < 0.05

    # CLI tone sidechain-dynamic-eq + timeline sidechain_dynamic_eq
    key_p = workdir / "sc_key.wav"
    save_audio(key_buf, key_p, subtype="FLOAT")
    sc_cli_out = workdir / "sc_cli_out.wav"
    c_sc, d_sc = _run_cli(
        [
            "tone", "sidechain-dynamic-eq",
            "--input", str(bed_p),
            "--sidechain", str(key_p),
            "--frequency-hz", "2500",
            "--q", "2.0",
            "--threshold-db", "-32",
            "--ratio", "6",
            "--range-db", "-8",
            "--detect-low-hz", "1500",
            "--detect-high-hz", "4000",
            "--out", str(sc_cli_out),
        ],
        capsys,
    )
    assert c_sc == 0 and d_sc["operation"]["triggered"] is True

    tl_sc = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2},
        "sources": {"bed": {"path": str(bed_p)}, "key": {"path": str(key_p)}},
        "tracks": [
            {
                "id": "bed",
                "clips": [{"source": "bed", "at_s": 0.0}],
                "sidechain_dynamic_eq": {
                    "source_track": "key",
                    "frequency_hz": 2500.0,
                    "q": 2.0,
                    "threshold_db": -32.0,
                    "ratio": 6.0,
                    "range_db": -8.0,
                    "detect_low_hz": 1500.0,
                    "detect_high_hz": 4000.0,
                },
            },
            {"id": "key", "clips": [{"source": "key", "at_s": 0.0}]},
        ],
    }
    _, tl_sc_meta = render_timeline(tl_sc)
    bed_sc_sum = next(tr for tr in tl_sc_meta["tracks_summary"] if tr["id"] == "bed")
    assert bed_sc_sum["sidechain_dynamic_eq"][0]["triggered"] is True


def test_p1_band_correlation_and_local_mono_folddown_diagnostics(workdir, capsys):
    from audio_engine import analyze_stereo

    n = SR * 2
    t = np.arange(n, dtype=np.float64) / SR
    # 1. Band-selective anti-phase: 150 Hz in-phase, 2000 Hz anti-phase
    lo = 0.15 * np.sin(2.0 * np.pi * 150.0 * t)
    mid = 0.15 * np.sin(2.0 * np.pi * 2000.0 * t)
    buf_bp = AudioBuffer(np.stack([lo + mid, lo - mid], axis=1).astype(np.float32), SR)
    st_bp = analyze_stereo(buf_bp)
    assert st_bp["band_correlation"]["low_80_250"] > 0.95
    assert st_bp["band_correlation"]["mid_1000_4000"] < -0.95
    assert st_bp["band_mono_folddown_loss_db"]["low_80_250"] < 0.5
    assert st_bp["band_mono_folddown_loss_db"]["mid_1000_4000"] > 20.0

    # 2. Hard-panned single-ear signal: no false anti-phase, mono folddown ~3.01 dB, band_correlation None
    buf_ear = AudioBuffer(np.stack([lo + mid, np.zeros(n)], axis=1).astype(np.float32), SR)
    st_ear = analyze_stereo(buf_ear)
    assert abs(st_ear["mono_folddown_loss_db"] - 3.0103) < 0.05
    assert st_ear["band_correlation"]["low_80_250"] is None
    assert st_ear["local_min_correlation"] is None

    # 3. Local anti-phase window [1.0s, 1.5s] inside otherwise in-phase stereo
    s_l = 0.2 * np.sin(2.0 * np.pi * 1000.0 * t)
    s_r = s_l.copy()
    s_r[int(1.0 * SR) : int(1.5 * SR)] *= -1.0
    buf_loc = AudioBuffer(np.stack([s_l, s_r], axis=1).astype(np.float32), SR)
    st_loc = analyze_stereo(buf_loc, window_ms=250.0)
    assert st_loc["local_mono_folddown_max_loss_db"] > 20.0
    assert 0.95 <= st_loc["local_mono_folddown_max_loss_at_s"] <= 1.50
    assert st_loc["local_min_correlation"] < -0.95

    # 4. Streaming inspect matches full inspect mono_folddown_loss_db
    p_loc = workdir / "fold_loc.wav"
    save_audio(buf_loc, p_loc, subtype="FLOAT")
    c_f, d_f = _run_cli(["inspect", "--input", str(p_loc)], capsys)
    c_s, d_s = _run_cli(["inspect", "--input", str(p_loc), "--stream"], capsys)
    assert c_f == 0 and c_s == 0
    assert abs(d_f["metrics"]["stereo"]["mono_folddown_loss_db"] - d_s["metrics"]["stereo"]["mono_folddown_loss_db"]) < 0.05


def test_p1_gpt_r1_adversarial_counterexamples(workdir, capsys):
    import audio_engine.timeline as tl
    from audio_engine import (
        ValidationError,
        analyze_seam,
        analyze_stereo,
        apply_automated_filter_array,
        apply_sidechain_dynamic_eq_array,
        concat_audio,
        loop_audio_seamless,
        render_timeline,
        validate_recipe,
    )

    # P1-01: ILD automation preserve_energy=True preserves exact stereo energy on asymmetric stereo (including one-channel-zero)
    for l_amp, r_amp, ild_val in ((0.5, 0.125, -12.0), (0.5, 0.05, -12.0), (0.5, 0.0, -60.0)):
        x = np.tile(np.array([l_amp, r_amp], dtype=np.float64), (16, 1))
        y = tl._apply_track_automation(x.copy(), SR, [{"param": "ild_db", "preserve_energy": True, "points": [{"at_s": 0.0, "value": ild_val}]}])
        delta_db = 10.0 * math.log10(float(np.sum(y * y)) / float(np.sum(x * x)))
        assert abs(delta_db) < 1e-6

    # P1-02: OSFC pole-aware preroll + adaptive knots match static filter on near-constant low-freq highpass sweeps
    x_dc = np.ones((SR, 1), dtype=np.float64)
    a_5 = apply_automated_filter_array(x_dc, SR, "highpass_hz", np.full(SR, 5.0))
    b_5 = apply_automated_filter_array(x_dc, SR, "highpass_hz", np.linspace(5.0, 5.0001, SR))
    assert abs(float(b_5[-1, 0]) - float(a_5[-1, 0])) < 1e-4

    t1 = np.arange(SR, dtype=np.float64) / SR
    x_25 = np.sin(2.0 * np.pi * 25.0 * t1)[:, np.newaxis]
    a_25 = apply_automated_filter_array(x_25, SR, "highpass_hz", np.full(SR, 25.0), order=6)
    b_25 = apply_automated_filter_array(x_25, SR, "highpass_hz", np.linspace(25.0, 25.01, SR), order=6)
    pow_diff_db = abs(10.0 * math.log10(float(np.mean(b_25[SR // 2 :] ** 2)) / float(np.mean(a_25[SR // 2 :] ** 2))))
    assert pow_diff_db < 0.05

    # P1-03: Sub-hop filter automation step (479 frames between 4800 and 5280) is preserved, never swallowed
    x_8k = np.sin(2.0 * np.pi * 8000.0 * t1)[:, np.newaxis]
    v_step = np.full(SR, 15000.0)
    v_step[4801:5280] = 50.0
    y_step = apply_automated_filter_array(x_8k, SR, "lowpass_hz", v_step)
    y_flat = apply_automated_filter_array(x_8k, SR, "lowpass_hz", np.full(SR, 15000.0))
    assert float(np.max(np.abs(y_step - y_flat))) > 0.5
    assert float(np.sqrt(np.mean(y_step[4900:5250] ** 2))) < float(np.sqrt(np.mean(y_flat[4900:5250] ** 2))) * 0.25

    # P1-04: Valid 20s S-curve to +24 dB stays strictly <= 24.0 (zero float overshoot)
    v_20s = tl._eval_automation_curve(20 * SR, SR, [{"at_s": 0.0, "value": 0.0}, {"at_s": 20.0, "value": 24.0}], default_curve="s_curve")
    assert float(v_20s.max()) <= 24.0 and float(v_20s.min()) >= 0.0

    # P1-05 & P1-06 & P2-05 & P2-08: Resampled loop_crossfade_s, out_s bounds, quantized loop_to_s, gain overflow, near-equal detector band, falsy automation
    src_24k = workdir / "r1_24k.wav"
    save_audio(AudioBuffer(np.zeros((2400, 2), dtype=np.float32), 24000), src_24k, subtype="FLOAT")
    for bad_rec in (
        # Resampled 24k->48k (4800 frames), in_s=0.08 (3840) leaves 960 frames, loop_crossfade_s=0.02 (960) > 480
        {
            "schema_version": 1, "project": {"sample_rate": SR, "channels": 2, "allow_resample": True},
            "sources": {"a": {"path": str(src_24k)}},
            "tracks": [{"id": "t", "clips": [{"source": "a", "in_s": 0.08, "loop_to_s": 0.3, "loop_crossfade_s": 0.02}]}],
        },
        # out_s exceeds source duration
        {
            "schema_version": 1, "project": {"sample_rate": SR, "channels": 2, "allow_resample": True},
            "sources": {"a": {"path": str(src_24k)}},
            "tracks": [{"id": "t", "clips": [{"source": "a", "out_s": 0.2}]}],
        },
        # loop_to_s quantizes to same frame as at_s
        {
            "schema_version": 1, "project": {"sample_rate": SR, "channels": 2, "allow_resample": True},
            "sources": {"a": {"path": str(src_24k)}},
            "tracks": [{"id": "t", "clips": [{"source": "a", "at_s": 0.0, "loop_to_s": 0.000001}]}],
        },
        # Gain automation 800 dB overflow
        {
            "schema_version": 1, "project": {"sample_rate": SR, "channels": 2, "allow_resample": True},
            "sources": {"a": {"path": str(src_24k)}},
            "tracks": [{"id": "t", "clips": [{"source": "a"}], "automation": [{"param": "left_gain_db", "points": [{"at_s": 0.0, "value": 800.0}]}]}],
        },
        # Huge at_s=1e308
        {
            "schema_version": 1, "project": {"sample_rate": SR, "channels": 2, "allow_resample": True},
            "sources": {"a": {"path": str(src_24k)}},
            "tracks": [{"id": "t", "clips": [{"source": "a", "at_s": 1e308}]}],
        },
        # Near-equal detector band collapsing in normalized frequency
        {
            "schema_version": 1, "project": {"sample_rate": SR, "channels": 2, "allow_resample": True},
            "sources": {"a": {"path": str(src_24k)}},
            "tracks": [
                {"id": "t", "clips": [{"source": "a"}], "sidechain_dynamic_eq": {"source_track": "k", "frequency_hz": 1000.0, "detect_low_hz": 7.0, "detect_high_hz": 7.000000000000001}},
                {"id": "k", "clips": [{"source": "a"}]},
            ],
        },
        # Falsy non-list automation (false / 0 / {})
        {
            "schema_version": 1, "project": {"sample_rate": SR, "channels": 2, "allow_resample": True},
            "sources": {"a": {"path": str(src_24k)}},
            "tracks": [{"id": "t", "clips": [{"source": "a"}], "automation": False}],
        },
    ):
        with pytest.raises(ValidationError):
            validate_recipe(bad_rec)

    # P1-07: 13-frame & 31-frame edge-impulse external sidechain highshelf cut strictly attenuates (zero overshoot)
    for n_edge in (12, 13, 31):
        x_imp = np.zeros(n_edge, dtype=np.float64)
        x_imp[0] = 0.9
        key_imp = 0.5 * np.cos(2.0 * np.pi * 1000.0 * np.arange(n_edge, dtype=np.float64) / SR)
        y_imp, m_imp = apply_sidechain_dynamic_eq_array(
            x_imp, key_imp, SR, frequency_hz=100.0, filter_type="highshelf", threshold_db=-50.0, attack_ms=0.1, range_db=-12.0
        )
        assert m_imp["triggered"] is True
        assert float(np.max(np.abs(y_imp))) <= 0.9 + 1e-6
        assert float(np.sum(y_imp * y_imp)) <= float(np.sum(x_imp * x_imp)) + 1e-6

    # P2-01 & P2-02 & P2-03: 1-frame overlap non-zero, identical DC correlation=+1 (no sqrt(2) swell), per-channel anti-phase warning
    b_l2 = AudioBuffer(np.array([[0.25], [0.25]], dtype=np.float32), SR)
    for crv in ("linear", "cosine", "equal_power", "adaptive"):
        lp_out, _ = loop_audio_seamless(b_l2, 4, crossfade_s=1.0 / SR, curve=crv)
        assert float(np.min(np.abs(lp_out.samples))) > 0.10
    dc_buf = AudioBuffer(np.ones((10, 1), dtype=np.float32), SR)
    dc_cat, _ = concat_audio([dc_buf, dc_buf], crossfade_s=5.0 / SR, curve="adaptive")
    assert float(np.max(dc_cat.samples)) <= 1.0001
    s1k = 0.2 * np.sin(2.0 * np.pi * 1000.0 * np.arange(SR // 4, dtype=np.float64) / SR)
    b_anti_a = AudioBuffer(np.stack([s1k, s1k], axis=1).astype(np.float32), SR)
    b_anti_b = AudioBuffer(np.stack([s1k, -s1k], axis=1).astype(np.float32), SR)
    assert analyze_seam(b_anti_a, b_anti_b, overlap_s=0.05)["anti_phase_risk"] is True
    _, cm_anti = concat_audio([b_anti_a, b_anti_b], crossfade_s=0.05, curve="adaptive")
    assert cm_anti["seams"][0]["anti_phase_warning"] is True

    # P2-04: All-zero sidechain never triggers even at threshold_db=-250
    y_sil, m_sil = apply_sidechain_dynamic_eq_array(
        np.ones((256, 2), dtype=np.float64) * 0.1,
        np.zeros((256, 2), dtype=np.float64),
        SR,
        frequency_hz=1000.0,
        threshold_db=-250.0,
    )
    assert m_sil["triggered"] is False and m_sil["max_applied_gain_change_db"] == 0.0

    # P2-06: Trailing 800-frame anti-phase burst is captured by band metrics
    tail_arr = np.zeros((SR, 2), dtype=np.float32)
    t_tail = np.arange(800, dtype=np.float64) / SR
    tail_tone = (0.2 * np.sin(2.0 * np.pi * 2000.0 * t_tail)).astype(np.float32)
    tail_arr[-800:, 0] = tail_tone
    tail_arr[-800:, 1] = -tail_tone
    st_tail = analyze_stereo(AudioBuffer(tail_arr, SR))
    assert st_tail["band_correlation"]["mid_1000_4000"] is not None and st_tail["band_correlation"]["mid_1000_4000"] < -0.95
    assert st_tail["band_mono_folddown_loss_db"]["mid_1000_4000"] > 20.0

    # P2-07: Continuous single-tone 1.5 kHz anti-phase sine does not pollute unrelated bands via window sidelobe leakage
    s_1k5 = (0.2 * np.sin(2.0 * np.pi * 1500.0 * t1)).astype(np.float32)
    st_pure = analyze_stereo(AudioBuffer(np.stack([s_1k5, -s_1k5], axis=1), SR))
    assert st_pure["band_correlation"]["mid_1000_4000"] < -0.99
    assert st_pure["band_correlation"]["sub_20_80"] is None
    assert st_pure["band_correlation"]["air_8000_16000"] is None
    assert st_pure["band_mono_folddown_loss_db"]["sub_20_80"] is None
    assert st_pure["band_mono_folddown_loss_db"]["air_8000_16000"] is None


def test_p1_gpt_r2_adversarial_counterexamples(workdir):
    import audio_engine.timeline as tl
    from audio_engine import (
        ValidationError,
        analyze_seam,
        apply_automated_filter_array,
        apply_effect_chain,
        apply_sidechain_dynamic_eq_array,
        concat_audio,
        dynamic_eq,
        expected_resampled_frames,
        resample_audio,
        validate_recipe,
    )

    # R2 P1-01: Time-varying stereo distribution conserves exact total energy
    x_tv = np.array([[0.5, 0.05], [0.05, 0.5]], dtype=np.float64)
    for v0, v1 in ((12.0, -12.0), (-12.0, 12.0), (60.0, -60.0), (-60.0, 60.0)):
        y_tv = tl._apply_track_automation(
            x_tv.copy(), SR,
            [{"param": "ild_db", "preserve_energy": True, "points": [{"at_s": 0.0, "value": v0}, {"at_s": 1.0 / SR, "value": v1}]}],
        )
        assert abs(10.0 * math.log10(float(np.sum(y_tv * y_tv)) / float(np.sum(x_tv * x_tv)))) < 1e-9

    # R2 P1-02A: Constant plateau [0, 43200) is NOT altered early by trailing ramp [43200, 47999]
    x_8k = np.cos(2.0 * np.pi * 8000.0 * np.arange(SR, dtype=np.float64) / SR)[:, np.newaxis]
    v_plat = np.interp(np.arange(SR, dtype=np.float64), [0, 43200, 47999], [15000.0, 15000.0, 5000.0])
    a_plat = apply_automated_filter_array(x_8k, SR, "lowpass_hz", np.full(SR, 15000.0), order=6)
    b_plat = apply_automated_filter_array(x_8k, SR, "lowpass_hz", v_plat, order=6)
    assert float(np.max(np.abs(a_plat[:43200] - b_plat[:43200]))) < 1e-12

    # R2 P1-02B: Ultra-low-frequency 0.51 -> 0.56 Hz 6th-order HPF settles cleanly across 20s
    n20 = 20 * SR
    y_ulf = apply_automated_filter_array(np.ones((n20, 1), dtype=np.float64), SR, "highpass_hz", np.linspace(0.51, 0.56, n20), order=6)
    assert abs(float(y_ulf[-1, 0])) < 1e-4

    # R2 P1-03: Short flat-bottom notch curve [100..260..261..421] is preserved, never swallowed
    n_fb = 1000
    x_fb = np.cos(2.0 * np.pi * 8000.0 * np.arange(n_fb, dtype=np.float64) / SR)[:, np.newaxis]
    v_fb = np.interp(np.arange(n_fb, dtype=np.float64), [100, 260, 261, 421], [15000.0, 5000.0, 5000.0, 15000.0])
    y_fb = apply_automated_filter_array(x_fb, SR, "lowpass_hz", v_fb)
    y_fb_flat = apply_automated_filter_array(x_fb, SR, "lowpass_hz", np.full(n_fb, 15000.0))
    assert float(np.max(np.abs(y_fb - y_fb_flat))) > 0.3

    # R2 P1-05: Exact resampled frame count parity between expected_resampled_frames and resample_audio
    for sr_in, sr_out, n_in in ((48000, 44100, 400), (48000, 44100, 560), (48000, 44100, 720), (96000, 48000, 9601)):
        rb = resample_audio(AudioBuffer(np.full((n_in, 2), 0.5, dtype=np.float32), sr_in), sr_out)
        assert rb.frames == expected_resampled_frames(n_in, sr_in, sr_out)

    # R2 P1-06: Cumulative master gain overflow and huge integer 10**400 cleanly raise ValidationError (never Inf or OverflowError)
    b64 = AudioBuffer(np.full((64, 2), 0.5, dtype=np.float32), SR)
    with pytest.raises(ValidationError):
        apply_effect_chain(b64, [{"type": "gain", "gain_db": 800.0}])
    with pytest.raises(ValidationError):
        apply_effect_chain(b64, [{"type": "gain", "gain_db": 120.0}] * 7)
    src_64 = workdir / "r2_64.wav"
    save_audio(b64, src_64, subtype="FLOAT")
    with pytest.raises(ValidationError):
        validate_recipe({
            "schema_version": 1, "project": {"sample_rate": SR, "channels": 2},
            "sources": {"a": {"path": str(src_64)}},
            "tracks": [{"id": "t", "clips": [{"source": "a"}], "gain_db": 10 ** 400}],
        })

    # R2 P1-07: Self-triggered & delayed-sidechain shelf cuts never increase energy, and zero wrap-around on n=64
    for n_sh in (64, 128, 512, 4800):
        x_sh = np.zeros(n_sh, dtype=np.float32)
        x_sh[0] = 0.9
        y_self, m_self = dynamic_eq(AudioBuffer(x_sh, SR), frequency_hz=1000.0, filter_type="highshelf", range_db=-12.0, threshold_db=-50.0, attack_ms=0.1)
        assert m_self["triggered"] is True
        assert float(np.sum(y_self.samples.astype(np.float64) ** 2)) <= 0.81 + 1e-6

    x64_imp = np.zeros(64, dtype=np.float64)
    x64_imp[0] = 0.9
    key_delay = np.r_[np.zeros(32), np.ones(32)]
    y_del, _ = apply_sidechain_dynamic_eq_array(
        x64_imp, key_delay, SR, frequency_hz=1000.0, filter_type="lowshelf", threshold_db=-30.0, attack_ms=0.1, range_db=-12.0
    )
    assert float(y_del @ y_del) <= 0.81 + 1e-9 and abs(float(y_del[-1])) < 1e-9

    y_wrap, _ = apply_sidechain_dynamic_eq_array(
        x64_imp, np.ones(64, dtype=np.float64), SR, frequency_hz=1000.0, filter_type="lowshelf", threshold_db=-100.0, attack_ms=0.1, range_db=-12.0
    )
    assert abs(float(y_wrap[-1])) < 1e-3

    # R2 P2-03: Unrounded per-channel anti-phase threshold parity at r = -0.25001
    n_p = 4800
    t_p = np.arange(n_p, dtype=np.float64) / SR
    u = np.sin(2.0 * np.pi * 500.0 * t_p)
    v = np.cos(2.0 * np.pi * 500.0 * t_p)
    r_tgt = -0.25001
    w_r = r_tgt * u + math.sqrt(1.0 - r_tgt * r_tgt) * v
    ba = AudioBuffer(np.stack([u, u], axis=1).astype(np.float32), SR)
    bb = AudioBuffer(np.stack([u, w_r], axis=1).astype(np.float32), SR)
    assert analyze_seam(ba, bb, overlap_s=n_p / SR)["anti_phase_risk"] is True
    _, cm_p = concat_audio([ba, bb], crossfade_s=n_p / SR, curve="adaptive")
    assert cm_p["seams"][0]["anti_phase_warning"] is True


def test_p1_gpt_r3_adversarial_counterexamples():
    """Lock all 6 GPT R3 extended adversarial counterexamples into permanent regression coverage."""
    from audio_engine.editing import apply_gain
    from audio_engine.filters import apply_automated_filter_array, apply_sidechain_dynamic_eq_array
    from audio_engine.io import expected_resampled_frames, resample_audio
    from audio_engine.model import ValidationError
    from audio_engine.timeline import _apply_track_automation, apply_effect_chain

    # R3 P1-01: Sub-threshold tiny signal (1e-13) still conserves exact stereo ILD energy
    x_tiny = np.array([[0.5, 0.05], [0.05, 0.5]], dtype=np.float64) * 1e-13
    y_tiny = _apply_track_automation(
        x_tiny.copy(), SR,
        [{"param": "ild_db", "preserve_energy": True, "points": [{"at_s": 0.0, "value": -60.0}, {"at_s": 1.0 / SR, "value": 60.0}]}],
    )
    assert abs(10.0 * math.log10(float(np.sum(y_tiny * y_tiny)) / float(np.sum(x_tiny * x_tiny)))) < 1e-10

    # R3 P1-02: Multi-segment ultra-low-freq (0.51<->0.56 Hz) at 48 kHz & single-sweep at 192 kHz settle cleanly
    n16 = 20 * SR
    v16 = np.interp(np.arange(n16), np.linspace(0, n16 - 1, 17), np.where(np.arange(17) % 2, 0.56, 0.51))
    y16 = apply_automated_filter_array(np.ones((n16, 1), dtype=np.float64), SR, "highpass_hz", v16, order=6)
    assert abs(float(y16[-1, 0])) < 1e-5

    n192 = 20 * 192000
    v192 = np.linspace(0.51, 0.56, n192)
    y192 = apply_automated_filter_array(np.ones((n192, 1), dtype=np.float64), 192000, "highpass_hz", v192, order=6)
    assert abs(float(y192[-1, 0])) < 1e-5

    # R3 P1-03: 129 dense flat-bottom cycles (515 derivative regime changes) must NEVER vanish
    k_cyc = 129
    t_cyc = np.arange(112 * k_cyc + 1)
    x_cyc = np.cos(2.0 * np.pi * 8000.0 * t_cyc / SR)[:, None]
    v_cyc = np.interp(t_cyc % 112, [0, 30, 70, 72, 112], [10000.0, 10000.0, 6500.0, 6500.0, 10000.0])
    y_cyc = apply_automated_filter_array(x_cyc, SR, "lowpass_hz", v_cyc, order=6)
    z_cyc = apply_automated_filter_array(x_cyc, SR, "lowpass_hz", np.full(len(t_cyc), 10000.0), order=6)
    assert float(np.max(np.abs(y_cyc - z_cyc))) > 1.0

    # R3 P1-05: Ultra-short downsample where SoXR emits 0 frames still matches expected_resampled_frames cleanly
    for nf, sr_in, sr_out in ((1, 96000, 44100), (1, 192000, 48000), (2, 48000, 8000)):
        rb = resample_audio(AudioBuffer(np.full((nf, 2), 0.5, dtype=np.float32), sr_in), sr_out)
        assert rb.frames == expected_resampled_frames(nf, sr_in, sr_out)
        assert np.all(np.isfinite(rb.samples))

    # R3 P1-06: apply_effect_chain rejects 10**400 and bool True as ValidationError; local fade_ms=1e308 never overflows
    b64 = AudioBuffer(np.full((64, 2), 0.5, dtype=np.float32), SR)
    with pytest.raises(ValidationError):
        apply_effect_chain(b64, [{"type": "gain", "gain_db": 10 ** 400}])
    with pytest.raises(ValidationError):
        apply_effect_chain(b64, [{"type": "gain", "gain_db": True}])
    y_fade, _ = apply_gain(b64, 1.0, start_s=1.0 / SR, fade_ms=1e308)
    assert np.all(np.isfinite(y_fade.samples))

    # R3 P1-07: Zero circular wrap-around at 10 Hz / 192 kHz lowshelf (+24 dB) across n=16384, 16385, 131072
    vals_wrap = []
    for n_w in (16384, 16385, 131072):
        xw = np.zeros(n_w, dtype=np.float64)
        xw[:8192] = 0.1
        yw, _ = apply_sidechain_dynamic_eq_array(
            xw, np.ones(n_w, dtype=np.float64), 192000,
            frequency_hz=10.0, filter_type="lowshelf", threshold_db=-100.0, attack_ms=0.1, range_db=24.0,
        )
        vals_wrap.append(float(yw[16383]))
    assert max(vals_wrap) - min(vals_wrap) < 1e-6


def test_p1_gpt_r4_adversarial_counterexamples():
    """Lock all 4 GPT R4 extended P1s + 1 P2 counterexample into permanent regression coverage."""
    from audio_engine.filters import apply_automated_filter_array, apply_sidechain_dynamic_eq_array
    from audio_engine.model import ValidationError
    from audio_engine.timeline import _apply_track_automation, apply_effect_chain

    # R4 P1-01: Subnormal 1e-309 input in ILD preserve_energy must stay finite (no 1/peak_in overflow)
    x_sub = np.array([[0.5, 0.05], [0.05, 0.5]], dtype=np.float64) * 1e-309
    y_sub = _apply_track_automation(
        x_sub.copy(), SR, [{"param": "ild_db", "points": [{"at_s": 0.0, "value": 60.0}]}]
    )
    assert np.all(np.isfinite(y_sub))

    # R4 P1-03: Dense dual-valley curve (> 8192 regime changes) must preserve ALL 2048/2048 secondary 8500 Hz valleys!
    t_dv = np.arange(2048 * 112)
    x_dv = np.cos(2.0 * np.pi * 8000.0 * t_dv / SR)[:, None]
    v_top = np.interp(t_dv % 112, [0, 12, 16, 28, 30, 70, 72, 112], [10000, 10000, 10000, 10000, 10000, 6500, 6500, 10000])
    v_sec = np.interp(t_dv % 112, [0, 12, 16, 28, 30, 70, 72, 112], [10000, 8500, 8500, 10000, 10000, 6500, 6500, 10000])
    dv_diff = np.abs(
        apply_automated_filter_array(x_dv, SR, "lowpass_hz", v_top, order=6)
        - apply_automated_filter_array(x_dv, SR, "lowpass_hz", v_sec, order=6)
    ).reshape(2048, 112)
    per_cycle_max = np.max(dv_diff, axis=1)
    assert float(np.min(per_cycle_max)) > 0.5

    # R4 P1-06: Every public effect in apply_effect_chain rejects 10**400 and bool numeric params
    b64 = AudioBuffer(np.full((64, 2), 0.5, dtype=np.float32), SR)
    for bad_eff in (
        {"type": "pan", "pan": 10 ** 400}, {"type": "pan", "pan": True},
        {"type": "width", "width": 10 ** 400}, {"type": "width", "width": True},
        {"type": "balance", "left_db": 10 ** 400}, {"type": "balance", "left_db": True},
        {"type": "compress", "threshold_db": 10 ** 400}, {"type": "compress", "threshold_db": True},
        {"type": "ild", "ild_db": 10 ** 400}, {"type": "ild", "ild_db": True},
        {"type": "highpass", "cutoff_hz": 80.0, "order": True},
    ):
        with pytest.raises(ValidationError):
            apply_effect_chain(b64, [bad_eff])

    # R4 P1-07: Ultra-low-freq Q=0.1 boost & cut (pole + zero branch-point padding) have < 1e-6 wrap-around
    vals_b = []
    for n_b in (16384, 16385, 131072):
        xb = np.zeros(n_b, dtype=np.float64)
        xb[:8192] = 0.1
        det = np.cos(2.0 * np.pi * 100.0 * np.arange(n_b) / SR)
        yb, _ = apply_sidechain_dynamic_eq_array(
            xb, det, SR, frequency_hz=1.01, q=0.1, filter_type="lowshelf",
            threshold_db=-100.0, attack_ms=0.1, range_db=24.0, detect_low_hz=20.0, detect_high_hz=1000.0,
        )
        vals_b.append(float(yb[16383]))
    assert max(vals_b) - min(vals_b) < 1e-6

    vals_c = []
    for n_c in (105388, 105389):
        xc = np.zeros(n_c, dtype=np.float64)
        xc[:8192] = 0.1
        yc, _ = apply_sidechain_dynamic_eq_array(
            xc, np.ones(n_c, dtype=np.float64), 192000, frequency_hz=10.0, q=0.1,
            filter_type="lowshelf", threshold_db=-100.0, attack_ms=0.1, range_db=-24.0,
        )
        vals_c.append(float(yc[16383]))
    assert max(vals_c) - min(vals_c) < 1e-6

    # R4 P2: Large finite hop_ms=1e308 never overflows frame conversion
    y_hop = apply_automated_filter_array(np.ones((4, 1), dtype=np.float64), SR, "lowpass_hz", np.linspace(100, 200, 4), hop_ms=1e308)
    assert np.all(np.isfinite(y_hop))


def test_p1_gpt_r5_adversarial_counterexamples(tmp_path):
    """Lock GPT R5 P1-03 (ripple-prefixed deep valley) & P1-06 (nested fingerprint / active_threshold_db / np.bool_ / None) fixes."""
    from audio_engine.filters import apply_automated_filter_array
    from audio_engine.model import ValidationError
    from audio_engine.timeline import apply_effect_chain

    # R5 & R6 P1-03: Ripple, mixed ripple+sine, and >step_tol ripple prefixes NEVER swallow trailing deep valley
    t_v = np.arange(130)
    for pre in (
        np.tile([10000.0, 9860.0], 32768),
        np.r_[np.tile([10000.0, 9860.0], 2048), 10000.0 * np.exp(0.5 * np.sin(2.0 * np.pi * np.arange(4096) / 256.0))],
        np.tile([10000.0, 9800.0], 4096),
    ):
        curve = np.r_[pre, np.interp(t_v, [0, 64, 65, 129], [10000.0, 6500.0, 6500.0, 10000.0])]
        x_v = np.r_[np.zeros(len(pre)), np.cos(2.0 * np.pi * 8000.0 * t_v / SR)][:, None]
        y_v = apply_automated_filter_array(x_v, SR, "lowpass_hz", curve, order=6)
        z_v = apply_automated_filter_array(x_v, SR, "lowpass_hz", np.full(len(curve), 10000.0), order=6)
        assert float(np.max(np.abs(y_v - z_v))) > 1.0

    # R5 & R6 P1-06: Nested fingerprint bool/10**400, match_rms out-of-range/np.bool_/10**400, preserve_energy=None rejected
    from audio_engine.dynamics import match_rms
    b = AudioBuffer(np.full((1024, 2), 0.5, dtype=np.float32), SR)
    for bad_eff in (
        {"type": "match_eq", "reference_fingerprint": {"center_frequencies_hz": [100, 1000], "relative_db": [True, 0]}},
        {"type": "match_eq", "reference_fingerprint": {"center_frequencies_hz": [100, 1000], "relative_db": [10 ** 400, 0]}},
        {"type": "match_eq", "reference_fingerprint": {"bands_per_octave": True, "center_frequencies_hz": [100, 1000], "relative_db": [0, 0]}},
        {"type": "match_rms", "target_rms_dbfs": -28.0, "active_threshold_db": 6200.0},
        {"type": "match_rms", "target_rms_dbfs": 6200.0},
        {"type": "match_rms", "max_true_peak_dbtp": 1e308},
        {"type": "pan", "pan": np.bool_(True)},
        {"type": "ild", "ild_db": 3.0, "preserve_energy": None},
    ):
        with pytest.raises(ValidationError):
            apply_effect_chain(b, [bad_eff])
    for bad_kw in (
        {"target_rms_dbfs": 6200.0},
        {"max_true_peak_dbtp": 1e308},
        {"target_rms_dbfs": np.bool_(True)},
        {"target_rms_dbfs": 10 ** 400},
    ):
        with pytest.raises(ValidationError):
            match_rms(b, **bad_kw)

    # R7 P1-03: Flat plateau endpoints remain strictly locked even when > 4096 non-flat direction oscillations precede them
    y_2048_val = None
    for count in (2048, 2049):
        c_p = np.r_[np.tile([10000.0, 9860.0], count), 6500.0, 6500.0, 6580.0, 10000.0]
        x_p = np.zeros((len(c_p), 1), dtype=np.float64)
        x_p[-3] = 1.0
        y_p = apply_automated_filter_array(x_p, SR, "lowpass_hz", c_p, order=6)
        if count == 2048:
            y_2048_val = float(y_p[-3, 0])
        else:
            assert abs(float(y_p[-3, 0]) - float(y_2048_val)) < 1e-12

    # R7 P1-06: validate_recipe rejects normalize / balance / ild out-of-range dB (> 300 dB) consistently with runtime
    from audio_engine.timeline import validate_recipe
    src_tmp = tmp_path / "r7_norm.wav"
    sf.write(str(src_tmp), np.zeros((1024, 2), dtype=np.float32), SR, subtype="FLOAT")
    for bad_eff in (
        {"type": "normalize", "target_lufs": 6200.0},
        {"type": "normalize", "max_true_peak_dbtp": 1e308},
        {"type": "balance", "left_db": 6200.0},
        {"type": "ild", "ild_db": 6200.0},
    ):
        with pytest.raises(ValidationError):
            validate_recipe({
                "schema_version": 1, "project": {"sample_rate": SR, "channels": 2},
                "sources": {"s": {"path": str(src_tmp)}},
                "tracks": [{"id": "t", "clips": [{"source": "s"}], "effects": [bad_eff]}],
            })
    # R8 P1-06: apply_ild / apply_single_effect rejects raw |ild_db| > 300 even in target mode on asymmetric stereo
    b_asym = AudioBuffer(np.array([[0.5, 0.25]], dtype=np.float32), SR)
    b_asym_r = AudioBuffer(np.array([[0.25, 0.5]], dtype=np.float32), SR)
    for buf_t, bad_ild in ((b_asym, 301.0), (b_asym_r, -301.0)):
        with pytest.raises(ValidationError):
            apply_effect_chain(buf_t, [{"type": "ild", "mode": "target", "ild_db": bad_ild}])


def test_binaural_sofa_validation_and_mocked_convolve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SOFA binaural validation, timeline external_files tracking, and mocked FFmpeg sofalizer execution."""
    import audio_engine.ffmpeg as ff_mod
    from audio_engine.model import AudioBuffer, ValidationError
    from audio_engine.spatial import apply_binaural_sofa
    from audio_engine.timeline import apply_effect_chain, render_timeline, validate_recipe

    sofa_file = tmp_path / "test_hrtf.sofa"
    sofa_file.write_bytes(b"SYNTHETIC_SOFA_PLACEHOLDER")
    mono_buf = AudioBuffer(np.linspace(-0.2, 0.2, 480, dtype=np.float32).reshape((-1, 1)), SR)

    # Validation guards: bool/NaN/range/missing file/invalid conv_type
    with pytest.raises(ValidationError):
        apply_binaural_sofa(mono_buf, sofa_path=tmp_path / "missing.sofa")
    for bad_kw in (
        {"azimuth_deg": True},
        {"azimuth_deg": float("nan")},
        {"azimuth_deg": 400.0},
        {"elevation_deg": 95.0},
        {"radius_m": 0.0},
        {"radius_m": -1.0},
        {"gain_db": 30.0},
        {"interpolate": "yes"},
        {"normalize": 1},
        {"conv_type": "invalid"},
    ):
        with pytest.raises(ValidationError):
            apply_binaural_sofa(mono_buf, sofa_path=sofa_file, **bad_kw)

    captured: dict[str, Any] = {}

    class _FakeCompleted:
        def __init__(self, stdout: bytes) -> None:
            self.returncode = 0
            self.stdout = stdout
            self.stderr = b""

    def _fake_run(cmd: list[str], *, input: bytes, capture_output: bool, cwd: str, check: bool) -> _FakeCompleted:
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        mono = np.frombuffer(input, dtype="<f4")
        # Produce deterministic asymmetric stereo (left=0.8x, right=0.2x) with 16 extra tail frames to verify trim
        st = np.zeros((mono.size + 16, 2), dtype="<f4")
        st[: mono.size, 0] = mono * 0.8
        st[: mono.size, 1] = mono * 0.2
        return _FakeCompleted(st.tobytes())

    monkeypatch.setattr(ff_mod, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(ff_mod, "probe_ffmpeg_capabilities", lambda: {"filters": {"sofalizer": True}})
    monkeypatch.setattr(ff_mod.subprocess, "run", _fake_run)

    out_buf, meta = apply_binaural_sofa(
        mono_buf,
        sofa_path=sofa_file,
        azimuth_deg=70.0,
        elevation_deg=-5.0,
        radius_m=0.25,
        gain_db=-6.0,
    )
    assert out_buf.channels == 2
    assert out_buf.frames == mono_buf.frames
    assert captured["cwd"] == str(sofa_file.resolve().parent)
    assert "sofalizer=sofa=test_hrtf.sofa:" in captured["cmd"][captured["cmd"].index("-af") + 1]
    assert meta["output_channels"] == 2 and meta["radius_m"] == 0.25
    assert float(np.sqrt(np.mean(out_buf.samples[:, 0] ** 2))) > float(np.sqrt(np.mean(out_buf.samples[:, 1] ** 2)))

    # Timeline validate + render integration (including external_files SHA-256 registration and mono-project rejection)
    src_wav = tmp_path / "voice.wav"
    sf.write(str(src_wav), mono_buf.samples, SR, subtype="FLOAT")
    recipe = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2, "mono_to_stereo": "duplicate"},
        "sources": {"v": {"path": str(src_wav)}},
        "tracks": [{
            "id": "t1",
            "clips": [{
                "source": "v",
                "at_s": 0.0,
                "effects": [{
                    "type": "binaural",
                    "sofa_path": str(sofa_file),
                    "azimuth_deg": 75.0,
                    "elevation_deg": 0.0,
                    "radius_m": 0.25,
                }],
            }],
        }],
    }
    resolved = validate_recipe(recipe, base_dir=tmp_path)
    assert sofa_file.resolve().as_posix() in resolved["external_files"]
    tl_buf, _ = render_timeline(recipe, base_dir=tmp_path)
    assert tl_buf.channels == 2 and tl_buf.frames == mono_buf.frames

    # Reject binaural in 1-channel mono project
    mono_recipe = {**recipe, "project": {"sample_rate": SR, "channels": 1}}
    with pytest.raises(ValidationError):
        validate_recipe(mono_recipe, base_dir=tmp_path)

    # Reject bad effect params in direct effect chain
    with pytest.raises(ValidationError):
        apply_effect_chain(out_buf, [{"type": "binaural", "sofa_path": str(sofa_file), "azimuth_deg": True}])


def test_detachable_vst3_plugin_host_and_timeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify detachable VST3 discovery, parameter inspection, processing, CLI, and timeline integration using a mock host."""
    import types
    import audio_engine.plugins as pl_mod
    from audio_engine.model import AudioBuffer, ValidationError
    from audio_engine.timeline import render_timeline, validate_recipe

    pdir = tmp_path / "local_plugins"
    pdir.mkdir()
    fake_vst = pdir / "DemoSpatializer.vst3"
    fake_vst.write_bytes(b"SYNTHETIC_VST3_BINARY")

    class _FakeParam:
        def __init__(self, val: Any, prange: Any, valid: list[Any] | None = None) -> None:
            self.raw_value = 0.5
            self.range = prange
            self.valid_values = valid or []
            self._val = val

    class _FakePlugin:
        def __init__(self, path: str) -> None:
            self.name = Path(path).stem
            self._p_mode = _FakeParam("Center", (None, None, None), ["Left", "Center", "Right"])
            self._p_gain = _FakeParam(1.0, (0.0, 2.0, None), [])
            self._p_active = _FakeParam(True, (False, True, 1), [False, True])
            self.parameters = {"mode": self._p_mode, "gain": self._p_gain, "active": self._p_active}
            self.mode = "Center"
            self.gain = 1.0
            self.active = True
            self.warmup_calls = 0

        def reset(self) -> None:
            self.warmup_calls = 0

        def __call__(self, arr: np.ndarray, sample_rate: float, reset: bool = True) -> np.ndarray:
            out = arr.astype(np.float32).copy() * float(self.gain)
            if not self.active:
                return arr.astype(np.float32).copy()
            if out.shape[0] == 2 and self.mode == "Left":
                out[1] *= 0.1
            elif out.shape[0] == 2 and self.mode == "Right":
                out[0] *= 0.1
            return out

    fake_pb = types.SimpleNamespace(__version__="0.9-mock", load_plugin=lambda p: _FakePlugin(p))
    monkeypatch.setattr(pl_mod, "_require_pedalboard", lambda: fake_pb)
    monkeypatch.setenv(pl_mod.PLUGIN_DIRS_ENV, str(pdir))

    # Discovery & name resolution without explicit path
    found = pl_mod.discover_vst3_plugins(include_system_dirs=False)
    assert any(item["name"] == "DemoSpatializer" for item in found)
    assert pl_mod.resolve_vst3_plugin_path("DemoSpatializer", include_system_dirs=False) == fake_vst.resolve()

    # Parameter inspection
    info = pl_mod.inspect_vst3_plugin("DemoSpatializer", include_system_dirs=False)
    assert info["plugin_name"] == "DemoSpatializer"
    assert info["parameter_count"] == 3
    assert info["parameters"]["mode"]["valid_values"] == ["Left", "Center", "Right"]

    # Audio processing (mono -> stereo promotion, headroom input/output gain, tail trimming)
    mono = AudioBuffer(np.full((480, 1), 0.25, dtype=np.float32), SR)
    out_buf, meta = pl_mod.apply_vst3_plugin(
        mono,
        plugin="DemoSpatializer",
        params={"mode": "Left", "gain": 1.5, "active": True},
        input_gain_db=-6.0,
        output_gain_db=6.0,
        warmup_s=0.01,
        tail_s=0.01,
        preserve_length=True,
        force_stereo=True,
        include_system_dirs=False,
    )
    assert out_buf.channels == 2 and out_buf.frames == mono.frames
    assert meta["applied_params"]["active"] is True
    assert float(np.mean(out_buf.samples[:, 0])) > 5.0 * float(np.mean(out_buf.samples[:, 1]))

    # Validation errors: unknown param, bool on numeric param, missing plugin
    with pytest.raises(ValidationError):
        pl_mod.apply_vst3_plugin(mono, plugin="DemoSpatializer", params={"nonexistent": 1.0}, include_system_dirs=False)
    with pytest.raises(ValidationError):
        pl_mod.apply_vst3_plugin(mono, plugin="DemoSpatializer", params={"gain": True}, include_system_dirs=False)
    with pytest.raises(ValidationError):
        pl_mod.resolve_vst3_plugin_path("MissingPluginXYZ", include_system_dirs=False)

    # Timeline recipe validation & rendering with detachable vst3 effect
    src_wav = tmp_path / "src.wav"
    sf.write(str(src_wav), mono.samples, SR, subtype="FLOAT")
    recipe = {
        "schema_version": 1,
        "project": {"sample_rate": SR, "channels": 2, "mono_to_stereo": "duplicate"},
        "sources": {"s": {"path": str(src_wav)}},
        "tracks": [{
            "id": "fx_track",
            "clips": [{
                "source": "s",
                "at_s": 0.0,
                "effects": [{
                    "type": "vst3",
                    "plugin": "DemoSpatializer",
                    "params": {"mode": "Right", "gain": 1.0, "active": True},
                    "input_gain_db": -6.0,
                    "output_gain_db": 6.0,
                    "warmup_s": 0.01,
                    "include_system_dirs": False,
                }],
            }],
        }],
    }
    res_rec = validate_recipe(recipe, base_dir=tmp_path)
    assert res_rec["tracks"][0]["clips"][0]["effects"][0]["plugin"] == fake_vst.resolve().as_posix()
    tl_buf, _ = render_timeline(recipe, base_dir=tmp_path)
    assert tl_buf.channels == 2 and tl_buf.frames == mono.frames
    assert float(np.mean(tl_buf.samples[:, 1])) > 5.0 * float(np.mean(tl_buf.samples[:, 0]))
