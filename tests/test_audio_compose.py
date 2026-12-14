"""Synthetic regression and FFmpeg integration test suite for audio-compose-cli."""

from __future__ import annotations

import json
import math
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



