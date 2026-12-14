"""2x2 acoustic diagnostic sheet renderer using pure NumPy + SciPy + Pillow (zero matplotlib dependency)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import signal

from .analysis import analyze_buffer, detect_silence_intervals
from .model import AudioBuffer, EPS, linear_to_db

BG_COLOR = (18, 20, 26)
PANEL_BG = (26, 29, 38)
GRID_COLOR = (46, 51, 66)
TEXT_COLOR = (232, 236, 244)
MUTED_TEXT = (152, 160, 178)
LEFT_COLOR = (72, 196, 255)
RIGHT_COLOR = (255, 148, 92)
CLIP_COLOR = (255, 68, 88)
SILENCE_TINT = (48, 42, 68)
RMS_COLOR = (120, 232, 152)
PEAK_COLOR = (255, 212, 84)
ILD_COLOR = (180, 130, 255)
CORR_COLOR = (92, 224, 216)


def _inferno_lut() -> np.ndarray:
    """256x3 uint8 colormap approximating inferno for clear spectrogram legibility."""
    anchors_x = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    anchors_r = np.array([12, 87, 187, 249, 252])
    anchors_g = np.array([10, 16, 55, 142, 255])
    anchors_b = np.array([28, 110, 84, 9, 164])
    xs = np.linspace(0.0, 1.0, 256)
    r = np.interp(xs, anchors_x, anchors_r)
    g = np.interp(xs, anchors_x, anchors_g)
    b = np.interp(xs, anchors_x, anchors_b)
    return np.stack([r, g, b], axis=1).astype(np.uint8)


_LUT = _inferno_lut()


def _draw_panel_frame(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str, subtitle: str = "") -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=PANEL_BG, outline=GRID_COLOR, width=1)
    draw.text((x0 + 12, y0 + 8), title, fill=TEXT_COLOR)
    if subtitle:
        draw.text((x0 + 12, y0 + 24), subtitle, fill=MUTED_TEXT)
    return (x0 + 52, y0 + 44, x1 - 16, y1 - 26)


def _draw_waveform_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    buf: AudioBuffer,
    silences: list[dict[str, Any]],
) -> None:
    plot = _draw_panel_frame(
        draw,
        box,
        "1. Waveform (Min/Max Envelope + Clip/Silence)",
        f"L=Cyan  R=Orange  Red=Clip  Duration={buf.duration_s:.2f}s  SR={buf.sample_rate}Hz",
    )
    px0, py0, px1, py1 = plot
    pw = max(px1 - px0, 1)
    ph = max(py1 - py0, 1)

    # Silence shading
    if buf.frames > 0:
        for sil in silences:
            sx0 = px0 + int(sil["start_frame"] / buf.frames * pw)
            sx1 = px0 + int(sil["end_frame"] / buf.frames * pw)
            if sx1 > sx0:
                draw.rectangle([sx0, py0, sx1, py1], fill=SILENCE_TINT)

    # Grid lines
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = int(py0 + frac * ph)
        draw.line([(px0, yy), (px1, yy)], fill=GRID_COLOR, width=1)

    if buf.frames == 0:
        return

    ch = buf.channels
    colors = [LEFT_COLOR, RIGHT_COLOR]
    for c in range(min(ch, 2)):
        sub_h = ph // min(ch, 2)
        cy = py0 + c * sub_h + sub_h // 2
        amp_h = max(sub_h // 2 - 4, 4)
        data = buf.samples[:, c]
        edges = np.linspace(0, buf.frames, pw + 1, dtype=np.int64)
        for i in range(pw):
            a, b = int(edges[i]), int(edges[i + 1])
            if b <= a:
                b = min(a + 1, buf.frames)
            seg = data[a:b]
            vmin = float(np.min(seg))
            vmax = float(np.max(seg))
            y_top = int(cy - max(-1.0, min(1.0, vmax)) * amp_h)
            y_bot = int(cy - max(-1.0, min(1.0, vmin)) * amp_h)
            col = CLIP_COLOR if (abs(vmin) >= 0.999 or abs(vmax) >= 0.999) else colors[c]
            draw.line([(px0 + i, y_top), (px0 + i, y_bot)], fill=col, width=1)
        draw.text((px0 - 42, cy - 6), f"Ch{c+1}", fill=colors[c])


def _draw_spectrogram_panel(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    buf: AudioBuffer,
) -> None:
    nyq = buf.sample_rate * 0.5
    plot = _draw_panel_frame(
        draw,
        box,
        "2. Log-Frequency Spectrogram (-90 to 0 dBFS)",
        f"Range: 30 Hz - {int(nyq)} Hz  (Fixed scale for before/after comparison)",
    )
    px0, py0, px1, py1 = plot
    pw = max(px1 - px0, 1)
    ph = max(py1 - py0, 1)
    if buf.frames < 128:
        draw.text((px0 + 10, py0 + 10), "Audio too short for spectrogram", fill=MUTED_TEXT)
        return

    x64 = buf.samples.astype(np.float64)
    nperseg = min(2048, buf.frames)
    hop = max(nperseg // 4, buf.frames // max(pw * 2, 1))
    noverlap = max(0, nperseg - min(hop, nperseg - 1))
    pow_acc: np.ndarray | None = None
    freqs: np.ndarray | None = None
    for c in range(buf.channels):
        f_c, _, z_c = signal.stft(x64[:, c], fs=buf.sample_rate, nperseg=nperseg, noverlap=noverlap)
        freqs = f_c
        p_c = np.abs(z_c) ** 2
        pow_acc = p_c if pow_acc is None else (pow_acc + p_c)
    assert freqs is not None and pow_acc is not None
    mag_db = 10.0 * np.log10(np.maximum(pow_acc / float(buf.channels), 1e-24))

    # Map linear STFT bins onto log-spaced Y pixels (top = nyq, bottom = 30 Hz)
    log_freqs = np.geomspace(30.0, nyq, ph)[::-1]
    bin_idx = np.clip(np.searchsorted(freqs, log_freqs), 0, freqs.size - 1)
    spec_log = mag_db[bin_idx, :]

    # Normalize fixed range [-90, 0] dB -> [0, 255]
    norm = np.clip((spec_log + 90.0) / 90.0, 0.0, 1.0)
    rgb = _LUT[(norm * 255.0).astype(np.uint8)]
    spec_img = Image.fromarray(rgb, mode="RGB").resize((pw, ph), Image.Resampling.BILINEAR)
    img.paste(spec_img, (px0, py0))

    # Frequency axis ticks
    for f_tick in (100, 300, 1000, 4000, 8000, 16000):
        if f_tick < nyq:
            frac = 1.0 - (math.log(f_tick / 30.0) / math.log(nyq / 30.0))
            yy = int(py0 + frac * ph)
            draw.line([(px0, yy), (px1, yy)], fill=(80, 85, 100), width=1)
            label = f"{f_tick // 1000}k" if f_tick >= 1000 else str(f_tick)
            draw.text((px0 - 38, yy - 6), label, fill=MUTED_TEXT)


def _draw_loudness_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    buf: AudioBuffer,
    metrics: dict[str, Any],
) -> None:
    lufs = metrics.get("integrated_lufs")
    tp = metrics.get("true_peak_dbtp")
    lufs_str = f"{lufs:.1f} LUFS" if lufs is not None else "N/A"
    tp_str = f"{tp:.1f} dBTP" if tp is not None else "N/A"
    plot = _draw_panel_frame(
        draw,
        box,
        "3. Short-Term Loudness & Peak (250 ms Windows)",
        f"Green=RMS  Yellow=Peak  Integrated={lufs_str}  TruePeak={tp_str}",
    )
    px0, py0, px1, py1 = plot
    pw = max(px1 - px0, 1)
    ph = max(py1 - py0, 1)
    db_min, db_max = -72.0, 0.0

    def _y(db: float) -> int:
        clamped = max(db_min, min(db_max, db))
        return int(py0 + (db_max - clamped) / (db_max - db_min) * ph)

    for tick in (-60, -48, -36, -24, -12, -3):
        yy = _y(float(tick))
        draw.line([(px0, yy), (px1, yy)], fill=GRID_COLOR, width=1)
        draw.text((px0 - 40, yy - 6), f"{tick}dB", fill=MUTED_TEXT)

    if buf.frames == 0:
        return
    win = max(int(round(0.25 * buf.sample_rate)), 32)
    n_w = max(1, int(math.ceil(buf.frames / win)))
    x64 = buf.samples.astype(np.float64)
    rms_pts: list[tuple[int, int]] = []
    pk_pts: list[tuple[int, int]] = []
    for i in range(n_w):
        s0 = i * win
        s1 = min(buf.frames, s0 + win)
        seg = x64[s0:s1]
        r_val = linear_to_db(float(np.sqrt(np.mean(seg ** 2))), floor_db=db_min)
        p_val = linear_to_db(float(np.max(np.abs(seg))), floor_db=db_min)
        r_db = db_min if r_val is None else r_val
        p_db = db_min if p_val is None else p_val
        xx = px0 + int((i + 0.5) / n_w * pw)
        rms_pts.append((xx, _y(r_db)))
        pk_pts.append((xx, _y(p_db)))

    if len(pk_pts) >= 2:
        draw.line(pk_pts, fill=PEAK_COLOR, width=2)
        draw.line(rms_pts, fill=RMS_COLOR, width=2)
    elif pk_pts:
        draw.ellipse([pk_pts[0][0] - 2, pk_pts[0][1] - 2, pk_pts[0][0] + 2, pk_pts[0][1] + 2], fill=PEAK_COLOR)

    if lufs is not None:
        yl = _y(float(lufs))
        draw.line([(px0, yl), (px1, yl)], fill=(120, 232, 152), width=1)


def _draw_stereo_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    buf: AudioBuffer,
    metrics: dict[str, Any],
) -> None:
    st = metrics.get("stereo") or {}
    ild = st.get("ild_db")
    itd = st.get("itd_ms")
    corr = st.get("correlation")
    sub = (
        f"Purple=ILD (+L/-R, {ild:+.1f}dB)  Teal=Corr ({corr:+.2f})  ITD={itd}ms"
        if (buf.channels == 2 and ild is not None and corr is not None)
        else f"Channels={buf.channels} (Stereo ILD/ITD requires 2 channels)"
    )
    plot = _draw_panel_frame(draw, box, "4. Stereo Balance (ILD dB) & Correlation", sub)
    px0, py0, px1, py1 = plot
    pw = max(px1 - px0, 1)
    ph = max(py1 - py0, 1)

    mid_y = py0 + ph // 2
    draw.line([(px0, mid_y), (px1, mid_y)], fill=(90, 96, 118), width=1)
    for tick in (-24, -12, 0, 12, 24):
        yy = int(py0 + (24.0 - tick) / 48.0 * ph)
        draw.line([(px0, yy), (px1, yy)], fill=GRID_COLOR, width=1)
        label = f"+{tick}" if tick > 0 else str(tick)
        draw.text((px0 - 38, yy - 6), label, fill=MUTED_TEXT)

    if buf.channels != 2 or buf.frames == 0:
        return

    win = max(int(round(0.25 * buf.sample_rate)), 32)
    n_w = max(1, int(math.ceil(buf.frames / win)))
    l64 = buf.samples[:, 0].astype(np.float64)
    r64 = buf.samples[:, 1].astype(np.float64)
    ild_pts: list[tuple[int, int]] = []
    corr_pts: list[tuple[int, int]] = []
    for i in range(n_w):
        s0 = i * win
        s1 = min(buf.frames, s0 + win)
        sl, sr_seg = l64[s0:s1], r64[s0:s1]
        rl = float(np.sqrt(np.mean(sl ** 2)))
        rr = float(np.sqrt(np.mean(sr_seg ** 2)))
        xx = px0 + int((i + 0.5) / n_w * pw)
        if rl > 1e-4 or rr > 1e-4:
            w_ild = max(-24.0, min(24.0, 20.0 * math.log10(max(rl, 1e-12) / max(rr, 1e-12))))
            ild_pts.append((xx, int(py0 + (24.0 - w_ild) / 48.0 * ph)))
        lc, rc = sl - np.mean(sl), sr_seg - np.mean(sr_seg)
        den = math.sqrt(float(np.sum(lc ** 2) * np.sum(rc ** 2)))
        if den > EPS:
            c_val = max(-1.0, min(1.0, float(np.sum(lc * rc) / den)))
            corr_pts.append((xx, int(py0 + (1.0 - c_val) / 2.0 * ph)))

    if len(corr_pts) >= 2:
        draw.line(corr_pts, fill=CORR_COLOR, width=2)
    if len(ild_pts) >= 2:
        draw.line(ild_pts, fill=ILD_COLOR, width=2)


def render_diagnostic_sheet(
    buf: AudioBuffer,
    out_path: Path | str,
    *,
    title: str = "audio-compose-cli Diagnostic Sheet",
    width: int = 1600,
    height: int = 1000,
) -> dict[str, Any]:
    """Render a 2x2 PNG diagnostic sheet (Waveform, Spectrogram, Loudness, Stereo ILD/Corr)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    metrics = analyze_buffer(buf, include_bands=True)
    silences = detect_silence_intervals(buf, threshold_db=-54.0, min_silence_s=0.25)

    img = Image.new("RGB", (width, height), BG_COLOR)
    draw = ImageDraw.Draw(img)
    draw.text((18, 12), title, fill=TEXT_COLOR)

    margin = 16
    top = 38
    half_w = (width - margin * 3) // 2
    half_h = (height - top - margin * 3) // 2

    b1 = (margin, top, margin + half_w, top + half_h)
    b2 = (margin * 2 + half_w, top, width - margin, top + half_h)
    b3 = (margin, top + half_h + margin, margin + half_w, height - margin)
    b4 = (margin * 2 + half_w, top + half_h + margin, width - margin, height - margin)

    _draw_waveform_panel(draw, b1, buf, silences)
    _draw_spectrogram_panel(img, draw, b2, buf)
    _draw_loudness_panel(draw, b3, buf, metrics)
    _draw_stereo_panel(draw, b4, buf, metrics)

    img.save(str(p), format="PNG")
    return {"path": p.as_posix(), "width": width, "height": height, "metrics": metrics}
