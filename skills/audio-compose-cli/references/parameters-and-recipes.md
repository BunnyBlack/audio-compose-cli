# Parameters, Recipes, Acoustic Conventions & Troubleshooting

Reference manual for `audio-compose-cli` (`v0.1.0`).

---

## 1. Acoustic & Coordinate Conventions

| Metric / Term | Exact Definition | Interpretation |
| --- | --- | --- |
| **Buffer layout** | `(frames, channels)` contiguous `float32`; `1.0 = 0 dBFS` | Accumulators, SOS filters, FFT, cross-correlation run in `float64` |
| **ILD (`ild_db`)** | `20 * log10(RMS_L / RMS_R)` | **Positive (`+dB`) = Left louder**; Negative (`-dB`) = Right louder |
| **ITD (`itd_ms`)** | `t_right - t_left` via GCC-PHAT | **Positive (`+ms`) = Right delayed (perceived source on Left)**; `null` when correlation confidence `< 0.20` |
| **Pan (`--pan`)** | `[-1.0, +1.0]` | `-1.0 = full Left`, `0.0 = Center`, `+1.0 = full Right` |
| **Sample Peak** | `20 * log10(max(abs(x)))` | Discrete sample amplitude peak in `dBFS` |
| **True Peak** | 4× polyphase oversampled peak (optionally cross-checked with FFmpeg `ebur128`) | Inter-sample peak in `dBTP`; always verify `<= -1.0 dBTP` before lossy encoding |
| **Integrated LUFS** | ITU-R BS.1770-4 via `pyloudnorm` | Returns `null` (with `lufs_note`) for digital silence or clips shorter than `0.40s` |
| **Local Edit Invariant** | `changed_samples_outside_edit_region == 0` | Enforced on local float WAV edits (e.g., `edit gain --start-s ... --end-s ...`) |

---

## 2. Declarative JSON v1 Timeline Recipe (`timeline validate / preview / render`)

Top-level keys (unknown keys raise exit code `1`):

```json
{
  "schema_version": 1,
  "project": {
    "sample_rate": 48000,
    "channels": 2,
    "allow_resample": false,
    "mono_to_stereo": "duplicate"
  },
  "sources": {
    "main_take": { "path": "temp/work/main.wav" },
    "bed": { "path": "temp/work/room_tone.wav" }
  },
  "tracks": [
    {
      "id": "primary",
      "gain_db": 0.0,
      "mute": false,
      "pan": null,
      "clips": [
        {
          "source": "main_take",
          "at_s": 0.5,
          "in_s": 0.0,
          "out_s": 10.0,
          "fade_in_s": 0.05,
          "fade_out_s": 0.20,
          "fade_curve": "equal_power",
          "gain_db": 0.0,
          "effects": []
        }
      ],
      "effects": [
        { "type": "highpass", "cutoff_hz": 35.0, "order": 4 },
        { "type": "eq", "frequency_hz": 220.0, "gain_db": 1.5, "q": 1.0, "filter_type": "peaking" }
      ],
      "automation": [
        { "at_s": 0.0, "gain_db": 0.0 },
        { "at_s": 9.5, "gain_db": 0.0 },
        { "at_s": 10.5, "gain_db": -6.0 }
      ]
    },
    {
      "id": "room_tone",
      "gain_db": -12.0,
      "clips": [
        {
          "source": "bed",
          "at_s": 0.0,
          "loop_to_s": 10.5,
          "fade_in_s": 0.5,
          "fade_out_s": 1.0
        }
      ]
    }
  ],
  "master": {
    "effects": [
      { "type": "compress", "threshold_db": -22.0, "ratio": 2.5, "knee_db": 6.0, "makeup_db": 1.0 },
      { "type": "limit", "ceiling_dbtp": -1.5, "lookahead_ms": 5.0, "release_ms": 60.0 }
    ],
    "format": "wav",
    "subtype": "FLOAT",
    "bitrate": "256k",
    "dither": "none",
    "seed": 0
  },
  "qa": {
    "max_true_peak_dbtp": -1.0,
    "max_clipped_samples": 0,
    "require_finite": true,
    "min_lufs": null,
    "max_lufs": null,
    "min_ild_db": null,
    "max_ild_db": null
  },
  "chapters": [
    { "start_s": 0.0, "title": "Intro" }
  ]
}
```

### Processing Order (Guaranteed)
1. Source decoding (and optional explicit resampling / mono-to-stereo mapping)
2. Clip trim (`[in_s, out_s)`) and optional tiling (`loop_to_s`)
3. Per-clip `effects` → `gain_db` → `fade_in_s` / `fade_out_s`
4. Per-track summation in `float64`
5. Per-track `effects` → `pan` → linear-in-dB `automation` → track `gain_db`
6. Master bus summation in `float64` (no implicit track-count division or auto-normalization)
7. `master.effects` chain
8. Disk write → readback audit → SHA-256 verification → QA gate check

### Supported Effect Types in Recipes
`gain`, `highpass`, `lowpass`, `eq`, `match_eq`, `denoise`, `deess`, `compress`, `limit`, `normalize`, `match_rms`, `swap`, `balance`, `pan`, `width`, `ild`, `itd`, `time`.

---

## 3. Multi-Source Timbre Alignment Pattern (Preventing Acoustic Seams)

When blending clips recorded on different microphones or rooms:
1. Extract a reference fingerprint from the cleanest target recording:
   `audio-compose tone fingerprint --input ref.wav --out ref_fp.json`
2. Denoise noisy secondary takes with upper-band air protection:
   `audio-compose restore denoise --input alt.wav --prop-decrease 0.65 --protect-above-hz 10000 --out alt_clean.wav`
3. Align macro spectral contour with regularized linear-phase Match EQ (preserves stereo ILD/ITD):
   `audio-compose tone match-eq --input alt_clean.wav --reference ref_fp.json --strength 0.70 --max-gain-db 6.0 --out alt_matched.wav`
4. Match loudness (`dynamics match-rms` or `dynamics normalize`), lay a single continuous low-level room-tone bed across the full timeline, and place source transitions at natural pauses or equal-power crossfades (`edit concat --crossfade-s ...`).

---

## 4. Per-Command Flag Inventory & Optional Backends

### Common Output Flags (shared by single-track transforms, `mix overlay`, and `timeline`)
- `--out <path>` (required), `--json-out <path>` (default `<out>.json`), `--subtype {FLOAT,PCM_24,PCM_16,PCM_32}`, `--bitrate <str>` (default `256k`), `--dither {none,tpdf}`, `--seed <int>`, `--overwrite`, `--max-true-peak <dBTP>`, `--max-clipped <int>`, `--ffmpeg-tp-check`.
- On `timeline preview` / `timeline render`, `--subtype`, `--bitrate`, `--dither`, `--seed` default to `None` so recipe `master` values are preserved unless explicitly overridden (and merged overrides are saved into the emitted recipe JSON for exact replay).

### Command-Specific Flags
- `doctor`: no flags (works even when core audio packages are missing).
- `inspect`: `--input`, `--window-ms` (250), `--silence-db` (-54), `--ffmpeg-tp-check`, `--probe`, `--json-out`, `--overwrite`.
- `verify`: `--input`, `--recipe`, `--max-true-peak`, `--max-clipped`, `--min-lufs`, `--max-lufs`, `--min-ild`, `--max-ild`, `--ffmpeg-tp-check`.
- `visualize sheet`: `--input`, `--out`, `--json-out`, `--title`, `--width` (1600), `--height` (1000), `--overwrite`.
- `edit trim`: `--input`, `--start-s` (0), `--end-s` + common output flags.
- `edit trim-silence`: `--input`, `--threshold-db` (-50), `--keep-pad-s` (0.05), `--mode {both,start,end}` + common output flags.
- `edit split`: `--input`, `--at <s...>`, `--out-dir`, `--prefix`, `--ext` (`.wav`), `--subtype`, `--bitrate`, `--json-out`, `--overwrite`.
- `edit split-silence`: `--input`, `--threshold-db` (-50), `--min-silence-s` (0.30), `--keep-pad-s` (0.05), `--min-segment-s` (0.15), `--out-dir`, `--prefix`, `--ext`, `--subtype`, `--bitrate`, `--json-out`, `--overwrite`.
- `edit fade`: `--input`, `--fade-in-s` (0), `--fade-out-s` (0), `--curve {equal_power,linear,cosine}` + common output flags.
- `edit pad`: `--input`, `--before-s` (0), `--after-s` (0) + common output flags.
- `edit gain`: `--input`, `--gain-db`, `--start-s`, `--end-s` + common output flags.
- `edit concat`: `--inputs <p...>`, `--crossfade-s` (0), `--gap-s` (0), `--curve {equal_power,linear,cosine}`, `--sample-rate`, `--allow-resample` + common output flags.
- `edit resample`: `--input`, `--sample-rate`, `--quality {QQ,LQ,MQ,HQ,VHQ}` + common output flags.
- `timeline validate`: `--recipe`.
- `timeline preview`: `--recipe`, `--out <sheet.png>`, `--audio-out <preview.wav>` + common output flags.
- `timeline render`: `--recipe`, `--out <final.wav>`, `--sheet-out <optional.png>` + common output flags.
- `mix overlay`: `--base`, `--overlay`, `--at-s` (0), `--base-gain-db` (0), `--overlay-gain-db` (0), `--fade-in-s` (0), `--fade-out-s` (0), `--sample-rate`, `--allow-resample` + common output flags.
- `tone highpass` / `tone lowpass`: `--input`, `--cutoff-hz`, `--order` (4), `--zero-phase` + common output flags.
- `tone eq`: `--input`, `--frequency-hz`, `--gain-db`, `--q` (1.0), `--filter-type {peaking,lowshelf,highshelf}` + common output flags.
- `tone fingerprint`: `--input`, `--out`, `--bands-per-octave` (3), `--overwrite`.
- `tone match-eq`: `--input`, `--reference`, `--strength` (0.75), `--max-gain-db` (6.0), `--min-freq-hz` (60), `--max-freq-hz` (16000), `--fir-taps` (1025) + common output flags.
- `restore denoise`: `--input`, `--noise-clip`, `--noise-start-s`, `--noise-end-s`, `--prop-decrease` (0.70), `--threshold-sigma` (1.5), `--protect-above-hz` + common output flags.
- `restore deess`: `--input`, `--low-hz` (4500), `--high-hz` (9500), `--threshold-db` (-24), `--ratio` (4.0), `--max-reduction-db` (6.0) + common output flags.
- `dynamics normalize`: `--input`, `--target-lufs` (-23), `--peak-ceiling` (-1.0), `--no-clamp-peak` + common output flags.
- `dynamics match-rms`: `--input`, `--target-rms-dbfs`, `--peak-ceiling` (-1.0) + common output flags.
- `dynamics compress`: `--input`, `--threshold-db` (-20), `--ratio` (3.0), `--knee-db` (6.0), `--attack-ms` (10), `--release-ms` (120), `--makeup-db` (0) + common output flags.
- `dynamics limit`: `--input`, `--ceiling-dbtp` (-1.0), `--lookahead-ms` (5.0), `--release-ms` (60.0) + common output flags.
- `stereo swap`: `--input` + common output flags.
- `stereo balance`: `--input`, `--left-db` (0), `--right-db` (0) + common output flags.
- `stereo pan`: `--input`, `--pan`, `--law {constant_power,linear}` + common output flags.
- `stereo width`: `--input`, `--width` + common output flags.
- `stereo ild`: `--input`, `--ild-db`, `--mode {delta,target}`, `--no-preserve-energy` + common output flags.
- `stereo itd`: `--input`, `--itd-ms` + common output flags.
- `time stretch`: `--input`, `--tempo`, `--formant {preserved,shifted}`, `--channels {auto,apart,together}` (default `auto`: selects `apart` when stereo `|ILD| >= 12 dB` to prevent Mid/Side crosstalk bleed, otherwise `together`) + common output flags.
- `time pitch`: `--input`, `--semitones`, `--formant {preserved,shifted}`, `--channels {auto,apart,together}` (default `auto`) + common output flags.
- `events silence`: `--input`, `--threshold-db` (-50), `--min-silence-s` (0.25), `--out`, `--overwrite`.
- `events onset`: `--input`, `--hop-ms` (10), `--threshold-sigma` (2.0), `--min-gap-s` (0.12), `--min-level-db` (-55), `--out`, `--overwrite`.
- `media extract`: `--input`, `--out`, `--sample-rate`, `--subtype {FLOAT,PCM_24,PCM_16,PCM_32}`, `--overwrite`.
- `media mux`: `--video`, `--audio`, `--out`, `--offset-s` (0), `--audio-codec` (`aac`), `--audio-bitrate` (`256k`), `--shortest`, `--overwrite`.
- `media still-video`: `--image`, `--audio`, `--out`, `--fps` (24), `--audio-codec` (`aac`), `--audio-bitrate` (`256k`), `--chapters`, `--overwrite`.

### Optional Backends & Feature Requirements
- **YAML recipes** (`.yaml` / `.yml`): install optional extra `pip install -e ".[yaml]"` (`PyYAML>=6.0.2`).
- **FFmpeg / FFprobe**: required for lossy codecs (MP3/M4A/AAC/Opus), `--ffmpeg-tp-check` (`ebur128` filter), `time stretch` / `time pitch` (`rubberband` filter), and `media *` commands (`libx264` + `aac` encoders for `still-video`). Run `audio-compose doctor` to verify filter support.

---

## 5. Troubleshooting

- **`Sample rate mismatch ... Pass --allow-resample`**: Mixed sample rates are refused by default to prevent accidental downsampling. Add `--allow-resample` or resample explicitly with `edit resample`.
- **`Refusing silent clipping for integer output PCM_24`**: Peak exceeds `1.0` (`0 dBFS`). Apply `dynamics limit --ceiling-dbtp -1.0` or lower gain before encoding to `PCM_24` / `PCM_16`.
- **`Output path already exists`**: Pass `--overwrite` to replace an existing output (inputs can never be overwritten).
- **Exit code `2` (`quality_gate_failed`)**: Read `violations` and `suggest` in the returned JSON, adjust gain/limiter/balance, and re-run from the original sources.
- **`integrated_lufs: null`**: Normal for digital silence or clips shorter than `0.40s` (BS.1770-4 gating block size); inspect `lufs_note` and `rms_dbfs`.
- **`itd_ms: null`**: Signal is mono, silent, uncorrelated noise, or periodic with low GCC-PHAT confidence (`itd_confidence < 0.20`).
