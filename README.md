# audio-compose-cli

A lightweight, **DAW-free CLI + Agent Skill** for deterministic audio editing, multitrack timeline assembly, restoration, dynamics, stereo/binaural spatial control, visual diagnostics, and audio-video packaging — built for AI Agents to operate in a verifiable closed loop.

Edit single tracks or assemble declarative JSON/YAML multitrack sessions without opening a heavy GUI workstation. Every command emits one strict JSON object on stdout, preserves float32/float64 internal precision, never silently downsamples or overwrites inputs, re-reads rendered audio from disk to audit hashes and metrics, and renders a 2×2 PNG acoustic diagnostic sheet so vision-capable Agents can inspect waveforms, spectrograms, loudness, and stereo balance directly.

## Why CLI + Skill?

- **Zero heavy DAW dependencies**: Pure `NumPy + SciPy + SoundFile + pyloudnorm + SoXR + Pillow`, paired with system `FFmpeg / FFprobe` for container decoding/encoding, Rubber Band time/pitch transforms, and video muxing.
- **Deterministic & auditable**: Local float WAV edits enforce `changed_samples_outside_edit_region == 0`. Every render re-opens the output file from disk, validates format/duration/SHA-256, checks QA gates (true peak, clipping, LUFS, ILD), and rolls back atomically on failure.
- **Agent-native visual feedback loop**: `visualize sheet` and `timeline preview` render a 2×2 diagnostic PNG (min/max stereo waveform with clip/silence shading, fixed-scale log spectrogram, short-term RMS/peak loudness, and stereo ILD/correlation timeline).
- **Stereo & binaural safe by default**: Dynamics (compressor, limiter, de-esser) are stereo-linked, Match EQ uses symmetric linear-phase FIR across both channels, and no silent mono downmix or global low-pass is ever applied.

## Repository Layout

```text
audio-compose-cli/
├── pyproject.toml
├── skills/
│   └── audio-compose-cli/
│       ├── SKILL.md                                  # Standalone Agent Skill specification
│       ├── scripts/
│       │   ├── audio_compose.py                      # Self-contained CLI entrypoint
│       │   └── audio_engine/                         # Modular deterministic DSP & timeline engine
│       └── references/
│           └── parameters-and-recipes.md             # Full CLI flags, JSON recipe schema & QA rules
├── tests/test_audio_compose.py                       # Synthetic regression & FFmpeg integration suite
├── AGENTS.md
├── LICENSE
└── README.md
```

## Installation

### Option 1: Install as a CLI (`audio-compose`)

```bash
pip install -e .
# Optional: enable detachable local/system VST3 plugin hosting
pip install -e ".[vst3]"
audio-compose doctor
```

> **Optional Local VST3 Plugins**: The public repository ships no third-party `.vst3` binaries or `.sofa` datasets. To use local VST3 plugins offline, install `.[vst3]` and drop `.vst3` files/bundles into the gitignored `plugins/` directory (or point `AUDIO_COMPOSE_PLUGIN_DIRS` / `--plugin` at any installed `.vst3`). Inspect available plugins with `audio-compose plugin list` and `audio-compose plugin inspect --plugin <name>`.

### Option 2: Run directly as a Skill script

```bash
pip install "numpy>=1.26" "scipy>=1.13" "soundfile>=0.13" "pyloudnorm>=0.2" "soxr>=1.0" "Pillow>=10.0"
python -B skills/audio-compose-cli/scripts/audio_compose.py doctor
```

To use as an Agent Skill, copy or link `skills/audio-compose-cli/` into your agent's skills directory.

## Quick Start

### 1. Inspect audio metrics & generate a 2×2 visual diagnostic sheet

```bash
audio-compose inspect --input temp/work/take.wav --json-out temp/work/take.json
audio-compose visualize sheet --input temp/work/take.wav --out temp/work/take_sheet.png
```

### 2. Clean, match timbre, limit true peaks, or split by silence

```bash
audio-compose edit split-silence --input temp/work/raw.wav --threshold-db -50 --min-silence-s 0.30 --out-dir temp/work/clips
audio-compose restore denoise --input temp/work/raw.wav --prop-decrease 0.65 --protect-above-hz 10000 --out temp/work/clean.wav
audio-compose tone match-eq --input temp/work/b.wav --reference temp/work/a_ref.wav --strength 0.75 --max-gain-db 6 --out temp/work/b_matched.wav
audio-compose dynamics limit --input temp/work/mix.wav --ceiling-dbtp -1.0 --out temp/work/master.wav
```

### 3. Preview and render a declarative multitrack timeline

```bash
audio-compose timeline validate --recipe temp/work/session.json
audio-compose timeline preview --recipe temp/work/session.json --out temp/work/round1.png --audio-out temp/work/round1.wav
audio-compose timeline render --recipe temp/work/round1.json --out temp/work/final.wav --max-true-peak -1.0 --max-clipped 0
```

### 4. Export audio-video packages & onset timestamps

```bash
audio-compose events onset --input temp/work/final.wav --out temp/work/onsets.json
audio-compose media still-video --image temp/work/cover.png --audio temp/work/final.wav --chapters temp/work/chapters.json --out temp/work/final.mp4
```

## Exit Codes & JSON Contract

Every command prints exactly one strict JSON object on stdout (no `NaN` or `Infinity`):

- `0`: success (`status: "ok"`)
- `1`: validation, missing dependency, I/O, or readback audit error (`status: "error"`)
- `2`: quality gate failure (`status: "quality_gate_failed"`, includes `violations` and `suggest`)

See [skills/audio-compose-cli/SKILL.md](skills/audio-compose-cli/SKILL.md) and [skills/audio-compose-cli/references/parameters-and-recipes.md](skills/audio-compose-cli/references/parameters-and-recipes.md) for the complete 3-round Agent workflow, JSON recipe format, and acoustic verification rules.

## Tests

Run the synthetic test suite from the repository root:

```bash
python -B -m pytest -v
```

All test fixtures are synthesized at runtime under gitignored `temp/` and cleaned up automatically.

## Maintenance, Independence & Generality Policy

This repository ships **standalone CLI + Skill only** and **must strictly preserve its independence and domain-neutral generality across all future maintenance and iterations**:

- **Zero real-project or downstream dependencies**: Never couple this library to any real production project, external workspace, private local path, external repository, custom model service, or project-specific runtime/configuration. Every feature and test must remain 100% self-contained and runnable standalone.
- **Do not commit any audio, video, or image media assets** (tests must synthesize waveforms at runtime under gitignored `temp/`).
- **Do not introduce downstream project names, character/IP references, or bespoke business-workflow rules** into code, CLI flags, presets, `SKILL.md`, `references/`, or `README.md`. Keep project-specific wrappers and domain presets strictly in downstream consumer repositories.
- See [AGENTS.md](AGENTS.md) for the full maintenance checklist.

## License

MIT — see [LICENSE](LICENSE).
