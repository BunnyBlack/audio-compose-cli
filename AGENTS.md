# Maintenance Rules (`audio-compose-cli`)

This repository is a **public, general-purpose `CLI + Skill`** for deterministic audio editing, multitrack composition, restoration, dynamics, stereo/binaural control, visual diagnostics, and audio-video alignment. Any contributor or AI Agent modifying this repository **MUST** obey the following boundaries:

## 1. Strict Independence, Generality & Zero Real-Project Dependencies

- **Zero real-project or downstream dependencies**: When maintaining or iterating on this repository, never introduce dependencies on any real/downstream project, sibling workspace, private service, bespoke model backend, or project-specific runtime/environment. This library must remain 100% standalone, self-contained, and independently testable.
- **No project-specific assets or media**: Never commit audio recordings, sound packs, voice samples, video clips, DAW project files, or binary media assets. Automated tests must synthesize test waveforms in memory or under gitignored `temp/` at runtime and clean them up afterward.
- **No downstream or private-project descriptions**: Never introduce downstream repository names, private local paths, creator/character/IP names, or bespoke business-workflow instructions into code, CLI help strings, `SKILL.md`, `references/`, or `README.md`.
- **Keep CLI interfaces domain-neutral**: Subcommands, flags, presets, recipes, and documentation examples must remain reusable across voiceover, podcast, foley, music, video post-production, and binaural/stereo sound design workflows.
- **Keep project-specific glue in downstream repos**: Any domain-specific presets, asset catalogs, or content pipelines belong strictly in downstream consumer repositories, never here.

## 2. Audio & Engineering Hygiene

- Text files use **UTF-8 (no BOM)** and **CRLF** line endings.
- Internal processing preserves full precision (`float32` buffers with `float64` accumulators/filters/analysis), never silently downsamples, never silently collapses stereo to mono, and never silently clips samples.
- Every CLI command emits exactly one valid JSON object on stdout (no `NaN` / `Infinity`), uses exit code `0` for success, `1` for validation/I/O/runtime error, and `2` for QA gate failure.
- Never overwrite input files; enforce distinct output paths and atomic rollback on write/audit failure.
- Preserve `changed_samples_outside_edit_region == 0` on local non-global float WAV edits and re-verify rendered audio from disk with SHA-256 hashes.
- Before committing, verify `git status` and `git diff` contain **only CLI code, Skill docs, tests, and repo metadata**—zero media files and zero downstream project references.
