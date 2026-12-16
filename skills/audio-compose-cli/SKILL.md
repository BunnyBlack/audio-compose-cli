---
name: audio-compose-cli
description: Use when inspecting, splitting, cleaning, tone-matching, compressing, limiting, spatializing, mixing multitrack timelines, generating acoustic diagnostic sheets, or muxing/aligning audio with video deterministically via CLI without a DAW GUI.
---

# Audio Compose CLI（无 DAW 确定性音频编辑、多轨编排与质检技能）

面向 AI Agent 直接驱动的**纯确定性音频处理 CLI + Skill**，无需 Adobe Audition / Reaper / Audacity 等重型 GUI。内部全程采用 **float32 缓冲 + float64 滤波/混音/分析**，配合 **2×2 声学诊断四宫格图 + 严格 JSON 指标 + 磁盘回读与 QA 闸门**，支持 Agent 在 **1–3 轮内闭环完成专业级音频编辑与多轨合成**。

- **主 CLI 脚本**：[scripts/audio_compose.py](scripts/audio_compose.py)（安装后可直接使用 `audio-compose` 命令）
- **完整参数、配方与排错手册**：[references/parameters-and-recipes.md](references/parameters-and-recipes.md)

---

## 模块总览

| 命令组 | 子命令 | 典型用途 |
| --- | --- | --- |
| **诊断与验收** | `doctor` / `inspect` (`--stream`) / `analyze frames` / `analyze seam` / `verify` / `visualize sheet` | 环境与 FFmpeg 滤镜体检；全量测 RMS/LUFS/真峰值/短时响度（LUFS-M/S/LRA）/逐声道频带/ILD/ITD/分频段相关性与局部单声道折叠损失，或 `--stream` 低内存流式扫描；逐窗 JSONL 时间序列分析；拼接/自循环接缝诊断；QA 硬闸门验收；生成 2×2 声学诊断图 |
| **样本级剪辑** | `edit trim` / `export-ranges` / `trim-silence` / `split` / `split-silence` / `fade` / `pad` / `gain` / `concat` / `resample` | 有界 I/O 精密裁切与批量帧区间导出、静音切段、等功率或相关性自适应（`--curve adaptive`）交叉淡化拼接、全局或平滑渐变局部增益（`--fade-ms`）、SoXR 高质量显式重采样 |
| **多轨工程** | `timeline validate` / `preview` / `render`、`mix overlay` | 声明式 JSON/YAML 多轨时间轴（偏移、裁切、无缝交叉淡化循环 `loop_crossfade_s`、轨道/片段效果链与触发审计日志、通用参数曲线自动化、多轨外部侧链避让 `ducking` 与频段级外部侧链动态均衡 `sidechain_dynamic_eq`、严格参数校验、母带与 QA 闸门） |
| **音色与声学对齐** | `tone highpass` / `lowpass` / `eq` / `dynamic-eq` / `sidechain-dynamic-eq` / `fingerprint` / `match-eq` | 巴特沃斯高/低通、RBJ 参数均衡、自触发与外部侧链动态均衡（均支持 `--channels both/left/right/mid/side`）、提取平滑频谱指纹、线性相位 Match EQ 对齐不同录音设备的宏观频响 |
| **修复净化** | `restore denoise` / `deess` / `declick` | STFT 频谱门控降噪（支持高频保护 `protect-above-hz` 与立体声联动 `--stereo-linked`）、分频立体声联动动态去齿音（支持 `--attack-ms` / `--release-ms`）、孤立点击/断裂局部插值修复（区外逐样本不变，可选 `--diff-out` 差值试听） |
| **动态控制** | `dynamics normalize` / `match-rms` / `compress` / `limit` | LUFS/RMS 电平对齐（`match-rms` 支持 `--active-threshold-db` 活动区门限与 `--channel all/left/right/max`）、立体声联动软拐点压缩、4× 过采样前瞻真峰值限制器 |
| **立体声与双耳** | `stereo swap` / `balance` / `pan` / `width` / `ild` / `itd` / `binaural` | 声道互换、独立微调、等功率声像、中侧宽度、能量守恒 ILD、亚采样精确 ITD 延迟与外部 SOFA HRTF 双耳卷积（`sofalizer`） |
| **可选外部插件** | `plugin list` / `inspect` / `apply` | 可选可拆卸 VST3 离线宿主（`pip install "audio-compose-cli[vst3]"`），自动扫描本地 gitignored `plugins/`、`AUDIO_COMPOSE_PLUGIN_DIRS` 或系统 VST3 目录，支持参数查询与确定性离线渲染 |
| **时间与音高** | `time stretch` / `pitch` | 调用 FFmpeg Rubber Band 做无机械感微幅变速/变调；`--channels auto` 在高分离度立体声（`\|ILD\| ≥ 12 dB`）自动切 `apart` 避免 Mid/Side 跨声道串音，常规立体声保留 `together` |
| **事件提取** | `events silence` / `onset` / `clicks` | 导出静音区间、瞬态起音时间戳（含左右声道主导方向）或孤立点击/断点候选区，支持 JSON/CSV 供下游自动化或 `restore declick --regions` 精确修复 |
| **音画封装** | `media extract` / `mux` / `still-video` | 从视频抽无损音轨、带时间偏移音画混流、静态封面 + 音频 + 章节打包 MP4 |

---

## 硬规则与安全边界（调用前必读）

1. **绝不覆盖输入文件，所有中间产物写入 `temp/<job>/`**：每次迭代都从原始干净素材重算，不把反复有损压缩后的中间文件再喂回下一轮。
2. **禁止静默降采样、静默转单声道、静默削波**：
   - 多文件采样率不一致默认报错，必须显式传 `--allow-resample`（或 `project.allow_resample: true`）走 SoXR 重采样；
   - 整数 PCM（`PCM_16`/`PCM_24`）输出遇到峰值 `> 1.0` 会直接拒绝写入，必须先降增益或挂 `dynamics limit`；
   - 中间多步加工一律优先用 `--subtype FLOAT`（32-bit float WAV），最终交付再按需转 `PCM_24` / `FLAC` / `AAC`。
3. **保护立体声与双耳空间关系**：
   - `compress`、`limit`、`deess` 默认全立体声联动，严禁左右声道独立动态处理；
   - `match-eq` 对左右声道施加完全相同的对称线性相位 FIR，不破坏原有 ILD/ITD；
   - **不要无故做全局 `lowpass`**——若只需要压刺耳齿音，优先用 `restore deess` 或窄带 `tone eq`，保留 8–16 kHz 空气感与微瞬态。
4. **严格区分样本峰值（dBFS）与真峰值（dBTP）**：高频信号可能出现样本峰值 `-3 dBFS` 但真峰值接近 `0 dBTP` 的样本间过载；正式交付务必通过 `--max-true-peak -1.0 --max-clipped 0`（可选 `--ffmpeg-tp-check` 交叉复核）。
5. **诚实汇报听感边界**：JSON 指标与四宫格图可验证响度、削波、频带分布、底噪和左右方位，但 Agent 无法代替人耳做主观听感终审；交付时须明确提示用户戴耳机试听关键节点。
6. **独立性与通用性维护红线**：维护与迭代本工具时，**严禁引入任何真实项目/下游仓库依赖、私有本地路径、专属模型服务耦合、二进制媒体资产或特定业务描述**；必须始终保持库的完全独立性、自包含可运行与领域中立通用性，具体业务预设与封装一律留在下游调用方仓库中。

---

## 标准 3 轮闭环工作流

### 第 1 轮：环境检查 + 体检素材 + 视觉诊断

```bash
audio-compose doctor
audio-compose inspect --input temp/<job>/raw.wav --json-out temp/<job>/raw.json
audio-compose visualize sheet --input temp/<job>/raw.wav --out temp/<job>/raw_sheet.png
```

读取 `raw.json` 与 `raw_sheet.png`（四宫格）：
- **左上（1. Waveform）**：L/R 最小最大值包络、红色削波标记、紫色静音区；
- **右上（2. Spectrogram）**：固定 `-90 ~ 0 dBFS` 对数频谱图，一眼识别底噪带、齿音尖峰、房间混响或高频截断；
- **左下（3. Loudness）**：250ms 短时 RMS/Peak 曲线与综合 LUFS 线；
- **右下（4. Stereo）**：逐窗 ILD（`+dB` 偏左，`-dB` 偏右）与 L/R 相关性曲线。

### 第 2 轮：编写多轨配方 JSON → 校验 → 预览

编写 `temp/<job>/session.json`（格式见 [references/parameters-and-recipes.md](references/parameters-and-recipes.md)），执行校验并产出试听音频与四宫格预览图：

```bash
audio-compose timeline validate --recipe temp/<job>/session.json
audio-compose timeline preview \
  --recipe temp/<job>/session.json \
  --out temp/<job>/round1_sheet.png \
  --audio-out temp/<job>/round1.wav \
  --json-out temp/<job>/round1.json
```

核对 `round1.json` 的 `metrics.before` / `metrics.after`、`warnings` 与 `round1_sheet.png`，针对性调整参数（降噪强度、Match EQ 强度、压限阈值、自动化包络或交叉淡化时长）。

### 第 3 轮：重放已确认配方 → 最终渲染 + QA 硬闸门验收

```bash
audio-compose timeline render \
  --recipe temp/<job>/round1.json \
  --out temp/<job>/final.wav \
  --subtype PCM_24 \
  --dither tpdf \
  --max-true-peak -1.0 \
  --max-clipped 0 \
  --ffmpeg-tp-check

audio-compose verify --input temp/<job>/final.wav --recipe temp/<job>/round1.json --ffmpeg-tp-check
```

若需要输出带封面的试听视频或事件时间戳：

```bash
audio-compose media still-video \
  --image temp/<job>/cover.png \
  --audio temp/<job>/final.wav \
  --chapters temp/<job>/chapters.json \
  --out temp/<job>/final.mp4
```

---

## 退出码与输出契约

- stdout 严格输出单个 JSON 对象（无 `NaN`/`Infinity`）；
- `0`：成功（`status: "ok"`）；
- `1`：参数校验、依赖缺失、解码/写入或回读校验失败（`status: "error"`，自动回滚本次写入的文件）；
- `2`：QA 质量闸门未通过（`status: "quality_gate_failed"`，附 `violations` 与可执行修复建议 `suggest`）。
