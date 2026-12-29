# 智能座舱语音交互评测平台

**Intelligent Cockpit Voice Evaluation Pipeline**

一套面向智能汽车语音体验评测的离线自动化测试与数据分析流水线，完整覆盖：**测试用例设计（120 条）→ 本地 ASR 推理（OpenAI Whisper）→ 中文多口径指标计算 → 噪声同集对照与解码消融实验 → Label Studio 人工标注闭环 → 多 Sheet Excel、静态图表与极简交互看板输出**。

> **交互式评测看板**：下载后直接双击打开 [`reports/dashboard.html`](reports/dashboard.html)（零依赖、无需启动服务、支持部署至 GitHub Pages），即可查看 **6 步流程进度、核心指标、消融实验对比、模块与噪声曲线及 120 条可筛选明细**。
>
> **数据来源声明**：仓库内置的 120 条演示结果来自 **Windows SAPI 合成示例语音（`synthetic_tts`，0 条真人录音）**，噪声测试采用程序合成的 **粉红噪声（`synthetic_pink_noise`）**，所有明细行均记录数据来源字段。平台支持放入真人录音（`real_recording`）并自动优先执行。

---

## 核心实测结果

### 1. 基线表现（Whisper `small`，`beam=5`，N=120）

在 10 大车载场景（各 12 条，含 9 个干净模块 + 1 个 `SNR=10 dB` 噪声模块）上，基线严格 CER 为 **21.01%**。通过互斥六分类拆解发现：

- **38 / 120（31.7%）**：严格字面完全一致
- **31 / 120（25.8%）**：仅繁简字形差异（如 `关窗` → `關窗`，无听音错误）
- **5 / 120（4.2%）**：仅数字/百分比格式差异（如 `两度` → `2度`）
- **46 / 120（38.3%）**：剥离格式差异后仍存在真实识别差异

剥离格式差异后，**业务等价 CER 为 6.41%**（业务等价完全匹配率 **61.7%**），基线单句识别耗时 **P95 = 1.44s**。

![各模块 CER/WER 表现](reports/figures/01_module_cer_wer.png)

### 2. 解码参数与提示词消融实验（同集 N=120）

针对基线暴露的繁简输出与车载垂域词误识问题，在同一批 120 条样本、RTX 5060 GPU 上对比 4 组配置：

| 实验配置 | 严格 CER ↓ | 数字归一 CER ↓ | 业务等价 CER ↓ | 严格全对率 ↑ | 业务全对率 ↑ | 纯繁简差 | 真实差 | 平均耗时\* | P95 耗时\* |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 基线\*（`beam=5`, 无 prompt） | 21.01% | 19.22% | 6.41% | 31.7% (38) | 61.7% (74) | 31 | 46 | 0.85s | 1.44s |
| 贪心解码（`beam=1`, 无 prompt） | 24.87% | 23.10% | 8.09% | 25.0% (30) | 58.3% (70) | 35 | 50 | **0.28s** | **0.39s** |
| 简体引导 Prompt（`beam=5`） | 8.74% | 6.75% | 6.75% | 55.8% (67) | 60.0% (72) | **0** | 48 | 0.43s | 0.62s |
| **简体+车载热词 Prompt（`beam=5`）** | **7.82%** | **5.73%** | **5.73%** | **62.5% (75)** | **66.7% (80)** | **0** | **40** | 0.43s | 0.60s |

> \* 基线耗时引自历史批次 `results/run_details.csv`（可能受当时笔记本电源策略/GPU 频率影响）；其余 3 组在同一进程 GPU 预热后连续测得，反映 `beam=1` 与 `beam=5` 约 **1.54×** 的延迟权衡。

![Whisper 解码参数与提示词消融实验](reports/figures/08_decoding_ablation.png)

- **简体引导收益**：仅加入简体中文输出引导 Prompt，纯繁简差异从 **31 条降至 0 条**，严格 CER 由 **21.01% → 8.74%**。
- **热词正负权衡**：叠加车载高频热词后，业务等价 CER 降至 **5.73%**、严格全对率翻倍至 **62.5%**；净修复 **9 条**典型用例（如 `遮阳连→遮阳帘`、`高度掉到60%→高度调到60%`、`拦牙钥匙→蓝牙钥匙`、`到航/岛航→导航`、10dB 噪声 `觀光→关窗`），但也引入 **3 条**轻微回退（`急救电话→极就电话`、`他的→它的`、`把副驾的车窗关上→请把副驾的车窗关上`），直观展示了 Prompt 偏置的工程边界。

### 3. 噪声环境同集对照（12 条固定用例 × 5 档 SNR）

| 噪声条件 | 严格 CER | 业务等价 CER | 严格全对率 | 较干净基线变化 |
| --- | :---: | :---: | :---: | :---: |
| 干净语音（基线） | 21.3% | 7.4% | 33.3% | — |
| SNR = 20 dB | 16.7% | 8.3% | 33.3% | -4.6 pct |
| SNR = 10 dB | 29.6% | 24.1% | 25.0% | +8.3 pct |
| SNR = 5 dB | 52.8% | 38.9% | 8.3% | +31.5 pct |
| SNR = 0 dB | 81.5% | 68.5% | 0.0% | +60.2 pct |

![噪声 SNR 鲁棒性同集对照](reports/figures/03_noise_snr_robustness.png)

---

## 核心工程设计

- **120 条车载测试用例设计**（`scripts/build_test_cases.py`）：覆盖空调、车窗、车门、导航、音乐、电话、车辆状态、模糊语义、多轮对话、噪声环境 10 大模块；针对同音词（窗/床）、多音字（蔚县/涪陵）、小数点（胎压 `2.3`）、否定词（“不要打开”）、自我修正（“二十五……不对，二十三度”）等真实风险点设计，含 P0/P1/P2 分级。
- **中文专用评测口径**（`scripts/text_utils.py`）：
  - **归一化**：NFKC 兼容归一、英文转小写、去标点空白，**保留数字间小数点**（防止 `2.3` 误转为 `23`）；
  - **中文 WER**：先用 `jieba` 分词再交由 JiWER 计算词错误率，避免英文按空格切词导致的失真；
  - **三套参考口径**：严格字面 CER、数字/百分比归一 CER、繁转简业务等价 CER，将“书写格式差异”与“真听错”彻底剥离；
  - **微平均为主**：`CER_micro = Σ(S+D+I) / ΣN`，同时导出宏平均作对照。
- **同集噪声对照**（`scripts/audio_tools.py`）：使用程序合成粉红噪声按 `20 / 10 / 5 / 0 dB` 混合至同一批噪声用例，保证各档位分母完全一致。
- **Label Studio 标注闭环**（`scripts/label_studio_admin.py`）：本地独立虚拟环境部署（无需 Docker），预置音频播放器、参考文本、Whisper 识别结果与 7 类错误标签模板（`config/label_studio_config.xml`）；**严格区分真实人工听音标注与自动化接口验收提交**。
- **可复现交付**：自动导出多 Sheet Excel（未通过项标红）、8 张 PNG 统计图、Markdown 报告及自包含极简看板 `reports/dashboard.html`。

---

## 项目结构

```text
.
├── config/
│   ├── config.json                # 模型、路径、通过阈值与噪声参数配置
│   └── label_studio_config.xml    # Label Studio 语音标注模板
├── data/
│   ├── audio/
│   │   ├── clean/                 # 干净示例语音（TTS）
│   │   ├── noise/                 # 按 SNR 档位生成的粉红噪声测试音频
│   │   └── recordings/            # 本地真人录音目录（已在 .gitignore 中排除）
│   ├── ground_truth/              # 样本来源清单 sample_manifest.csv
│   ├── test_cases/                # 120 条测试用例库（CSV / XLSX）
│   └── transcripts/               # 自定义录音映射模板 custom_recordings.csv
├── label_studio/
│   ├── exports/                   # 标注导出结果（JSON / CSV）
│   └── requirements-labelstudio.txt
├── reports/
│   ├── dashboard.html             # 极简交互式静态评测看板
│   ├── test_report.md             # 自动生成的 Markdown 报告
│   └── figures/                   # 8 张统计与消融实验图表（PNG）
├── results/
│   ├── test_results.xlsx          # 多 Sheet 评测统计表
│   ├── ablation_summary.csv       # 消融实验汇总
│   ├── ablation_details.csv       # 消融实验 480 条逐行明细
│   └── *.csv / *.json             # 模块、噪声、分布与主集明细
├── scripts/
│   ├── build_test_cases.py        # 120 条车载测试用例生成
│   ├── speech_recognition.py      # Whisper 推理封装（WAV/MP3、GPU 计时同步）
│   ├── audio_tools.py             # 录音、SAPI TTS 与粉红噪声 SNR 加噪
│   ├── text_utils.py              # 中文归一化、数字归一、jieba 分词与 JiWER 封装
│   ├── run_tests.py               # 批量测试执行器
│   ├── run_ablation.py            # 解码参数与热词 Prompt 消融实验
│   ├── calculate_metrics.py       # 指标汇总与多 Sheet Excel 导出
│   ├── generate_report.py         # PNG 图表与 Markdown 报告生成
│   ├── generate_dashboard.py      # 交互式静态看板生成
│   ├── label_studio_helper.py     # 任务构建与导出解析
│   ├── label_studio_admin.py      # Label Studio 服务与 API 同步管理
│   ├── config_loader.py           # 配置与路径解析
│   └── interactive.py             # 交互式命令行菜单
├── tests/
│   └── test_metrics.py            # pytest 单元测试（15 项指标与模板校验）
├── tools/
│   └── sapi_tts.ps1               # Windows SAPI 离线语音合成辅助脚本
├── main.py                        # 统一 CLI 入口
├── requirements.txt               # 主环境依赖
└── *.bat                          # Windows 快捷入口脚本
```

---

## 快速开始

### 1. 环境安装（Windows / Python 3.12）

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
# 安装 GPU 版 PyTorch（CUDA 12.8）
.venv\Scripts\python.exe -m pip install torch==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> 另需确保系统 `PATH` 中包含 `ffmpeg`（用于 MP3 及音频格式解码）。

### 2. 常用命令

```powershell
# 查看交互式评测看板（无需服务，直接打开）
start reports\dashboard.html

# 运行单元测试
.venv\Scripts\python.exe -m pytest tests/ -q

# 全流程重跑（合成示例语音 → 指标 Excel → 图表报告 → 标注任务）
.venv\Scripts\python.exe main.py all --with-synthetic

# 仅使用真人录音批量测试（将录音按用例编号放入 data/audio/recordings/）
.venv\Scripts\python.exe main.py test

# 运行解码参数与 Prompt 消融实验（不覆盖主测试结果）
.venv\Scripts\python.exe scripts\run_ablation.py

# 重新生成交互式看板
.venv\Scripts\python.exe scripts\generate_dashboard.py

# 单句麦克风录音并立即识别
.venv\Scripts\python.exe main.py record --duration 5 --ref "打开空调，将温度设置为26度"
```

### 3. Label Studio 人工标注（独立环境）

```powershell
python -m venv .venv-labelstudio
.venv-labelstudio\Scripts\python.exe -m pip install -r label_studio\requirements-labelstudio.txt
# 启动服务、同步任务并导出更新报告
start_label_studio.bat
export_label_studio.bat
stop_label_studio.bat
```

> 仅监听本机 `127.0.0.1:8080`。账号与 Token 可通过环境变量 `LABEL_STUDIO_EMAIL`、`LABEL_STUDIO_PASSWORD`、`LABEL_STUDIO_API_TOKEN` 配置，本地运行凭据自动保存在 `label_studio/local_credentials.json`（已被 `.gitignore` 忽略）。

---

## 技术栈

| 组件 | 用途 |
| --- | --- |
| OpenAI Whisper (`small`) | 中文语音识别推理（PyTorch CUDA） |
| JiWER 4.0 / jieba / zhconv | CER、中文词级 WER 与繁简业务等价口径 |
| pandas / openpyxl / matplotlib | 数据聚合、多 Sheet Excel 与统计图表 |
| sounddevice / soundfile | 麦克风录音、WAV 读写与 SNR 加噪 |
| Label Studio 1.23 | 本地语音人工复核与 7 类错误归因 |
| pytest | 指标口径与标注模板单元测试 |
