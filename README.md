# 智能座舱中文语音识别评测

用 Whisper `small` 转写 120 条中文车载指令，比较解码方式、提示词和噪声对识别结果的影响。支持批量测试、麦克风录音、Label Studio 人工复核和离线看板。

[测试报告](reports/test_report.md) · [用例库](data/test_cases/test_cases.csv) · [逐条结果](results/run_details.csv) · [解码对比](results/ablation_details.csv) · [Excel 汇总](results/test_results.xlsx)

**示例结果**　加入简体引导和车载热词后，严格字错误率从 **21.01% 降至 7.82%**。统一数字和繁简写法后，完全匹配的指令从 **74 条增至 80 条**。演示语音全部由 Windows SAPI 合成，背景使用合成粉红噪声。结果仅衡量这组音频的转写表现，未测试实车环境或车辆指令执行。

## 不安装 Python，先看三个例子

[下载仓库 ZIP](https://github.com/lix965996-art/-/archive/refs/heads/main.zip)，完整解压后双击 [reports/dashboard.html](reports/dashboard.html)。在「用例明细」搜索下表编号，或打开「消融实验」查看改善和退步的用例。GitHub 文件页只显示 HTML 源码。

| 用例与音频 | 参考文本 | 无提示词 | 简体引导与热词 | 观察 |
| --- | --- | --- | --- | --- |
| [TC-WIN-012](data/audio/clean/TC-WIN-012.wav) | 关窗 | 關窗 | 关窗 | 仅繁简差异 |
| [TC-WIN-008](data/audio/clean/TC-WIN-008.wav) | 把天窗遮阳帘打开一半 | 把天窗遮阳连打开一半 | 把天窗遮阳帘打开一半。 | 纠正同音字 |
| [TC-TEL-011](data/audio/clean/TC-TEL-011.wav) | 拨打120急救电话 | 撥打120急救电话 | 拨打120极就电话。 | 新增识别错误 |

逐条比较两组结果，按业务等价口径统计，**9 条由错变对，3 条由对变错**。例如最后一条，基线只需统一繁简就能匹配，加入提示词后却把「急救」识别成了「极就」。

## 评测方法与结果

字错误率（CER）按全组累计的替换、删除、插入字数之和除以参考总字数计算。默认通过条件为严格 CER 等于 0。

- **严格口径**处理标点、空白和英文大小写。「关窗」与「關窗」相差一个字，严格 CER 为 50%。
- **数字归一**进一步统一数字和百分比的写法，例如「百分之四十」与「40%」。
- **业务等价**再统一繁简字形。上面的「关窗」用例在此口径下 CER 为 0。基线中一共有 31 条仅存在繁简差异。

### 解码对比

[四组实验](results/ablation_summary.csv)使用相同的 120 条音频。表中「归一后全对」采用业务等价口径。

| 解码配置 | 严格 CER | 数字归一 CER | 业务等价 CER | 严格全对 | 归一后全对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| beam=5，无提示词 | 21.01% | 19.22% | 6.41% | 38/120 | 74/120 |
| beam=1，无提示词 | 24.87% | 23.10% | 8.09% | 30/120 | 70/120 |
| beam=5，简体引导 | 8.74% | 6.75% | 6.75% | 67/120 | 72/120 |
| beam=5，简体引导与车载热词 | 7.82% | 5.73% | 5.73% | 75/120 | 80/120 |

只用简体引导时，严格全对从 38 条增至 67 条，归一后全对却从 74 条降至 72 条。要判断提示词是否改善了指令识别，可以结合两列结果查看具体错例。

### 噪声对照

用例覆盖空调、车窗、车门、导航、音乐、电话、车辆状态、模糊语义、多轮对话和噪声环境，每个模块 12 条。主测试取前九个模块的干净音频和噪声模块的 10 dB 音频。噪声模块另测干净、20 dB、5 dB 和 0 dB 四种条件，因此运行明细共 168 行。

![同一组 12 条指令在不同信噪比下的识别表现](reports/figures/03_noise_snr_robustness.png)

[噪声对照表](results/summary_by_noise.csv)中，干净语音的严格 CER 为 21.30%，5 dB 时为 52.78%，0 dB 时为 81.48%。

## 本地运行

使用 Windows PowerShell、Python 3.12 和 FFmpeg。首次识别会联网下载模型，权重缓存在 `models/whisper/`。重新合成语音需要 Windows 中文语音包。

### 1. 准备环境

已下载 ZIP 的用户直接在解压后的项目根目录打开 PowerShell，跳过前两行。后续命令在同一窗口执行。

```powershell
git clone https://github.com/lix965996-art/-.git IntelligentCockpitTest
Set-Location IntelligentCockpitTest
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
ffmpeg -version
```

如果找不到 `ffmpeg`，请先把它的可执行文件目录加入 PATH。重新打开窗口后，需要在项目根目录再次设置 `$py`。

### 2. 安装依赖并检查环境

[依赖清单](requirements.txt)默认安装 CUDA 12.8 版 PyTorch。**仅使用 CPU** 时，先将清单里的 `torch==2.9.1+cu128` 改为 `torch==2.9.1` 并移除 `--extra-index-url` 行，再执行下面的命令。程序默认自动选择设备，详见 [模型与噪声配置](config/config.json)。

```powershell
& $py -m pip install -r requirements.txt
& $py -m pytest tests -q
& $py main.py recognize data/audio/clean/TC-AC-001.wav
```

单条识别成功后，终端会显示文件名、耗时和转写文本。想通过菜单操作，可双击 `start.bat`。

### 3. 复现演示实验

请在未放入个人录音的项目副本中运行。程序优先读取真人录音，只有缺失的用例才会使用合成语音。

```powershell
& $py main.py all --with-synthetic --fresh-start
& $py scripts/run_ablation.py
& $py scripts/generate_dashboard.py
Start-Process .\reports\dashboard.html
```

第一条命令先备份已有运行明细，再更新用例表、Excel、Markdown 报告、图表和标注任务。第二条命令复用主测试基线，运行另外三组解码配置。最后重新生成并打开看板。完整演示应包含 120 条主测试用例、168 条运行明细和 480 条解码对比记录。

### 使用自己的录音

双击 `start.bat` 选择菜单 2，为指定用例录音。也可以将 WAV 或 MP3 按用例编号命名，放入 `data/audio/recordings/`，例如 `TC-AC-001.wav`。确认至少有一条录音能匹配用例后，再运行纯真人批次。

```powershell
& $py main.py all --fresh-start
```

**核对录音来源。** 如果匹配到 0 条，程序会保留旧的运行明细，已有报告可能仍显示演示结果。请在 [运行明细](results/run_details.csv) 中核对 `speech_source` 是否为 `real_recording`。切换数据集后，重新运行解码实验再刷新看板，以免把旧实验与新录音混在一起。

单句麦克风测试可用 `record_and_test.bat`。公开分享结果前，请检查转写文本、报表和看板中的个人信息。

### 可选的人工复核

演示数据中的 6 条标注由自动化验收生成，人工复核数为 0。Label Studio 使用独立环境。完成批量测试后，运行以下命令同步标注任务。

```powershell
py -3.12 -m venv .venv-labelstudio
.\.venv-labelstudio\Scripts\python.exe -m pip install -r label_studio/requirements-labelstudio.txt
.\start_label_studio.bat
```

打开 `http://localhost:8080`，登录信息保存在本机 `label_studio/local_credentials.json`，请勿提交或分享。完成听音复核后，在服务运行期间执行 `.\export_label_studio.bat` 更新 Excel 和报告，结束后执行 `.\stop_label_studio.bat`。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [main.py](main.py) | 命令行入口，使用 `python main.py --help` 查看子命令 |
| [build_test_cases.py](scripts/build_test_cases.py) | 用例、优先级和参考文本 |
| [run_tests.py](scripts/run_tests.py) | 音频选择、加噪、批量识别和记录合并 |
| [text_utils.py](scripts/text_utils.py) · [calculate_metrics.py](scripts/calculate_metrics.py) | 中文归一化、分词、CER、WER 和耗时统计 |
| [run_ablation.py](scripts/run_ablation.py) | 解码配置、提示词和实验汇总 |
| [test_metrics.py](tests/test_metrics.py) | 指标、标注模板和批次隔离测试 |
