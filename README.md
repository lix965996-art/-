# 智能座舱中文语音识别评测

用 120 条车载指令评测 Whisper 的中文转写效果，比较噪声、解码参数和提示词对识别结果的影响。可以从汇总指标追溯到每条指令的原始音频、参考文本和识别结果，也可以接入自己的录音，用 Label Studio 复核错误。

[测试报告](reports/test_report.md) · [测试用例](data/test_cases/test_cases.csv) · [逐条识别结果](results/run_details.csv) · [解码实验数据](results/ablation_details.csv)

**快速查看**　下载并解压仓库，双击 [reports/dashboard.html](reports/dashboard.html) 即可在浏览器筛选用例、查看图表，无需安装 Python。GitHub 文件页只显示 HTML 源码。

## 怎样看懂评测结果

以 [TC-WIN-012](data/audio/clean/TC-WIN-012.wav) 为例，参考文本是「关窗」，模型输出「關窗」。按字面比较，两个字里错了一个，字错误率为 50%。统一繁简后，两段文本完全相同。在 120 条基线结果中，有 31 条仅存在繁简差异。

评测同时保留三种字错误率（CER）。严格口径先处理标点、空白和英文大小写，数字归一口径再统一数字与百分比写法，业务等价口径进一步统一繁简。表中的 CER 用全部替换、删除和插入字数之和除以参考总字数。默认通过条件为严格 CER 等于 0。

### 解码对比

同一组 120 条合成语音，使用 Whisper `small`。下表来自 [四组实验汇总](results/ablation_summary.csv)。

| 解码配置 | 严格 CER | 数字归一 CER | 业务等价 CER | 严格全对 | 归一后全对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| beam=5，无提示词 | 21.01% | 19.22% | 6.41% | 38/120 | 74/120 |
| beam=1，无提示词 | 24.87% | 23.10% | 8.09% | 30/120 | 70/120 |
| beam=5，简体引导 | 8.74% | 6.75% | 6.75% | 67/120 | 72/120 |
| beam=5，简体引导与车载热词 | 7.82% | 5.73% | 5.73% | 75/120 | 80/120 |

加入简体引导和车载热词后，严格全对的指令增加了 37 条，归一后全对的指令增加了 6 条。两者的差距说明，评估提示词效果时需要单独看书写格式变化。归一后的文本匹配也不能证明车辆正确执行了指令。

### 噪声对照

用例覆盖空调、车窗、车门、导航、音乐、电话、车辆状态、模糊语义、多轮对话和噪声环境，每个模块 12 条。主测试取前九个模块的干净音频和噪声模块的 10 dB 音频。噪声模块另测干净、20 dB、5 dB 和 0 dB 四种条件，因此运行明细共 168 行。

![同一组 12 条指令在不同信噪比下的识别表现](reports/figures/03_noise_snr_robustness.png)

[噪声对照表](results/summary_by_noise.csv)中，干净语音的严格 CER 为 21.30%，5 dB 时为 52.78%，0 dB 时为 81.48%。演示语音由 Windows SAPI 合成，背景为程序生成的粉红噪声。样本量有限，结果仅反映这组音频上的转写表现，不能外推到实车环境。

## 本地运行

以下命令使用 Windows PowerShell 和 Python 3.12。请将 FFmpeg 加入 PATH。首次识别需要联网下载模型，权重缓存在 `models/whisper/`。重新合成语音时需要 Windows 中文语音包。

```powershell
git clone https://github.com/lix965996-art/-.git IntelligentCockpitTest
Set-Location IntelligentCockpitTest
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt
& $py -m pytest tests -q
```

[依赖清单](requirements.txt)默认安装 CUDA 12.8 版 PyTorch。仅使用 CPU 时，安装前将清单里的 `torch==2.9.1+cu128` 改为 `torch==2.9.1` 并移除 `--extra-index-url` 行。程序默认自动选择设备，模型和噪声参数见 [config/config.json](config/config.json)。

### 先识别一条，再跑全量

```powershell
& $py main.py recognize data/audio/clean/TC-AC-001.wav
& $py main.py all --with-synthetic --fresh-start
& $py scripts/run_ablation.py
& $py scripts/generate_dashboard.py
Start-Process .\reports\dashboard.html
```

全量命令会更新用例表、[Excel 结果](results/test_results.xlsx)、Markdown 报告、图表和标注任务。`--fresh-start` 会先备份旧运行明细，再汇总本次结果。解码实验复用主测试基线，看板需要最后单独刷新。也可双击 `start.bat` 进入菜单。

### 使用自己的录音

将录音按用例编号命名，例如 `data/audio/recordings/TC-AC-001.wav`，也支持 MP3。开启 `--with-synthetic` 时程序优先使用真人录音，缺失项由合成语音补齐。要单独统计真人录音，请先放好文件，再执行以下命令。

```powershell
& $py main.py all --fresh-start
```

未提供录音的用例保持未执行。单句麦克风测试可用 `record_and_test.bat`。公开分享结果前，请检查转写文本、报表和看板中的个人信息。

### 可选的人工复核

Label Studio 使用独立环境。完成批量测试后，运行以下命令同步标注任务。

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
