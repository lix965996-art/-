# -*- coding: utf-8 -*-
"""
自动生成智能座舱语音交互测试报告：
- PNG 数据分析图表（保存到 reports/figures/）
- Markdown 测试报告（reports/test_report.md，同时按时间戳归档到 reports/测试报告_YYYYMMDD_HHMMSS.md）

严格约束：
- 所有数字、图表、典型案例均来自 Whisper 实际运行输出与 JiWER 真实计算；
- 若尚无实测数据，报告明确标记“未执行测试”，绝不伪造准确率或实验结果。
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.calculate_metrics import run_analysis
from scripts.config_loader import PROJECT_ROOT, load_config, resolve_path

# Windows 中文字体配置，避免图表中文变成方框
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DengXian", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _md_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    """不依赖 tabulate，直接把 DataFrame 转成 Markdown 表格。"""
    if df is None or len(df) == 0:
        return "（暂无数据）"
    sub = df.head(max_rows) if max_rows else df

    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) < 10 else f"{v:.2f}"
        s = str(v).replace("\n", " ").replace("|", "\\|")
        return s if s != "" else "-"

    headers = [str(c) for c in sub.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in sub.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in sub.columns) + " |")
    return "\n".join(lines)


def generate_charts(res: Dict[str, Any], figures_dir: Path) -> List[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    charts: List[str] = []

    # 1. 各模块 CER / WER（微平均）
    ms = res["module_summary"]
    if len(ms) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        y = np.arange(len(ms))[::-1]
        h = 0.36
        ax.barh(y + h / 2, ms["CER_微平均"] * 100, height=h, label="CER 字错误率(微平均)", color="#d9534f")
        ax.barh(y - h / 2, ms["WER_微平均"] * 100, height=h, label="WER 词错误率(jieba分词)", color="#5bc0de")
        ax.set_yticks(y)
        ax.set_yticklabels(ms["测试模块"])
        ax.set_xlabel("错误率 (%)（越低越好）")
        ax.set_title("各测试模块语音识别错误率对比（主测试条件）")
        for yi, cer, wer in zip(y, ms["CER_微平均"] * 100, ms["WER_微平均"] * 100):
            ax.text(cer + 0.15, yi + h / 2, f"{cer:.2f}%", va="center", fontsize=8)
            ax.text(wer + 0.15, yi - h / 2, f"{wer:.2f}%", va="center", fontsize=8)
        ax.legend(loc="lower right")
        ax.set_xlim(0, max(float(ms["CER_微平均"].max()), float(ms["WER_微平均"].max())) * 100 * 1.18)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        p = figures_dir / "01_module_cer_wer.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        charts.append(p.name)

    # 2. 各模块通过率与耗时
    if len(ms) > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
        y = np.arange(len(ms))[::-1]
        ax1.barh(y, ms["完全匹配通过率"] * 100, color="#5cb85c", height=0.6)
        ax1.set_yticks(y)
        ax1.set_yticklabels(ms["测试模块"])
        ax1.set_xlim(0, 105)
        ax1.set_xlabel("完全匹配通过率 (%)")
        ax1.set_title("各模块完全匹配通过率")
        for yi, val in zip(y, ms["完全匹配通过率"] * 100):
            ax1.text(val + 1, yi, f"{val:.0f}%", va="center", fontsize=8)

        ax2.barh(y, ms["平均耗时_秒"], color="#0275d8", height=0.6, label="平均耗时")
        ax2.set_yticks(y)
        ax2.set_yticklabels([])
        ax2.set_xlabel("耗时（秒）")
        ax2.set_title("各模块平均识别耗时（不含模型加载）")
        ax2.set_xlim(0, float(ms["平均耗时_秒"].max()) * 1.18)
        for yi, val in zip(y, ms["平均耗时_秒"]):
            ax2.text(val + 0.02, yi, f"{val:.2f}s", va="center", fontsize=8)
        fig.tight_layout()
        p = figures_dir / "02_module_pass_latency.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        charts.append(p.name)

    # 3. 噪声环境同集鲁棒性曲线
    nc = res["noise_controlled"]
    if len(nc) > 0:
        labels = ["干净基线" if str(v) == "clean" else f"{v} dB" for v in nc["SNR_dB数值"]]
        x = np.arange(len(nc))
        fig, ax1 = plt.subplots(figsize=(9, 5))
        ax2 = ax1.twinx()
        l1 = ax1.plot(x, nc["CER_微平均"] * 100, marker="o", color="#d9534f", linewidth=2, label="CER 字错误率(左轴)")
        l2 = ax2.plot(x, nc["完全匹配通过率"] * 100, marker="s", color="#5cb85c", linewidth=2, label="完全匹配通过率(右轴)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_xlabel("噪声环境（从左到右噪声逐渐增强，单位 SNR dB）")
        ax1.set_ylabel("CER (%)", color="#d9534f")
        ax2.set_ylabel("完全匹配通过率 (%)", color="#5cb85c")
        ax2.set_ylim(-8, 112)
        ax1.set_ylim(min(-5, float((nc["CER_微平均"]*100).min()) - 8), float((nc["CER_微平均"]*100).max()) * 1.22 + 5)
        ax1.set_title(f"不同噪声环境下的识别表现（同一批 {nc['样本数'].iloc[0]} 条噪声用例同集对照）")
        lines = l1 + l2
        ax1.legend(lines, [l.get_label() for l in lines], loc="upper left")
        for xi, cer in zip(x, nc["CER_微平均"] * 100):
            ax1.annotate(f"{cer:.1f}%", (xi, cer), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8, color="#d9534f", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88))
        ax1.grid(axis="y", linestyle="--", alpha=0.3)
        fig.tight_layout()
        p = figures_dir / "03_noise_snr_robustness.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        charts.append(p.name)

    # 4. 字级 S/D/I 构成（横向条形图，比例悬殊也不重叠） + 样本匹配分布
    ce = res["char_err"]
    sd = res["sample_dist"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    sdi_labels = ["替换 S", "漏识别/删除 D", "多识别/插入 I"]
    vals = ce["错误次数"].tolist()
    tot_v = sum(vals)
    bars = ax1.barh(np.arange(len(vals))[::-1], vals, color=["#f0ad4e", "#d9534f", "#5bc0de"], height=0.5)
    ax1.set_yticks(np.arange(len(vals))[::-1])
    ax1.set_yticklabels(sdi_labels, fontsize=10)
    ax1.set_xlabel("错误字符次数")
    ax1.set_title("字级错误构成（JiWER 客观 S/D/I 统计）")
    for i, v in enumerate(vals):
        pct = (v * 100 / tot_v) if tot_v else 0.0
        ax1.text(v + max(tot_v, 1) * 0.012, len(vals) - 1 - i, f"{v} 次 ({pct:.1f}%)", va="center", fontsize=9)
    ax1.set_xlim(0, max(vals) * 1.28 if max(vals) > 0 else 1.0)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)

    short_map = {
        "1.": "1. 字面完全一致",
        "2.": "2. 仅繁简字形差异",
        "3.": "3. 仅数字格式差异",
        "4.": "4. 繁简+数字混合差异",
        "5.": "5. 真实识别差异",
        "6.": "6. 识别执行报错",
    }
    ylabels2 = [short_map.get(str(s).split(" ")[0], str(s)) for s in sd["样本匹配情况"]]
    colors6 = ["#5cb85c", "#5bc0de", "#8dd3c7", "#9ecae1", "#f0ad4e", "#d9534f"]
    ax2.barh(np.arange(len(sd))[::-1], sd["样本数"], color=colors6[:len(sd)], height=0.6)
    ax2.set_yticks(np.arange(len(sd))[::-1])
    ax2.set_yticklabels(ylabels2, fontsize=9)
    ax2.set_xlabel("样本数")
    ax2.set_title("样本匹配情况分布（互斥六分类）")
    max_n2 = max(sd["样本数"].max(), 1)
    ax2.set_xlim(0, max_n2 * 1.18)
    for i, v in enumerate(sd["样本数"]):
        ax2.text(v + max_n2 * 0.02, len(sd) - 1 - i, str(v), va="center", fontsize=9)
    fig.tight_layout()
    p = figures_dir / "04_error_sdi_distribution.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    charts.append(p.name)

    # 5. 识别耗时分布
    pdf = res["primary_df"]
    succ_times = pdf.loc[pdf["success"] == 1, "processing_time_sec"].values
    if len(succ_times) > 0:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.hist(succ_times, bins=min(20, max(5, len(succ_times) // 4)), color="#5bc0de", edgecolor="white")
        mean_t = float(np.mean(succ_times))
        p95_t = float(np.percentile(succ_times, 95))
        ax.axvline(mean_t, color="#0275d8", linestyle="-", linewidth=2, label=f"均值 {mean_t:.3f}s")
        ax.axvline(p95_t, color="#d9534f", linestyle="--", linewidth=2, label=f"P95 {p95_t:.3f}s")
        ax.set_xlabel("单条识别处理耗时（秒）")
        ax.set_ylabel("样本数")
        ax.set_title("单条语音识别处理耗时分布（主测试样本）")
        from matplotlib.ticker import MaxNLocator
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
        fig.tight_layout()
        p = figures_dir / "05_latency_distribution.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        charts.append(p.name)

    # 6. 识别错误最多的典型用例 Top10
    top_err = pdf.sort_values(["cer", "processing_time_sec"], ascending=[False, False]).head(10)
    if len(top_err) > 0 and top_err["cer"].max() > 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        labels = [f"{r['case_id']} ({r['scenario'][:10]})" for _, r in top_err.iterrows()][::-1]
        vals = (top_err["cer"] * 100).tolist()[::-1]
        ax.barh(np.arange(len(top_err)), vals, color="#d9534f")
        ax.set_yticks(np.arange(len(top_err)))
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("CER 字错误率 (%)")
        ax.set_title("识别错误率最高的 Top 10 测试用例（按主测试条件统计）")
        ax.set_xlim(0, max(vals) * 1.15)
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * 0.01, i, f"{v:.1f}%", va="center", fontsize=8)
        fig.tight_layout()
        p = figures_dir / "06_top_error_cases.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        charts.append(p.name)

    # 7. Label Studio 导出标注 7 类标签分布（诚实注明记录来源构成见报告 5.3）
    hs = res["human_summary"]
    if hs is not None and len(hs) > 0:
        from matplotlib.ticker import MaxNLocator
        fig, ax = plt.subplots(figsize=(10, 4.8))
        x = np.arange(len(hs))
        w = 0.36
        b1 = ax.bar(x - w/2, hs["人工标注选择次数"], color="#4c78a8", width=w, label="人工听音标注")
        b2 = ax.bar(x + w/2, hs["接口验收自动提交次数"], color="#ff9f40", width=w, label="接口验收自动提交（非人工听音）")
        ax.set_xticks(x)
        ax.set_xticklabels(hs["错误类型"], rotation=15, ha="right")
        ax.set_ylabel("标签选择次数（多选）")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        max_h = max(int(hs["人工标注选择次数"].max()), int(hs["接口验收自动提交次数"].max()), 1)
        ax.set_ylim(0, max_h * 1.25)
        ax.legend(loc="upper left")
        ax.set_title(f"Label Studio 导出标注 7 类标签分布（共导出 {len(res['human_df'])} 条记录，两类严格分开统计）")
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, v + max_h * 0.02, f"{int(v)}", ha="center", fontsize=8)
        fig.tight_layout()
        p = figures_dir / "07_human_error_types.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        charts.append(p.name)

    return charts


def _build_problem_analysis_and_suggestions(res: Dict[str, Any], cfg: Dict[str, Any]) -> tuple[str, str]:
    ov = res["overall"]
    pdf: pd.DataFrame = res["primary_df"]
    ms: pd.DataFrame = res["module_summary"]
    nc: pd.DataFrame = res["noise_controlled"]
    sd: pd.DataFrame = res["sample_dist"]

    problems: List[str] = []
    suggestions: List[str] = []

    # 1. 数据来源与泛化限制
    real_cnt = int((pdf["speech_source"] == "real_recording").sum())
    syn_cnt = int((pdf["speech_source"] != "real_recording").sum())
    problems.append(
        f"**样本来源局限（首要说明）**：本次统计的 {len(pdf)} 个主测试样本中，真人真实录音 **{real_cnt}** 条、"
        f"合成示例语音（Windows TTS）**{syn_cnt}** 条。合成语音发音标准、无真实车内空间混响与麦克风频响失真，"
        f"加噪测试使用的也是程序合成粉红噪声而非实车实录噪声。因此当前指标主要用于**验证测试流程有效性与方法对比**，"
        f"不能直接外推为量产车机在真实道路环境下的验收指标。"
    )
    suggestions.append(
        "**扩充真人实车/仿真座舱录音集**：组织不同性别、年龄段、方言口音的测试人员，在安静室内、怠速、60km/h、100km/h "
        "及播放音乐/开窗等真实工况下录制指令，保存至 `data/audio/recordings/{用例编号}.wav` 后重跑测试（系统会自动优先采用真人录音并标记 `real_recording`）。"
    )

    # 2. 模块差异与 P0 问题
    if len(ms) > 0:
        worst = ms.iloc[0]
        second = ms.iloc[1] if len(ms) > 1 else None
        msg = (
            f"**识别错误最集中的测试模块**：`{worst['测试模块']}` 的 CER（微平均）最高，达 **{worst['CER_微平均']*100:.2f}%**，"
            f"完全匹配通过率为 **{worst['完全匹配通过率']*100:.1f}%**（{int(worst['运行成功数'])} 条成功执行样本中字错误 {worst['字错误总数S+D+I']} 处）"
        )
        if second is not None:
            msg += f"；其次为 `{second['测试模块']}`（CER {second['CER_微平均']*100:.2f}%）"
        msg += "。详见各模块表现图与细分场景统计。"
        problems.append(msg)

    p0_fails = pdf[(pdf["priority"] == "P0") & (pdf["status"] != "通过")]
    if len(p0_fails) > 0:
        ids_preview = "、".join(p0_fails["case_id"].head(8).tolist())
        problems.append(
            f"**P0 高优先级用例存在未通过项（重点关注）**：本次主测试中共有 **{len(p0_fails)}** 条 P0 用例未达“通过”标准"
            f"（如 {ids_preview} 等）。P0 用例多涉及车门车窗、除雾、紧急电话与否定约束，建议优先逐条人工复听并在 Label Studio 标注根因。"
        )
        suggestions.append(
            "**建立 P0 缺陷闭环回归机制**：将上述未通过的 P0 用例导入 Label Studio 进行 7 类人工归因；对属于同音/近音混淆的词条"
            "（如“车窗/车床”“刘洋/刘阳”）整理为座舱领域热词表，在推理侧验证 `initial_prompt` 领域提示或热词增强后的回归效果。"
        )
    else:
        problems.append("**P0 高优先级用例表现**：本次已执行的 P0 主测试用例全部达到设定“通过”标准（注意仍需结合真人录音复验）。")

    # 3. 数字格式差异 vs 真实听错（含繁简现象）
    digit_only_row = sd[sd["样本匹配情况"].str.contains("仅数字")]
    digit_only_n = int(digit_only_row["样本数"].iloc[0]) if len(digit_only_row) else 0
    simp_only_row = sd[sd["样本匹配情况"].str.contains("仅繁简")]
    simp_only_n = int(simp_only_row["样本数"].iloc[0]) if len(simp_only_row) else 0
    fmt_mix_row = sd[sd["样本匹配情况"].str.contains("混合格式差异")]
    fmt_mix_n = int(fmt_mix_row["样本数"].iloc[0]) if len(fmt_mix_row) else 0

    strict_cer = ov["CER_微平均"]
    norm_cer = ov["CER_数字归一微平均"]
    biz_cer = ov["CER_业务等价参考微平均"]
    problems.append(
        f"**繁体输出与数字格式差异导致字面 CER 虚高（中文 ASR 典型现象）**：本次严格口径 CER 为 **{strict_cer*100:.2f}%**，"
        f"数字归一后为 **{norm_cer*100:.2f}%**，进一步做繁体转简体后的业务等价参考 CER 为 **{biz_cer*100:.2f}%**（业务等价完全匹配率 **{ov['业务等价完全匹配率']*100:.1f}%**）。"
        f"互斥样本分布显示：“仅繁简字形差异”（如参考‘关窗’识别成‘關窗’）共 **{simp_only_n}** 条、“仅数字/百分比格式差异”共 **{digit_only_n}** 条、"
        f"“繁简+数字混合格式差异”共 **{fmt_mix_n}** 条。这说明 Whisper 在部分中文发音/语境下会输出繁体汉字及 `40%` 百分号、手机号分段连字符（如 `138-0013-800`）等格式，"
        f"如果标注规范强制要求简体与统一数字格式，需要在 ASR 后处理增加繁简转换与 ITN（逆文本归一化），否则会把格式差异误判为识别缺陷。"
    )
    if simp_only_n + digit_only_n + fmt_mix_n > 0:
        suggestions.append(
            "**增加简繁统一与 ITN 数字规整后处理层**：在语音评测链路中明确双层判定口径——产品 UI 展示层要求统一输出简体中文（可用 zhconv/OpenCC 做后处理）、"
            "数字按业务规范输出阿拉伯数字（ITN 把“一万零八十六”规整为“10086”）；测试指标同时报告“未后处理严格 CER”（评估模型原生输出规范度）与“规整后业务等价 CER”（评估真实听音准确度），"
            "避免单一指标失真。"
        )

    # 3b. 噪声幻听与高插入现象（若存在 CER > 1 或纯插入案例则给出实测提示）
    halluc = pdf[(pdf["cer"] > 1.0) | ((pdf["condition"] != "clean") & (pdf["cer_insertions"] > pdf["ref_char_count"] * 0.5))]
    if len(halluc) > 0:
        h0 = halluc.iloc[0]
        problems.append(
            f"**强噪声下出现模型幻听（无意义词组或客套话）与高插入率**：共有 **{len(halluc)}** 次执行的字错误率超过 100% 或出现大量插入（CER>1.0 是合理的："
            f"当多识别/插入字数超过参考字数 N 时，(S+D+I)/N 会大于 1）。典型如 `{h0['case_id']}`（条件 `{h0['condition']}`）：参考“{h0['reference_text']}”，"
            f"模型却输出“{h0['actual_text']}”（CER={h0['cer']*100:.1f}%）。Whisper 在低信噪比/近静音片段容易触发训练语料中的高频客套短语幻听（如‘谢谢大家’）。"
        )
        suggestions.append(
            "**开启无语音检测与噪声抑制阈值**：针对强噪声/静音幻听，评估开启 Whisper 的 `no_speech_threshold`（无语音概率阈值过滤）、"
            " `logprob_threshold`（低置信度片段过滤）和前端 VAD（语音活动检测），并在车控语义解析侧增加指令白名单校验，杜绝幻听文本直接触发车辆控制动作。"
        )

    # 3c. 安全敏感否定词丢失/篡改自动检测（基于全量执行明细的真实输出）
    all_df = res["all_df"]
    neg_rows = all_df[all_df["reference_text"].astype(str).str.contains("不要") & ~all_df["actual_text"].astype(str).str.contains("不要")]
    if len(neg_rows) > 0:
        nr = neg_rows.iloc[0]
        problems.append(
            f"**安全关键否定词在噪声下被篡改（高危发现）**：在全量执行明细中检测到 **{len(neg_rows)}** 次包含否定词“不要”的指令识别后丢失或替换了该否定词。"
            f"典型实测：用例 `{nr['case_id']}` 在 `{nr['condition']}` 噪声条件下，参考文本为“**{nr['reference_text']}**”，实际识别为“**{nr['actual_text']}**”。"
            f"若此类输出不经语义安全校验直接下发车控执行，会把‘不要开窗’执行成‘开窗’，属于必须拦截的高优先级安全问题。"
        )
        suggestions.append(
            "**增加否定词与车控指令安全兜底校验**：将车控执行与纯 ASR 文本解耦——对涉及车窗、车门、天窗等动作的指令，NLU 端必须做显式意图-极性一致性校验（如识别置信度低于阈值、或否定词缺失但原文声学置信存疑时触发二次确认），严禁在强噪声低置信结果上直接执行高权限车控。"
        )

    # 4. S/D/I 结构分析
    s_c, d_c, i_c = ov["字替换S"], ov["字删除D_漏识别"], ov["字插入I_多识别"]
    tot_err = ov["字错误总数S+D+I"]
    # 业务等价归一后的 S/D/I 实测统计（用于剥离繁简/数字格式后的真实差异构成）
    bs = int(pdf["cer_substitutions_biz"].sum()) if "cer_substitutions_biz" in pdf.columns else 0
    bd = int(pdf["cer_deletions_biz"].sum()) if "cer_deletions_biz" in pdf.columns else 0
    bi = int(pdf["cer_insertions_biz"].sum()) if "cer_insertions_biz" in pdf.columns else 0
    b_tot = bs + bd + bi
    if tot_err > 0:
        s_r, d_r, i_r = s_c / tot_err, d_c / tot_err, i_c / tot_err
        dom = max([("替换错误(S)", s_r), ("漏识别/删除(D)", d_r), ("多识别/插入(I)", i_r)], key=lambda x: x[1])
        biz_line = (f"若剥离繁简与数字格式（业务等价参考口径），剩余真实差异 S={bs}、漏识 D={bd}、多识 I={bi}（合计 {b_tot} 处，对应业务等价参考 CER {ov['CER_业务等价参考微平均']*100:.2f}%）。" if b_tot > 0 else "")
        problems.append(
            f"**字级错误结构（严格口径）以{dom[0]}为主**：严格口径总错误次数 S+D+I = **{tot_err}** 次，其中替换 S={s_c}（{s_r*100:.1f}%）、"
            f"漏识别 D={d_c}（{d_r*100:.1f}%）、多识别 I={i_c}（{i_r*100:.1f}%）（注意：严格替换 S 中包含大量繁简字形替换，如‘窗→窗（繁体）’）。" + biz_line
            + ("替换占比最高通常指向同音字/近音词混淆或词汇表匹配偏差。" if dom[0].startswith("替换") else
               ("漏识别占比高通常与短指令端点截断、弱读吞音或噪声掩蔽有关。" if dom[0].startswith("漏识别") else
                "插入占比偏高通常源于语气词被保留、停顿处幻听或噪声触发多余字符。"))
        )
        suggestions.append(
            "**针对主要错误类型定向优化**："
            + ("针对替换类错误整理座舱同音近义词对照表（如“天窗/天床”“蔚县/魏县”“四/十”），重点开展热词提示与上下文语言模型偏置实验。"
               if dom[0].startswith("替换") else
               ("针对漏识别检查音频首尾静音截断与 VAD 阈值（尤其“关窗”等 2 字极短指令），验证端点检测最小语音长度参数。"
                if dom[0].startswith("漏识别") else
                "针对插入/多识别检查模型在长静音或纯噪声段的幻听，评估降低 `temperature`、开启无语音概率阈值（no_speech_threshold）过滤或前端降噪。"))
        )

    # 5. 噪声鲁棒性衰减（同集对照）
    if len(nc) >= 2:
        clean_row = nc[nc["condition_key"] == "clean"]
        base_cer = float(clean_row["CER_微平均"].iloc[0]) if len(clean_row) else float(nc.iloc[0]["CER_微平均"])
        last_row = nc.iloc[-1]
        last_label = str(last_row["噪声条件"])
        cer_rise = float(last_row["相对干净基线CER变化_百分点"])
        pass_drop = (float(clean_row["完全匹配通过率"].iloc[0]) - float(last_row["完全匹配通过率"])) * 100 if len(clean_row) else 0.0
        problems.append(
            f"**噪声对识别准确率影响明显（同集对照）**：在同一批 {nc['样本数'].iloc[0]} 条噪声测试用例上，干净基线 CER 为 **{base_cer*100:.2f}%**，"
            f"到 `{last_label}` 条件时 CER 变为 **{float(last_row['CER_微平均'])*100:.2f}%**（相对基线变化 **{cer_rise:+.2f}** 个百分点），"
            f"完全匹配通过率变化 **{-pass_drop:+.1f}** 个百分点。"
        )
        suggestions.append(
            "**加强前端声学处理与抗噪测试分级**：建议结合前端麦克风阵列波束成形、降噪与 AEC（回声消除）评估抗噪提升；"
            "测试集按 SNR（如 20/10/5/0 dB）分层设定可接受的通过率门槛，而非只测干净语音；后续可采集真实风噪/路噪替换粉红噪声做二次验证。"
        )

    # 补充实测：本机麦克风真实环境底噪幻觉观测（来自机器实测 JSON）
    amb_obs_path = PROJECT_ROOT / "data" / "ground_truth" / "real_ambient_observation.json"
    if amb_obs_path.exists():
        try:
            import json as _json
            amb_data = _json.loads(amb_obs_path.read_text(encoding="utf-8"))
            amb_items = amb_data.get("items", [])
            if amb_items:
                n_amb = len(amb_items)
                hit_solenya = sum(1 for it in amb_items if it.get("amplified_to_0p95_asr_text") == it.get("raw_asr_text") and it.get("raw_asr_text"))
                sample_txt = amb_items[0].get("amplified_to_0p95_asr_text", "")
                peaks = "、".join(f"{it['raw_peak']:.3f}" for it in amb_items)
                problems.append(
                    f"**补充实测：真实环境底噪触发 Whisper 水印幻觉（本机麦克风实录，非合成）**：在测试过程中使用本机 Realtek 麦克风阵列采集了 {n_amb} 段安静室内环境音"
                    f"（时长 5s，原始波形峰值仅 {peaks}，接近环境底噪；已归档至 `data/audio/noise/real_ambient/` 作负样本素材）。"
                    f"将这些非语音环境音原样及放大至标准电平后送入 Whisper small，均输出一致的无关水印文本「{sample_txt}」"
                    f"（共 {hit_solenya}/{n_amb} 段放大后仍复现相同幻觉文本）。该类低音量底噪样本不属于语音指令，因此未混入主测试集 CER 分母，但其揭示的风险真实存在。"
                )
                suggestions.append(
                    "**在车控链路前置 VAD 语音活动检测与唤醒置信度门控**：实测表明 Whisper 在纯环境底噪/极低音量输入下会产生固定水印幻觉文本（如字幕署名），"
                    "若不加 VAD 静音判定与唤醒词置信度阈值直接下发识别文本，可能在车内无人说话时输出无意义文字甚至误触发车控。"
                    "建议把「无人声/纯风噪段误出字率」列为噪声模块必测负样本指标。"
                )
        except Exception as e:
            print(f"[报告提示] 读取真实环境音观测记录失败（已跳过）：{e}")

    # 6. 耗时与车端迁移提醒
    problems.append(
        f"**识别耗时口径说明**：PC 当前推理设备下平均单条耗时 **{ov['平均耗时_秒']:.3f}s**、P95 耗时 **{ov['P95耗时_秒']:.3f}s**（不含模型一次性加载时间）。"
        f"该耗时受 PC GPU 型号、CUDA 库与后台负载影响；车机座舱芯片（如高通 8295 等）算力与内存带宽与 PC 独显不同，量产评估必须在目标车机硬件上重测延迟。"
    )

    # 7. 人工标注情况
    if len(res["human_df"]) == 0:
        problems.append(
            "**人工错误归因尚未导入**：当前错误类型统计仅包含 JiWER 客观 S/D/I 与样本匹配分布；“同音词错误、意图理解错误、噪声干扰”"
            "等语义类错误尚未有人工标注数据支撑（本报告不编造此类分布）。"
        )
        suggestions.append(
            "**用 Label Studio 完成人工归因闭环**：运行 `start_label_studio.bat` 打开浏览器标注界面，对预填的 Whisper 文本进行听音修正并勾选 7 类错误标签，"
            "导出 JSON 到 `label_studio/exports/` 后重新执行报告生成，报告会自动加入人工 7 类错误统计与图表。"
        )

    return "\n\n".join(f"{i+1}. {p}" for i, p in enumerate(problems)), "\n\n".join(f"{i+1}. {s}" for i, s in enumerate(suggestions))


def write_no_data_report(cfg: Dict[str, Any]) -> Path:
    """无真实测试数据时生成诚实占位报告，绝不写假指标。"""
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    content = f"""# {cfg['project_name']} — 测试报告（未执行测试）

- 报告生成时间：{now}
- 当前状态：**尚未执行任何语音识别测试**，`results/run_details.csv` 为空。

## 重要声明
本系统严格执行“**没有真实测试数据时不伪造准确率或实验结果**”原则。当前所有指标均为 **N/A（未测试）**。

## 如何获得第一份真实测试报告
1. 真人录音测试：在交互菜单中选择“麦克风录音测试”，或执行 `python scripts/run_tests.py`（需先将录音放入 `data/audio/recordings/用例编号.wav`）。
2. 示例流程快速验证：执行 `python scripts/run_tests.py --with-synthetic`，系统会用 Windows 合成语音生成明确标记为 `synthetic_tts` 的示例音频，跑真实 Whisper 推理与 JiWER 计算。
3. 测试完成后执行 `python scripts/calculate_metrics.py` 和 `python scripts/generate_report.py`，即可得到包含真实 WER/CER、图表和错误分析的完整报告与 `results/test_results.xlsx`。
"""
    out = reports_dir / "test_report.md"
    out.write_text(content, encoding="utf-8")
    return out


def generate_report(cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = cfg or load_config()
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    try:
        res = run_analysis(cfg)
    except FileNotFoundError:
        p = write_no_data_report(cfg)
        return {"report_path": str(p), "has_data": False, "charts": []}

    charts = generate_charts(res, figures_dir)
    ov = res["overall"]
    pdf = res["primary_df"]

    # 测试基本信息
    meta_info = {}
    meta_path = PROJECT_ROOT / "results" / "execution_meta.json"
    if meta_path.exists():
        import json
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_info = json.load(f).get("latest", {})

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cases_total = len(pd.read_csv(resolve_path(cfg["paths"]["test_cases_csv"]), dtype=str, keep_default_na=False, encoding="utf-8-sig"))
    pass_th = cfg["metrics"]["pass_cer_threshold"]

    # 场景分布与优先级分布表
    mod_dist = pdf.groupby("module").agg(样本数=("case_id", "count")).reset_index().rename(columns={"module": "测试模块"})
    pri_dist = pdf.groupby("priority").agg(主测试样本数=("case_id", "count")).reset_index().rename(columns={"priority": "测试优先级"})

    # 展示表格用的精简列，提升可读性
    ms_show = res["module_summary"][[
        "测试模块", "样本数", "WER_微平均", "CER_微平均", "CER_数字归一微平均", "CER_业务等价参考微平均",
        "完全匹配通过率", "平均耗时_秒", "字错误总数S+D+I", "错误数占全体比例"
    ]].copy()
    for c in ["WER_微平均", "CER_微平均", "CER_数字归一微平均", "CER_业务等价参考微平均", "完全匹配通过率", "错误数占全体比例"]:
        ms_show[c] = (ms_show[c] * 100).round(2).astype(str) + "%"
    ms_show["平均耗时_秒"] = ms_show["平均耗时_秒"].map(lambda x: f"{x:.3f}")

    nc_show = pd.DataFrame()
    if len(res["noise_controlled"]) > 0:
        nc = res["noise_controlled"]
        nc_show = nc[["噪声条件", "对照样本说明", "WER_微平均", "CER_微平均", "完全匹配通过率", "平均耗时_秒", "相对干净基线CER变化_百分点"]].copy()
        for c in ["WER_微平均", "CER_微平均", "完全匹配通过率"]:
            nc_show[c] = (nc_show[c] * 100).round(2).astype(str) + "%"
        nc_show["平均耗时_秒"] = nc_show["平均耗时_秒"].map(lambda x: f"{x:.3f}s")

    typ = res["typical_errors"]
    typ_show = pd.DataFrame()
    if len(typ) > 0:
        from scripts.text_utils import traditional_to_simplified, normalize_text, normalize_digits, describe_char_errors
        biz_diffs = []
        cer_biz_strs = []
        cer_strict_strs = []
        for _, tr in typ.iterrows():
            rb = normalize_digits(traditional_to_simplified(normalize_text(str(tr["reference_text"]))))
            hb = normalize_digits(traditional_to_simplified(normalize_text(str(tr["actual_text"]))))
            biz_diffs.append(describe_char_errors(rb, hb))
            cer_biz_strs.append(f"{float(tr['cer_biz_norm'])*100:.1f}%")
            cer_strict_strs.append(f"{float(tr['cer'])*100:.1f}%")
        typ_show = pd.DataFrame({
            "用例编号": typ["case_id"].tolist(),
            "模块": typ["module"].tolist(),
            "测试场景": typ["scenario"].tolist(),
            "噪声条件": typ["condition"].tolist(),
            "标准参考文本": typ["reference_text"].tolist(),
            "实际识别文本": typ["actual_text"].tolist(),
            "CER_严格": cer_strict_strs,
            "CER_业务等价": cer_biz_strs,
            "业务等价差异摘要": biz_diffs,
            "语音来源": typ["speech_source"].tolist(),
        })

    analysis_md, suggest_md = _build_problem_analysis_and_suggestions(res, cfg)

    # 场景分布
    prob_dist = pdf["status"].value_counts().to_dict()
    real_cnt = int((pdf["speech_source"] == "real_recording").sum())
    syn_cnt = int((pdf["speech_source"] != "real_recording").sum())

    charts_md = []
    captions = {
        "01_module_cer_wer.png": "各测试模块 CER / WER 对比（主测试条件）",
        "02_module_pass_latency.png": "各模块完全匹配通过率与平均识别耗时",
        "03_noise_snr_robustness.png": "不同噪声环境下识别表现（同批噪声用例同集对照）",
        "04_error_sdi_distribution.png": "字级错误类型（S/D/I）构成与样本匹配分布",
        "05_latency_distribution.png": "单条语音处理耗时分布与 P95 延迟",
        "06_top_error_cases.png": "识别错误率最高的 Top 10 测试用例（按主测试条件统计；第6节典型错误案例表则跨全噪声档位按业务等价优先挑选，故两者选取条件不同）",
        "07_human_error_types.png": "Label Studio 导出标注 7 类错误标签分布",
    }
    for c in charts:
        cap = captions.get(c, c)
        charts_md.append(f"### {cap}\n\n![{cap}](figures/{c})")

    src_show = res['source_summary'][['数据来源', '样本数', 'WER_微平均', 'CER_微平均', '完全匹配通过率', '平均耗时_秒']].copy()
    for c in ['WER_微平均', 'CER_微平均', '完全匹配通过率']:
        src_show[c] = (src_show[c].astype(float) * 100).round(2).astype(str) + '%'
    src_show['平均耗时_秒'] = src_show['平均耗时_秒'].astype(float).map(lambda x: f'{x:.3f}')

    ce_md = res["char_err"].copy()
    if "占全部错误字次比例" in ce_md.columns:
        ce_md["占全部错误字次比例"] = (ce_md["占全部错误字次比例"].astype(float) * 100).map(lambda x: f"{x:.1f}%")
    sd_md = res["sample_dist"].copy()
    if "占比" in sd_md.columns:
        sd_md["占比"] = (sd_md["占比"].astype(float) * 100).map(lambda x: f"{x:.2f}%")

    human_section = ""
    if len(res["human_summary"]) > 0:
        hs = res["human_summary"].copy()
        hs["占人工标签选择比例"] = (hs["占人工标签选择比例"] * 100).map(lambda x: f"{x:.1f}%")
        hs["占全部标签选择比例"] = (hs["占全部标签选择比例"] * 100).map(lambda x: f"{x:.1f}%")
        hdf = res["human_df"]
        auto_n = int(hdf["is_auto_test_submission"].sum()) if "is_auto_test_submission" in hdf.columns else 0
        human_n = len(hdf) - auto_n
        human_section = f"""
### 5.3 Label Studio 标注 7 类错误统计（来自平台真实导出数据）

- 数据来源：`label_studio/exports/` 中由 Label Studio 官方导出接口生成的 JSON，共解析出 **{len(hdf)}** 条已完成标注的记录（一条样本可多选错误类型，多选按标签选择次数计数）。
- **诚实性标注**：其中**人工听音标注 {human_n} 条**，**自动化接口验收测试提交 {auto_n} 条**（仅用于验证“标注提交→导出→报告汇总”闭环可用性，备注字段已明确标记非人工听音结论）。两列分开统计，“占人工标签选择比例”分母为人工听音标签选择总次数，“占全部标签选择比例”分母为两类合计次数。
- 完整标注、修正后文本与“记录性质”列见 `results/test_results.xlsx` 的“LS导出标注明细”Sheet。当前若没有人工听音记录，“人工标注选择次数”一列全部为 0，绝不拿自动验收提交凑数。您在浏览器完成人工听音标注并点 Submit 后，直接双击 **`export_label_studio.bat`**（或运行 `python main.py export-ls`）即可自动导出并刷新本表、图 07 和 Excel。

{_md_table(hs)}
"""
    else:
        human_section = """
### 5.3 关于 7 类语义错误标签（同音词、意图理解、噪声干扰等）的说明

当前 `label_studio/exports/` 下**尚无人工标注导出的 JSON 文件**，因此本节不虚构“同音词错误 X%、意图理解错误 Y%”之类的数据。
请打开 Label Studio（运行项目根目录 `start_label_studio.bat`），对预填好的 Whisper 识别结果进行人工听音复核并勾选以下标签后导出 JSON：
`正确识别`、`语音漏识别`、`同音词错误`、`数字识别错误`、`意图理解错误`、`噪声干扰`、`其他错误`。
导出后再次运行 `python scripts/generate_report.py`，本报告会自动生成上文的 7 类人工标注统计表和图 07。
"""

    content = f"""# {cfg['project_name']} 测试报告
**英文名称**：{cfg['project_name_en']}

> **数据来源与诚信声明（必读）**
> 1. 本报告所有识别文本、耗时、WER、CER、替换/删除/插入次数均来自 **OpenAI Whisper 实际模型推理 + JiWER 真实计算**，无任何手工编造。
> 2. 本次主测试样本共 **{len(pdf)}** 条，其中：
>    - **真人真实录音（`real_recording`）：{real_cnt} 条**；
>    - **合成示例语音（`synthetic_tts`，Windows 系统语音合成）：{syn_cnt} 条**。
> 3. 噪声测试中的背景噪声为程序合成的粉红噪声（模拟风噪/路噪低频特征，`synthetic_pink_noise`），非实车实录噪声；所有加噪样本均已在明细表“数据来源/condition”列中单独标明，可与干净样本及真人录音区分统计。

---

## 1. 测试基本信息

| 项目 | 内容 |
| --- | --- |
| 报告生成时间 | {now_str} |
| Whisper 模型规格 | `{meta_info.get('model_name', cfg['model']['name'])}` |
| 推理计算设备 | `{meta_info.get('device', cfg['model']['device'])}`（GPU: {meta_info.get('gpu_name', '见运行环境')}） |
| PyTorch / CUDA 构建版本 | {meta_info.get('torch_version', '-')} / CUDA {meta_info.get('torch_cuda_build', '-')} |
| 识别语言设定 | `{meta_info.get('language', 'zh')}`（中文） |
| 解码参数 | temperature={meta_info.get('temperature', 0.0)}，beam_size={meta_info.get('beam_size', 5)}，condition_on_previous_text={meta_info.get('condition_on_previous_text', False)}（短指令防串句设定） |
| 模型一次性加载耗时 | {meta_info.get('model_load_time_sec', '-')} 秒（不计入单条识别耗时） |
| 最近一次批量执行时间 | {meta_info.get('last_run_time', '-')} |
| 数据来源拆分 | 真人录音 {real_cnt} 条；合成示例语音 {syn_cnt} 条 |

## 2. 测试样本数量与执行情况

- 测试用例库总用例数：**{cases_total}** 条（覆盖空调、车窗、车门、导航、音乐、电话、车辆状态、模糊语义、多轮对话、噪声环境共 10 大模块）。
- 本次纳入统计的主测试样本数：**{ov['样本数']}** 条（未提供音频且未开启合成示例的用例保持“未执行”，不计入指标分母，防止稀释指标）。
- 全部执行明细记录数（含噪声多档位重复测试）：**{len(res['all_df'])}** 次独立识别调用。
- 测试状态分布：`通过` {prob_dist.get('通过', 0)} 条，`不通过` {prob_dist.get('不通过', 0)} 条，`识别异常` {prob_dist.get('识别异常', 0)} 条。
- 按数据来源拆分表现：

{_md_table(src_show)}

### 2.1 测试场景与优先级分布（主测试样本）

| 测试模块 | 主测试样本数 |
| --- | --- |
""" + "\n".join(f"| {r['测试模块']} | {r['样本数']} |" for _, r in mod_dist.iterrows()) + f"""

优先级分布：
{_md_table(pri_dist)}

## 3. 语音识别核心指标

> 主统计口径：每个测试用例仅计其主测试条件下的一次执行结果，避免加噪多档重复测试稀释分母。

{_md_table(res['overall_readable'])}

## 4. 不同测试场景与噪声环境下的识别表现

### 4.1 各测试模块表现（按 CER 从高到低排序，即错误较多场景排在前面）

{_md_table(ms_show)}

### 4.2 不同噪声环境下的识别表现（同集对照，横向可比）

{nc_show if isinstance(nc_show, str) else _md_table(nc_show)}

> 口径说明：上表仅统计参与过多档噪声测试的同一批固定用例（噪声环境测试模块），分别在干净基线、20dB、10dB、5dB、0dB 粉红噪声下实测，保证不同噪声档位之间样本完全一致，不会出现“拿难题集比分与简单题集比”的偏差。

## 5. 错误类型统计

### 5.1 字级客观错误类型统计（JiWER 计算：替换 S / 删除 D / 插入 I）

{_md_table(ce_md)}

### 5.2 样本级匹配情况分布

{_md_table(sd_md)}
{human_section}

## 6. 典型错误案例（优先选取业务等价归一后仍存在真实识别差异的案例，覆盖各模块与噪声档位）

{_md_table(typ_show)}

> 注：表中错误率优先展示剥离繁简与数字格式后仍有差异的样本。当模型插入/多识别的字数多于参考文本字数时，插入项计入分子，因此 CER 或 WER 可以超过 100%。

## 7. 测试问题分析

{analysis_md}

## 8. 改进建议

{suggest_md}

## 9. 数据分析图表汇总

{chr(10).join(charts_md)}

## 10. 交付物与附件索引

- Excel 测试结果统计表：`results/test_results.xlsx`（含测试用例结果总表、总体指标、模块/场景/噪声统计、错误统计、典型错误、全部执行明细等 Sheet）；若原文件因正被 Excel/预览窗口打开占用而自动另存，请使用 `results/` 下最新的 `test_results_最新_*.xlsx`（或网页端“下载 Excel”按钮，始终下载最新一份）
- CSV 明细与汇总：`results/metrics_detail.csv`、`results/summary_by_module.csv`、`results/summary_by_scenario.csv`、`results/summary_by_noise.csv`、`results/run_details.csv`
- PNG 图表目录：`reports/figures/`
- 测试用例库：`data/test_cases/test_cases.csv` 与 `data/test_cases/test_cases.xlsx`
- 语音识别错误日志（如有异常）：`results/errors.log`
"""
    out_latest = reports_dir / "test_report.md"
    out_latest.write_text(content, encoding="utf-8")
    ts_name = reports_dir / f"测试报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    ts_name.write_text(content, encoding="utf-8")
    return {"report_path": str(out_latest), "archive_path": str(ts_name), "has_data": True, "charts": charts}


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 PNG 图表与 Markdown 测试报告")
    parser.parse_args()
    r = generate_report()
    print(f"测试报告已生成: {r['report_path']}")
    print(f"图表数量: {len(r['charts'])} -> {', '.join(r['charts'])}")


if __name__ == "__main__":
    main()
