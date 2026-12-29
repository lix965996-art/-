# -*- coding: utf-8 -*-
"""
Whisper 解码参数与提示词消融对比实验（scripts/run_ablation.py）

实验设计：
- 在与主测试集完全相同的 120 条样本（9 个常规模块 clean + 噪声环境模块 SNR=10dB）上，
  对照以下 4 种配置（同一模型 small、同一 GPU、同一评价口径）：
  1. baseline        : beam_size=5, 无 initial_prompt（直接复用 results/run_details.csv 主基线）
  2. greedy_b1       : beam_size=1, 无 initial_prompt（评估贪心解码的速度/准确率权衡）
  3. prompt_simp     : beam_size=5, 简体中文格式引导 prompt（验证能否消除繁简字形差异）
  4. prompt_hotword  : beam_size=5, 简体中文引导 + 车载高频热词 prompt（验证垂域词纠偏效果）

输出（不覆盖主测试结果）：
- results/ablation_summary.csv
- results/ablation_details.csv
- reports/figures/08_decoding_ablation.png
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.config_loader import PROJECT_ROOT, load_config, resolve_path
from scripts.speech_recognition import WhisperRecognizer
from scripts.text_utils import compute_pair_metrics

# 配置中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROMPT_SIMP = "以下是普通话智能座舱语音指令，请使用简体中文输出。"
PROMPT_HOTWORD = (
    "以下是普通话智能座舱语音指令，请使用简体中文输出。"
    "常见词汇：空调、除雾、车窗、天窗、遮阳帘、童锁、尾门、蔚县、涪陵、导航、高速、胎压、续航、蓝牙、播放、不要。"
)

EXPERIMENTS = [
    {"exp_id": "greedy_b1", "label": "贪心解码 (beam=1)", "beam_size": 1, "initial_prompt": ""},
    {"exp_id": "prompt_simp", "label": "简体引导 Prompt (beam=5)", "beam_size": 5, "initial_prompt": PROMPT_SIMP},
    {"exp_id": "prompt_hotword", "label": "简体+热词 Prompt (beam=5)", "beam_size": 5, "initial_prompt": PROMPT_HOTWORD},
]


def _load_primary_baseline(cfg: Dict[str, Any]) -> pd.DataFrame:
    run_csv = PROJECT_ROOT / "results" / "run_details.csv"
    df = pd.read_csv(run_csv, encoding="utf-8-sig")
    target_snr = int(cfg["noise"]["target_snr_for_noise_module_db"])
    target_cond = f"SNR_{target_snr}dB"
    mask = ((df["module"] != "噪声环境测试") & (df["condition"] == "clean")) | (
        (df["module"] == "噪声环境测试") & (df["condition"] == target_cond)
    )
    prim = df[mask].copy().reset_index(drop=True)
    if len(prim) != 120:
        print(f"[警告] 主测试样本数为 {len(prim)}（预期 120），将按实际样本数进行对照。")
    return prim


def _summarize_exp(exp_id: str, label: str, df_exp: pd.DataFrame) -> Dict[str, Any]:
    n = len(df_exp)
    ref_chars = df_exp["ref_char_count"].sum()
    err_chars = (df_exp["cer_substitutions"] + df_exp["cer_deletions"] + df_exp["cer_insertions"]).sum()

    ref_chars_dn = df_exp["ref_char_count_dn"].sum()
    err_chars_dn = (df_exp["cer_substitutions_dn"] + df_exp["cer_deletions_dn"] + df_exp["cer_insertions_dn"]).sum()

    ref_chars_biz = df_exp["ref_char_count_biz"].sum()
    err_chars_biz = (df_exp["cer_substitutions_biz"] + df_exp["cer_deletions_biz"] + df_exp["cer_insertions_biz"]).sum()

    exact = int(df_exp["exact_match"].sum())
    exact_biz = int(df_exp["exact_match_biz_norm"].sum())
    simp_only = int((~df_exp["exact_match"].astype(bool) & df_exp["exact_match_simp_only"].astype(bool)).sum())
    real_err = int((~df_exp["exact_match_biz_norm"].astype(bool)).sum())

    lat = df_exp["processing_time_sec"].astype(float).values
    return {
        "exp_id": exp_id,
        "label": label,
        "samples": n,
        "exact_match_cnt": exact,
        "exact_match_rate": round(exact / n, 4),
        "biz_match_cnt": exact_biz,
        "biz_match_rate": round(exact_biz / n, 4),
        "trad_simp_only_cnt": simp_only,
        "real_diff_cnt": real_err,
        "cer_micro": round(err_chars / ref_chars, 4) if ref_chars else 0.0,
        "cer_digit_norm_micro": round(err_chars_dn / ref_chars_dn, 4) if ref_chars_dn else 0.0,
        "cer_biz_norm_micro": round(err_chars_biz / ref_chars_biz, 4) if ref_chars_biz else 0.0,
        "mean_latency_sec": round(float(np.mean(lat)), 4),
        "p50_latency_sec": round(float(np.percentile(lat, 50)), 4),
        "p95_latency_sec": round(float(np.percentile(lat, 95)), 4),
    }


def _plot_ablation(summary_df: pd.DataFrame, out_png: Path) -> None:
    labels = [
        "基线*\n(beam=5)",
        "贪心解码\n(beam=1)",
        "简体引导\n(beam=5)",
        "简体+热词\n(beam=5)",
    ]
    x = np.arange(len(summary_df))
    width = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel 1: CER comparison
    ax = axes[0]
    b1 = ax.bar(x - width, summary_df["cer_micro"] * 100, width, label="严格 CER", color="#3B6EA5")
    b2 = ax.bar(x, summary_df["cer_digit_norm_micro"] * 100, width, label="数字归一 CER", color="#6DA3D8")
    b3 = ax.bar(x + width, summary_df["cer_biz_norm_micro"] * 100, width, label="业务等价 CER", color="#E07A5F")
    ax.set_title("字错误率 CER 对比（越低越好）", fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("CER (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, frameon=False)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_ylim(0, max(summary_df["cer_micro"].max() * 100 * 1.25, 10))

    # Panel 2: Exact match rate
    ax = axes[1]
    m1 = ax.bar(x - 0.18, summary_df["exact_match_rate"] * 100, 0.34, label="严格完全匹配率 (%)", color="#2A9D8F")
    m2 = ax.bar(x + 0.18, summary_df["biz_match_rate"] * 100, 0.34, label="业务等价匹配率 (%)", color="#8AB17D")
    ax.set_title("句子完全匹配率对比（越高越好）", fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("匹配率 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, frameon=False)
    for bars in (m1, m2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, 100)

    # Panel 3: Latency (Mean / P95)
    ax = axes[2]
    l1 = ax.bar(x - 0.18, summary_df["mean_latency_sec"], 0.34, label="平均耗时 (s)", color="#5C6B73")
    l2 = ax.bar(x + 0.18, summary_df["p95_latency_sec"], 0.34, label="P95 耗时 (s)", color="#F4A261")
    ax.set_title("单句识别耗时对比（越低越好）", fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("耗时 (秒)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, frameon=False)
    for bars in (l1, l2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}s", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, summary_df["p95_latency_sec"].max() * 1.25)

    fig.suptitle(
        "Whisper small 解码参数与提示词消融实验（同集 N=120，RTX 5060 GPU，合成示例语音）",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "* 注：基线结果复用 results/run_details.csv 历史批次（当时耗时受电源/GPU频率波动影响）；其余 3 组为同批预热连续推理测得。",
        ha="center",
        fontsize=8.5,
        color="#666666",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    baseline = _load_primary_baseline(cfg)
    baseline["exp_id"] = "baseline"

    all_details: List[pd.DataFrame] = [baseline]
    summaries: List[Dict[str, Any]] = [_summarize_exp("baseline", "基线 (beam=5, 无prompt)", baseline)]

    rec = WhisperRecognizer(cfg=cfg)
    rec.load_model()
    print(f"已加载 Whisper {rec.model_name} ({rec.device})，耗时 {rec.model_load_time_sec}s")
    # 预热一次 GPU，避免首个实验首条样本承担 CUDA 初始化开销
    warmup_audio = resolve_path(baseline.iloc[0]["audio_path"])
    rec.transcribe_one(warmup_audio, beam_size=1, initial_prompt="")

    for exp in EXPERIMENTS:
        t_start = time.perf_counter()
        rows: List[Dict[str, Any]] = []
        print(f"\n>>> 运行实验：{exp['exp_id']} ({exp['label']})，共 {len(baseline)} 条...")
        for _, row in baseline.iterrows():
            ap = resolve_path(row["audio_path"])
            r = rec.transcribe_one(
                ap,
                beam_size=exp["beam_size"],
                initial_prompt=exp["initial_prompt"],
            )
            m = compute_pair_metrics(str(row["reference_text"]), r["text"])
            rows.append(
                {
                    "exp_id": exp["exp_id"],
                    "case_id": row["case_id"],
                    "module": row["module"],
                    "condition": row["condition"],
                    "audio_path": row["audio_path"],
                    "reference_text": row["reference_text"],
                    "actual_text": r["text"],
                    "processing_time_sec": r["processing_time_sec"],
                    "success": int(r["success"]),
                    "cer": m["cer"],
                    "cer_digit_norm": m["cer_digit_norm"],
                    "cer_biz_norm": m["cer_biz_norm"],
                    "wer": m["wer"],
                    "cer_substitutions": m["cer_substitutions"],
                    "cer_deletions": m["cer_deletions"],
                    "cer_insertions": m["cer_insertions"],
                    "ref_char_count": m["ref_char_count"],
                    "cer_substitutions_dn": m["cer_substitutions_dn"],
                    "cer_deletions_dn": m["cer_deletions_dn"],
                    "cer_insertions_dn": m["cer_insertions_dn"],
                    "ref_char_count_dn": m["ref_char_count_dn"],
                    "cer_substitutions_biz": m["cer_substitutions_biz"],
                    "cer_deletions_biz": m["cer_deletions_biz"],
                    "cer_insertions_biz": m["cer_insertions_biz"],
                    "ref_char_count_biz": m["ref_char_count_biz"],
                    "exact_match": m["exact_match"],
                    "exact_match_digit_norm": m["exact_match_digit_norm"],
                    "exact_match_simp_only": m["exact_match_simp_only"],
                    "exact_match_biz_norm": m["exact_match_biz_norm"],
                }
            )
        df_exp = pd.DataFrame(rows)
        all_details.append(df_exp)
        s = _summarize_exp(exp["exp_id"], exp["label"], df_exp)
        summaries.append(s)
        print(
            f"    完成耗时 {time.perf_counter()-t_start:.1f}s | "
            f"严格CER={s['cer_micro']*100:.2f}% | 业务等价CER={s['cer_biz_norm_micro']*100:.2f}% | "
            f"严格全对={s['exact_match_cnt']}/{s['samples']} | 纯繁简差={s['trad_simp_only_cnt']} | "
            f"均值={s['mean_latency_sec']:.3f}s P95={s['p95_latency_sec']:.3f}s"
        )

    summary_df = pd.DataFrame(summaries)
    out_sum = PROJECT_ROOT / "results" / "ablation_summary.csv"
    out_det = PROJECT_ROOT / "results" / "ablation_details.csv"
    out_png = PROJECT_ROOT / "reports" / "figures" / "08_decoding_ablation.png"

    summary_df.to_csv(out_sum, index=False, encoding="utf-8-sig")
    common_cols = [
        "exp_id", "case_id", "module", "condition", "audio_path",
        "reference_text", "actual_text", "processing_time_sec", "success",
        "cer", "cer_digit_norm", "cer_biz_norm", "wer",
        "exact_match", "exact_match_digit_norm", "exact_match_simp_only", "exact_match_biz_norm",
    ]
    pd.concat([d[common_cols] for d in all_details], ignore_index=True).to_csv(out_det, index=False, encoding="utf-8-sig")
    _plot_ablation(summary_df, out_png)

    print("\n===== 消融实验汇总 =====")
    print(summary_df.to_string(index=False))
    print(f"\n已保存:\n- {out_sum}\n- {out_det}\n- {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
