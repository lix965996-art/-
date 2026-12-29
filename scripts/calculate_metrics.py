# -*- coding: utf-8 -*-
"""
基于 JiWER 的语音识别测试指标计算与汇总导出。

计算口径（全部公开透明，不伪造数据）：
1. 主统计集合（主测试执行口径）：每个测试用例取其在 test_cases.csv “音频文件路径”对应的那次执行结果
   （若该用例有主条件重跑，则取最新 run_timestamp 对应记录），保证 N 条用例对应 N 个独立样本，不重复计数。
2. 词错误率 WER（中文需先 jieba 分词）：
   - 微平均 WER_micro = Σ(词替换S_w + 词删除D_w + 词插入I_w) / Σ(参考文本词数 N_w)   [主口径]
   - 宏平均 WER_macro = 各条样本 WER 的算术平均值                                    [参考对照]
3. 字错误率 CER（中文按单字粒度，先归一化去标点去空格、英文小写）：
   - 微平均 CER_micro = Σ(字替换S + 字删除D + 字插入I) / Σ(参考字符数 N)              [主口径]
   - CER_数字归一微平均：将中文数字写法转成阿拉伯数字后再算字错误率，用于剥离“26 vs 二十六”纯格式差异。
4. 识别运行成功率 = 正常返回识别结果（未报错）的样本数 / 已执行样本总数（工程稳定性口径）。
5. 完全匹配通过率 = 严格归一化后识别文本与参考文本完全一致的样本数 / 已执行样本总数（体验质量口径）。
6. 测试用例通过率 = 状态为“通过”的样本数 / 已执行样本总数（受 config.metrics.pass_cer_threshold 控制，默认阈值0）。
7. 平均识别耗时 = 成功样本 processing_time_sec 的算术平均值（秒），另统计 P50 / P95 / 最大 / 最小值。
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from scripts.config_loader import PROJECT_ROOT, load_config, resolve_path
from scripts.label_studio_helper import load_human_annotations, summarize_human_error_types
from scripts.text_utils import compute_pair_metrics

INT_COLS = [
    "success", "cer_substitutions", "cer_deletions", "cer_insertions", "ref_char_count",
    "cer_substitutions_dn", "cer_deletions_dn", "cer_insertions_dn", "ref_char_count_dn",
    "cer_substitutions_biz", "cer_deletions_biz", "cer_insertions_biz", "ref_char_count_biz",
    "wer_substitutions", "wer_deletions", "wer_insertions", "ref_word_count",
]
FLOAT_COLS = ["processing_time_sec", "wer", "cer", "cer_digit_norm", "cer_biz_norm"]
BOOL_COLS = ["exact_match", "exact_match_digit_norm", "exact_match_simp_only", "exact_match_biz_norm"]


def safe_div(n: float, d: float) -> float:
    return float(n) / float(d) if d else 0.0


def load_run_details(cfg: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    p = resolve_path(cfg["paths"]["results_dir"]) / "run_details.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if len(df) == 0:
        return df
    # 基于保存的真实识别原文（actual_text）与参考文本重新计算指标字段：
    # 保证归一化口径升级后汇总口径一致，同时绝不改动原始识别文本、耗时与执行时间戳。
    refreshed = [compute_pair_metrics(r, h) for r, h in zip(df["reference_text"], df["actual_text"])]
    mdf = pd.DataFrame(refreshed)
    for col in mdf.columns:
        if col in df.columns:
            df[col] = mdf[col].values
        else:
            df[col] = mdf[col].values
    for c in INT_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    for c in FLOAT_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(float)
    for c in BOOL_COLS:
        if c in df.columns:
            df[c] = df[c].astype(str).str.lower().isin(["true", "1", "yes"])
    return df


def select_primary_runs(all_df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    选出每个用例对应 test_cases.csv 当前结果的那一次执行记录（主测试样本集）。
    """
    if all_df is None or len(all_df) == 0:
        return pd.DataFrame()
    cases_csv = resolve_path(cfg["paths"]["test_cases_csv"])
    if not cases_csv.exists():
        # 没有总表时按 case_id + condition 去重
        return all_df.drop_duplicates(subset=["case_id", "condition"], keep="last").copy()

    cdf = pd.read_csv(cases_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    selected = []
    for _, crow in cdf.iterrows():
        cid = crow["测试用例编号"]
        ap = crow["音频文件路径"]
        sub = all_df[all_df["case_id"] == cid]
        if len(sub) == 0:
            continue
        if ap:
            sub_ap = sub[sub["audio_path"] == ap]
            if len(sub_ap) > 0:
                sub = sub_ap
        # 同一用例同一音频可能跑过多次，取 run_timestamp 最新的一条
        sub = sub.sort_values("run_timestamp")
        selected.append(sub.iloc[-1])
    return pd.DataFrame(selected).reset_index(drop=True) if selected else pd.DataFrame()


def compute_aggregate_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """对给定的样本集合计算汇总指标（微平均 + 宏平均 + 耗时 + 错误构成）。"""
    n_total = len(df)
    if n_total == 0:
        return {
            "样本数": 0, "运行成功数": 0, "运行成功率": 0.0, "完全匹配通过率": 0.0, "业务等价完全匹配率": 0.0, "测试用例通过率": 0.0,
            "WER_微平均": 0.0, "WER_宏平均": 0.0, "CER_微平均": 0.0, "CER_数字归一微平均": 0.0, "CER_业务等价参考微平均": 0.0, "CER_宏平均": 0.0,
            "平均耗时_秒": 0.0, "P50耗时_秒": 0.0, "P95耗时_秒": 0.0, "最大耗时_秒": 0.0, "最小耗时_秒": 0.0,
            "字替换S": 0, "字删除D_漏识别": 0, "字插入I_多识别": 0, "字错误总数S+D+I": 0, "参考总字符数": 0,
            "词替换S_w": 0, "词删除D_w": 0, "词插入I_w": 0, "参考总词数": 0,
        }

    succ = df[df["success"] == 1]
    n_succ = len(succ)
    s_c = int(succ["cer_substitutions"].sum())
    d_c = int(succ["cer_deletions"].sum())
    i_c = int(succ["cer_insertions"].sum())
    n_char = int(succ["ref_char_count"].sum())

    s_w = int(succ["wer_substitutions"].sum())
    d_w = int(succ["wer_deletions"].sum())
    i_w = int(succ["wer_insertions"].sum())
    n_word = int(succ["ref_word_count"].sum())

    s_dn = int(succ["cer_substitutions_dn"].sum())
    d_dn = int(succ["cer_deletions_dn"].sum())
    i_dn = int(succ["cer_insertions_dn"].sum())
    n_char_dn = int(succ["ref_char_count_dn"].sum())

    s_biz = int(succ["cer_substitutions_biz"].sum())
    d_biz = int(succ["cer_deletions_biz"].sum())
    i_biz = int(succ["cer_insertions_biz"].sum())
    n_char_biz = int(succ["ref_char_count_biz"].sum())

    times = succ["processing_time_sec"].values if n_succ else np.array([0.0])

    return {
        "样本数": int(n_total),
        "运行成功数": int(n_succ),
        "运行成功率": round(safe_div(n_succ, n_total), 4),
        "完全匹配通过率": round(safe_div(int(succ["exact_match"].sum()), n_total), 4),
        "业务等价完全匹配率": round(safe_div(int(succ["exact_match_biz_norm"].sum()), n_total), 4),
        "测试用例通过率": round(safe_div(int((df["status"] == "通过").sum()), n_total), 4),
        "WER_微平均": round(safe_div(s_w + d_w + i_w, n_word), 4),
        "WER_宏平均": round(float(succ["wer"].mean()) if n_succ else 0.0, 4),
        "CER_微平均": round(safe_div(s_c + d_c + i_c, n_char), 4),
        "CER_数字归一微平均": round(safe_div(s_dn + d_dn + i_dn, n_char_dn), 4),
        "CER_业务等价参考微平均": round(safe_div(s_biz + d_biz + i_biz, n_char_biz), 4),
        "CER_宏平均": round(float(succ["cer"].mean()) if n_succ else 0.0, 4),
        "平均耗时_秒": round(float(np.mean(times)), 4),
        "P50耗时_秒": round(float(np.percentile(times, 50)), 4),
        "P95耗时_秒": round(float(np.percentile(times, 95)), 4),
        "最大耗时_秒": round(float(np.max(times)), 4),
        "最小耗时_秒": round(float(np.min(times)), 4),
        "字替换S": s_c,
        "字删除D_漏识别": d_c,
        "字插入I_多识别": i_c,
        "字错误总数S+D+I": s_c + d_c + i_c,
        "参考总字符数": n_char,
        "词替换S_w": s_w,
        "词删除D_w": d_w,
        "词插入I_w": i_w,
        "参考总词数": n_word,
    }


def metrics_to_readable_table(m: Dict[str, float], cfg: Dict[str, Any]) -> pd.DataFrame:
    pass_th = cfg["metrics"]["pass_cer_threshold"]
    defs = [
        ("样本数", m["样本数"], "当前统计范围内参与统计的测试用例数（每用例计1次主测试）"),
        ("运行成功数", m["运行成功数"], "未抛出异常、正常返回识别结果的样本数"),
        ("识别运行成功率", f"{m['运行成功率']*100:.2f}%", "运行成功数 / 样本数（工程可用性口径）"),
        ("完全匹配通过率", f"{m['完全匹配通过率']*100:.2f}%", "去标点去空白且英文小写后与参考文本完全一致的样本数 / 样本数（体验质量口径）"),
        ("测试用例通过率", f"{m['测试用例通过率']*100:.2f}%", f"CER ≤ {pass_th} 判为“通过”的样本数 / 样本数（阈值见 config.json）"),
        ("WER（词错误率，微平均）", f"{m['WER_微平均']*100:.2f}%", "jieba 分词后：Σ(词S+词D+词I) / Σ(参考词数)（语料库级主口径）"),
        ("WER（词错误率，宏平均）", f"{m['WER_宏平均']*100:.2f}%", "各条样本 WER 的算术平均（参考对照口径）"),
        ("CER（字错误率，微平均）", f"{m['CER_微平均']*100:.2f}%", "单字粒度（去标点去空格）：Σ(字S+字D+字I) / Σ(参考字数)（主口径）"),
        ("CER（数字归一参考口径）", f"{m['CER_数字归一微平均']*100:.2f}%", "将“二十六”等中文数字及“百分之X”转阿拉伯数字后计算的 CER，剥离数字书写格式差异"),
        ("CER（业务等价参考口径）", f"{m['CER_业务等价参考微平均']*100:.2f}%", "在数字归一基础上再做繁体转简体（zhconv），剥离简繁书写与数字格式后的参考字错误率（非严格口径）"),
        ("业务等价完全匹配率（参考）", f"{m['业务等价完全匹配率']*100:.2f}%", "繁简归一+数字归一后完全一致的样本比例（参考口径；测试状态通过与否仍按严格口径判定）"),
        ("CER（宏平均）", f"{m['CER_宏平均']*100:.2f}%", "各条样本 CER 的算术平均（参考对照口径）"),
        ("平均识别耗时", f"{m['平均耗时_秒']:.3f} 秒", "成功样本从调用 transcribe 到返回的墙钟耗时均值（含音频解码与推理，不含模型加载）"),
        ("P50 / P95 识别耗时", f"{m['P50耗时_秒']:.3f}s / {m['P95耗时_秒']:.3f}s", "耗时中位数与 95 分位（95% 的样本耗时不超过 P95，反映长尾延迟）"),
        ("最大 / 最小耗时", f"{m['最大耗时_秒']:.3f}s / {m['最小耗时_秒']:.3f}s", "单条识别耗时极值"),
        ("字级错误构成 (S/D/I)", f"替换 {m['字替换S']} / 漏识别 {m['字删除D_漏识别']} / 多识别 {m['字插入I_多识别']}", f"总错误字次数 S+D+I = {m['字错误总数S+D+I']}，参考总字符数 N = {m['参考总字符数']}"),
        ("词级错误构成 (S/D/I)", f"替换 {m['词替换S_w']} / 删除 {m['词删除D_w']} / 插入 {m['词插入I_w']}", f"总错误词次数 = {m['词替换S_w']+m['词删除D_w']+m['词插入I_w']}，参考总词数 = {m['参考总词数']}"),
    ]
    return pd.DataFrame(defs, columns=["指标名称", "指标数值", "计算口径说明"])


def build_module_summary(primary_df: pd.DataFrame) -> pd.DataFrame:
    if len(primary_df) == 0:
        return pd.DataFrame()
    total_errors = sum(compute_aggregate_metrics(g)["字错误总数S+D+I"] for _, g in primary_df.groupby("module"))
    rows = []
    for mod, g in primary_df.groupby("module", sort=False):
        m = compute_aggregate_metrics(g)
        rows.append({
            "测试模块": mod,
            **m,
            "错误数占全体比例": round(safe_div(m["字错误总数S+D+I"], total_errors), 4),
        })
    out = pd.DataFrame(rows)
    out = out.sort_values("CER_微平均", ascending=False).reset_index(drop=True)
    return out


def build_scenario_summary(primary_df: pd.DataFrame) -> pd.DataFrame:
    if len(primary_df) == 0:
        return pd.DataFrame()
    rows = []
    for (mod, sc), g in primary_df.groupby(["module", "scenario"], sort=False):
        m = compute_aggregate_metrics(g)
        rows.append({"测试模块": mod, "测试场景": sc, **m})
    out = pd.DataFrame(rows)
    return out.sort_values(["CER_微平均", "测试模块"], ascending=[False, True]).reset_index(drop=True)


def build_noise_summary(all_df: pd.DataFrame, primary_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    返回两个噪声统计表：
    1) controlled：同集对照口径——只统计参与过加噪测试的那批固定 case_id，在各 SNR 档位下的表现（横向可比）；
    2) overall_condition：全量执行明细按 condition 分组汇总（注意各条件样本范围可能不同，仅作明细参考）。
    """
    if len(all_df) == 0:
        return pd.DataFrame(), pd.DataFrame()

    noisy_case_ids = set(all_df[all_df["condition"] != "clean"]["case_id"].tolist())
    controlled_rows = []
    if noisy_case_ids:
        sub = all_df[all_df["case_id"].isin(noisy_case_ids)].copy()
        # 每个 (case_id, condition) 只保留最新一次执行
        sub = sub.sort_values("run_timestamp").drop_duplicates(subset=["case_id", "condition"], keep="last")
        order_map = {"clean": -1}
        conds = list(sub["condition"].unique())
        def _snr_sort_key(c: str):
            if c == "clean":
                return 9999.0
            try:
                return float(c.replace("SNR_", "").replace("dB", ""))
            except Exception:
                return -1.0
        conds_sorted = sorted(conds, key=_snr_sort_key, reverse=True)
        for c in conds_sorted:
            g = sub[sub["condition"] == c]
            m = compute_aggregate_metrics(g)
            label = "干净语音（基线）" if c == "clean" else c.replace("SNR_", "SNR = ").replace("dB", " dB")
            snr_val = "clean" if c == "clean" else c.replace("SNR_", "").replace("dB", "")
            controlled_rows.append({
                "噪声条件": label,
                "SNR_dB数值": snr_val,
                "condition_key": c,
                "对照样本说明": f"同一批 {len(noisy_case_ids)} 条噪声测试用例",
                **m,
            })
        # 计算相对干净基线的 CER 增幅（百分点）
        base_cer = controlled_rows[0]["CER_微平均"] if controlled_rows else 0.0
        for r in controlled_rows:
            r["相对干净基线CER变化_百分点"] = round((r["CER_微平均"] - base_cer) * 100, 2)
    controlled_df = pd.DataFrame(controlled_rows)

    overall_rows = []
    for c, g in all_df.groupby("condition", sort=False):
        m = compute_aggregate_metrics(g)
        overall_rows.append({"噪声条件(condition)": c, "用例范围": "该条件下全部已执行样本", **m})
    overall_df = pd.DataFrame(overall_rows)
    return controlled_df, overall_df


def build_auto_error_summary(primary_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    客观错误统计（不含主观猜测）：
    表1：字符级 S/D/I 客观错误次数与占比；
    表2：样本级匹配情况分布（字面完全一致 / 仅数字格式差异 / 存在其他识别差异）。
    """
    if len(primary_df) == 0:
        return pd.DataFrame(), pd.DataFrame()
    m = compute_aggregate_metrics(primary_df)
    tot_err = m["字错误总数S+D+I"]
    char_err_df = pd.DataFrame([
        {"客观错误类别": "替换错误 (Substitution)", "错误次数": m["字替换S"], "占全部错误字次比例": round(safe_div(m["字替换S"], tot_err), 4), "含义": "参考字被识别成了另一个字（如 窗→床）"},
        {"客观错误类别": "删除/漏识别 (Deletion)", "错误次数": m["字删除D_漏识别"], "占全部错误字次比例": round(safe_div(m["字删除D_漏识别"], tot_err), 4), "含义": "参考文本中的字没有被识别出来（如漏掉句尾字）"},
        {"客观错误类别": "插入/多识别 (Insertion)", "错误次数": m["字插入I_多识别"], "占全部错误字次比例": round(safe_div(m["字插入I_多识别"], tot_err), 4), "含义": "识别结果多出了参考文本中没有的字（常见于语气词/幻听）"},
    ])

    succ = primary_df[primary_df["success"] == 1]
    n = len(primary_df)
    em = succ["exact_match"]
    em_simp = succ["exact_match_simp_only"]
    em_dn = succ["exact_match_digit_norm"]
    em_biz = succ["exact_match_biz_norm"]

    c1 = int(em.sum())
    c2 = int((~em & em_simp).sum())
    c3 = int((~em & ~em_simp & em_dn).sum())
    c4 = int((~em & ~em_simp & ~em_dn & em_biz).sum())
    c5 = int((~em_biz).sum())
    c6 = int((primary_df["success"] == 0).sum())
    # 上述 6 类互斥且完备（c5 包含所有未达业务等价一致的样本，故需从 c5 中排除前面已覆盖的项）
    # 重新用互斥公式精确切分，确保总和严格等于样本数 n：
    c5 = int((~em & ~em_biz).sum())  # 所有未业务等价一致的样本（均为非严格一致）
    # 重新校验 c1+c2+c3+c4+c5 == len(succ)
    assert c1 + c2 + c3 + c4 + c5 == len(succ), "样本互斥分类总和不等于成功样本数"

    sample_dist_df = pd.DataFrame([
        {"样本匹配情况": "1. 严格字面完全一致", "样本数": c1, "占比": round(safe_div(c1, n), 4), "说明": "去标点空白、保留数字小数点后与参考一字不差"},
        {"样本匹配情况": "2. 仅繁简字形差异", "样本数": c2, "占比": round(safe_div(c2, n), 4), "说明": "如 關窗 vs 关窗，繁体转简体后完全一致，无听音错误"},
        {"样本匹配情况": "3. 仅数字/百分比格式差异", "样本数": c3, "占比": round(safe_div(c3, n), 4), "说明": "如 两/二、中文数字 vs 阿拉伯数字，数字归一后一致"},
        {"样本匹配情况": "4. 繁简+数字混合格式差异", "样本数": c4, "占比": round(safe_div(c4, n), 4), "说明": "同时含繁体字与数字格式差异，业务等价归一后一致"},
        {"样本匹配情况": "5. 存在真实识别差异（业务等价后仍不一致）", "样本数": c5, "占比": round(safe_div(c5, n), 4), "说明": "剥离繁简与数字格式后仍有替换/漏字/多字，建议导入 Label Studio 人工归因"},
        {"样本匹配情况": "6. 识别执行报错（未返回有效结果）", "样本数": c6, "占比": round(safe_div(c6, n), 4), "说明": "程序异常失败，查看 results/errors.log"},
    ])
    return char_err_df, sample_dist_df


def pick_typical_errors(source_df: pd.DataFrame, count: int = 12) -> pd.DataFrame:
    """
    挑选有代表性的典型错误案例（用于报告展示）：
    优先选择【业务等价归一（繁简+数字）后仍有真实识别差异】的案例，避免被纯繁简字形差异占满；
    尽量覆盖不同模块、不同噪声条件（clean 与多档 SNR 都可入选）与不同错误形态。
    """
    if source_df is None or len(source_df) == 0:
        return pd.DataFrame()
    fails = source_df[source_df["cer"] > 0].copy()
    if len(fails) == 0:
        return fails.head(0)
    biz_fails = fails[fails["exact_match_biz_norm"] == False]  # noqa: E712
    pool = biz_fails if len(biz_fails) >= min(count, 6) else fails
    pool = pool.sort_values(["cer_biz_norm", "cer"], ascending=[False, False])

    picked: List[Any] = []
    seen_mod_count: Dict[str, int] = {}
    seen_scenarios = set()
    # 第一轮：每个模块最多选 2 条且场景不重复，优先覆盖不同模块
    for idx, r in pool.iterrows():
        if len(picked) >= count:
            break
        mod = r["module"]
        sc = (mod, r["scenario"])
        if seen_mod_count.get(mod, 0) >= 2 or sc in seen_scenarios:
            continue
        # 保证纯噪声多档极端案例至少能入选一些：直接按高分与多样性
        picked.append(idx)
        seen_mod_count[mod] = seen_mod_count.get(mod, 0) + 1
        seen_scenarios.add(sc)
    # 补足剩余名额
    for idx in pool.index:
        if len(picked) >= count:
            break
        if idx not in picked:
            picked.append(idx)
    out = source_df.loc[picked].copy()
    return out



def _write_excel_no_lock_crash(write_fn, xlsx_path: Path) -> Path:
    """
    防止文件占用导致整个测试报告流程中断：
    如果目标 Excel 正被 Excel 软件或预览窗口打开锁定（PermissionError），
    自动另存为带时间戳的新 Excel 文件，不抛错中断指标/图表/报告流程。
    返回实际写成的文件路径。
    """
    try:
        write_fn(xlsx_path)
        return xlsx_path
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback = xlsx_path.with_name(f"{xlsx_path.stem}_最新_{ts}.xlsx")
        write_fn(fallback)
        print(f"[Excel提示] 原文件正被预览或 Excel 占用，已自动另存为：{fallback}")
        return fallback


def _style_excel(writer: pd.ExcelWriter, red_status_sheets: Tuple[str, ...] = ()) -> None:
    header_fill = PatternFill(start_color="ECEEF0", end_color="ECEEF0", fill_type="solid")
    header_font = Font(color="1F2329", bold=True)
    header_bottom_border = Border(bottom=Side(style="thin", color="A6AAAF"))
    red_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
    red_font = Font(color="9C0006")

    for sheet_name, ws in writer.sheets.items():
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.border = header_bottom_border
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        # 估算列宽
        for col_idx in range(1, ws.max_column + 1):
            max_len = 0
            for row_idx in range(1, min(ws.max_row, 80) + 1):
                val = ws.cell(row=row_idx, column=col_idx).value
                if val is not None:
                    # 中文字符宽度按 2 估算
                    s = str(val)
                    length = sum(2 if ord(ch) > 127 else 1 for ch in s)
                    max_len = max(max_len, min(length, 70))
            ws.column_dimensions[get_column_letter(col_idx)].width = max(12, min(max_len + 4, 60))

        if sheet_name in red_status_sheets:
            headers = [c.value for c in ws[1]]
            if "测试状态" in headers:
                st_col = headers.index("测试状态") + 1
                for row_idx in range(2, ws.max_row + 1):
                    cell = ws.cell(row=row_idx, column=st_col)
                    if cell.value in ("不通过", "识别异常"):
                        cell.fill = red_fill
                        cell.font = red_font


def run_analysis(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or load_config()
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    all_df = load_run_details(cfg)
    primary_df = select_primary_runs(all_df, cfg)

    if len(primary_df) == 0:
        # 没有任何真实执行结果：只输出说明文件，绝不伪造任何指标
        notice = "尚未执行任何语音识别测试（results/run_details.csv 为空）。所有指标均为未测状态，本系统绝不生成伪造准确率。"
        (results_dir / "NO_TEST_DATA.txt").write_text(notice, encoding="utf-8")
        raise FileNotFoundError(notice)

    no_test_flag = results_dir / "NO_TEST_DATA.txt"
    if no_test_flag.exists():
        no_test_flag.unlink()

    overall = compute_aggregate_metrics(primary_df)
    overall_readable = metrics_to_readable_table(overall, cfg)
    module_summary = build_module_summary(primary_df)
    scenario_summary = build_scenario_summary(primary_df)
    noise_controlled, noise_overall = build_noise_summary(all_df, primary_df)
    char_err_df, sample_dist_df = build_auto_error_summary(primary_df)
    typical_df = pick_typical_errors(all_df, count=12)

    # 人工标注（若已从 Label Studio 导出 JSON 到 label_studio/exports/）
    df_human = load_human_annotations()
    if len(df_human) > 0 and "is_auto_test_submission" in df_human.columns:
        df_human.insert(0, "记录性质", df_human["is_auto_test_submission"].map({True: "接口验收自动提交(非人工听音)", False: "人工听音标注"}))
    human_summary = summarize_human_error_types(df_human) if len(df_human) > 0 else pd.DataFrame()

    # 数据来源分布表（清晰区分真人录音与合成示例）
    source_summary = []
    for src, g in primary_df.groupby("data_source_cn", sort=False):
        m = compute_aggregate_metrics(g)
        source_summary.append({"数据来源": src, **m})
    source_df = pd.DataFrame(source_summary)

    # 导出 CSV（UTF-8 BOM，Excel 直接双击打开不乱码）
    module_summary.to_csv(results_dir / "summary_by_module.csv", index=False, encoding="utf-8-sig")
    scenario_summary.to_csv(results_dir / "summary_by_scenario.csv", index=False, encoding="utf-8-sig")
    noise_controlled.to_csv(results_dir / "summary_by_noise.csv", index=False, encoding="utf-8-sig")
    char_err_df.to_csv(results_dir / "error_char_sdi.csv", index=False, encoding="utf-8-sig")
    sample_dist_df.to_csv(results_dir / "error_sample_distribution.csv", index=False, encoding="utf-8-sig")
    primary_df.to_csv(results_dir / "metrics_detail.csv", index=False, encoding="utf-8-sig")

    # 保存补齐新口径列后的执行明细 CSV（原始识别文本、耗时、时间戳均未改动）
    all_df.to_csv(results_dir / "run_details.csv", index=False, encoding="utf-8-sig")

    # 测试用例总表（优先读取回填后的 test_cases.csv，保持用户要求的列结构，并同步最新口径的计算列）
    cases_csv = resolve_path(cfg["paths"]["test_cases_csv"])
    cases_df = pd.read_csv(cases_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig") if cases_csv.exists() else primary_df.copy()
    if len(cases_df) > 0 and "测试用例编号" in cases_df.columns:
        pmap = primary_df.set_index("case_id")
        for idx_c in cases_df.index:
            cid = cases_df.at[idx_c, "测试用例编号"]
            if cid in pmap.index:
                pr = pmap.loc[cid]
                if isinstance(pr, pd.DataFrame):
                    pr = pr.iloc[0]
                cases_df.at[idx_c, "CER_字错误率"] = f"{pr['cer']:.4f}"
                cases_df.at[idx_c, "WER_词错误率"] = f"{pr['wer']:.4f}"
                cases_df.at[idx_c, "CER_数字归一参考"] = f"{pr['cer_digit_norm']:.4f}"
        cases_df["CER_业务等价参考"] = ""
        for idx_c in cases_df.index:
            cid = cases_df.at[idx_c, "测试用例编号"]
            if cid in pmap.index:
                pr = pmap.loc[cid]
                if isinstance(pr, pd.DataFrame):
                    pr = pr.iloc[0]
                cases_df.at[idx_c, "CER_业务等价参考"] = f"{pr['cer_biz_norm']:.4f}"
        cases_df.to_csv(cases_csv, index=False, encoding="utf-8-sig")

    xlsx_path = results_dir / "test_results.xlsx"

    def _do_write_excel(target_path):
        with pd.ExcelWriter(target_path, engine="openpyxl") as writer:
            cases_df.to_excel(writer, index=False, sheet_name="测试用例结果总表")
            overall_readable.to_excel(writer, index=False, sheet_name="总体指标汇总")
            source_df.to_excel(writer, index=False, sheet_name="数据来源拆分")
            module_summary.to_excel(writer, index=False, sheet_name="各模块表现")
            scenario_summary.to_excel(writer, index=False, sheet_name="细分场景表现")
            noise_controlled.to_excel(writer, index=False, sheet_name="噪声环境同集对比")
            char_err_df.to_excel(writer, index=False, sheet_name="字级错误SDI统计", startrow=0)
            sample_dist_df.to_excel(writer, index=False, sheet_name="样本匹配分布")
            if len(human_summary) > 0:
                human_summary.to_excel(writer, index=False, sheet_name="LS标注7类错误统计")
                df_human.to_excel(writer, index=False, sheet_name="LS导出标注明细")
            typical_df.to_excel(writer, index=False, sheet_name="典型错误案例")
            all_df.to_excel(writer, index=False, sheet_name="全部执行明细")
            _style_excel(writer, red_status_sheets=("测试用例结果总表",))

    actual_xlsx = _write_excel_no_lock_crash(_do_write_excel, xlsx_path)

    return {
        "overall": overall,
        "overall_readable": overall_readable,
        "primary_df": primary_df,
        "all_df": all_df,
        "source_summary": source_df,
        "module_summary": module_summary,
        "scenario_summary": scenario_summary,
        "noise_controlled": noise_controlled,
        "noise_overall": noise_overall,
        "char_err": char_err_df,
        "sample_dist": sample_dist_df,
        "human_df": df_human,
        "human_summary": human_summary,
        "typical_errors": typical_df,
        "excel_path": str(actual_xlsx),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="计算语音识别指标并导出 CSV / Excel")
    parser.parse_args()
    res = run_analysis()
    print("===== 总体指标汇总（主测试口径） =====")
    print(res["overall_readable"].to_string(index=False))
    print(f"\nExcel 统计表已导出: {res['excel_path']}")


if __name__ == "__main__":
    main()
