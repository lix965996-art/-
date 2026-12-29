# -*- coding: utf-8 -*-
"""
Label Studio 辅助工具：
1. 从测试结果生成 Label Studio 可导入的 JSON 任务文件（包含音频地址、参考文本、Whisper 预识别文本）；
2. 读取 Label Studio 导出的 JSON 标注文件，汇总 7 类人工错误类型分布。

标注错误类型（与 config/label_studio_config.xml 一致）：
正确识别、语音漏识别、同音词错误、数字识别错误、意图理解错误、噪声干扰、其他错误。
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import pandas as pd

from scripts.config_loader import PROJECT_ROOT, load_config, resolve_path

ERROR_CATEGORIES = [
    "正确识别",
    "语音漏识别",
    "同音词错误",
    "数字识别错误",
    "意图理解错误",
    "噪声干扰",
    "其他错误",
]


def _to_ls_local_url(audio_rel_or_abs: str) -> str:
    """
    把项目内相对路径转成 Label Studio 本地文件服务 URL：
        /data/local-files/?d=<相对 LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT 的路径>
    """
    p = Path(audio_rel_or_abs)
    if not p.is_absolute():
        rel_str = str(p).replace("\\", "/")
    else:
        try:
            rel_str = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            rel_str = str(p).replace("\\", "/")
    return "/data/local-files/?d=" + quote(rel_str, safe="/")


def build_ls_tasks(
    source: str = "primary",
    include_unexecuted_without_audio: bool = False,
) -> List[Dict[str, Any]]:
    """
    生成可导入 Label Studio 的任务列表。
    source="primary": 仅每个用例的主测试条件结果（默认，约等于用例条数）；
    source="all": run_details.csv 中所有执行记录（含多档噪声）。
    """
    results_dir = PROJECT_ROOT / "results"
    run_csv = results_dir / "run_details.csv"
    tasks: List[Dict[str, Any]] = []
    if not run_csv.exists():
        return tasks

    df = pd.read_csv(run_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if len(df) == 0:
        return tasks

    if source == "primary":
        # 每个 case_id 取最近一次 run_timestamp 的主记录（优先 test_cases.csv 记录的音频路径）
        cases_csv = PROJECT_ROOT / "data" / "test_cases" / "test_cases.csv"
        selected_rows = []
        if cases_csv.exists():
            cdf = pd.read_csv(cases_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            for _, crow in cdf.iterrows():
                cid = crow["测试用例编号"]
                ap = crow["音频文件路径"]
                sub = df[df["case_id"] == cid]
                if ap:
                    sub = sub[sub["audio_path"] == ap]
                if len(sub) > 0:
                    selected_rows.append(sub.iloc[-1])
        else:
            for _, g in df.groupby("case_id"):
                selected_rows.append(g.iloc[-1])
        use_df = pd.DataFrame(selected_rows) if selected_rows else df.iloc[0:0]
    else:
        use_df = df

    for _, r in use_df.iterrows():
        cid = r["case_id"]
        cond = r.get("condition", "clean")
        audio_rel = r["audio_path"]
        audio_abs = (PROJECT_ROOT / audio_rel).resolve()
        if not audio_abs.exists():
            continue
        data = {
            "audio": _to_ls_local_url(audio_rel),
            "case_id": cid,
            "condition": cond,
            "reference_text": r["reference_text"],
            "asr_text": r["actual_text"],
            "meta_info": f"用例编号：{cid} ｜ 模块：{r['module']} ｜ 场景：{r['scenario']} ｜ 条件：{cond} ｜ 来源：{r['data_source_cn']}",
        }
        tasks.append({
            "data": data,
            "meta": {"case_id": cid, "condition": cond, "module": r["module"]},
        })
    return tasks


def save_ls_tasks(output_path: Optional[str | Path] = None, source: str = "primary") -> Path:
    tasks = build_ls_tasks(source=source)
    out = Path(output_path) if output_path else (PROJECT_ROOT / "label_studio" / "tasks_import.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)
    return out


def load_human_annotations(export_dir: Optional[str | Path] = None) -> pd.DataFrame:
    """
    扫描 label_studio/exports/*.json，提取所有已完成的标注（每条任务取最新一条标注）。
    返回 DataFrame；若没有导出文件或没有标注，返回空 DataFrame（绝不伪造人工标注）。
    """
    cfg = load_config()
    exp_dir = Path(export_dir) if export_dir else resolve_path(cfg["label_studio"]["export_dir"])
    if not exp_dir.exists():
        return pd.DataFrame()

    files = sorted(exp_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
    records: Dict[str, Dict[str, Any]] = {}

    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                content = json.load(f)
        except Exception:
            continue
        # LS 导出 JSON 可能是 list，或包含 tasks 的 dict
        tasks = content if isinstance(content, list) else content.get("tasks", [])
        if not isinstance(tasks, list):
            continue
        for t in tasks:
            annotations = t.get("annotations") or []
            if not annotations:
                # 兼容部分导出把结果放在 predictions 或 annotations 为空的情况（预测不算人工标注，跳过）
                continue
            # 取最新的一条人工标注（按 updated_at 或 id 排序）
            ann = sorted(annotations, key=lambda a: (str(a.get("updated_at", "")), int(a.get("id", 0))))[-1]
            data = t.get("data", {}) or {}
            meta = t.get("meta", {}) or {}
            cid = str(data.get("case_id") or meta.get("case_id") or t.get("id", ""))
            cond = str(data.get("condition") or meta.get("condition") or "clean")
            key = f"{cid}|{cond}"

            corrected_text = ""
            error_types: List[str] = []
            note = ""
            for item in ann.get("result", []):
                from_name = item.get("from_name", "")
                val = item.get("value", {}) or {}
                if from_name == "corrected_text":
                    txt = val.get("text", [])
                    corrected_text = "".join(txt) if isinstance(txt, list) else str(txt)
                elif from_name == "error_types":
                    ch = val.get("choices", [])
                    error_types = ch if isinstance(ch, list) else [str(ch)]
                elif from_name == "problem_note":
                    txt = val.get("text", [])
                    note = "".join(txt) if isinstance(txt, list) else str(txt)

            records[key] = {
                "case_id": cid,
                "condition": cond,
                "reference_text": data.get("reference_text", ""),
                "original_asr_text": data.get("asr_text", ""),
                "corrected_text": corrected_text,
                "error_types": error_types,
                "error_types_str": "、".join(error_types),
                "problem_note": note,
                "is_auto_test_submission": ("自动化接口验收测试提交" in note),
                "export_file": fp.name,
                "annotation_id": ann.get("id"),
            }

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(list(records.values()))


def summarize_human_error_types(df_h: pd.DataFrame) -> pd.DataFrame:
    """
    统计 7 类错误类型被选择的频次（多选标签按选择次数计）。
    严格区分“人工听音标注选择次数”与“接口验收自动提交次数”，绝不把自动提交混入人工听音统计。
    """
    human_counts = {cat: 0 for cat in ERROR_CATEGORIES}
    auto_counts = {cat: 0 for cat in ERROR_CATEGORIES}
    extra_human: Dict[str, int] = {}
    extra_auto: Dict[str, int] = {}

    if df_h is not None and len(df_h) > 0:
        for _, row in df_h.iterrows():
            is_auto = bool(row.get("is_auto_test_submission", False))
            types = row.get("error_types", []) or []
            if isinstance(types, str):
                types = [types] if types else []
            for t in types:
                if t in human_counts:
                    (auto_counts if is_auto else human_counts)[t] += 1
                else:
                    if is_auto:
                        extra_auto[t] = extra_auto.get(t, 0) + 1
                    else:
                        extra_human[t] = extra_human.get(t, 0) + 1

    all_keys = list(ERROR_CATEGORIES) + sorted(set(extra_human.keys()) | set(extra_auto.keys()))
    rows = []
    for k in all_keys:
        hc = human_counts.get(k, extra_human.get(k, 0))
        ac = auto_counts.get(k, extra_auto.get(k, 0))
        label = k if k in ERROR_CATEGORIES else f"{k}（自定义）"
        rows.append({"错误类型": label, "人工标注选择次数": hc, "接口验收自动提交次数": ac, "合计标签选择次数": hc + ac})

    human_total = sum(r["人工标注选择次数"] for r in rows)
    total_all = sum(r["合计标签选择次数"] for r in rows)
    for r in rows:
        r["占人工标签选择比例"] = round(r["人工标注选择次数"] / human_total, 4) if human_total else 0.0
        r["占全部标签选择比例"] = round(r["合计标签选择次数"] / total_all, 4) if total_all else 0.0
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = save_ls_tasks()
    t = build_ls_tasks()
    print(f"已生成 {len(t)} 条 Label Studio 导入任务 -> {p}")
