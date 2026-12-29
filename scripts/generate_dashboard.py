# -*- coding: utf-8 -*-
"""
生成极简工程风格的交互式评测看板（reports/dashboard.html）。

特点：
- 零第三方 CDN / 零后台服务：双击即可离线浏览，亦可部署到 GitHub Pages；
- 全动态数据驱动：从 results/*.csv、execution_meta.json、ablation_*.csv
  与 label_studio/exports/ 汇总真实数据，不硬编码指标；
- 6 步流水线状态栏清晰呈现当前进度（待人工复核与已完成严格区分）；
- 4 个视图：总览 / 消融实验 / 模块与噪声 / 用例明细。

用法：
    .venv\\Scripts\\python.exe scripts\\generate_dashboard.py
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from scripts.config_loader import PROJECT_ROOT
from scripts.label_studio_helper import load_human_annotations


def _read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def _clean_val(val: Any) -> Any:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    return val


def _classify_match(row: pd.Series) -> str:
    if int(row.get("success", 1)) != 1:
        return "error"
    if bool(row.get("exact_match", False)):
        return "exact"
    if bool(row.get("exact_match_simp_only", False)):
        return "trad_simp"
    if bool(row.get("exact_match_digit_norm", False)):
        return "digit"
    if bool(row.get("exact_match_biz_norm", False)):
        return "mixed_fmt"
    return "real_diff"


def collect_payload() -> Dict[str, Any]:
    meta_path = PROJECT_ROOT / "results" / "execution_meta.json"
    meta_raw = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta = meta_raw.get("latest", meta_raw) if isinstance(meta_raw, dict) else {}

    df_cases_lib = _read_csv_safe(PROJECT_ROOT / "data" / "test_cases" / "test_cases.csv")
    df_run = _read_csv_safe(PROJECT_ROOT / "results" / "run_details.csv")
    df_detail = _read_csv_safe(PROJECT_ROOT / "results" / "metrics_detail.csv")
    df_dist = _read_csv_safe(PROJECT_ROOT / "results" / "error_sample_distribution.csv")
    df_mod = _read_csv_safe(PROJECT_ROOT / "results" / "summary_by_module.csv")
    df_noise = _read_csv_safe(PROJECT_ROOT / "results" / "summary_by_noise.csv")
    df_ab_sum = _read_csv_safe(PROJECT_ROOT / "results" / "ablation_summary.csv")
    df_ab_det = _read_csv_safe(PROJECT_ROOT / "results" / "ablation_details.csv")
    df_ls = load_human_annotations()

    ls_total = int(len(df_ls))
    ls_auto = int(df_ls["is_auto_test_submission"].sum()) if ls_total else 0
    ls_human = ls_total - ls_auto
    ls_rows: List[Dict[str, Any]] = []
    if ls_total:
        for _, r in df_ls.iterrows():
            ls_rows.append(
                {
                    "case_id": str(r.get("case_id", "")),
                    "error_types": str(r.get("error_types_str", "")),
                    "asr_text": str(r.get("original_asr_text", "")),
                    "corrected_text": str(r.get("corrected_text", "")),
                    "is_auto": bool(r.get("is_auto_test_submission", False)),
                    "note": str(r.get("problem_note", "")),
                }
            )

    hotword_map: Dict[str, Dict[str, Any]] = {}
    simp_map: Dict[str, Dict[str, Any]] = {}
    fixed_cases: List[Dict[str, Any]] = []
    regressed_cases: List[Dict[str, Any]] = []
    if not df_ab_det.empty:
        b = df_ab_det[df_ab_det["exp_id"] == "baseline"].set_index("case_id")
        h = df_ab_det[df_ab_det["exp_id"] == "prompt_hotword"].set_index("case_id")
        sp = df_ab_det[df_ab_det["exp_id"] == "prompt_simp"].set_index("case_id")
        for cid in h.index:
            hotword_map[str(cid)] = {
                "text": str(h.loc[cid, "actual_text"]),
                "cer": round(float(h.loc[cid, "cer"]), 4),
                "cer_biz": round(float(h.loc[cid, "cer_biz_norm"]), 4),
                "lat": round(float(h.loc[cid, "processing_time_sec"]), 3),
                "exact": bool(h.loc[cid, "exact_match"]),
                "biz": bool(h.loc[cid, "exact_match_biz_norm"]),
            }
        for cid in sp.index:
            simp_map[str(cid)] = {
                "text": str(sp.loc[cid, "actual_text"]),
                "cer": round(float(sp.loc[cid, "cer"]), 4),
                "exact": bool(sp.loc[cid, "exact_match"]),
            }
        for cid in b.index:
            if cid not in h.index:
                continue
            b_biz = bool(b.loc[cid, "exact_match_biz_norm"])
            h_biz = bool(h.loc[cid, "exact_match_biz_norm"])
            if (not b_biz) and h_biz:
                fixed_cases.append(
                    {
                        "case_id": str(cid),
                        "module": str(b.loc[cid, "module"]),
                        "condition": str(b.loc[cid, "condition"]),
                        "ref": str(b.loc[cid, "reference_text"]),
                        "base": str(b.loc[cid, "actual_text"]),
                        "hotword": str(h.loc[cid, "actual_text"]),
                    }
                )
            elif b_biz and (not h_biz):
                regressed_cases.append(
                    {
                        "case_id": str(cid),
                        "module": str(b.loc[cid, "module"]),
                        "condition": str(b.loc[cid, "condition"]),
                        "ref": str(b.loc[cid, "reference_text"]),
                        "base": str(b.loc[cid, "actual_text"]),
                        "hotword": str(h.loc[cid, "actual_text"]),
                    }
                )

    n_primary = int(len(df_detail))
    real_cnt = int((df_detail["speech_source"] == "real_recording").sum()) if n_primary else 0
    tts_cnt = n_primary - real_cnt
    ref_chars = float(df_detail["ref_char_count"].sum()) if n_primary else 0.0
    err_chars = float((df_detail["cer_substitutions"] + df_detail["cer_deletions"] + df_detail["cer_insertions"]).sum()) if n_primary else 0.0
    ref_chars_dn = float(df_detail["ref_char_count_dn"].sum()) if n_primary else 0.0
    err_chars_dn = float((df_detail["cer_substitutions_dn"] + df_detail["cer_deletions_dn"] + df_detail["cer_insertions_dn"]).sum()) if n_primary else 0.0
    ref_chars_biz = float(df_detail["ref_char_count_biz"].sum()) if n_primary else 0.0
    err_chars_biz = float((df_detail["cer_substitutions_biz"] + df_detail["cer_deletions_biz"] + df_detail["cer_insertions_biz"]).sum()) if n_primary else 0.0
    ref_words = float(df_detail["ref_word_count"].sum()) if n_primary else 0.0
    err_words = float((df_detail["wer_substitutions"] + df_detail["wer_deletions"] + df_detail["wer_insertions"]).sum()) if n_primary else 0.0
    lat = df_detail["processing_time_sec"].astype(float).values if n_primary else np.array([0.0])

    s_sum = int(df_detail["cer_substitutions"].sum()) if n_primary else 0
    d_sum = int(df_detail["cer_deletions"].sum()) if n_primary else 0
    i_sum = int(df_detail["cer_insertions"].sum()) if n_primary else 0

    exact_cnt = int(df_detail["exact_match"].sum()) if n_primary else 0
    biz_cnt = int(df_detail["exact_match_biz_norm"].sum()) if n_primary else 0

    cases_rows: List[Dict[str, Any]] = []
    if not df_detail.empty:
        for _, r in df_detail.iterrows():
            cid = str(r["case_id"])
            cases_rows.append(
                {
                    "case_id": cid,
                    "module": str(r["module"]),
                    "scenario": str(r["scenario"]),
                    "priority": str(r["priority"]),
                    "condition": str(r["condition"]),
                    "speech_source": str(r["speech_source"]),
                    "ref": str(r["reference_text"]),
                    "actual": str(r["actual_text"]),
                    "status": str(r["status"]),
                    "match_type": _classify_match(r),
                    "cer": round(float(r["cer"]), 4),
                    "cer_dn": round(float(r["cer_digit_norm"]), 4),
                    "cer_biz": round(float(r["cer_biz_norm"]), 4),
                    "wer": round(float(r["wer"]), 4),
                    "sdi": f"{int(r['cer_substitutions'])}/{int(r['cer_deletions'])}/{int(r['cer_insertions'])}",
                    "lat": round(float(r["processing_time_sec"]), 3),
                    "note": "" if pd.isna(r.get("auto_error_note")) else str(r["auto_error_note"]),
                    "hotword": hotword_map.get(cid),
                    "simp": simp_map.get(cid),
                }
            )

    best_ab = None
    if not df_ab_sum.empty:
        best_row = df_ab_sum.sort_values("cer_micro").iloc[0]
        best_ab = {
            "label": str(best_row["label"]),
            "cer": round(float(best_row["cer_micro"]), 4),
            "cer_biz": round(float(best_row["cer_biz_norm_micro"]), 4),
            "exact_rate": round(float(best_row["exact_match_rate"]), 4),
            "p95": round(float(best_row["p95_latency_sec"]), 3),
        }

    fig_dir = PROJECT_ROOT / "reports" / "figures"
    fig_count = len(list(fig_dir.glob("*.png"))) if fig_dir.exists() else 0

    stages = [
        {
            "num": "01",
            "title": "用例构建",
            "status": "done" if len(df_cases_lib) >= 1 else "pending",
            "metric": f"{len(df_cases_lib)} 条",
            "artifact": "data/test_cases/test_cases.xlsx",
            "tab": "cases",
        },
        {
            "num": "02",
            "title": "语音识别",
            "status": "done" if len(df_run) >= 1 else "pending",
            "metric": f"{len(df_run)} 次调用",
            "artifact": "results/run_details.csv",
            "tab": "overview",
        },
        {
            "num": "03",
            "title": "指标统计",
            "status": "done" if n_primary >= 1 else "pending",
            "metric": f"CER {err_chars/ref_chars*100:.1f}%" if ref_chars else "—",
            "artifact": "results/test_results.xlsx",
            "tab": "modules",
        },
        {
            "num": "04",
            "title": "消融实验",
            "status": "done" if not df_ab_sum.empty else "pending",
            "metric": f"最优 {best_ab['cer']*100:.1f}%" if best_ab else "未运行",
            "artifact": "results/ablation_summary.csv",
            "tab": "ablation",
        },
        {
            "num": "05",
            "title": "人工标注",
            "status": "done" if ls_human > 0 else ("partial" if ls_auto > 0 else "pending"),
            "metric": f"人工 {ls_human} · 验收 {ls_auto}",
            "artifact": "label_studio/exports/annotations_export.json",
            "tab": "overview",
        },
        {
            "num": "06",
            "title": "报告交付",
            "status": "done" if (PROJECT_ROOT / "reports" / "test_report.md").exists() else "pending",
            "metric": f"{fig_count} 张图表",
            "artifact": "reports/test_report.md",
            "tab": "overview",
        },
    ]

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "meta": {
            "model": str(meta.get("model_name", "small")),
            "device": str(meta.get("device", "cuda")),
            "gpu": str(meta.get("gpu_name", "NVIDIA GPU")),
            "last_run_time": str(meta.get("last_run_time", ""))[:16],
            "total_calls": int(len(df_run)),
            "primary_samples": n_primary,
            "real_cnt": real_cnt,
            "tts_cnt": tts_cnt,
            "ls_human": ls_human,
            "ls_auto": ls_auto,
        },
        "kpi": {
            "cer_micro": round(err_chars / ref_chars, 4) if ref_chars else 0.0,
            "cer_dn_micro": round(err_chars_dn / ref_chars_dn, 4) if ref_chars_dn else 0.0,
            "cer_biz_micro": round(err_chars_biz / ref_chars_biz, 4) if ref_chars_biz else 0.0,
            "wer_micro": round(err_words / ref_words, 4) if ref_words else 0.0,
            "exact_cnt": exact_cnt,
            "exact_rate": round(exact_cnt / n_primary, 4) if n_primary else 0.0,
            "biz_cnt": biz_cnt,
            "biz_rate": round(biz_cnt / n_primary, 4) if n_primary else 0.0,
            "lat_mean": round(float(np.mean(lat)), 2),
            "lat_p50": round(float(np.percentile(lat, 50)), 2),
            "lat_p95": round(float(np.percentile(lat, 95)), 2),
            "s_sum": s_sum,
            "d_sum": d_sum,
            "i_sum": i_sum,
            "best_ab": best_ab,
        },
        "stages": stages,
        "distribution": [
            {
                "label": str(r["样本匹配情况"]),
                "count": int(r["样本数"]),
                "ratio": round(float(r["占比"]), 4),
            }
            for _, r in df_dist.iterrows()
        ],
        "modules": [
            {k: _clean_val(v) for k, v in r.to_dict().items()}
            for _, r in df_mod.iterrows()
        ],
        "noise": [
            {k: _clean_val(v) for k, v in r.to_dict().items()}
            for _, r in df_noise.iterrows()
        ],
        "ablation": [
            {k: _clean_val(v) for k, v in r.to_dict().items()}
            for _, r in df_ab_sum.iterrows()
        ],
        "fixed_cases": fixed_cases,
        "regressed_cases": regressed_cases,
        "ls_rows": ls_rows,
        "cases": cases_rows,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>智能座舱语音评测报告</title>
<style>
:root{
  --bg:#FFFFFF;
  --subtle:#F7F7F8;
  --line:#E6E6E9;
  --line-light:#F1F1F3;
  --ink:#111113;
  --ink-2:#55555C;
  --ink-3:#8B8B94;
  --accent:#111113;
  --ok:#14705B;
  --warn:#A65B0A;
  --err:#B42318;
  --mono:"SFMono-Regular","JetBrains Mono","Cascadia Code",Consolas,monospace;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0;}
body{
  font-family:var(--sans);
  background:var(--bg);
  color:var(--ink);
  font-size:14px;
  line-height:1.55;
  -webkit-font-smoothing:antialiased;
}
.mono{font-family:var(--mono);font-variant-numeric:tabular-nums;}
.wrap{max-width:1180px;margin:0 auto;padding:48px 32px 80px;}

/* Header */
.header{
  display:flex;align-items:flex-end;justify-content:space-between;gap:24px;
  padding-bottom:28px;border-bottom:1px solid var(--line);flex-wrap:wrap;
}
.title{
  font-size:26px;font-weight:600;letter-spacing:-0.03em;color:var(--ink);line-height:1.2;
}
.subtitle{
  margin-top:8px;font-size:13px;color:var(--ink-3);
  display:flex;align-items:center;gap:10px;flex-wrap:wrap;
}
.sep{color:#D4D4D8;}
.source-note{
  font-size:12.5px;color:var(--warn);display:inline-flex;align-items:center;gap:6px;
}
.source-note.real{color:var(--ok);}
.dot{width:6px;height:6px;border-radius:50%;display:inline-block;flex-shrink:0;}
.dot-ok{background:var(--ok);}
.dot-warn{background:var(--warn);}
.dot-err{background:var(--err);}
.dot-idle{background:#C8C8D0;}

/* Minimal horizontal pipeline */
.pipeline{
  display:grid;grid-template-columns:repeat(6,1fr);
  padding:24px 0;border-bottom:1px solid var(--line);gap:12px;
}
.step{
  background:none;border:none;text-align:left;cursor:pointer;
  padding:4px 0;font-family:inherit;position:relative;
  transition:opacity .15s;
}
.step:hover{opacity:.68;}
.step-line{
  display:flex;align-items:center;gap:8px;margin-bottom:8px;
}
.step-num{font-family:var(--mono);font-size:11px;color:var(--ink-3);}
.step-title{font-size:13px;font-weight:600;color:var(--ink);}
.step-metric{font-family:var(--mono);font-size:12px;color:var(--ink-2);margin-top:2px;}
.step-state{font-size:11.5px;color:var(--ink-3);margin-top:1px;}
.step.is-partial .step-state{color:var(--warn);}

/* KPI Row (open canvas, hairline vertical dividers) */
.kpis{
  display:grid;grid-template-columns:repeat(5,1fr);
  padding:28px 0;border-bottom:1px solid var(--line);
}
.kpi{padding:0 24px;}
.kpi:first-child{padding-left:0;}
.kpi + .kpi{border-left:1px solid var(--line-light);}
.kpi-val{
  font-family:var(--mono);font-size:30px;font-weight:600;
  letter-spacing:-0.03em;color:var(--ink);line-height:1.15;
  font-variant-numeric:tabular-nums;
}
.kpi-label{font-size:12.5px;color:var(--ink-2);margin-top:6px;}
.kpi-sub{font-size:11.5px;color:var(--ink-3);margin-top:2px;font-family:var(--mono);}

/* Navigation */
.nav{
  display:flex;gap:28px;border-bottom:1px solid var(--line);
  margin-top:8px;overflow-x:auto;overflow-y:hidden;scrollbar-width:none;
}
.nav::-webkit-scrollbar{display:none;}
.nav-btn{
  border:none;background:none;padding:14px 0;cursor:pointer;
  font-family:inherit;font-size:13.5px;font-weight:500;color:var(--ink-3);
  border-bottom:1.5px solid transparent;margin-bottom:-1px;white-space:nowrap;
  transition:color .15s,border-color .15s;
}
.nav-btn:hover{color:var(--ink);}
.nav-btn:focus{outline:none;}
.nav-btn:focus-visible{outline:1.5px solid var(--ink);outline-offset:4px;border-radius:2px;}
.nav-btn.active{color:var(--ink);border-bottom-color:var(--ink);font-weight:600;}

.panel{display:none;padding-top:32px;}
.panel.active{display:block;}

/* Sections */
.section{margin-bottom:44px;}
.section:last-child{margin-bottom:0;}
.sec-head{
  display:flex;align-items:baseline;justify-content:space-between;gap:16px;
  margin-bottom:18px;flex-wrap:wrap;
}
.sec-title{font-size:15px;font-weight:600;color:var(--ink);letter-spacing:-0.01em;}
.sec-note{font-size:12.5px;color:var(--ink-3);}

.split{display:grid;grid-template-columns:1.15fr 1fr;gap:48px;align-items:start;}
.split-eq{display:grid;grid-template-columns:1fr 1fr;gap:48px;align-items:start;}

/* Distribution bar */
.bar-strip{height:6px;display:flex;gap:2px;margin-bottom:20px;}
.bar-seg{height:100%;border-radius:1px;}
.dist-row{
  display:flex;align-items:center;justify-content:space-between;gap:12px;
  padding:9px 0;border-bottom:1px solid var(--line-light);font-size:13px;
}
.dist-row:last-child{border-bottom:none;}
.dist-left{display:flex;align-items:center;gap:10px;color:var(--ink);}
.dist-right{font-family:var(--mono);font-size:12.5px;color:var(--ink-2);display:flex;gap:16px;white-space:nowrap;}
.sdi-line{
  margin-top:16px;padding-top:14px;border-top:1px solid var(--line-light);
  display:flex;gap:28px;font-size:12.5px;color:var(--ink-2);flex-wrap:wrap;
}
.sdi-line strong{font-family:var(--mono);color:var(--ink);font-weight:600;margin-left:4px;}

/* Files list */
.file-row{
  display:flex;align-items:center;justify-content:space-between;gap:16px;
  padding:10px 0;border-bottom:1px solid var(--line-light);font-size:13px;
}
.file-row:last-child{border-bottom:none;}
.file-name{font-family:var(--mono);font-size:12.5px;color:var(--ink);}
.file-desc{font-size:12px;color:var(--ink-3);margin-top:1px;}
.file-link{
  font-size:12.5px;color:var(--ink-2);text-decoration:none;white-space:nowrap;
  border-bottom:1px solid var(--line);padding-bottom:1px;transition:color .15s,border-color .15s;
}
.file-link:hover{color:var(--ink);border-bottom-color:var(--ink);}
.callout{
  margin-top:18px;padding:12px 14px;background:var(--subtle);
  border-left:2px solid var(--warn);font-size:12.5px;color:var(--ink-2);line-height:1.55;
}
.callout.ok{border-left-color:var(--ok);}

/* Clean hairline tables */
.table-wrap{overflow-x:auto;}
table{width:100%;border-collapse:collapse;font-size:13px;}
thead th{
  font-size:12px;font-weight:500;color:var(--ink-3);text-align:left;
  padding:0 12px 10px 0;border-bottom:1px solid var(--line);white-space:nowrap;
}
thead th.num{text-align:right;}
th.sortable{cursor:pointer;user-select:none;}
th.sortable:hover{color:var(--ink);}
.sort-ind{margin-left:3px;font-size:10px;color:var(--ink);}
tbody td{
  padding:11px 12px 11px 0;border-bottom:1px solid var(--line-light);
  color:var(--ink);vertical-align:top;
}
tbody td.num{text-align:right;font-family:var(--mono);font-size:12.5px;font-variant-numeric:tabular-nums;white-space:nowrap;}
tbody tr:hover td{background:var(--subtle);}
tbody tr.best-row td:first-child{font-weight:600;}
tbody tr.expand-row td{background:var(--subtle);padding:14px 16px;}
tbody tr.expand-row:hover td{background:var(--subtle);}
.muted{color:var(--ink-3);}
.txt-ok{color:var(--ok);}
.txt-warn{color:var(--warn);}
.txt-err{color:var(--err);}

/* Inline status label (no boxy pills) */
.status-inline{
  display:inline-flex;align-items:center;gap:6px;font-size:12.5px;
  color:var(--ink-2);white-space:nowrap;
}

/* Inline subtle bar */
.bar-cell{display:flex;align-items:center;justify-content:flex-end;gap:10px;}
.thin-bar{width:56px;height:3px;background:#EBEBEF;overflow:hidden;flex-shrink:0;}
.thin-bar > i{display:block;height:100%;}

/* Diff rows */
.diff-item{padding:12px 0;border-bottom:1px solid var(--line-light);font-size:13px;}
.diff-item:last-child{border-bottom:none;}
.diff-head{display:flex;align-items:center;gap:10px;margin-bottom:5px;font-size:12px;color:var(--ink-3);}
.diff-head .id{font-family:var(--mono);color:var(--ink);font-weight:600;}
.diff-grid{display:grid;grid-template-columns:44px 1fr;gap:8px;line-height:1.5;}
.diff-k{font-size:11.5px;color:var(--ink-3);padding-top:1px;}
.diff-del{color:var(--ink-3);text-decoration:line-through;text-decoration-color:#BDBDC5;}

/* Filters */
.filters{
  display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:18px;
}
.filters input[type="search"],.filters select{
  font-family:inherit;font-size:13px;color:var(--ink);background:#fff;
  border:none;border-bottom:1px solid var(--line);padding:6px 4px;
  outline:none;border-radius:0;
}
.filters input[type="search"]{min-width:240px;flex:1;max-width:340px;}
.filters input[type="search"]:focus,.filters select:focus{border-bottom-color:var(--ink);}
.link-btn{
  border:none;background:none;font-family:inherit;font-size:12.5px;
  color:var(--ink-2);cursor:pointer;padding:2px 0;border-bottom:1px solid transparent;
  white-space:nowrap;
}
.link-btn:hover{color:var(--ink);border-bottom-color:var(--ink);}
.filter-count{margin-left:auto;font-family:var(--mono);font-size:12px;color:var(--ink-3);}

/* Charts */
.chart svg{display:block;width:100%;height:auto;}
.legend{display:flex;gap:20px;margin-top:12px;font-size:12px;color:var(--ink-2);flex-wrap:wrap;}
.legend span{display:inline-flex;align-items:center;gap:6px;}
.legend i{width:10px;height:2px;display:inline-block;}
.legend i.sq{width:8px;height:8px;border-radius:1px;}

/* Footnote */
.footnote{
  margin-top:20px;font-size:12px;color:var(--ink-3);line-height:1.6;
}
.footer{
  margin-top:56px;padding-top:20px;border-top:1px solid var(--line);
  display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;
  font-size:12px;color:var(--ink-3);
}

@media (max-width:960px){
  .pipeline{grid-template-columns:repeat(3,1fr);row-gap:18px;}
  .kpis{grid-template-columns:repeat(3,1fr);row-gap:20px;}
  .kpi:nth-child(4){padding-left:0;border-left:none;}
  .split,.split-eq{grid-template-columns:1fr;gap:32px;}
}
@media (max-width:640px){
  .wrap{padding:28px 18px 56px;}
  .pipeline{grid-template-columns:repeat(2,1fr);}
  .kpis{grid-template-columns:repeat(2,1fr);}
  .kpi{padding:0 12px 0 0;border-left:none;}
}
</style>
</head>
<body>
<div class="wrap">
  <header class="header">
    <div>
      <h1 class="title">智能座舱语音评测</h1>
      <div class="subtitle" id="metaLine"></div>
    </div>
    <div id="sourceNote"></div>
  </header>

  <section class="pipeline" id="pipelineGrid" aria-label="评测流程状态"></section>
  <section class="kpis" id="kpiGrid" aria-label="核心指标"></section>

  <nav class="nav" role="tablist">
    <button class="nav-btn active" data-tab="overview">总览</button>
    <button class="nav-btn" data-tab="ablation">消融实验</button>
    <button class="nav-btn" data-tab="modules">模块与噪声</button>
    <button class="nav-btn" data-tab="cases">用例明细</button>
  </nav>

  <!-- 1. Overview -->
  <section id="tab-overview" class="panel active">
    <div class="section split">
      <div>
        <div class="sec-head">
          <h2 class="sec-title">样本匹配分布</h2>
          <span class="sec-note mono">N = 120</span>
        </div>
        <div class="bar-strip" id="distBar"></div>
        <div id="distList"></div>
        <div class="sdi-line" id="sdiLine"></div>
      </div>

      <div>
        <div class="sec-head">
          <h2 class="sec-title">输出文件</h2>
        </div>
        <div id="fileList"></div>
        <div class="callout" id="lsCallout"></div>
      </div>
    </div>

    <div class="section">
      <div class="sec-head">
        <h2 class="sec-title">标注导出记录</h2>
        <span class="sec-note">区分真实人工听音与接口验收提交</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>编号</th>
              <th>性质</th>
              <th>标签</th>
              <th>原始识别</th>
              <th>修正文本</th>
              <th>备注</th>
            </tr>
          </thead>
          <tbody id="lsBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- 2. Ablation -->
  <section id="tab-ablation" class="panel">
    <div class="section">
      <div class="sec-head">
        <h2 class="sec-title">解码参数与 Prompt 消融对照</h2>
        <span class="sec-note mono">python scripts/run_ablation.py</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>配置</th>
              <th class="num">严格 CER</th>
              <th class="num">数字归一</th>
              <th class="num">业务等价</th>
              <th class="num">严格全对</th>
              <th class="num">业务全对</th>
              <th class="num">繁简差</th>
              <th class="num">真实差</th>
              <th class="num">均值*</th>
              <th class="num">P95*</th>
            </tr>
          </thead>
          <tbody id="abBody"></tbody>
        </table>
      </div>
      <p class="footnote">* 基线耗时引自历史批次 results/run_details.csv；其余三组为同一进程 GPU 预热后连续测得，可公平对比 beam=1 与 beam=5 的延迟差异。</p>
    </div>

    <div class="section split-eq">
      <div class="chart">
        <div class="sec-head">
          <h2 class="sec-title">严格 CER 与业务等价 CER</h2>
        </div>
        <div id="abCerChart"></div>
      </div>
      <div class="chart">
        <div class="sec-head">
          <h2 class="sec-title">识别耗时（秒）</h2>
        </div>
        <div id="abLatChart"></div>
      </div>
    </div>

    <div class="section split-eq">
      <div>
        <div class="sec-head">
          <h2 class="sec-title">热词 Prompt 修复</h2>
          <span class="sec-note mono" id="fixedCnt"></span>
        </div>
        <div id="fixedList"></div>
      </div>
      <div>
        <div class="sec-head">
          <h2 class="sec-title">热词 Prompt 回退</h2>
          <span class="sec-note mono" id="regCnt"></span>
        </div>
        <div id="regList"></div>
      </div>
    </div>
  </section>

  <!-- 3. Modules & Noise -->
  <section id="tab-modules" class="panel">
    <div class="section">
      <div class="sec-head">
        <h2 class="sec-title">各模块表现</h2>
        <span class="sec-note">点击表头排序 · 每模块 12 条</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="sortable" data-sort="测试模块">模块</th>
              <th class="num sortable" data-sort="CER_微平均">严格 CER</th>
              <th class="num sortable" data-sort="CER_业务等价参考微平均">业务等价</th>
              <th class="num sortable" data-sort="WER_微平均">WER</th>
              <th class="num sortable" data-sort="完全匹配通过率">严格全对</th>
              <th class="num sortable" data-sort="业务等价完全匹配率">业务全对</th>
              <th class="num sortable" data-sort="字错误总数S+D+I">错字数</th>
              <th class="num sortable" data-sort="错误数占全体比例">错误占比</th>
              <th class="num sortable" data-sort="P95耗时_秒">P95 耗时</th>
            </tr>
          </thead>
          <tbody id="modBody"></tbody>
        </table>
      </div>
    </div>

    <div class="section split">
      <div class="chart">
        <div class="sec-head">
          <h2 class="sec-title">噪声同集对照（SNR）</h2>
          <span class="sec-note">12 条固定用例 · 合成粉红噪声</span>
        </div>
        <div id="noiseChart"></div>
      </div>
      <div>
        <div class="sec-head">
          <h2 class="sec-title">退化明细</h2>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>条件</th>
                <th class="num">严格 CER</th>
                <th class="num">业务等价</th>
                <th class="num">全对率</th>
                <th class="num">变化</th>
              </tr>
            </thead>
            <tbody id="noiseBody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- 4. Cases -->
  <section id="tab-cases" class="panel">
    <div class="section">
      <div class="filters">
        <input type="search" id="caseSearch" placeholder="搜索编号、场景、参考文本或识别文本">
        <select id="filterMod"><option value="">全部模块</option></select>
        <select id="filterPri">
          <option value="">全部优先级</option>
          <option value="P0">P0</option>
          <option value="P1">P1</option>
          <option value="P2">P2</option>
        </select>
        <select id="filterMatch">
          <option value="">全部类型</option>
          <option value="exact">严格一致</option>
          <option value="trad_simp">仅繁简差异</option>
          <option value="digit">仅数字差异</option>
          <option value="real_diff">真实差异</option>
        </select>
        <button class="link-btn" id="resetBtn">重置</button>
        <span class="filter-count" id="filterCount">120 / 120</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>编号</th>
              <th>模块</th>
              <th>级别</th>
              <th>分类</th>
              <th>参考文本</th>
              <th>基线识别</th>
              <th class="num">CER</th>
              <th class="num">S/D/I</th>
              <th class="num">耗时</th>
              <th></th>
            </tr>
          </thead>
          <tbody id="casesBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <footer class="footer">
    <span>数据源：results/*.csv · label_studio/exports/</span>
    <span>更新：python scripts/generate_dashboard.py</span>
  </footer>
</div>

<script>
const DATA = __PAYLOAD_JSON__;
const pct = (v, d = 1) => (Number(v || 0) * 100).toFixed(d) + "%";
const esc = (s) => String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");

const DIST_COLORS = ["#111113","#A65B0A","#64748B","#94A3B8","#B42318","#D4D4D8"];
const MATCH_LABEL = {
  exact: ['dot-ok','严格一致'],
  trad_simp: ['dot-warn','繁简差异'],
  digit: ['dot-idle','数字差异'],
  mixed_fmt: ['dot-warn','混合格式'],
  real_diff: ['dot-err','真实差异'],
  error: ['dot-err','异常'],
};

function switchTab(id){
  document.querySelectorAll(".nav-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === id));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + id));
}
document.querySelectorAll(".nav-btn").forEach(b => b.addEventListener("click", () => switchTab(b.dataset.tab)));

// Header
(function(){
  const m = DATA.meta;
  document.getElementById("metaLine").innerHTML = [
    `<span class="mono">Whisper ${esc(m.model)}</span>`,
    `<span class="mono">${esc(m.gpu.replace(" Laptop GPU",""))}</span>`,
    `<span class="mono">N=${m.primary_samples}</span>`,
    `<span class="mono">${esc(m.last_run_time || DATA.generated_at)}</span>`,
  ].join('<span class="sep">/</span>');
  const sn = document.getElementById("sourceNote");
  if(m.real_cnt > 0){
    sn.innerHTML = `<span class="source-note real"><i class="dot dot-ok"></i>真人 ${m.real_cnt} · 合成 ${m.tts_cnt}</span>`;
  } else {
    sn.innerHTML = `<span class="source-note"><i class="dot dot-warn"></i>当前为合成示例语音（真人录音 0）</span>`;
  }
})();

// Pipeline
(function(){
  const g = document.getElementById("pipelineGrid");
  g.innerHTML = DATA.stages.map(s => {
    const dotCls = s.status === "done" ? "dot-ok" : (s.status === "partial" ? "dot-warn" : "dot-idle");
    const stateTxt = s.status === "done" ? "已完成" : (s.status === "partial" ? "待人工复核" : "未开始");
    return `
      <button type="button" class="step ${s.status === "partial" ? "is-partial" : ""}" data-tab="${esc(s.tab)}" title="${esc(s.artifact)}">
        <div class="step-line"><i class="dot ${dotCls}"></i><span class="step-num">${esc(s.num)}</span></div>
        <div class="step-title">${esc(s.title)}</div>
        <div class="step-metric">${esc(s.metric)}</div>
        <div class="step-state">${stateTxt}</div>
      </button>`;
  }).join("");
  g.querySelectorAll(".step").forEach(el => el.addEventListener("click", () => switchTab(el.dataset.tab)));
})();

// KPIs
(function(){
  const k = DATA.kpi;
  const best = k.best_ab;
  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi">
      <div class="kpi-val">${pct(k.cer_micro,2)}</div>
      <div class="kpi-label">基线严格 CER</div>
      <div class="kpi-sub">WER ${pct(k.wer_micro,1)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-val">${pct(k.cer_biz_micro,2)}</div>
      <div class="kpi-label">业务等价 CER</div>
      <div class="kpi-sub">去繁简与数字格式</div>
    </div>
    <div class="kpi">
      <div class="kpi-val">${pct(k.exact_rate,1)}</div>
      <div class="kpi-label">基线严格全对</div>
      <div class="kpi-sub">${k.exact_cnt} / ${DATA.meta.primary_samples} 条</div>
    </div>
    <div class="kpi">
      <div class="kpi-val txt-ok">${best ? pct(best.cer,2) : "—"}</div>
      <div class="kpi-label">热词优化 CER</div>
      <div class="kpi-sub">${best ? `全对 ${pct(best.exact_rate,1)}` : "未运行"}</div>
    </div>
    <div class="kpi">
      <div class="kpi-val">${k.lat_p95.toFixed(2)}s</div>
      <div class="kpi-label">基线 P95 耗时</div>
      <div class="kpi-sub">均值 ${k.lat_mean.toFixed(2)}s</div>
    </div>`;
})();

// Tab 1: Overview
(function(){
  document.getElementById("distBar").innerHTML = DATA.distribution.map((d,i) =>
    d.count > 0 ? `<div class="bar-seg" style="flex:${d.count};background:${DIST_COLORS[i % DIST_COLORS.length]}" title="${esc(d.label)}: ${d.count}"></div>` : ""
  ).join("");
  document.getElementById("distList").innerHTML = DATA.distribution.map((d,i) => `
    <div class="dist-row">
      <div class="dist-left"><i class="dot" style="background:${DIST_COLORS[i % DIST_COLORS.length]}"></i><span>${esc(d.label.replace(/^\d+\.\s*/,""))}</span></div>
      <div class="dist-right"><span>${d.count} 条</span><span class="muted" style="min-width:44px;text-align:right">${pct(d.ratio,1)}</span></div>
    </div>`).join("");

  const k = DATA.kpi;
  document.getElementById("sdiLine").innerHTML = `
    <span>替换 S<strong>${k.s_sum}</strong></span>
    <span>删除 D<strong>${k.d_sum}</strong></span>
    <span>插入 I<strong>${k.i_sum}</strong></span>`;

  const files = [
    ["data/test_cases/test_cases.xlsx","120 条车载测试用例","../data/test_cases/test_cases.xlsx"],
    ["results/test_results.xlsx","多 Sheet 统计结果表","../results/test_results.xlsx"],
    ["results/ablation_summary.csv","消融实验汇总数据","../results/ablation_summary.csv"],
    ["reports/test_report.md","Markdown 完整报告","../reports/test_report.md"],
    ["reports/figures/08_decoding_ablation.png","消融实验高清图","figures/08_decoding_ablation.png"],
  ];
  document.getElementById("fileList").innerHTML = files.map(f => `
    <div class="file-row">
      <div><div class="file-name">${esc(f[0])}</div><div class="file-desc">${esc(f[1])}</div></div>
      <a class="file-link" href="${esc(f[2])}" target="_blank">打开</a>
    </div>`).join("");

  const c = document.getElementById("lsCallout");
  if(DATA.meta.ls_human > 0){
    c.className = "callout ok";
    c.textContent = `已完成 ${DATA.meta.ls_human} 条真实人工听音标注，另有 ${DATA.meta.ls_auto} 条接口验收记录。`;
  } else {
    c.textContent = `当前 ${DATA.meta.ls_auto} 条记录均为自动化接口验收提交，尚无真实人工听音标注。复核后运行 export_label_studio.bat 并刷新本页即可更新状态。`;
  }

  const lb = document.getElementById("lsBody");
  lb.innerHTML = DATA.ls_rows.length ? DATA.ls_rows.map(r => `
    <tr>
      <td class="mono">${esc(r.case_id)}</td>
      <td class="muted">${r.is_auto ? "接口验收" : "人工标注"}</td>
      <td>${esc(r.error_types || "—")}</td>
      <td>${esc(r.asr_text || "—")}</td>
      <td>${esc(r.corrected_text || "—")}</td>
      <td class="muted" style="font-size:12px;max-width:280px">${esc(r.note)}</td>
    </tr>`).join("") : `<tr><td colspan="6" class="muted" style="padding:20px 0">暂无导出记录</td></tr>`;
})();

// Tab 2: Ablation
(function(){
  const rows = DATA.ablation;
  const minCer = Math.min(...rows.map(r => r.cer_micro));
  document.getElementById("abBody").innerHTML = rows.map(r => `
    <tr class="${r.cer_micro === minCer ? "best-row" : ""}">
      <td>${esc(r.label)}${r.cer_micro === minCer ? ' <span class="txt-ok" style="font-size:11.5px;margin-left:6px">最优</span>' : ""}</td>
      <td class="num">${pct(r.cer_micro,2)}</td>
      <td class="num">${pct(r.cer_digit_norm_micro,2)}</td>
      <td class="num">${pct(r.cer_biz_norm_micro,2)}</td>
      <td class="num">${pct(r.exact_match_rate,1)} <span class="muted">(${r.exact_match_cnt})</span></td>
      <td class="num">${pct(r.biz_match_rate,1)} <span class="muted">(${r.biz_match_cnt})</span></td>
      <td class="num">${r.trad_simp_only_cnt}</td>
      <td class="num">${r.real_diff_cnt}</td>
      <td class="num">${Number(r.mean_latency_sec).toFixed(2)}s</td>
      <td class="num">${Number(r.p95_latency_sec).toFixed(2)}s</td>
    </tr>`).join("");

  const names = {baseline:"基线*", greedy_b1:"贪心 b=1", prompt_simp:"简体引导", prompt_hotword:"简体+热词"};
  const W=500, H=220, padL=40, padR=12, padT=20, padB=34;
  const pw=W-padL-padR, ph=H-padT-padB, gw=pw/rows.length;

  const drawPairBars = (elId, maxV, fmt, k1, k2, c1, c2, l1, l2) => {
    let g="", b="";
    for(let i=0;i<=4;i++){
      const v=maxV*i/4, y=padT+ph-(v/maxV)*ph;
      g+=`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W-padR}" y2="${y.toFixed(1)}" stroke="#EFEFF2"/>`;
      g+=`<text x="${padL-8}" y="${(y+3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#8B8B94" font-family="monospace">${fmt(v)}</text>`;
    }
    rows.forEach((r,i)=>{
      const cx=padL+i*gw+gw/2, bw=18;
      const v1=k1(r), v2=k2(r);
      const h1=(v1/maxV)*ph, h2=(v2/maxV)*ph;
      b+=`<rect x="${(cx-bw-2).toFixed(1)}" y="${(padT+ph-h1).toFixed(1)}" width="${bw}" height="${h1.toFixed(1)}" rx="1.5" fill="${c1}"/>`;
      b+=`<text x="${(cx-bw/2-2).toFixed(1)}" y="${(padT+ph-h1-5).toFixed(1)}" text-anchor="middle" font-size="10" fill="#55555C" font-family="monospace">${v1.toFixed(v1<2?2:1)}</text>`;
      b+=`<rect x="${(cx+2).toFixed(1)}" y="${(padT+ph-h2).toFixed(1)}" width="${bw}" height="${h2.toFixed(1)}" rx="1.5" fill="${c2}"/>`;
      b+=`<text x="${(cx+bw/2+2).toFixed(1)}" y="${(padT+ph-h2-5).toFixed(1)}" text-anchor="middle" font-size="10" fill="#55555C" font-family="monospace">${v2.toFixed(v2<2?2:1)}</text>`;
      b+=`<text x="${cx.toFixed(1)}" y="${H-10}" text-anchor="middle" font-size="11.5" fill="#55555C">${esc(names[r.exp_id]||r.exp_id)}</text>`;
    });
    document.getElementById(elId).innerHTML = `<svg viewBox="0 0 ${W} ${H}">${g}${b}</svg>
      <div class="legend"><span><i class="sq" style="background:${c1}"></i>${l1}</span><span><i class="sq" style="background:${c2}"></i>${l2}</span></div>`;
  };
  drawPairBars("abCerChart", Math.ceil(Math.max(...rows.map(r=>r.cer_micro*100),25)/5)*5+5, v=>`${v.toFixed(0)}%`, r=>r.cer_micro*100, r=>r.cer_biz_norm_micro*100, "#111113","#A1A1AA","严格 CER","业务等价 CER");
  drawPairBars("abLatChart", Math.max(...rows.map(r=>r.p95_latency_sec),1.5)*1.2, v=>`${v.toFixed(1)}s`, r=>r.mean_latency_sec, r=>r.p95_latency_sec, "#52525B","#D4D4D8","平均耗时","P95 耗时");

  document.getElementById("fixedCnt").textContent = `${DATA.fixed_cases.length} 条`;
  document.getElementById("regCnt").textContent = `${DATA.regressed_cases.length} 条`;
  const renderDiffs = (arr, isFix) => arr.map(d => `
    <div class="diff-item">
      <div class="diff-head"><span class="id">${esc(d.case_id)}</span><span>${esc(d.module)}</span><span class="mono">${esc(d.condition)}</span></div>
      <div class="diff-grid"><span class="diff-k">参考</span><span>${esc(d.ref)}</span></div>
      <div class="diff-grid"><span class="diff-k">基线</span><span class="${isFix ? "diff-del" : "txt-ok"}">${esc(d.base)}</span></div>
      <div class="diff-grid"><span class="diff-k">热词</span><span class="${isFix ? "txt-ok" : "txt-err"}" style="font-weight:500">${esc(d.hotword)}</span></div>
    </div>`).join("");
  document.getElementById("fixedList").innerHTML = renderDiffs(DATA.fixed_cases, true);
  document.getElementById("regList").innerHTML = renderDiffs(DATA.regressed_cases, false);
})();

// Tab 3: Modules & Noise
let modKey = "CER_微平均", modAsc = false;
function renderMods(){
  const sorted = [...DATA.modules].sort((a,b) => {
    const va=a[modKey], vb=b[modKey];
    return typeof va==="string" ? (modAsc?va.localeCompare(vb):vb.localeCompare(va)) : (modAsc?va-vb:vb-va);
  });
  const maxC = Math.max(...sorted.map(r=>r["CER_微平均"]), 0.01);
  document.getElementById("modBody").innerHTML = sorted.map(r => {
    const c = Number(r["CER_微平均"]);
    const col = c >= 0.25 ? "#B42318" : "#111113";
    return `
      <tr>
        <td>${esc(r["测试模块"])}</td>
        <td class="num"><div class="bar-cell"><span class="thin-bar"><i style="width:${(c/maxC*100).toFixed(0)}%;background:${col}"></i></span><span style="color:${col};font-weight:500">${pct(c,1)}</span></div></td>
        <td class="num">${pct(r["CER_业务等价参考微平均"],1)}</td>
        <td class="num">${pct(r["WER_微平均"],1)}</td>
        <td class="num">${pct(r["完全匹配通过率"],1)}</td>
        <td class="num">${pct(r["业务等价完全匹配率"],1)}</td>
        <td class="num">${r["字错误总数S+D+I"]}</td>
        <td class="num">${pct(r["错误数占全体比例"],1)}</td>
        <td class="num">${Number(r["P95耗时_秒"]).toFixed(2)}s</td>
      </tr>`;
  }).join("");
}
function syncSortIcons(){
  document.querySelectorAll("th.sortable").forEach(th => {
    th.querySelectorAll(".sort-ind").forEach(el => el.remove());
    if(th.dataset.sort === modKey){
      const sp = document.createElement("span");
      sp.className = "sort-ind";
      sp.textContent = modAsc ? "↑" : "↓";
      th.appendChild(sp);
    }
  });
}
document.querySelectorAll("th.sortable").forEach(th => th.addEventListener("click", () => {
  const k = th.dataset.sort;
  if(modKey===k) modAsc=!modAsc; else { modKey=k; modAsc=false; }
  syncSortIcons(); renderMods();
}));
syncSortIcons(); renderMods();

(function(){
  const rows = DATA.noise;
  document.getElementById("noiseBody").innerHTML = rows.map(r => {
    const d = Number(r["相对干净基线CER变化_百分点"] || 0);
    const dStr = r.condition_key==="clean" ? "—" : `${d>0?"+":""}${d.toFixed(1)}`;
    const dCls = d > 15 ? "txt-err" : (d < 0 ? "txt-ok" : "muted");
    return `
      <tr>
        <td>${esc(r["噪声条件"].replace("（基线）",""))}</td>
        <td class="num">${pct(r["CER_微平均"],1)}</td>
        <td class="num">${pct(r["CER_业务等价参考微平均"],1)}</td>
        <td class="num">${pct(r["完全匹配通过率"],1)}</td>
        <td class="num ${r.condition_key==="clean"?"muted":dCls}">${dStr}</td>
      </tr>`;
  }).join("");

  const W=540, H=240, padL=44, padR=24, padT=22, padB=36, inset=24;
  const pw=W-padL-padR, ph=H-padT-padB;
  const xAt = i => padL + inset + (rows.length>1 ? i*(pw-inset*2)/(rows.length-1) : 0);
  const pts = k => rows.map((r,i) => [xAt(i), padT+ph-(Math.min(Number(r[k])*100,100)/100)*ph, Number(r[k])*100]);
  let g="";
  for(let i=0;i<=4;i++){
    const v=i*25, y=padT+ph-(v/100)*ph;
    g+=`<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#EFEFF2"/>`;
    g+=`<text x="${padL-8}" y="${y+3.5}" text-anchor="end" font-size="10.5" fill="#8B8B94" font-family="monospace">${v}%</text>`;
  }
  const p1=pts("CER_微平均"), p2=pts("CER_业务等价参考微平均"), p3=pts("完全匹配通过率");
  const line = (arr,c,d="") => `<polyline fill="none" stroke="${c}" stroke-width="1.8" ${d?`stroke-dasharray="${d}"`:""} points="${arr.map(p=>`${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ")}"/>`;
  const dot = (arr,c,dy) => arr.map(p=>`<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3" fill="${c}"/><text x="${p[0].toFixed(1)}" y="${(p[1]+dy).toFixed(1)}" text-anchor="middle" font-size="10" fill="${c}" font-family="monospace">${p[2].toFixed(1)}%</text>`).join("");
  const xl = rows.map((r,i)=>`<text x="${xAt(i).toFixed(1)}" y="${H-10}" text-anchor="middle" font-size="11" fill="#55555C">${r.condition_key==="clean"?"干净":r.condition_key.replace("SNR_","")}</text>`).join("");
  document.getElementById("noiseChart").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${g}${line(p1,"#B42318")}${line(p2,"#111113","4,3")}${line(p3,"#14705B")}${dot(p1,"#B42318",-10)}${dot(p2,"#111113",16)}${xl}</svg>
    <div class="legend"><span><i style="background:#B42318"></i>严格 CER</span><span><i style="border-top:2px dashed #111113;height:0"></i>业务等价 CER</span><span><i style="background:#14705B"></i>严格全对率</span></div>`;
})();

// Tab 4: Cases
(function(){
  const modSel = document.getElementById("filterMod");
  [...new Set(DATA.cases.map(c=>c.module))].forEach(m => {
    const o=document.createElement("option"); o.value=m; o.textContent=m; modSel.appendChild(o);
  });
  const tbody=document.getElementById("casesBody"), cnt=document.getElementById("filterCount");
  const sEl=document.getElementById("caseSearch"), pEl=document.getElementById("filterPri"), mEl=document.getElementById("filterMatch");

  function draw(){
    const q=sEl.value.trim().toLowerCase(), mod=modSel.value, pri=pEl.value, mt=mEl.value;
    const list=DATA.cases.filter(c => {
      if(mod && c.module!==mod) return false;
      if(pri && c.priority!==pri) return false;
      if(mt && c.match_type!==mt) return false;
      if(q && !`${c.case_id} ${c.module} ${c.scenario} ${c.ref} ${c.actual} ${c.hotword?c.hotword.text:""}`.toLowerCase().includes(q)) return false;
      return true;
    });
    cnt.textContent=`${list.length} / ${DATA.cases.length}`;
    if(!list.length){ tbody.innerHTML=`<tr><td colspan="10" class="muted" style="padding:28px 0;text-align:center">无匹配记录</td></tr>`; return; }
    tbody.innerHTML = list.map(c => {
      const [dc,dl] = MATCH_LABEL[c.match_type] || ["dot-idle", c.match_type];
      const cerCls = c.cer>0 ? (c.cer_biz>0 ? "txt-err" : "txt-warn") : "muted";
      return `
        <tr>
          <td class="mono" style="white-space:nowrap">${esc(c.case_id)}</td>
          <td style="white-space:nowrap" class="muted">${esc(c.module)}</td>
          <td class="mono muted">${esc(c.priority)}</td>
          <td><span class="status-inline"><i class="dot ${dc}"></i>${dl}</span></td>
          <td>${esc(c.ref)}</td>
          <td>${esc(c.actual)}</td>
          <td class="num ${cerCls}">${pct(c.cer,1)}</td>
          <td class="num muted">${esc(c.sdi)}</td>
          <td class="num muted">${c.lat.toFixed(2)}s</td>
          <td><button type="button" class="link-btn expand-btn" data-cid="${esc(c.case_id)}">对比</button></td>
        </tr>`;
    }).join("");

    tbody.querySelectorAll(".expand-btn").forEach(btn => btn.addEventListener("click", () => {
      const tr=btn.closest("tr"), nx=tr.nextElementSibling;
      if(nx && nx.classList.contains("expand-row")){ nx.remove(); btn.textContent="对比"; return; }
      const c=DATA.cases.find(x=>x.case_id===btn.dataset.cid);
      const sp=c.simp?`${esc(c.simp.text)} <span class="mono muted">(${pct(c.simp.cer,1)})</span>`:"—";
      const hw=c.hotword?`${esc(c.hotword.text)} <span class="mono muted">(${pct(c.hotword.cer,1)} · ${c.hotword.lat.toFixed(2)}s)</span>`:"—";
      const row=document.createElement("tr");
      row.className="expand-row";
      row.innerHTML=`<td colspan="10"><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;font-size:12.5px;line-height:1.6">
        <div><span class="muted">场景</span><br>${esc(c.scenario)} · <span class="mono muted">${esc(c.condition)}</span></div>
        <div><span class="muted">简体引导 Prompt</span><br>${sp}</div>
        <div><span class="muted">简体+热词 Prompt</span><br>${hw}</div>
        <div><span class="muted">字符差异</span><br>${esc(c.note||"无差异")}</div>
      </div></td>`;
      tr.after(row); btn.textContent="收起";
    }));
  }
  [sEl,modSel,pEl,mEl].forEach(el => el.addEventListener(el.tagName==="INPUT"?"input":"change", draw));
  document.getElementById("resetBtn").addEventListener("click", ()=>{ sEl.value=""; modSel.value=""; pEl.value=""; mEl.value=""; draw(); });
  draw();
})();
</script>
</body>
</html>
"""


def generate_dashboard(out_path: Path | None = None) -> Path:
    payload = collect_payload()
    json_str = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json_str)
    out = out_path or (PROJECT_ROOT / "reports" / "dashboard.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = generate_dashboard()
    print(f"已生成交互式评测看板: {p} ({p.stat().st_size / 1024:.1f} KB)")
