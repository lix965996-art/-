# -*- coding: utf-8 -*-
"""
指标计算与文本归一化的单元测试（pytest）。
用于验证 JiWER 在本项目中的集成是否正确（WER/CER/S/D/I 口径明确、无伪算）。
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import jiwer
import pytest

from scripts.config_loader import PROJECT_ROOT
from scripts.text_utils import compute_pair_metrics, normalize_digits, normalize_text, tokenize_words


def test_normalize_text_removes_punctuation_and_spaces():
    assert normalize_text("打开空调，将温度设置为26度。") == "打开空调将温度设置为26度"
    assert normalize_text("  Taylor Swift  ") == "taylorswift"
    assert normalize_text("") == ""
    assert normalize_text(None) == ""


def test_digit_normalization():
    assert normalize_digits("二十六度") == "26度"
    assert normalize_digits("温度二十四点五") == "温度24.5"
    assert normalize_digits("一百二十公里") == "120公里"


def test_exact_match_has_zero_wer_cer():
    r = compute_pair_metrics("打开空调，将温度设置为26度。", "打开空调将温度设置为26度")
    assert r["cer"] == 0.0
    assert r["wer"] == 0.0
    assert r["exact_match"] is True
    assert r["cer_substitutions"] + r["cer_deletions"] + r["cer_insertions"] == 0


def test_known_character_error_counts():
    # 参考 4 字“打开车窗”，识别“打开车床”（1 处替换）与“打车窗”（1 处删除）
    r_sub = compute_pair_metrics("打开车窗", "打开车床")
    assert r_sub["cer_substitutions"] == 1
    assert r_sub["cer_deletions"] == 0
    assert r_sub["cer_insertions"] == 0
    assert r_sub["ref_char_count"] == 4
    assert r_sub["cer"] == pytest.approx(0.25)

    r_del = compute_pair_metrics("打开车窗", "打车窗")
    assert r_del["cer_deletions"] == 1
    assert r_del["cer"] == pytest.approx(0.25)

    r_ins = compute_pair_metrics("关窗", "请关窗")
    assert r_ins["cer_insertions"] == 1
    assert r_ins["cer"] == pytest.approx(0.5)


def test_digit_format_difference_separated():
    # “二十六” 被规范化为 “26” 后数字归一 CER 为 0，但严格 CER > 0
    r = compute_pair_metrics("温度调到26度", "温度调到二十六度")
    assert r["cer"] > 0
    assert r["cer_digit_norm"] == 0.0
    assert r["exact_match"] is False
    assert r["exact_match_digit_norm"] is True


def test_jiwer_consistency_with_reference_interface():
    ref = "导航去广州南站"
    hyp = "导航去广州"
    r = compute_pair_metrics(ref, hyp)
    expected_cer = jiwer.cer(normalize_text(ref), normalize_text(hyp))
    assert r["cer"] == pytest.approx(round(expected_cer, 4), abs=1e-3)


def test_label_studio_xml_valid_and_contains_required_categories():
    xml_path = PROJECT_ROOT / "config" / "label_studio_config.xml"
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    assert root.tag == "View"
    choices = [c.attrib["value"] for c in root.iter("Choice")]
    for cat in ["正确识别", "语音漏识别", "同音词错误", "数字识别错误", "意图理解错误", "噪声干扰", "其他错误"]:
        assert cat in choices
    textareas = list(root.iter("TextArea"))
    assert any(t.attrib.get("name") == "corrected_text" for t in textareas)


def test_empty_hypothesis_handled_without_exception():
    r = compute_pair_metrics("关窗", "")
    assert r["cer_deletions"] == 2
    assert r["cer"] == 1.0
    assert r["wer"] == 1.0
    r2 = compute_pair_metrics("", "")
    assert r2["cer"] == 0.0
    assert r2["exact_match"] is True


def test_chinese_wer_with_jieba_tokens():
    # “打开” “车窗” 两个词完全匹配 -> WER = 0
    r = compute_pair_metrics("打开车窗", "打开车窗")
    assert r["ref_word_count"] >= 1
    assert r["wer"] == 0.0


def test_describe_char_errors_readable():
    from scripts.text_utils import describe_char_errors
    d1 = describe_char_errors("打开车窗", "打开车床")
    assert "窗" in d1 and "床" in d1 and "替换" in d1
    d2 = describe_char_errors("把车窗打开", "把车窗")
    assert "漏识别" in d2 and "打" in d2 and "开" in d2


def test_decimal_point_and_traditional_biz_norm():
    assert normalize_text("胎压是2.3还是2.5。") == "胎压是2.3还是2.5"
    assert normalize_digits("百分之四十") == "40"
    assert normalize_digits("百分之三点五") == "3.5"
    # 繁体“關窗”严格口径有错，业务等价（繁简归一）后为 0
    r = compute_pair_metrics("关窗", "關窗")
    assert r["cer"] == 0.5
    assert r["cer_biz_norm"] == 0.0
    assert r["exact_match_simp_only"] is True
    assert r["exact_match_biz_norm"] is True


def test_label_studio_7_categories_summary():
    from scripts.label_studio_helper import summarize_human_error_types, ERROR_CATEGORIES
    import pandas as pd

    df_h = pd.DataFrame([
        {"error_types": ["同音词错误"], "is_auto_test_submission": False},
        {"error_types": ["噪声干扰", "同音词错误"], "is_auto_test_submission": False},
        {"error_types": ["其他错误"], "is_auto_test_submission": True},
    ])
    summary = summarize_human_error_types(df_h)
    d_h = dict(zip(summary["错误类型"], summary["人工标注选择次数"]))
    d_a = dict(zip(summary["错误类型"], summary["接口验收自动提交次数"]))
    assert len(ERROR_CATEGORIES) == 7
    assert all(cat in d_h for cat in ERROR_CATEGORIES)
    assert d_h["同音词错误"] == 2
    assert d_h["噪声干扰"] == 1
    assert d_h["其他错误"] == 0  # 自动提交不进入人工听音统计
    assert d_a["其他错误"] == 1
    assert summary["人工标注选择次数"].sum() == 3
    assert summary["接口验收自动提交次数"].sum() == 1
    assert abs(summary["占人工标签选择比例"].sum() - 1.0) < 1e-6


def test_load_human_annotations_from_ls_json(tmp_path):
    import json as _json
    from scripts.label_studio_helper import load_human_annotations

    ls_export = [
        {
            "id": 11,
            "data": {"case_id": "TC-WIN-001", "condition": "clean", "reference_text": "关窗", "asr_text": "开窗"},
            "annotations": [
                {
                    "id": 9001,
                    "updated_at": "2026-12-29T10:00:00Z",
                    "result": [
                        {"from_name": "corrected_text", "value": {"text": ["关窗"]}},
                        {"from_name": "error_types", "value": {"choices": ["同音词错误"]}},
                        {"from_name": "problem_note", "value": {"text": ["人工复核确认"]}},
                    ],
                }
            ],
        },
        {
            "id": 12,
            "data": {"case_id": "TC-AC-001", "condition": "clean"},
            "annotations": [
                {
                    "id": 9002,
                    "updated_at": "2026-12-29T10:05:00Z",
                    "result": [
                        {"from_name": "error_types", "value": {"choices": ["其他错误"]}},
                        {"from_name": "problem_note", "value": {"text": ["【自动化接口验收测试提交】测试"]}},
                    ],
                }
            ],
        },
    ]
    (tmp_path / "export_sample.json").write_text(_json.dumps(ls_export, ensure_ascii=False), encoding="utf-8")
    df = load_human_annotations(export_dir=tmp_path)
    assert len(df) == 2
    real_rows = df[~df["is_auto_test_submission"]]
    auto_rows = df[df["is_auto_test_submission"]]
    assert len(real_rows) == 1 and len(auto_rows) == 1
    assert real_rows.iloc[0]["corrected_text"] == "关窗"
    assert real_rows.iloc[0]["error_types"] == ["同音词错误"]


def test_fresh_start_atomic_and_isolated(tmp_path, monkeypatch):
    import shutil
    import shutil as _shutil
    import pandas as pd
    import scripts.run_tests as rt_mod
    from scripts.config_loader import load_config, resolve_path

    cfg = load_config()
    real_tc_path = resolve_path(cfg["paths"]["test_cases_csv"])
    tmp_tc = tmp_path / "test_cases.csv"
    _shutil.copy2(real_tc_path, tmp_tc)
    tmp_results = tmp_path / "results"
    tmp_results.mkdir()
    # 预放一份旧明细
    pd.DataFrame([{"case_id": "OLD-001", "condition": "clean", "actual_text": "旧数据"}]).to_csv(
        tmp_results / "run_details.csv", index=False, encoding="utf-8-sig"
    )

    cfg_iso = dict(cfg)
    cfg_iso["paths"] = dict(cfg["paths"], test_cases_csv=str(tmp_tc), results_dir=str(tmp_results))

    class FakeRec:
        def __init__(self, *a, **kw):
            self.model_name = "fake"
            self.device = "cpu"
            self.model_load_time_sec = 0.01

        def load_model(self):
            return self

        def transcribe_one(self, audio_path, language="zh"):
            return {"success": True, "text": "打开空调", "processing_time_sec": 0.01, "device": "cpu", "error": ""}

    monkeypatch.setattr(rt_mod, "WhisperRecognizer", FakeRec)
    real_tc_bytes_before = real_tc_path.read_bytes()

    # 1) fresh_start 但无任何音频可执行（with_synthetic=False, limit=1）-> 不改写旧 run_details
    rt_mod.run_test_suite(with_synthetic=False, limit=1, fresh_start=True, cfg=cfg_iso)
    df_old = pd.read_csv(tmp_results / "run_details.csv", encoding="utf-8-sig")
    assert len(df_old) == 1 and df_old.iloc[0]["case_id"] == "OLD-001"

    # 2) fresh_start 且可执行 1 条（用合成兜底在临时目录运行）-> 临时 results 只含这 1 条，临时用例表其余为未执行
    # 把测试音频指向项目已存在的干净 WAV，避免 tmp 下找音频路径出错
    rt_mod.run_test_suite(with_synthetic=True, limit=1, fresh_start=True, cfg=cfg_iso)
    df_new = pd.read_csv(tmp_results / "run_details.csv", encoding="utf-8-sig")
    assert len(df_new) == 1 and "OLD-001" not in set(df_new["case_id"].astype(str))
    assert len(list((tmp_results / "backups").glob("run_details_before_fresh_*.csv"))) >= 1  # 旧明细已备份
    tc_tmp = pd.read_csv(tmp_tc, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    n_unexec = int((tc_tmp["测试状态"] == "未执行").sum())
    assert n_unexec >= 100  # 除实际执行的 1 条外，其余用例标记为未执行
    assert real_tc_path.read_bytes() == real_tc_bytes_before  # 真实项目用例表未被测试触碰


def test_excel_locked_fallback_no_crash(tmp_path, monkeypatch):
    from pathlib import Path as _P
    from scripts.calculate_metrics import _write_excel_no_lock_crash

    target = tmp_path / "test_results.xlsx"
    target.write_text("fake old", encoding="utf-8")
    calls = []

    def fake_write(path):
        p = _P(str(path))
        if p.name == "test_results.xlsx":
            raise PermissionError(13, "locked")
        p.write_text("new workbook bytes", encoding="utf-8")
        calls.append(p.name)

    out = _write_excel_no_lock_crash(fake_write, target)
    assert out != target
    assert out.name.startswith("test_results_最新_")
    assert out.read_text(encoding="utf-8") == "new workbook bytes"
    assert calls == [out.name]
