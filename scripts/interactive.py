# -*- coding: utf-8 -*-
"""
交互式操作菜单（双击 start.bat 或执行 python main.py 进入）。
把日常测试流程串成“选数字 -> 按提示操作 -> 看结果”，无需背命令行参数。
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts.audio_tools import list_input_devices, record_from_microphone
from scripts.calculate_metrics import run_analysis
from scripts.config_loader import PROJECT_ROOT, load_config, resolve_path
from scripts.generate_report import generate_report
from scripts.label_studio_helper import save_ls_tasks
from scripts.speech_recognition import WhisperRecognizer
from scripts.text_utils import compute_pair_metrics, describe_char_errors

_recognizer_singleton = None


def _get_recognizer():
    global _recognizer_singleton
    if _recognizer_singleton is None:
        rec = WhisperRecognizer()
        print("正在加载 Whisper 模型（首次使用会自动下载权重到项目 models/whisper 目录）...")
        rec.load_model()
        print(f"模型加载完成：{rec.model_name} | 设备：{rec.device} | 耗时：{rec.model_load_time_sec}s\n")
        _recognizer_singleton = rec
    return _recognizer_singleton


def _append_ad_hoc_result(record: dict) -> Path:
    out_csv = PROJECT_ROOT / "results" / "ad_hoc_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([record])
    if out_csv.exists():
        old = pd.read_csv(out_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        df = pd.concat([old, row_df.astype(str)], ignore_index=True)
    else:
        df = row_df
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_csv


def action_record_and_test() -> None:
    print("\n--- 【1】麦克风录音并立即测试 ---")
    try:
        devs = list_input_devices()
        if not devs:
            print("未检测到可用麦克风输入设备！请检查麦克风连接与 Windows 录音隐私权限。")
            return
        print(f"检测到 {len(devs)} 个录音输入设备，将使用 Windows 默认麦克风。")
    except Exception as e:
        print(f"查询音频设备出错：{e}")
        return

    dur_s = input("请输入录音时长（秒，默认 5 秒，直接回车采用默认值）：").strip()
    duration = float(dur_s) if dur_s.replace(".", "", 1).isdigit() and float(dur_s) > 0 else 5.0

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rec_dir = resolve_path(load_config()["paths"]["recordings_dir"])
    out_wav = rec_dir / f"rec_{ts}.wav"
    record_from_microphone(out_wav, duration_sec=duration)

    ref = input("请输入你刚才说的标准参考文本（可选，输入后自动计算 WER/CER；回车跳过）：").strip()
    rec = _get_recognizer()
    r = rec.transcribe_one(out_wav)
    print(f"\n识别文本：{r['text'] if r['success'] else '(识别失败)'}")
    print(f"处理耗时：{r['processing_time_sec']:.3f} 秒 | 运行设备：{r['device']}")
    print(f"音频保存路径：{out_wav}")

    record = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "audio_path": str(out_wav.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "data_source": "real_recording",
        "reference_text": ref,
        "actual_text": r["text"],
        "processing_time_sec": r["processing_time_sec"],
        "success": r["success"],
        "error": r["error"],
    }
    if ref and r["success"]:
        m = compute_pair_metrics(ref, r["text"])
        print(f"WER(词错误率)：{m['wer']*100:.2f}% | CER(字错误率)：{m['cer']*100:.2f}% | 数字归一CER：{m['cer_digit_norm']*100:.2f}%")
        if m["cer"] > 0:
            print(f"差异摘要：{describe_char_errors(ref, r['text'])}")
        record.update(m)
    _append_ad_hoc_result(record)
    print("本条临时测试结果已追加到 results/ad_hoc_results.csv")


def action_record_for_case() -> None:
    print("\n--- 【2】为指定测试用例录制真人语音 ---")
    csv_path = resolve_path(load_config()["paths"]["test_cases_csv"])
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    cid = input("请输入用例编号（例如 TC-AC-001，不知道编号可直接回车查看前 10 条）：").strip()
    if not cid:
        print(df[["测试用例编号", "测试模块", "用户语音指令"]].head(10).to_string(index=False))
        cid = input("请重新输入用例编号：").strip()
    matched = df[df["测试用例编号"] == cid]
    if len(matched) == 0:
        print(f"未找到用例编号 {cid}，操作已取消。")
        return
    row = matched.iloc[0]
    print(f"用例模块：{row['测试模块']} | 测试场景：{row['测试场景']}")
    print(f"请朗读这句话：「{row['用户语音指令']}」")

    rec_dir = resolve_path(load_config()["paths"]["recordings_dir"])
    out_wav = rec_dir / f"{cid}.wav"
    if out_wav.exists():
        print(f"注意：该用例已存在真人录音 {out_wav.name}。")
        if input("是否重新录制并覆盖它？(y/N)：").strip().lower() != "y":
            print("已取消覆盖，保留原录音。")
            return
    record_from_microphone(out_wav, duration_sec=5.0)
    rec = _get_recognizer()
    r = rec.transcribe_one(out_wav)
    ref = row["标准参考文本"]
    print(f"\n参考文本：{ref}")
    print(f"识别文本：{r['text']}")
    print(f"识别耗时：{r['processing_time_sec']:.3f} 秒")
    if r["success"]:
        m = compute_pair_metrics(ref, r["text"])
        status = "通过" if m["cer"] <= float(load_config()["metrics"]["pass_cer_threshold"]) else "不通过"
        print(f"WER：{m['wer']*100:.2f}% | CER：{m['cer']*100:.2f}% | 数字归一CER：{m['cer_digit_norm']*100:.2f}% | 状态：{status}")
        last_rec = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "case_id": cid,
            "audio_path": str(out_wav),
            "data_source": "real_recording",
            "reference_text": ref,
            "actual_text": r["text"],
            "processing_time_sec": r["processing_time_sec"],
            "success": r["success"],
            "cer": m["cer"],
            "wer": m["wer"],
            "cer_biz_norm": m["cer_biz_norm"],
        }
        (PROJECT_ROOT / "results" / "last_recorded_test.json").write_text(
            json.dumps(last_rec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("\n提示：录音已保存至 data/audio/recordings/" + cid + ".wav。下次执行批量测试（start.bat 菜单【4】或 python main.py test --with-synthetic）时，本条用例会优先使用这段真人录音并标记 real_recording，其余未录真人语音的用例继续使用已有结果或合成示例。")


def action_import_audio() -> None:
    print("\n--- 【3】导入本地 WAV / MP3 音频识别 ---")
    p_in = input("请把音频文件拖进窗口（或粘贴完整路径）后回车：").strip().strip('"')
    p = Path(p_in)
    if not p.exists():
        print(f"文件不存在：{p}")
        return
    if p.suffix.lower() not in {".wav", ".mp3", ".m4a", ".flac", ".ogg"}:
        print(f"不支持的格式 {p.suffix}，请使用 WAV 或 MP3。")
        return
    rec = _get_recognizer()
    r = rec.transcribe_one(p)
    ref = input("请输入标准参考文本（可选，用于计算 WER/CER）：").strip()
    print(f"\n识别文本：{r['text'] if r['success'] else '(失败)'}")
    print(f"处理耗时：{r['processing_time_sec']:.3f} 秒")
    if r["error"]:
        print(f"错误信息：{r['error']}")
    record = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "audio_path": str(p),
        "data_source": "user_uploaded_audio",
        "reference_text": ref,
        "actual_text": r["text"],
        "processing_time_sec": r["processing_time_sec"],
        "success": r["success"],
        "error": r["error"],
    }
    if ref and r["success"]:
        m = compute_pair_metrics(ref, r["text"])
        print(f"WER：{m['wer']*100:.2f}% | CER：{m['cer']*100:.2f}% | 数字归一CER：{m['cer_digit_norm']*100:.2f}%")
        record.update(m)
    out = _append_ad_hoc_result(record)
    print(f"结果已追加到 {out}")


def action_batch_test() -> None:
    from scripts.run_tests import run_test_suite

    print("\n--- 【4】批量执行测试用例 ---")
    print("【4a】仅使用真人录音测试（先把旧明细自动备份，未提供录音的用例标记为“未执行”，不混入旧结果）")
    print("【4b】完整示例流程（没有真人录音的用例用 TTS 合成示例语音跑通全部 120 条，明确标记来源）")
    print("【4c】只跑指定模块（可先用合成示例快速查看单个模块表现）")
    sub = input("请选择 (4a/4b/4c，默认 4b)：").strip().lower() or "4b"

    try:
        if sub == "4a":
            run_test_suite(with_synthetic=False, fresh_start=True)
        elif sub == "4c":
            mod = input("输入模块名（如 空调控制 / 车窗控制 / 模糊语义识别）：").strip()
            syn = input("无录音用例是否用合成示例补齐？(y/N)：").strip().lower() == "y"
            run_test_suite(with_synthetic=syn, module_filter=mod or None)
        else:
            run_test_suite(with_synthetic=True)

        if input("\n是否立即计算指标并生成 Excel？(y/N，默认 y)：").strip().lower() != "n":
            run_analysis()
        if input("是否立即生成图表和测试报告？(y/N，默认 y)：").strip().lower() != "n":
            r = generate_report()
            print(f"报告位置：{r['report_path']}")
    except Exception as e:
        print(f"批量执行出现异常：{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


def action_metrics() -> None:
    try:
        res = run_analysis()
        print("\n" + res["overall_readable"].to_string(index=False))
        print(f"\nExcel 已导出：{res['excel_path']}")
    except Exception as e:
        print(f"计算失败：{e}")


def action_report() -> None:
    try:
        r = generate_report()
        print(f"Markdown 报告：{r['report_path']}")
        print(f"PNG 图表目录：{PROJECT_ROOT / 'reports' / 'figures'}（共 {len(r['charts'])} 张）")
    except Exception as e:
        print(f"生成报告失败：{e}")


def start_label_studio_process(open_browser: bool = True) -> None:
    """启动 Label Studio 服务，自动确保本地用户、标注项目就绪并幂等导入任务，最后打开浏览器。"""
    from scripts.label_studio_admin import (
        start_server, get_session_token, ensure_project, import_primary_tasks, PROJECT_TITLE
    )

    print("正在启动/检查 Label Studio 服务...")
    ok = start_server(wait_sec=90)
    if not ok:
        print("Label Studio 启动超时，请查看 label_studio/label_studio_server.log 日志。")
        return
    cfg = load_config()
    url = f"http://{cfg['label_studio']['host']}:{cfg['label_studio']['port']}"
    token = get_session_token(url)
    pid = ensure_project(url, token, cfg)

    try:
        imp = import_primary_tasks(url, token, pid)
        print(f"项目《{PROJECT_TITLE}》已就绪，任务同步结果：新导入 {imp['uploaded']} 条，更新已有 {imp['updated_existing']} 条。")
    except Exception as e:
        print(f"任务同步提示：{e}（如果尚未运行语音识别测试，请先执行批量测试）")

    print(f"\n标注平台访问地址：{url}")
    print("登录信息保存在本机 label_studio/local_credentials.json，请勿分享该文件。")
    print("标注完成后导出方法：项目页面右上角 Export -> 选 JSON -> 下载后放入 label_studio/exports/ 目录，")
    print("再运行菜单【6】生成报告，报告即会自动加入 7 类人工标注统计。")
    if open_browser:
        import webbrowser
        webbrowser.open(url)


def main_menu() -> None:
    actions = {
        "1": action_record_and_test,
        "2": action_record_for_case,
        "3": action_import_audio,
        "4": action_batch_test,
        "5": action_metrics,
        "6": action_report,
        "7": lambda: start_label_studio_process(open_browser=True),
    }
    while True:
        print("\n" + "=" * 62)
        print("   智能座舱语音交互测试与数据分析平台  (ICVTA Platform)")
        print("   Intelligent Cockpit Voice Testing & Analysis Platform")
        print("=" * 62)
        print("  【1】麦克风录音并立即识别（验证“打开空调，将温度设置为26度”）")
        print("  【2】为指定测试用例录制真人录音（保存后批量测试优先使用）")
        print("  【3】导入本地 WAV / MP3 音频文件进行识别")
        print("  【4】批量执行测试用例（支持纯真人录音 / 含合成示例模式）")
        print("  【5】计算 WER/CER 等指标并导出 Excel 与 CSV")
        print("  【6】生成 PNG 图表与 Markdown 测试报告")
        print("  【7】启动/打开 Label Studio 人工标注平台（浏览器访问）")
        print("  【0】退出系统")
        print("=" * 62)
        choice = input("请输入功能编号后回车：").strip()
        if choice == "0":
            print("已退出。模型与结果均已保存在本地项目中，欢迎下次继续使用！")
            break
        fn = actions.get(choice)
        if fn:
            try:
                fn()
            except KeyboardInterrupt:
                print("\n操作已中断，返回主菜单。")
            except Exception as e:
                print(f"操作出现异常（未影响其他数据）：{type(e).__name__}: {e}")
        else:
            print("无效编号，请输入 0~7。")
