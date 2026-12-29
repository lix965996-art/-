# -*- coding: utf-8 -*-
"""
智能座舱语音交互测试与数据分析平台 — 统一命令行入口 (main.py)

用法示例（请先激活虚拟环境，或使用 .venv\\Scripts\\python.exe）：
    python main.py                          # 进入交互菜单（等同双击 start.bat）
    python main.py menu                     # 进入交互菜单
    python main.py recognize 路径/音频.wav   # 识别单个或多个 WAV/MP3 文件
    python main.py build-cases              # 重新生成 120 条测试用例 CSV/Excel（注意会覆盖用例库模板）
    python main.py test --with-synthetic    # 批量测试（带合成示例语音）
    python main.py test                     # 批量测试（只测有真人录音的用例）
    python main.py metrics                  # 计算指标并导出 Excel/CSV
    python main.py report                   # 生成 PNG 图表与 Markdown 报告
    python main.py all --with-synthetic     # 一键跑通：批量测试 -> 指标Excel -> 图表报告 -> LS任务
    python main.py label-studio             # 生成标注导入任务并启动 Label Studio 服务
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scripts.config_loader import PROJECT_ROOT, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="智能座舱语音交互测试与数据分析平台")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("menu", help="进入交互式操作菜单")

    p_rec = sub.add_parser("recognize", help="识别指定的 WAV/MP3 文件")
    p_rec.add_argument("audio", nargs="+", help="一个或多个音频文件路径")
    p_rec.add_argument("--model", default=None, help="Whisper 模型名（默认读取配置 small）")

    p_tc = sub.add_parser("build-cases", help="生成测试用例库模板")
    p_tc.add_argument("--force", action="store_true", help="确认覆盖已存在的测试用例表")

    p_test = sub.add_parser("test", help="批量执行测试用例")
    p_test.add_argument("--with-synthetic", action="store_true", help="没有真人录音的用例用合成示例语音补齐")
    p_test.add_argument("--module", default=None, help="仅执行指定模块")
    p_test.add_argument("--limit", type=int, default=None, help="最多执行前 N 条用例")
    p_test.add_argument("--model", default=None)
    p_test.add_argument("--device", default=None)
    p_test.add_argument("--fresh-start", action="store_true", help="仅保留本次执行的明细（先把旧明细备份到 results/backups）")

    sub.add_parser("metrics", help="计算指标并导出 Excel/CSV")
    sub.add_parser("report", help="生成图表与 Markdown 报告")

    p_all = sub.add_parser("all", help="一键完成：批量测试 -> 指标Excel -> 图表报告 -> LS任务")
    p_all.add_argument("--with-synthetic", action="store_true")
    p_all.add_argument("--limit", type=int, default=None)
    p_all.add_argument("--fresh-start", action="store_true", help="仅保留本次执行的明细（先把旧明细备份到 results/backups）")

    sub.add_parser("label-studio", help="启动 Label Studio、初始化项目并导入标注任务")
    sub.add_parser("export-ls", help="从运行中的 Label Studio 导出最新标注并重算 Excel 与测试报告（不重跑识别）")

    p_rec_mic = sub.add_parser("record", help="麦克风录音并立即用 Whisper 识别")
    p_rec_mic.add_argument("--duration", type=float, default=5.0, help="录音时长（秒），默认 5 秒")
    p_rec_mic.add_argument("--ref", default="打开空调，将温度设置为26度", help="标准参考文本（默认：打开空调，将温度设置为26度）")

    args = parser.parse_args()
    cfg = load_config()

    if args.command in (None, "menu"):
        from scripts.interactive import main_menu
        main_menu()
        return 0

    if args.command == "recognize":
        from scripts.speech_recognition import WhisperRecognizer
        rec = WhisperRecognizer(model_name=args.model, cfg=cfg)
        rec.load_model()
        results = rec.transcribe_batch(args.audio)
        ok = sum(1 for r in results if r["success"])
        print(f"\n批量完成：成功 {ok}/{len(results)}")
        for r in results:
            if r["success"]:
                print(f"- {Path(r['audio_path']).name} ({r['processing_time_sec']:.3f}s): {r['text']}")
            else:
                print(f"- {Path(r['audio_path']).name} 失败: {r['error']}")
        return 0 if ok == len(results) else 1

    if args.command == "build-cases":
        out_csv = PROJECT_ROOT / cfg["paths"]["test_cases_csv"]
        if out_csv.exists() and not args.force:
            print(f"测试用例表已存在：{out_csv}\n为避免覆盖你的测试结果，本次未重建。如确认要重置为空模板请加 --force。")
            return 1
        from scripts.build_test_cases import build_cases, save_cases
        df = build_cases()
        save_cases(df, cfg)
        print(f"已生成 {len(df)} 条全新测试用例模板 -> {out_csv}")
        return 0

    if args.command == "test":
        from scripts.run_tests import run_test_suite
        run_test_suite(
            with_synthetic=args.with_synthetic,
            model_name=args.model,
            device=args.device,
            limit=args.limit,
            module_filter=args.module,
            fresh_start=args.fresh_start,
            cfg=cfg,
        )
        return 0

    if args.command == "metrics":
        from scripts.calculate_metrics import run_analysis
        res = run_analysis(cfg)
        print(res["overall_readable"].to_string(index=False))
        print(f"Excel 已导出：{res['excel_path']}")
        return 0

    if args.command == "report":
        from scripts.generate_report import generate_report
        r = generate_report(cfg)
        print(f"报告已生成：{r['report_path']}（含 {len(r['charts'])} 张 PNG 图表）")
        return 0

    if args.command == "all":
        from scripts.run_tests import run_test_suite
        from scripts.calculate_metrics import run_analysis
        from scripts.generate_report import generate_report
        from scripts.label_studio_helper import save_ls_tasks
        run_test_suite(with_synthetic=args.with_synthetic, limit=args.limit, fresh_start=args.fresh_start, cfg=cfg)
        run_analysis(cfg)
        r = generate_report(cfg)
        tasks_p = save_ls_tasks(source="primary")
        print("\n===== 全流程完成 =====")
        print(f"Excel 结果表: {PROJECT_ROOT / 'results' / 'test_results.xlsx'}")
        print(f"Markdown 报告: {r['report_path']}")
        print(f"PNG 图表目录: {PROJECT_ROOT / 'reports' / 'figures'}")
        print(f"Label Studio 导入文件: {tasks_p}")
        return 0

    if args.command == "label-studio":
        from scripts.interactive import start_label_studio_process
        start_label_studio_process(open_browser=True)
        return 0

    if args.command == "export-ls":
        from scripts.label_studio_admin import (
            start_server, get_session_token, ensure_project, export_annotations
        )
        from scripts.calculate_metrics import run_analysis
        from scripts.generate_report import generate_report
        from scripts.label_studio_helper import load_human_annotations

        if not start_server(wait_sec=60):
            print("Label Studio 服务启动超时，请检查 label_studio/label_studio_server.log 或先双击 start_label_studio.bat。")
            return 1
        url = f"http://{cfg['label_studio']['host']}:{cfg['label_studio']['port']}"
        token = get_session_token(url)
        pid = ensure_project(url, token, cfg)
        exp_path, n_items = export_annotations(url, token, pid)
        print(f"已从 Label Studio 导出 {n_items} 条标注到：{exp_path}")
        df_h = load_human_annotations()
        n_auto = int(df_h["is_auto_test_submission"].sum()) if len(df_h) else 0
        n_human = len(df_h) - n_auto
        print(f"当前已导出记录构成：人工听音标注 {n_human} 条，接口验收自动提交 {n_auto} 条。")
        run_analysis(cfg)
        r = generate_report(cfg)
        print(f"已重新生成 Excel 与 Markdown 报告（未重跑识别）：\n  {r['report_path']}\n  {PROJECT_ROOT / 'results' / 'test_results.xlsx'}")
        return 0

    if args.command == "record":
        from datetime import datetime
        from scripts.audio_tools import record_from_microphone, list_input_devices
        from scripts.speech_recognition import WhisperRecognizer
        from scripts.text_utils import compute_pair_metrics, describe_char_errors

        devs = list_input_devices()
        if not devs:
            print("未检测到可用麦克风输入设备，请检查麦克风连接与 Windows 录音权限。")
            return 1
        rec_dir = PROJECT_ROOT / cfg["paths"]["recordings_dir"]
        out_wav = rec_dir / f"rec_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
        record_from_microphone(out_wav, duration_sec=args.duration)
        rec = WhisperRecognizer(cfg=cfg)
        r = rec.transcribe_one(out_wav)
        print("\n========== 识别结果 ==========")
        if r["success"]:
            print(f"识别文本：{r['text']}")
            print(f"处理耗时：{r['processing_time_sec']:.3f} 秒 | 设备：{r['device']}")
            if args.ref:
                m = compute_pair_metrics(args.ref, r["text"])
                print(f"参考文本：{args.ref}")
                print(f"CER(字错误率)：{m['cer']*100:.2f}% | WER(词错误率)：{m['wer']*100:.2f}%")
                if m["cer"] > 0:
                    print(f"差异摘要：{describe_char_errors(args.ref, r['text'])}")
        else:
            print(f"识别失败：{r['error']}")
        import json
        last_rec = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "audio_path": str(out_wav),
            "data_source": "real_recording",
            "reference_text": args.ref,
            "actual_text": r["text"],
            "processing_time_sec": r["processing_time_sec"],
            "success": r["success"],
            "error": r["error"],
        }
        if args.ref and r["success"]:
            m = compute_pair_metrics(args.ref, r["text"])
            last_rec.update({"cer": m["cer"], "wer": m["wer"], "cer_biz_norm": m["cer_biz_norm"]})
        (PROJECT_ROOT / "results" / "last_recorded_test.json").write_text(
            json.dumps(last_rec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"音频文件已保存：{out_wav}")
        print("最近一条录音测试结果已记录到 results/last_recorded_test.json")
        print("================================")
        return 0 if r["success"] else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
