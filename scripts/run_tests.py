# -*- coding: utf-8 -*-
"""
批量测试执行模块。

核心原则：
1. 所有“实际识别结果”均来自 Whisper 对真实音频文件的推理输出；
2. 优先使用用户真人录音（data/audio/recordings/{用例编号}.wav 或 .mp3，或
   data/transcripts/custom_recordings.csv 指定的音频），其次才在显式开启合成示例模式时使用 TTS 合成语音；
3. 未执行的测试用例保持“测试状态=未执行”、“实际识别结果”为空，绝不伪造；
4. 每次运行都会保存不可变的执行明细 results/run_details.csv 与执行元数据 results/execution_meta.json。
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from scripts.build_test_cases import build_cases, save_cases
from scripts.audio_tools import add_noise_at_snr, synthesize_tts_sapi
from scripts.config_loader import PROJECT_ROOT, ensure_project_dirs, load_config, resolve_path
from scripts.speech_recognition import WhisperRecognizer
from scripts.text_utils import compute_pair_metrics, describe_char_errors, normalize_text


def _load_cases_df(cfg: Dict[str, Any]) -> pd.DataFrame:
    csv_p = resolve_path(cfg["paths"]["test_cases_csv"])
    if not csv_p.exists():
        df = build_cases()
        save_cases(df, cfg)
    # dtype=str 防止 “10086” 被当成整数、空字符串被当成 NaN
    df = pd.read_csv(csv_p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    return df


def _load_manifest_path() -> Path:
    return PROJECT_ROOT / "data" / "ground_truth" / "sample_manifest.csv"


def find_real_recording(case_id: str, cfg: Dict[str, Any]) -> Optional[Path]:
    """
    查找该用例对应的真人录音：
    1. data/transcripts/custom_recordings.csv（列：case_id, audio_path[, reference_text]）
    2. data/audio/recordings/{case_id}.wav / .mp3
    3. data/audio/recordings/{case_id}_*.wav（交互菜单为指定用例录音时生成）
    """
    rec_dir = resolve_path(cfg["paths"]["recordings_dir"])
    custom_csv = PROJECT_ROOT / "data" / "transcripts" / "custom_recordings.csv"
    if custom_csv.exists():
        cdf = pd.read_csv(custom_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        matched = cdf[cdf["case_id"] == case_id]
        if len(matched) > 0:
            p = resolve_path(matched.iloc[0]["audio_path"])
            if p.exists():
                return p
    for ext in (".wav", ".mp3"):
        p = rec_dir / f"{case_id}{ext}"
        if p.exists():
            return p
    globbed = sorted(rec_dir.glob(f"{case_id}_*.wav")) + sorted(rec_dir.glob(f"{case_id}_*.mp3"))
    if globbed:
        return globbed[-1]
    return None


def _prepare_tts_clean_audio(
    case_row: pd.Series,
    voice_names: List[str],
    cfg: Dict[str, Any],
    regenerate: bool = False,
) -> Path:
    """为单条用例合成（或复用已有）干净示例语音，并记录到样本清单 manifest。"""
    clean_dir = resolve_path(cfg["paths"]["clean_audio_dir"])
    clean_dir.mkdir(parents=True, exist_ok=True)
    case_id = case_row["测试用例编号"]
    out_wav = clean_dir / f"{case_id}.wav"

    manifest_path = _load_manifest_path()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        mdf = pd.read_csv(manifest_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    else:
        mdf = pd.DataFrame(columns=["case_id", "clean_wav", "utterance", "voice", "tts_rate", "speech_source", "note"])

    # 用用例编号稳定哈希选音色，保证同一用例音色固定且多音色覆盖
    voice = voice_names[sum(ord(c) for c in case_id) % len(voice_names)]
    rate = 0
    utterance = case_row["用户语音指令"]

    need_gen = regenerate or not out_wav.exists()
    if not need_gen and len(mdf[mdf["case_id"] == case_id]) > 0:
        old_row = mdf[mdf["case_id"] == case_id].iloc[-1]
        if old_row["utterance"] != utterance or old_row["voice"] != voice:
            need_gen = True

    if need_gen:
        synthesize_tts_sapi(utterance, out_wav, voice_name=voice, rate=rate)

    mdf = mdf[mdf["case_id"] != case_id]
    new_m = pd.DataFrame([{
        "case_id": case_id,
        "clean_wav": str(out_wav.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "utterance": utterance,
        "voice": voice,
        "tts_rate": str(rate),
        "speech_source": "synthetic_tts",
        "note": "Windows SAPI 合成语音示例数据（非真人录音）",
    }])
    mdf = pd.concat([mdf, new_m], ignore_index=True).sort_values("case_id")
    mdf.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    return out_wav


def run_test_suite(
    with_synthetic: bool = False,
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    limit: Optional[int] = None,
    module_filter: Optional[str] = None,
    case_ids: Optional[List[str]] = None,
    regenerate_audio: bool = False,
    fresh_start: bool = False,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    执行测试用例并回填 test_cases.csv，同时输出 run_details.csv（每次推理一行）。

    参数：
        with_synthetic: 没有真人录音的用例，是否使用 SAPI 合成语音生成示例音频来跑通流程。
                        False 时只测有真人录音的用例，其余保持“未执行”。
    """
    cfg = cfg or load_config()
    ensure_project_dirs(cfg)
    df = _load_cases_df(cfg)

    # 过滤本次要执行的用例
    target_indices = list(df.index)
    if module_filter:
        target_indices = [i for i in target_indices if df.at[i, "测试模块"] == module_filter]
    if case_ids:
        id_set = set(case_ids)
        target_indices = [i for i in target_indices if df.at[i, "测试用例编号"] in id_set]
    if limit is not None:
        target_indices = target_indices[:limit]

    # 备份旧版用例表到 results/backups（绝不直接无备份覆盖）
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = results_dir / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    cases_csv = resolve_path(cfg["paths"]["test_cases_csv"])
    if cases_csv.exists():
        shutil.copy2(cases_csv, backup_dir / f"test_cases_before_{run_ts}.csv")

    rec = WhisperRecognizer(model_name=model_name, device=device, cfg=cfg)
    # 先触发一次模型加载（下载权重+加载到显存），单独记录加载耗时
    rec.load_model()

    mcfg = cfg["model"]
    snr_levels = cfg["noise"]["snr_levels_db"]
    voice_names = cfg["demo"]["tts_voice_names"]

    # 本次执行范围相关的已有 run_details：若存在则读取并移除本次被重跑 (case_id, condition) 的旧行
    run_details_path = results_dir / "run_details.csv"
    existing_details = pd.DataFrame()
    if run_details_path.exists():
        existing_details = pd.read_csv(run_details_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if fresh_start:
            # fresh_start 模式先把旧执行明细完整备份到 results/backups，不删数据，再从本轮执行结果开始构建
            shutil.copy2(run_details_path, backup_dir / f"run_details_before_fresh_{run_ts}.csv")
            existing_details = pd.DataFrame()

    detail_rows: List[Dict[str, Any]] = []
    replaced_keys = set()
    skipped_count = 0
    executed_case_count = 0

    print(f"\n开始执行测试：模型={rec.model_name}，设备={rec.device}，模型加载耗时={rec.model_load_time_sec}s")
    print(f"本次候选测试用例：{len(target_indices)} 条 | 合成示例兜底={'开启' if with_synthetic else '关闭'}\n")

    for idx in target_indices:
        row = df.loc[idx]
        cid = row["测试用例编号"]
        module = row["测试模块"]
        scenario = row["测试场景"]
        ref_text = row["标准参考文本"]

        real_wav = find_real_recording(cid, cfg)
        if real_wav is not None:
            clean_audio = real_wav
            speech_source = "real_recording"
            speech_source_cn = "真实录音(real_recording)"
        elif with_synthetic:
            clean_audio = _prepare_tts_clean_audio(row, voice_names, cfg, regenerate=regenerate_audio)
            speech_source = "synthetic_tts"
            speech_source_cn = "合成示例语音(synthetic_tts)"
        else:
            # 没有真人录音且未开启合成示例：不执行，不伪造
            skipped_count += 1
            # 清理可能残留的旧结果字段（保持“未执行”语义一致）
            continue

        # 确定本用例需要测试的条件列表：(condition_key, snr_db或None)
        main_cond_text = row["主测试噪声条件"].strip() or "clean"
        conditions: List[Tuple[str, Optional[float]]] = [("clean", None)]
        target_snrs: List[float] = []
        if main_cond_text.startswith("SNR_"):
            try:
                main_snr = float(main_cond_text.replace("SNR_", "").replace("dB", ""))
                target_snrs.append(main_snr)
            except ValueError:
                main_snr = None
        else:
            main_snr = None

        # 噪声模块自动补充 clean 与所有 SNR 档位做同集对照
        if module == "噪声环境测试" or target_snrs:
            target_snrs.extend(snr_levels)
        # 去重保持顺序
        seen_snr = set()
        ordered_snrs = []
        for s in target_snrs:
            if s not in seen_snr:
                seen_snr.add(s)
                ordered_snrs.append(s)
        for s in ordered_snrs:
            conditions.append((f"SNR_{s:g}dB", s))

        executed_case_count += 1
        primary_result_filled = False

        for cond_key, snr_db in conditions:
            # 确定本条执行的音频文件
            noise_source = "none"
            if snr_db is None:
                exec_audio = clean_audio
            else:
                # 真实录音也可加噪做对比，此时数据来源标记为 真实录音+合成噪声
                noise_source = "synthetic_pink_noise"
                noise_dir = resolve_path(cfg["paths"]["noise_audio_dir"])
                noise_dir.mkdir(parents=True, exist_ok=True)
                tag = "real" if speech_source == "real_recording" else "tts"
                exec_audio = noise_dir / f"{cid}_{tag}_SNR_{snr_db:g}dB.wav"
                add_noise_at_snr(clean_audio, exec_audio, snr_db=snr_db, seed=1000 + sum(ord(c) for c in cid) + int(snr_db))

            r = rec.transcribe_one(exec_audio)
            actual_text = r["text"] if r["success"] else ""
            metrics = compute_pair_metrics(ref_text, actual_text)

            # 判定测试状态（口径见 config.metrics.explain）
            pass_th = float(cfg["metrics"]["pass_cer_threshold"])
            if not r["success"]:
                status = "识别异常"
            else:
                status = "通过" if metrics["cer"] <= pass_th else "不通过"

            error_note = "" if status == "通过" else (r["error"] if not r["success"] else describe_char_errors(ref_text, actual_text))
            data_source_cn = speech_source_cn if snr_db is None else f"{speech_source_cn}+合成噪声(SNR={snr_db:g}dB)"

            detail = {
                "run_timestamp": run_ts,
                "case_id": cid,
                "module": module,
                "scenario": scenario,
                "priority": row["测试优先级"],
                "condition": cond_key,
                "snr_db": "" if snr_db is None else f"{snr_db:g}",
                "noise_source": noise_source,
                "speech_source": speech_source,
                "data_source_cn": data_source_cn,
                "audio_path": str(exec_audio.relative_to(PROJECT_ROOT)).replace("\\", "/") if exec_audio.is_relative_to(PROJECT_ROOT) else str(exec_audio),
                "reference_text": ref_text,
                "actual_text": actual_text,
                "status": status,
                "processing_time_sec": r["processing_time_sec"],
                "success": int(r["success"]),
                "error_message": r["error"],
                "auto_error_note": error_note,
                **metrics,
            }
            detail_rows.append(detail)
            replaced_keys.add((cid, cond_key))
            print(
                f"[{len(detail_rows):03d}] {cid} | {cond_key:10s} | {status:4s} | CER={metrics['cer']:.3f} "
                f"| {r['processing_time_sec']:.2f}s | 参考: {ref_text[:22]} -> 识别: {actual_text[:24]}",
                flush=True,
            )

            # 主测试条件对应的执行结果回填到 test_cases.csv 对应行
            is_primary = (snr_db is None and main_cond_text == "clean") or (
                snr_db is not None and cond_key.lower() == main_cond_text.lower()
            )
            if is_primary:
                primary_result_filled = True
                df.at[idx, "实际识别结果"] = actual_text
                df.at[idx, "测试状态"] = status
                df.at[idx, "问题描述"] = f"自动初判：{error_note}" if error_note else ""
                df.at[idx, "主测试噪声条件"] = cond_key
                df.at[idx, "音频文件路径"] = detail["audio_path"]
                df.at[idx, "数据来源"] = data_source_cn
                df.at[idx, "识别耗时_秒"] = f"{r['processing_time_sec']:.4f}"
                df.at[idx, "WER_词错误率"] = f"{metrics['wer']:.4f}"
                df.at[idx, "CER_字错误率"] = f"{metrics['cer']:.4f}"
                df.at[idx, "CER_数字归一参考"] = f"{metrics['cer_digit_norm']:.4f}"
                df.at[idx, "错误初判_待人工复核"] = error_note

        # 若主条件因异常情况未命中，兜底取该用例第一条执行结果回填
        if not primary_result_filled:
            first_of_case = next((d for d in detail_rows if d["case_id"] == cid), None)
            if first_of_case:
                df.at[idx, "实际识别结果"] = first_of_case["actual_text"]
                df.at[idx, "测试状态"] = first_of_case["status"]
                df.at[idx, "音频文件路径"] = first_of_case["audio_path"]
                df.at[idx, "数据来源"] = first_of_case["data_source_cn"]
                df.at[idx, "识别耗时_秒"] = first_of_case["processing_time_sec"]
                df.at[idx, "WER_词错误率"] = first_of_case["wer"]
                df.at[idx, "CER_字错误率"] = first_of_case["cer"]
                df.at[idx, "CER_数字归一参考"] = first_of_case["cer_digit_norm"]

    # 合并历史 run_details（剔除本次重跑过的 case_id+condition 旧记录，其余保留以便用户真人录音与示例分开追溯）
    new_df = pd.DataFrame(detail_rows)
    if len(existing_details) > 0:
        keep_mask = []
        for _, er in existing_details.iterrows():
            keep_mask.append((er.get("case_id", ""), er.get("condition", "clean")) not in replaced_keys)
        kept = existing_details[keep_mask].copy()
        # 列对齐：新列优先
        for col in new_df.columns:
            if col not in kept.columns:
                kept[col] = ""
        combined = pd.concat([kept[new_df.columns], new_df], ignore_index=True) if len(new_df) else kept[new_df.columns]
    else:
        combined = new_df

    if len(combined) > 0:
        combined.to_csv(run_details_path, index=False, encoding="utf-8-sig")
        # 按时间戳归档本轮明细快照到 results/runs/，便于回归对比与历史追溯
        archive_dir = results_dir / "runs"
        archive_dir.mkdir(parents=True, exist_ok=True)
        if len(new_df) > 0:
            new_df.to_csv(archive_dir / f"run_details_this_batch_{run_ts}.csv", index=False, encoding="utf-8-sig")
        # 同步输出原始结果 JSON
        with open(results_dir / "raw_results.json", "w", encoding="utf-8") as f:
            json.dump(detail_rows, f, ensure_ascii=False, indent=2)

    # 保存回填后的用例 CSV 与 Excel（fresh_start 且本轮 0 条实际执行时，不改动磁盘原有结果，防止误清空）
    if not (fresh_start and len(new_df) == 0):
        if fresh_start and len(new_df) > 0:
            executed_cids = set(new_df["case_id"].astype(str).tolist())
            reset_mask = (~df["测试用例编号"].astype(str).isin(executed_cids))
            if module_filter or case_ids:
                allowed_cids = set(df.loc[target_indices, "测试用例编号"].astype(str).tolist())
                reset_mask = reset_mask & df["测试用例编号"].astype(str).isin(allowed_cids)
            df.loc[reset_mask, "测试状态"] = "未执行"
            for blank_col in ["实际识别结果", "问题描述", "数据来源", "识别耗时_秒", "WER_词错误率", "CER_字错误率", "CER_数字归一参考"]:
                if blank_col in df.columns:
                    df.loc[reset_mask, blank_col] = ""
            if "CER_业务等价参考" in df.columns:
                df.loc[reset_mask, "CER_业务等价参考"] = ""
        save_cases(df, cfg)

    import torch
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A (CPU)"
    meta = {
        "last_run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": rec.model_name,
        "device": rec.device,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "torch_cuda_build": str(torch.version.cuda),
        "language": mcfg["language"],
        "temperature": mcfg["temperature"],
        "beam_size": mcfg.get("beam_size"),
        "condition_on_previous_text": mcfg.get("condition_on_previous_text", False),
        "model_load_time_sec": rec.model_load_time_sec,
        "with_synthetic": with_synthetic,
        "fresh_start": fresh_start,
        "executed_case_count_this_run": executed_case_count,
        "skipped_case_count_this_run": skipped_count,
        "inference_calls_this_run": len(detail_rows),
        "run_details_csv": (Path(cfg["paths"]["results_dir"]) / run_details_path.name).as_posix(),
    }
    meta_path = results_dir / "execution_meta.json"
    # 若是分多次追加测试（例如先合成示例、再录几条真人录音），保留全部 metadata 列表历史
    history = []
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                old = json.load(f)
            history = old.get("history", []) if isinstance(old, dict) else (old if isinstance(old, list) else [])
        except Exception:
            history = []
    history.append(meta)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"latest": meta, "history": history}, f, ensure_ascii=False, indent=2)

    print("\n===== 本轮执行汇总 =====")
    print(f"本轮覆盖用例数：{executed_case_count} | 无音频跳过用例数：{skipped_count} | 本轮实际推理次数：{len(detail_rows)}")
    print(f"用例表已更新：{cases_csv}")
    print(f"执行明细已保存：{run_details_path}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="批量执行智能座舱语音测试用例")
    parser.add_argument("--with-synthetic", action="store_true", help="无真人录音的用例使用 TTS 合成示例音频跑通流程（明确标记来源）")
    parser.add_argument("--model", default=None, help="指定 Whisper 模型，如 tiny/base/small/medium，默认读取 config.json")
    parser.add_argument("--device", default=None, help="指定运行设备 cuda / cpu / auto")
    parser.add_argument("--limit", type=int, default=None, help="最多执行前 N 条用例（用于快速冒烟测试）")
    parser.add_argument("--module", default=None, help="只执行指定测试模块（如 空调控制）")
    parser.add_argument("--case-id", nargs="*", default=None, help="只执行指定用例编号（如 TC-AC-001 TC-WIN-001）")
    parser.add_argument("--regenerate-audio", action="store_true", help="强制重新生成合成语音")
    args = parser.parse_args()

    run_test_suite(
        with_synthetic=args.with_synthetic,
        model_name=args.model,
        device=args.device,
        limit=args.limit,
        module_filter=args.module,
        case_ids=args.case_id,
        regenerate_audio=args.regenerate_audio,
    )


if __name__ == "__main__":
    main()
