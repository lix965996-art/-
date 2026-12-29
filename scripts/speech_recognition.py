# -*- coding: utf-8 -*-
"""
语音识别模块（基于 OpenAI Whisper 官方库）。

功能：
- 支持 WAV、MP3（同时兼容 M4A/FLAC/OGG）；
- 中文语音识别（language="zh"）；
- 输出识别文本、单段处理耗时（秒）、实际运行设备（cuda/cpu）、错误信息；
- 支持批量处理多段语音；
- 单条识别失败不影响整批任务，异常堆栈写入 results/errors.log。
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from scripts.config_loader import PROJECT_ROOT, load_config, resolve_path

SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}


def detect_device(preference: str = "auto") -> str:
    """根据配置与 CUDA 可用性选择计算设备，返回 'cuda' 或 'cpu'。"""
    pref = (preference or "auto").lower()
    if pref in ("cuda", "gpu"):
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        raise RuntimeError("配置要求使用 GPU(cuda)，但当前 torch.cuda.is_available() 为 False。")
    if pref == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "cpu"


class WhisperRecognizer:
    """Whisper 模型封装：模型只加载一次，支持单条与批量推理。"""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.cfg = cfg or load_config()
        mcfg = self.cfg["model"]
        self.model_name = model_name or mcfg["name"]
        self.device_pref = device or mcfg["device"]
        self.download_root = str(resolve_path(mcfg["download_root"]))
        Path(self.download_root).mkdir(parents=True, exist_ok=True)
        self.model = None
        self.device: Optional[str] = None
        self.model_load_time_sec: float = 0.0

    def load_model(self) -> None:
        import whisper

        self.device = detect_device(self.device_pref)
        t0 = time.perf_counter()
        self.model = whisper.load_model(
            self.model_name,
            device=self.device,
            download_root=self.download_root,
        )
        self.model_load_time_sec = round(time.perf_counter() - t0, 3)

    def transcribe_one(
        self,
        audio_path: str | Path,
        language: Optional[str] = None,
        temperature: Optional[float] = None,
        beam_size: Optional[int] = None,
        condition_on_previous_text: Optional[bool] = None,
        initial_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        识别单个音频文件。
        耗时口径：processing_time_sec 为从调用 model.transcribe 到返回的墙钟耗时（秒），
        包含音频读取解码与神经网络推理，不包含模型权重首次加载耗时；GPU 下做同步保证计时准确。
        """
        audio_p = Path(audio_path)
        mcfg = self.cfg["model"]
        lang = language if language is not None else mcfg["language"]
        temp = temperature if temperature is not None else mcfg["temperature"]
        beam = beam_size if beam_size is not None else mcfg.get("beam_size", 5)
        cond_prev = (
            condition_on_previous_text
            if condition_on_previous_text is not None
            else mcfg.get("condition_on_previous_text", False)
        )
        prompt = initial_prompt if initial_prompt is not None else mcfg.get("initial_prompt")

        result: Dict[str, Any] = {
            "audio_path": str(audio_p),
            "model": self.model_name,
            "device": self.device or self.device_pref,
            "text": "",
            "processing_time_sec": 0.0,
            "success": False,
            "error": "",
        }

        t_start = time.perf_counter()
        try:
            if not audio_p.exists():
                raise FileNotFoundError(f"音频文件不存在: {audio_p}")
            if audio_p.suffix.lower() not in SUPPORTED_AUDIO_EXTS:
                raise ValueError(f"不支持的音频格式: {audio_p.suffix}（支持 WAV/MP3 等 {sorted(SUPPORTED_AUDIO_EXTS)}）")
            if self.model is None:
                self.load_model()
            result["device"] = self.device

            import torch
            is_cuda = (self.device == "cuda")
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            kwargs: Dict[str, Any] = {
                "language": lang,
                "temperature": temp,
                "condition_on_previous_text": cond_prev,
                "fp16": bool(is_cuda),
                "verbose": None,
            }
            if beam is not None and int(beam) > 1 and float(temp) == 0.0:
                kwargs["beam_size"] = int(beam)
            if prompt:
                kwargs["initial_prompt"] = prompt

            out = self.model.transcribe(str(audio_p.resolve()), **kwargs)

            if is_cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            result["text"] = (out.get("text") or "").strip()
            result["processing_time_sec"] = round(elapsed, 4)
            result["success"] = True
        except Exception as exc:  # noqa: BLE001
            result["processing_time_sec"] = round(time.perf_counter() - t_start, 4)
            result["error"] = f"{type(exc).__name__}: {exc}"
            err_log = PROJECT_ROOT / "results" / "errors.log"
            err_log.parent.mkdir(parents=True, exist_ok=True)
            with open(err_log, "a", encoding="utf-8") as f:
                f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {audio_p}\n")
                f.write(traceback.format_exc())
                f.write("\n" + "-" * 60 + "\n")
        return result

    def transcribe_batch(
        self,
        audio_paths: Iterable[str | Path],
        save_json_path: Optional[str | Path] = None,
        progress: bool = True,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """批量识别：自动先加载一次模型，逐条处理并捕获异常，返回结果列表。"""
        if self.model is None:
            self.load_model()
        paths = [Path(p) for p in audio_paths]
        results: List[Dict[str, Any]] = []
        for i, p in enumerate(paths, 1):
            r = self.transcribe_one(p, **kwargs)
            results.append(r)
            if progress:
                flag = "OK" if r["success"] else "FAIL"
                preview = r["text"][:28] if r["success"] else r["error"][:40]
                print(f"[{i}/{len(paths)}] {flag} | {r['processing_time_sec']:.3f}s | {p.name} -> {preview}", flush=True)
        if save_json_path:
            out_p = Path(save_json_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
        return results
