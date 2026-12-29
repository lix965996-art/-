# -*- coding: utf-8 -*-
"""
音频工具：
1. 麦克风录音（sounddevice + soundfile），保存为标准 16kHz 单声道 WAV；
2. Windows 系统自带 SAPI 离线 TTS 合成示例语音（仅用于构造“示例数据”，明确标记 synthetic_tts）；
3. 可控信噪比（SNR）加噪工具，生成噪声测试音频（明确标记 synthetic_noise）。
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import math
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf

from scripts.config_loader import PROJECT_ROOT

TARGET_SR = 16000


def list_input_devices() -> list[dict]:
    """列出可用的麦克风输入设备（只读，不修改系统默认设备）。"""
    import sounddevice as sd

    devices = []
    for idx, d in enumerate(sd.query_devices()):
        if d.get("max_input_channels", 0) > 0:
            devices.append({
                "index": idx,
                "name": d["name"],
                "max_input_channels": d["max_input_channels"],
                "default_samplerate": d["default_samplerate"],
            })
    return devices


def _resample_to_16k_mono(data: np.ndarray, sr: int) -> np.ndarray:
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    data = data.astype(np.float32)
    if sr == TARGET_SR:
        return data
    duration = len(data) / sr
    n_target = max(1, int(round(duration * TARGET_SR)))
    x_old = np.linspace(0.0, duration, num=len(data), endpoint=False)
    x_new = np.linspace(0.0, duration, num=n_target, endpoint=False)
    return np.interp(x_new, x_old, data).astype(np.float32)


def save_wav_16k(audio: np.ndarray, out_path: str | Path, sr: int = TARGET_SR) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if sr != TARGET_SR:
        audio = _resample_to_16k_mono(audio, sr)
    # 防止削波
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    sf.write(str(out), audio, TARGET_SR, subtype="PCM_16")
    return out


def record_from_microphone(
    out_path: str | Path,
    duration_sec: float = 5.0,
    device_index: Optional[int] = None,
    press_enter_to_stop: bool = False,
) -> Path:
    """
    从默认麦克风录音并保存为标准 16kHz 单声道 WAV。
    健壮性处理：先读取目标声卡的原生采样率（如 Realtek 麦克风常为 44100/48000 Hz），
    按声卡原生采样率采集，再重采样到 16kHz，避免声卡不支持 16000Hz 直接采集导致报错。
    录音来源标记为 real_recording（真人真实录音）。
    """
    import sounddevice as sd

    dev = device_index if device_index is not None else sd.default.device[0]
    try:
        dev_info = sd.query_devices(dev, "input")
        native_sr = int(round(dev_info["default_samplerate"]))
    except Exception:
        native_sr = TARGET_SR

    print(f"[使用麦克风] {dev_info.get('name', dev) if 'dev_info' in dir() else dev} | 采集采样率 {native_sr} Hz -> 保存为 {TARGET_SR} Hz")

    if press_enter_to_stop:
        chunks = []

        def callback(indata, frames, time_info, status):  # noqa: ARG001
            chunks.append(indata.copy())

        with sd.InputStream(samplerate=native_sr, channels=1, dtype="float32", device=device_index, callback=callback):
            print("[录音中] 请说话，说完后按【回车键】结束录音。")
            input()

        audio = np.concatenate(chunks, axis=0) if chunks else np.zeros((1,), dtype=np.float32)
        saved = save_wav_16k(audio, out_path, native_sr)
    else:
        print(f"[准备录音] 倒计时 3 秒后开始录音（时长 {duration_sec:.0f} 秒）...")
        for s in (3, 2, 1):
            print(f"   {s}...", flush=True)
            time.sleep(1)
        print("[录音中] 请清晰说出指令！", flush=True)
        samples = int(duration_sec * native_sr)
        audio = sd.rec(samples, samplerate=native_sr, channels=1, dtype="float32", device=device_index)
        sd.wait()
        print("[录音完成] 正在保存 WAV 文件...")
        saved = save_wav_16k(np.squeeze(audio), out_path, native_sr)

    # 录音质量提示（峰值与 RMS 检查）
    data16, _ = sf.read(str(saved), dtype="float32")
    peak = float(np.max(np.abs(data16))) if len(data16) else 0.0
    rms = float(np.sqrt(np.mean(data16 ** 2))) if len(data16) else 0.0
    print(f"[音量检查] 峰值={peak:.4f}，RMS={rms:.4f}")
    if peak < 0.01:
        print("[提示] 录音信号非常微弱（可能环境很安静，或麦克风被静音/权限受限）。建议靠近麦克风大声清晰朗读。")
    return saved


def synthesize_tts_sapi(
    text: str,
    out_path: str | Path,
    voice_name: str = "Microsoft Huihui Desktop",
    rate: int = 0,
) -> Path:
    """
    调用 Windows 自带 SAPI 合成中文 WAV。
    数据属性：synthetic_tts（合成语音示例数据，非真人录音）。
    通过环境变量 SAPI_TEXT 传递中文文本，彻底避免 Windows 命令行中文编码问题。
    """
    out = Path(out_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ps1 = PROJECT_ROOT / "tools" / "sapi_tts.ps1"
    env = os.environ.copy()
    env["SAPI_TEXT"] = text
    cmd = [
        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", str(ps1),
        "-OutFile", str(out),
        "-Voice", voice_name,
        "-Rate", str(int(rate)),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, timeout=60)
    if res.returncode != 0:
        err = res.stderr.decode("gbk", errors="replace") or res.stdout.decode("gbk", errors="replace")
        raise RuntimeError(f"SAPI TTS 合成失败 ({out.name}): {err.strip()}")
    # 统一转换为 16kHz 单声道 16bit，便于后续 SNR 加噪口径一致
    data, sr = sf.read(str(out), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    save_wav_16k(data, out, sr)
    return out


def generate_pink_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """用频谱法生成粉红噪声（1/f 功率谱，低频能量更高，模拟风噪/胎噪频谱趋势）。"""
    if n_samples < 2:
        return np.zeros(n_samples, dtype=np.float32)
    white = rng.standard_normal(n_samples)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples)
    freqs[0] = freqs[1] if len(freqs) > 1 else 1.0
    spectrum = spectrum / np.sqrt(freqs)
    pink = np.fft.irfft(spectrum, n=n_samples)
    std = float(np.std(pink))
    if std > 0:
        pink = pink / std
    return pink.astype(np.float32)


def compute_active_rms(audio: np.ndarray) -> float:
    """
    计算语音有效段 RMS（剔除首尾静音与极低能量帧，避免静音拉高信噪比估计）。
    口径：取幅度高于峰值 5% 的样本帧计算均方根；若全为静音则返回 0。
    """
    if len(audio) == 0:
        return 0.0
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-8:
        return 0.0
    active = audio[np.abs(audio) >= 0.05 * peak]
    if len(active) == 0:
        active = audio
    return float(np.sqrt(np.mean(active ** 2)))


def add_noise_at_snr(
    clean_wav_path: str | Path,
    out_wav_path: str | Path,
    snr_db: float,
    seed: int = 42,
) -> Path:
    """
    将粉红噪声按指定 SNR(dB) 混入干净语音：
        SNR(dB) = 20 * log10(语音有效段RMS / 噪声RMS)
    混合后做峰值归一化防止削波（整体缩放不改变 SNR）。
    """
    data, sr = sf.read(str(clean_wav_path), dtype="float32")
    data = _resample_to_16k_mono(data, sr)
    rng = np.random.default_rng(seed)
    noise = generate_pink_noise(len(data), rng)
    speech_rms = compute_active_rms(data)
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    if noise_rms < 1e-12 or speech_rms < 1e-12:
        mixed = data.copy()
    else:
        target_noise_rms = speech_rms / (10 ** (snr_db / 20.0))
        noise_scaled = noise * (target_noise_rms / noise_rms)
        mixed = data + noise_scaled
    # 防削波缩放
    peak = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
    if peak > 0.95:
        mixed = mixed * (0.95 / peak)
    return save_wav_16k(mixed, out_wav_path, sr=TARGET_SR)
