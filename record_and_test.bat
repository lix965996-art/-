@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
title 一键录音测试（打开空调，将温度设置为26度）
echo 本脚本将录制一段 5 秒的麦克风语音并用 Whisper 识别。
echo 请对着麦克风清晰说："打开空调，将温度设置为26度"
echo.
set /p REF_TEXT="如需自定义参考文本请输入后回车（直接回车默认：打开空调，将温度设置为26度）："
if "%REF_TEXT%"=="" set REF_TEXT=打开空调，将温度设置为26度
".venv\Scripts\python.exe" main.py record --duration 5 --ref "%REF_TEXT%"
echo.
pause
