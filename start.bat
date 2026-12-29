@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
title 智能座舱语音交互测试平台 - 交互菜单
".venv\Scripts\python.exe" main.py menu
pause
