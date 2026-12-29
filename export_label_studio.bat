@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
title 一键导出 Label Studio 标注并更新报告（不重跑识别）
echo 正在从本地 Label Studio (http://localhost:8080) 导出最新标注并刷新报告...
".venv\Scripts\python.exe" main.py export-ls
echo.
pause
