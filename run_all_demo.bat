@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
title 一键运行完整测试流程（含合成示例语音）
".venv\Scripts\python.exe" main.py all --with-synthetic
echo.
echo 完成后请查看：
echo   results\test_results.xlsx  (Excel 统计表)
echo   reports\test_report.md     (Markdown 测试报告)
echo   reports\figures\           (PNG 图表)
pause
