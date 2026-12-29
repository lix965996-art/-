@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
title 批量测试（仅使用真人录音）
echo ==========================================================
echo  纯真人录音批量测试：
echo  1. 查找 data\audio\recordings\{用例编号}.wav 及 custom_recordings.csv
echo  2. 先自动备份旧明细到 results\backups（不删任何旧文件）
echo  3. 只用真人录音生成新结果，未录音的用例保持“未执行”
echo  提示：如果当前还没有真人录音，请先用 start.bat 菜单【2】录音。
echo ==========================================================
echo.
".venv\Scripts\python.exe" main.py all --fresh-start
echo.
pause
