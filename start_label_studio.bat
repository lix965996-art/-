@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
title 启动 Label Studio 数据标注平台
".venv\Scripts\python.exe" main.py label-studio
echo.
echo 如果浏览器未自动打开，请手动访问 http://localhost:8080
echo 登录信息请查看本机 label_studio\local_credentials.json
pause
