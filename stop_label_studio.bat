@echo off
chcp 65001 >nul
powershell -NoProfile -Command "$conns = Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue; foreach ($c in $conns) { $p = Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue; if ($p -and ($p.Path -like '*IntelligentCockpitTest\.venv-labelstudio*' -or $p.ProcessName -like '*label-studio*')) { Stop-Process -Id $p.Id -Force; Write-Host ('Stopped Label Studio PID ' + $p.Id) } }"
echo Label Studio 已停止（如果刚才处于运行状态）。
pause
