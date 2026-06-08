@echo off
chcp 65001 >nul
cd /d "E:\my-project\周杰伦声音复刻"

echo ========================================
echo   周杰伦声音复刻 - RVC 推理界面
echo ========================================
echo.
echo 启动中，稍等...
echo.

set PYTHONIOENCODING=utf-8

rvc_venv\Scripts\python.exe -c "import sys; exec(open('scripts/launch_rvc.py').read())"

pause
