@echo off
REM 启动 UVR 人声分离工具（使用项目 venv，不依赖 C 盘）
cd /d "%~dp0"
set PYTHONPATH=%~dp0UVR
call venv\Scripts\activate.bat
cd UVR
python UVR.py
pause
