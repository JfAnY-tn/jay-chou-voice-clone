@echo off
REM 运行音频预处理脚本（使用项目 venv）
cd /d "%~dp0"
call venv\Scripts\activate.bat
python scripts/preprocess.py --input dataset/jay_chou_songs --output dataset/jay_chou_vocals
pause
