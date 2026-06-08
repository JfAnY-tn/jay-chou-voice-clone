"""
RVC WebUI 启动脚本 - 周杰伦声音复刻
设置 fairseq stub 后启动 Gradio 推理界面
"""
import subprocess, sys, os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

# PYTHONPATH 加入 fairseq stub（绕过 fairseq 安装）
env = os.environ.copy()
env['PYTHONIOENCODING'] = 'utf-8'
env['PYTHONPATH'] = str(PROJECT_DIR / 'fairseq_stub')

print("=" * 55)
print("   周杰伦声音复刻 - RVC 推理界面")
print("=" * 55)
print()
print("  Browser: http://localhost:7860")
print()

subprocess.run(
    [sys.executable, str(PROJECT_DIR / 'RVC-WebUI' / 'infer-web.py')],
    cwd=str(PROJECT_DIR / 'RVC-WebUI'),
    env=env
)
