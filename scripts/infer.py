"""
周杰伦声音复刻 - 命令行批量推理
用法: PYTHONPATH=fairseq_stub PYTHONIOENCODING=utf-8 rvc_venv/Scripts/python.exe scripts/infer.py
"""

import sys, os, types
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

# --- fairseq stub ---
sys.path.insert(0, str(PROJECT_DIR / 'fairseq_stub'))
for mod_name in ['fairseq', 'fairseq.data', 'fairseq.data.dictionary',
                 'fairseq.models', 'fairseq.models.hubert',
                 'fairseq.modules', 'fairseq.tasks',
                 'fairseq.checkpoint_utils', 'fairseq.utils',
                 'fairseq.dataclass']:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = types.ModuleType(mod_name)
class Dictionary: pass
sys.modules['fairseq.data.dictionary'].Dictionary = Dictionary

os.environ['PYTHONIOENCODING'] = 'utf-8'
os.chdir(str(PROJECT_DIR / 'RVC-WebUI'))
sys.path.insert(0, str(PROJECT_DIR / 'RVC-WebUI'))

import torch
import soundfile as sf
import numpy as np
from tqdm import tqdm

# Import RVC pipeline
from infer.lib.rtrvc import Config, get_vc

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')
print(f'Model: {PROJECT_DIR / "model" / "G_26800.pth"}')
print(f'Index: {PROJECT_DIR / "model"}')
print()

# Load synthesizer
config = Config()
# Use CPU for now - GPU doesn't make a huge difference for single song inference
rvc = get_vc(device, is_half=False)

# Find target songs
target_dir = PROJECT_DIR / 'target_songs'
songs = []
for d in sorted(target_dir.iterdir()):
    if d.is_dir():
        vf = d / 'vocals.wav'
        if vf.exists():
            songs.append((d.name, str(vf), str(d / 'vocals_converted.wav')))

print(f'Found {len(songs)} target songs')
print()

# Process each song
for name, input_path, output_path in tqdm(songs, desc='Converting'):
    try:
        # RVC inference
        rvc.get_vc(
            str(PROJECT_DIR / 'model' / 'G_26800.pth'),
            input_path,
            output_path,
            index_rate=0.6,
            filter_radius=3,
            rms_mix_rate=0.25,
            protect=0.33,
            f0method='rmvpe',
            f0_file=None,
            f0_up_key=0
        )
        tqdm.write(f'[OK] {name}')
    except Exception as e:
        tqdm.write(f'[FAIL] {name}: {e}')

print()
print('Done!')
