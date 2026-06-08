"""
周杰伦声音复刻 - 批量推理脚本
将目标歌曲的人声转为周杰伦声音
用法: python scripts/infer_batch.py
"""

import sys
import os
from pathlib import Path

# --- Setup fairseq stub (bypasses the need to install fairseq) ---
import types
for mod_name in ['fairseq', 'fairseq.data', 'fairseq.data.dictionary',
                 'fairseq.models', 'fairseq.models.hubert',
                 'fairseq.modules', 'fairseq.tasks',
                 'fairseq.checkpoint_utils', 'fairseq.utils']:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = types.ModuleType(mod_name)

class Dictionary:
    pass
sys.modules['fairseq.data.dictionary'].Dictionary = Dictionary
# ----------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / 'RVC-WebUI'))

import torch
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm


def load_hubert(device='cpu'):
    """Load HuBERT model for feature extraction"""
    from infer.lib.infer_pack.models_onnx import SynthesizerTrnMsNSFsidM

    # Load hubert via RVC's jit loader
    hubert_path = PROJECT_DIR / 'RVC-WebUI' / 'assets' / 'hubert' / 'hubert_base.pt'
    rmvpe_path = PROJECT_DIR / 'RVC-WebUI' / 'assets' / 'rmvpe' / 'rmvpe.pt'

    print(f"Loading models...")

    # Load hubert with fairseq bypass
    cpt = torch.load(str(hubert_path), map_location=device, weights_only=False)
    hubert_model = cpt['model']

    # Load RVC model
    model_path = PROJECT_DIR / 'model' / 'G_26800.pth'
    rvc_state = torch.load(str(model_path), map_location=device, weights_only=True)

    return hubert_model, rvc_state, rmvpe_path


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # Find target songs
    target_dir = PROJECT_DIR / 'target_songs'
    song_dirs = sorted([d for d in target_dir.iterdir() if d.is_dir()])

    vocals_files = []
    for d in song_dirs:
        vf = d / 'vocals.wav'
        if vf.exists():
            vocals_files.append(vf)

    print(f"Target songs: {len(vocals_files)}")

    if not vocals_files:
        print("No vocals.wav files found!")
        return

    print("\nRVC inference requires the full RVC WebUI pipeline.")
    print("Let's use the RVC WebUI directly instead.")
    print(f"\nRun: cd {PROJECT_DIR / 'RVC-WebUI'}")
    print(f"Then: python infer-web.py")
    print(f"Open the URL in browser, load model from: {PROJECT_DIR / 'model' / 'G_26800.pth'}")
    print(f"Use the GUI to convert each vocals.wav")


if __name__ == '__main__':
    main()
