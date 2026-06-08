"""
用新模型 G_26800.pth 推理「淘汰」60秒片段
单曲快速测试
"""
import sys, os, types
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

def main():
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

    # 移除 scripts/ 目录避免与 RVC-WebUI/infer/ 冲突
    scripts_dir = str(PROJECT_DIR / 'scripts')
    sys.path = [p for p in sys.path if p != scripts_dir and p != str(PROJECT_DIR)]
    sys.path.insert(0, str(PROJECT_DIR / 'RVC-WebUI'))
    os.chdir(str(PROJECT_DIR / 'RVC-WebUI'))

    import torch
    import time

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    print(f'Model: G_26800.pth')
    print()

    from infer.lib.rtrvc import Config, get_vc

    config = Config()
    rvc = get_vc(device, is_half=False)

    input_path = str(PROJECT_DIR / 'target_songs' / '淘汰-陈奕迅' / 'test_60s.wav')
    output_path = str(PROJECT_DIR / 'target_songs' / '淘汰-陈奕迅' / 'test_60s_G26800.wav')
    model_path = str(PROJECT_DIR / 'model' / 'G_26800.pth')

    print(f'Input:  {input_path}')
    print(f'Output: {output_path}')
    print(f'Model:  {model_path}')
    print()
    print('Converting...')

    start = time.time()
    rvc.get_vc(
        model_path,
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
    elapsed = time.time() - start

    print(f'Done! Took {elapsed:.1f}s')
    print(f'Output: {output_path}')

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    main()
