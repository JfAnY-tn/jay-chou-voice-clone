"""直接测新模型推理，打印每一步"""
import sys, os, time
os.environ['weight_root'] = 'assets/weights'
os.environ['index_root'] = 'assets/weights'
sys.path.insert(0, '.')

print('1. Loading audio...')
from infer.lib.audio import load_audio
audio = load_audio('../target_songs/淘汰-陈奕迅/test_60s.wav', 16000)
print(f'   Audio: {audio.shape}, {len(audio)/16000:.1f}s')

print('2. Config...')
from configs.config import Config
c = Config(); c.device = 'cpu'; c.is_half = False

print('3. Loading model G_26800...')
from infer.modules.vc.modules import VC
vc = VC(c)
vc.get_vc('G_26800')

print('4. Running vc_single...')
t0 = time.time()
msg, (sr, wav) = vc.vc_single(
    0,
    '../target_songs/淘汰-陈奕迅/test_60s.wav',
    f0_up_key=3,
    f0_file=None,
    f0_method='pm',
    file_index='',
    file_big_npy=None,
    index_rate=0,
    filter_radius=3,
    resample_sr=0,
    rms_mix_rate=0.25,
    protect=0.33,
)
elapsed = time.time() - t0
print(f'   Done! {elapsed:.1f}s, msg={msg}')

print('5. Writing output...')
import soundfile as sf
sf.write('../target_songs/淘汰-陈奕迅/test_60s_G26800.wav', wav, sr)
print('   Saved!')
