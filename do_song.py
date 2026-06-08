"""通用: 处理一首歌 (人声分离→推理→混音)"""
import sys, os, time, argparse, numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--song', required=True, help='歌曲目录名')
    parser.add_argument('--offset', type=int, default=50, help='截取起始秒')
    parser.add_argument('--duration', type=int, default=60, help='截取秒数')
    parser.add_argument('--f0_key', type=int, required=True, help='升key数(男→男+1, 女→男-3)')
    parser.add_argument('--full', action='store_true', help='处理完整歌曲')
    args = parser.parse_args()

    PROJECT = os.path.dirname(os.path.abspath(__file__))
    song_dir = os.path.join(PROJECT, 'target_songs', args.song)
    vocals_path = os.path.join(song_dir, 'vocals.wav')
    acc_path = os.path.join(song_dir, 'accompaniment.wav')

    if not os.path.exists(vocals_path):
        print(f'错误: 找不到 {vocals_path}')
        sys.exit(1)

    import soundfile as sf

    # 读取人声
    vox, sr_vox = sf.read(vocals_path)
    if vox.ndim > 1:
        vox = vox[:, 0]  # 左声道
    print(f'Vocals: {vox.shape}, {sr_vox}Hz, {len(vox)/sr_vox:.1f}s')

    if args.full:
        clip = vox
        suffix = 'full'
        offset_sec = 0
    else:
        offset_sec = args.offset
        start = int(offset_sec * sr_vox)
        end = start + int(args.duration * sr_vox)
        clip = vox[start:end]
        suffix = f'test_{args.duration}s'
    print(f'Clip: {len(clip)/sr_vox:.1f}s (offset {offset_sec}s)')

    # 保存临时 16kHz mono 供 RVC 使用
    tmp_in = os.path.join(song_dir, f'_tmp_{suffix}.wav')
    from scipy.signal import resample
    clip_16k = resample(clip, int(len(clip) * 16000 / sr_vox))
    sf.write(tmp_in, clip_16k.astype(np.float32), 16000)

    # === RVC 推理 ===
    os.chdir(os.path.join(PROJECT, 'RVC-WebUI'))
    os.environ['weight_root'] = 'assets/weights'
    os.environ['index_root'] = 'assets/weights'
    # 移除 scripts/ 避免与 RVC-WebUI/infer/ 冲突
    sys.path = [p for p in sys.path if 'scripts' not in p and p != PROJECT]
    sys.path.insert(0, '.')

    from configs.config import Config
    from infer.modules.vc.modules import VC

    c = Config(); c.device = 'cpu'; c.is_half = False
    vc = VC(c); vc.get_vc('G_26800')

    t0 = time.time()
    msg, (sr_out, wav_out) = vc.vc_single(
        0, '../' + tmp_in,
        f0_up_key=args.f0_key, f0_file=None, f0_method='pm',
        file_index='', file_index2='', index_rate=0,
        filter_radius=3, resample_sr=0, rms_mix_rate=0.25, protect=0.33)
    print(f'RVC: {time.time()-t0:.0f}s, {msg}')

    out_prefix = os.path.join(song_dir, f'{suffix}_G26800_key{args.f0_key:+d}')
    sf.write(out_prefix + '_vocals.wav', wav_out, sr_out)

    # === 混音 ===
    # 伴奏对应段落
    acc, sr_acc = sf.read(acc_path)
    if acc.ndim > 1:
        acc = acc[:, :2] if acc.shape[1] >= 2 else np.column_stack([acc[:, 0], acc[:, 0]])
    else:
        acc = np.column_stack([acc, acc])

    acc_start = int(offset_sec * sr_acc)
    acc_end = acc_start + int(len(clip) * sr_acc / sr_vox)
    acc_seg = acc[acc_start:acc_end, :]
    print(f'Acc segment: {acc_seg.shape}')

    # Resample vocals to match acc
    v_resampled = resample(wav_out, acc_seg.shape[0])
    v_stereo = np.column_stack([v_resampled, v_resampled])

    # Pitch shift 伴奏
    import librosa
    print('Pitch shifting accompaniment...')
    left = librosa.effects.pitch_shift(acc_seg[:, 0], sr=sr_acc, n_steps=args.f0_key)
    right = librosa.effects.pitch_shift(acc_seg[:, 1], sr=sr_acc, n_steps=args.f0_key)
    acc_up = np.column_stack([left, right])

    # Mix
    mix = acc_up * 0.7 + v_stereo * 0.6
    mx = np.abs(mix).max()
    if mx > 0.99:
        mix = mix / mx * 0.95
        print(f'Normalized (peak={mx:.2f})')

    mix_path = out_prefix + '_mix.wav'
    sf.write(mix_path, mix, sr_acc)
    print(f'Saved: {mix_path}')

    # Cleanup
    os.remove(tmp_in)

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    main()
