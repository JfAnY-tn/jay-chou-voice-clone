"""
批量人声提取脚本
使用 demucs htdemucs 模型分离人声和伴奏
输出：每首歌的 vocals.wav 和 accompaniment.wav
"""

import os
import sys
import argparse
import time
from pathlib import Path

import soundfile as sf
import numpy as np
import torch
import librosa


def extract_vocals(input_path: str, output_dir: str, model_name: str = "htdemucs"):
    """
    用 demucs 提取人声，用 soundfile 加载和保存（绕过 torchcodec/FFmpeg 问题）
    """
    from demucs import pretrained
    from demucs.apply import apply_model

    print(f"\n{'='*60}")
    print(f"处理: {Path(input_path).name}")
    print(f"{'='*60}")

    # 加载模型
    print("加载模型...")
    model = pretrained.get_model(name=model_name)
    model.cpu()
    model.eval()

    # 加载音频（用 soundfile 代替 torchaudio，避免 torchcodec 依赖）
    print("加载音频...")
    wav_np, sr = sf.read(input_path)
    # soundfile 返回 (samples, channels)，转为 (channels, samples)
    if wav_np.ndim == 1:
        wav_np = wav_np[np.newaxis, :]
    else:
        wav_np = wav_np.T
    wav = torch.from_numpy(wav_np).float()

    # 重采样
    if sr != model.samplerate:
        wav_np = wav.numpy()
        wav_np = librosa.resample(wav_np, orig_sr=sr, target_sr=model.samplerate, axis=-1)
        wav = torch.from_numpy(wav_np).float()
        sr = model.samplerate

    # htdemucs 需要立体声输入，单声道复制为双声道
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]  # 取前两个声道

    # 分离
    print("分离中...")
    with torch.no_grad():
        sources = apply_model(model, wav[None], device='cpu', shifts=1, split=True, overlap=0.25)

    sources = sources[0]  # batch=1

    # sources 顺序: [drums, bass, other, vocals]
    # model.sources = ['drums', 'bass', 'other', 'vocals']

    vocals_idx = model.sources.index('vocals')
    vocals = sources[vocals_idx].cpu().numpy().T

    # 伴奏 = 其他轨道的和
    acc = None
    for i, name in enumerate(model.sources):
        if name != 'vocals':
            if acc is None:
                acc = sources[i].cpu().numpy().T
            else:
                acc += sources[i].cpu().numpy().T

    # 保存
    song_name = Path(input_path).stem
    vocals_path = os.path.join(output_dir, "vocals.wav")
    acc_path = os.path.join(output_dir, "accompaniment.wav")

    print(f"保存人声: {vocals_path}")
    sf.write(vocals_path, vocals, sr)

    print(f"保存伴奏: {acc_path}")
    sf.write(acc_path, acc, sr)

    print(f"[OK] 完成: {song_name}")
    return vocals_path, acc_path


def main():
    parser = argparse.ArgumentParser(description="批量人声提取")
    parser.add_argument("--input", "-i", required=True, help="输入目录（包含歌曲文件）")
    parser.add_argument("--output", "-o", required=True, help="输出根目录")
    parser.add_argument("--model", "-m", default="htdemucs", help="demucs 模型名（默认 htdemucs）")
    parser.add_argument("--single", "-s", help="处理单首歌曲（文件路径）")

    args = parser.parse_args()

    if args.single:
        # 单首模式
        song_path = Path(args.single)
        song_dir = Path(args.output) / song_path.stem
        song_dir.mkdir(parents=True, exist_ok=True)
        extract_vocals(str(song_path), str(song_dir), args.model)
        return

    # 批量模式
    input_dir = Path(args.input)
    output_dir = Path(args.output)

    # 收集音频文件
    audio_exts = {'.flac', '.wav', '.mp3', '.m4a', '.ogg'}
    audio_files = [f for f in input_dir.rglob("*") if f.suffix.lower() in audio_exts]

    if not audio_files:
        print(f"错误：{input_dir} 中没有找到音频文件")
        sys.exit(1)

    print(f"找到 {len(audio_files)} 首歌\n")

    total_start = time.time()
    success = 0
    failed = []

    for i, audio_file in enumerate(audio_files, 1):
        print(f"\n[{i}/{len(audio_files)}]")

        # 判断是训练歌还是目标歌
        if "jay_chou_songs" in str(audio_file):
            song_dir = output_dir / "jay_chou_songs" / audio_file.stem
        else:
            song_dir = output_dir / "target_songs" / audio_file.stem

        song_dir.mkdir(parents=True, exist_ok=True)

        # 跳过已处理的
        if (song_dir / "vocals.wav").exists():
            print(f"  [SKIP] 跳过（已处理）: {audio_file.name}")
            success += 1
            continue

        try:
            extract_vocals(str(audio_file), str(song_dir), args.model)
            success += 1
        except Exception as e:
            print(f"  [FAIL] 失败: {e}")
            failed.append(audio_file.name)

    elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"批量提取完成！")
    print(f"  成功: {success}/{len(audio_files)}")
    print(f"  耗时: {elapsed/60:.1f} 分钟")
    if failed:
        print(f"  失败: {', '.join(failed)}")


if __name__ == "__main__":
    main()
