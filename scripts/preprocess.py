"""
周杰伦声音复刻 - 音频预处理脚本
功能：静音裁剪 / 音量归一化 / 音频切片 / 批量处理
用法：python preprocess.py --input ./raw_vocals/ --output ./dataset/jay_chou_vocals/
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from pydub import AudioSegment
from pydub.silence import split_on_silence
from tqdm import tqdm


def trim_silence(audio_path: str, output_path: str,
                 silence_thresh: int = -50,
                 min_silence_len: int = 500,
                 keep_silence: int = 100):
    """
    裁剪首尾静音
    - silence_thresh: 静音阈值 (dB)，低于此值为静音，-50 较宽松
    - min_silence_len: 判定为静音的最小时长 (ms)
    - keep_silence: 保留的缓冲区 (ms)
    """
    audio = AudioSegment.from_file(audio_path)
    # 去除首尾静音（用 pydub 的 strip_silence 替代方案）
    chunks = split_on_silence(
        audio,
        min_silence_len=min_silence_len,
        silence_thresh=silence_thresh,
        keep_silence=keep_silence,
    )
    if not chunks:
        # 整段都被判定为静音，保留原文件
        audio.export(output_path, format="wav")
        return False

    combined = sum(chunks[1:], chunks[0])  # 拼接所有非静音片段
    combined.export(output_path, format="wav")
    return True


def normalize_volume(audio_path: str, output_path: str,
                     target_dbfs: float = -3.0):
    """
    音量归一化到目标 dBFS
    """
    audio = AudioSegment.from_file(audio_path)
    change = target_dbfs - audio.dBFS
    normalized = audio.apply_gain(change)
    normalized.export(output_path, format="wav")


def split_audio(audio_path: str, output_dir: str,
                segment_length_ms: int = 10000,
                overlap_ms: int = 1000):
    """
    将长音频切分成等长片段
    - segment_length_ms: 每段长度 (ms)，默认 10 秒
    - overlap_ms: 重叠长度 (ms)，默认 1 秒
    """
    audio = AudioSegment.from_file(audio_path)
    basename = Path(audio_path).stem
    segment_paths = []

    if len(audio) <= segment_length_ms:
        # 音频太短，直接保存
        out_path = os.path.join(output_dir, f"{basename}_seg000.wav")
        audio.export(out_path, format="wav")
        return [out_path]

    step = segment_length_ms - overlap_ms
    seg_idx = 0
    for start in range(0, len(audio) - overlap_ms, step):
        end = min(start + segment_length_ms, len(audio))
        segment = audio[start:end]
        out_path = os.path.join(output_dir, f"{basename}_seg{seg_idx:03d}.wav")
        segment.export(out_path, format="wav")
        segment_paths.append(out_path)
        seg_idx += 1
        if end >= len(audio):
            break

    return segment_paths


def check_quality(audio_path: str,
                  min_duration_ms: int = 2000,
                  max_peak_db: float = 0.0):
    """
    质量检查
    返回 (is_ok, reason)
    """
    audio = AudioSegment.from_file(audio_path)

    if len(audio) < min_duration_ms:
        return False, f"太短 ({len(audio)}ms < {min_duration_ms}ms)"

    if audio.max_dBFS > max_peak_db:
        return False, f"削波 (peak={audio.max_dBFS:.1f}dBFS > {max_peak_db}dBFS)"

    if audio.dBFS < -40:
        return False, f"太安静 (avg={audio.dBFS:.1f}dBFS)"

    return True, "OK"


def preprocess_song(input_path: str, output_dir: str,
                    trim: bool = True,
                    normalize: bool = True,
                    split: bool = True,
                    skip_quality: bool = False):
    """
    单首歌曲的完整预处理流程
    """
    basename = Path(input_path).stem
    current_path = input_path

    # Step 1: 去静音
    if trim:
        trimmed_path = os.path.join(output_dir, f"{basename}_trimmed.wav")
        has_content = trim_silence(current_path, trimmed_path)
        if not has_content:
            print(f"  ⚠ {basename}: 整段被判定为静音，跳过")
            return []
        current_path = trimmed_path

    # Step 2: 音量归一化
    if normalize:
        norm_path = os.path.join(output_dir, f"{basename}_norm.wav")
        normalize_volume(current_path, norm_path)
        # 删除中间文件
        if trim and os.path.exists(trimmed_path):
            os.remove(trimmed_path)
        current_path = norm_path

    # Step 3: 切片
    if split:
        segments = split_audio(current_path, output_dir)
        # 删除中间文件
        if normalize and os.path.exists(norm_path):
            os.remove(norm_path)

        # 质检
        valid_segments = []
        for seg_path in segments:
            ok, reason = check_quality(seg_path)
            if ok:
                valid_segments.append(seg_path)
            else:
                print(f"  ✗ 剔除: {Path(seg_path).name} - {reason}")
                os.remove(seg_path)

        return valid_segments

    return [current_path]


def main():
    parser = argparse.ArgumentParser(
        description="周杰伦声音复刻 - 音频预处理工具"
    )
    parser.add_argument("--input", "-i", required=True,
                        help="输入目录（包含原始干声 WAV 文件）")
    parser.add_argument("--output", "-o", required=True,
                        help="输出目录（处理后片段存放位置）")
    parser.add_argument("--segment-length", type=int, default=10,
                        help="片段长度（秒），默认 10")
    parser.add_argument("--overlap", type=int, default=1,
                        help="片段重叠（秒），默认 1")
    parser.add_argument("--no-trim", action="store_true",
                        help="跳过静音裁剪")
    parser.add_argument("--no-normalize", action="store_true",
                        help="跳过音量归一化")
    parser.add_argument("--no-split", action="store_true",
                        help="跳过切片")
    parser.add_argument("--skip-quality", action="store_true",
                        help="跳过质量检查")

    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 收集所有 WAV 文件
    wav_files = list(input_dir.glob("*.wav")) + list(input_dir.glob("*.WAV"))
    if not wav_files:
        print(f"错误：在 {input_dir} 中没有找到 WAV 文件")
        sys.exit(1)

    print(f"找到 {len(wav_files)} 个 WAV 文件\n")

    # 处理每首歌
    total_segments = 0
    for wav_path in tqdm(wav_files, desc="预处理进度"):
        print(f"\n处理: {wav_path.name}")
        segments = preprocess_song(
            str(wav_path),
            str(output_dir),
            trim=not args.no_trim,
            normalize=not args.no_normalize,
            split=not args.no_split,
            skip_quality=args.skip_quality,
        )
        total_segments += len(segments)

    # 统计
    print(f"\n{'='*50}")
    print(f"✅ 预处理完成！")
    print(f"   输入文件: {len(wav_files)} 首")
    print(f"   输出片段: {total_segments} 个")
    print(f"   输出目录: {output_dir}")

    # 计算总时长
    total_duration = 0
    for seg in output_dir.glob("*.wav"):
        audio = AudioSegment.from_file(seg)
        total_duration += len(audio)
    total_minutes = total_duration / 1000 / 60
    print(f"   总时长: {total_minutes:.1f} 分钟")

    # 建议
    if total_minutes < 20:
        print(f"\n⚠ 警告: 总时长仅 {total_minutes:.1f} 分钟，建议至少 30 分钟用于训练")
    elif total_minutes > 60:
        print(f"\n💡 提示: 总时长 {total_minutes:.1f} 分钟，训练效果会很好")


if __name__ == "__main__":
    main()
