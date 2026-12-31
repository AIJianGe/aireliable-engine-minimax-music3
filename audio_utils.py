"""音频处理工具（MiniMax Music 3 引擎）。

提供音频保存、时长计算与归一化。格式优先级：wav/flac 走 soundfile 原生；
mp3/ogg 在当前 libsndfile 不支持写入时降级为 wav（调用方以实际落盘后缀为准）。
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def normalize_samples(samples: np.ndarray) -> np.ndarray:
    """把音频数组归一化为 float32，并裁剪/缩放到 [-1, 1]。"""
    arr = np.asarray(samples)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    if arr.size == 0:
        return arr
    max_val = float(np.max(np.abs(arr)))
    if max_val > 1.0:
        arr = arr / max_val
    return arr


def save_audio(
    samples: np.ndarray,
    sample_rate: int,
    output_path: Path,
    format: str = "wav",
) -> Path:
    """保存音频到文件。

    Args:
        samples: 音频采样数据，形状 (samples,) 或 (samples, channels)
        sample_rate: 采样率（Hz）
        output_path: 输出路径
        format: 期望格式 wav / flac / mp3 / ogg

    Returns:
        实际保存路径（mp3/ogg 不支持写入时降级为 .wav 并返回新路径）
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples = normalize_samples(samples)
    fmt = (format or "wav").lower().strip()

    try:
        import soundfile as sf
    except ImportError as e:  # pragma: no cover - 依赖缺失时给出明确提示
        raise RuntimeError("soundfile 未安装，无法保存音频") from e

    # 非 wav 格式先尝试；libsndfile 不支持时降级 wav
    if fmt in ("mp3", "ogg"):
        try:
            sf.write(str(output_path), samples, sample_rate, format=fmt.upper())
            logger.info("音频已保存: %s (format=%s, sr=%d)", output_path, fmt, sample_rate)
            return output_path
        except Exception as e:
            logger.warning(
                "soundfile 不支持 %s 写入（%s），降级为 wav: %s",
                fmt, e, output_path,
            )
            output_path = output_path.with_suffix(".wav")
            fmt = "wav"

    if fmt == "flac":
        try:
            sf.write(str(output_path), samples, sample_rate, format="FLAC", subtype="PCM_16")
            logger.info("音频已保存: %s (format=flac, sr=%d)", output_path, sample_rate)
            return output_path
        except Exception as e:
            logger.warning("flac 写入失败（%s），降级为 wav: %s", e, output_path)
            output_path = output_path.with_suffix(".wav")
            fmt = "wav"

    # wav（默认 / 降级路径）
    if output_path.suffix.lower() != ".wav":
        output_path = output_path.with_suffix(".wav")
    sf.write(str(output_path), samples, sample_rate, subtype="PCM_16")
    logger.info("音频已保存: %s (format=wav, sr=%d)", output_path, sample_rate)
    return output_path


def get_audio_duration(samples: np.ndarray, sample_rate: int) -> float:
    """计算音频时长（秒）。"""
    if sample_rate <= 0:
        return 0.0
    if samples.ndim == 1:
        return float(len(samples)) / sample_rate
    return float(samples.shape[0]) / sample_rate


def to_soundfile_array(audio: np.ndarray) -> np.ndarray:
    """把 diffusers 返回的 (channels, samples) / (samples,) 统一为 (samples, channels)。"""
    arr = np.asarray(audio)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim == 2 and arr.shape[0] <= 4 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    return normalize_samples(arr)
