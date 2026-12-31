"""SSE 进度上报工具（MiniMax Music 3 专用）。

把音乐生成过程转换为 AIReliable 进度帧。

进度阶段：
    start             0.00          开始音乐推理
    model_ready       0.05          模型已加载确认
    preparing         0.10          歌词 / 曲风描述预处理
    generating        0.15 - 0.92   生成音频中（按 25fps 帧数估算进度）
    saving            0.92          保存音频文件
    completed         1.00          完成

通用帧构造 / 任务上报 / 心跳 / 完成帧由 SDK ``BaseProgressReporter`` 提供。
"""

from __future__ import annotations

from typing import Any

from aireliable_engine.progress import BaseProgressReporter


# ===== 进度阶段定义 =====

class ProgressStage:
    """音乐推理进度阶段。"""

    START = "music.start"                    # 0.00
    MODEL_READY = "music.model_ready"        # 0.05
    PREPARING = "music.preparing"            # 0.10
    GENERATING = "music.generating"          # 0.15 - 0.92
    SAVING = "music.saving"                  # 0.92
    COMPLETED = "music.completed"            # 1.00
    ERROR = "music.error"


# 进度区间
STAGE_RANGES: dict[str, tuple[float, float]] = {
    ProgressStage.START: (0.00, 0.05),
    ProgressStage.MODEL_READY: (0.05, 0.10),
    ProgressStage.PREPARING: (0.10, 0.15),
    ProgressStage.GENERATING: (0.15, 0.92),
    ProgressStage.SAVING: (0.92, 1.00),
}


class ProgressReporter(BaseProgressReporter):
    """音乐进度上报器（阶段语义 + SDK 通用帧）。"""

    error_type = "music_error"

    # ===== 阶段便捷方法 =====

    def emit_start(
        self,
        lyrics: str,
        style_prompt: str,
        duration_seconds: float,
        instrumental: bool,
    ) -> None:
        """开始推理。"""
        self.emit(
            0.0,
            ProgressStage.START,
            message="开始音乐推理",
            lyrics_preview=lyrics[:100],
            style_preview=style_prompt[:100],
            duration_seconds=duration_seconds,
            instrumental=instrumental,
        )
        self._fire_running(ProgressStage.START)

    def emit_model_ready(self, variant: str, device: str) -> None:
        """模型已就绪。"""
        self.emit(
            0.05,
            ProgressStage.MODEL_READY,
            message="模型已加载",
            variant=variant,
            device=device,
        )

    def emit_preparing(self, lyrics_length: int, style_length: int, enhance_style: bool) -> None:
        """歌词 / 曲风预处理中。"""
        self.emit(
            0.10,
            ProgressStage.PREPARING,
            message="歌词与曲风描述预处理",
            lyrics_length=lyrics_length,
            style_length=style_length,
            enhance_style=enhance_style,
        )

    def emit_generating(self, progress: float = 0.15, **extra: Any) -> None:
        """生成中。"""
        self.emit(progress, ProgressStage.GENERATING, message="生成音乐中...", **extra)

    def emit_saving(self) -> None:
        """保存中。"""
        self.emit(0.92, ProgressStage.SAVING, message="保存音频文件")

    async def emit_completed(
        self,
        audio_url: str,
        duration: float,
        sample_rate: int,
        mode: str,
        audio_path: str = "",
        audio_urls: list[str] | None = None,
        output_format: str = "wav",
        seeds: list[int] | None = None,
        scheme: str = "",
    ) -> None:
        """完成。

        Args:
            audio_url: 首条音频 URL 路径（如 /output/audio/xxx.wav）
            audio_urls: 全部候选音频 URL 列表（多候选时网关 /v1/audio/music 消费）
            audio_path: 首条音频本地绝对路径
            duration: 音频时长（秒）
            sample_rate: 采样率（Hz）
            mode: 生成模式（text_to_song / instrumental）
            output_format: 音频格式
            seeds: 各候选实际使用的 seed 列表
            scheme: 本次生成使用的显存档位
        """
        urls = list(audio_urls) if audio_urls else ([audio_url] if audio_url else [])
        result: dict[str, Any] = {
            "audio_url": audio_url,
            "audio_urls": urls,
            "audio_path": audio_path,
            "duration": duration,
            "sample_rate": sample_rate,
            "mode": mode,
            "format": output_format,
        }
        if seeds:
            result["seeds"] = list(seeds)
        if scheme:
            result["scheme"] = scheme
        await super().emit_completed(
            result,
            {
                "total_seconds": self.elapsed,
                "audio_duration": duration,
                "sample_rate": sample_rate,
            },
        )

    def emit_completed_threadsafe(
        self,
        audio_url: str,
        duration: float,
        sample_rate: int,
        mode: str,
        audio_path: str = "",
        audio_urls: list[str] | None = None,
        output_format: str = "wav",
        seeds: list[int] | None = None,
        scheme: str = "",
    ) -> None:
        """完成（线程安全版本）。"""
        urls = list(audio_urls) if audio_urls else ([audio_url] if audio_url else [])
        result: dict[str, Any] = {
            "audio_url": audio_url,
            "audio_urls": urls,
            "audio_path": audio_path,
            "duration": duration,
            "sample_rate": sample_rate,
            "mode": mode,
            "format": output_format,
        }
        if seeds:
            result["seeds"] = list(seeds)
        if scheme:
            result["scheme"] = scheme
        super().emit_completed_threadsafe(
            result,
            {
                "total_seconds": self.elapsed,
                "audio_duration": duration,
                "sample_rate": sample_rate,
            },
        )
