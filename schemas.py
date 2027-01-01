"""MiniMax Music 3 引擎 Pydantic 数据模型。

MusicInputs 既是 /infer 的输入校验模型，也作为 /capabilities 的
``input_schema``（MCP 动态 tool 参数来源）导出。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .config import (
    DEFAULT_DURATION_SECONDS,
    DURATION_MAX_SECONDS,
    DURATION_MIN_SECONDS,
    MAX_LYRICS_CHARS,
    MAX_LYRICS_TOKENS,
    MAX_STYLE_PROMPT_CHARS,
    NUM_OUTPUTS_MAX,
    NUM_OUTPUTS_MIN,
)


# ===== 生成模式 =====

# text_to_song: 歌词 + 曲风 → 完整歌曲
# instrumental: 纯音乐（歌词留空，由曲风描述驱动）
MUSIC_MODES = ("text_to_song", "instrumental")

# 支持的曲风段落标签（WebUI 快捷插入与说明使用）
SECTION_TAGS = (
    "[Intro]", "[Verse]", "[Pre-Chorus]", "[Chorus]", "[Post-Chorus]",
    "[Bridge]", "[Instrumental]", "[Solo]", "[Outro]",
)

# 支持的输出格式
RESPONSE_FORMATS = ("wav", "flac", "mp3", "ogg")


class MusicInputs(BaseModel):
    """音乐推理输入参数（放入 InferRequest.inputs）。

    字段名与网关 /v1/audio/music 构造的引擎 inputs 契约一致：
        lyrics / style_prompt / duration_seconds / instrumental /
        seed / num_outputs / enhance_style / response_format
    """

    # ===== 创作输入 =====
    lyrics: str = Field(
        "",
        max_length=MAX_LYRICS_CHARS,
        description=(
            f"歌词（≤{MAX_LYRICS_TOKENS} token；可带 [Intro]/[Verse]/[Pre-Chorus]/[Chorus]/"
            "[Bridge]/[Solo]/[Outro] 等段落标签；纯音乐留空）"
        ),
    )
    style_prompt: str = Field(
        "",
        max_length=MAX_STYLE_PROMPT_CHARS,
        description="曲风描述（自然语言或 Structured Caption：Global Metadata / Vocal Details / Arrangement）",
    )

    # ===== 生成参数 =====
    duration_seconds: float = Field(
        DEFAULT_DURATION_SECONDS,
        ge=DURATION_MIN_SECONDS,
        le=DURATION_MAX_SECONDS,
        description="目标时长（秒，15–300；lowvram 档上限 60）",
    )
    instrumental: bool = Field(
        False,
        description="纯音乐（歌词留空时应为 True）",
    )
    seed: int = Field(
        -1,
        ge=-1,
        description="随机种子（-1=随机；同 seed 可复现）",
    )
    num_outputs: int = Field(
        1,
        ge=NUM_OUTPUTS_MIN,
        le=NUM_OUTPUTS_MAX,
        description="候选数量（1–4）",
    )
    enhance_style: bool = Field(
        False,
        description="是否自动扩写曲风描述（本地 caption rewriter 词库，无外部 API）",
    )
    response_format: Literal["wav", "flac", "mp3", "ogg"] = Field(
        "wav",
        description="输出音频格式：wav / flac / mp3 / ogg（mp3/ogg 不支持写入时降级 wav）",
    )
    scheme: Literal["auto", "full", "balanced", "lowvram"] = Field(
        "auto",
        description="显存档位：auto（按显存自动）/ full（≥24GB 常驻）/ balanced（≥20GB 组件级卸载）/ lowvram（≤16GB，逐层流式）",
    )


class MusicCapability(BaseModel):
    """音乐引擎能力声明项（model_scanner 产出）。"""

    name: str = Field(..., description="变体名（如 MiniMax/MiniMax-Music3）")
    alias: str = Field(..., description="显示名（如 MiniMax-Music3）")
    precision: str = Field("bf16", description="精度")
    vram_required: int = Field(0, description="显存需求（MB）")
    sample_rate: int = Field(44100, description="输出采样率（Hz）")
    max_duration_seconds: int = Field(300, description="单首最长时长（秒）")
    modes: list[str] = Field(
        default_factory=lambda: list(MUSIC_MODES),
        description="支持的生成模式",
    )
    schemes: list[str] = Field(
        default_factory=lambda: ["full", "balanced", "lowvram"],
        description="支持的显存档位",
    )


class MusicStatusExtra(BaseModel):
    """音乐引擎状态附加信息。"""

    device: str = Field("cpu", description="当前推理设备")
    sample_rate: int = Field(44100, description="输出采样率")
    loaded_variant: str | None = Field(None, description="已加载的模型变体")
