"""MiniMax Music 3 模型文件扫描器。

扫描 models/music/minimax_music3/ 目录，识别可用的模型变体。

优先调用平台 API（``GET /engines/{id}/variants``）获取 variant 可用性，
平台不可达时 fallback 到本地文件扫描。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from .schemas import MusicCapability

logger = logging.getLogger(__name__)


# ===== 已知模型变体定义（fallback + 引擎特有字段源）=====
# variant.name 必须为 author/model 格式（命名空间规范），
# 与 manifest.yaml models.variants 保持一致（契约约束）

_KNOWN_VARIANTS: list[dict] = [
    {
        "name": "MiniMax/MiniMax-Music3",
        "alias": "MiniMax-Music3",
        "precision": "fp16",
        "vram_required": 24576,
        "sample_rate": 44100,
        "max_duration_seconds": 300,
        "schemes": ["full", "balanced", "lowvram"],
        "subdir": "base",
    },
]


class ModelScanner:
    """模型目录扫描器。

    扫描 model_dir 下的子目录，识别已下载的 MiniMax Music 3 模型变体。
    优先调用平台 API，fallback 到本地扫描。
    """

    def __init__(self, model_dir: Path, engine=None):
        """初始化扫描器。

        Args:
            model_dir: 模型根目录（如 models/music/minimax_music3）
            engine: 可选的 BaseEngine 实例（传入时优先调用平台 API 检测 variant；
                为 None 时走 fallback 本地扫描逻辑）
        """
        self.model_dir = model_dir
        self.engine = engine

    async def scan_variants_async(self) -> list[MusicCapability]:
        """异步扫描：优先调用平台 API，平台返回 None 时 fallback 本地扫描。"""
        if self.engine is not None:
            platform_variants = await self.engine.get_variants()
            if platform_variants is not None:
                return self._merge_with_known(platform_variants)

        return self._scan_locally()

    def scan_variants(self) -> list[MusicCapability]:
        """同步扫描接口（fallback 本地扫描，用于 __init__ 阶段）。"""
        return self._scan_locally()

    def _merge_with_known(self, platform_variants: list[dict]) -> list[MusicCapability]:
        """合并平台 variant 数据 + _KNOWN_VARIANTS 引擎特有字段。"""
        known_lookup: dict[str, dict] = {v["name"]: v for v in _KNOWN_VARIANTS}

        result: list[MusicCapability] = []
        for pv in platform_variants:
            v_name = pv.get("name", "")
            kv = known_lookup.get(v_name, {})
            result.append(MusicCapability(
                name=v_name,
                alias=pv.get("alias", kv.get("alias", "")),
                precision=pv.get("precision", kv.get("precision", "fp16")),
                vram_required=kv.get("vram_required", 0),
                sample_rate=kv.get("sample_rate", 44100),
                max_duration_seconds=kv.get("max_duration_seconds", 300),
                modes=kv.get("modes", ["text_to_song", "instrumental"]),
                schemes=kv.get("schemes", ["full", "balanced", "lowvram"]),
            ))
            if pv.get("available"):
                logger.info("发现模型变体: %s (%s)", v_name, pv.get("alias", ""))

        if not any(pv.get("available") for pv in platform_variants):
            logger.warning(
                "未在 %s 中找到任何 MiniMax Music 3 模型，"
                "请下载模型到对应目录（如 models/music/minimax_music3/base/）",
                self.model_dir,
            )

        return result

    def _scan_locally(self) -> list[MusicCapability]:
        """fallback 本地扫描。"""
        capabilities: list[MusicCapability] = []

        if not self.model_dir.exists():
            logger.warning("模型目录不存在: %s", self.model_dir)
            return capabilities

        for variant_def in _KNOWN_VARIANTS:
            variant_dir = self.model_dir / variant_def["subdir"]

            if not variant_dir.exists():
                logger.debug("变体 %s 目录不存在: %s", variant_def["name"], variant_dir)
                continue

            if not self._check_model_files(variant_dir):
                logger.debug("变体 %s 目录内无完整模型文件: %s", variant_def["name"], variant_dir)
                continue

            cap = MusicCapability(
                name=variant_def["name"],
                alias=variant_def["alias"],
                precision=variant_def["precision"],
                vram_required=variant_def["vram_required"],
                sample_rate=variant_def["sample_rate"],
                max_duration_seconds=variant_def["max_duration_seconds"],
                schemes=variant_def["schemes"],
            )
            capabilities.append(cap)
            logger.info("发现模型变体: %s (%s)", cap.name, cap.alias)

        if not capabilities:
            logger.warning(
                "未在 %s 中找到任何 MiniMax Music 3 模型，"
                "请下载模型到对应目录（如 models/music/minimax_music3/base/）",
                self.model_dir,
            )

        return capabilities

    def _check_model_files(self, variant_dir: Path) -> bool:
        """检查 diffusers ModularPipeline 目录是否就绪。

        标志文件：
            - modular_model_index.json（ModularPipeline 组件索引，优先检查）
            - config.json + 主要组件目录（language_model / transformer / vocoder）
        """
        if not (variant_dir / "modular_model_index.json").exists():
            return False
        if not (variant_dir / "config.json").exists():
            return False
        for comp in ("language_model", "transformer", "vocoder"):
            if not (variant_dir / comp).is_dir():
                return False
        return True

    def resolve_variant_path(self, variant_name: str) -> Optional[Path]:
        """根据变体名解析模型路径（不存在返回 None）。"""
        for variant_def in _KNOWN_VARIANTS:
            if variant_def["name"] == variant_name:
                path = self.model_dir / variant_def["subdir"]
                return path if path.exists() else None
        return None
