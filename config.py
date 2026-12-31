"""MiniMax Music 3 引擎配置。

从环境变量 + 命令行参数加载，提供引擎运行所需的全部配置。

双源真相消除：MODEL_SUBDIR 默认读环境变量 AIRELIABLE_MODEL_LAYOUT_BASE
（由调度层 EngineManager 启动子进程时同步 manifest.models.model_layout.base），
优先级：环境变量 > 硬编码 fallback。
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from aireliable_engine import EngineConfig as BaseEngineConfig


# ===== 常量 =====

ENGINE_ID = "minimax_music3_7b3e9d21"
ENGINE_NAME = "MiniMax Music 3"
CAPABILITY = "music-generation"
ENGINE_TYPE = "music"

# 默认端口（与 config/engines/minimax_music3_7b3e9d21.yaml 一致）
DEFAULT_PORT = 7011

# 模型目录布局（相对 MODELS_ROOT）
_DEFAULT_MODEL_SUBDIR = "music/minimax_music3/"

# 时长限制（秒）：模型原生最长 5 分钟（25fps × 9000 帧上限 ≈ 6 分钟）
DURATION_MIN_SECONDS = 15.0
DURATION_MAX_SECONDS = 300.0
DEFAULT_DURATION_SECONDS = 60.0

# 候选数量限制
NUM_OUTPUTS_MIN = 1
NUM_OUTPUTS_MAX = 4

# 歌词长度上限（官方 prompt ≤ 5000 token）
MAX_LYRICS_TOKENS = 5000
# 字符级粗校验（避免模型未加载时无法精确计 token）
MAX_LYRICS_CHARS = 20000
MAX_STYLE_PROMPT_CHARS = 8000

# 显存档位（与 manifest.models.schemes 对应）
SCHEMES = ("auto", "full", "balanced", "lowvram")


def _resolve_model_subdir() -> str:
    """解析模型子目录（优先读环境变量）。"""
    env_val = os.environ.get("AIRELIABLE_MODEL_LAYOUT_BASE")
    if env_val:
        return env_val.rstrip("/") + "/"
    return _DEFAULT_MODEL_SUBDIR


# 运行时常量
MODEL_SUBDIR = _resolve_model_subdir()


@dataclass
class EngineConfig(BaseEngineConfig):
    """MiniMax Music 3 引擎运行配置。

    通过环境变量 + 命令行参数构造。
    """

    # ===== 基础（身份 / 端口默认值由本引擎覆盖，其余公共字段见基类）=====
    engine_id: str = ENGINE_ID
    engine_name: str = ENGINE_NAME
    capability: str = CAPABILITY
    engine_type: str = ENGINE_TYPE
    port: int = DEFAULT_PORT
    scheme: str = "auto"

    # ===== 推导路径 =====
    model_dir: Path = field(init=False)
    log_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        """推导子路径。"""
        # 模型相关
        self.model_dir = self.models_root / MODEL_SUBDIR

        # 日志目录（统一到 logs/engines/）
        self.log_dir = self.project_root / "logs" / "engines"

        # 确保运行时目录存在
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        """转 dict（用于日志/调试）。"""
        return {
            "engine_id": self.engine_id,
            "engine_name": self.engine_name,
            "capability": self.capability,
            "engine_type": self.engine_type,
            "port": self.port,
            "host": self.host,
            "models_root": str(self.models_root),
            "model_dir": str(self.model_dir),
            "output_root": str(self.output_root),
            "log_dir": str(self.log_dir),
            "device": self.device,
            "log_level": self.log_level,
        }


def parse_args() -> EngineConfig:
    """解析命令行参数 + 环境变量，构造 EngineConfig。

    优先级：命令行 > 环境变量 > 默认值
    """
    parser = argparse.ArgumentParser(description="MiniMax Music 3 音乐生成引擎")

    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"HTTP 端口（默认 {DEFAULT_PORT}）")
    parser.add_argument("--host", type=str, default="127.0.0.1",
                        help="绑定地址（默认 127.0.0.1）")
    parser.add_argument("--device", type=str, default="auto",
                        help="推理设备：auto / cpu / cuda:0（默认 auto）")
    parser.add_argument("--log-level", type=str, default="INFO",
                        help="日志级别（默认 INFO）")
    parser.add_argument("--models-root", type=str, default=None,
                        help="模型根目录（默认 models/）")
    parser.add_argument("--scheme", type=str, default="auto",
                        choices=list(SCHEMES),
                        help="显存档位：auto/full/balanced/lowvram（默认 auto）")

    args = parser.parse_args()

    # 环境变量 fallback
    models_root = Path(args.models_root or os.environ.get("AIRELIABLE_MODELS_ROOT", "models"))
    scheme = args.scheme or os.environ.get("AIRELIABLE_MUSIC3_SCHEME", "auto")

    return EngineConfig(
        port=args.port,
        host=args.host,
        device=args.device,
        log_level=args.log_level,
        models_root=models_root,
        scheme=scheme,
    )
