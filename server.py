"""MiniMax Music 3 引擎 HTTP 服务（FastAPI + 原生 WebUI 单端口）。

8 个标准端点 / CORS / 日志端点 / 静态挂载 / 根路径跳转由 SDK 骨架
（``build_engine_app``）提供。

启动：
    uv run --no-sync --project envs/music-minimax3 \\
        python -m engines.minimax_music3_7b3e9d21.server --port 7011

端点：
    GET  /health         健康检查
    GET  /capabilities   能力声明（可用模型变体 + input_schema）
    POST /load           加载模型权重
    POST /unload         卸载模型（释放显存）
    POST /infer          音乐推理（SSE 流式进度）
    GET  /status         状态查询
    POST /lora/load      v1 返回 501
    POST /lora/unload    v1 返回 501
    GET  /output/*       静态音频文件（推理产物）
    GET  /               307 重定向到 /ui/
    GET  /ui/*           原生 WebUI 静态文件（webui/）
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

from aireliable_engine import build_engine_app, run_engine_server

from .caption_rewriter import rewrite_caption
from .config import EngineConfig, parse_args
from .engine import MiniMaxMusic3Engine

logger = logging.getLogger(__name__)

_WEBUI_DIR = Path(__file__).parent / "webui"


class RewriteRequest(BaseModel):
    """曲风描述扩写请求（WebUI 结构化表单 / 一句话描述）。"""

    text: str = ""
    genre: str = ""
    bpm: int | None = None
    key: str = ""
    mood: str = ""
    vocal: str = ""
    instruments: str = ""
    scene: str = ""
    instrumental: bool = False


# ===== 全局引擎实例 =====
# 由 SDK 骨架的 startup_hook 绑定
_engine: Optional[MiniMaxMusic3Engine] = None
_config: Optional[EngineConfig] = None


def get_engine() -> MiniMaxMusic3Engine:
    """获取引擎实例。"""
    if _engine is None:
        raise RuntimeError("引擎未初始化（FastAPI lifespan 未执行？）")
    return _engine


def get_config() -> EngineConfig:
    """获取配置。"""
    if _config is None:
        raise RuntimeError("配置未初始化")
    return _config


# ===== Lifespan 钩子（由 SDK 骨架调用）=====

async def _on_startup(engine: MiniMaxMusic3Engine) -> None:
    """启动钩子：绑定全局实例 + 异步刷新 variant 扫描。"""
    global _engine

    _engine = engine
    await engine._refresh_scan_async()
    logger.info(
        "引擎实例化完成: state=%s, variants=%d",
        engine.state_machine.state.value,
        len(engine._available_variants),
    )


async def _on_shutdown(engine: MiniMaxMusic3Engine) -> None:
    """关闭钩子：卸载模型并清空全局引用。"""
    global _engine, _config

    logger.info("===== MiniMax Music 3 引擎关闭 =====")
    try:
        if engine.wrapper is not None and getattr(engine.wrapper, "is_loaded", False):
            try:
                await engine._unload_impl()
            except Exception as e:
                logger.warning("关闭时卸载模型失败: %s", e)
    finally:
        _engine = None
        _config = None


# ===== 创建 FastAPI 应用 =====

def create_app(config: EngineConfig | None = None) -> FastAPI:
    """创建 FastAPI 应用。

    Args:
        config: 引擎配置（None 则从命令行解析）

    Returns:
        FastAPI: 配置好的应用实例
    """
    global _config

    if config is None:
        config = parse_args()
    _config = config

    app = build_engine_app(
        MiniMaxMusic3Engine,
        config=config,
        title="MiniMax Music 3 Engine",
        description=(
            "AIReliable 平台的 MiniMax Music 3 音乐生成引擎"
            "（歌词 + 曲风描述 → 完整歌曲 / 纯音乐）"
        ),
        version="1.0.0",
        static_dirs={"/ui": _WEBUI_DIR, "/output": config.output_root},
        startup_hook=_on_startup,
        shutdown_hook=_on_shutdown,
    )

    @app.post("/music/rewrite")
    async def music_rewrite(req: RewriteRequest):
        """曲风描述扩写（本地词库 → Structured Caption 三段式）。"""
        caption = rewrite_caption(
            req.text,
            genre=req.genre,
            bpm=req.bpm,
            key=req.key,
            mood=req.mood,
            vocal=req.vocal,
            instruments=req.instruments,
            scene=req.scene,
            instrumental=req.instrumental,
        )
        return {"caption": caption}

    return app


# ===== 入口 =====

def main() -> None:
    """命令行启动入口。"""
    config = parse_args()
    app = create_app(config)
    run_engine_server(app, config=config)


if __name__ == "__main__":
    main()
