"""MiniMax Music 3 音乐生成引擎推理核心。

继承 ``CustomEngine``（全自定义模式 / integrated 范式），实现 7 个
``_xxx_impl`` 方法，封装 ``MiniMaxMusic3Wrapper`` 的加载/推理/卸载流程。

端点契约：
    - /capabilities    返回扫描到的模型变体 + input_schema
    - /load            加载 diffusers ModularPipeline（按显存自动选 full/balanced/lowvram 档）
    - /unload          释放显存
    - /infer           解析 MusicInputs → 生成歌曲 → 保存音频 → SSE 推送（含任务上报）
    - /status          返回引擎状态（已加载变体 / 档位 / 设备 / 采样率）
    - /lora/load       v1 不支持，返回 501
    - /lora/unload     v1 不支持，返回 501
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from pydantic import ConfigDict, Field

from aireliable_engine import (
    CapabilitiesResponse,
    CustomEngine,
    InferRequest,
    LoadResponse,
    LoraLoadResponse,
    LoraUnloadResponse,
    SSEStream,
    StatusResponse,
    UnloadResponse,
    VariantInfo,
)

from .audio_utils import get_audio_duration, save_audio
from .caption_rewriter import rewrite_caption
from .config import EngineConfig, MAX_LYRICS_TOKENS
from .model_scanner import ModelScanner
from .music3_wrapper import MiniMaxMusic3Wrapper, SCHEME_MAX_DURATION_SECONDS
from .progress_reporter import ProgressReporter
from .schemas import MusicInputs

logger = logging.getLogger(__name__)


# ===== 生成耗时预估（用于 SSE 进度估算；RTF = 生成耗时 / 音频时长）=====
# 依据 T104 实测（RTX 8000 强制档位，见 ANALYSIS-TASKS/104-.../scheme_bench.py）：
#   full RTF≈8.0（30s 歌 210.9s、60s 歌约 400s）；balanced RTF≈8.6（15s 歌 129.6s，48G 未触发 offload）；
#   lowvram RTF≈55.4（15s 歌 830.5s，language_model 逐层 PCIe 流式）。
# balanced 在 20–23GB 卡上会真正触发组件级 offload，耗时约为此估计的 1.2–1.5 倍。
_SCHEME_RTF_ESTIMATE = {"full": 8.0, "balanced": 10.0, "lowvram": 55.0}


# ===== 音乐能力声明扩展 =====

class MusicVariantInfo(VariantInfo):
    """音乐变体能力声明（扩展 SDK VariantInfo）。

    在标准字段之外补充音乐特有信息：采样率 / 最长时长 / 生成模式 / 显存档位。
    """

    model_config = ConfigDict(extra="allow")

    sample_rate: int = Field(44100, description="输出采样率（Hz）")
    max_duration_seconds: int = Field(300, description="单首最长时长（秒）")
    modes: list[str] = Field(
        default_factory=lambda: ["text_to_song", "instrumental"]
    )
    schemes: list[str] = Field(
        default_factory=lambda: ["full", "balanced", "lowvram"]
    )


# ===== 引擎主体 =====

class MiniMaxMusic3Engine(CustomEngine):
    """MiniMax Music 3 音乐生成引擎。

    全自定义模式（integrated 范式），直接控制模型加载/推理流程，
    不走工作流节点系统。
    """

    def __init__(self, config: EngineConfig):
        super().__init__(
            engine_id=config.engine_id,
            engine_name=config.engine_name,
            capability=config.capability,
            engine_type=config.engine_type,
        )
        self.config: EngineConfig = config

        # 模型加载 / 推理封装（diffusers ModularPipeline + 三档 scheme）
        self.wrapper: MiniMaxMusic3Wrapper = MiniMaxMusic3Wrapper(config)

        # 模型扫描（优先平台 API，fallback 本地扫描）
        self.scanner = ModelScanner(config.model_dir, engine=self)
        self._available_variants: list = []
        self._refresh_scan()

        # v1 不支持 LoRA
        self._available_loras: list[str] = []

        # 输出根目录（供 BaseEngine.get_output_path 使用）
        self.output_root = config.output_root

        # 当前已加载变体
        self._loaded_variant: Optional[str] = None

        # 读取 manifest 中的 default_variant（供 BaseEngine.infer auto-load 使用）
        # 优先级：request.variant > self.default_variant > 第一个 available variant
        self.default_variant = self._read_default_variant_from_manifest(
            Path(__file__).parent / "manifest.yaml"
        )

    # ============ 扫描 ============

    def _refresh_scan(self) -> None:
        """刷新模型扫描结果（同步 fallback，用于 __init__ 阶段）。"""
        logger.info("刷新模型扫描: %s", self.config.model_dir)
        self._available_variants = self.scanner.scan_variants()

    async def _refresh_scan_async(self) -> None:
        """异步刷新模型扫描结果（优先平台 API，lifespan startup 阶段调用）。"""
        logger.info("异步刷新模型扫描（平台 API）: %s", self.config.model_dir)
        try:
            self._available_variants = await self.scanner.scan_variants_async()
        except Exception as e:
            logger.warning("异步扫描失败，回退到本地扫描: %s", e)
            self._available_variants = self.scanner.scan_variants()

    # ============ 7 个 _xxx_impl 实现 ============

    async def _capabilities_impl(self) -> CapabilitiesResponse:
        """GET /capabilities：返回可用模型变体 + 输入 JSON Schema。"""
        variants: list[VariantInfo] = []
        for v in self._available_variants:
            # vram_required 在 MusicCapability 中是 int（MB），转成描述字符串
            vram_mb = getattr(v, "vram_required", 0)
            vram_str = f"{vram_mb}MB" if vram_mb else "未知"

            variants.append(MusicVariantInfo(
                name=v.name,
                base_model=v.name,
                precision=v.precision,
                loader="diffusers",
                vram_required=vram_str,
                available=True,
                sample_rate=v.sample_rate,
                max_duration_seconds=v.max_duration_seconds,
                modes=v.modes,
                schemes=v.schemes,
            ))

        return CapabilitiesResponse(
            engine_id=self.engine_id,
            engine_name=self.engine_name,
            capability=self.capability,
            type=self.engine_type,
            variants=variants,
            loras=self._available_loras,
            supported_sizes=[],
            default_variant=self.default_variant,
            # 推理输入 JSON Schema（MCP 专属层动态 tool 数据源）
            input_schema=MusicInputs.model_json_schema(),
        )

    async def _load_impl(self, variant: str) -> LoadResponse:
        """POST /load：加载 MiniMax Music 3 模型权重。

        variant=None 回退链（与 VoxCPM 范式一致）：
        优先级：request.variant > self.default_variant > 第一个 available variant
        """
        if variant is None:
            variant = self.default_variant or (
                self._available_variants[0].name if self._available_variants else None
            )
            logger.info("load()：variant 未指定，回退到: %s", variant)
        if variant is None:
            raise FileNotFoundError(
                "无可加载的 variant（未指定且无默认/可用变体），"
                "请到模型管理界面下载模型"
            )

        variant_path = self.scanner.resolve_variant_path(variant)
        if variant_path is None:
            raise FileNotFoundError(
                f"variant 不存在: {variant} "
                f"（可用: {[v.name for v in self._available_variants]}）"
            )

        logger.info("开始加载 variant: %s (path=%s)", variant, variant_path)
        start_time = time.time()
        try:
            await asyncio.to_thread(
                self.wrapper.load,
                variant,
                str(variant_path),
                self.config.device,
                self.config.scheme,
            )
        except Exception as e:
            logger.exception("MiniMax Music 3 模型加载失败: variant=%s", variant)
            raise RuntimeError(f"MiniMax Music 3 模型加载失败: {e}") from e

        self._loaded_variant = variant
        load_time = time.time() - start_time
        vram_used = self.wrapper.get_vram_used()

        logger.info(
            "加载完成: variant=%s, scheme=%s, dtype=%s, device=%s, load_time=%.2fs",
            variant, self.wrapper.scheme, self.wrapper.dtype_name,
            self.wrapper.device_name, load_time,
        )

        return LoadResponse(
            variant=variant,
            state="ready",
            vram_used=f"{vram_used}MB",
            load_time=load_time,
        )

    async def _unload_impl(self) -> UnloadResponse:
        """POST /unload：卸载模型，释放显存。"""
        if not self.wrapper.is_loaded:
            self._loaded_variant = None
            return UnloadResponse(state="idle", vram_freed="0MB")

        vram_freed = self.wrapper.get_vram_used()
        await asyncio.to_thread(self.wrapper.unload)
        self._loaded_variant = None

        logger.info("卸载完成: vram_freed=%dMB", vram_freed)
        return UnloadResponse(state="idle", vram_freed=f"{vram_freed}MB")

    async def _infer_impl(self, request: InferRequest, stream: SSEStream) -> None:
        """POST /infer：音乐生成（SSE 流式推送进度）。

        流程：
            1. 解析并校验 MusicInputs（空输入 / 歌词 token 上限 / 档位时长上限）
            2. 按需切换显存档位（scheme）并冷加载
            3. 上报任务创建（task_type=music_generation）
            4. 线程池执行 wrapper.generate()（带心跳进度估算）
            5. 保存音频到 output/audio/{task_id}.{ext}（多候选加 _cN 后缀）
            6. 上报 completed 帧（audio_url / audio_urls / duration / sample_rate）

        错误处理：内部捕获异常，推送 error 帧后 return，
        不重新抛出（避免 BaseEngine.infer 把状态置为 ERROR，推理失败后模型仍可复用）。
        """
        task_id = request.task_id or f"music_{uuid.uuid4().hex[:16]}"

        reporter = ProgressReporter(stream, task_id=task_id)

        # ----- 1. 解析输入 -----
        raw_inputs = dict(request.inputs or {})
        # 通用调用方（conformance / 网关透传）常传 prompt；映射为曲风描述
        if "prompt" in raw_inputs:
            prompt_val = raw_inputs.pop("prompt")
            if not raw_inputs.get("style_prompt") and not raw_inputs.get("lyrics"):
                raw_inputs["style_prompt"] = str(prompt_val or "")
        try:
            inputs = MusicInputs(**raw_inputs)
        except Exception as e:
            logger.error("MusicInputs 解析失败: %s", e)
            reporter.emit_error(f"输入参数无效: {e}", "invalid_inputs")
            return

        # ----- 2. 基础业务校验：歌词与曲风描述至少一个 -----
        if not inputs.lyrics.strip() and not inputs.style_prompt.strip():
            reporter.emit_error(
                "歌词（lyrics）与曲风描述（style_prompt）至少提供一个",
                "invalid_inputs",
            )
            return

        # 纯音乐：歌词留空 / instrumental=True
        effective_instrumental = bool(inputs.instrumental) or not inputs.lyrics.strip()
        lyrics_text = "" if effective_instrumental else inputs.lyrics
        style_text = inputs.style_prompt
        if effective_instrumental and not style_text.strip():
            reporter.emit_error(
                "纯音乐模式需要提供曲风描述（style_prompt）",
                "invalid_inputs",
            )
            return

        # 模型必须已加载（BaseEngine 在 IDLE 时会先 auto-load）
        if self.wrapper is None or not getattr(self.wrapper, "is_loaded", False):
            reporter.emit_error(
                "模型尚未加载完成，请稍后重试或在模型管理中确认模型文件就绪",
                "model_not_loaded",
            )
            return

        variant = request.variant or self._loaded_variant or self.default_variant or "unknown"

        # ----- 3. 按需切换显存档位（显式指定且与当前不同 → 冷加载）-----
        if inputs.scheme != "auto" and self.wrapper.scheme != inputs.scheme:
            logger.info("切换显存档位: %s -> %s", self.wrapper.scheme, inputs.scheme)
            variant_path = self.scanner.resolve_variant_path(variant)
            if variant_path is None:
                reporter.emit_error(
                    f"variant 不存在: {variant}（无法切换档位 {inputs.scheme}）",
                    "invalid_inputs",
                )
                return
            try:
                await asyncio.to_thread(
                    self.wrapper.load,
                    variant,
                    str(variant_path),
                    self.config.device,
                    inputs.scheme,
                )
                self._loaded_variant = variant
            except Exception as e:
                logger.exception("切换显存档位失败: %s", inputs.scheme)
                reporter.emit_error(f"切换显存档位失败: {e}", "load_failed")
                return

        scheme_now = getattr(self.wrapper, "scheme", None) or "full"

        # ----- 4. 输入上限校验：档位时长 / 歌词 token -----
        max_duration = SCHEME_MAX_DURATION_SECONDS.get(scheme_now, 300.0)
        if inputs.duration_seconds > max_duration:
            reporter.emit_error(
                f"{scheme_now} 档建议单首时长 ≤ {max_duration:.0f} 秒"
                f"（请求 {inputs.duration_seconds:.0f} 秒），请缩短时长或切换更高显存档位",
                "invalid_inputs",
            )
            return

        lyrics_tokens = 0
        if lyrics_text:
            try:
                lyrics_tokens = self.wrapper.count_tokens(lyrics_text)
            except Exception as e:
                logger.debug("歌词 token 统计失败（跳过精确校验）: %s", e)
                lyrics_tokens = 0
            if lyrics_tokens > MAX_LYRICS_TOKENS:
                reporter.emit_error(
                    f"歌词超出上限（约 {MAX_LYRICS_TOKENS} token，当前约 {lyrics_tokens} token），"
                    "请精简歌词或拆分为多首生成",
                    "invalid_inputs",
                )
                return

        # ----- 5. 曲风扩写（本地词库）-----
        if inputs.enhance_style:
            style_text = rewrite_caption(
                style_text, instrumental=effective_instrumental,
            )

        # ----- 6. 任务上报（created，task_type=music_generation）-----
        await reporter.init_task_reporter()
        await reporter.report_created(
            request_summary={
                "lyrics": lyrics_text[:200],
                "style_prompt": style_text[:200],
                "duration_seconds": inputs.duration_seconds,
                "instrumental": effective_instrumental,
                "num_outputs": inputs.num_outputs,
                "seed": inputs.seed,
                "scheme": scheme_now,
            },
            variant=variant,
            task_type="music_generation",
        )

        # ----- 7. 上报开始阶段 -----
        reporter.emit_start(
            lyrics_text,
            style_text,
            inputs.duration_seconds,
            effective_instrumental,
        )
        reporter.emit_model_ready(variant, self.wrapper.device)
        reporter.emit_preparing(
            len(lyrics_text),
            len(style_text),
            inputs.enhance_style,
        )

        # ----- 8. 推理生成（线程池 + 心跳进度估算）-----
        mode = "instrumental" if effective_instrumental else "text_to_song"
        # bf16 模拟内核（如 Turing）会拖慢生成，按 wrapper 实测系数修正进度估算
        rtf_est = _SCHEME_RTF_ESTIMATE.get(scheme_now, 10.0) * float(
            getattr(self.wrapper, "dtype_speed_penalty", 1.0) or 1.0
        )
        est_total = max(10.0, inputs.duration_seconds * rtf_est * inputs.num_outputs)
        gen_start = time.time()
        stop_heartbeat = asyncio.Event()

        async def _heartbeat() -> None:
            while not stop_heartbeat.is_set():
                try:
                    await asyncio.wait_for(stop_heartbeat.wait(), timeout=15)
                    break
                except asyncio.TimeoutError:
                    pass
                elapsed = time.time() - gen_start
                frac = min(0.97, elapsed / est_total)
                progress = 0.15 + (0.92 - 0.15) * frac
                reporter.emit_generating(
                    round(progress, 3),
                    elapsed=int(elapsed),
                    estimated_total_seconds=int(est_total),
                    scheme=scheme_now,
                )

        reporter.emit_generating(
            0.15,
            elapsed=0,
            estimated_total_seconds=int(est_total),
            scheme=scheme_now,
        )
        heartbeat_task = asyncio.create_task(_heartbeat())
        candidates: list[tuple[Any, int, int]] = []
        try:
            for index in range(inputs.num_outputs):
                seed_i = (inputs.seed + index) if inputs.seed >= 0 else -1
                audio_np, sr, used_seed = await asyncio.to_thread(
                    self.wrapper.generate,
                    lyrics=lyrics_text,
                    style_prompt=style_text,
                    duration_seconds=float(inputs.duration_seconds),
                    seed=seed_i,
                )
                candidates.append((audio_np, sr, used_seed))
                logger.info(
                    "候选 %d/%d 生成完成: seed=%d, sr=%d, samples=%s",
                    index + 1, inputs.num_outputs, used_seed, sr, getattr(audio_np, "shape", None),
                )
        except asyncio.CancelledError:
            logger.warning("音乐生成被取消: task_id=%s", task_id)
            reporter.emit_error("任务已取消", "cancelled")
            return
        except Exception as e:
            logger.exception("MiniMax Music 3 推理失败")
            reporter.emit_error(f"推理失败: {e}", "infer_failed")
            return
        finally:
            stop_heartbeat.set()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass

        reporter.emit_generating(0.92, candidates=len(candidates), scheme=scheme_now)

        # ----- 9. 保存音频 -----
        reporter.emit_saving()

        saved: list[tuple[Path, int, int]] = []
        try:
            for index, (audio_np, sr, used_seed) in enumerate(candidates):
                ext = inputs.response_format
                if inputs.num_outputs > 1:
                    filename = f"{task_id}_c{index + 1}.{ext}"
                else:
                    filename = f"{task_id}.{ext}"
                output_path = self.get_output_path("audio", filename)
                saved_path = await asyncio.to_thread(
                    save_audio, audio_np, sr, output_path, ext,
                )
                saved.append((saved_path, sr, used_seed))
        except Exception as e:
            logger.exception("保存音频失败")
            reporter.emit_error(f"保存音频失败: {e}", "save_failed")
            return

        # ----- 10. 上报完成 -----
        first_path, first_sr, first_seed = saved[0]
        audio_urls = [f"/output/audio/{p.name}" for p, _, _ in saved]
        audio_url = audio_urls[0]
        audio_path = str(first_path.resolve())
        actual_format = first_path.suffix.lstrip(".").lower() or "wav"

        first_audio = candidates[0][0]
        duration = get_audio_duration(first_audio, first_sr)

        logger.info(
            "音乐生成完成: task_id=%s, mode=%s, scheme=%s, duration=%.2fs, "
            "seeds=%s, audio_urls=%s",
            task_id, mode, scheme_now, duration,
            [s for _, _, s in saved], audio_urls,
        )

        await reporter.emit_completed(
            audio_url=audio_url,
            duration=duration,
            sample_rate=first_sr,
            mode=mode,
            audio_path=audio_path,
            audio_urls=audio_urls,
            output_format=actual_format,
            seeds=[s for _, _, s in saved],
            scheme=scheme_now,
        )

    async def _status_impl(self) -> StatusResponse:
        """GET /status：返回引擎状态。"""
        is_loaded = self.wrapper is not None and getattr(self.wrapper, "is_loaded", False)
        vram_used = self.wrapper.get_vram_used() if is_loaded else 0
        scheme = self.wrapper.scheme if is_loaded else self.wrapper.default_scheme
        max_duration = SCHEME_MAX_DURATION_SECONDS.get(scheme or "full", 300.0)
        return StatusResponse(
            state=self.state_machine.state.value,
            loaded_variant=self._loaded_variant,
            vram_used=f"{vram_used}MB",
            loaded_loras=[],
            last_used_at=self.state_machine.last_used_at,
            uptime=self.state_machine.uptime,
            extra={
                "device": self.wrapper.device,
                "device_name": self.wrapper.device_name,
                "sample_rate": self.wrapper.sample_rate,
                "is_loaded": is_loaded,
                "default_variant": self.default_variant,
                "scheme": scheme,
                "default_scheme": self.wrapper.default_scheme,
                "dtype": self.wrapper.dtype_name,
                "max_duration_seconds": int(max_duration),
            },
        )

    async def _load_lora_impl(self, name: str, weight: float) -> LoraLoadResponse:
        """POST /lora/load：v1 不支持，返回 501。"""
        from fastapi import HTTPException
        raise HTTPException(
            status_code=501,
            detail="MiniMax Music 3 引擎 v1 不支持运行时 LoRA 切换",
        )

    async def _unload_lora_impl(self, name: str) -> LoraUnloadResponse:
        """POST /lora/unload：v1 不支持，返回 501。"""
        from fastapi import HTTPException
        raise HTTPException(
            status_code=501,
            detail="MiniMax Music 3 引擎 v1 不支持运行时 LoRA 切换",
        )
