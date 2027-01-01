"""MiniMax Music 3 diffusers ModularPipeline 封装。

职责：
    - 本地目录加载（离线安全：覆盖 ComponentSpec，禁止访问 HF hub）
    - 三档显存档位（scheme）：full / balanced / lowvram
    - 推理生成（歌词 + 曲风描述 → 44.1kHz 立体声 numpy 音频）
    - 卸载并释放显存

阶段 0 结论（T104-0.2）：
    - 本机 Turing sm_75 用 fp16（bf16 慢 2.2x，不作主档）
    - 本地目录加载必须 ``pipe.load_components(pretrained_model_name_or_path=<本地目录>, dtype=...)``
    - diffusers 输出采样率 44.1kHz（非模型卡的 32kHz）
"""

from __future__ import annotations

import gc
import logging
import os
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np

# 全程离线：避免本地目录加载时向 huggingface.co 发起网络探测导致挂起
# （必须在 import diffusers / transformers 之前设置）
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from aireliable_engine.device import (  # noqa: E402
    compute_capability as _sdk_compute_capability,
    get_device_name as _sdk_get_device_name,
    query_free_vram_gb as _sdk_query_free_vram_gb,
    resolve_device as _sdk_resolve_device,
)

logger = logging.getLogger(__name__)

# 显存档位合法取值
SCHEMES = ("full", "balanced", "lowvram")

# 纯音乐占位歌词：上游 diffusers 管线校验 `lyrics` 必须为非空字符串
# （encoders.py / MiniMaxMusic3TokenizeStep.check_inputs），且 `[Instrumental]`
# 是模型原生支持的段落标签，因此纯音乐模式传该标签占位，而非空字符串。
INSTRUMENTAL_LYRICS = "[Instrumental]"

# 自动选档阈值（总显存 GB）：≥24 full / ≥20 balanced / 其余 lowvram
# 依据：balanced 为组件级 offload，最大单组件 language_model 的 fp16 权重即 15.99GiB
#（T104 实测：48G 卡强制 balanced 峰值 alloc 22.77GB / reserved 24.17GB；
#  diffusers AutoOffloadStrategy 默认预留 3GB 余量），16GB 卡放不下该组件会被 OOM，
#  故 16GB 及以下改走 lowvram（对 language_model 逐层分组流式，实测 reserved 9.56GB）。
_SCHEME_MIN_VRAM_GB = {"full": 24.0, "balanced": 20.0, "lowvram": 0.0}

# 各档位建议单首时长上限（秒）
# 依据 T104 实测（RTX 8000 强制档位）：full RTF≈8.0、balanced RTF≈8.6、
# lowvram RTF≈55（逐层 PCIe 流式，10 倍于 full），故 lowvram 收紧到 60s（≈55 分钟/首）。
SCHEME_MAX_DURATION_SECONDS = {
    "full": 300.0,
    "balanced": 300.0,
    "lowvram": 60.0,
}

# 设备策略合法取值（平台注入 AIRELIABLE_DEVICE_POLICY）
DEVICE_POLICIES = ("auto", "gpu", "gpu+cpu", "cpu")


def _read_device_policy() -> str:
    policy = (os.environ.get("AIRELIABLE_DEVICE_POLICY", "auto").strip() or "auto")
    if policy not in DEVICE_POLICIES:
        logger.warning("非法设备策略 %r，回退 auto", policy)
        return "auto"
    return policy


class MiniMaxMusic3Wrapper:
    """MiniMax Music 3 模型封装器（单卡 diffusers ModularPipeline）。"""

    def __init__(self, config: Any):
        self.config = config
        self._pipe: Any = None
        self._lock = threading.Lock()
        self._loaded_variant: Optional[str] = None
        self._loaded_scheme: Optional[str] = None
        self._sample_rate: int = 44100
        self._tokenizer: Any = None
        self._loaded_variant_path: Optional[str] = None
        self._device_policy: str = _read_device_policy()
        self._device: str = self._resolve_device(getattr(config, "device", "auto"))
        if self._device_policy == "cpu":
            self._device = "cpu"
        self._device_name: str = _sdk_get_device_name(self._device)
        self._dtype: Any = None
        self.dtype_speed_penalty: float = 1.0

    # ============ 属性 ============

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def loaded_variant(self) -> Optional[str]:
        return self._loaded_variant

    @property
    def scheme(self) -> Optional[str]:
        """当前生效的显存档位。"""
        return self._loaded_scheme

    @property
    def default_scheme(self) -> str:
        """按显存自动选档结果（未加载时也可查询）。"""
        return self._resolve_scheme("auto")

    @property
    def dtype_name(self) -> str:
        return str(self._dtype).replace("torch.", "") if self._dtype is not None else ""

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def device(self) -> str:
        return self._device

    @property
    def device_name(self) -> str:
        return self._device_name

    # ============ 方案 / 精度解析 ============

    def _detect_total_vram_gb(self) -> Optional[float]:
        """读取当前 CUDA 卡的总显存（GB）。"""
        try:
            import torch

            if torch.cuda.is_available():
                index = 0
                if ":" in self._device:
                    try:
                        index = int(self._device.split(":", 1)[1])
                    except ValueError:
                        index = 0
                props = torch.cuda.get_device_properties(index)
                return float(props.total_memory) / 1024**3
        except Exception as e:
            logger.debug("读取总显存失败: %s", e)
        return _sdk_query_free_vram_gb(source="auto")

    def _resolve_scheme(self, scheme: Optional[str]) -> str:
        """解析显存档位：auto 按总显存选档，显式值原样校验。"""
        val = (scheme or "auto").strip().lower()
        if val in SCHEMES:
            return val
        if val and val != "auto":
            logger.warning("未知显存档位 %r，回退 auto 自动选档", scheme)
        if self._device_policy == "cpu" or not str(self._device).startswith("cuda"):
            return "lowvram"
        total_gb = self._detect_total_vram_gb()
        if total_gb is None:
            logger.warning("显存探测失败，保守选择 lowvram 档")
            return "lowvram"
        if total_gb >= _SCHEME_MIN_VRAM_GB["full"]:
            return "full"
        if total_gb >= _SCHEME_MIN_VRAM_GB["balanced"]:
            return "balanced"
        return "lowvram"

    def _resolve_dtype(self, device: str) -> Any:
        """解析权重 dtype。

        上游（diffusers 示例 / vllm.cpp loader）均按 **bf16** 设计：Global LLM 为
        Qwen3-8B 底座，官方明确要求 bf16；fp16 推理会 logits 溢出 → NaN → 输出
        全静音（2027-01-01 实测：所有 fp16 产物采样值恒为 -32768）。
        torch 2.11 在 Turing（sm_75）上 bf16 基础算子可用（部分内核走模拟，稍慢），
        故 CUDA 默认 bf16；可用 AIRELIABLE_MUSIC3_DTYPE=fp32/fp16/bf16 显式覆盖。
        """
        import torch

        env_dtype = (os.environ.get("AIRELIABLE_MUSIC3_DTYPE", "") or "").strip().lower()
        if not device.startswith("cuda"):
            return torch.float32
        if env_dtype in ("bf16", "fp32", "fp16"):
            dtype = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[env_dtype]
            cc = _sdk_compute_capability(device)
            if dtype == torch.bfloat16 and cc and cc[0] < 8:
                logger.warning("设备 compute capability=%s 无原生 bf16 内核（走模拟路径，速度略慢），仍按显式设置使用 bf16", cc)
            return dtype
        return torch.bfloat16

    # ============ 加载 / 卸载 ============

    def load(
        self,
        variant_name: str,
        variant_path: str,
        device: str = "auto",
        scheme: Optional[str] = None,
    ) -> None:
        """加载 MiniMax Music 3 模型（本地目录，离线安全）。

        Args:
            variant_name: 变体名（状态查询用，存 variant 名而非路径）
            variant_path: 模型目录（diffusers ModularPipeline 目录）
            device: 推理设备 auto/cpu/cuda:0
            scheme: 显存档位 auto/full/balanced/lowvram
        """
        with self._lock:
            if self._pipe is not None:
                logger.warning("模型已加载（variant=%s, scheme=%s），先卸载",
                               self._loaded_variant, self._loaded_scheme)
                self._unload_unsafe()

            import torch

            resolved_device = self._resolve_device(device or getattr(self.config, "device", "auto"))
            if self._device_policy == "cpu":
                resolved_device = "cpu"
            elif self._device_policy == "gpu+cpu" and resolved_device != "cpu":
                # 显存不足时降级 CPU（不阻断加载）
                free_gb = _sdk_query_free_vram_gb(source="torch")
                if free_gb is not None and free_gb < 8.0:
                    logger.warning("gpu+cpu 策略显存不足（free=%.2fGB），降级 CPU 加载", free_gb)
                    resolved_device = "cpu"

            self._device = resolved_device
            self._device_name = _sdk_get_device_name(resolved_device)
            resolved_scheme = self._resolve_scheme(scheme or getattr(self.config, "scheme", "auto"))
            dtype = self._resolve_dtype(resolved_device)
            # Turing 等无原生 bf16 内核的卡走模拟路径，实测 RTF 约为原生 fp16 的 2.7 倍
            cc = _sdk_compute_capability(resolved_device)
            self.dtype_speed_penalty = 2.7 if (dtype == torch.bfloat16 and cc and cc[0] < 8) else 1.0

            logger.info(
                "加载 MiniMax Music 3: name=%s, path=%s, device=%s(%s), scheme=%s, dtype=%s",
                variant_name, variant_path, resolved_device, self._device_name,
                resolved_scheme, dtype,
            )

            try:
                from diffusers import ComponentsManager, ModularPipeline
            except ImportError as e:
                raise RuntimeError(
                    f"diffusers 未安装或版本过低（需要含 ModularPipeline 的 0.40+）: {e}"
                ) from e

            # 显存预检（full/balanced 档需要整模或组件卸载，理论门槛见 manifest）
            if resolved_device.startswith("cuda"):
                free_gb = _sdk_query_free_vram_gb(source="torch")
                if free_gb is not None and free_gb < 10.0:
                    raise RuntimeError(
                        f"GPU 显存不足：当前空闲 {free_gb:.2f}GB（至少需要约 10GB 才能加载）。"
                        "建议关闭其他占用显存的程序，或卸载其他已加载的引擎"
                    )

            try:
                if resolved_device.startswith("cuda"):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.reset_accumulated_memory_stats()

                if resolved_scheme == "full":
                    pipe = ModularPipeline.from_pretrained(variant_path)
                    pipe.load_components(
                        pretrained_model_name_or_path=variant_path, dtype=dtype,
                    )
                    pipe.to(resolved_device)
                else:
                    manager = ComponentsManager()
                    manager.enable_auto_cpu_offload(device=resolved_device)
                    pipe = ModularPipeline.from_pretrained(
                        variant_path, components_manager=manager,
                    )
                    pipe.load_components(
                        pretrained_model_name_or_path=variant_path, dtype=dtype,
                    )
                    if resolved_scheme == "lowvram":
                        from diffusers.hooks import apply_group_offloading

                        apply_group_offloading(
                            pipe.language_model,
                            onload_device=torch.device(resolved_device),
                            offload_type="leaf_level",
                            use_stream=True,
                        )

                self._pipe = pipe
                self._loaded_variant = variant_name
                self._loaded_variant_path = variant_path
                self._loaded_scheme = resolved_scheme
                self._dtype = dtype
                sampling_rate = getattr(pipe, "sampling_rate", 44100)
                try:
                    self._sample_rate = int(sampling_rate)
                except (TypeError, ValueError):
                    self._sample_rate = 44100

                logger.info(
                    "MiniMax Music 3 加载成功: variant=%s, scheme=%s, dtype=%s, "
                    "sample_rate=%d, device=%s, vram_alloc=%.2fGB",
                    variant_name, resolved_scheme, self.dtype_name,
                    self._sample_rate, self._device_name,
                    torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0,
                )
            except Exception as e:
                self._pipe = None
                self._loaded_variant = None
                self._loaded_scheme = None
                err = str(e)
                if "out of memory" in err.lower() or "显存" in err:
                    raise RuntimeError(
                        "GPU 显存不足，无法加载 MiniMax Music 3 模型。"
                        "建议：1) 关闭占用显存的程序 2) 使用更低显存档位（balanced/lowvram）"
                        "3) 卸载其他已加载的引擎"
                    ) from e
                raise RuntimeError(f"MiniMax Music 3 模型加载失败: {e}") from e

    def unload(self) -> None:
        """卸载模型并释放显存。"""
        with self._lock:
            self._unload_unsafe()

    def _unload_unsafe(self) -> None:
        if self._pipe is None:
            return
        logger.info("卸载 MiniMax Music 3 模型: variant=%s, scheme=%s",
                    self._loaded_variant, self._loaded_scheme)
        self._pipe = None
        self._loaded_variant = None
        self._loaded_variant_path = None
        self._loaded_scheme = None
        self._dtype = None
        self.dtype_speed_penalty = 1.0
        self._tokenizer = None

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    try:
                        torch.cuda.ipc_collect()
                    except Exception:
                        pass
                logger.info("已清空 CUDA 缓存")
        except ImportError:
            pass

        # 归还已释放的宿主内存：加载峰值约 33GB（26.5GB 权重先入内存再转 GPU），
        # 仅 gc + empty_cache 后进程仍可能保留十几 GB 工作集，导致平台下一次
        # RAM 闸门（需 ≥ ram_required_gb≈32GB 可用内存）不放行。
        _trim_process_memory()

    # ============ 推理 ============

    def generate(
        self,
        *,
        lyrics: str,
        style_prompt: str,
        duration_seconds: float = 60.0,
        seed: int = -1,
    ) -> tuple[np.ndarray, int, int]:
        """同步生成一首歌曲。

        Returns:
            (audio, sample_rate, used_seed)
            audio 形状 (samples, channels) float32
        """
        with self._lock:
            if self._pipe is None:
                raise RuntimeError("模型未加载，请先调用 load()")

            import torch

            # 纯音乐（歌词为空）→ 用 `[Instrumental]` 段落标签占位，满足上游非空校验
            if not (lyrics or "").strip():
                lyrics = INSTRUMENTAL_LYRICS

            if seed is None or int(seed) < 0:
                used_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            else:
                used_seed = int(seed)

            device_type = "cuda" if str(self._device).startswith("cuda") else "cpu"
            try:
                generator = torch.Generator(device_type).manual_seed(used_seed)
            except Exception:
                generator = torch.Generator().manual_seed(used_seed)

            t0 = _now()
            logger.info(
                "开始生成音乐: duration=%.1fs, seed=%d, lyrics_len=%d, style_len=%d, scheme=%s",
                duration_seconds, used_seed, len(lyrics), len(style_prompt), self._loaded_scheme,
            )
            try:
                output = self._pipe(
                    prompt=style_prompt,
                    lyrics=lyrics,
                    audio_duration=float(duration_seconds),
                    generator=generator,
                    output="audios",
                )
                audio = output[0] if isinstance(output, (list, tuple)) else output
            except Exception as e:
                err = str(e)
                if "out of memory" in err.lower():
                    raise RuntimeError(
                        "推理时 GPU 显存不足，请降低生成时长或使用更低显存档位"
                    ) from e
                raise RuntimeError(f"MiniMax Music 3 推理失败: {e}") from e

            audio_np = _to_numpy(audio)
            # NaN/Inf 会让 PCM_16 全部变成 -32768（全静音），在落盘前拦截并给出明确错误
            if not np.isfinite(audio_np).all():
                n_nan = int(np.isnan(audio_np).sum())
                raise RuntimeError(
                    f"MiniMax Music 3 输出包含非有限值（NaN {n_nan}/{audio_np.size}），"
                    "通常为权重 dtype 与模型不匹配（需 bf16，fp16 会溢出）。"
                    "请检查 AIRELIABLE_MUSIC3_DTYPE 设置或升级运行环境。"
                )
            sr = int(getattr(self._pipe, "sampling_rate", self._sample_rate) or self._sample_rate)
            logger.info(
                "音乐生成完成: shape=%s, sr=%d, elapsed=%.1fs",
                audio_np.shape, sr, _now() - t0,
            )
            return audio_np, sr, used_seed

    def count_tokens(self, text: str) -> int:
        """统计歌词 token 数（优先用模型 tokenizer，失败退回启发式估算）。"""
        if not text:
            return 0
        if self._tokenizer is None:
            tok_dir = None
            if self._loaded_variant_path:
                tok_dir = Path(self._loaded_variant_path) / "tokenizer"
            if tok_dir and tok_dir.exists():
                try:
                    from transformers import AutoTokenizer

                    self._tokenizer = AutoTokenizer.from_pretrained(
                        str(tok_dir), local_files_only=True,
                    )
                except Exception as e:
                    logger.debug("加载 tokenizer 失败（使用启发式估算）: %s", e)
                    self._tokenizer = False
            else:
                self._tokenizer = False
        if self._tokenizer:
            try:
                return len(self._tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass
        # 启发式：CJK 字符约 1 token/字，其它按 ~4 字符/token
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other = len(text) - cjk
        return cjk + max(1, other // 4) if other else cjk

    # ============ 设备辅助 ============

    def _resolve_device(self, device: str) -> str:
        if device and device != "auto":
            return device
        return _sdk_resolve_device("auto", cuda_index=0)

    def get_vram_used(self) -> int:
        """获取已用显存（MB）。"""
        try:
            import torch

            if torch.cuda.is_available() and str(self._device).startswith("cuda"):
                return int(torch.cuda.memory_allocated() / 1024 / 1024)
        except ImportError:
            pass
        return 0


def _trim_process_memory() -> None:
    """把已释放的堆内存尽量归还操作系统（卸载后释放工作集）。

    - Windows：``SetProcessWorkingSetSize(-1, -1)`` + ``psapi.EmptyWorkingSet``
    - POSIX：``libc.malloc_trim(0)``
    失败仅记录 debug 日志，不影响卸载流程。
    """
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            handle = kernel32.GetCurrentProcess()
            kernel32.SetProcessWorkingSetSize.argtypes = [
                wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t,
            ]
            kernel32.SetProcessWorkingSetSize.restype = wintypes.BOOL
            ok = kernel32.SetProcessWorkingSetSize(
                handle, ctypes.c_size_t(-1), ctypes.c_size_t(-1),
            )
            if not ok:
                logger.debug("SetProcessWorkingSetSize 返回失败: %s", ctypes.get_last_error())
            try:
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
                psapi.EmptyWorkingSet.restype = wintypes.BOOL
                psapi.EmptyWorkingSet(handle)
            except Exception as e:  # pragma: no cover - 平台差异
                logger.debug("EmptyWorkingSet 不可用: %s", e)
        else:
            import ctypes

            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
    except Exception as e:  # pragma: no cover - 平台差异
        logger.debug("释放进程工作集失败（忽略）: %s", e)


def _to_numpy(audio: Any) -> np.ndarray:
    """把 diffusers 返回的 tensor/ndarray 转为 (samples, channels) float32。"""
    if hasattr(audio, "detach"):
        arr = audio.detach().float().cpu().numpy()
    elif hasattr(audio, "numpy"):
        arr = audio.numpy()
    else:
        arr = np.asarray(audio)
    arr = np.asarray(arr, dtype=np.float32)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim == 2 and arr.shape[0] <= 4 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    return arr


def _now() -> float:
    import time

    return time.time()
