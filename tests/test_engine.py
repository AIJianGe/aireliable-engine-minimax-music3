"""MiniMaxMusic3Engine 单元测试（阶段 3 推理链路接入后）。

覆盖：
- _capabilities_impl：变体列表 + input_schema（含 scheme 字段）
- _load_impl：未知 variant / 无可用 variant / 成功加载（传给 wrapper 的档位）/ 失败
- _unload_impl：未加载 idle / 已加载卸载
- _infer_impl：输入校验、token 上限、档位切换、SSE 进度、候选生成、落盘与
  completed 帧（audio_urls / duration / seeds / format）
- _status_impl：状态与档位信息
- _load_lora_impl / _unload_lora_impl：v1 返回 501
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from aireliable_engine.schemas import InferRequest

from engines.minimax_music3_7b3e9d21.config import EngineConfig
from engines.minimax_music3_7b3e9d21.schemas import MusicCapability

_SENTINEL = object()


def _make_variant(
    name: str = "MiniMax/MiniMax-Music3",
    sample_rate: int = 44100,
    vram_required: int = 24576,
) -> MusicCapability:
    return MusicCapability(
        name=name,
        alias="MiniMax-Music3",
        precision="fp16",
        vram_required=vram_required,
        sample_rate=sample_rate,
    )


def _make_mock_scanner(
    variants: Optional[list] = None,
    variant_path: object = _SENTINEL,
) -> MagicMock:
    scanner = MagicMock()
    if variants is None:
        variants = [_make_variant()]
    scanner.scan_variants.return_value = variants
    if variant_path is _SENTINEL:
        variant_path = Path("/fake/music3")
    scanner.resolve_variant_path.return_value = variant_path
    return scanner


def _make_mock_wrapper(
    loaded: bool = False,
    scheme: str = "full",
    device: str = "cpu",
) -> MagicMock:
    wrapper = MagicMock()
    wrapper.is_loaded = loaded
    wrapper.loaded_variant = "MiniMax/MiniMax-Music3" if loaded else None
    wrapper.scheme = scheme if loaded else None
    wrapper.default_scheme = scheme
    wrapper.sample_rate = 44100
    wrapper.device = device
    wrapper.device_name = "Fake CPU" if device == "cpu" else "Fake GPU"
    wrapper.dtype_name = "fp16" if loaded else ""
    wrapper.get_vram_used.return_value = 1024 if loaded else 0
    wrapper.count_tokens.return_value = 10

    def _fake_generate(**kwargs):
        seed = kwargs.get("seed", -1)
        used = seed if isinstance(seed, int) and seed >= 0 else 7
        return (np.zeros((44100, 2), dtype=np.float32), 44100, used)

    wrapper.generate.side_effect = _fake_generate
    return wrapper


def _make_engine(
    tmp_path: Path,
    scanner: Optional[MagicMock] = None,
    wrapper: Optional[MagicMock] = None,
) -> "MiniMaxMusic3Engine":
    from engines.minimax_music3_7b3e9d21.engine import MiniMaxMusic3Engine

    config = EngineConfig(
        models_root=tmp_path / "models",
        data_root=tmp_path / "data",
        project_root=tmp_path,
        output_root=tmp_path / "output",
        device="cpu",
    )

    with patch("engines.minimax_music3_7b3e9d21.engine.ModelScanner") as MockScanner, \
            patch("engines.minimax_music3_7b3e9d21.engine.MiniMaxMusic3Wrapper") as MockWrapper:
        MockScanner.return_value = scanner or _make_mock_scanner()
        MockWrapper.return_value = wrapper or _make_mock_wrapper()
        engine = MiniMaxMusic3Engine(config)
        engine.scanner = MockScanner.return_value
    return engine


def _fake_save_audio(samples, sample_rate, output_path, format="wav"):
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"RIFF")
    return p


def _parse_sse_frames(frames: list[str]) -> list[dict]:
    out = []
    for f in frames:
        body = f
        if body.startswith("data: "):
            body = body[len("data: "):]
        if body.endswith("\n\n"):
            body = body[:-2]
        out.append(json.loads(body))
    return out


async def _collect_infer(eng, req) -> list[dict]:
    frames: list[str] = []
    async for frame in eng.infer(req):
        frames.append(frame)
    return _parse_sse_frames(frames)


# ===== 测试类 =====


class TestCapabilitiesImpl:
    @pytest.mark.asyncio
    async def test_returns_scanned_variants_and_input_schema(self, tmp_path: Path):
        scanner = _make_mock_scanner(variants=[_make_variant()])
        eng = _make_engine(tmp_path, scanner=scanner)

        r = await eng._capabilities_impl()

        assert r.engine_id == "minimax_music3_7b3e9d21"
        assert r.capability == "music-generation"
        assert r.type == "music"
        assert r.default_variant == "MiniMax/MiniMax-Music3"
        assert len(r.variants) == 1
        assert r.variants[0].name == "MiniMax/MiniMax-Music3"
        assert r.variants[0].sample_rate == 44100
        assert r.variants[0].max_duration_seconds == 300
        assert set(r.variants[0].schemes) == {"full", "balanced", "lowvram"}

        schema = r.input_schema
        assert isinstance(schema, dict)
        props = schema.get("properties", {})
        for key in (
            "lyrics", "style_prompt", "duration_seconds", "instrumental",
            "seed", "num_outputs", "enhance_style", "response_format", "scheme",
        ):
            assert key in props, f"input_schema 缺少字段 {key}"

    @pytest.mark.asyncio
    async def test_empty_variants_when_no_models(self, tmp_path: Path):
        scanner = _make_mock_scanner(variants=[])
        eng = _make_engine(tmp_path, scanner=scanner)

        r = await eng._capabilities_impl()
        assert r.variants == []
        assert r.loras == []


class TestLoadImpl:
    @pytest.mark.asyncio
    async def test_load_unknown_variant_raises(self, tmp_path: Path):
        scanner = _make_mock_scanner(variant_path=None)
        eng = _make_engine(tmp_path, scanner=scanner)

        with pytest.raises(FileNotFoundError, match="variant 不存在"):
            await eng._load_impl("unknown")

    @pytest.mark.asyncio
    async def test_load_none_variant_no_available_raises(self, tmp_path: Path):
        scanner = _make_mock_scanner(variants=[])
        eng = _make_engine(tmp_path, scanner=scanner)
        eng.default_variant = None

        with pytest.raises(FileNotFoundError, match="无可加载的 variant"):
            await eng._load_impl(None)

    @pytest.mark.asyncio
    async def test_load_success_passes_scheme_to_wrapper(self, tmp_path: Path):
        wrapper = _make_mock_wrapper(loaded=False)
        wrapper.get_vram_used.return_value = 2048
        scanner = _make_mock_scanner(variant_path=Path("/fake/music3"))
        eng = _make_engine(tmp_path, scanner=scanner, wrapper=wrapper)

        r = await eng._load_impl("MiniMax/MiniMax-Music3")

        wrapper.load.assert_called_once()
        args = wrapper.load.call_args.args
        assert args[0] == "MiniMax/MiniMax-Music3"
        assert args[1] == str(Path("/fake/music3"))
        assert args[3] == "auto"  # EngineConfig.scheme 默认 auto
        assert r.variant == "MiniMax/MiniMax-Music3"
        assert r.state == "ready"
        assert "2048MB" in r.vram_used
        assert eng._loaded_variant == "MiniMax/MiniMax-Music3"

    @pytest.mark.asyncio
    async def test_load_failure_wrapped(self, tmp_path: Path):
        wrapper = _make_mock_wrapper(loaded=False)
        wrapper.load.side_effect = RuntimeError("boom")
        eng = _make_engine(tmp_path, wrapper=wrapper)

        with pytest.raises(RuntimeError, match="模型加载失败"):
            await eng._load_impl("MiniMax/MiniMax-Music3")


class TestUnloadImpl:
    @pytest.mark.asyncio
    async def test_unload_when_not_loaded(self, tmp_path: Path):
        eng = _make_engine(tmp_path, wrapper=_make_mock_wrapper(loaded=False))

        r = await eng._unload_impl()

        assert r.state == "idle"
        assert "0MB" in r.vram_freed

    @pytest.mark.asyncio
    async def test_unload_when_loaded_calls_wrapper(self, tmp_path: Path):
        wrapper = _make_mock_wrapper(loaded=True)
        wrapper.get_vram_used.return_value = 23000
        eng = _make_engine(tmp_path, wrapper=wrapper)
        eng._loaded_variant = "MiniMax/MiniMax-Music3"

        r = await eng._unload_impl()

        wrapper.unload.assert_called_once()
        assert "23000MB" in r.vram_freed
        assert eng._loaded_variant is None


class TestInferImpl:
    @pytest.mark.asyncio
    async def test_infer_missing_lyrics_and_style_emits_error(self, tmp_path: Path):
        eng = _make_engine(tmp_path)
        req = InferRequest(
            variant="MiniMax/MiniMax-Music3",
            inputs={"lyrics": "", "style_prompt": ""},
            task_id="test-music-invalid-1",
        )
        parsed = await _collect_infer(eng, req)
        err = [f for f in parsed if f.get("stage") == "error"]
        assert err, f"应推送 error 帧: {parsed}"
        assert err[-1]["error"]["type"] == "invalid_inputs"
        assert "至少提供一个" in err[-1]["error"]["message"]

    @pytest.mark.asyncio
    async def test_infer_duration_out_of_range_emits_error(self, tmp_path: Path):
        eng = _make_engine(tmp_path)
        req = InferRequest(
            variant="MiniMax/MiniMax-Music3",
            inputs={"lyrics": "你好世界", "style_prompt": "pop", "duration_seconds": 5},
            task_id="test-music-invalid-2",
        )
        parsed = await _collect_infer(eng, req)
        err = [f for f in parsed if f.get("stage") == "error"]
        assert err
        assert err[-1]["error"]["type"] == "invalid_inputs"

    @pytest.mark.asyncio
    async def test_infer_valid_generates_audio_and_completed_frame(
        self, tmp_path: Path, monkeypatch,
    ):
        import engines.minimax_music3_7b3e9d21.engine as engine_mod

        monkeypatch.setattr(engine_mod, "save_audio", _fake_save_audio)
        wrapper = _make_mock_wrapper(loaded=True)
        eng = _make_engine(tmp_path, wrapper=wrapper)

        req = InferRequest(
            variant="MiniMax/MiniMax-Music3",
            inputs={
                "lyrics": "[Verse]\n你好世界",
                "style_prompt": "upbeat pop, 120 bpm",
                "duration_seconds": 30,
                "instrumental": False,
                "seed": 42,
                "num_outputs": 1,
                "response_format": "wav",
            },
            task_id="test-music-valid-1",
        )
        parsed = await _collect_infer(eng, req)
        stages = [f.get("stage") for f in parsed]
        assert "music.start" in stages
        assert "music.model_ready" in stages
        assert "music.preparing" in stages
        assert "music.generating" in stages
        assert "music.saving" in stages
        completed = [f for f in parsed if f.get("stage") == "completed"]
        assert completed, f"缺少 completed 帧: {stages}"
        result = completed[-1]["result"]
        assert result["audio_url"].startswith("/output/audio/")
        assert result["audio_urls"][0] == result["audio_url"]
        assert result["format"] == "wav"
        assert result["duration"] > 0
        assert result["seeds"] == [42]
        assert result["mode"] == "text_to_song"
        assert (tmp_path / "output" / "audio" / "test-music-valid-1.wav").exists()
        # wrapper.generate 收到 30s / seed=42
        gen_kwargs = wrapper.generate.call_args.kwargs
        assert gen_kwargs["duration_seconds"] == 30.0
        assert gen_kwargs["seed"] == 42

    @pytest.mark.asyncio
    async def test_infer_multiple_outputs_urls_and_seeds(
        self, tmp_path: Path, monkeypatch,
    ):
        import engines.minimax_music3_7b3e9d21.engine as engine_mod

        monkeypatch.setattr(engine_mod, "save_audio", _fake_save_audio)
        wrapper = _make_mock_wrapper(loaded=True)
        wrapper.generate.side_effect = [
            (np.zeros((44100, 2), dtype=np.float32), 44100, 100),
            (np.zeros((44100, 2), dtype=np.float32), 44100, 101),
        ]
        eng = _make_engine(tmp_path, wrapper=wrapper)

        req = InferRequest(
            variant="MiniMax/MiniMax-Music3",
            inputs={
                "lyrics": "la la",
                "style_prompt": "folk",
                "duration_seconds": 15,
                "seed": 100,
                "num_outputs": 2,
            },
            task_id="test-music-multi",
        )
        parsed = await _collect_infer(eng, req)
        completed = [f for f in parsed if f.get("stage") == "completed"]
        assert completed
        result = completed[-1]["result"]
        assert len(result["audio_urls"]) == 2
        assert result["audio_urls"][0].endswith("test-music-multi_c1.wav")
        assert result["audio_urls"][1].endswith("test-music-multi_c2.wav")
        assert result["seeds"] == [100, 101]

    @pytest.mark.asyncio
    async def test_infer_instrumental_and_enhance_style(
        self, tmp_path: Path, monkeypatch,
    ):
        import engines.minimax_music3_7b3e9d21.engine as engine_mod

        monkeypatch.setattr(engine_mod, "save_audio", _fake_save_audio)
        wrapper = _make_mock_wrapper(loaded=True)
        eng = _make_engine(tmp_path, wrapper=wrapper)

        req = InferRequest(
            variant="MiniMax/MiniMax-Music3",
            inputs={
                "lyrics": "会被忽略的歌词",
                "style_prompt": "治愈的钢琴独奏",
                "duration_seconds": 15,
                "instrumental": True,
                "enhance_style": True,
            },
            task_id="test-music-instrumental",
        )
        parsed = await _collect_infer(eng, req)
        completed = [f for f in parsed if f.get("stage") == "completed"]
        assert completed
        assert completed[-1]["result"]["mode"] == "instrumental"
        assert completed[-1]["result"]["format"] == "wav"
        gen_kwargs = wrapper.generate.call_args.kwargs
        assert gen_kwargs["lyrics"] == ""
        assert "Global Metadata" in gen_kwargs["style_prompt"]
        assert "Instrumental" in gen_kwargs["style_prompt"]

    @pytest.mark.asyncio
    async def test_infer_lyrics_token_limit(self, tmp_path: Path):
        wrapper = _make_mock_wrapper(loaded=True)
        wrapper.count_tokens.return_value = 5001
        eng = _make_engine(tmp_path, wrapper=wrapper)

        req = InferRequest(
            variant="MiniMax/MiniMax-Music3",
            inputs={"lyrics": "长歌词", "style_prompt": "pop", "duration_seconds": 15},
            task_id="test-music-token-limit",
        )
        parsed = await _collect_infer(eng, req)
        err = [f for f in parsed if f.get("stage") == "error"]
        assert err
        assert err[-1]["error"]["type"] == "invalid_inputs"
        assert "token" in err[-1]["error"]["message"]

    @pytest.mark.asyncio
    async def test_infer_scheme_switch_reloads_wrapper(
        self, tmp_path: Path, monkeypatch,
    ):
        import engines.minimax_music3_7b3e9d21.engine as engine_mod

        monkeypatch.setattr(engine_mod, "save_audio", _fake_save_audio)
        wrapper = _make_mock_wrapper(loaded=True, scheme="full")
        eng = _make_engine(tmp_path, wrapper=wrapper)

        req = InferRequest(
            variant="MiniMax/MiniMax-Music3",
            inputs={
                "lyrics": "hi", "style_prompt": "pop",
                "duration_seconds": 15, "scheme": "balanced",
            },
            task_id="test-music-scheme",
        )
        parsed = await _collect_infer(eng, req)
        wrapper.load.assert_called()
        last_load = wrapper.load.call_args
        assert last_load.args[3] == "balanced"
        completed = [f for f in parsed if f.get("stage") == "completed"]
        assert completed
        assert "scheme" in completed[-1]["result"]

    @pytest.mark.asyncio
    async def test_infer_lowvram_duration_limit(self, tmp_path: Path):
        wrapper = _make_mock_wrapper(loaded=True, scheme="lowvram")
        eng = _make_engine(tmp_path, wrapper=wrapper)

        req = InferRequest(
            variant="MiniMax/MiniMax-Music3",
            inputs={
                "lyrics": "hi", "style_prompt": "pop",
                "duration_seconds": 200,
            },
            task_id="test-music-lowvram-limit",
        )
        parsed = await _collect_infer(eng, req)
        err = [f for f in parsed if f.get("stage") == "error"]
        assert err
        assert err[-1]["error"]["type"] == "invalid_inputs"
        assert "档" in err[-1]["error"]["message"]

    @pytest.mark.asyncio
    async def test_infer_generation_failure(self, tmp_path: Path):
        wrapper = _make_mock_wrapper(loaded=True)
        wrapper.generate.side_effect = RuntimeError("CUDA out of memory")
        eng = _make_engine(tmp_path, wrapper=wrapper)

        req = InferRequest(
            variant="MiniMax/MiniMax-Music3",
            inputs={"lyrics": "hi", "style_prompt": "pop", "duration_seconds": 15},
            task_id="test-music-fail",
        )
        parsed = await _collect_infer(eng, req)
        err = [f for f in parsed if f.get("stage") == "error"]
        assert err
        assert err[-1]["error"]["type"] == "infer_failed"

    @pytest.mark.asyncio
    async def test_infer_when_wrapper_not_loaded(self, tmp_path: Path):
        wrapper = _make_mock_wrapper(loaded=False)
        wrapper.load.side_effect = RuntimeError("no model")
        eng = _make_engine(tmp_path, wrapper=wrapper)

        req = InferRequest(
            variant="MiniMax/MiniMax-Music3",
            inputs={"lyrics": "hi", "style_prompt": "pop", "duration_seconds": 15},
            task_id="test-music-not-loaded",
        )
        parsed = await _collect_infer(eng, req)
        err = [f for f in parsed if f.get("stage") == "error"]
        assert err


class TestStatusImpl:
    @pytest.mark.asyncio
    async def test_status_returns_extra(self, tmp_path: Path):
        eng = _make_engine(tmp_path, wrapper=_make_mock_wrapper(loaded=False, scheme="full"))

        r = await eng._status_impl()

        assert r.state in ("idle", "ready", "error")
        assert r.vram_used == "0MB"
        assert r.loaded_loras == []
        assert r.extra["sample_rate"] == 44100
        assert r.extra["is_loaded"] is False
        assert r.extra["default_variant"] == "MiniMax/MiniMax-Music3"
        assert r.extra["default_scheme"] == "full"
        assert r.extra["max_duration_seconds"] == 300

    @pytest.mark.asyncio
    async def test_status_when_loaded_reports_scheme(self, tmp_path: Path):
        wrapper = _make_mock_wrapper(loaded=True, scheme="balanced")
        wrapper.get_vram_used.return_value = 15000
        eng = _make_engine(tmp_path, wrapper=wrapper)
        eng._loaded_variant = "MiniMax/MiniMax-Music3"

        r = await eng._status_impl()

        assert r.loaded_variant == "MiniMax/MiniMax-Music3"
        assert r.vram_used == "15000MB"
        assert r.extra["is_loaded"] is True
        assert r.extra["scheme"] == "balanced"


class TestLoraImpl:
    @pytest.mark.asyncio
    async def test_load_lora_501(self, tmp_path: Path):
        from fastapi import HTTPException

        eng = _make_engine(tmp_path)
        with pytest.raises(HTTPException) as exc:
            await eng._load_lora_impl("x", 1.0)
        assert exc.value.status_code == 501

    @pytest.mark.asyncio
    async def test_unload_lora_501(self, tmp_path: Path):
        from fastapi import HTTPException

        eng = _make_engine(tmp_path)
        with pytest.raises(HTTPException) as exc:
            await eng._unload_lora_impl("x")
        assert exc.value.status_code == 501
