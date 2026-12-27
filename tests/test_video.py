"""CPU end-to-end coverage using tiny checkpoint layouts from the pinned Core tests."""

import json
import wave
from dataclasses import replace
from hashlib import sha256
from math import prod
from pathlib import Path
from unittest.mock import patch

import av
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from torch import Tensor

from infeream.api import (
    ArtifactPublicationFailure,
    InvalidRequest,
    VideoRequest,
    execute_video,
    plan_video,
)
from infeream.cli import main
from infeream.module.codecs.audio import AudioCodecConfig, AudioVAEDecoder

_HIDDEN = 12
_INNER = 96
_FFN = 24
_TEXT = 5
_CURVE = 4


def _write_denoiser(path: Path, *, bf16: bool = False) -> None:
    rng = torch.Generator().manual_seed(259)

    def rand(*shape: int) -> Tensor:
        return torch.randn(shape, generator=rng) * 0.2

    weights = {
        "adaln_t_table": rand(3, _CURVE),
        "rope.inv_freq": torch.linspace(0.12, 0.94, 16),
    }
    for name, rows, cols in (
        ("condition_proj", _HIDDEN, _TEXT),
        ("video_patch_proj", _HIDDEN, 96),
        ("audio_patch_proj", _HIDDEN, 32),
        ("final_layer.video_out", 96, _HIDDEN),
        ("final_layer.audio_out", 32, _HIDDEN),
    ):
        weights[f"{name}.weight"] = rand(rows, cols)
        weights[f"{name}.bias"] = rand(rows)

    # Put block 1 first on disk to distinguish physical and execution order.
    for layer in (1, 0):
        prefix = f"blocks.{layer}."
        for name, shape in (
            ("norm1.weight", (_HIDDEN,)),
            ("attn.qkv_proj.weight", (3 * _INNER, _HIDDEN)),
            ("attn.out_proj.weight", (_HIDDEN, _INNER)),
            ("mlp.fc1.weight", (2 * _FFN, _HIDDEN)),
            ("mlp.fc2.weight", (_HIDDEN, _FFN)),
            ("norm2.weight", (_HIDDEN,)),
            ("attn.q_norm.weight", (96,)),
            ("attn.k_norm.weight", (96,)),
            ("adaln_proj.linear.weight", (18 * _HIDDEN, _CURVE)),
            ("adaln_proj.linear.bias", (18 * _HIDDEN,)),
        ):
            weights[prefix + name] = rand(*shape)
            if "norm" in name:
                weights[prefix + name] += 1.0

    # The streaming reader requires projections in execution order within a block.
    header = {}
    payload = bytearray()
    for name, tensor in weights.items():
        start = len(payload)
        reduced = bf16 and name not in ("rope.inv_freq", "adaln_t_table")
        if reduced:
            tensor = tensor.bfloat16().view(torch.int16)
        payload.extend(tensor.numpy().tobytes())
        header[name] = {
            "dtype": "BF16" if reduced else "F32",
            "shape": list(tensor.shape),
            "data_offsets": [start, len(payload)],
        }
    metadata = json.dumps(header).encode()
    metadata += b" " * (-len(metadata) % 8)
    path.write_bytes(len(metadata).to_bytes(8, "little") + metadata + payload)


_SEED = 43719
_ENCODER_WIDTHS = (32, 64, 64, 64, 64, 64)


def _stock_weights(head_dim: int, *, encoder: bool) -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(_SEED)
    state: dict[str, Tensor] = {}

    def add(name: str, *shape: int, scale: float = 0.08, center: float = 0.0) -> None:
        state[name] = (torch.randn(shape, generator=generator) * scale + center).half()

    def affine(name: str, out: int, *inputs: int, scale: float = 0.08) -> None:
        add(f"{name}.weight", out, *inputs, scale=scale)
        add(f"{name}.bias", out)

    def norm(name: str, width: int) -> None:
        add(f"{name}.weight", width, center=1)
        add(f"{name}.bias", width)

    width = 2 * head_dim
    affine("post_quant_conv", 24, 24, 1, 1, 1)
    affine("decoder.x_embedder", width, 24)
    add("decoder.mask_token", 1, 1, width, center=20)
    add("decoder.register_tokens", 1, 4, width)
    for i in range(2):
        name = f"decoder.transformer_blocks.{i}"
        for residual in (1, 2):
            add(f"{name}.scale{residual}", width, center=0.7)
            add(f"{name}.norm{residual}.weight", width, center=1)
        affine(f"{name}.attn.to_qkv", 3 * width, width)
        affine(f"{name}.attn.to_out", width, width)
        affine(f"{name}.ff.w1", 8 * width, width)
        affine(f"{name}.ff.w2", width, 4 * width)
    norm("decoder.norm_out", width)
    affine("decoder.proj_out", 3 * 4 * 16 * 16, width)
    if encoder:
        prev = _ENCODER_WIDTHS[0]
        affine("encoder.conv_in", prev, 3, 3, 3, 3)
        for i, channels in enumerate(_ENCODER_WIDTHS):
            level = f"encoder.down.{i}"
            for j in range(2):
                block = f"{level}.block.{j}"
                norm(f"{block}.norm1", prev)
                norm(f"{block}.norm2", channels)
                affine(f"{block}.conv1", channels, prev, 3, 3, 3, scale=0.02)
                affine(f"{block}.conv2", channels, channels, 3, 3, 3, scale=0.02)
                if prev != channels:
                    affine(f"{block}.nin_shortcut", channels, prev, 1, 1, 1)
                prev = channels
            if i < 4:
                affine(
                    f"{level}.downsample.conv", channels, channels, 3, 3, 3, scale=0.02
                )
        norm("encoder.norm_out", prev)
        affine("encoder.conv_out", 48, prev, 3, 3, 3, scale=0.02)
        affine("quant_conv", 48, 48, 1, 1, 1)
        state["latents_mean"] = torch.linspace(-0.5, 0.5, 24)
        state["latents_std"] = torch.linspace(0.5, 1.5, 24)
    return state


@pytest.fixture(scope="module")
def audio_vae(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("audio") / "codec.safetensors"
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(123)
        decoder = AudioVAEDecoder(AudioCodecConfig(latent_dim=16, decoder_dim=128))
        decoder.latents_mean.uniform_(-0.5, 0.5)
        decoder.latents_std.uniform_(0.5, 2)
        for name, param in decoder.named_parameters():
            if name.endswith((".alpha", ".beta")):
                param.uniform_(-0.4, 0.4)
        save_file(decoder.state_dict(), path)
    return path


@pytest.fixture(scope="module")
def assets(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pack = tmp_path_factory.mktemp("video")
    _write_denoiser(pack / "dit.safetensors")
    save_file(_stock_weights(64, encoder=True), pack / "vae.safetensors")
    for directory in ("image/tokenizer", "image/text_encoder", "text"):
        (pack / directory).mkdir(parents=True)
    (pack / "text/qwen3vl_32b_minimax_h3-Q4_K_M.gguf").touch()
    (pack / "image/text_encoder/config.json").write_text(
        json.dumps({"text_config": {"hidden_size": _TEXT}})
    )
    tokenizer = Tokenizer(models.WordLevel({"moving": 0, "clouds": 1}))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(pack / "image/tokenizer/tokenizer.json"))
    return pack


def video_args(assets: Path, tmp_path: Path) -> list[str]:
    return [
        "video",
        "--json",
        f"--checkpoint={assets / 'dit.safetensors'}",
        f"--output-dir={tmp_path / 'frames'}",
        "--device=cpu",
        "--prompt=moving clouds",
        f"--text-encoder-pack={assets}",
        f"--vae-checkpoint={assets / 'vae.safetensors'}",
    ]


@pytest.mark.parametrize("missing", ["prompt", "text_encoder_pack", "vae_checkpoint"])
def test_no_synthetic_video_defaults(tmp_path, missing):
    options = {
        "prompt": "clouds",
        "text_encoder_pack": tmp_path,
        "vae_checkpoint": tmp_path / "vae",
    }
    del options[missing]
    with pytest.raises(InvalidRequest):
        VideoRequest(tmp_path / "model", tmp_path / "frames", **options)
    args = video_args(tmp_path, tmp_path)
    flag = "--" + missing.replace("_", "-") + "="
    for plan_only in ([], ["--plan-only"]):
        with pytest.raises(SystemExit) as exc:
            main([arg for arg in args if not arg.startswith(flag)] + plan_only)
        assert exc.value.code == 2
    assert not (tmp_path / "frames").exists()


def test_video_cpu_publication(assets, audio_vae, tmp_path, capsys, monkeypatch):
    wav = tmp_path / "audio.wav"
    mp4 = tmp_path / "clip.mp4"
    args = video_args(assets, tmp_path) + [
        f"--audio-vae-checkpoint={audio_vae}",
        f"--output-wav={wav}",
        f"--output-mp4={mp4}",
    ]
    monkeypatch.setattr("shutil.which", lambda _: None)  # Exercise PyAV without ffmpeg.
    with patch("torch.cuda._lazy_init", side_effect=AssertionError("CUDA initialized")):
        main([*args, "--plan-only"])
        plan = json.loads(capsys.readouterr().out)
        assert not list(tmp_path.iterdir())
        assert "audio" in {row["phase"] for row in plan["envelopes"]}
        with (
            patch("infeream.quant.gguf.weights.GGUFWeights"),
            patch("infeream.workflows.h3_image.text.Q4TextEncoder") as encoder,
        ):
            encoder.return_value.return_value = torch.ones(1, 2, _TEXT)
            main(args)
            assert encoder.return_value.call_args.args[0].tolist() == [[0, 1]]
    result = json.loads(capsys.readouterr().out)
    assert result["plan"] == plan
    assert result["frame_count"] == 5
    for index, digest in enumerate(result["frame_sha256s"]):
        frame = tmp_path / "frames" / f"frame_{index:06d}.png"
        assert sha256(frame.read_bytes()).hexdigest() == digest
        with Image.open(frame) as pixels:
            assert pixels.size == (32, 32) and pixels.mode == "RGB"
    assert sha256(wav.read_bytes()).hexdigest() == result["audio_wav_sha256"]
    with wave.open(str(wav)) as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getnframes()) == (
            32000,
            2,
            6400,
        )
    with av.open(str(mp4)) as clip:
        assert clip.streams.audio and len(list(clip.decode(video=0))) == 5
    main([*video_args(assets, tmp_path), "--plan-only", f"--reference-video={mp4}"])
    assert json.loads(capsys.readouterr().out)["tokens"] > plan["tokens"]


def test_video_conditioning_and_revalidation(assets, tmp_path):
    key = tmp_path / "key.png"
    Image.new("RGB", (32, 32)).save(key)
    request = VideoRequest(
        assets / "dit.safetensors",
        tmp_path / "frames",
        prompt="clouds",
        text_encoder_pack=assets,
        vae_checkpoint=assets / "vae.safetensors",
    )
    plan = plan_video(request)
    assert plan_video(replace(request, keyframe=key)).tokens > plan.tokens
    assert plan_video(replace(request, reference_images=(key,))).tokens > plan.tokens
    with pytest.raises(InvalidRequest, match="Ref2VA"):
        plan_video(replace(request, keyframe=key, reference_images=(key,)))
    with pytest.raises(InvalidRequest, match="changed"):
        execute_video(replace(plan, tokens=0))
    with pytest.raises(InvalidRequest):
        plan_video(replace(request, host_bytes=1))
    assert not request.output_dir.exists()


def test_video_storage_and_host_slots(assets, tmp_path, capsys):
    args = [*video_args(assets, tmp_path), "--plan-only", "--host-weight-slots", "1"]
    main(args)
    assert json.loads(capsys.readouterr().out)["request"]["host_weight_slots"] == 1
    for precision in ("pruned-int8", "pruned-bf16"):
        with pytest.raises(SystemExit) as rejected:
            main([*args, "--precision", precision])
        assert rejected.value.code == 2
        assert "projections do not match" in capsys.readouterr().err

    bf16 = tmp_path / "model.safetensors"
    _write_denoiser(bf16, bf16=True)
    main(
        [
            *args,
            f"--checkpoint={bf16}",
            "--precision",
            "pruned-bf16",
            "--dtype",
            "bfloat16",
        ]
    )
    assert json.loads(capsys.readouterr().out)["request"]["precision"] == "pruned-bf16"


def test_community_video_schedule_ignores_research_controls(
    assets, tmp_path, monkeypatch
):
    import infeream.api
    from infeream.workflows.h3_video import request, sampler

    for module in (infeream.api, sampler, request):
        assert not hasattr(module, "research_video_overrides")
        assert not hasattr(module, "active_research_video_overrides")

    checkpoint = tmp_path / "bf16.safetensors"
    _write_denoiser(checkpoint, bf16=True)
    spec = VideoRequest(
        checkpoint,
        tmp_path / "frames",
        prompt="moving clouds",
        text_encoder_pack=assets,
        vae_checkpoint=assets / "vae.safetensors",
        device="cuda",
        dtype="bfloat16",
        device_bytes=1 << 30,
        host_weight_slots=1,
    )
    monkeypatch.delenv("INFEREAM_SM89_R1", raising=False)
    monkeypatch.delenv("INFEREAM_SM89_R3", raising=False)
    with patch("torch.cuda._lazy_init", side_effect=AssertionError("CUDA initialized")):
        baseline = plan_video(spec)
        assert baseline.scheduling_policy == "greedy"
        assert baseline.resident_vram_blocks == 2
        assert baseline.resident_attention_bytes == 0
        assert not baseline.persistent_weight_reader
        assert plan_video(replace(spec, device_bytes=None)).resident_vram_blocks == 0
        for hint, reader in (("1073741824", "1"), ("invalid", "invalid")):
            monkeypatch.setenv("INFEREAM_SM89_R1", hint)
            monkeypatch.setenv("INFEREAM_SM89_R3", reader)
            assert plan_video(spec) == baseline


def test_frame_replacement_and_publication_failure(
    assets: Path, tmp_path: Path
) -> None:
    directory = tmp_path / "frames"
    request = VideoRequest(
        assets / "dit.safetensors",
        directory,
        prompt="moving clouds",
        text_encoder_pack=assets,
        vae_checkpoint=assets / "vae.safetensors",
    )
    alias = tmp_path / "alias.gif"
    alias.hardlink_to(assets / "image/tokenizer/tokenizer.json")
    for path in (alias, directory / "frame_000000.png"):
        with pytest.raises(InvalidRequest, match="distinct"):
            plan_video(replace(request, preview_gif=path))

    install = Path.replace

    def fail_second(path: Path, target: Path) -> Path:
        if target == directory / "frame_000001.png":
            raise PermissionError("second frame denied")
        return install(path, target)

    with (
        patch("infeream.quant.gguf.weights.GGUFWeights"),
        patch("infeream.workflows.h3_image.text.Q4TextEncoder") as encoder,
    ):
        encoder.return_value.return_value = torch.ones(1, 2, _TEXT)
        execute_video(plan_video(request))
        notes = directory / "frame_notes.png"
        notes.write_bytes(b"keep")
        previous = {p: p.read_bytes() for p in directory.iterdir()}
        with (
            patch.object(Path, "replace", fail_second),
            pytest.raises(ArtifactPublicationFailure, match="second frame") as error,
        ):
            execute_video(plan_video(replace(request, seed=42)))
        assert isinstance(error.value.__cause__, PermissionError)
        assert {p: p.read_bytes() for p in directory.iterdir()} == previous
        result = execute_video(plan_video(replace(request, frames=1)))
        first = directory / "frame_000000.png"
        assert set(directory.iterdir()) == {first, notes}
        assert notes.read_bytes() == b"keep"
        assert sha256(first.read_bytes()).hexdigest() == result.frame_sha256s[0]


def _write_convrot_header(path: Path) -> None:
    """Sparse full-width INT8 fixture. Only the header and ConvRot metadata use disk."""
    hidden, inner, ffn = 5376, 7168, 14336
    metadata = b'{"convrot":true,"convrot_groupsize":256}'
    header = {}
    offset = 0

    def add(name: str, dtype: str, *shape: int) -> None:
        nonlocal offset
        end = offset + prod(shape) * {"I8": 1, "U8": 1, "BF16": 2, "F32": 4}[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        offset = end

    add("adaln_t_table", "F32", 1025, 8)
    add("rope.inv_freq", "F32", 16)
    add("final_layer.norm.weight", "BF16", hidden)
    for name, rows, cols in (
        ("condition_proj", hidden, _TEXT),
        ("video_patch_proj", hidden, 96),
        ("audio_patch_proj", hidden, 32),
        ("final_layer.video_out", 96, hidden),
        ("final_layer.audio_out", 32, hidden),
        ("final_layer.adaln_proj.linear", 2 * hidden, 8),
    ):
        add(name + ".weight", "BF16", rows, cols)
        add(name + ".bias", "BF16", rows)
    projections = []
    for layer in range(4):
        prefix = f"blocks.{layer}."
        for name, rows, cols in (
            ("attn.qkv_proj", 3 * inner, hidden),
            ("attn.out_proj", hidden, inner),
            ("mlp.fc1", 2 * ffn, hidden),
            ("mlp.fc2", hidden, ffn),
        ):
            add(prefix + name + ".weight", "I8", rows, cols)
            add(prefix + name + ".weight_scale", "F32", rows, 1)
            projections.append(prefix + name)
        for name in ("norm1", "norm2", "attn.q_norm", "attn.k_norm"):
            add(
                prefix + name + ".weight",
                "BF16",
                128 if name.startswith("attn") else hidden,
            )
        add(prefix + "adaln_proj.linear.weight", "BF16", 18 * hidden, 8)
        add(prefix + "adaln_proj.linear.bias", "BF16", 18 * hidden)
    payload = offset
    for name in projections:
        add(name + ".comfy_quant", "U8", len(metadata))
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as target:
        target.write(len(raw).to_bytes(8, "little") + raw)
        target.seek(8 + len(raw) + payload)
        target.write(metadata * len(projections))


def test_greedy_streamed_qkv_admission(
    assets: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "int8.safetensors"
    _write_convrot_header(checkpoint)
    spec = VideoRequest(
        checkpoint,
        tmp_path / "frames",
        1280,
        704,
        39,
        steps=4,
        prompt=" ".join(["clouds"] * 27),
        text_encoder_pack=assets,
        vae_checkpoint=assets / "vae.safetensors",
        device="cuda",
        dtype="bfloat16",
        precision="pruned-int8",
        max_bytes=12 << 30,
        attention_mode="sparse_stream_kv",
    )
    with patch("torch.cuda._lazy_init", side_effect=AssertionError("CUDA initialized")):
        plan = plan_video(spec)
        assert plan.stream_qkv and plan.persistent_weight_reader
        assert plan.host_weight_slots == 3 and plan.resident_max_heads == 28
        assert plan.scheduling_policy == "greedy" and plan.resident_vram_blocks == 0
        sampling = next(row for row in plan.envelopes if row.phase == "sampling")
        assert plan.resident_attention_bytes == sampling.device_bytes
        monkeypatch.setenv("INFEREAM_SM89_R1", "invalid")
        monkeypatch.setenv("INFEREAM_SM89_R3", "0")
        assert plan_video(spec) == plan
        for changed in (
            replace(plan, stream_qkv=False),
            replace(plan, host_weight_slots=2),
        ):
            with pytest.raises(InvalidRequest, match="plan changed"):
                execute_video(changed)
        cached = plan_video(replace(spec, device_bytes=4 << 30))
        assert cached.stream_qkv and cached.resident_vram_blocks == 3
        assert cached.scheduling_policy == "greedy" and not cached.resident_host_blocks
        for modified in (
            replace(spec, device_bytes=sampling.device_bytes - 1),
            replace(spec, max_bytes=plan.sampling_bytes - 1),
            replace(spec, attention_mode="stream_kv"),
            replace(spec, host_weight_slots=1),
        ):
            fallback = plan_video(modified)
            assert not fallback.stream_qkv and not fallback.persistent_weight_reader
            assert fallback.host_weight_slots == modified.host_weight_slots
            assert fallback.resident_attention_bytes == 0
