"""Plan, execute, verify and publish one isolated audiovisual request."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import torch
from PIL import Image

from comfyui_infeream.config import RuntimeConfig
from comfyui_infeream.media import (
    MAX_AUDIO_SAMPLES,
    load_audio,
    stage_video,
    verify_video,
)
from comfyui_infeream.process import check_interrupt, invoke
from comfyui_infeream.references import rgb8, write_images
from comfyui_infeream.settings import RuntimeSettings, lora_arguments, optional_controls


def _checkpoint(pack: Path, name: str, label: str) -> str:
    path = pack / name.strip()
    if not path.is_file():
        raise ValueError(f"Missing {label} checkpoint: {path}")
    return str(path)


def _verify_request(plan: dict, expected: dict) -> None:
    request = plan.get("request")
    if not isinstance(request, dict) or any(
        request.get(key) != value for key, value in expected.items()
    ):
        raise RuntimeError("H3 video plan differs from the requested inputs.")


class InfereamH3VideoGenerate:
    CATEGORY = "video/infeream"
    FUNCTION = "render"
    RETURN_TYPES = ("VIDEO", "AUDIO", "STRING")
    RETURN_NAMES = ("video", "audio", "runtime_report")
    OUTPUT_TOOLTIPS = (
        "24 fps MP4.",
        "32 kHz stereo, absent when generate_audio is off.",
        "Diagnostics and media paths.",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple]]:
        path = (
            "STRING",
            {
                "default": "",
                "tooltip": "Absolute path or path relative to the H3 pack.",
            },
        )
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True}),
                "seed": (
                    "INT",
                    {
                        "default": 2026,
                        "min": 0,
                        "max": 0xFFFFFFFF,
                        "control_after_generate": True,
                    },
                ),
                "checkpoint": path,
                "precision": (
                    ["pruned-int8", "pruned-bf16"],
                    {"tooltip": "Storage of the main denoiser projections."},
                ),
                "compute_dtype": (
                    ["bfloat16", "float16"],
                    {"tooltip": "Match the checkpoint's activation dtype."},
                ),
                "vae_checkpoint": path,
                "vae_device": (["cpu", "cuda"],),
                "vae_precision": (["fp32", "fp16", "bf16"],),
                "vae_streaming": ("BOOLEAN", {"default": False}),
                "width": ("INT", {"default": 512, "min": 32, "step": 32}),
                "height": ("INT", {"default": 320, "min": 32, "step": 32}),
                "frames": (
                    "INT",
                    {"default": 22, "min": 1, "tooltip": "1 or 5 + 17k, at 24 fps."},
                ),
                "steps": ("INT", {"default": 4, "min": 1}),
                "sigma_shift": ("FLOAT", {"default": 12.0, "min": 0.001}),
                "generate_audio": ("BOOLEAN", {"default": False}),
                "save_media": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Save MP4 and optional WAV under output/infeream. Otherwise use host temporary storage.",
                    },
                ),
            },
            "optional": {
                "audio_vae_checkpoint": path,
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "reference_images": ("IMAGE",),
                "reference_video": ("VIDEO",),
                "additional_video": ("VIDEO",),
                "max_mib": (
                    "INT",
                    {
                        "default": 32768,
                        "min": 1,
                        "advanced": True,
                        "tooltip": "Total logical tensor budget in MiB.",
                    },
                ),
                **optional_controls(),
            },
        }

    def render(
        self,
        prompt: str,
        seed: int,
        checkpoint: str,
        precision: str,
        compute_dtype: str,
        vae_checkpoint: str,
        vae_device: str,
        vae_precision: str,
        vae_streaming: bool,
        width: int,
        height: int,
        frames: int,
        steps: int,
        sigma_shift: float,
        generate_audio: bool,
        save_media: bool,
        audio_vae_checkpoint: str = "",
        first_frame: torch.Tensor | None = None,
        last_frame: torch.Tensor | None = None,
        reference_images: torch.Tensor | None = None,
        reference_video: Any = None,
        additional_video: Any = None,
        max_mib: int = 32768,
        loras: str = "",
        runtime_settings: RuntimeSettings | None = None,
    ) -> tuple[Any, dict[str, Any] | None, str]:
        config = RuntimeConfig.from_environment()
        pack = config.pack
        options = {
            "checkpoint": _checkpoint(pack, checkpoint, "video"),
            "vae_checkpoint": _checkpoint(pack, vae_checkpoint, "video VAE"),
            "text_encoder_pack": str(pack),
            "precision": precision,
            "dtype": compute_dtype,
            "device": "cuda",
            "vae_device": vae_device,
            "vae_dtype": vae_precision,
            "width": width,
            "height": height,
            "frames": frames,
            "seed": seed,
            "steps": steps,
            "sigma_shift": sigma_shift,
            "max_bytes": max_mib << 20,
        }
        samples = round(frames / 24 * 40) * 800
        if generate_audio:
            if not 0 < samples <= MAX_AUDIO_SAMPLES:
                raise ValueError("Generated audio is limited to ten minutes.")
            options["audio_vae_checkpoint"] = _checkpoint(
                pack, audio_vae_checkpoint, "audio VAE"
            )
        import folder_paths  # ty: ignore[import-not-found]
        from comfy_api.latest import InputImpl  # ty: ignore[import-not-found]

        root = (
            Path(
                folder_paths.get_output_directory()
                if save_media
                else folder_paths.get_temp_directory()
            ).absolute()
            / "infeream"
        )
        root.mkdir(parents=True, exist_ok=True)
        destination = root / uuid4().hex
        with TemporaryDirectory(prefix=".request-", dir=root) as temporary:
            work = Path(temporary)
            media = work / "media"
            media.mkdir()
            directory = work / "frames"
            mp4, wav = media / "video.mp4", media / "audio.wav"
            options.update(output_dir=str(directory), output_mp4=str(mp4))
            if generate_audio:
                options["output_wav"] = str(wav)
            for name, frame in (
                ("keyframe", first_frame),
                ("last_keyframe", last_frame),
            ):
                if frame is not None:
                    path = work / f"{name}.png"
                    Image.fromarray(rgb8(frame)).save(path)
                    options[name] = str(path)
            images = write_images(work, reference_images)
            videos = []
            for clip in (reference_video, additional_video):
                if clip is not None:
                    path = work / f"clip_{len(videos)}.mkv"
                    stage_video(clip, path)
                    videos.append(path)
            args = ["video", f"--prompt={prompt}"]
            for key, value in options.items():
                args.extend(["--" + key.replace("_", "-"), str(value)])
            if vae_streaming:
                args.append("--vae-streaming")
            for kind, paths in (("image", images), ("video", videos)):
                for path in paths:
                    args.extend([f"--reference-{kind}", str(path)])
            args += lora_arguments(pack, loras)
            if runtime_settings is not None:
                args += runtime_settings.arguments(video=True)
            expected = dict(
                options,
                prompt=prompt,
                vae_streaming=vae_streaming,
                reference_images=list(map(str, images)),
                reference_videos=list(map(str, videos)),
            )
            plan = invoke(config, [*args, "--plan-only"], work)
            _verify_request(plan, expected)
            report = invoke(config, args, work)
            _verify_request(report["plan"], plan["request"])
            verify_video(report, directory, mp4, width, height, frames, generate_audio)
            audio = (
                load_audio(wav, report["audio_wav_sha256"], samples)
                if generate_audio
                else None
            )
            video_path = str(destination / mp4.name)
            report["media"] = {
                "mp4": video_path,
                "wav": str(destination / wav.name) if generate_audio else None,
            }
            result = (
                InputImpl.VideoFromFile(video_path),
                audio,
                json.dumps(report, ensure_ascii=False),
            )
            check_interrupt()
            media.rename(destination)
            return result
