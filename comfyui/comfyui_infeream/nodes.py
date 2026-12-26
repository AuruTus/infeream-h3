"""ComfyUI IMAGE input and output for one installed Infeream H3 request."""

import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from comfyui_infeream.config import RuntimeConfig
from comfyui_infeream.process import invoke
from comfyui_infeream.references import write_images
from comfyui_infeream.settings import RuntimeSettings, lora_arguments, optional_controls


def _catalog() -> dict:
    config = RuntimeConfig.from_environment()
    return _read_catalog(config, config.cli.stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _read_catalog(config: RuntimeConfig, _installed_at: int) -> dict:
    # ComfyUI asks for INPUT_TYPES repeatedly when listing and validating nodes.
    with TemporaryDirectory(prefix="infeream-catalog-") as temporary:
        report = invoke(config, ["capabilities"], Path(temporary))
    tasks = report.get("tasks")
    if not isinstance(tasks, dict):
        raise TypeError("The installed H3 CLI omitted its task capability catalog.")
    # Only the legacy FC1 and decoder widgets describe GGUF profiles.
    for options in tasks.values():
        if profiles := options.get("profiles"):
            for key in ("precisions", "decoders"):
                options[key] = list(
                    dict.fromkeys(
                        value
                        for name in options["denoisers"]
                        if name in ("q4", "q8")
                        for value in profiles[name][key]
                    )
                )
    return tasks


def _geometry_inputs() -> dict[str, tuple]:
    return {
        "prompt": ("STRING", {"multiline": True}),
        "seed": (
            "INT",
            {
                "default": 31001,
                "min": 0,
                "max": 0xFFFFFFFF,
                "control_after_generate": True,
            },
        ),
        "resolution_mode": (["explicit", "megapixels"],),
        "width": ("INT", {"default": 1280, "min": 32, "step": 32}),
        "height": ("INT", {"default": 960, "min": 32, "step": 32}),
        "megapixels": ("FLOAT", {"default": 2.76, "min": 0.001, "step": 0.01}),
        "aspect_ratio": (
            "FLOAT",
            {
                "default": 1.333333,
                "min": 0.001,
                "step": 0.01,
                "tooltip": "Width / height for megapixel text generation. Editing uses the source image.",
            },
        ),
    }


class _H3Outputs:
    CATEGORY = "image/infeream"
    FUNCTION = "render"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "runtime_report")


def _check_receipt(config: RuntimeConfig, selected: dict, work: Path) -> dict:
    request = selected["request"]
    policy = selected["selected_policy"]
    reference = request.get("reference_image")
    precision = policy["fc1_precision"] if reference else policy["dit_dtype"]
    args = [
        "capabilities",
        "--task",
        "reference_edit" if reference else "text_to_image",
        "--pack",
        request["pack"],
        f"--prompt={request['prompt']}",
        "--seed",
        str(request["seed"]),
        "--denoiser",
        request["denoiser"],
        "--precision",
        precision,
        "--decoder",
        policy["decoder"],
        "--width",
        str(request["width"]),
        "--height",
        str(request["height"]),
        "--device",
        policy["device"],
        "--allocator-cap-mib",
        str(selected["budget"]["allocator_cap_mib"]),
        "--qualification-receipt",
        str(config.qualification_receipt),
        f"--device-profile={config.device_profile}",
    ]
    if reference:
        args += ["--reference-image", reference]
    checked = invoke(config, args, work)
    if not checked["supported"] or checked["admission"] == "rejected":
        raise ValueError(
            "H3 rejected the resolved profile: " + ", ".join(checked["reasons"])
        )
    return checked


def _render(
    prompt: str,
    seed: int,
    resolution_mode: str,
    width: int,
    height: int,
    megapixels: float,
    aspect_ratio: float,
    denoiser: str,
    reference_image: torch.Tensor | None = None,
    fc1_precision: str = "fp32_highest",
    decoder: str = "native",
    additional_references: torch.Tensor | None = None,
    loras: str = "",
    runtime_settings: RuntimeSettings | None = None,
) -> tuple[torch.Tensor, str]:
    config = RuntimeConfig.from_environment()
    if additional_references is not None and reference_image is None:
        raise ValueError("Connect reference_image before additional_references.")
    gguf = denoiser in ("q4", "q8")
    if resolution_mode == "explicit":
        geometry = ["--width", str(width), "--height", str(height)]
    elif resolution_mode == "megapixels":
        geometry = ["--megapixels", str(megapixels)]
        if reference_image is None:
            geometry += ["--aspect-ratio", str(aspect_ratio)]
    else:
        raise ValueError(f"Unknown resolution mode: {resolution_mode}")
    with TemporaryDirectory(prefix="infeream-comfy-") as temporary:
        work = Path(temporary)
        output = work / "result.png"
        args = [
            "--pack",
            str(config.pack),
            f"--prompt={prompt}",
            "--seed",
            str(seed),
            "--output",
            str(output),
            "--denoiser",
            denoiser,
        ]
        if gguf and reference_image is not None:
            args += ["--decoder", decoder, "--fc1-precision", fc1_precision]
        for path in write_images(work, reference_image, additional_references):
            args += ["--reference-image", str(path)]
        args += lora_arguments(config.pack, loras)
        if runtime_settings is not None:
            args += runtime_settings.arguments(video=False, gguf=gguf)
        selected = invoke(config, ["plan", *args, *geometry], work)
        request = selected.get("request")
        if not isinstance(request, dict):
            raise TypeError("The H3 plan omitted the resolved request.")
        w, h = request.get("width"), request.get("height")
        if any(type(dim) is not int or dim <= 0 for dim in (w, h)):
            raise RuntimeError("The H3 plan returned invalid output dimensions.")
        capability = selected.get("capability", {})
        if (
            capability.get("supported") is False
            or capability.get("admission") == "rejected"
        ):
            raise ValueError(
                "H3 rejected the image request: " + ", ".join(capability["reasons"])
            )
        if gguf and config.qualification_receipt is not None:
            selected["capability"] = _check_receipt(config, selected, work)
        report = invoke(
            config, ["run", *args, "--width", str(w), "--height", str(h)], work
        )
        if "capability" in selected:
            report["capability"] = selected["capability"]
        if "resolution_selection" in selected:
            report["resolution_selection"] = selected["resolution_selection"]
        with Image.open(output) as result:
            if result.format != "PNG" or result.mode != "RGB" or result.size != (w, h):
                raise RuntimeError(f"Expected an RGB PNG of size {w} × {h}.")
            pixels = np.array(result, dtype=np.uint8)
    return torch.from_numpy(pixels).to(torch.float32).div_(255).unsqueeze(
        0
    ), json.dumps(report, ensure_ascii=False)


class InfereamH3Generate(_H3Outputs):
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple]]:
        return {
            "required": {
                **_geometry_inputs(),
                "denoiser": (_catalog()["text_to_image"]["denoisers"],),
            },
            "optional": optional_controls(),
        }

    def render(
        self,
        prompt: str,
        seed: int,
        resolution_mode: str,
        width: int,
        height: int,
        megapixels: float,
        aspect_ratio: float,
        denoiser: str,
        loras: str = "",
        runtime_settings: RuntimeSettings | None = None,
    ) -> tuple[torch.Tensor, str]:
        return _render(
            prompt,
            seed,
            resolution_mode,
            width,
            height,
            megapixels,
            aspect_ratio,
            denoiser,
            loras=loras,
            runtime_settings=runtime_settings,
        )


class InfereamH3Edit(_H3Outputs):
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple]]:
        inputs = _geometry_inputs()
        del inputs["aspect_ratio"]
        options = _catalog()["reference_edit"]
        details = {
            "tooltip": "GGUF only. The CLI checks support and static memory admission for this combination. A reviewed receipt and device profile verify numerical qualification for the exact fixture in runtime_report."
        }
        return {
            "required": {
                "reference_image": ("IMAGE",),
                **inputs,
                "denoiser": (
                    options["denoisers"],
                    {
                        "tooltip": "Q8 editing quality is pending review. In the 1920 × 1440 teapot fixture, Q8 also recolored a separate tabletop object."
                    },
                ),
                "fc1_precision": (options["precisions"], details),
                "decoder": (
                    options["decoders"],
                    {
                        "tooltip": "GGUF only. Native and legacy-v1 use standard assembly. Quintic-v1 uses the historical 512 × 512 assembly. Quintic-v2 also supports rectangular targets and uses v1 at 512 × 512."
                    },
                ),
            },
            "optional": {"additional_references": ("IMAGE",), **optional_controls()},
        }

    def render(
        self,
        reference_image: torch.Tensor,
        prompt: str,
        seed: int,
        resolution_mode: str,
        width: int,
        height: int,
        megapixels: float,
        denoiser: str,
        fc1_precision: str,
        decoder: str,
        additional_references: torch.Tensor | None = None,
        loras: str = "",
        runtime_settings: RuntimeSettings | None = None,
    ) -> tuple[torch.Tensor, str]:
        return _render(
            prompt,
            seed,
            resolution_mode,
            width,
            height,
            megapixels,
            1.0,
            denoiser,
            reference_image,
            fc1_precision,
            decoder,
            additional_references,
            loras,
            runtime_settings,
        )


class InfereamH3(_H3Outputs):
    """Original saved workflow inputs and widget order."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple]]:
        catalog = _catalog()
        edit = catalog["reference_edit"]
        return {
            "required": {
                **_geometry_inputs(),
                "denoiser": (catalog["text_to_image"]["denoisers"],),
            },
            "optional": {
                "reference_image": ("IMAGE",),
                "fc1_precision": (
                    edit["precisions"],
                    {"advanced": True, "tooltip": "GGUF edits only."},
                ),
                "decoder": (
                    edit["decoders"],
                    {"advanced": True, "tooltip": "GGUF edits only."},
                ),
                "additional_references": ("IMAGE",),
                **optional_controls(),
            },
        }

    render = staticmethod(_render)
