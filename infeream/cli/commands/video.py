"""Parse H3 video requests and present plans and PNG receipts."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from infeream.api import VideoRequest, execute_video, plan_video
from infeream.cli.commands.request import parse_lora


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.description = "Use a compact or native ComfyUI H3 denoiser with a prompt and optional keyframe or Ref2VA reference conditioning."
    parser.add_argument(
        "--lora",
        action="append",
        metavar="PATH[:STRENGTH]",
        help="Stack a linear video LoRA (repeatable, default strength 1.0)",
    )
    for kind in ("image", "video"):
        parser.add_argument(
            f"--reference-{kind}",
            dest=f"reference_{kind}s",
            action="append",
            type=Path,
            metavar="PATH",
            help=f"Ref2VA {kind} reference (repeatable, requires full --vae-checkpoint)"
            + ("; first 1, 5 or 22 frames, visual only" if kind == "video" else ""),
        )
    parser.add_argument(
        "--precision",
        choices=("pruned-int8", "pruned-bf16"),
        help="Require this storage precision for the main block projections. Compute dtype is independent.",
    )
    parser.add_argument(
        "--host-weight-slots",
        type=int,
        default=VideoRequest.host_weight_slots,
        help="Host staging slots for streamed video weights",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--vae-checkpoint",
        type=Path,
        required=True,
        help="Stock FP16 H3 Video VAE Safetensors file",
    )
    parser.add_argument(
        "--prompt",
        required=True,
        help="Qwen3-VL prompt",
    )
    parser.add_argument(
        "--text-encoder-pack",
        type=Path,
        required=True,
        help="Local H3 image pack with tokenizer and Q4 Qwen3-VL weights",
    )
    parser.add_argument(
        "--keyframe",
        type=Path,
        help="Center-cropped first frame (requires a full --vae-checkpoint)",
    )
    parser.add_argument(
        "--last-keyframe",
        type=Path,
        help="Center-cropped last frame (requires a full --vae-checkpoint)",
    )
    parser.add_argument(
        "--vae-streaming",
        action="store_true",
        help="Reload stock VAE blocks into one reusable slot per tile (requires --vae-checkpoint)",
    )
    parser.add_argument(
        "--vae-device",
        choices=("cpu", "cuda"),
        default=VideoRequest.vae_device,
        help="Stock decoder device",
    )
    parser.add_argument(
        "--vae-dtype",
        choices=("fp32", "fp16", "bf16"),
        default=VideoRequest.vae_dtype,
        help="Stock decoder compute precision",
    )
    parser.add_argument(
        "--audio-vae-checkpoint",
        type=Path,
        help="H3 stereo audio VAE Safetensors file for WAV or MP4 export",
    )
    parser.add_argument(
        "--output-wav",
        type=Path,
        help="Save 32 kHz stereo PCM (requires --audio-vae-checkpoint)",
    )
    parser.add_argument(
        "--output-mp4",
        type=Path,
        help="Export 24 fps MP4 with ffmpeg or PyAV, including sound when an audio VAE is supplied",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--preview-gif", type=Path, help="Save a looping animated GIF to this path"
    )
    parser.add_argument(
        "--frames", type=int, default=VideoRequest.frames, help="1 or 5 + 17k frames"
    )
    parser.add_argument("--height", type=int, default=VideoRequest.height)
    parser.add_argument("--width", type=int, default=VideoRequest.width)
    parser.add_argument(
        "--steps",
        type=int,
        default=VideoRequest.steps,
        help="Number of sampling steps from sigma 1 to 0",
    )
    parser.add_argument(
        "--sigma-shift",
        type=float,
        default=VideoRequest.sigma_shift,
        help="Positive flow shift (default 1.0 for linear, 12.0 for H3 video)",
    )
    parser.add_argument(
        "--audio-tokens",
        type=int,
        help="Packed stereo rows, defaults to twice round(frames × 40 / 24)",
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default=VideoRequest.device
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default=VideoRequest.dtype,
        help="Must match the first block attention output projection",
    )
    parser.add_argument(
        "--attention-mode",
        choices=("dense", "stream_kv", "sparse_3d", "sparse_stream_kv"),
        default=VideoRequest.attention_mode,
        help="Main video attention implementation (default dense)",
    )
    parser.add_argument(
        "--attention-keep-ratio",
        type=float,
        default=VideoRequest.attention_keep_ratio,
        help="Top-k fraction for sparse modes (0, 1]",
    )
    parser.add_argument(
        "--attention-q-block",
        type=int,
        default=VideoRequest.attention_q_block,
        help="Query tokens per streamed tile",
    )
    parser.add_argument(
        "--attention-kv-block",
        type=int,
        default=VideoRequest.attention_kv_block,
        help="Key/value tokens per streamed tile",
    )
    parser.add_argument(
        "--attention-dense-sigma",
        type=float,
        default=VideoRequest.attention_dense_sigma,
        help="Use dense attention at or above this sigma in sparse modes (0 disables)",
    )
    parser.add_argument(
        "--attention-dense-boundary-blocks",
        type=int,
        default=VideoRequest.attention_dense_boundary_blocks,
        help="Dense blocks at each end in sparse modes",
    )
    parser.add_argument(
        "--attention-kv-dtype",
        choices=("bf16", "fp8"),
        default=VideoRequest.attention_kv_dtype,
        help="Host KV storage for streamed modes",
    )
    for pool in ("device", "pinned", "host"):
        parser.add_argument(
            f"--{pool}-bytes", type=int, help=f"Explicit {pool} memory budget in bytes"
        )
    parser.add_argument("--seed", type=int, default=VideoRequest.seed)
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=VideoRequest.max_bytes,
        help="Logical tensor budget across host and device (default 1 GiB)",
    )
    parser.add_argument(
        "--teacache-threshold",
        type=float,
        default=VideoRequest.teacache_threshold,
        help="Approximate residual reuse below this cumulative relative change (0 disables)",
    )
    parser.add_argument(
        "--teacache-start-step",
        type=int,
        default=VideoRequest.teacache_start_step,
        help="First zero-based step eligible for reuse (final step always runs)",
    )
    parser.add_argument(
        "--teacache-max-consecutive",
        type=int,
        default=VideoRequest.teacache_max_consecutive,
        help="Maximum consecutive steps reusing a residual",
    )
    parser.add_argument(
        "--token-merge-ratio",
        type=float,
        default=VideoRequest.token_merge_ratio,
        help="Fraction of lowest-motion adjacent frame pairs to merge (0 to 0.75, 0 disables)",
    )
    parser.add_argument(
        "--token-merge-motion-threshold",
        type=float,
        default=VideoRequest.token_merge_motion_threshold,
        help="Maximum relative L1 motion for merging (0 disables the gate)",
    )
    parser.add_argument(
        "--token-merge-start-step",
        type=int,
        default=VideoRequest.token_merge_start_step,
        help="First zero-based step eligible for temporal merging",
    )
    parser.add_argument(
        "--token-merge-boundary-blocks",
        type=int,
        default=VideoRequest.token_merge_boundary_blocks,
        help="Full-resolution blocks at each end of the denoiser",
    )
    parser.add_argument(
        "--profile-ring",
        action="store_true",
        help="Collect streaming waits and CUDA event timings",
    )
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--json", action="store_true")


def command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    request = VideoRequest(
        reference_images=tuple(args.reference_images or ()),
        reference_videos=tuple(args.reference_videos or ()),
        loras=tuple(parse_lora(value) for value in args.lora or ()),
        **{
            k: v
            for k, v in vars(args).items()
            if k
            not in ("plan_only", "json", "lora", "reference_images", "reference_videos")
        },
    )
    plan = plan_video(request)
    result = None if args.plan_only else execute_video(plan)
    if args.json:
        report = {**asdict(plan), "peak_bytes": plan.peak_bytes}
        report.pop("planning_metrics")
        if result is not None:
            report = {
                **asdict(result),
                "plan": report,
                "frame_count": result.frame_count,
            }
        print(json.dumps(report, indent=2, default=str))
    elif result is None:
        print(
            f"{request.frames} frames at {request.width}×{request.height}, {plan.tokens} tokens, estimated peak {plan.peak_bytes} bytes"
        )
    else:
        print(f"Published {result.frame_count} frames to {request.output_dir}")
        if request.preview_gif is not None:
            print(f"Published GIF preview to {request.preview_gif}")
        if request.output_wav is not None:
            print(f"Published stereo WAV to {request.output_wav}")
        if request.output_mp4 is not None:
            print(f"Published MP4 to {request.output_mp4}")
