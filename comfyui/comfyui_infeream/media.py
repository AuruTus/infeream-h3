"""ComfyUI media interop. Keep generated video file-backed and audio bounded."""

import hashlib
import math
import wave
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from comfyui_infeream.process import check_interrupt
from comfyui_infeream.references import rgb8

MAX_AUDIO_SAMPLES = 32000 * 60 * 10


def stage_video(video: Any, path: Path) -> None:
    """Preserve host trims and crops. Encode only the visual prefix as lossless RGB."""
    import av
    from comfy_api.latest import InputImpl  # ty: ignore[import-not-found]

    rate = video.get_frame_rate()
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Expected a positive reference frame rate.")
    # Components already own the tensor. Trimming them through the host would
    # encode the entire input first. For file-backed clips trim before decode.
    if not isinstance(video, InputImpl.VideoFromComponents):
        duration = min(video.get_duration(), 22 / float(rate))
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Expected a non-empty reference video.")
        video = video.as_trimmed(start_time=0, duration=duration, strict_duration=False)
        if video is None:
            raise ValueError("Invalid reference video trim.")
    images = video.get_components().images[:22]
    if images.ndim != 4 or not images.shape[0]:
        raise ValueError("Expected reference video frames.")
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("ffv1", rate=Fraction(rate).limit_denominator())
        stream.codec_context.width, stream.codec_context.height = (
            images.shape[2],
            images.shape[1],
        )
        stream.codec_context.pix_fmt = "bgr0"
        for image in images.split(1):
            check_interrupt()
            frame = av.VideoFrame.from_ndarray(rgb8(image), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def _verify_digest(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise RuntimeError(f"SHA-256 mismatch for {path.name}.")


def verify_video(
    report: dict,
    directory: Path,
    mp4: Path,
    width: int,
    height: int,
    frames: int,
    audio: bool,
) -> None:
    import av

    hashes = report.get("frame_sha256s")
    if (
        report.get("frame_count") != frames
        or not isinstance(hashes, list)
        or len(hashes) != frames
        or sum(1 for _ in directory.glob("frame_*.png")) != frames
    ):
        raise RuntimeError("Unexpected video frame count.")
    for index, digest in enumerate(hashes):
        check_interrupt()
        path = directory / f"frame_{index:06d}.png"
        _verify_digest(path, digest)
        with Image.open(path) as image:
            if (
                image.format != "PNG"
                or image.mode != "RGB"
                or image.size != (width, height)
            ):
                raise RuntimeError(f"Invalid video frame {path.name}.")
            image.verify()
    with av.open(str(mp4)) as clip:
        if len(clip.streams.video) != 1 or len(clip.streams.audio) != int(audio):
            raise RuntimeError("Unexpected MP4 streams.")
        stream = clip.streams.video[0]
        if (
            stream.codec_context.width,
            stream.codec_context.height,
            stream.average_rate,
            stream.frames,
        ) != (
            width,
            height,
            24,
            frames,
        ):
            raise RuntimeError(
                "MP4 geometry, frame rate or length differs from the request."
            )


def load_audio(path: Path, digest: str, samples: int) -> dict[str, Any]:
    if not 0 < samples <= MAX_AUDIO_SAMPLES or path.stat().st_size > samples * 4 + 4096:
        raise RuntimeError("WAV exceeds the expected audio size.")
    _verify_digest(path, digest)
    with wave.open(str(path), "rb") as source:
        if (
            source.getparams()[:4] != (2, 2, 32000, samples)
            or source.getcomptype() != "NONE"
        ):
            raise RuntimeError(
                "Expected 32 kHz stereo PCM16 WAV at the requested length."
            )
        pcm = source.readframes(samples)
    if len(pcm) != samples * 4:
        raise RuntimeError("Truncated WAV.")
    channels = np.frombuffer(pcm, dtype="<i2").reshape(-1, 2).T.copy()
    waveform = torch.from_numpy(channels).float().div_(32768).unsqueeze(0)
    return {"waveform": waveform, "sample_rate": 32000}
