"""Header-only H3 audio admission, decoder materialization and media export."""

import ctypes
import shutil
import subprocess
import wave
from collections.abc import Iterator
from contextlib import ExitStack
from fractions import Fraction
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch
from safetensors import SafetensorError, safe_open
from torch import Tensor

from infeream.module.codecs.audio import AudioCodecConfig, AudioVAEDecoder

if TYPE_CHECKING:
    import av


def inspect_audio_vae_checkpoint(checkpoint: Path) -> AudioVAEDecoder:
    """Validate the decoder header and return a shape-only FP32 model."""
    return load_audio_vae_decoder(checkpoint, device="meta")


def load_audio_vae_decoder(
    checkpoint: Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> AudioVAEDecoder:
    """Read only folded decoder weights and statistics, skipping the DAC encoder."""
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Unsupported audio VAE dtype")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Expected an audio VAE checkpoint file: {checkpoint}")
    try:
        handle = safe_open(checkpoint, framework="pt", device="cpu", backend="pread")
    except SafetensorError as exc:
        raise ValueError(f"Invalid audio VAE Safetensors header: {checkpoint}") from exc
    with handle as source:
        names = source.keys()
        keys = {
            k
            for k in names
            if not k.startswith(("encoder.", "pre_block.", "mean_proj.", "logs_proj."))
        }
        projection = "decoder.conv_pre.weight"
        if projection not in keys:
            raise ValueError(f"Missing audio VAE parameter: {projection}")
        shape = source.get_slice(projection).get_shape()
        if len(shape) != 3 or shape[2] != 7:
            raise ValueError("Invalid audio VAE input projection")
        with torch.device("meta"):
            codec = (
                AudioVAEDecoder(
                    AudioCodecConfig(latent_dim=shape[1], decoder_dim=shape[0])
                )
                .to(dtype=dtype)
                .eval()
            )
        expected = codec.state_dict()
        if keys != expected.keys():
            raise ValueError(
                f"Unexpected or missing audio VAE parameter: {min(keys ^ expected.keys())}"
            )
        for name, tensor in expected.items():
            header = source.get_slice(name)
            if header.get_shape() != list(tensor.shape) or header.get_dtype() not in (
                "F32",
                "F16",
                "BF16",
            ):
                raise ValueError(f"Invalid audio VAE tensor: {name}")
        if torch.device(device).type != "meta":
            state = {
                name: source.get_tensor(name).to(device=device, dtype=dtype)
                for name in expected
            }
            codec.load_state_dict(state, assign=True)
            if not (
                codec.latents_mean.isfinite().all()
                and codec.latents_std.isfinite().all()
                and (codec.latents_std > 0).all()
            ):
                raise ValueError(
                    "Audio VAE statistics must be finite with positive standard deviations"
                )
        return codec


@torch.inference_mode()
def decode_audio_latents(codec: AudioVAEDecoder, latents: Tensor) -> Tensor:
    """Decode one 40 Hz stereo grid to CPU FP32 [1, 2, 800*T]."""
    if latents.ndim != 4 or latents.shape[:3] != (1, 32, 2) or not latents.size(-1):
        raise ValueError("Expected audio latents [1, 32, 2, T] with positive T")
    if not latents.isfinite().all():
        raise ValueError("Non-finite audio latents")
    waveform = codec.decode(latents.to(codec.latents_mean)).cpu()
    if waveform.shape != (1, 2, latents.size(-1) * codec.samples_per_latent):
        raise ValueError("Unexpected audio waveform shape")
    if not waveform.isfinite().all():
        raise ValueError("Non-finite decoded audio")
    return waveform


def save_audio_wav(waveform: Tensor, path: Path, *, sample_rate: int = 32000) -> str:
    """Atomically publish interleaved stereo PCM and hash the complete WAV file."""
    if waveform.ndim != 3 or waveform.shape[:2] != (1, 2) or not waveform.size(-1):
        raise ValueError("Expected stereo waveform [1, 2, samples]")
    if not waveform.isfinite().all() or sample_rate <= 0:
        raise ValueError("Expected finite audio and a positive sample rate")
    samples = waveform.detach()[0].T.cpu().float()
    pcm = (
        (samples.clamp(-1, 1) * 32768)
        .round()
        .clamp_(-32768, 32767)
        .short()
        .contiguous()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "audio.wav"
        with wave.open(str(staged), "wb") as output:
            output.setparams((2, 2, sample_rate, 0, "NONE", "not compressed"))
            output.writeframes(ctypes.string_at(pcm.data_ptr(), pcm.nbytes))
        with staged.open("rb") as data:
            digest = file_digest(data, "sha256").hexdigest()
        staged.replace(path)
    return digest


def save_video_mp4(
    frames_dir: Path,
    output_path: Path,
    *,
    wav_path: Path | None = None,
    fps: int = 24,
    frame_count: int | None = None,
) -> Path:
    """Mux numbered PNGs with optional stereo audio, padding to the video clock."""
    if fps <= 0 or (frame_count is not None and frame_count <= 0):
        raise ValueError("Expected positive fps and frame count")
    executable = shutil.which("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as temp:
        staged = Path(temp).absolute() / "video.mp4"
        if executable is None:
            _encode_pyav(frames_dir, staged, wav_path, fps, frame_count)
        else:
            _encode_ffmpeg(executable, frames_dir, staged, wav_path, fps, frame_count)
        staged.replace(output_path)
    return output_path


def _encode_ffmpeg(
    executable: str,
    frames_dir: Path,
    staged: Path,
    wav_path: Path | None,
    fps: int,
    frame_count: int | None,
) -> None:
    args = [
        executable,
        "-nostdin",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-start_number",
        "0",
        "-i",
        str(frames_dir.absolute() / "frame_%06d.png"),
    ]
    if wav_path is not None:
        args.extend(
            ["-i", str(wav_path.absolute()), "-c:a", "aac", "-af", "apad", "-shortest"]
        )
    if frame_count is not None:
        # A reused directory may still contain PNGs from a longer request.
        args.extend(["-t", str(frame_count / fps)])
    args.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    try:
        subprocess.run([*args, str(staged)], check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"ffmpeg MP4 export failed with exit code {exc.returncode}"
        ) from exc


def _encode_pyav(
    frames_dir: Path,
    staged: Path,
    wav_path: Path | None,
    fps: int,
    frame_count: int | None,
) -> None:
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("ffmpeg or PyAV (av) is required for MP4 export") from exc

    from PIL import Image

    paths: list[Path] = []
    while frame_count is None or len(paths) < frame_count:
        path = frames_dir / f"frame_{len(paths):06d}.png"
        if not path.is_file():
            if not paths or frame_count is not None:
                raise FileNotFoundError(path)
            break
        paths.append(path)

    with ExitStack() as stack:
        source = (
            stack.enter_context(av.open(str(wav_path)))
            if wav_path is not None
            else None
        )
        output = stack.enter_context(av.open(str(staged), mode="w"))
        video = output.add_stream("libx264", rate=fps)
        with Image.open(paths[0]) as first:
            video.codec_context.width, video.codec_context.height = first.size
        video.codec_context.pix_fmt = "yuv420p"

        # Both streams must be registered before the first packet writes the header.
        if source is not None:
            stream = source.streams.audio[0]
            rate = stream.codec_context.sample_rate
            # PCM WAV headers often specify only the channel count.
            layout = {1: "mono", 2: "stereo"}.get(
                stream.codec_context.channels, stream.codec_context.layout.name
            )
            audio = output.add_stream("aac", rate=rate)
            audio.codec_context.layout = layout

        for path in paths:
            with Image.open(path) as image:
                frame = av.VideoFrame.from_image(image.convert("RGB"))
            output.mux(video.encode(frame))
        output.mux(video.encode())

        if source is not None:
            target = round(len(paths) * rate / fps)
            offset = 0
            for pcm in _audio_frames(source, layout, rate, target):
                # Explicit sample timestamps let the muxer discard AAC encoder delay.
                pcm.sample_rate = rate
                pcm.time_base = Fraction(1, rate)
                pcm.pts = offset
                output.mux(audio.encode(pcm))
                offset += pcm.samples
            output.mux(audio.encode())


def _audio_frames(
    source: "av.container.InputContainer", layout: str, rate: int, remaining: int
) -> Iterator["av.AudioFrame"]:
    """Yield planar PCM up to the video endpoint, filling any shortfall with silence."""
    import av

    converter = av.AudioResampler(format="fltp", layout=layout, rate=rate)
    for decoded in source.decode(audio=0):
        for pcm in converter.resample(decoded):
            if pcm.samples > remaining:
                yield av.AudioFrame.from_ndarray(
                    pcm.to_ndarray()[:, :remaining].copy(), format="fltp", layout=layout
                )
                return
            yield pcm
            remaining -= pcm.samples
            if not remaining:
                return
    while remaining:
        silence = av.AudioFrame(
            format="fltp", layout=layout, samples=min(remaining, 1024)
        )
        for plane in silence.planes:
            plane.update(bytes(plane.buffer_size))
        yield silence
        remaining -= silence.samples
