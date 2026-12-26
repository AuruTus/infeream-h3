"""Subprocess fixture using the installed video parser and tiny encoded media."""

import argparse
import hashlib
import json
import os
import struct
import sys
import wave
from pathlib import Path

import av
import numpy as np
from PIL import Image

from infeream.cli.commands.video import arguments


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    assert sys.argv[1] == "video"
    assert os.getenv("PYTHONPATH") is None and os.getenv("PYTHONHOME") is None
    assert os.getenv("PYTORCH_ALLOC_CONF") == "expandable_segments:True"
    parser = argparse.ArgumentParser()
    arguments(parser)
    args = parser.parse_args(sys.argv[2:])
    assert args.json
    with open(os.environ["CALL_LOG"], "a") as log:
        print(json.dumps([os.getcwd(), sys.argv[1:]]), file=log)
    fault = os.getenv("VIDEO_FAULT")
    request = vars(args).copy()
    for key in ("plan_only", "json"):
        del request[key]
    request["reference_images"] = args.reference_images or []
    request["reference_videos"] = args.reference_videos or []
    if (args.keyframe or args.last_keyframe) and (
        args.reference_images or args.reference_videos
    ):
        parser.error("incompatible references")
    if fault == "plan" or (fault == "run" and not args.plan_only):
        request["width"] += 32
    plan = {"request": request, "peak_bytes": 256}
    if args.plan_only:
        print(json.dumps(plan, default=str))
        return
    colors = []
    for path in [args.keyframe, args.last_keyframe, *request["reference_images"]]:
        if path:
            with Image.open(path) as image:
                colors.append(image.getpixel((0, 0))[0])
    clips = []
    for path in request["reference_videos"]:
        with av.open(str(path)) as clip:
            assert not clip.streams.audio and clip.streams.video[0].average_rate > 0
            clips.append(
                [
                    int(f.to_ndarray(format="rgb24")[0, 0, 0])
                    for f in clip.decode(video=0)
                ]
            )
    args.output_dir.mkdir()
    hashes = []
    samples = round(args.frames / 24 * 40) * 800
    with av.open(str(args.output_mp4), mode="w") as output:
        video = output.add_stream("libx264", rate=25 if fault == "rate" else 24)
        video.codec_context.width, video.codec_context.height = args.width, args.height
        if args.output_wav:
            audio = output.add_stream("aac", rate=32000)
            audio.codec_context.layout = "stereo"
        for index in range(args.frames):
            path = args.output_dir / f"frame_{index:06d}.png"
            image = Image.new("RGB", (args.width, args.height), (index, 100, 255))
            output.mux(video.encode(av.VideoFrame.from_image(image)))
            if fault == "shape":
                image = image.resize((1, 1))
            image.save(path)
            hashes.append(digest(path))
        output.mux(video.encode())
        if args.output_wav:
            pcm = av.AudioFrame.from_ndarray(
                np.zeros((2, samples), dtype=np.float32), format="fltp", layout="stereo"
            )
            pcm.sample_rate = 32000
            output.mux(audio.encode(pcm))
            output.mux(audio.encode())
    wav_hash = None
    if args.output_wav:
        with wave.open(str(args.output_wav), "wb") as wav:
            wav.setparams((2, 2, 16000 if fault == "pcm" else 32000, 0, "NONE", ""))
            wav.writeframes(struct.pack("<hh", -32768, 16384) * samples)
        wav_hash = digest(args.output_wav)
    if fault == "hash":
        hashes[0] = "bad"
    if fault == "missing":
        path.unlink()
    if fault == "crash":
        sys.exit(5)
    print(
        json.dumps(
            {
                "plan": plan,
                "frame_count": args.frames,
                "frame_sha256s": hashes,
                "audio_wav_sha256": "bad" if fault == "wav" else wav_hash,
                "colors": colors,
                "clips": clips,
            },
            default=str,
        )
    )


if __name__ == "__main__":
    main()
