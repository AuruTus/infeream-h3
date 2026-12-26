# Infeream H3

![Infeream H3 logo](docs/assets/infeream-h3.svg)

![Python 3.12](https://img.shields.io/badge/Python-3.12-31576b) ![MiniMax H3 family](https://img.shields.io/badge/model_family-MiniMax_H3-296657) ![Developer preview](https://img.shields.io/badge/status-developer_preview-80501b)

Infeream H3 streams MiniMax H3 weights on a single GPU. Generate images from text or edit RGB references with Q4, Q8, pruned INT8 or pruned BF16. Generate video from a prompt, keyframes or visual references, with optional stereo audio.

This developer preview uses a provisional upstream pin. The [support matrix](docs/support-matrix.md) separates CPU planning support from the historical trained results.

## Quickstart

Use Python 3.12 with CUDA-enabled PyTorch in a dedicated environment. Install this distribution alone: the upstream core distribution also owns the `infeream` namespace. The community wheel includes its pinned runtime. Prepare the local model files using the [asset guide](docs/assets.md).

Install with `python -m pip install .` and set `PACK` to your local model directory.

```bash
export PACK=/path/to/h3-pack
export PYTORCH_ALLOC_CONF=expandable_segments:True

infeream run --pack "$PACK" --prompt "A small red boat on a quiet lake." --width 1280 --height 960 --seed 31001 --output boat.png
infeream run --pack "$PACK" --reference-image boat.png --prompt "Make this a black-and-white photograph." --megapixels 2.76 --seed 31001 --output monochrome.png
```

For text generation, pair `--megapixels` with a width/height ratio such as `--aspect-ratio 1.333333`. Editing derives the ratio from the reference. Both modes align output to 32 pixels. Choose one geometry option among `--width` and `--height` together, `--megapixels`, or the square `--size` alias. Omitting all three keeps the 512² default.

List implemented image options with `infeream capabilities --json`. Use `plan` with the same arguments as `run` to check a request on CPU. Add `--json` for a machine-readable report. TOML manifests remain supported through `--config`. [Shell examples](examples/)

### Pruned images

Use the [pruned pack layout](docs/assets.md) and repeat `--reference-image` in the intended order. The first reference determines the target aspect ratio. Omit the references for text-to-image. Change `plan` to `run` to render.

```bash
infeream inspect --pack "$PACK" --denoiser pruned-int8 --json
infeream plan --pack "$PACK" --denoiser pruned-int8 --prompt "Paint the boat in this style" \
  --reference-image boat.png --reference-image style.png --width 1280 --height 960 --output painting.png --json
```

### Video

Set `VIDEO_DIT` and `VIDEO_VAE` to compatible local checkpoints. This example plans a BF16 request on the CPU for a CUDA target. Adjust the dtype, shape, steps and byte budget for your assets and hardware. Remove `--plan-only` to execute.

```bash
infeream video --checkpoint "$VIDEO_DIT" --vae-checkpoint "$VIDEO_VAE" \
  --text-encoder-pack "$PACK" --prompt "A boat crosses a quiet lake" \
  --width 512 --height 320 --frames 22 --steps 4 --sigma-shift 12 \
  --device cuda --dtype bfloat16 --max-bytes 34359738368 \
  --output-dir frames --output-mp4 boat.mp4 --plan-only --json
```

See [video modes and audio](docs/support-matrix.md#video-and-audio) for keyframes, reference clips and WAV export. The ComfyUI nodes support GGUF and pruned images, ordered pruned edits, video with optional audio and shared runtime settings. Install the matching wheel and node directory together.

### Python API

For images, construct a `RequestSpec` and call `plan(request, *product_profile(request))`, then `execute(plan_result)`. For video, construct a `VideoRequest` and call `execute_video(plan_video(request))`. Import these names from `infeream.api`. The module also exports `Q4ImageSession` and `run_request` for existing clients.

[ComfyUI installation and node controls](comfyui/comfyui_infeream/README.md) · [Contributing and tests](CONTRIBUTING.md) · [Agent guide](AGENTS.md) · [Notices](NOTICE)
