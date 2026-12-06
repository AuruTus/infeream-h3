# Infeream H3

![Infeream H3 logo](docs/assets/infeream-h3.svg)

![Python 3.12](https://img.shields.io/badge/Python-3.12-31576b) ![MiniMax H3 family](https://img.shields.io/badge/model_family-MiniMax_H3-296657) ![Developer preview](https://img.shields.io/badge/status-developer_preview-80501b)

Infeream H3 brings Infeream’s single-GPU streaming runtime to the MiniMax H3 model family. Its first integration, **H3 Image**, generates images from text and edits a single reference. The runtime streams weights through reusable GPU buffers and schedules the encoders, six sampling steps and decoder.

Generate with Q4 or Q8, or edit one RGB image with either denoiser. Select exact dimensions such as 1280 × 960 and 1920 × 1440, or choose a megapixel target. The CLI checks aligned geometry and estimates memory before rendering. See the [support matrix](docs/support-matrix.md) for profiles and qualification.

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

List implemented options with `infeream capabilities --json`. Use `plan` with the same arguments as `run` to check a request on CPU. Add `--json` for a machine-readable report. TOML manifests remain supported through `--config`. [Shell examples](examples/)

Python clients can use `from infeream.api import plan, execute`. The same module exports `Q4ImageSession` and `run_request`.

[ComfyUI installation and node controls](comfyui/ComfyUI-Infeream/README.md) · [Contributing and tests](CONTRIBUTING.md) · [Agent guide](AGENTS.md) · [Notices](NOTICE)
