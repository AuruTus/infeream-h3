# Infeream H3

![Infeream H3 logo](docs/assets/infeream-h3.svg)

![Python 3.12](https://img.shields.io/badge/Python-3.12-31576b) ![MiniMax H3 family](https://img.shields.io/badge/model_family-MiniMax_H3-296657) ![Developer preview](https://img.shields.io/badge/status-developer_preview-80501b)

Infeream H3 brings Infeream’s single-GPU streaming runtime to the MiniMax H3 model family. Its first integration, **H3 Image**, generates images from text and edits a single reference. The runtime streams weights through reusable GPU buffers and schedules the encoders, six sampling steps and decoder.

Generate 512 × 512 images with a Q4 or Q8 denoiser. Q4 editing accepts one 512 × 512 RGB reference and square targets of 512, 1024 or 2048 pixels. The default edit runs all six steps at exact FP32. See the [support matrix](docs/support-matrix.md) for allocator limits and the experimental precision option.

## Quickstart

Use Python 3.12 with CUDA-enabled PyTorch in a dedicated environment. Install this distribution alone: the upstream core distribution also owns the `infeream` namespace. The community wheel includes its pinned runtime. Prepare the local model files using the [asset guide](docs/assets.md).

```bash
python -m pip install .
export PACK=/path/to/h3-pack

infeream-h3 image --pack "$PACK" --output boat.png \
  --prompt 'A small red boat on a quiet lake.' --seed 31001
```

Q4 is the default. For text-to-image with the Q8 denoiser, add `--denoiser q8` and include that denoiser in your pack.

To edit the generated image, pass it as a 512 × 512 RGB reference and choose a new output path.

```bash
infeream-h3 image --pack "$PACK" --reference-image boat.png --output monochrome.png \
  --prompt 'Make this a black-and-white photograph.' --seed 2026
```

Editing defaults to `legacy-v1`. Use `--edit-decoder quintic-v1` to opt in to the alternate tile decoder. Each successful command writes a PNG and prints a JSON report. Run `infeream-h3 image --help` for all options.

[Contributing and tests](CONTRIBUTING.md) · [Agent guide](AGENTS.md) · [Notices](NOTICE)
