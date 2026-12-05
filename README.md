# Infeream H3

![Infeream H3 logo](docs/assets/infeream-h3.svg)

![Python 3.12](https://img.shields.io/badge/Python-3.12-31576b) ![MiniMax H3 family](https://img.shields.io/badge/model_family-MiniMax_H3-296657) ![Developer preview](https://img.shields.io/badge/status-developer_preview-80501b)

Infeream H3 brings Infeream’s single-GPU streaming runtime to the MiniMax H3 model family. Its first integration, **H3 Image**, generates images from text and edits a single reference. The runtime streams weights through reusable GPU buffers and schedules the encoders, six sampling steps and decoder.

Generate 512 × 512 images with a Q4 or Q8 denoiser. Q4 editing accepts one 512 × 512 RGB reference and square targets of 512, 1024 or 2048 pixels. The default edit runs all six steps at exact FP32. See the [support matrix](docs/support-matrix.md) for allocator limits and the experimental precision option.

## Quickstart

Use Python 3.12 with CUDA-enabled PyTorch in a dedicated environment. Install this distribution alone: the upstream core distribution also owns the `infeream` namespace. The community wheel includes its pinned runtime. Prepare the local model files using the [asset guide](docs/assets.md).

Install with `python -m pip install .` and set `PACK` to your local model directory. The first command writes a 512 × 512 RGB reference to `./boat.png` in your current directory. The second reads that file and writes a 1024 × 1024 edit to `./monochrome.png`.

```bash
export PACK=/path/to/h3-pack
export PYTORCH_ALLOC_CONF=expandable_segments:True

infeream run --pack "$PACK" --prompt "A small red boat on a quiet lake." --seed 31001 --output boat.png
infeream run --pack "$PACK" --reference-image boat.png --prompt "Make this a black-and-white photograph." --size 1024 --output monochrome.png
```

To edit your own 512 × 512 RGB PNG at 2048 × 2048, run `examples/edit.sh /path/to/reference.png 2048`.

Use `plan` with the same arguments to check a request on CPU. Add `--json` for a machine-readable report. TOML manifests remain supported through `--config`. [Shell examples](examples/)

Python clients can use `from infeream.api import plan, execute`. The same module exports `Q4ImageSession` and `run_request`.

[Contributing and tests](CONTRIBUTING.md) · [Agent guide](AGENTS.md) · [Notices](NOTICE)
