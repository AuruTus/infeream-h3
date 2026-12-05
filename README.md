# Infeream H3

![Infeream H3 logo](docs/assets/infeream-h3.svg)

![Python 3.12](https://img.shields.io/badge/Python-3.12-31576b) ![MiniMax H3 family](https://img.shields.io/badge/model_family-MiniMax_H3-296657) ![Developer preview](https://img.shields.io/badge/status-developer_preview-80501b)

Infeream H3 brings Infeream’s single-GPU streaming runtime to the MiniMax H3 model family. Its first integration, **H3 Image**, generates images from text and edits a single reference. The runtime streams weights through reusable GPU buffers and schedules the encoders, six sampling steps and decoder.

Generate 512 × 512 images with a Q4 or Q8 denoiser. Q4 editing accepts one 512 × 512 RGB reference and square targets of 512, 1024 or 2048 pixels. The default edit runs all six steps at exact FP32. See the [support matrix](docs/support-matrix.md) for allocator limits and the experimental precision option.

## Quickstart

Use Python 3.12 with CUDA-enabled PyTorch in a dedicated environment. Install this distribution alone: the upstream core distribution also owns the `infeream` namespace. The community wheel includes its pinned runtime. Prepare the local model files using the [asset guide](docs/assets.md).

Install the wheel or run `python -m pip install .`. Copy the [generation](examples/generate.toml) and [editing](examples/edit.toml) manifests into your working directory and set `request.pack` in each to your local pack. Output and reference paths are relative to the manifest.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
infeream plan --config generate.toml --json
infeream run --config generate.toml --json
infeream run --config edit.toml --json
```

Generation writes `boat.png`, which the edit uses as its 512² RGB reference. Select `request.denoiser = "q8"` for Q8 generation. Use `infeream inspect --pack /path/to/h3-pack` to inspect pack identity. The release CLI provides the upstream `plan`, `run` and `inspect` commands. Existing flag-based image commands migrate to the TOML manifests above.

[Contributing and tests](CONTRIBUTING.md) · [Agent guide](AGENTS.md) · [Notices](NOTICE)
