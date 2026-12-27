# Changelog

## v0.1.0-rc1

Local release candidate. The maintainer has not selected a project license or cleared public redistribution. See [NOTICE](NOTICE).

- Pin the runtime to [AuruTus/infeream at `f69861a5cfdb7158d22500323926529be90f2f3d`](https://github.com/AuruTus/infeream/commit/f69861a5cfdb7158d22500323926529be90f2f3d).
- Preserve parser errors for malformed pruned image checkpoints. Protect video inputs from output collisions, report publication failures separately and restore previous frames if replacement fails.
- Eligible INT8 video requests use three host slots, release QKV staging buffers before attention and reuse one rotation table per request.
- Generate square or rectangular images and edit RGB references. Pruned INT8 and BF16 support ordered multi-image edits and LoRAs. GGUF Q4 and Q8 remain available for text and single-image requests.
- Plan and render video from prompts, keyframes or visual references. Export frames, MP4 and optional 32 kHz stereo WAV.
- Review memory estimates on CPU and set device, pinned and host budgets. Video uses greedy block placement. Internal research overrides are excluded.
- Install the matching [ComfyUI adapter](comfyui/comfyui_infeream/README.md) alongside the CLI. Six example graphs cover generation, editing, conditioning and audio. The adapter uses a separate CLI process.
- When upgrading, replace the old `ComfyUI-Infeream` directory or link with `comfyui_infeream`. Existing Generate / Edit mappings remain available.

CPU tests cover planning, synthetic media and adapter schemas. [Historical GPU results](docs/support-matrix.md) apply to the listed builds and fixtures. Model weights are supplied separately.
