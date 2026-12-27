# Infeream H3

![Infeream H3 logo](docs/assets/infeream-h3.svg)

Infeream H3 generates images and short videos with MiniMax H3 on a single NVIDIA GPU. Use the `infeream` CLI directly or run it from ComfyUI. The runtime streams weights from disk through host RAM and reuses GPU buffers so the whole model can exceed the card’s VRAM.

| Workflow | Inputs and outputs | Weights |
|---|---|---|
| Text to image (T2I) | Prompt to square or rectangular PNG | `pruned-int8`, `pruned-bf16`, GGUF `q4` or `q8` |
| Image editing | Prompt and one RGB image, or several references in order | All four for one image. Multiple references require a pruned profile. |
| Text or image to video (T2V, I2V) | Prompt, optionally a first or last keyframe or both | Compatible H3 video denoiser and video VAE |
| Reference to video (Ref2V) | Prompt with reference images or clips | Ref2VA denoiser and full video VAE |

Video exports PNG frames and optional 24 fps MP4. Add an audio VAE for generated stereo sound in the MP4, a 32 kHz WAV, or both.

**Local release candidate.** The maintainer has not selected a project license or cleared public redistribution. See [NOTICE](NOTICE) and [release notes](CHANGELOG.md).

## Install and prepare a pack

Use Linux or WSL, Python 3.12 and a driver compatible with the pinned CUDA PyTorch build. From the checkout, create a dedicated environment. The upstream core package shares the `infeream` namespace, so keep it in a separate environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PACK=/absolute/path/to/h3-pack
```

Follow the [model asset guide](docs/assets.md) to assemble authorized local files. The wheel contains the runtime only. For the first example, prepare the INT8 image denoiser, image VAE, Qwen text weights and configuration files. Substitute `pruned-bf16`, `q4` or `q8` if you prepared that profile instead.

## Plan on CPU, then render

`capabilities` lists implemented image options. `inspect` checks the selected pack's file metadata. `plan` resolves the request and reports budgets without starting a GPU worker.

```bash
infeream capabilities --json
infeream inspect --pack "$PACK" --denoiser pruned-int8 --json
infeream plan --pack "$PACK" --denoiser pruned-int8 --prompt "A red boat on a lake" \
  --size 512 --seed 31001 --output boat.png --json
infeream run --pack "$PACK" --denoiser pruned-int8 --prompt "A red boat on a lake" \
  --size 512 --seed 31001 --output boat.png
```

For a rectangle, replace `--size 512` with `--width 768 --height 512`. Both dimensions must be multiples of 32. Alternatively, use `--megapixels 1 --aspect-ratio 1.5` for text generation. Edits derive the ratio from the first image. Use a new output path for each render.

```bash
infeream run --pack "$PACK" --denoiser pruned-int8 --reference-image boat.png \
  --prompt "Make the boat blue" --size 512 --output blue.png
infeream run --pack "$PACK" --denoiser pruned-int8 \
  --reference-image boat.png --reference-image style.png \
  --prompt "Repaint the boat in the style of the second image" --megapixels 1 --output painting.png
```

Supply your own RGB `style.png` for the second edit. Replace `run` with `plan` to check either request. Versioned TOML requests work with `--config`. [GGUF shell examples](examples/)

## Video and audio

This CPU plan targets an INT8 checkpoint with BF16 compute. Adjust the example paths and precision for your files. Remove `--plan-only` to render into a fresh directory.

```bash
infeream video --checkpoint "$PACK/video/dit.safetensors" \
  --vae-checkpoint "$PACK/video/vae.safetensors" --text-encoder-pack "$PACK" \
  --prompt "A boat drifts across the lake" --width 512 --height 320 --frames 22 \
  --steps 4 --sigma-shift 12 --device cuda --precision pruned-int8 --dtype bfloat16 \
  --max-bytes 34359738368 --output-dir frames --output-mp4 boat.mp4 --plan-only --json
```

- For I2V, add `--keyframe boat.png` and optionally `--last-keyframe blue.png`.
- For Ref2V, switch to a Ref2VA checkpoint and use `--reference-image boat.png` or `--reference-video clip.mp4` without keyframes. Both visual modes need a full encoder VAE.
- For sound, add `--audio-vae-checkpoint "$PACK/video/audio_vae.safetensors" --output-wav boat.wav`. Reference clips supply visuals only.

Use 1 frame or 5, 22, 39, … frames in increments of 17. See [video limits and budgets](docs/support-matrix.md#video-and-audio).

## ComfyUI

From the checkout with the H3 environment active, set the paths below. Start ComfyUI in its usual environment with both variables exported. Each node calls the installed CLI in a separate process.

```bash
export INFEREAM_H3_CLI="$(command -v infeream)"
export INFEREAM_H3_PACK="$PACK"
ln -sT "$PWD/comfyui/comfyui_infeream" /path/to/ComfyUI/custom_nodes/comfyui_infeream
```

Restart ComfyUI and open one of the [six example workflows](comfyui/comfyui_infeream/example_workflows/). Choose local images in Load Image and adjust video checkpoint paths before queuing. Use **Runtime Settings** for optional memory limits. See [node controls and examples](comfyui/comfyui_infeream/README.md).

**Migrating from `ComfyUI-Infeream` to `comfyui_infeream`** — Stop ComfyUI, move the old installation outside `custom_nodes` or repoint its symlink, and keep only one copy. Install the matching wheel. The legacy Generate / Edit node still loads saved graphs.

## Hardware and limits

Earlier GGUF image builds ran selected square and rectangular requests on an 8 GiB RTX 4060 Ti, including 1920 × 1440 edits. This candidate has CPU fixture coverage. Those earlier results do not establish an 8 GiB minimum or guarantee that pruned images and video fit. Video, larger targets and extra references can increase both RAM and VRAM use. Streaming also costs disk reads and transfer time.

Start small. Leave room for the CUDA context and other applications. Image budgets use MiB. Video uses bytes and places cached blocks on device, then in pinned and pageable host RAM as budgets permit. The total logical budget in the example is 32 GiB across resources. The image worker checks free VRAM at execution. See [tested profiles](docs/support-matrix.md) and [troubleshooting](docs/troubleshooting.md).

## Python API

Import from `infeream.api`. For a `RequestSpec`, call `plan(request, *product_profile(request))` and pass the result to `execute`. For a `VideoRequest`, use `execute_video(plan_video(request))`. Existing clients can use `Q4ImageSession` and `run_request`.

[Contributing](CONTRIBUTING.md) · [Development guide](AGENTS.md) · [Notices](NOTICE)
