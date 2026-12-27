# Infeream H3 for ComfyUI

Run the installed H3 CLI from ComfyUI on Linux or WSL. The nodes use ComfyUI’s existing PyTorch, NumPy and Pillow installation. Video requires the native VIDEO contract and PyAV available in ComfyUI 0.48.0. Install the H3 wheel and its dependencies in a separate Python 3.12 environment and prepare one compatible H3 model pack.

From a shell, set the runtime paths and link the node into ComfyUI. Start or restart ComfyUI with its usual Python environment and these exported variables.

```bash
export INFEREAM_H3_CLI=/absolute/path/to/h3-env/bin/infeream
export INFEREAM_H3_PACK=/absolute/path/to/model-pack
ln -sT /path/to/infeream-h3/comfyui/comfyui_infeream /path/to/ComfyUI/custom_nodes/comfyui_infeream
```

**Migrating from `ComfyUI-Infeream` to `comfyui_infeream`.** Stop ComfyUI and use `readlink` to verify which link in `custom_nodes` points to the previous H3 checkout. Repoint that link to `/path/to/infeream-h3/comfyui/comfyui_infeream`. You can keep its existing name. Move any duplicate directory outside `custom_nodes`. Install the matching H3 wheel, restart ComfyUI and verify that Generate, Edit, Generate / Edit, Video Generate and Runtime Settings each appear once. If you roll back H3, restore the link target for that revision.

Optionally set `INFEREAM_H3_TIMEOUT_SECONDS` to a positive wall-clock limit per CLI invocation. By default the node waits for completion. A timeout or ComfyUI cancellation terminates the CLI and its worker group.

## Open a workflow

Drag one of these JSON files onto the canvas. Replace `source.png` and `style.png` in Load Image with your own files. Video paths are examples relative to the pack. Match the projection precision and compute dtype to your checkpoint before queuing.

| Workflow | What to set |
|---|---|
| [Text to image](example_workflows/t2i.json) | Enter a prompt for a 768 × 512 INT8 image. |
| [Single-reference edit](example_workflows/single-ref-edit.json) | Choose the source image and a Q4 pack. |
| [Ordered multi-reference edit](example_workflows/multi-ref-edit.json) | Set the source first, then the style. Use pruned INT8 or BF16. |
| [Text to video](example_workflows/t2v.json) | Set the denoiser and video VAE. Runtime Settings selects one host slot. |
| [Image to video](example_workflows/i2v.json) | Choose the first keyframe and a full video VAE. |
| [Reference to video with audio](example_workflows/ref2v-audio.json) | Choose a reference image, Ref2VA denoiser, full video VAE and audio VAE. |

Image graphs save PNGs. Video graphs preview frames and save MP4 under `output/infeream/`. The audio example also saves WAV and previews it separately.

## Image generation and editing

Under **image/infeream**, add **Infeream H3 Generate** for text-to-image or **Infeream H3 Edit** for editing. Both return IMAGE and a JSON runtime report. Connect the IMAGE output to Preview Image, Save Image or ImageCompare. Use the original Load Image output for the other side of a comparison.

Generate accepts a prompt, seed, denoiser and resolution. Select **explicit** to enter width and height in multiples of 32. Select **megapixels** to enter an area in millions of pixels and a width/height ratio. Edit takes an RGB IMAGE or batch. Connect a second image or batch to `additional_references` for a different source size. The CLI receives each batch in order, starting with `reference_image`. The first picture sets the megapixel aspect ratio. GGUF accepts one reference. Pruned INT8 and BF16 accept ordered references. FC1 precision and decoder widgets only affect GGUF edits.

For pruned images, enter one LoRA per line under `loras`, for example `loras/style.safetensors:0.7`. Paths are absolute or relative to the pack. Omitting the strength selects 1. The CLI checks adapter compatibility.

Dropdowns use the installed CLI’s capability catalog. A choice indicates implementation support. The node calls the CPU planner for the exact combination before rendering. Inspect the report’s `capability` field for qualification and static admission. To check a combination independently, run `infeream plan --json` with the same request. The CUDA worker enforces the selected allocator cap during execution.

To check a reviewed GGUF receipt automatically, set both environment variables when starting ComfyUI. Use the exact GPU, PyTorch, CUDA and driver profile of the intended device. The node verifies the resolved request and model content in the CLI before it runs. A matching numerical receipt sets `capability.qualified` to true for its fixture. Q8 editing quality is pending review. On the 1920 × 1440 teapot fixture, Q8 changed the color of another tabletop object as well as the teapot. A mismatch leaves an implemented request available and lists the reasons in `capability.missing_qualification`. Normal node renders have diagnostics disabled.

```bash
export INFEREAM_H3_QUALIFICATION_RECEIPT=/absolute/path/to/reviewed-receipt.json
export INFEREAM_H3_DEVICE_PROFILE='your exact GPU and software profile'
infeream capabilities --task text_to_image --pack "$INFEREAM_H3_PACK" \
  --denoiser q4 --precision bf16 --decoder native --width 512 --height 512 \
  --seed 31001 --prompt "A small red boat on a quiet lake." \
  --qualification-receipt "$INFEREAM_H3_QUALIFICATION_RECEIPT" \
  --device-profile "$INFEREAM_H3_DEVICE_PROFILE" --json
```

**Migrating a saved workflow.** The original **Infeream H3 Generate / Edit** mapping retains its inputs and widget order. For text generation, copy the prompt, seed, resolution, ratio and denoiser to Generate. For editing, reconnect the reference image and copy the prompt, seed, resolution, denoiser, FC1 precision and decoder to Edit. The old aspect-ratio widget applied only to text generation. Reconnect the image and runtime report outputs in the same order.

## Video and audio

Under **video/infeream**, add **Infeream H3 Video Generate**. Enter the video denoiser and VAE checkpoint paths, either absolute or relative to `INFEREAM_H3_PACK`. The pack also supplies the text encoder. Choose the precision of the checkpoint's main projections and the separate compute dtype. INT8 weights can use BF16 compute. Select VAE device, precision and optional VAE streaming independently. The node checks the exact request with `infeream video --plan-only` before rendering.

Enter a prompt, dimensions in multiples of 32, frame count (1, 5, 22, 39 or another 5 + 17k), seed, steps and sigma shift. The advanced `max_mib` widget bounds the logical tensor estimate across pools. Compatible LoRAs use the same ordered list syntax as images.

| Conditioning | Optional sockets |
|---|---|
| Text | Leave visual inputs empty. |
| Keyframes | Connect one RGB IMAGE to `first_frame`, `last_frame` or both. Two endpoints require multiple frames. |
| Visual references | Connect an IMAGE batch to `reference_images` and/or VIDEO to `reference_video` and `additional_video`. Images come first, then the clips in socket order. Use a compatible reference checkpoint. |

Both visual modes need a full encoder VAE and cannot be combined. A video reference uses up to 22 frames of the active host trim and crop. The CLI selects the longest supported prefix and ignores audio.

Enable `generate_audio` and supply `audio_vae_checkpoint` for muxed audio, a separate WAV and a native AUDIO output. The node limits generated audio to ten minutes, checks the WAV digest and reads 32 kHz stereo PCM into a CPU float32 tensor shaped [1, 2, samples]. The WAV follows the rounded 40 Hz latent duration. The MP4 track is padded or trimmed to the video duration. With audio disabled the AUDIO value is absent. Leave it disconnected.

Connect VIDEO to Save Video or Get Video Components. The file-backed output keeps the 24 fps MP4 in ComfyUI temporary storage after the request finishes. Enable `save_media` to export instead under a unique `output/infeream/` subdirectory. Connect an output node to run the graph. The STRING report includes diagnostics and published paths under `media.mp4` and `media.wav`. Paths inside the original plan describe temporary inputs and outputs. Staged references and checked PNG frames are removed after each request. Reports can contain prompts and local paths.

## Optional Runtime Settings

Connect **Infeream H3 Runtime Settings** to `runtime_settings` to override default memory budgets in MiB. Zero and `auto` keep the installed defaults. GGUF uses only the device ceiling. Pruned images use dense streaming slots, pinned and host budgets and attention mode. Video converts the three budgets to bytes and passes the selected host slot count to the CLI. With two slots selected, eligible requests can use three within the same rounded pinned allocation. Selecting one slot reduces staging needs. Sparse attention can change results. The planner decides whether a combination is supported.

## Distribution

The H3 repository maintains this directory. An ordinary clone of the repository places the node below its root. For future standalone registry distribution, generate a root-level export from a reviewed H3 commit.

```bash
git subtree split --prefix=comfyui/comfyui_infeream <full-h3-commit>
```

Use the directory prefix from the selected commit when exporting older revisions. The maintainer has not cleared public redistribution. See the repository NOTICE. Apply source changes in this directory. The H3 Python wheel is distributed separately.

For node development, run the lint, format, type and CPU checks in the [H3 contributor instructions](https://github.com/AuruTus/infeream-h3/blob/main/AGENTS.md#validation) from the H3 checkout.
