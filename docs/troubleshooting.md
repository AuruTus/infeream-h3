# Troubleshooting Infeream H3

First repeat an image request with `plan` in place of `run`, or add `--plan-only` to a video command. Add `--json` for the selected settings and budget estimates. Planning runs on CPU. It cannot predict other programs' VRAM use.

## CLI or model files

- **Wrong command or missing options.** Run `command -v infeream` and `infeream --help` in the H3 environment. If both upstream core and `infeream-h3` are installed, create a clean environment using the [installation steps](../README.md#install-and-prepare-a-pack).
- **Missing file or processor.** Check the [pack layout](assets.md) and select the matching denoiser. Without `--denoiser`, image requests default to `q4`. A successful `inspect` checks generation file metadata only. Edits also need processor configuration.
- **Rejected image dimensions.** Use multiples of 32, up to 4096 per side and 4,194,304 pixels total. Choose one sizing mode. For an edit, try `--megapixels 1` without an aspect ratio. Preserve the first reference's orientation and use a separate PNG output.
- **Unexpected edits.** Check the reference order and try a single source. Only pruned profiles accept multiple images. Q8 edits have changed objects beyond the requested subject in earlier tests. See [measured limitations](support-matrix.md#historical-rectangular-edit-results).

## Memory

Start with a 512 × 512 image or a five-frame video. Close other GPU workloads before rendering. A smaller target or fewer references reduces activation memory. Leave room for the CUDA context and allocator overhead. Increasing a budget does not free memory.

| Symptom | What to change |
|---|---|
| Image allocator rejection | Check `--allocator-cap-mib` against available VRAM. For pruned images, try `--dit-slots 1` and review `--pinned-budget-mib` and `--host-budget-mib`. |
| Video budget rejection | Inspect the largest phase in the plan. `--max-bytes` covers logical tensors. `--device-bytes`, `--pinned-bytes` and `--host-bytes` limit individual pools. Host totals include pinned memory. |
| Video staging or decode pressure | Try `--host-weight-slots 1` for staging or `--vae-streaming` for decoding. Both can increase runtime. |

## Video and ComfyUI

- **Invalid video request.** Use 1 frame or 5 + 17k frames for a nonnegative integer k. Check weight precision separately from compute dtype. Choose keyframes or visual references. References require a Ref2VA checkpoint. Both modes require the VAE encoder.
- **Missing sound or output.** Reference audio is ignored. Supply the audio VAE and request MP4 or WAV. In ComfyUI enable `generate_audio`, connect an output node and enable `save_media` to keep files. Use a fresh CLI output directory.
- **Nodes missing or duplicated.** Keep one adapter under `custom_nodes`. Check that the process starting ComfyUI inherits absolute `INFEREAM_H3_CLI` and `INFEREAM_H3_PACK` paths. Restart after upgrading the wheel or changing the link. For native VIDEO use a compatible host such as ComfyUI 0.48.0 with PyAV.

For a report, include the revision, task, versions and redacted error. Remove private paths, prompts and media from JSON reports. [Contributor guide](../CONTRIBUTING.md)
