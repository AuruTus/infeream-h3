# Infeream H3 Generate and Edit

Run the installed H3 CLI from ComfyUI on Linux or WSL. The node uses ComfyUI's existing IMAGE, PyTorch, NumPy and Pillow installation. Install the H3 wheel and its dependencies in a separate Python 3.12 environment and prepare one compatible H3 model pack.

From a shell, set the runtime paths and link the node into ComfyUI. Start or restart ComfyUI with its usual Python environment and these exported variables.

```bash
export INFEREAM_H3_CLI=/absolute/path/to/h3-env/bin/infeream
export INFEREAM_H3_PACK=/absolute/path/to/model-pack
ln -s /path/to/infeream-h3/comfyui/ComfyUI-Infeream /path/to/ComfyUI/custom_nodes/ComfyUI-Infeream
```

Optionally set `INFEREAM_H3_TIMEOUT_SECONDS` to a positive wall-clock limit per CLI invocation. By default the node waits for completion. A timeout terminates the CLI and its worker.

Under **image/infeream**, add **Infeream H3 Generate** for text-to-image or **Infeream H3 Edit** for single-reference editing. Both return IMAGE and a JSON runtime report. Connect the IMAGE output to Preview Image, Save Image or ImageCompare. Use the original Load Image output for the other side of a comparison.

Generate accepts a prompt, seed, denoiser and resolution. Select **explicit** to enter width and height in multiples of 32. Select **megapixels** to enter an area in millions of pixels and a width/height ratio. Edit also requires one RGB reference image and exposes FC1 precision and decoder assembly. In megapixel mode it derives the ratio from the reference.

Dropdowns come from the installed CLI’s capability catalog. A choice indicates implementation support. The node calls the CPU planner for the exact combination before rendering. Inspect the report’s `capability` field for qualification and static admission. To check a combination independently, run `infeream plan --json` with the same request. The CUDA worker enforces the selected allocator cap during execution.

**Migrating a saved workflow.** The original **Infeream H3 Generate / Edit** mapping retains its inputs and widget order. For text generation, copy the prompt, seed, resolution, ratio and denoiser to Generate. For editing, reconnect the reference image and copy the prompt, seed, resolution, denoiser, FC1 precision and decoder to Edit. The old aspect-ratio widget applied only to text generation. Reconnect the image and runtime report outputs in the same order.

## Distribution

The H3 repository maintains this directory. An ordinary clone of the repository places the node below its root. For future standalone registry distribution, generate a root-level export from a reviewed H3 commit.

```bash
git subtree split --prefix=comfyui/ComfyUI-Infeream <full-h3-commit>
```

The resulting commit can be used to publish a reproducible export. Apply source changes in this directory. The H3 Python wheel is distributed separately.

For node development, run the lint, format, type and CPU checks in the [H3 contributor instructions](../../AGENTS.md#validation) from the H3 checkout.
