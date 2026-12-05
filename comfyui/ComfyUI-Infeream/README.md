# Infeream H3 Generate / Edit

Run the installed H3 CLI from ComfyUI on Linux or WSL. The node uses ComfyUI's existing IMAGE, PyTorch, NumPy and Pillow installation. Install the H3 wheel and its dependencies in a separate Python 3.12 environment and prepare one compatible H3 model pack.

From a shell, set the runtime paths and link the node into ComfyUI. Start or restart ComfyUI with its usual Python environment and these exported variables.

```bash
export INFEREAM_H3_CLI=/absolute/path/to/h3-env/bin/infeream
export INFEREAM_H3_PACK=/absolute/path/to/model-pack
ln -s /path/to/infeream-h3/comfyui/ComfyUI-Infeream /path/to/ComfyUI/custom_nodes/ComfyUI-Infeream
```

Optionally set `INFEREAM_H3_TIMEOUT_SECONDS` to a positive wall-clock limit per CLI invocation. By default the node waits for completion. A timeout terminates the CLI and its worker.

Add **Infeream H3 Generate / Edit** under **image/infeream**. Enter a prompt and seed. For exact geometry select **explicit** and enter width and height in multiples of 32. For **megapixels**, enter the target area in millions of pixels. Text generation uses the supplied width/height ratio. Editing uses the reference image's aspect ratio. The CLI resolves dimensions and checks the profile before rendering.

Connect one Load Image output to **reference_image** for Q4 editing. The node accepts a batch of one RGB image. Leave the reference disconnected to generate with Q4 or Q8. Connect the IMAGE output to Preview Image, Save Image or ImageCompare. The original Load Image output remains available for comparisons. The STRING output contains the runtime's JSON report.

Use the native decoder and default precision for standard operation. The runtime checks advanced edit-only precision and decoder choices against the selected profile. The pack supplies the text encoder, denoiser weights and VAE. Sampling uses the trained six-step PDD protocol. Picture 2 and LoRA support are pending.

## Distribution

The H3 repository maintains this directory. An ordinary clone of the repository places the node below its root. For future standalone registry distribution, generate a root-level export from a reviewed H3 commit.

```bash
git subtree split --prefix=comfyui/ComfyUI-Infeream <full-h3-commit>
```

The resulting commit can be used to publish a reproducible export. Apply source changes in this directory. The H3 Python wheel is distributed separately.

For node development, run the lint, format, type and CPU checks in the [H3 contributor instructions](../../AGENTS.md#validation) from the H3 checkout.
