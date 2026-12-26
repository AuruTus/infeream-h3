# Prepare local H3 assets

Create a local directory and set `PACK` to its absolute path. Keep checkpoints outside the checkout. Obtain authorized files separately and retain the providers’ terms and notices. The installer does not download weights.

## Choose the files for your workflow

All workflows use `text/qwen3vl_32b_minimax_h3-Q4_K_M.gguf`, `image/tokenizer/tokenizer.json` and `image/text_encoder/config.json`. The table below links the pinned sources. Keep the processor config for edits and keyframes.

- For the [quickstart](../README.md), add the [pruned image files](#pruned-image-pack) and `image/vae_diffusers/config.json`. You can skip the GGUF image denoiser and its VAE.
- For GGUF images, follow the complete table below.
- For video, add [video checkpoints](#video-checkpoints) to the shared text assets. Video uses its own denoiser and VAE.

## GGUF image pack

For the default Q4 profile, the two GGUFs and the VAE together occupy about 31 GiB.

| Folder in your pack | Files to obtain, preserving their relative paths | Pinned source |
| --- | --- | --- |
| `dit/` | `minimax_h3_image_pruned-Q4_K_M.gguf` | [Unsloth H3 Image GGUF](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/tree/0d25c7349e007529691bbc0f4426b579fce7de01) |
| `text/` | `qwen3vl_32b_minimax_h3-Q4_K_M.gguf` | [Unsloth H3 GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/babc040eff0084465460ead58fdb8ec44296f8dd) |
| `image/` | `vae/diffusion_pytorch_model.safetensors`, `vae_diffusers/config.json`, `text_encoder/config.json`, `tokenizer/tokenizer.json`, `processor/preprocessor_config.json` | [MiniMax H3 Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/8ced60068623def5b74b4d10558117cb61d6482d) |

For Q8 images, use `dit/minimax_h3_image_pruned-Q8_0.gguf` (22,026,760,928 bytes) from the same pinned image GGUF repository. Only the DiT checkpoint changes. A Q8-only installation can omit the Q4 DiT. To keep both profiles, put both denoisers in `dit/`.

Set `PACK` to the directory containing `dit/`, `text/` and `image/`. To verify the files offline on Linux, start at the product repository root and run the following. Choose `pack.sha256` for the default Q4 profile or `pack-q8.sha256` for the Q8 profile. Checking the two GGUFs reads their full contents.

```bash
sums="$(pwd)/docs/pack.sha256"
(cd "$PACK" && sha256sum -c "$sums")
```

A missing processor usually indicates that the `image/` assets were flattened or taken from a different revision. A digest mismatch identifies the file to reacquire. GGUF image requests use six sampling steps.

## Pruned image pack

Add the shared pruned VAE and one or both denoisers. Keep the VAE config and the processor config in the folders shown above.

| Component | Path under the pack |
|---|---|
| Pruned INT8 | `diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors` |
| Pruned BF16 | `diffusion_models/minimax_h3_image_pruned_bf16.safetensors` |
| Shared pruned VAE | `vae/minimax_h3_image_vae_fp16.safetensors` |

INT8 also accepts the older `minimax_h3_image_pruned_int8_convrot256.safetensors` when the primary file is absent. `inspect` reports a local stat fingerprint for the selected generation files. It does not validate the model bytes or qualify an edit.

## Video checkpoints

The following pack-relative names are examples used by the CLI guide and ComfyUI graphs. Use the actual paths to your files. ComfyUI also accepts absolute paths.

| Example file | Purpose |
|---|---|
| `video/dit.safetensors` | H3 video denoiser for text and keyframes |
| `video/ref2va.safetensors` | Ref2VA denoiser for visual references |
| `video/vae.safetensors` | Stock FP16 video VAE. Include the encoder for keyframes and references. |
| `video/audio_vae.safetensors` | H3 stereo audio decoder for WAV or MP4 with sound |

Pass `--text-encoder-pack "$PACK"`, `--checkpoint` and `--vae-checkpoint`. Add `--audio-vae-checkpoint` for audio. The examples assume INT8 projection weights with BF16 activations. For BF16 weights use `--precision pruned-bf16`. Match `--dtype` to the checkpoint's compute dtype.

## Check the pack

Run `infeream inspect --pack "$PACK" --denoiser pruned-int8 --json` for the quickstart profile. Substitute your image denoiser as needed. The fingerprint tracks local file metadata and can change when you move the pack. The checksum manifests cover only the corresponding GGUF image packs. For video, use the [CPU plan](../README.md#video-and-audio) to check headers, tokenization and any input media.

[Profile limits](support-matrix.md) · [Troubleshooting](troubleshooting.md)
