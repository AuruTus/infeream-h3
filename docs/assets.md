# Prepare local H3 assets

## GGUF image pack

Use an existing authorized pack or obtain the files below from the named repositories at the pinned revisions. Review each provider's terms and retain its license and notices. For the default Q4 profile, the two GGUFs and the VAE together occupy about 31 GiB. The commands in the quickstart use these quantized weights directly.

| Folder in your pack | Files to obtain, preserving their relative paths | Pinned source |
| --- | --- | --- |
| `dit/` | `minimax_h3_image_pruned-Q4_K_M.gguf` | [Unsloth H3 Image GGUF](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/tree/0d25c7349e007529691bbc0f4426b579fce7de01) |
| `text/` | `qwen3vl_32b_minimax_h3-Q4_K_M.gguf` | [Unsloth H3 GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/babc040eff0084465460ead58fdb8ec44296f8dd) |
| `image/` | `vae/diffusion_pytorch_model.safetensors`, `vae_diffusers/config.json`, `text_encoder/config.json`, `tokenizer/tokenizer.json`, `processor/preprocessor_config.json` | [MiniMax H3 Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/8ced60068623def5b74b4d10558117cb61d6482d) |

For Q8 generation, use `dit/minimax_h3_image_pruned-Q8_0.gguf` (22,026,760,928 bytes) from the same pinned image GGUF repository. Only the DiT checkpoint changes. A Q8-only installation can omit the Q4 DiT if you only generate from text. To keep both profiles, put both denoisers in `dit/`.

Set `PACK` to the directory containing `dit/`, `text/` and `image/`. To verify the files offline on Linux, start at the product repository root and run the following. Choose `pack.sha256` for the default Q4 profile or `pack-q8.sha256` for the Q8 profile. Checking the two GGUFs reads their full contents.

```bash
sums="$(pwd)/docs/pack.sha256"
(cd "$PACK" && sha256sum -c "$sums")
```

A missing processor usually indicates that the `image/` assets were flattened or taken from a different revision. A digest mismatch identifies the file to reacquire. The CLI expects these exact model families and uses six sampling steps. [Run a request](../README.md)


## Pruned image pack

Keep the Qwen GGUF in `text/` and the tokenizer, text encoder config and VAE config in `image/` as above. Editing also needs the processor config. Supply these external Safetensors files for the selected profile.

| Component | Path under the pack |
|---|---|
| Pruned INT8 | `diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors` |
| Pruned BF16 | `diffusion_models/minimax_h3_image_pruned_bf16.safetensors` |
| Shared pruned VAE | `vae/minimax_h3_image_vae_fp16.safetensors` |

INT8 also accepts the older `minimax_h3_image_pruned_int8_convrot256.safetensors` when the primary file is absent. `inspect` reports a local stat fingerprint for the selected generation files. It does not validate the model bytes or qualify an edit.

## Video checkpoints

Pass local files directly using `--checkpoint`, `--vae-checkpoint` and optionally `--audio-vae-checkpoint`. Use a compatible H3 video denoiser and stock FP16 video VAE. The image pack supplies Qwen weights, tokenizer and text encoder config through `--text-encoder-pack`. The wheel contains no checkpoints. The image checksum manifests above apply only to their respective GGUF packs.
