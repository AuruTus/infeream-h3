# Prepare the H3 Image Q4 pack

Use an existing authorized pack or obtain the files below from the named repositories at the pinned revisions. Review each provider's terms and retain its license and notices. The two GGUFs and the VAE together occupy about 31 GiB. The commands in the quickstart use these quantized weights directly.

| Folder in your pack | Files to obtain, preserving their relative paths | Pinned source |
| --- | --- | --- |
| `dit/` | `minimax_h3_image_pruned-Q4_K_M.gguf` | [Unsloth H3 Image GGUF](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/tree/0d25c7349e007529691bbc0f4426b579fce7de01) |
| `text/` | `qwen3vl_32b_minimax_h3-Q4_K_M.gguf` | [Unsloth H3 GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF/tree/babc040eff0084465460ead58fdb8ec44296f8dd) |
| `image/` | `vae/diffusion_pytorch_model.safetensors`, `vae_diffusers/config.json`, `text_encoder/config.json`, `tokenizer/tokenizer.json`, `processor/preprocessor_config.json` | [MiniMax H3 Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/8ced60068623def5b74b4d10558117cb61d6482d) |

Set `PACK` to the directory containing `dit/`, `text/` and `image/`. To verify the files offline on Linux, start at the product repository root and run the following. Checking the two GGUFs reads their full contents.

```bash
sums="$(pwd)/docs/pack.sha256"
(cd "$PACK" && sha256sum -c "$sums")
```

A missing processor usually indicates that the `image/` assets were flattened or taken from a different revision. A digest mismatch identifies the file to reacquire. The CLI expects these exact model families and uses six sampling steps. [Run a request](../README.md)
