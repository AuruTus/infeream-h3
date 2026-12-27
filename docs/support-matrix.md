# H3 runtime capabilities

Use Python 3.12 on Linux or WSL with CUDA-enabled PyTorch. Run `infeream capabilities --json` to list implemented choices. Check an individual request with `infeream plan --json`. Its capability assessment separates implementation support, qualification for the exact deployment and fixture, and static memory eligibility. Free device memory and the allocator's enforced limit are checked during execution.

## GGUF images

| Task | Packed DiT | Dense precision | Decoder assembly | Geometry | Default native allocator cap |
|---|---|---|---|---|---|
| Text-to-image | Q4, Q8 | BF16 | Native | Aligned targets | 2048 MiB at 512², otherwise 4096 MiB |
| Single-reference edit | Q4 | FP32 highest | Native, legacy-v1, quintic-v2 | Aligned targets | 6144 MiB |
| Single-reference edit | Q4 | TF32 first five | Native, legacy-v1, quintic-v2 | Aligned targets | 5120 MiB at 512², otherwise 6144 MiB |
| Single-reference edit | Q8 | FP32 highest | Native, legacy-v1, quintic-v2 | Aligned targets | Geometry-dependent, reported by plan |
| Single-reference edit | Q4, Q8 | Same edit precisions as above | Quintic-v1 | 512² | Same cap as the corresponding edit |

Width and height must be positive multiples of 32, at most 4096 on either edge and at most 4,194,304 pixels. Megapixels use 1,000,000 pixels per unit. The runtime rounds each scaled edge to the nearest aligned value with ties rounded up. Supply one RGB reference up to 16,777,216 pixels and a separate PNG output. Preprocessing fits the reference to a 1024-pixel long edge and extends edge pixels for alignment. The edit target keeps the source aspect ratio within alignment rounding.

Q8 edits stream their wider packed weights through one FP32 dense block slot. The budget model accounts for staging, joint sequence activations, reference geometry and VAE assembly. TF32 first five changes the FC1 gate/value projection in steps 1–5 in an isolated worker. FC2 and step 6 retain FP32 highest. Quintic-v2 uses normalized overlap weights on aligned rectangular tiles and delegates its 512² output to the frozen quintic-v1 path. Both use the model pack’s VAE. Native and legacy-v1 select the standard edit assembly.

## Pruned images

| Denoiser | Tasks | Precision | Assembly | Default dense slots |
|---|---|---|---|---|
| `pruned-int8` | Text or ordered RGB references | INT8 ConvRot | Native | 2 |
| `pruned-bf16` | Text or ordered RGB references | BF16 | Native | 1 |

The direct CLI profile supplies 3584 MiB allocator, 24 MiB pinned and 7168 MiB host budgets. Slot selection depends on those budgets. In version 1 TOML, supply all three under `[budget]` as `allocator_cap_mib`, `pinned_budget_mib` and `host_budget_mib`. Put ordered paths in `[request]` as `references = ["source.png", "style.png"]`. A single `reference_image` also works. Use one representation per request. Planning opens each reference and checks the first picture against the requested aspect ratio.

Direct image requests accept `--allocator-cap-mib`, `--pinned-budget-mib`, `--host-budget-mib` and `--dit-slots` to override profile defaults. For pruned images, repeat `--lora PATH[:STRENGTH]` in application order. The default strength is 1. The planner validates the adapter headers against the denoiser. GGUF profiles support the allocator override and retain their own planner restrictions.

In `capabilities --json`, use `tasks.<task>.profiles.<denoiser>` to find valid precision and decoder choices. The task lists summarize all denoisers. For an exact edit assessment, pass `--task reference_edit`, `--denoiser`, the target dimensions and each `--reference-image`. The shared policy schema retains GGUF defaults for compatibility. FC1 overrides, GGUF cache settings and tile assemblies have no role in pruned execution. The planner rejects TF32 and non-native assemblies. A supported pruned plan reports static admission as `not_evaluated`. Version 1 numerical receipts cover GGUF only.

## Video and audio

`infeream video` and the Python video API require a denoiser checkpoint, video VAE, nonempty prompt, text encoder pack and output directory. Planning reads checkpoint headers, tokenizes the prompt and inspects reference media. Execution revalidates the plan. Choose dimensions on the same 32-pixel grid as images. Frame counts are 1 or 5 + 17k for nonnegative k at 24 fps. Match `--dtype` to the checkpoint. CUDA uses `float16` or `bfloat16`.

| Mode | Additional inputs |
|---|---|
| Text-to-video | None |
| Image-to-video | `--keyframe` and optionally `--last-keyframe` with a full encoder VAE. Two endpoints require multiple frames. |
| Reference-to-video | Ref2VA checkpoint and full encoder VAE. Repeat `--reference-image` or `--reference-video` without keyframes. Images precede videos, retaining order in each group. Video references use the longest available 1, 5 or 22 frame prefix and ignore sound. |
| Generated audio | Supply `--audio-vae-checkpoint` with `--output-wav` for 32 kHz stereo PCM, `--output-mp4` for muxed sound, or both. |

`--max-bytes` bounds the logical tensor estimate. Use `--device-bytes`, `--pinned-bytes` and `--host-bytes` for separate pool limits. Optional `--precision pruned-int8` or `--precision pruned-bf16` verifies all main block projection weights at planning and revalidation. Use `--dtype bfloat16` for BF16 compute, including INT8 weights with BF16 activations. Repeat `--lora PATH[:STRENGTH]` for compatible video adapters. The JSON plan includes phase envelopes and scheduling decisions. Estimates do not guarantee device availability.

`--host-weight-slots` defaults to 2. With this setting, eligible text-to-video requests can use 3 slots when the rounded pinned allocation stays the same and the full request fits the budgets. This requires native INT8 ConvRot weights, BF16 compute and `sparse_stream_kv` on CUDA. The greedy plan must fit full-width attention with zero or three cached device blocks and no cached host blocks. Check the top-level `host_weight_slots` and `stream_qkv` fields in the JSON plan. A failed third-slot allocation can fall back to two slots. Set `--host-weight-slots 1` to reduce staging memory.

Use a fresh output directory and keep all output paths separate from inputs. Reusing a directory replaces the previous contiguous numbered PNG sequence, including any surplus frames from a longer run. The run report includes hashes of encoded PNG frames and, when requested, the WAV file. MP4 uses ffmpeg if available and PyAV otherwise.

The release candidate has CPU fixture coverage. The following measurements apply only to the listed earlier revisions.

## Historical rectangular edit results

The wheel from H3 `cc404e80a36fabd5dbf2f367ddf558aacd610d6b` used Core `6f7c86be2fac3bb5e83330f4ab7c12f5a246a52b`, PyTorch 2.14.0+cu130 and an 8 GiB RTX 4060 Ti. Each row used the same 768 × 576 teapot reference, seed 2026 and standard decoder. PSNR compares the published RGB8 output with the Q4 FP32 edit at the same size.

| Target | Q4 exact / TF32 cap | Q8 exact cap | Peak reserved (all three) | TF32 PSNR | Q8 PSNR |
|---|---:|---:|---:|---:|---:|
| 1280 × 960 | 6144 MiB | 3072 MiB | 2262 MiB | 62.28 dB | 33.83 dB |
| 1920 × 1440 | 6144 MiB | 3584 MiB | 2570 MiB | 68.01 dB | 27.89 dB |

Both Q4 FP32 baselines matched their frozen RGB8 hashes. The rectangular TF32 and Q8 choices have trained execution and numerical comparisons on this fixture. Product-wide quality tolerances remain open. All three profiles recolored a separate tabletop object at 1920 × 1440. At 512² Quintic v2 reproduced v1's FP32 decoder pixels and the frozen boat RGB8 hash. At 1280 × 960 an independent float64 assembly of all 35 trained tiles agreed with the v2 decoder within 2.78 × 10⁻⁷ per color value. The separate ComfyUI Generate node reproduced the Q4 and Q8 512² RGB8 fixtures from the installed CLI.

## Earlier installed-wheel qualification

The installed H3 CLI built from `7844457c14b6b93366e6c836dc30554d3a628f28` published RGB PNGs at both rectangular sizes on an 8 GiB RTX 4060 Ti. The ComfyUI node then used the wheel built from `b6447cd0d82d5cace2298f9b8f50a12ea249d561` for Q8 generation and Q4 editing at both sizes. The returned IMAGE tensors matched the published RGB8 hashes. All eight requests completed with zero allocator retries and zero OOMs.

| Request | Peak reserved at 1280 × 960 | Peak reserved at 1920 × 1440 | Allocator ceiling |
|---|---:|---:|---:|
| Q4 or Q8 text-to-image, red boat, seed 31001 | 1644 MiB | 1672 MiB | 4096 MiB |
| Q4 exact FP32 edit, blue teapot, seed 2026 | 2262 MiB | 2570 MiB | 6144 MiB |

The edits used one 768 × 576 RGB reference, preprocessed to 1024 × 768. The 1920 × 1440 node requests used 2.76 megapixels. Both edited outputs matched the CLI fixtures pixel for pixel.

On an RTX 4060 Ti (8 GiB), the wheel built from `8dd74eaa` reproduced the archived decoded RGB hashes for all ten trained requests: Q4 and Q8 text generation, both 512² boat edit decoders, and exact and five-step teapot edits at 512², 1024² and 2048². All ten completed with zero allocator retries and zero OOMs. The teapot edits peaked at 2112, 2338 and 3030 MiB reserved respectively, identical across the two precision policies. Qualification covers these fixtures. Quality on other inputs and repeatable end-to-end speedup remain open.

An external workflow adapter can use `infeream.api.plan` and `infeream.api.execute` with the profiles above. Keep allocator admission, sampler execution and PNG publication in the installed runtime. Capped requests require a fresh CUDA allocator, so an application that already owns a CUDA context should launch the community CLI in a fresh process.
