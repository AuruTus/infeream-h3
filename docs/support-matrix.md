# Image profiles

Use Python 3.12 on Linux or WSL with CUDA-enabled PyTorch. The upstream edit measurements used an 8 GiB RTX 4060 Ti. Available device memory at request start determines admission.

| Task | Target | DiT | Requested native allocator ceiling |
|---|---|---|---|
| Q4 or Q8 text-to-image | 512² | BF16 | 2048 MiB |
| Q4 or Q8 text-to-image | Other admitted aligned targets | BF16 | 4096 MiB |
| Q4 edit, exact default | 512² | FP32 | 6144 MiB community ceiling |
| Q4 edit, experimental five-step FC1 | 512² | FP32 | 5120 MiB |
| Q4 edit, exact or experimental | 1024² or 2048² | FP32 | 6144 MiB |
| Q4 edit, exact | Other admitted aligned targets | FP32 | 6144 MiB |

Product targets include 1280 × 960 and 1920 × 1440. Target width and height are positive multiples of 32, at most 4096 on either edge and at most 4,194,304 pixels. Megapixels use 1,000,000 pixels per unit. The runtime rounds each scaled edge to the nearest aligned value with ties rounded up. The JSON report records the resulting area and absolute relative aspect-ratio deviation. Static admission uses geometry, sequence and tile estimates. Runtime admission enforces the native allocator ceiling.

For editing, supply one RGB image up to 16,777,216 source pixels and a separate PNG output. Preprocessing fits the source to a 1024-pixel long edge and extends edge pixels for alignment. The target may have a different area. The runtime rejects aspect-ratio changes beyond alignment rounding. The native decoder retains the community `legacy-v1` behavior. The alternate `--decoder quintic-v1` is limited to 512² exact edits.

`--fc1-precision tf32_first_five` changes only the gate/value projection in solver steps 1–5. Step 6 uses exact FP32. The experimental policy remains restricted to 512², 1024² and 2048². Larger targets and the experimental policy require the full profile cap, one dense slot and 256-row FFN chunks. Direct CLI requests select the corresponding cap from the table.

## Installed-wheel qualification

The installed H3 CLI built from `7844457c14b6b93366e6c836dc30554d3a628f28` published RGB PNGs at both rectangular sizes on an 8 GiB RTX 4060 Ti. The ComfyUI node then used the wheel built from `b6447cd0d82d5cace2298f9b8f50a12ea249d561` for Q8 generation and Q4 editing at both sizes. The returned IMAGE tensors matched the published RGB8 hashes. All eight requests completed with zero allocator retries and zero OOMs.

| Request | Peak reserved at 1280 × 960 | Peak reserved at 1920 × 1440 | Allocator ceiling |
|---|---:|---:|---:|
| Q4 or Q8 text-to-image, red boat, seed 31001 | 1644 MiB | 1672 MiB | 4096 MiB |
| Q4 exact FP32 edit, blue teapot, seed 2026 | 2262 MiB | 2570 MiB | 6144 MiB |

The edits used one 768 × 576 RGB reference, preprocessed to 1024 × 768. The 1920 × 1440 node requests used 2.76 megapixels. Both edited outputs matched the CLI fixtures pixel for pixel.

On an RTX 4060 Ti (8 GiB), the wheel built from `8dd74eaa` reproduced the archived decoded RGB hashes for all ten trained requests: Q4 and Q8 text generation, both 512² boat edit decoders, and exact and five-step teapot edits at 512², 1024² and 2048². All ten completed with zero allocator retries and zero OOMs. The teapot edits peaked at 2112, 2338 and 3030 MiB reserved respectively, identical across the two precision policies. Qualification covers these fixtures. Quality on other inputs and repeatable end-to-end speedup remain open.

An external workflow adapter can use `infeream.api.plan` and `infeream.api.execute` with the profiles above. Keep allocator admission, sampler execution and PNG publication in the installed runtime. Capped requests require a fresh CUDA allocator, so an application that already owns a CUDA context should launch the community CLI in a fresh process.
