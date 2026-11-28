# Supported features

| Model and task | Preview status | Tested configuration |
| --- | --- | --- |
| H3 Image · text to image, Q4 | Supported in the tested configuration | Q4 image DiT, BF16 DiT compute, 512 × 512 RGB output, 2048 MiB process allocator ceiling |
| H3 Image · text to image, Q8 | Qualified on the release wheel | Q8_0 DiT, Q4_K_M text encoder, BF16 DiT compute, 512 × 512 RGB output, 2048 MiB ceiling |
| H3 Image · single-reference edit, Q4 | Developer preview with fixture-specific numerical qualification | One 512 × 512 RGB input, Q4 image DiT, FP32 DiT compute, 512 × 512 RGB output, 6144 MiB ceiling |
| H3 Image · Q8 editing, multiple references, masks, larger canvases and additional weight formats | Outside this preview | Each combination requires independent qualification |
| Other MiniMax H3 family integrations, including video and audio | Outside this preview | Separate model and task implementation required |

Model family, task and weight format are independent choices. This release implements MiniMax H3 Image. Other H3 integrations and additional weight formats need their own input contracts, fixtures and installed-wheel checks.

The reference environment is Linux on WSL2, Python 3.12.4, PyTorch 2.14.0 with CUDA 13.0, and one NVIDIA RTX 4060 Ti with 8 GiB VRAM. Both workflows use projection-streamed Qwen, the six-step H3 schedule, and one request per CLI invocation. A process allocator ceiling measures memory under a specific hardware and software configuration. It does not establish a minimum physical GPU size.

## What has been checked

Text generation has same-checkpoint RGB controls. The single-reference edit graph joins vision/text conditioning and reference VAE encoding before sampling, then decodes and publishes the target image. Original and mirrored teapots passed the reference component checks in the upstream implementation. Upstream visual checks passed for bicycle recoloring in both orientations and for the monochrome boat edit. In separate comparisons against the stock engine, the default legacy decoder exceeded the preset tolerances for all three fixtures on identical target latents. Qwen conditioning passed for the original bicycle and exceeded its tolerances for the mirrored bicycle and boat. The reference VAE and all six sampler steps passed on each fixture with their reference inputs. The opt-in `quintic-v1` converts each decoded tile to RGB before weighting overlap pixels on both axes. The five upstream 512 × 512 edit fixtures passed the common-latent decoder gates and matched independent CPU assembly in RGB8; complete edit pixels differ from legacy. Conditioning and sampler arithmetic are shared by both decoders. Compare RGB goldens only with matching decoder, prompt, source RGB, seed, and checkpoint. Image fidelity on other subjects and seeds remains unqualified.

The package's installed-wheel checks and release limitations are recorded separately from these upstream results. [Release candidate](RELEASE_CANDIDATE.md)
