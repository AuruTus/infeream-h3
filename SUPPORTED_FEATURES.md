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

Text generation has same-checkpoint RGB controls. The single-reference edit graph joins vision/text conditioning and reference VAE encoding before sampling, then decodes and publishes the target image. Original and mirrored teapots passed the reference component checks in the upstream implementation. Bicycle recoloring and the monochrome boat edit passed visual checks on the tested subjects. The boat exceeded numerical tolerances against the stock engine at the Qwen output and during target decoding. The preview uses the established decoder and sampling arithmetic. Image fidelity on other subjects and seeds remains unqualified.

The package's installed-wheel checks and release limitations are recorded separately from these upstream results. [Release candidate](RELEASE_CANDIDATE.md)
