# Supported features

| Request | Preview status | Tested configuration |
| --- | --- | --- |
| Generate from text | Supported in the tested configuration | Q4 image DiT, BF16 DiT compute, 512 × 512 RGB output, 2048 MiB process allocator ceiling |
| Edit one reference | Developer preview with fixture-specific numerical qualification | One 512 × 512 RGB input, Q4 image DiT, FP32 DiT compute, 512 × 512 RGB output, 6144 MiB ceiling |
| Q8, automatic planning, larger canvases, multi-reference editing, mask-conditioned editing, video and audio | Outside this preview | Separate product qualification required |

The reference environment is Linux on WSL2, Python 3.12.4, PyTorch 2.14.0 with CUDA 13.0, and one NVIDIA RTX 4060 Ti with 8 GiB VRAM. Both workflows use projection-streamed Qwen, the six-step H3 schedule, and one request per CLI invocation. A process allocator ceiling measures memory under a specific hardware and software configuration. It does not establish a minimum physical GPU size.

## What has been checked

Text generation has same-checkpoint RGB controls. The single-reference edit graph joins vision/text conditioning and reference VAE encoding before sampling, then decodes and publishes the target image. Original and mirrored teapots passed the reference component checks in the upstream implementation. Bicycle recoloring and the monochrome boat edit passed visual checks on the tested subjects. The boat exceeded numerical tolerances against the stock engine at the Qwen output and during target decoding. The preview uses the established decoder and sampling arithmetic. Image fidelity on other subjects and seeds remains unqualified.

The package's installed-wheel checks and release limitations are recorded separately from these upstream results. [Release candidate](RELEASE_CANDIDATE.md)
