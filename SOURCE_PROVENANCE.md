# Source and redistribution status

**Public distribution requires rights-holder review.** The local extraction traces to AuruTus/infeream revision `f34d5e9e4aa26f080aa6ec8b259410adade09745`. Git credits AuruTus for the runtime history. The research tree at that revision supplies no project-wide license or contributor-rights record. The maintainer must confirm ownership, authority to license contributions and the intended grant for project-owned work. Attribution in this file and NOTICE does not settle those questions. [Research source](https://github.com/AuruTus/infeream/tree/f34d5e9e4aa26f080aa6ec8b259410adade09745)

| Source area | Origin and review boundary |
| --- | --- |
| Generic execution, file I/O, memory accounting, DAG and publication utilities | Project Python code in the research history. The GGUF reader/unpacker also relies on published GGML block layouts and externally installed GGUF/Triton implementations. Review the unpacking and CUDA kernels against the original format implementations before granting redistribution. |
| Model modules, H3 adapters and generation/editing workflows | Project PyTorch and Triton implementations of H3 Image and Qwen3-VL behavior. They use upstream architecture, weight mapping, patch packing, rotary conventions, sampling constants, quantized operand arithmetic, reference preprocessing and VAE tile semantics. The sampler’s six-step schedule matches MiniMax's published PDD configuration byte-for-value. H3-specific source needs a separate review for model-license applicability and any upstream adaptations. |
| Product entry point, packaging, tests and documentation | AuruTus project extraction and product-specific changes. Public test inputs are constructed locally. Synthetic examples do not confer rights in downloaded assets or generated model outputs. |

The edit vision Triton operator reproduces reverse-tile attention behavior from the stock CUDA engine. Its CuTe reference file carries a separate BSD-3-Clause header crediting Tri Dao and FlashAttention v2.8.3. NOTICE includes that header in addition to the repository-level license texts. Review this translation specifically. [Pinned CuTe source and original notice](https://github.com/leejet/stable-diffusion.cpp/blob/532d2c15c430a785a712b2d94281f04e733008a4/src/core/cuda/cute_attention.cu#L1-L36)

The comparison implementations were Diffusers (the H3 Image transformer and VAE source headers credit the MiniMax and HuggingFace teams, Apache-2.0), Transformers/Qwen3-VL, stable-diffusion.cpp (MIT), and its GGML fork (MIT). Their source trees and native reference executables are external to this package. Determine which portions, if any, require upstream license copies, change notices or additional permission in the final distribution. Do not assume a behavioral port is free of third-party obligations. [Diffusers transformer](https://github.com/huggingface/diffusers/blob/e24786a5d347439a2847be74c4a61405426fbb42/src/diffusers/models/transformers/transformer_minimax_h3_image.py) · [Diffusers license](https://github.com/huggingface/diffusers/blob/e24786a5d347439a2847be74c4a61405426fbb42/LICENSE) · [Transformers](https://github.com/huggingface/transformers) · [stable-diffusion.cpp license](https://github.com/leejet/stable-diffusion.cpp/blob/532d2c15c430a785a712b2d94281f04e733008a4/LICENSE) · [GGML license](https://github.com/leejet/ggml/blob/eeda9ec48fc84a3df0bb9dcc19ae9053075a2539/LICENSE)

For the extracted Python modules, the source path is the same relative path at the pinned research revision, with the CLI move described below. The synthetic DAG and VAE tests originate at the corresponding research test paths. The public CLI, device smoke and denoiser-selection tests, logo and guides were prepared for this extraction.

The family CLI in `infeream/cli.py` adapts the project’s existing `infeream/q4.py`; the former module path remains a compatibility entry point. Q4 and Q8 select different packed image denoisers. Q8 text-to-image reuses the same Q4_K_M text/vision encoder, native VAE, GGUF reader and existing Q8_0 unpack kernel. These interface and asset-selection changes come from the project. [Source CLI](https://github.com/AuruTus/infeream/blob/f34d5e9e4aa26f080aa6ec8b259410adade09745/infeream/q4.py) · [Source unpacker](https://github.com/AuruTus/infeream/blob/f34d5e9e4aa26f080aa6ec8b259410adade09745/infeream/quant/gguf/cuda.py)

The optional edit decoder and shared tile weights in `workflows/h3_image/{edit_decoder,tiles}.py` come from research commit `dff0a323ef2de16fa6535439d732f547058bd1da`. The public selection adapts the reviewed `e23c09a9f521172190bf88e452f09540472e4257` session integration.

## External assets

Users obtain the separately licensed assets and retain their original agreements and notices with the pack.

| Asset | Pinned origin and terms |
| --- | --- |
| Q4_K_M and Q8_0 image DiTs | Two quantizations listed in the same pinned converter notice. MiniMax model, Comfy-Org pruned/factorized modulation, Unsloth GGUF quantization. The converter supplies the H3 Image Community License and its modification notice. [License](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/blob/0d25c7349e007529691bbc0f4426b579fce7de01/LICENSE) · [Notice](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/blob/0d25c7349e007529691bbc0f4426b579fce7de01/NOTICE) |
| Image VAE, tokenizer, configs and processor | Official MiniMax-H3-Image release, H3 Image Community License dated November 10, 2026. Preserve its pinned copy separately from the converter's copy. [License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE) · [PDD schedule](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/pdd_config.json) |
| Combined Qwen text/vision encoder | Unsloth identifies the underlying Qwen3-VL-32B as Apache-2.0 and describes its quantization of the model supplied by MiniMax. Its repository also ships the separate MiniMax H3 Community License dated August 2, 2026. Retain both the component attribution and the converter's notices. [H3 license](https://huggingface.co/unsloth/MiniMax-H3-GGUF/blob/babc040eff0084465460ead58fdb8ec44296f8dd/LICENSE) · [Converter notice](https://huggingface.co/unsloth/MiniMax-H3-GGUF/blob/babc040eff0084465460ead58fdb8ec44296f8dd/NOTICE) |

Both MiniMax agreements cover defined works including inference-supporting code made available by MiniMax. They restrict territory (excluding the EU, UK, Republic of Korea and US), incorporate an acceptable-use policy and specify licence-copy, attribution and modification-notice conditions. The pinned Image agreement calls for prior authorization for third-party hosted services or annualized revenue over USD 1 million under its affiliate definition. The H3 agreement has a different annual commercial-revenue threshold of USD 20 million. Consult the applicable full texts before deployment or redistribution. Whether any extracted H3-specific code is a covered work, and whether public distribution in the proposed territories is permitted, remain open. Omitting the weight files does not resolve either question.

## Installed software dependencies

The installer resolves these third-party distributions externally. Inspect the dependency wheels' own license files, including bundled libraries. A future installer or container that redistributes those packages needs its own dependency and notice inventory. Version constraints live in `pyproject.toml`.

| Dependency | Purpose | License information for the reviewed version |
| --- | --- | --- |
| PyTorch 2.14.0 | Tensors, kernels and CUDA allocator | The installed CUDA build declares Apache-2.0, Apache-2.0 WITH LLVM-exception, BSD-2-Clause, BSD-3-Clause, BSL-1.0 and MIT components. Preserve its full distributed LICENSE and third-party notices. [PyTorch licensing](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| Triton 3.8.0 | Compilation of project kernel source | MIT. [License](https://github.com/triton-lang/triton/blob/main/LICENSE) |
| gguf 0.17.1 | GGUF format and decoding support | MIT. [Distribution](https://pypi.org/project/gguf/0.17.1/) |
| safetensors 0.8.0 | Checkpoint I/O | Apache-2.0. [License](https://github.com/huggingface/safetensors/blob/main/LICENSE) |
| tokenizers 0.23.3 | Load the user-provided tokenizer | Apache-2.0. [License](https://github.com/huggingface/tokenizers/blob/main/LICENSE) |
| NumPy (reviewed 2.3.5) | Tensor/array I/O and CPU preprocessing | BSD-3-Clause for NumPy; its binary distribution contains additional component notices. [License](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| Pillow (reviewed 13.0.0) | RGB input and PNG publication | MIT-CMU; see Pillow's binary dependency notices. [License](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |
| setuptools (build), pytest (optional tests) | Build and test tooling | Both declare MIT. [setuptools](https://github.com/pypa/setuptools/blob/main/LICENSE) · [pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |

The Linux CUDA driver and CUDA-enabled PyTorch stack have separate NVIDIA and bundled-component terms. The preview wheel ships project Python modules, not the driver, CUDA toolkit, model pack or these dependency distributions.
