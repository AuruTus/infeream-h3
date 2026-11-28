# Working on Infeream H3

This repository brings Infeream to the MiniMax H3 family. The supported entry point is `infeream-h3`; its first model command is `image`. Keep task support and denoiser quantization explicit for each model. Start with the [quickstart](README.md) and [capability matrix](SUPPORTED_FEATURES.md). Use the [source provenance](SOURCE_PROVENANCE.md) to find the origin of extracted modules.

## Where to change code

Trace a request from the CLI to the H3 workflow before changing its behavior. H3 conditioning, latent packing, sampler heads and decoder color handling belong with the model integration. Generic DAG and allocator code owns ordering, buffer lifetime and resource evidence. GGUF loading owns packed tensor reads. Shared runtime improvements should also be coordinated with upstream Infeream; record the imported revision when transferring a fix.

## Validation

Start with the CPU suite in [CONTRIBUTING.md](CONTRIBUTING.md). Treat synthetic CPU checks, installed-package checks and real GPU renders as distinct results. Run GPU tests sequentially using the fixed profiles. Verify imports outside the checkout when packaging changes. For numerical changes, retain the six-step schedule, independent references, actual caps and existing thresholds. Review changed edit pixels explicitly. Failed requests must preserve valid existing images.

Use `Optional` and `Union` for type annotations, and keep commits small with lowercase conventional subjects. Build public tests with synthetic inputs or an explicitly supplied local pack. Keep weights, raw tensors, benchmark captures, local machine paths and credentials out of commits and distribution archives. Review provenance and notices for new dependencies and external material.

The CLI lives in `infeream/cli.py`. Follow a request into `infeream/workflows/h3_image/` for the image generation and editing phase graphs and their shared session. `infeream/adapters/h3/` binds the model assets, `infeream/quant/gguf/` reads the packed weights, and `infeream/runtime/` runs the pipeline and checks the allocator. Use `SOURCE_PROVENANCE.md` when tracing code back to the research implementation.
