# Working on Infeream H3

Start with the [README](README.md) for supported models, commands, and pack setup. The public CLI is `infeream-h3 image`. The legacy `infeream-q4` entry point also serves Q4 callers.

## Code map

- `infeream/cli.py` handles the family CLI.
- `infeream/workflows/h3_image/` coordinates generation and editing. Keep H3 conditioning, sampler heads, and decoder behavior with the model integration.
- `infeream/adapters/h3/` binds model assets. `infeream/quant/gguf/` reads packed weights.
- `infeream/runtime/` handles DAG execution, buffer lifetimes, and allocator checks.

## Making changes

Use `Optional` and `Union` for type hints and lowercase conventional commit subjects. Run the CPU suite with `CUDA_VISIBLE_DEVICES='' python -m pytest -q`. Run GPU checks serially. For packaging changes, test the installed wheel outside the checkout. [Contributor instructions](CONTRIBUTING.md)

Preserve the six-step sampling schedule, default decoder pixels, allocator caps, and existing PNG on failure. Check numerical changes against the matching independent reference. Keep model weights, raw captures, private paths, and credentials out of commits and packages.
