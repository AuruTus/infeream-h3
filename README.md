# Infeream H3

![Infeream H3 logo](docs/assets/infeream-h3.svg)

![Python 3.12](https://img.shields.io/badge/Python-3.12-31576b) ![H3 Image Q4](https://img.shields.io/badge/H3_Image-Q4-296657) ![Developer preview](https://img.shields.io/badge/status-developer_preview-80501b)

Generate and edit images with MiniMax H3 Image on a single GPU. Infeream streams weights through reusable GPU buffers and orders the encoders, six sampling steps and decoder through an execution graph. This developer preview introduces the H3 application of Infeream's streaming runtime.

The tested configuration uses a 512 × 512 canvas on an NVIDIA RTX 4060 Ti with 8 GiB of device memory. You supply the model files. [Supported features and limits](SUPPORTED_FEATURES.md)

## Get started

From this repository, use a Python 3.12 environment with CUDA-enabled PyTorch. Install the package, then point `PACK` at your local H3 Q4 pack. The asset guide lists the upstream files and their exact revisions. [Prepare the pack](docs/assets.md)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
export PACK=/path/to/h3-q4-pack
infeream-q4 --help
```

### Generate your first image

```bash
infeream-q4 --pack "$PACK" --output boat.png \
  --prompt 'A small red boat on a quiet lake.' --seed 31001 > boat.json
```

### Edit the generated boat

Use the first command's RGB PNG as the reference. This example asks for a monochrome photograph while preserving the scene.

```bash
infeream-q4 --pack "$PACK" --reference-image boat.png --output monochrome.png \
  --prompt 'Make this a black-and-white photograph. Keep the boat, person, lake and trees in place.' \
  --seed 2026 > edit.json
```

The boat edit passed the visual checks for recoloring and scene preservation. Its language features and decoded color values exceeded component tolerances against the independent reference engine. Use the edit path with this fixture-specific limitation in mind. [Qualification details](SUPPORTED_FEATURES.md)

## Read a run report

The command publishes the output PNG after its checks succeed. Standard output contains JSON. Inspect `request_stage_order` for the executed stages, `allocator_limit.outcome` for the cap check, and `request_peak_reserved_bytes` for the PyTorch reservation peak. The allocator ceiling applies to the process's PyTorch allocator. Other device allocations and competing processes affect available memory.

For a missing file, check its location against the pack manifest. For an invalid reference, supply one 512 × 512 RGB image. For a CUDA startup error, verify that `python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'` reports the expected installation and a visible GPU.

[Contributing and tests](CONTRIBUTING.md) · [Agent guide](AGENTS.md) · [Source provenance](SOURCE_PROVENANCE.md)

Use a separate virtual environment for this distribution and the upstream research package: both install the internal `infeream` namespace. Public redistribution is pending maintainer review. [Release candidate](RELEASE_CANDIDATE.md)
