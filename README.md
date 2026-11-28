# Infeream H3

![Infeream H3 logo](docs/assets/infeream-h3.svg)

![Python 3.12](https://img.shields.io/badge/Python-3.12-31576b) ![MiniMax H3 family](https://img.shields.io/badge/model_family-MiniMax_H3-296657) ![Developer preview](https://img.shields.io/badge/status-developer_preview-80501b)

Infeream H3 brings Infeream’s single-GPU streaming runtime to the MiniMax H3 model family. Its first integration, **H3 Image**, generates images from text and edits a single reference. The runtime streams weights through reusable GPU buffers and schedules the encoders, six sampling steps and decoder.

The tested configuration uses a 512 × 512 canvas on an NVIDIA RTX 4060 Ti with 8 GiB of device memory. You supply the model files. [Supported features and limits](SUPPORTED_FEATURES.md)

## Get started

From this repository, use a Python 3.12 environment with CUDA-enabled PyTorch. Install the package, then point `PACK` at your local H3 Q4 pack. The asset guide lists the upstream files and their exact revisions. [Prepare the pack](docs/assets.md)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
export PACK=/path/to/h3-q4-pack
infeream-h3 image --help
```

### Generate your first image

```bash
infeream-h3 image --pack "$PACK" --output boat.png \
  --prompt 'A small red boat on a quiet lake.' --seed 31001 > boat.json
```

### Select the Q8 image denoiser

Q4 is the default. To use Q8 for text-to-image, place the Q8 denoiser in the pack and select it explicitly. Both profiles use the same Q4 text encoder and VAE.

```bash
infeream-h3 image --denoiser q8 --pack "$PACK" --output teapot.png \
  --prompt 'A red teapot on a wooden table.' --seed 2026 > teapot.json
```

### Edit the generated boat

Use the first command's RGB PNG as the reference. This example asks for a monochrome photograph while preserving the scene.

```bash
infeream-h3 image --pack "$PACK" --reference-image boat.png --output monochrome.png \
  --prompt 'Make this a black-and-white photograph. Keep the boat, person, lake and trees in place.' \
  --seed 2026 > edit.json
```

For the opt-in 512 × 512 tile decoder, add `--edit-decoder quintic-v1` and choose a separate output filename for comparison. Omission or `--edit-decoder legacy-v1` uses the established pixels. The Python render entry point accepts the same choice as `edit_decoder`. Both choices require one Q4 edit reference. Edit reports and session diagnostics identify the choice in `edit_decoder`.

With the default decoder, the boat edit passed the visual checks for recoloring and scene preservation. Its language features and decoded color values exceeded component tolerances against the independent reference engine. Use the edit path with this fixture-specific limitation in mind. [Qualification details](SUPPORTED_FEATURES.md)

## Read a run report

Exit status 0 means the command published the PNG and wrote a JSON report to standard output. An allocator failure leaves the previous PNG in place and writes a JSON report (exit 3 for a reported CUDA out-of-memory error, 4 for an unverified outcome). Argument, file or startup errors exit with status 2 and print a diagnostic to standard error. The redirected report file may be empty in that case. Inspect `request_stage_order` for the executed stages, `allocator_limit.outcome` for the cap check, and `request_peak_reserved_bytes` for the PyTorch reservation peak. The allocator ceiling applies to the process's PyTorch allocator. Other device allocations and competing processes affect available memory.

For a missing file, check its location against the pack manifest. For an invalid reference, supply one 512 × 512 RGB image. For a CUDA startup error, verify that `python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'` reports the expected installation and a visible GPU.

[Contributing and tests](CONTRIBUTING.md) · [Agent guide](AGENTS.md) · [Source provenance](SOURCE_PROVENANCE.md)

The earlier `infeream-q4` command remains available for Q4 requests. Install this distribution and the upstream research package in separate virtual environments because both provide the internal `infeream` namespace. Public redistribution is pending maintainer review. [Release candidate](RELEASE_CANDIDATE.md)
