# Working on Infeream H3

Read [the quickstart](README.md) and [profile limits](docs/support-matrix.md). The sole public executable, `infeream`, registers `run`, `plan`, `inspect`, `capabilities` and `video` in `infeream.cli.router`. Keep argument parsing and presentation in `infeream.cli.commands`. Synchronize decoder code from the pinned upstream H3 image workflow. Plan and execute requests through the public Application API. Benchmarks and research tooling belong in the upstream repository.

## Updating upstream

Start with `python scripts/sync_upstream.py check`. `UPSTREAM.lock` records the full Git revision and source hashes, including release-owned additions and deviations. Use `check --source /path/to/infeream` for independent verification. Review upstream changes before using `sync --source /path/to/infeream --commit FULL_SHA`. Review local changes in the ordinary source files and commit their reviewed hashes alongside them.

## Validation

Run `python scripts/check_architecture.py`, `ruff check --config pyproject.toml infeream comfyui scripts tests`, `ruff format --check --config pyproject.toml infeream comfyui scripts tests`, `ty check infeream/cli infeream/workflows/h3_image/edit_decoder.py comfyui/comfyui_infeream scripts` and `CUDA_VISIBLE_DEVICES='' python -m pytest -q`. Follow [the installed-wheel checks](CONTRIBUTING.md). Use Python 3.12, explicit public types and lowercase conventional commit subjects. Keep model files, private paths and research artifacts out of the package. Update user documentation when behavior changes.

Keep ComfyUI inference behind the installed CLI subprocess. Ty resolves `comfyui_infeream` directly from the `comfyui/` search path.

## Import convention

Use explicit absolute imports throughout first-party Python code, including local, lazy and type-only imports. Preserve module and worker dependency boundaries. Never add wildcard imports or suppress TID252. Before completion, run `ruff check --config pyproject.toml --select TID252 --ignore-noqa .` and `python scripts/check_architecture.py`.
