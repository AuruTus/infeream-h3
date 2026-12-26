# Working on Infeream H3

Read the [quickstart](README.md) and [profile limits](docs/support-matrix.md). Use Python 3.12, explicit public types and lowercase conventional commit subjects. Keep model files, private paths and research artifacts out of the package. Document behavior changes and add regression tests.

## Ownership

- `infeream.cli.router` registers the sole public executable, `infeream`, with `run`, `plan`, `inspect`, `capabilities` and `video`. Keep parsing and presentation in `infeream.cli.commands`. Plan and execute requests through `infeream.api`.
- Preserve the worker boundaries and synchronize decoder code from the pinned upstream H3 image workflow. Keep benchmarks, conversion tools and research options upstream. Community video planning uses greedy placement under the public resource budgets.
- Keep `comfyui/comfyui_infeream` separate from the wheel. Invoke inference through the installed CLI subprocess. When changing sockets or widgets, check saved graph compatibility and update `example_workflows/` and its schema tests. Ty resolves the adapter directly from `comfyui/`.
- Use explicit absolute imports throughout first-party Python code, including local, lazy and type-only imports. Never add wildcard imports or suppress TID252.

## Updating upstream

Start with `python scripts/sync_upstream.py check`. `UPSTREAM.lock` records the full Git revision, original source hashes and reviewed community deviations and additions. Use `check --source /path/to/infeream` for independent verification. Review changes before using `sync --source /path/to/infeream --commit FULL_SHA`. Commit reviewed deviation hashes with the corresponding sources and update the ownership test when the dependency set changes.

## Validation

Install the development environment and matching CLI as described in [CONTRIBUTING.md](CONTRIBUTING.md). Run these checks from the repository root.

```bash
export CUDA_VISIBLE_DEVICES=""
python scripts/sync_upstream.py check
python scripts/check_architecture.py
ruff check --config pyproject.toml infeream comfyui scripts tests
ruff format --check --config pyproject.toml infeream comfyui scripts tests
ruff check --config pyproject.toml --select TID252 --ignore-noqa .
ty check infeream/cli infeream/workflows/h3_image/edit_decoder.py comfyui/comfyui_infeream scripts
python -m pytest -q
```

Follow the [installed-wheel checks](CONTRIBUTING.md#installed-wheel-checks). Require zero skips for ComfyUI node and workflow tests in both trees. Report CPU validation separately from trained GPU results.
