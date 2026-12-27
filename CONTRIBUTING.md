# Contributing to Infeream H3

Use an isolated Python 3.12 environment on Linux or WSL. From the checkout, install the local distribution with its test and development dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=""
unset H3_TEST_CUDA H3_TEST_PACK H3_TEST_Q8_PACK
python -m pip install '.[test,dev]'
export H3_TEST_INSTALLED_CLI="$(command -v infeream)"
```

Run the [validation commands](AGENTS.md#validation). The full CPU run skips optional CUDA and trained tests. To deselect those explicitly, use `python -m pytest -q -m 'not cuda and not trained'`. Keep changes focused and cover the behavior with a regression test. Changes to numerical operators need independent comparisons on the same trained inputs. Document intentional pixel changes before updating golden digests.

## ComfyUI

The adapter uses ComfyUI's Python environment and calls the installed H3 CLI. Reinstall the wheel after changing runtime code. The CPU tests use temporary packs and read the real image capability catalog. They require an installed executable on `PATH` or its absolute path in `H3_TEST_INSTALLED_CLI`.

```bash
python -m pytest -q -rs tests/test_comfyui_node.py tests/test_comfyui_workflows.py
```

Require zero skips. Keep importable graphs in [example_workflows](comfyui/comfyui_infeream/example_workflows/). The workflow test checks every JSON against registered H3 classes, the CLI catalog and small built-in node signatures for ComfyUI 0.48.0. Check widget order, seed controls and both ends of each link when editing a graph. Verify changed host signatures with the target ComfyUI version.

## Installed-wheel checks

Build in a clean checkout and inspect the wheel before installing. The architecture checker compares the runtime modules and packaged lock against the reviewed sources. The source archive also carries the adapter and example graphs.

```bash
python -m build
python scripts/check_architecture.py --wheel dist/*.whl
stage=$(mktemp -d)
python3.12 -m venv "$stage/env"
source "$stage/env/bin/activate"
python -m pip install pytest dist/*.whl
export H3_TEST_INSTALLED_CLI="$(command -v infeream)"
mkdir "$stage/comfyui"
cp -r tests pyproject.toml "$stage/"
cp -r comfyui/comfyui_infeream "$stage/comfyui/"
cd "$stage"
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES=""
infeream --help
python -m pytest -q -rs tests --ignore=tests/test_upstream_snapshot.py --ignore=tests/test_architecture.py
```

Keep the inference sources out of staging. Run the two checkout-only tests as part of the full suite before staging.

## Runtime synchronization

Start with `python scripts/sync_upstream.py check`. Use `check --source /path/to/infeream` before and after a pin change. Review the original hashes and local deviations in `UPSTREAM.lock`. They cover the command router, private image worker launch, image discovery, direct request controls, required video inputs, projection checks, host slots and exclusion of research scheduling controls. Reconcile each changed base and retire deviations when upstream supplies the same behavior.

Keep the public API in `infeream.api`, streaming in `infeream.runtime.streaming` and private probing workers in `infeream.workflows.h3_image.probing`. Preserve the top-level subprocess entry points. See [AGENTS.md](AGENTS.md) for dependency and import rules.

## Separate GPU checks

Only run these with an available GPU in a separate GPU-enabled shell. Run one group at a time. Use `H3_TEST_CUDA=1 python -m pytest -q -m cuda` for synthetic device checks. For trained tests, set `H3_TEST_PACK` and `H3_TEST_Q8_PACK` to authorized [Q4 and Q8 packs](docs/assets.md) and run `python -m pytest -q -m trained --ignore=tests/test_upstream_snapshot.py --ignore=tests/test_architecture.py` in the staged directory. Both paths can point to a combined pack.

Record the source revision, wheel digest, device, actual allocator ceiling, seed and decoded RGB digest for each trained run. Keep qualification specific to the tested profile and fixture.

## Reporting issues

Include the revision, Python and PyTorch versions, GPU and driver, task, exit status and redacted error or JSON report. Remove local paths, prompts and private media. Contact the maintainer privately about suspected security issues. See [troubleshooting](docs/troubleshooting.md) and [NOTICE](NOTICE) before sharing artifacts.
