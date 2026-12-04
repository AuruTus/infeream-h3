# Working on Infeream H3

Read [the quickstart](README.md) and [profile limits](docs/support-matrix.md). The community distribution owns the product CLI, pack instructions and optional quintic decoder under `infeream_h3/`. `infeream/` is the pinned upstream Application API, planner, workflows, model code and runtime. CLI requests use `infeream.api.plan` and `execute`. Keep admission, precision isolation, buffer ownership and staged PNG publication in that path.

## Updating upstream

Run `python scripts/sync_upstream.py check` before editing. `UPSTREAM.lock` lists entry roots, the upstream Git commit, original file digests and reviewed patch digests. Verify the source independently with `check --source /path/to/infeream`. To update, review the upstream diff, adapt the narrow patches under `patches/`, then run `python scripts/sync_upstream.py sync --source /path/to/infeream --commit FULL_SHA`. Review the resulting lock and source changes together. Keep product additions outside the snapshot.

## Validation

Run `python scripts/check_architecture.py`, `ruff check infeream_h3 scripts`, `ruff format --check infeream_h3 scripts`, `ty check infeream_h3 scripts` and `CUDA_VISIBLE_DEVICES='' python -m pytest -q`. Follow [the installed-wheel checks](CONTRIBUTING.md). Use Python 3.12, explicit public types and lowercase conventional commit subjects. Keep model files, private paths and research artifacts out of the package. Update user documentation when behavior changes.
