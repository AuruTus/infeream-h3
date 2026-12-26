# Contributing to Infeream H3

Use Python 3.12 and an isolated environment. Install the package and run the synthetic CPU suite from the repository root.

```bash
python -m pip install '.[test,dev]'
CUDA_VISIBLE_DEVICES='' python -m pytest -q
```

For a packaging change, build both archives in a clean checkout. Install the wheel in a second virtual environment, change to a directory outside the checkout, and run `infeream --help`. With an authorized pack and a supported GPU, run the supported README examples sequentially. Record the source revision, wheel digest, device, actual allocator ceiling, seed and decoded RGB digest for each trained test. [Model assets](docs/assets.md)

The ComfyUI CPU suite requires the installed `infeream` executable on `PATH` or an absolute path in `H3_TEST_INSTALLED_CLI`. It uses an empty temporary pack. All node tests must run without skips. To test the installed wheel, start in the checkout with the second environment active and stage the adapter alongside the tests. Keep the inference source out of the staging directory.

```bash
python -m pip install pytest
stage=$(mktemp -d)
mkdir "$stage/comfyui"
cp -r tests pyproject.toml "$stage/"
cp -r comfyui/comfyui_infeream "$stage/comfyui/"
cd "$stage"
unset PYTHONPATH
CUDA_VISIBLE_DEVICES='' python -m pytest -q -rs tests --ignore=tests/test_upstream_snapshot.py --ignore=tests/test_architecture.py
```

Keep changes focused on one public behavior. Add a regression test when correcting argument validation, resource ownership or image publication. Updates to numerical operators need an independent comparison with the same trained inputs. Document intentional changes to decoded pixels before replacing a golden digest.

For a bug report, give the package revision, Python and PyTorch versions, GPU and driver, task, exit status and a redacted error or JSON report. Remove local paths, private prompts and input images before sharing. For a suspected security issue, contact the maintainer privately before publishing sensitive details or reproduction data.

Optional CUDA checks are opt-in. Use `H3_TEST_CUDA=1 python -m pytest -q -m cuda` for synthetic GPU tests. For trained smoke requests, run `H3_TEST_PACK="$PACK" python -m pytest -q -m trained --ignore=tests/test_upstream_snapshot.py --ignore=tests/test_architecture.py` in the staged directory above. Run these two test groups one at a time.

Set `H3_TEST_Q8_PACK` as well as `H3_TEST_PACK` when running all trained tests. Both variables may point to one pack containing both image denoisers. The Q8 text-generation test uses the fixed teapot prompt and compares decoded pixels against its own Q8 reference.

## Runtime synchronization

The provisional Phase A pin is recorded in `UPSTREAM.lock`. Use `python scripts/sync_upstream.py check --source /path/to/infeream` before and after a pin change. The community owns the command router, private Q4 child invocation, video input requirements in the CLI and request contract, image discovery in the inspection service and two query commands, direct image LoRA and budget options, and video projection precision checks and host slot forwarding. Review each changed base against the next freeze and remove deviations when upstream supplies the same behavior.

Streaming implementations live in `infeream.runtime.streaming`. The private image workers and recommendation launcher live in `infeream.workflows.h3_image.probing`. The top-level worker aliases support subprocess entry. Keep the public API in `infeream.api` and all benchmark, conversion and research tools upstream.

The wheel installs PyTorch and Triton for execution, GGUF, Safetensors and Tokenizers for model inputs, Pillow and NumPy for media, Comfy Kitchen for pruned kernels and PyAV for video input and MP4 fallback. The Hub constraint keeps the tokenizer stack within the supported range. ComfyUI runs separately. Only development and test tools use extras.

For CPU-only validation with the optional device tests deselected, use `CUDA_VISIBLE_DEVICES='' python -m pytest -q -m 'not cuda and not trained'`. Build with `python -m build`, then run `python scripts/check_architecture.py --wheel dist/*.whl` before installing. The checker compares each installed runtime module and the packaged lock with the reviewed sources.
