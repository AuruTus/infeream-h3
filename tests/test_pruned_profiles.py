"""Community pruned image planning, discovery and dispatch without device execution."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from infeream import api, cli


@pytest.fixture(params=["pruned-int8", "pruned-bf16"])
def denoiser(request):
    return request.param


@pytest.fixture
def references(tmp_path):
    first, second = tmp_path / "one.png", tmp_path / "two.png"
    Image.new("RGB", (64, 64)).save(first)
    Image.new("RGB", (128, 64)).save(second)
    return first, second


@pytest.mark.parametrize("edit", [True, False])
def test_direct_and_toml_match_and_dispatch(
    denoiser, references, edit, tmp_path, capsys
):
    output = tmp_path / "out.png"
    paths = references if edit else ()
    direct = [
        "--pack",
        str(tmp_path),
        "--prompt",
        "blue",
        "--output",
        str(output),
        "--denoiser",
        denoiser,
        "--json",
        *(f"--reference-image={path}" for path in paths),
    ]
    config = tmp_path / "case.toml"
    config.write_text(
        'version=1\n[request]\npack="."\nprompt="blue"\noutput="out.png"\n'
        f'denoiser="{denoiser}"\nreferences={json.dumps([path.name for path in paths])}\n'
        "[budget]\nallocator_cap_mib=3584\npinned_budget_mib=24\nhost_budget_mib=7168\n"
    )
    cli.main(["plan", *direct])
    plan = json.loads(capsys.readouterr().out)
    cli.main(["plan", "--config", str(config), "--json"])
    manifest = json.loads(capsys.readouterr().out)
    for key in ("request", "selected_policy", "budget", "assessment", "capability"):
        assert plan[key] == manifest[key]
    assert plan["request"]["references"] == list(map(str, paths))
    assert plan["capability"]["admission"] == "not_evaluated"
    assert not plan["capability"]["qualified"]
    assert plan["selected_policy"]["dit_dtype"] == denoiser.removeprefix("pruned-")
    assert plan["selected_policy"]["dit_slots"] == (
        2 if denoiser == "pruned-int8" else 1
    )
    with patch(
        "infeream.workflows.h3_image.bf16_request.run_bf16_request", return_value={}
    ) as render:
        cli.main(["run", *direct])
    kwargs = render.call_args.kwargs
    assert kwargs["denoiser"] == denoiser and kwargs["references"] == paths
    assert (
        not {"fc1_precision", "edit_decoder", "unpack", "packed_cache_mib"}
        & kwargs.keys()
    )
    assert not output.exists()


def test_assess_pruned_edit_with_partial_budget(denoiser, references, capsys):
    args = [
        "capabilities",
        "--task",
        "reference_edit",
        "--denoiser",
        denoiser,
        "--allocator-cap-mib",
        "3000",
        "--json",
        *(f"--reference-image={path}" for path in references),
    ]
    cli.main([*args, "--precision", denoiser.removeprefix("pruned-")])
    row = json.loads(capsys.readouterr().out)
    assert row["supported"] and not row["qualified"]
    assert row["budget"]["allocator_cap_mib"] == 3000
    assert row["budget"]["pinned_budget_mib"] == 24
    assert row["budget"]["host_budget_mib"] == 7168
    assert row["selected_profile"]["dit_slots"] == 1
    for flags in (["--precision", "fp32_highest"], ["--decoder", "legacy-v1"]):
        cli.main([*args, *flags])
        assert not json.loads(capsys.readouterr().out)["supported"]


def test_pruned_rejects_legacy_options(denoiser, tmp_path, references, monkeypatch):
    request = api.RequestSpec(
        tmp_path, "blue", tmp_path / "out.png", denoiser=denoiser, references=references
    )
    policy, budget = api.product_profile(request)
    for override in (
        {"mode": "recommended"},
        {"mode": "auto"},
        {"packed_cache_mib": 16},
        {"fc1_precision": "tf32_first_five"},
        {"decoder": "quintic-v2"},
    ):
        with pytest.raises(api.UnsupportedConfiguration):
            api.plan(request, replace(policy, **override), budget)
    monkeypatch.setattr(
        api, "execute", lambda _: pytest.fail("invalid request executed")
    )
    for flags in (["--decoder", "legacy-v1"], ["--fc1-precision", "tf32_first_five"]):
        with pytest.raises(SystemExit) as rejected:
            cli.main(
                [
                    "run",
                    "--pack",
                    str(tmp_path),
                    "--denoiser",
                    denoiser,
                    "--output",
                    str(request.output),
                    "--prompt",
                    "blue",
                    "--reference-image",
                    str(references[0]),
                    *flags,
                ]
            )
        assert rejected.value.code == 2
    with pytest.raises(api.UnsupportedConfiguration, match="one reference"):
        api.plan(replace(request, denoiser="q4"))
    with pytest.raises(api.RequestError, match="either"):
        api.plan(replace(request, reference_image=references[0]), policy, budget)
    with pytest.raises(api.RequestError, match="separate output"):
        api.plan(replace(request, output=references[1]), policy, budget)
    assert not request.output.exists()


def test_pruned_pack_identity(denoiser, tmp_path, capsys):
    for name in (
        "text/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        "vae/minimax_h3_image_vae_fp16.safetensors",
        "image/vae_diffusers/config.json",
        "image/text_encoder/config.json",
        "image/tokenizer/tokenizer.json",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    models = tmp_path / "diffusion_models"
    models.mkdir()
    args = ["inspect", "--pack", str(tmp_path), "--denoiser", denoiser, "--json"]
    with pytest.raises(SystemExit) as missing:
        cli.main(args)
    assert missing.value.code == 2
    name = "int8_convrot" if denoiser == "pruned-int8" else "bf16"
    dit = models / f"minimax_h3_image_pruned_{name}.safetensors"

    def identity():
        cli.main(args)
        return json.loads(capsys.readouterr().out)["local_pack_stat_sha256"]

    if denoiser == "pruned-int8":
        dit.with_name(dit.stem + "256.safetensors").touch()
        fallback = identity()
        dit.touch()
        assert identity() != fallback
    dit.touch()
    original = identity()
    dit.write_bytes(b"updated")
    assert identity() != original


def test_direct_adapters_and_streaming(denoiser, tmp_path, capsys):
    args = [
        "--pack",
        str(tmp_path),
        "--prompt",
        "clouds",
        "--output",
        "out.png",
        "--denoiser",
        denoiser,
        "--json",
        "--lora",
        "style:0.5",
        "--lora",
        "colors",
        "--allocator-cap-mib",
        "4096",
        "--pinned-budget-mib",
        "32",
        "--host-budget-mib",
        "8192",
        "--dit-slots",
        "1",
        "--attention-mode",
        "stream_kv",
    ]
    with patch(
        "infeream.workflows.h3_image.bf16_request.validate_bf16_loras"
    ) as validate:
        cli.main(["plan", *args])
    plan = json.loads(capsys.readouterr().out)
    assert validate.called
    assert plan["request"]["loras"] == [["style", 0.5], ["colors", 1.0]]
    assert plan["selected_policy"]["dit_slots"] == 1
    assert plan["selected_policy"]["attention_mode"] == "stream_kv"
    assert plan["budget"]["allocator_cap_mib"] == 4096
    assert plan["budget"]["pinned_budget_mib"] == 32
    assert plan["budget"]["host_budget_mib"] == 8192
    for flags in (["--lora", "a:bad"], ["--lora", "a:nan"], ["--host-budget-mib", "0"]):
        with pytest.raises(SystemExit) as rejected:
            cli.main(["plan", *args[:9], *flags])
        assert rejected.value.code == 2


def test_invalid_pruned_checkpoint_retains_parser_cause(
    denoiser: str, tmp_path: Path
) -> None:
    from safetensors import SafetensorError

    from infeream.workflows.h3_image.bf16_request import resolve_image_dit_path

    path = resolve_image_dit_path(tmp_path, denoiser=denoiser)
    path.parent.mkdir()
    path.write_bytes(b"bad container")
    spec = api.RequestSpec(
        tmp_path,
        "clouds",
        tmp_path / "out.png",
        denoiser=denoiser,
        loras=((tmp_path / "adapter", 1.0),),
    )
    with pytest.raises(
        api.InvalidRequest, match="Invalid H3 Image checkpoint"
    ) as error:
        api.plan(spec, *api.product_profile(spec))
    assert isinstance(error.value.__cause__, SafetensorError)
