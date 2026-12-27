"""Check serialized ComfyUI graphs against the adapter and installed CLI catalog."""

import json
import os
import shutil
from pathlib import Path

import pytest

ADAPTER = Path(__file__).resolve().parents[1] / "comfyui" / "comfyui_infeream"
EXAMPLES = sorted((ADAPTER / "example_workflows").rglob("*.json"))
# Minimal ComfyUI 0.48 host signatures. CI installs only the adapter and CLI.
HOST = {
    "LoadImage": ({"image": ("STRING", {"image_upload": True})}, ("IMAGE", "MASK")),
    "SaveImage": ({"images": ("IMAGE",), "filename_prefix": ("STRING",)}, ("IMAGE",)),
    "GetVideoComponents": (
        {"video": ("VIDEO",)},
        ("IMAGE", "AUDIO", "FLOAT", "COMBO", "COMBO"),
    ),
    "PreviewImage": ({"images": ("IMAGE",)}, ("IMAGE",)),
    "PreviewAudio": ({"audio": ("AUDIO",)}, ("AUDIO",)),
}
WIDGETS = {"STRING": (str,), "INT": (int,), "FLOAT": (int, float), "BOOLEAN": (bool,)}


def test_example_coverage() -> None:
    assert {
        "t2i",
        "single-ref-edit",
        "multi-ref-edit",
        "t2v",
        "i2v",
        "ref2v-audio",
    } <= {path.stem for path in EXAMPLES}


def check_node(node: dict, registry: dict) -> dict:
    kind = node["type"]
    if kind in HOST:
        required, outputs = HOST[kind]
        optional = {}
    else:
        cls = registry[kind]
        schema = cls.INPUT_TYPES()
        required, optional = schema["required"], schema.get("optional", {})
        outputs = cls.RETURN_TYPES
    assert tuple(out["type"] for out in node["outputs"]) == outputs
    sockets = []
    values = iter(node["widgets_values"])
    supplied = {}
    for name, spec in (required | optional).items():
        field = spec[0]
        options = spec[1] if len(spec) > 1 else {}
        if isinstance(field, list):
            value = next(values)
            assert value in field
        elif field in WIDGETS:
            value = next(values)
            assert type(value) in WIDGETS[field], name
            if "min" in options:
                assert value >= options["min"]
            if "max" in options:
                assert value <= options["max"]
            # The frontend serializes a second widget for seeds and image uploads.
            if options.get("control_after_generate"):
                assert next(values) == "fixed"
            if options.get("image_upload"):
                assert next(values) == "image"
        else:
            sockets.append((name, field))
            continue
        supplied[name] = value
    assert not list(values)
    assert [(s["name"], s["type"]) for s in node["inputs"]] == sockets
    for socket in node["inputs"]:
        if socket["link"] is not None:
            supplied[socket["name"]] = socket["link"]
    assert required.keys() <= supplied.keys()
    return supplied


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_workflow(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = shutil.which(os.getenv("H3_TEST_INSTALLED_CLI", "infeream"))
    assert cli
    monkeypatch.setenv("INFEREAM_H3_CLI", str(Path(cli).absolute()))
    monkeypatch.setenv("INFEREAM_H3_PACK", str(tmp_path))
    monkeypatch.syspath_prepend(str(ADAPTER.parent))
    from comfyui_infeream import NODE_CLASS_MAPPINGS

    graph = json.loads(path.read_text())
    assert graph["version"] == 0.4
    nodes = {n["id"]: n for n in graph["nodes"]}
    assert len(nodes) == len(graph["nodes"])
    links = {link[0]: link[1:] for link in graph["links"]}
    assert len(links) == len(graph["links"])
    inputs, outputs = {}, {}
    renderers = {}
    for key, node in nodes.items():
        assert node["mode"] == 0
        supplied = check_node(node, NODE_CLASS_MAPPINGS)
        if node["type"] in NODE_CLASS_MAPPINGS and "prompt" in supplied:
            renderers[node["type"]] = supplied
        for slot, socket in enumerate(node["inputs"]):
            if (link := socket["link"]) is not None:
                assert link not in inputs
                inputs[link] = (key, slot, socket["type"])
        for slot, socket in enumerate(node["outputs"]):
            for link in socket["links"] or []:
                assert link not in outputs
                outputs[link] = (key, slot, socket["type"])
    assert inputs.keys() == outputs.keys() == links.keys()
    for link, (src, out_slot, dest, in_slot, kind) in links.items():
        assert outputs[link] == (src, out_slot, kind)
        assert inputs[link] == (dest, in_slot, kind)
        assert nodes[src]["order"] < nodes[dest]["order"]
    assert renderers
    for node in nodes.values():
        if node["type"] in renderers:
            assert node["outputs"][0]["links"]
            if node["type"] == "InfereamH3VideoGenerate":
                assert (
                    bool(node["outputs"][1]["links"])
                    == renderers[node["type"]]["generate_audio"]
                )
    if path.stem == "t2i":
        assert "InfereamH3Generate" in renderers
    elif path.stem in ("single-ref-edit", "multi-ref-edit"):
        edit = renderers["InfereamH3Edit"]
        assert ("additional_references" in edit) == (path.stem == "multi-ref-edit")
        if "additional_references" in edit:
            assert edit["denoiser"].startswith("pruned-")
    elif path.stem in ("t2v", "i2v", "ref2v-audio"):
        video = renderers["InfereamH3VideoGenerate"]
        visual = {
            "first_frame",
            "last_frame",
            "reference_images",
            "reference_video",
            "additional_video",
        }
        assert (
            visual & video.keys()
            == {
                "t2v": set(),
                "i2v": {"first_frame"},
                "ref2v-audio": {"reference_images"},
            }[path.stem]
        )
        assert (
            video["generate_audio"]
            == bool(video["audio_vae_checkpoint"])
            == (path.stem == "ref2v-audio")
        )
        assert video["save_media"] and video["checkpoint"] and video["vae_checkpoint"]
