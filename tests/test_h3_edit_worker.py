"""CPU witnesses for process isolation at the actual five-step worker entry."""

import json
import os
import runpy
import sys
from contextlib import redirect_stdout
from io import StringIO
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from infeream.workflows.h3_image import capped_request
from infeream.workflows.h3_image.edit_worker import (
    _edit_backend_settings,
    run_isolated_edit,
)
from infeream.workflows.h3_image.fc1_precision import FC1Dispatch


def _interlocked_worker(request: Path, peer: Connection) -> None:
    """Exercise the real worker guard, substituting just its heavyweight renderer."""
    module = "infeream.workflows.h3_image.edit_worker"

    class InterlockedFC1(nn.Linear):
        def forward(self, x: Tensor) -> Tensor:
            peer.send((os.getpid(), torch.get_float32_matmul_precision()))
            if not peer.poll(60) or peer.recv() != "release":
                raise RuntimeError("Parent did not witness the FC1 precision window")
            return super().forward(x)

    def render(_run, args, _cap):
        dispatch = FC1Dispatch(args["fc1_precision"], 1, 1, 1)
        dispatch.begin_step(0)
        dispatch.project(InterlockedFC1(2, 2), torch.ones(1, 1, 2))
        return {
            "allocator_limit": {"outcome": "completed"},
            "observed_precision_after_fc1": torch.get_float32_matmul_precision(),
            "fc1_dispatch": dispatch.report(),
        }

    stream = StringIO()
    with (
        peer,
        patch.object(capped_request, "render_capped", render),
        patch.object(sys, "argv", [module, "--request", str(request), "--cap", "6144"]),
        redirect_stdout(stream),
        pytest.raises(SystemExit) as completed,
    ):
        try:
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        finally:
            peer.send(json.loads(stream.getvalue()))
    assert completed.value.code == 0


def test_caller_remains_exact_during_isolated_fc1(tmp_path: Path) -> None:
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "arguments": {
                    "fc1_precision": "tf32_first_five",
                    "reference_image": "test",
                },
                "backend_settings": _edit_backend_settings(),
            }
        )
    )
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_interlocked_worker, args=(request, child))
    worker.start()
    child.close()
    try:
        assert parent.poll(60), "Worker never reached the live FC1 dispatch"
        pid, mode = parent.recv()
        assert pid != os.getpid() and mode == "high"
        assert torch.get_float32_matmul_precision() == "highest"
        assert torch.equal(torch.eye(2) @ torch.ones(2, 1), torch.ones(2, 1))
        parent.send("release")
        assert parent.poll(60), "Worker never returned its dispatch receipt"
        report = parent.recv()
        worker.join(60)
        assert worker.exitcode == 0
        assert report["fc1_dispatch"]["fc1_tf32_calls"] == 1
        assert report["observed_precision_after_fc1"] == "highest"
    finally:
        parent.close()
        if worker.is_alive():
            worker.terminate()
            worker.join()


def test_real_edit_worker_refuses_invalid_reference_before_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    ref = tmp_path / "source.png"
    Image.new("RGB", (1024, 1024)).save(ref)
    output = tmp_path / "edit.png"
    args = {
        "prompt": "Edit <Picture 1>.",
        "width": 1024,
        "height": 1024,
        "seed": 2026,
        "pack": tmp_path / "missing-pack",
        "reference_image": ref,
        "output": output,
        "diagnostics": None,
        "fc1_precision": "tf32_first_five",
    }
    result = run_isolated_edit(args, 6144)
    assert result["worker_returncode"] == 2
    assert result["error_type"] == "ValueError"
    assert "512-square RGB reference" in result["error"]
    assert result["fc1_dispatch"] is None
    assert result["target_rgb_sha256"] is None
    assert not output.exists()


def test_final_publication_failure_preserves_completed_edit_in_worker_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "edit.png"
    output.mkdir()  # The staged file cannot replace this directory.
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "arguments": {
                    "output": str(output),
                    "diagnostics": None,
                    "reference_image": "source.png",
                    "fc1_precision": "tf32_first_five",
                },
                "backend_settings": _edit_backend_settings(),
            }
        )
    )
    identity = {"pack_path": str(tmp_path), "runtime_sha256": "fixture"}
    monkeypatch.setattr(capped_request, "_render_identity", lambda _: identity)
    observed = {
        "fc1_precision": "tf32_first_five",
        "fc1_dispatch": {"fc1_calls": 7500},
        "request_peak_reserved_bytes": 256 << 20,
        "reference_rgb_sha256": "source",
        "target_rgb_sha256": "staged",
    }

    def render(**args):
        args["output"].write_bytes(b"staged")
        return dict(observed)

    def capped(_renderer, args, cap):
        limit = SimpleNamespace(
            device="cuda", assess=lambda *a, **kw: {"outcome": "completed"}
        )
        return capped_request._render_with_limit(
            render,
            args,
            limit,
            edit_budget={"user_ceiling_mib": cap},
            identity=identity,
        )

    monkeypatch.setattr(capped_request, "render_capped", capped)
    module = "infeream.workflows.h3_image.edit_worker"
    monkeypatch.delitem(sys.modules, module, raising=False)
    monkeypatch.setattr(
        sys, "argv", [module, "--request", str(request), "--cap", "6144"]
    )
    stream = StringIO()
    with redirect_stdout(stream), pytest.raises(SystemExit) as completed:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    assert completed.value.code == 4
    receipt = json.loads(stream.getvalue())
    assert receipt["completion_status"] == "publication_failed"
    assert receipt["publication_error"]
    assert receipt["allocator_limit"] == {"outcome": "completed"}
    assert receipt["render_identity"] == identity
    assert {k: receipt[k] for k in observed} == observed
    assert output.is_dir() and not any(output.iterdir())


def test_isolated_worker_refuses_different_attention_and_vae_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    args = {
        "prompt": "Edit <Picture 1>.",
        "width": 1024,
        "height": 1024,
        "reference_image": tmp_path / "absent.png",
        "fc1_precision": "tf32_first_five",
    }
    original = _edit_backend_settings()
    cuda = torch.backends.cuda
    try:
        cuda.enable_math_sdp(not original["math_sdp"])
        torch.backends.cudnn.conv.fp32_precision = (
            "ieee" if original["cudnn_conv_precision"] == "tf32" else "tf32"
        )
        expected = _edit_backend_settings()
        result = run_isolated_edit(args, 6144)
        assert result["worker_returncode"] == 2
        assert "differs from caller" in result["error"]
        assert (
            "math_sdp" in result["error"] and "cudnn_conv_precision" in result["error"]
        )
        assert result["fc1_dispatch"] is None
        assert _edit_backend_settings() == expected
    finally:
        cuda.enable_math_sdp(bool(original["math_sdp"]))
        torch.backends.cudnn.conv.fp32_precision = str(original["cudnn_conv_precision"])


def test_worker_settings_read_selected_device_without_initializing_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with patch.object(torch.cuda, "current_device", side_effect=AssertionError):
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
        assert _edit_backend_settings()["cuda_ordinal"] == 0
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert _edit_backend_settings()["cuda_ordinal"] == 1
