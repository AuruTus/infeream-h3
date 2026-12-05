"""CPU checks for the call boundaries and receipts of six-step H3 FC1 dispatch."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn

from infeream.adapters.h3.image_weights import PrunedImageCheckpoint
from infeream.workflows.h3_image import fc1_precision, stages
from infeream.workflows.h3_image.fc1_precision import FC1Dispatch
from infeream.workflows.h3_image.sampler import ImageReference, sample_q4_image_latents
from tests import block_fixture as fixtures
from tests.block_fixture import _Weights

tiny_q4_request = fixtures.tiny_q4_request


def test_six_step_scoped_dispatch(monkeypatch, tiny_q4_request) -> None:
    weights, _, _ = tiny_q4_request
    reader = _Weights(weights)
    config = PrunedImageCheckpoint(reader, torch.device("cpu")).config
    monkeypatch.setattr(fc1_precision, "require_isolated_fc1_worker", lambda: None)
    original = stages.empty_pruned_image_block
    modes = defaultdict(list)

    def observed_block(*args, **kwargs):
        block = original(*args, **kwargs)
        for name, layer in block.named_modules():
            if isinstance(layer, nn.Linear):
                layer.register_forward_pre_hook(
                    lambda _, inputs, key=name: modes[key].append(
                        torch.get_float32_matmul_precision()
                    )
                )
        return block

    monkeypatch.setattr(stages, "empty_pruned_image_block", observed_block)
    hidden = torch.ones(1, 7, 8)
    time = torch.ones(1, 1)
    tags = torch.zeros(7, dtype=torch.long)
    rotary = torch.ones(7, 8)
    # A seven-row block yields three regular calls and a one-row tail.
    for policy in ("tf32_first_five", "fp32_highest"):
        modes.clear()
        dispatch = FC1Dispatch(policy, 50, 7, 2)
        run = stages.prepare_dit_stages(
            reader,
            config,
            lambda x: x,
            tags,
            rotary,
            rotary,
            dtype=torch.float32,
            device=torch.device("cpu"),
            execution="dag",
            dit_slots=1,
            dit_partition="block",
            block_row_chunk=2,
            attention_query_rows=0,
            fc1_dispatch=dispatch,
        )
        with torch.inference_mode():
            for step in range(6):
                dispatch.begin_step(step)
                assert torch.isfinite(run(hidden, time)).all()
                assert torch.get_float32_matmul_precision() == "highest"
        dispatch.verify_complete()
        report = dispatch.report()
        high = 1000 if policy == "tf32_first_five" else 0
        assert report["block_projections"] == 300
        assert report["fc1_calls"] == report["fc2_highest_calls"] == 1200
        assert report["fc1_tf32_calls"] == high
        assert report["fc1_highest_calls"] == 1200 - high
        assert report["kernel_samples"] is None
        assert [s["solver_step"] for s in report["steps"]] == list(range(1, 7))
        assert modes.pop("ff.net.0.proj") == ["high"] * high + ["highest"] * (
            1200 - high
        )
        assert {
            "ff.net.2",
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "adaln_proj.linear",
        } <= set(modes)
        assert all(set(values) == {"highest"} for values in modes.values())


def test_exact_sampler_populates_dispatch_for_actual_steps(tiny_q4_request) -> None:
    weights, prompt, noise = tiny_q4_request
    # The shared tiny fixture normally disables the FFN contribution. Exercise
    # the FC1, SwiGLU and FC2 numerical path in both complete sampler calls.
    rng = torch.Generator().manual_seed(2026)
    fc1 = 0.1 * torch.randn(16, 8, generator=rng)
    fc2 = 0.1 * torch.randn(8, 8, generator=rng)
    for layer in range(50):
        weights[f"blocks.{layer}.mlp.fc1.weight"] = fc1
        weights[f"blocks.{layer}.mlp.fc2.weight"] = fc2
        weights[f"blocks.{layer}.adaln_proj.linear.bias"].view(3, 6, 8)[:, 5].fill_(0.1)
    args = {
        "reference": ImageReference(
            noise.flip(-1), torch.tensor([[False, True, False]])
        ),
        "execution": "dag",
        "block_row_chunk": 2,
    }
    observed = {}
    reference = sample_q4_image_latents(_Weights(weights), prompt, noise, **args)
    actual = sample_q4_image_latents(
        _Weights(weights), prompt, noise, dispatch_stats=observed, **args
    )
    assert torch.equal(actual, reference)
    assert observed["fc1_precision"] == "fp32_highest"
    assert observed["fc1_dispatch"]["fc1_highest_calls"] == 1200
    assert observed["fc1_dispatch"]["block_projections"] == 300


def test_failing_projection_restores_precision_and_does_not_count(monkeypatch) -> None:
    monkeypatch.setattr(fc1_precision, "require_isolated_fc1_worker", lambda: None)
    dispatch = FC1Dispatch("tf32_first_five", 1, 1, 1)
    dispatch.begin_step(0)

    class FailingLinear(nn.Linear):
        def forward(self, hidden: Tensor) -> Tensor:
            assert torch.get_float32_matmul_precision() == "high"
            raise ValueError("injected FC1 failure")

    with pytest.raises(ValueError, match="injected FC1 failure"):
        dispatch.project(FailingLinear(1, 1), torch.ones(1, 1, 1))
    assert torch.get_float32_matmul_precision() == "highest"
    assert dispatch.report()["fc1_calls"] == 0
    with fc1_precision._high_fc1_precision():
        with fc1_precision._high_fc1_precision():
            assert torch.get_float32_matmul_precision() == "high"
        assert torch.get_float32_matmul_precision() == "high"
    assert torch.get_float32_matmul_precision() == "highest"


def test_unisolated_thread_cannot_enter_high_mode() -> None:
    def unisolated() -> None:
        with (
            pytest.raises(ValueError, match="isolated"),
            fc1_precision._high_fc1_precision(),
        ):
            pytest.fail("external thread entered high precision")

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(lambda _: unisolated(), range(2)))
    assert torch.get_float32_matmul_precision() == "highest"


@pytest.mark.parametrize("available", [True, False])
def test_bounded_diagnostics_use_only_correlated_gemm_events(
    monkeypatch, available
) -> None:
    monkeypatch.setattr(fc1_precision, "require_isolated_fc1_worker", lambda: None)
    monkeypatch.setattr(
        torch.profiler,
        "supported_activities",
        lambda: {torch.profiler.ProfilerActivity.CUDA} if available else set(),
    )
    counts = []

    def profile(**kwargs):
        counts.append(kwargs["activities"])
        return nullcontext(
            SimpleNamespace(
                events=lambda: [
                    SimpleNamespace(
                        name="aten::mm",
                        is_legacy=False,
                        kernels=[SimpleNamespace(name="recorded_gemm")],
                    ),
                    SimpleNamespace(
                        name="aten::copy_",
                        is_legacy=False,
                        kernels=[SimpleNamespace(name="other")],
                    ),
                ]
            )
        )

    monkeypatch.setattr(torch.profiler, "profile", profile)
    dispatch = FC1Dispatch("tf32_first_five", 2, 5, 2, diagnostics=True)
    linear = nn.Linear(4, 4, bias=False)
    for step in range(6):
        dispatch.begin_step(step)
        for _ in range(2):
            for rows in (2, 2, 1):
                x = torch.ones(1, rows, 4)
                y = dispatch.project(linear, x)
                dispatch.observe_fc2(linear, (y,), linear(y))
            dispatch.finish_block()
    dispatch.verify_complete()
    assert len(counts) == (4 if available else 0)
    samples = dispatch.report()["kernel_samples"]
    assert [(s["solver_step"], s["rows"]) for s in samples] == [
        (1, 2),
        (1, 1),
        (6, 2),
        (6, 1),
    ]
    assert all(
        s["cuda_kernels"] == (["recorded_gemm"] if available else []) for s in samples
    )
    assert all(
        s["status"] == ("observed" if available else "unavailable") for s in samples
    )


@pytest.mark.parametrize(
    "fault", ["start", "stop", "events", "no_result", "missing_symbols"]
)
def test_optional_profile_failure_executes_fc1_once(monkeypatch, fault) -> None:
    monkeypatch.setattr(fc1_precision, "require_isolated_fc1_worker", lambda: None)
    monkeypatch.setattr(
        torch.profiler,
        "supported_activities",
        lambda: {torch.profiler.ProfilerActivity.CUDA},
    )

    def events():
        if fault == "events":
            raise RuntimeError("Kineto correlation unavailable")
        if fault == "no_result":
            raise AssertionError("Expected profiling results")
        return [
            SimpleNamespace(name="aten::mm", is_legacy=False),
            SimpleNamespace(
                name="aten::mm",
                is_legacy=False,
                kernels=[SimpleNamespace(), SimpleNamespace(name="")],
            ),
        ]

    @contextmanager
    def profile(**kwargs):
        if fault == "start":
            raise RuntimeError("CUPTI startup failed")
        yield SimpleNamespace(events=events)
        if fault == "stop":
            raise RuntimeError("Cannot stop Kineto profiler")

    monkeypatch.setattr(torch.profiler, "profile", profile)
    linear = nn.Linear(2, 2, bias=False)
    modes = []
    linear.register_forward_pre_hook(
        lambda _m, _i: modes.append(torch.get_float32_matmul_precision())
    )
    dispatch = FC1Dispatch("tf32_first_five", 1, 2, 2, diagnostics=True)
    dispatch.begin_step(0)
    result = dispatch.project(linear, torch.ones(1, 2, 2))
    assert result.size() == (1, 2, 2)
    assert modes == ["high"]
    assert torch.get_float32_matmul_precision() == "highest"
    assert dispatch.report()["fc1_tf32_calls"] == 1
    assert dispatch.report()["kernel_samples"] == [
        {
            "solver_step": 1,
            "block_index": 0,
            "rows": 2,
            "status": "unavailable",
            "cuda_kernels": [],
        }
    ]


@pytest.mark.parametrize("source", ["linear", "oom", "cuda_error"])
def test_sampling_preserves_projection_and_resource_errors(monkeypatch, source) -> None:
    monkeypatch.setattr(fc1_precision, "require_isolated_fc1_worker", lambda: None)
    monkeypatch.setattr(
        torch.profiler,
        "supported_activities",
        lambda: {torch.profiler.ProfilerActivity.CUDA},
    )
    model_error = RuntimeError("injected FC1 error")
    cause = ValueError("underlying projection failure")
    model_error.__cause__ = cause
    resource_error = (
        RuntimeError("CUDA error: illegal memory access observed stopping profiler")
        if source == "cuda_error"
        else torch.OutOfMemoryError("CUPTI allocation failed")
    )

    @contextmanager
    def profile(**kwargs):
        try:
            yield SimpleNamespace()
        finally:
            raise resource_error

    monkeypatch.setattr(torch.profiler, "profile", profile)
    modes = []

    class ObservedFC1(nn.Linear):
        def forward(self, x: Tensor) -> Tensor:
            modes.append(torch.get_float32_matmul_precision())
            if source == "linear":
                raise model_error
            return super().forward(x)

    dispatch = FC1Dispatch("tf32_first_five", 1, 2, 2, diagnostics=True)
    dispatch.begin_step(0)
    with pytest.raises(RuntimeError) as exc:
        dispatch.project(ObservedFC1(2, 2), torch.ones(1, 2, 2))
    if source == "linear":
        assert exc.value is model_error
        assert model_error.__cause__ is cause
        assert any("CUPTI allocation failed" in note for note in model_error.__notes__)
    else:
        assert exc.value is resource_error
    assert modes == ["high"]
    assert torch.get_float32_matmul_precision() == "highest"
    assert dispatch.report()["fc1_tf32_calls"] == (source != "linear")
