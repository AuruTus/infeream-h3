"""CPU witnesses for the edit allocator and phase completion contract."""

from types import SimpleNamespace

import pytest
import torch

from infeream.runtime.cuda_allocator import NativeAllocatorLimit

MIB = 1 << 20


@pytest.fixture
def allocator(monkeypatch):
    monkeypatch.setattr(
        "infeream.workflows.h3_image.capped_request.local_pack_identity",
        lambda _, denoiser: "mock pack stat",
    )
    state = SimpleNamespace(
        fraction=1.0,
        current=0,
        last_peak=0,
        retries=0,
        ooms=0,
        expandable=False,
        segment_expands=False,
        active=0,
        config="",
        backend="native",
        installed=[],
    )
    for k in (
        "PYTORCH_ALLOC_CONF",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_NO_CUDA_MEMORY_CACHING",
    ):
        monkeypatch.delenv(k, raising=False)

    def set_fraction(f, device):
        assert device == torch.device("cuda:2")
        state.fraction = f
        state.installed.append(f)

    def stats(device):
        assert device == torch.device("cuda:2")
        return {
            "num_alloc_retries": state.retries,
            "num_ooms": state.ooms,
            "reserved_bytes.all.current": state.current,
            "reserved_bytes.all.peak": state.last_peak,
        }

    def snapshot(device):
        assert device == torch.device("cuda:2")
        return {
            "segments": (
                [
                    {
                        "device": 2,
                        "is_expandable": state.segment_expands,
                        "total_size": state.current,
                        "active_size": state.active,
                    }
                ]
                if state.current
                else []
            ),
            "allocator_settings": {
                "PYTORCH_CUDA_ALLOC_CONF": state.config,
                "expandable_segments": state.expandable,
            },
        }

    for name, fn in {
        "is_initialized": lambda: False,
        "current_device": lambda: 2,
        "get_device_properties": lambda d: SimpleNamespace(total_memory=8 * MIB),
        "get_allocator_backend": lambda: state.backend,
        "memory_reserved": lambda d: state.current,
        "get_per_process_memory_fraction": lambda d: state.fraction,
        "set_per_process_memory_fraction": set_fraction,
        "memory_stats": stats,
    }.items():
        monkeypatch.setattr(torch.cuda, name, fn)
    monkeypatch.setattr(torch.cuda.memory, "_snapshot", snapshot)
    return state


def test_auto_cap_tracks_live_free_and_allows_only_witnessed_first_oom(
    allocator, monkeypatch
):
    from infeream.planning.allocator_evidence import NATIVE_ENTRY_COUNTERS

    state = allocator
    state.config = "expandable_segments:True"
    state.expandable = True
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", state.config)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(total_memory=8192 * MIB, uuid="uuid", name="GPU"),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (2048 * MIB, 8192 * MIB))
    original = torch.cuda.memory_stats
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda d: dict.fromkeys(NATIVE_ENTRY_COUNTERS, 0) | original(d),
    )
    limit, free = NativeAllocatorLimit.install_auto()
    assert free == 2048 * MIB and limit.requested_mib == 1228
    assert limit.installed_fraction == 1228 / 8192
    state.ooms = 1
    assert limit.assess(None, raised_oom=True)["outcome"] == "unknown"
    assert (
        limit.assess(None, raised_oom=True, allow_unmapped_oom=True)["outcome"]
        == "cuda_oom"
    )
    state.ooms = 0
    assert (
        limit.assess(None, raised_oom=True, allow_unmapped_oom=True)["outcome"]
        == "unknown"
    )


@pytest.mark.parametrize(
    ("measured", "reported", "completed"),
    [
        (("condition", "reference_encode", "sample", "decode"), None, True),
        (("reference_encode", "condition", "sample", "decode"), None, True),
        (("condition", "sample", "reference_encode", "decode"), None, False),
        (("condition", "reference_encode", "decode", "sample"), None, False),
        (("condition", "sample", "decode"), None, False),
        (
            ("condition", "reference_encode", "sample", "decode"),
            ["condition", "sample", "reference_encode", "decode"],
            False,
        ),
    ],
)
def test_edit_cap_validates_actual_dependencies_and_observed_order(
    allocator, measured, reported, completed
):
    from infeream.adapters.h3.request_phases import EDIT_PHASE_ORDERS

    limit = NativeAllocatorLimit.install(4)
    allocator.current = allocator.last_peak = MIB
    report = {
        "request_peak_allocated_bytes": MIB,
        "request_peak_reserved_bytes": MIB,
        "phases": {
            name: {"peak_allocated_bytes": MIB, "peak_reserved_bytes": MIB}
            for name in measured
        },
        "request_stage_order": list(measured) if reported is None else reported,
    }
    receipt = limit.assess(
        report,
        raised_oom=False,
        required_phases=EDIT_PHASE_ORDERS[0],
        alternate_phase_orders=EDIT_PHASE_ORDERS[1:],
    )
    assert receipt["outcome"] == ("completed" if completed else "unknown"), receipt
