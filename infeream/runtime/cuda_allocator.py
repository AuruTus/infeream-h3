"""Process-local CUDA allocator limits and native segment evidence."""

import os
from dataclasses import dataclass
from typing import Optional

import torch

from infeream.planning.allocator_evidence import unused_native_counters


def snapshot_summary(snapshot, device_index):
    """Summarize CUDA mappings, separately counting segments with live blocks."""
    segments = []
    for segment in snapshot["segments"]:
        if type(segment["device"]) is not int:
            raise ValueError("invalid segment device index")
        if segment["device"] != device_index:
            continue
        total, active = segment["total_size"], segment["active_size"]
        if (
            type(total) is not int
            or type(active) is not int
            or not 0 <= active <= total
        ):
            raise ValueError("invalid active or mapped byte count in CUDA segment")
        segments.append(segment)
    mapped = [
        s for s in segments if s.get("is_expandable") is True and s["total_size"] > 0
    ]
    settings = snapshot.get("allocator_settings", {})
    return {
        "configured": settings.get("expandable_segments"),
        "settings_string": settings.get("PYTORCH_CUDA_ALLOC_CONF"),
        "segments": len(segments),
        "with_expandability_field": sum(
            type(s.get("is_expandable")) is bool for s in segments
        ),
        "expandable_mapped_segments": len(mapped),
        "expandable_mapped_bytes": sum(s["total_size"] for s in mapped),
        "expandable_active_segments": sum(s["active_size"] > 0 for s in mapped),
        "expandable_active_bytes": sum(s["active_size"] for s in mapped),
    }


@dataclass(frozen=True)
class NativeAllocatorLimit:
    device: torch.device
    requested_mib: int
    device_total_bytes: int
    device_uuid: Optional[str]
    config: str
    installed_fraction: float
    initial_retries: int
    initial_ooms: int

    @classmethod
    def install(cls, requested_mib: int) -> "NativeAllocatorLimit":
        return cls._install(requested_mib, witness=False)[0]

    @classmethod
    def install_for_advice(cls, requested_mib: int):
        """Witness a fresh ordinary native allocator and immediately cap it."""
        return cls._install(requested_mib, witness=True)

    @classmethod
    def install_auto(cls, user_cap_mib: Optional[int] = None):
        """Install a fresh expandable cap after sampling the selected device's free bytes."""
        limit, free = cls._install(user_cap_mib, witness=False, auto=True)
        return limit, free

    @classmethod
    def _install(cls, requested_mib, *, witness, auto=False):
        if not (auto and requested_mib is None) and (
            type(requested_mib) is not int or requested_mib <= 0
        ):
            raise ValueError("Allocator cap must be a positive whole number of MiB")
        configured = {
            os.environ[k]
            for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
            if os.environ.get(k)
        }
        if len(configured) > 1 or configured - {
            "expandable_segments:True",
            "expandable_segments:False",
        }:
            raise ValueError(
                "Use default native CUDA allocation or a single startup expandable_segments setting"
            )
        config = next(iter(configured), "")
        if os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING"):
            raise ValueError("Allocator cap requires the CUDA caching allocator")
        if torch.cuda.is_initialized():
            raise ValueError(
                "Install the allocator cap in a fresh CLI process before CUDA initialization"
            )
        if torch.cuda.get_allocator_backend() != "native":
            raise ValueError("Allocator cap requires the native CUDA allocator")
        device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device)
        total = props.total_memory
        uuid = getattr(props, "uuid", None)
        if witness and (config or not uuid or not props.name):
            raise ValueError(
                "Ordinary native allocator and identifiable device required"
            )
        free = None
        if auto:
            from infeream.planning.cost import budget_mib

            if config != "expandable_segments:True" or not uuid:
                raise ValueError(
                    "Auto planning requires expandable segments and an identifiable CUDA device"
                )
            free, _ = torch.cuda.mem_get_info(device)
            requested_mib = budget_mib(free, total, requested_mib)
            if requested_mib < 1:
                raise ValueError(
                    "No available CUDA budget after leaving device headroom"
                )
        requested = requested_mib << 20
        if requested > total:
            raise ValueError("Allocator cap exceeds visible device memory")
        entry_fraction = torch.cuda.get_per_process_memory_fraction(device)
        if torch.cuda.memory_reserved(device) or entry_fraction != 1:
            raise ValueError(
                "Require an unused, unrestricted CUDA allocator at startup"
            )
        settings = torch.cuda.memory._snapshot(device)["allocator_settings"]
        if settings.get("PYTORCH_CUDA_ALLOC_CONF") != config or settings.get(
            "expandable_segments"
        ) is not (config == "expandable_segments:True"):
            raise ValueError(
                "Native allocator startup settings differ from requested configuration"
            )
        counters = torch.cuda.memory_stats(device)
        entry = free
        if auto:
            unused_native_counters(counters)
        if witness:
            entry = {
                "device_name": props.name,
                "device_uuid": str(uuid),
                "device_total_bytes": total,
                "native_allocator_fraction": entry_fraction,
                "backend": "native",
                "startup_configuration": config,
                "native_counters": unused_native_counters(counters),
            }
        torch.cuda.set_per_process_memory_fraction(requested / total, device)
        fraction = torch.cuda.get_per_process_memory_fraction(device)
        if not abs(fraction * total - requested) < 1:
            raise ValueError(
                "CUDA allocator fraction readback differs from requested bytes"
            )
        return cls(
            device,
            requested_mib,
            total,
            str(uuid) if uuid is not None else None,
            config,
            fraction,
            counters.get("num_alloc_retries", 0),
            counters.get("num_ooms", 0),
        ), entry

    def verify_unused_cap(self):
        """Do not construct a model if planning touched native allocations or changed the cap."""
        counters = unused_native_counters(torch.cuda.memory_stats(self.device))
        if (
            torch.cuda.current_device() != self.device.index
            or torch.cuda.get_allocator_backend() != "native"
            or torch.cuda.memory_reserved(self.device)
            or torch.cuda.get_per_process_memory_fraction(self.device)
            != self.installed_fraction
        ):
            raise ValueError("Device or installed allocator changed during advice")
        return counters

    def assess(
        self,
        request: Optional[dict],
        *,
        raised_oom: bool,
        allow_unmapped_oom: bool = False,
        required_phases: tuple[str, ...] = ("encode", "sample", "decode"),
        alternate_phase_orders: tuple[tuple[str, ...], ...] = (),
    ) -> dict:
        """Require agreement between the render result, allocator counters and mappings."""
        cap = self.requested_mib << 20
        peak = (
            request.get("request_peak_reserved_bytes") if request is not None else None
        )
        live = (
            request.get("request_peak_allocated_bytes") if request is not None else None
        )
        receipt = {
            "device": str(self.device),
            "requested_mib": self.requested_mib,
            "device_total_bytes": self.device_total_bytes,
            "device_uuid": self.device_uuid,
            "installed_fraction": self.installed_fraction,
            "startup_configuration": self.config,
            "request_peak_reserved_bytes": peak,
            "allocation_retries": None,
            "ooms": None,
        }
        try:
            fraction = torch.cuda.get_per_process_memory_fraction(self.device)
            backend = torch.cuda.get_allocator_backend()
            receipt.update(backend=backend, observed_fraction=fraction)
            stats = torch.cuda.memory_stats(self.device)
            retries = stats["num_alloc_retries"] - self.initial_retries
            ooms = stats["num_ooms"] - self.initial_ooms
            receipt.update(allocation_retries=retries, ooms=ooms)
            current = stats["reserved_bytes.all.current"]
            last_peak = stats["reserved_bytes.all.peak"]
            receipt.update(
                reserved_bytes_at_return_or_after_error=current,
                reserved_peak_since_last_phase_reset_bytes=last_peak,
            )
            snapshot = torch.cuda.memory._snapshot(self.device)
            evidence = snapshot_summary(snapshot, self.device.index)
            mapped_bytes = sum(
                s["total_size"]
                for s in snapshot["segments"]
                if s["device"] == self.device.index
            )
            receipt["segment_evidence"] = evidence | {"mapped_bytes": mapped_bytes}
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as error:
            return receipt | {
                "outcome": "unknown",
                "reasons": [f"Allocator evidence unavailable: {error}"],
            }

        expandable = self.config == "expandable_segments:True"
        reasons = []
        if backend != "native" or not abs(fraction * self.device_total_bytes - cap) < 1:
            reasons.append("allocator backend or fraction changed")
        if not (
            evidence["settings_string"] == self.config
            and evidence["configured"] is expandable
            and evidence["segments"] == evidence["with_expandability_field"]
            and mapped_bytes == current
            and 0
            <= evidence["expandable_active_bytes"]
            <= evidence["expandable_mapped_bytes"]
            <= cap
        ):
            reasons.append("inconsistent native segment evidence")
        if expandable:
            # A freshly capped auto worker may fail its first native allocation.
            # A zero-segment snapshot can witness that OOM, never completion.
            empty_oom = (
                allow_unmapped_oom
                and raised_oom
                and not current
                and not evidence["segments"]
            )
            if not evidence["expandable_active_bytes"] and not empty_oom:
                reasons.append("no active expandable mapping observed")
        elif (
            not current
            or not evidence["segments"]
            or evidence["expandable_mapped_segments"]
        ):
            reasons.append("ordinary mapped storage unverified")
        if not (0 <= current <= last_peak <= cap and retries >= 0 and ooms >= 0):
            reasons.append("inconsistent allocator counters")
        if raised_oom:
            if ooms < 1:
                reasons.append("CUDA OOM exception without a native OOM counter")
        elif (
            type(peak) is not int
            or type(live) is not int
            or ooms
            or not (0 < live <= peak <= cap and last_peak <= peak)
        ):
            reasons.append("incomplete request or inconsistent whole-request peaks")
        if request is not None and type(live) is int and type(peak) is int:
            phases = request.get("phases", {})
            if (
                not isinstance(phases, dict)
                or not required_phases
                or set(phases) != set(required_phases)
            ):
                reasons.append("missing request phase counters")
            else:
                # Live counters arrive in measurement order. The decode ceiling
                # below is meaningful only if its reset really occurred last.
                if tuple(phases) not in (required_phases, *alternate_phase_orders) or (
                    "request_stage_order" in request
                    and request["request_stage_order"] != list(phases)
                ):
                    reasons.append("unexpected request phase order")
                for name, phase in phases.items():
                    reserved = (
                        phase.get("peak_reserved_bytes")
                        if isinstance(phase, dict)
                        else None
                    )
                    allocated = (
                        phase.get("peak_allocated_bytes")
                        if isinstance(phase, dict)
                        else None
                    )
                    # The final phase owns the last counter reset before publication.
                    ceiling = (
                        min(peak, last_peak) if name == next(reversed(phases)) else peak
                    )
                    if (
                        type(reserved) is not int
                        or type(allocated) is not int
                        or not 0 < allocated <= reserved <= ceiling
                        or allocated > live
                    ):
                        reasons.append(
                            f"{name} counters inconsistent with allocator peaks"
                        )
        outcome = "unknown" if reasons else ("cuda_oom" if raised_oom else "completed")
        return receipt | {"outcome": outcome, "reasons": reasons}
