"""Optional controls shared by the installed image and video commands."""

from dataclasses import dataclass
from pathlib import Path

SETTINGS = "INFEREAM_H3_RUNTIME_SETTINGS"
ATTENTION = ["auto", "dense", "stream_kv", "sparse_3d", "sparse_stream_kv"]
SLOTS = ["auto", "1", "2"]


@dataclass(frozen=True)
class RuntimeSettings:
    device_mib: int
    pinned_mib: int
    host_mib: int
    streaming_slots: str
    attention_backend: str

    def arguments(self, *, video: bool, gguf: bool = False) -> list[str]:
        args = []
        pools = (
            ("device", "allocator-cap", self.device_mib),
            ("pinned", "pinned-budget", self.pinned_mib),
            ("host", "host-budget", self.host_mib),
        )
        for pool, option, value in pools:
            if value and (pool == "device" or not gguf):
                args += (
                    [f"--{pool}-bytes", str(value << 20)]
                    if video
                    else [f"--{option}-mib", str(value)]
                )
        if not gguf:
            if self.streaming_slots != "auto":
                args += [
                    "--host-weight-slots" if video else "--dit-slots",
                    self.streaming_slots,
                ]
            if self.attention_backend != "auto":
                args += ["--attention-mode", self.attention_backend]
        return args


class InfereamH3RuntimeSettings:
    CATEGORY = "infeream"
    FUNCTION = "configure"
    RETURN_TYPES = (SETTINGS,)
    RETURN_NAMES = ("runtime_settings",)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple]]:
        budget = {
            "default": 0,
            "min": 0,
            "step": 1,
            "tooltip": "MiB. Zero uses the CLI default. GGUF uses only the device ceiling.",
        }
        return {
            "required": {
                "device_mib": ("INT", dict(budget)),
                "pinned_mib": ("INT", dict(budget)),
                "host_mib": ("INT", dict(budget)),
                "streaming_slots": (
                    SLOTS,
                    {"tooltip": "Pruned image dense slots or video host weight slots."},
                ),
                "attention_backend": (
                    ATTENTION,
                    {
                        "tooltip": "For pruned images and video. Sparse modes can change output."
                    },
                ),
            }
        }

    def configure(
        self,
        device_mib: int,
        pinned_mib: int,
        host_mib: int,
        streaming_slots: str,
        attention_backend: str,
    ) -> tuple[RuntimeSettings]:
        if any(type(n) is not int or n < 0 for n in (device_mib, pinned_mib, host_mib)):
            raise ValueError("Expected nonnegative integer memory budgets in MiB.")
        if streaming_slots not in SLOTS or attention_backend not in ATTENTION:
            raise ValueError("Invalid streaming slots or attention backend.")
        return (
            RuntimeSettings(
                device_mib, pinned_mib, host_mib, streaming_slots, attention_backend
            ),
        )


def optional_controls() -> dict[str, tuple]:
    return {
        "loras": (
            "STRING",
            {
                "default": "",
                "multiline": True,
                "advanced": True,
                "tooltip": "One path[:strength] per line, in order. Absolute or relative to the pack. Pruned images and video only.",
            },
        ),
        "runtime_settings": (SETTINGS,),
    }


def lora_arguments(pack: Path, loras: str) -> list[str]:
    args = []
    for line in loras.splitlines():
        if value := line.strip():
            args += ["--lora", str(pack / value)]
    return args
