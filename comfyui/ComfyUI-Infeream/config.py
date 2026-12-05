"""Local H3 installation used by the ComfyUI adapter."""

import math
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimeConfig:
    cli: Path
    pack: Path
    timeout: float | None

    @classmethod
    def from_environment(cls) -> "RuntimeConfig":
        cli = Path(os.environ.get("INFEREAM_H3_CLI", ""))
        pack = Path(os.environ.get("INFEREAM_H3_PACK", ""))
        if not cli.is_absolute() or not cli.is_file() or not os.access(cli, os.X_OK):
            raise ValueError(
                "Set INFEREAM_H3_CLI to the absolute path of the installed infeream executable."
            )
        if not pack.is_absolute() or not pack.is_dir():
            raise ValueError(
                "Set INFEREAM_H3_PACK to the absolute path of the model pack directory."
            )
        timeout_text = os.environ.get("INFEREAM_H3_TIMEOUT_SECONDS")
        timeout = float(timeout_text) if timeout_text is not None else None
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError(
                "INFEREAM_H3_TIMEOUT_SECONDS must be a positive finite number."
            )
        return cls(cli, pack, timeout)
