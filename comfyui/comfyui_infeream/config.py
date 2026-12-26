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
    qualification_receipt: Path | None = None
    device_profile: str | None = None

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
        try:
            timeout = float(timeout_text) if timeout_text is not None else None
        except ValueError as exc:
            raise ValueError("INFEREAM_H3_TIMEOUT_SECONDS must be a number.") from exc
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError(
                "INFEREAM_H3_TIMEOUT_SECONDS must be a positive finite number."
            )
        receipt_text = os.getenv("INFEREAM_H3_QUALIFICATION_RECEIPT")
        profile = os.getenv("INFEREAM_H3_DEVICE_PROFILE")
        if (receipt_text is None) != (profile is None) or (
            profile is not None and not profile.strip()
        ):
            raise ValueError(
                "Set both INFEREAM_H3_QUALIFICATION_RECEIPT and INFEREAM_H3_DEVICE_PROFILE to check qualification."
            )
        receipt = Path(receipt_text) if receipt_text is not None else None
        if receipt is not None and (not receipt.is_absolute() or not receipt.is_file()):
            raise ValueError(
                "INFEREAM_H3_QUALIFICATION_RECEIPT must be an absolute path to a reviewed receipt file."
            )
        return cls(cli, pack, timeout, receipt, profile)
