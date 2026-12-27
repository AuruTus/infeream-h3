"""Invoke the installed Linux/WSL H3 product, including its isolated worker."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from comfyui_infeream.config import RuntimeConfig


def check_interrupt() -> None:
    # Use the host's own cancellation flag without initializing ComfyUI in tests.
    host = sys.modules.get("comfy.model_management")
    if host is not None:
        host.throw_exception_if_processing_interrupted()


def _stop_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def invoke(
    config: RuntimeConfig, arguments: list[str], directory: Path
) -> dict[str, Any]:
    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "PYTORCH_CUDA_ALLOC_CONF"):
        env.pop(name, None)
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    # Start the CLI and its allocator-enforced worker in a dedicated process group.
    with subprocess.Popen(
        [str(config.cli), *arguments, "--json"],
        cwd=directory,
        env=env,
        shell=False,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as child:
        try:
            deadline = time.monotonic() + config.timeout if config.timeout else None
            while True:
                if arguments[0] != "capabilities":
                    check_interrupt()
                wait = (
                    0.25 if deadline is None else min(0.25, deadline - time.monotonic())
                )
                try:
                    stdout, stderr = child.communicate(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise
                    # A crashed parent can leave workers holding the pipes open.
                    if child.poll() is not None:
                        _stop_group(child.pid)
                        stdout, stderr = child.communicate()
                        break
        except BaseException as exc:
            _stop_group(child.pid)
            child.communicate()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise TimeoutError(
                    f"Infeream {arguments[0]} timed out after {config.timeout:g} seconds."
                ) from exc
            raise
    if child.returncode:
        _stop_group(child.pid)
        detail = "\n".join(
            message.strip()[-4000:] for message in (stdout, stderr) if message.strip()
        )
        raise RuntimeError(
            f"Infeream {arguments[0]} exited with status {child.returncode}. {detail}"
        )
    try:
        report = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Infeream {arguments[0]} returned invalid JSON. {stderr[-2000:]}"
        ) from exc
    if not isinstance(report, dict):
        raise TypeError("Expected a JSON object from the H3 CLI.")
    return report
