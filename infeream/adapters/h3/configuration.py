"""Read local configuration objects used by the H3 image pack."""

import json
from dataclasses import fields
from pathlib import Path
from typing import Any, Optional

from infeream.module.codecs.visual import ImageCodecConfig


def read_config_object(path: Path, section: Optional[str] = None) -> dict[str, Any]:
    """Validate the root and any named subsection while preserving flat configs."""
    try:
        config = json.loads(path.read_bytes())
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot parse H3 configuration {path}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError(f"H3 configuration {path} must contain a JSON object")  # noqa: TRY004 - invalid file contents
    if (
        section is not None
        and section in config
        and not isinstance(config[section], dict)
    ):
        raise ValueError(f"H3 configuration {path}: {section} must be a JSON object")
    return config


def read_image_codec_config(image_directory: Path) -> ImageCodecConfig:
    settings = read_config_object(image_directory / "vae_diffusers/config.json")
    return ImageCodecConfig(
        **{
            f.name: settings[f.name]
            for f in fields(ImageCodecConfig)
            if f.name in settings
        }
    )
