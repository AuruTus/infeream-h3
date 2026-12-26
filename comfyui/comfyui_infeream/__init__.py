import sys
from pathlib import Path


def _load_node_types() -> tuple[type, type, type, type, type]:
    # The host registers the package under its installation path. Its existing
    # __path__ lets normal absolute imports find this installation's modules.
    package = sys.modules[__name__]
    existing = {
        name
        for name in sys.modules.copy()
        if name.split(".", 1)[0] == "comfyui_infeream"
    }
    registered = sys.modules.setdefault("comfyui_infeream", package)
    if registered is not package:
        origin = getattr(registered, "__file__", None)
        if origin is None or Path(origin).resolve() != Path(__file__).resolve():
            raise ImportError(
                "comfyui_infeream is already registered by another installation"
            )

    try:
        from comfyui_infeream.nodes import (
            InfereamH3,
            InfereamH3Edit,
            InfereamH3Generate,
        )
        from comfyui_infeream.settings import InfereamH3RuntimeSettings
        from comfyui_infeream.video import InfereamH3VideoGenerate
    except BaseException:
        if "comfyui_infeream" not in existing and registered is package:
            for name in sys.modules.copy():
                if name.split(".", 1)[0] == "comfyui_infeream" and name not in existing:
                    sys.modules.pop(name, None)
        raise

    return (
        InfereamH3,
        InfereamH3Generate,
        InfereamH3Edit,
        InfereamH3RuntimeSettings,
        InfereamH3VideoGenerate,
    )


(
    InfereamH3,
    InfereamH3Generate,
    InfereamH3Edit,
    InfereamH3RuntimeSettings,
    InfereamH3VideoGenerate,
) = _load_node_types()

NODE_CLASS_MAPPINGS = {
    "InfereamH3GenerateEdit": InfereamH3,
    "InfereamH3Generate": InfereamH3Generate,
    "InfereamH3Edit": InfereamH3Edit,
    "InfereamH3RuntimeSettings": InfereamH3RuntimeSettings,
    "InfereamH3VideoGenerate": InfereamH3VideoGenerate,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "InfereamH3GenerateEdit": "Infeream H3 Generate / Edit",
    "InfereamH3Generate": "Infeream H3 Generate",
    "InfereamH3Edit": "Infeream H3 Edit",
    "InfereamH3RuntimeSettings": "Infeream H3 Runtime Settings",
    "InfereamH3VideoGenerate": "Infeream H3 Video Generate",
}
