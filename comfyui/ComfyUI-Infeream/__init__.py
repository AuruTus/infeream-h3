# ruff: noqa: N999 -- ComfyUI loads this custom-node directory as a package.
from .nodes import InfereamH3

NODE_CLASS_MAPPINGS = {"InfereamH3GenerateEdit": InfereamH3}
NODE_DISPLAY_NAME_MAPPINGS = {"InfereamH3GenerateEdit": "Infeream H3 Generate / Edit"}
