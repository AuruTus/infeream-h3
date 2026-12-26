"""Compatibility alias for `infeream.workflows.h3_image.probing.auto_probe`."""

import sys

import infeream.workflows.h3_image.probing.auto_probe as _implementation
from infeream.workflows.h3_image.probing import _allow_legacy_runpy

if __name__ == "__main__":
    _implementation.main()
else:
    _allow_legacy_runpy(_implementation, __name__)
    sys.modules[__name__] = _implementation
