"""Compatibility alias for `infeream.workflows.h3_image.probing.edit_worker`."""

import sys

import infeream.workflows.h3_image.probing.edit_worker as _implementation
from infeream.workflows.h3_image.probing import _allow_legacy_runpy

if __name__ == "__main__":
    raise SystemExit(_implementation._main())
else:
    _allow_legacy_runpy(_implementation, __name__)
    sys.modules[__name__] = _implementation
