"""Compatibility entry point for the original H3 Q4/Q8 request interface."""

from typing import TYPE_CHECKING

from infeream.application.service import legacy_request as run_request
from infeream.workflows.h3_image import DEFAULT_EXECUTION
from infeream_h3.cli import render

__all__ = ["DEFAULT_EXECUTION", "Q4ImageSession", "main", "render", "run_request"]

if TYPE_CHECKING:
    from infeream.workflows.h3_image.session import Q4ImageSession


def __dir__():
    return sorted(set(globals()) | set(__all__))


def __getattr__(name: str):
    # Preserve the public session import without loading Torch in a CLI coordinator.
    if name == "Q4ImageSession":
        from infeream.workflows.h3_image.session import Q4ImageSession

        return Q4ImageSession
    raise AttributeError(name)


def main(*, _single_child: bool = False) -> None:
    if not _single_child:
        from infeream_h3.cli import q4_main

        return q4_main()
    from infeream.cli.legacy import main as legacy_main

    legacy_main(run_request, _single_child=_single_child)


if __name__ == "__main__":
    main()
