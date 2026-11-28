"""Compatibility entry point for the fixed Q4 image command."""

from .cli import q4_main as main
from .cli import render

__all__ = ["main", "render"]


if __name__ == "__main__":
    main()
