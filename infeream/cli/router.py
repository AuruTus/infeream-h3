"""Register the public command tree and dispatch parsed arguments."""

import argparse
from typing import Optional

from infeream.cli.commands import capabilities, inspect, request, video


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="infeream",
        description="Plan, run and inspect streamed H3 image and video requests.",
    )
    commands = parser.add_subparsers(required=True)
    for name, description, configure, handler in (
        (
            "capabilities",
            "Inspect H3 capabilities on CPU",
            capabilities.arguments,
            capabilities.command,
        ),
        (
            "video",
            "Plan or run an H3 video request",
            video.arguments,
            video.command,
        ),
        ("run", "Execute a versioned request", request.arguments, request.run),
        ("plan", "Validate request settings on CPU", request.arguments, request.plan),
        (
            "inspect",
            "Inspect the local checkpoint pack identity on CPU",
            inspect.arguments,
            inspect.command,
        ),
    ):
        sub = commands.add_parser(name, help=description)
        configure(sub)
        sub.set_defaults(_handler=handler, _parser=sub)

    args = parser.parse_args(argv)
    handler = vars(args).pop("_handler")
    sub = vars(args).pop("_parser", parser)
    try:
        code = handler(args, sub)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(getattr(exc, "exit_code", 2), f"{parser.prog}: {exc}\n")
    if code:
        parser.exit(code)
