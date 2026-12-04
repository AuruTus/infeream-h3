"""Present one benchmark receipt using the product's process exit status."""

import argparse
import json

from infeream.api.benchmark import run_benchmark


def command(args: argparse.Namespace) -> int:
    receipt = run_benchmark(args.config, dry_run=args.dry_run)
    print(
        json.dumps(
            {
                "receipt_schema": "h3-request-v1",
                "purpose": "performance",
                **receipt.policies,
                "measurement_level": "full_request",
                "suite": args.suite,
                "dry_run": args.dry_run,
                "planning_seconds": receipt.planning_seconds,
                "execution_seconds": receipt.execution_seconds,
                "total_seconds": receipt.total_seconds,
                "result": receipt.result.report if receipt.result else None,
            },
            default=str,
        )
    )
    return receipt.result.exit_code if receipt.result else 0
